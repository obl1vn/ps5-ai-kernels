#!/usr/bin/env python3
# mkslot_v3.py (H856: + K-quant types in the parser) = mkslot_v2.py (H803, agent gemm, by obl1vn, GPL-3.0) - mkslot_v1 (H753) with PER-LAYER slot counts:
#   _exps tensors of layer il get S[il] slots from an SL file ("il S" lines, = GGML_VIOLA_ENG_SL of build-v187), other layers S0.
#   CLI: mk A B S0 SL OUT | verify OUT A B S0 SL | selftest   (SL '-' = none -> byte-identical to mkslot_v1 mk A B S0)
import sys, os, re, struct, random, tempfile, shutil, hashlib
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "h753")); sys.path.insert(0, os.path.join(here, "..", "h751"))
import mkslot_v1 as M1
P = M1.P
P.TT.update({12: (256, 144), 13: (256, 176), 14: (256, 210)})  # H856: Q4_K Q5_K Q6_K were missing in prune_m5_v1.TT (KeyError 13 of H855)
S2 = M1.S2
def rd_sl(p):
    d = {}
    if p and p != "-":
        for ln in open(p):
            w = ln.split()
            if len(w) >= 2: d[int(w[0])] = int(w[1])
    return d
def lay(n):
    m = re.match(r"blk\.(\d+)\.", n); return int(m.group(1)) if m else -1
def plan_of(A, B, S0, Sd):
    GA = P.parse(A); GB = GA if B == A else P.parse(B); ka = P.ekey(GA); nea = ka[2]; neb = P.ekey(GB)[2]
    TB = {t["n"]: t for t in GB["T"]}; plan = []
    for t in GA["T"]:
        kd, _ = P.kind(t, nea)
        if kd == "x":
            S = min(Sd.get(lay(t["n"]), S0), neb); d = list(t["dims"]); d[-1] = S; plan.append((t["n"], t["ty"], d, None, 0, t["nb"] // nea * S))
        elif kd in ("g", "b"):
            u = TB[t["n"]]; kb, _ = P.kind(u, neb); assert kb == kd, t["n"]
            plan.append((u["n"], u["ty"], list(u["dims"]), "B", GB["ds"] + u["off"], u["nb"]))
        else: plan.append((t["n"], t["ty"], list(t["dims"]), "A", GA["ds"] + t["off"], t["nb"]))
    return GA, ka, neb, plan
def mk(A, B, S0, slp, out):
    Sd = rd_sl(slp); orig = M1.plan_of
    M1.plan_of = lambda a, b, s: plan_of(a, b, s, Sd)
    try: M1.mk(A, B, S0, out)
    finally: M1.plan_of = orig
    print("MKSLOT2 OK %s S0 %d sl %s layers %d sum %d" % (out, S0, slp, len(Sd), sum(Sd.values())))
def verify(out, A, B, S0, slp):
    Sd = rd_sl(slp); orig = M1.plan_of
    M1.plan_of = lambda a, b, s: plan_of(a, b, s, Sd)
    try: M1.verify(out, A, B, S0)
    finally: M1.plan_of = orig
    G = P.parse(out); ne = P.ekey(G)[2]; nx = 0
    for t in G["T"]:
        if t["n"].endswith("_exps.weight"):
            assert t["dims"][-1] == min(Sd.get(lay(t["n"]), S0), ne), ("dims", t["n"], t["dims"]); nx += 1
    print("VERIFY2 OK %s | exps %d per-layer dims match sl %s" % (out, nx, slp))
def selftest():
    d = tempfile.mkdtemp(); h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    try:
        a, b = os.path.join(d, "a16.gguf"), os.path.join(d, "b32.gguf"); S2.toy4(a, 16, random.Random(3)); S2.toy4(b, 32, random.Random(4))
        o1, o2, o3 = os.path.join(d, "o1.gguf"), os.path.join(d, "o2.gguf"), os.path.join(d, "o3.gguf")
        M1.mk(a, b, 5, o1); mk(a, b, 5, "-", o2); assert h(o1) == h(o2), "SL none must be byte-identical to v1"
        G = P.parse(a); ls = sorted(set(lay(t["n"]) for t in G["T"] if t["n"].endswith("_exps.weight"))); assert len(ls) >= 1, ls
        for v, want, o in ((9, 9, o3), (40, 32, os.path.join(d, "o4.gguf"))):
            sl = os.path.join(d, "sl%d.txt" % v); open(sl, "w").write("%d %d\n999 7\n" % (ls[0], v))
            mk(a, b, 5, sl, o); verify(o, a, b, 5, sl)
            for t in P.parse(o)["T"]:
                if t["n"].endswith("_exps.weight"): assert t["dims"][-1] == (want if lay(t["n"]) == ls[0] else 5), (t["n"], t["dims"])
        try: verify(o3, a, b, 5, "-"); bad = False
        except AssertionError: bad = True
        assert bad, "verify must fail with the wrong SL"
        print("SELFTEST OK mkslot_v2 (SL none == v1 bytes, per-layer dims 9 / cap 32 / 5, wrong-SL verify trips)")
    finally: shutil.rmtree(d, ignore_errors=True)
if __name__ == "__main__":
    x = sys.argv[1:]
    if x[0] == "selftest": selftest()
    elif x[0] == "mk": mk(x[1], x[2], int(x[3]), x[4], x[5])
    elif x[0] == "verify": verify(x[1], x[2], x[3], int(x[4]), x[5])
    else: sys.exit("usage")
