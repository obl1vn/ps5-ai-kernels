#!/usr/bin/env python3
# mkslot_v1.py (H753, agent gemm, by obl1vn, GPL-3.0) - VENG v1 slot GGUF ("trunk-only file"): trunk tensors byte-copied from A
#   (K16_q80 = Q8_0 trunk), router ffn_gate_inp + exp_probs_b byte-copied from B (full MXFP4 GGUF = all 512 rows, or A itself for the K16 KA),
#   expert_count := B's, _exps tensors with S slots as SPARSE zeros (no disk; VENG init fills every slot from B with O_DIRECT).
#   CLI: mk A B S OUT | verify OUT A B S | res SEL.json OUT.res (census sel -> "il e0 e1 ..." lines) | selftest
import sys, os, json, struct, random, tempfile, shutil
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "h751"))
import sel8a_v2 as S2
P = S2.P
def plan_of(A, B, S):
    GA = P.parse(A); GB = GA if B == A else P.parse(B); ka = P.ekey(GA); nea = ka[2]; neb = P.ekey(GB)[2]
    TB = {t["n"]: t for t in GB["T"]}; plan = []
    for t in GA["T"]:
        kd, _ = P.kind(t, nea)
        if kd == "x":
            d = list(t["dims"]); d[-1] = S; plan.append((t["n"], t["ty"], d, None, 0, t["nb"] // nea * S))
        elif kd in ("g", "b"):
            u = TB[t["n"]]; kb, _ = P.kind(u, neb); assert kb == kd, t["n"]
            plan.append((u["n"], u["ty"], list(u["dims"]), "B", GB["ds"] + u["off"], u["nb"]))
        else: plan.append((t["n"], t["ty"], list(t["dims"]), "A", GA["ds"] + t["off"], t["nb"]))
    return GA, ka, neb, plan
def mk(A, B, S, out):
    assert not os.path.exists(out), "exists: " + out
    GA, ka, neb, plan = plan_of(A, B, S); al = GA["al"]; noff = []; o = 0
    assert 1 <= S <= neb
    for p in plan: o = P.al_up(o, al); noff.append(o); o += p[5]
    tmp = out + ".part"
    with open(A, "rb") as fa, open(B, "rb") as fb, open(tmp, "wb") as fo:
        fo.write(b"GGUF" + struct.pack("<IQQ", GA["v"], len(plan), len(GA["kv"])))
        for (kk, ty, x, s0, s1) in GA["kv"]:
            if kk == ka[0]: b = kk.encode(); fo.write(struct.pack("<Q", len(b)) + b + struct.pack("<I", ty) + struct.pack("<" + P.SC[ty], neb))
            else: fa.seek(s0); fo.write(fa.read(s1 - s0))
        for p, no in zip(plan, noff):
            b = p[0].encode(); d = p[2]
            fo.write(struct.pack("<Q", len(b)) + b + struct.pack("<I", len(d)) + struct.pack("<" + "Q" * len(d), *d) + struct.pack("<IQ", p[1], no))
        ds = P.al_up(fo.tell(), al); fo.write(b"\0" * (ds - fo.tell()))
        for p, no in zip(plan, noff):
            if p[3] is None: continue
            fo.seek(ds + no); P.copyr(fa if p[3] == "A" else fb, fo, p[4], p[5])
        fo.truncate(ds + o); fo.flush(); os.fsync(fo.fileno())
    os.replace(tmp, out)
    print("MKSLOT OK %s S %d ne %d tensors %d size MiB %d disk MiB %d" % (out, S, neb, len(plan), os.path.getsize(out) >> 20, (os.stat(out).st_blocks * 512) >> 20))
def verify(out, A, B, S):
    GA, ka, neb, plan = plan_of(A, B, S); GO = P.parse(out); ko = P.ekey(GO); assert ko[2] == neb, ("expert_count", ko[2], neb)
    TO = {t["n"]: t for t in GO["T"]}; assert len(TO) == len(plan); nx = nr = nt = 0
    with open(out, "rb") as fo, open(A, "rb") as fa, open(B, "rb") as fb:
        for p in plan:
            t = TO[p[0]]; assert t["dims"] == p[2] and t["ty"] == p[1] and t["nb"] == p[5], p[0]
            if p[3] is None: nx += 1; continue
            assert P.sha(fo, GO["ds"] + t["off"], p[5]) == P.sha(fa if p[3] == "A" else fb, p[4], p[5]), "bytes " + p[0]
            if p[3] == "B": nr += 1
            else: nt += 1
    print("VERIFY OK %s | exps %d (S %d) router/bias from B %d trunk from A %d expert_count %d" % (out, nx, S, nr, nt, neb))
def res(selp, out):
    S = json.load(open(selp)); n = 0
    with open(out, "w") as f:
        for l, v in sorted(S["layers"].items(), key=lambda x: int(x[0])): f.write("%s %s\n" % (l, " ".join(str(e) for e in v))); n += 1
    print("RES OK %s layers %d K %d" % (out, n, S["K"]))
def selftest():
    d = tempfile.mkdtemp()
    try:
        a, b = os.path.join(d, "a16.gguf"), os.path.join(d, "b32.gguf"); S2.toy4(a, 16, random.Random(3)); S2.toy4(b, 32, random.Random(4))
        o1, o2 = os.path.join(d, "o1.gguf"), os.path.join(d, "o2.gguf")
        mk(a, a, 12, o1); verify(o1, a, a, 12); mk(a, b, 5, o2); verify(o2, a, b, 5)
        G = P.parse(o2); t = [x for x in G["T"] if x["n"] == "blk.3.ffn_up_exps.weight"][0]
        with open(o2, "rb") as f: f.seek(G["ds"] + t["off"]); z = f.read(t["nb"])
        assert t["dims"] == [32, 2, 5] and z == b"\0" * t["nb"], "sparse exps"
        g = [x for x in G["T"] if x["n"] == "blk.3.ffn_gate_inp.weight"][0]; assert g["dims"] == [8, 32], g["dims"]
        try: verify(o2, a, a, 5); bad = False
        except AssertionError: bad = True
        assert bad, "verify must fail against the wrong router source"
        print("SELFTEST OK mkslot_v1 (K16-style A=B S12, full-router B ne32 S5, sparse zero exps, wrong-source verify trips)")
    finally: shutil.rmtree(d, ignore_errors=True)
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "selftest": selftest()
    elif a[0] == "mk": mk(a[1], a[2], int(a[3]), a[4])
    elif a[0] == "verify": verify(a[1], a[2], a[3], int(a[4]))
    elif a[0] == "res": res(a[1], a[2])
    else: sys.exit("usage")
