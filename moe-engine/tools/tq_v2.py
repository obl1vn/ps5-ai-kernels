#!/usr/bin/env python3
# tq_v2.py (H856: + K-quant types in the parser) = tq_v1.py (H854, agent gemm, by obl1vn, GPL-3.0): trunk groups for tq_v1.c + choice of mixes.
# jobs BF Q80 DST DIR | same Q80 DST | args SPEC Q80 | chk SPEC Q80 REAL | pick G.txt KA B1 B2 .. | save SPEC Q80 | selftest      SPEC = lm=q4_K,shx=q6_K (rest Q8_0)
import sys, os, re, itertools
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "h753")); sys.path.insert(0, os.path.join(here, "..", "h751"))
import mkslot_v1 as M1
P = M1.P
P.TT.update({12: (256, 144), 13: (256, 176), 14: (256, 210)})  # H856: Q4_K Q5_K Q6_K were missing in prune_m5_v1.TT (KeyError 13 of H855)
GR = ["lm", "dffn", "shx", "lat", "gqkv", "gog", "att", "te"]; BPB = {"q8_0": 272, "q6_K": 210, "q5_K": 176, "q4_K": 144}; TY = {"q8_0": 8, "q6_K": 14, "q5_K": 13, "q4_K": 12}
def groups(G):
    n = [t["n"] for t in G["T"]]; L = lambda s: sorted(int(re.match(r"blk\.(\d+)\.", x).group(1)) for x in n if x.endswith(s) and x.startswith("blk."))
    mtp = set(L(".nextn.eh_proj.weight")); g = [x for x in L(".ssm_a.weight") if x not in mtp]; a = [x for x in L(".indexer.proj.weight") if x not in mtp]; al = [x for x in range(max(L(".attn_k.weight")) + 1) if x not in mtp]
    assert len(mtp) == 1 and not set(g) & set(a) and len(g) + len(a) == len(al), (mtp, len(g), len(a), len(al))
    r = lambda v, s: r"^blk\.(%s)\.%s\.weight$" % ("|".join(map(str, v)), s)
    return {"lm": r"^output\.weight$", "te": r"^token_embd\.weight$", "dffn": r(al, "ffn_(up|down)"), "shx": r(al, "ffn_(up|down)_shexp"), "lat": r(al, "ffn_latent_(up|down)"),
            "gqkv": r(g, "attn_(q|k|v)"), "gog": r(g, "attn_(output|gate)"), "att": r(a, "attn_(q|k|v|output)")}
def members(G):
    R = groups(G); d = {k: [t for t in G["T"] if re.search(R[k], t["n"])] for k in GR}
    s = [t["n"] for v in d.values() for t in v]; assert len(s) == len(set(s)), "groups overlap"
    for k in GR: assert d[k] and all(t["ty"] == 8 and t["dims"][0] % 256 == 0 for t in d[k]), k
    return R, d
def mib8(d, k): return sum(t["nb"] for t in d[k]) / 1048576
def spec(s): 
    o = dict(x.split("=") for x in s.split(",") if x and x != "-"); assert all(k in GR and v in BPB for k, v in o.items()), s; return o
def jobs(bf, q8, dst, out):
    B, Q, D = P.parse(bf), P.parse(q8), P.parse(dst); tb = {t["n"]: t for t in B["T"]}; td = {t["n"]: t for t in D["T"]}; _, d = members(Q)
    for k in GR:
        with open(os.path.join(out, "j_%s.txt" % k), "w") as f:
            for t in d[k]:
                b, x = tb[t["n"]], td[t["n"]]; assert b["ty"] == 30 and x["ty"] == 8 and b["dims"] == t["dims"] == x["dims"], t["n"]
                f.write("%d %d %d %d %d %s\n" % (B["ds"] + b["off"], Q["ds"] + t["off"], D["ds"] + x["off"], t["dims"][0], t["dims"][1], t["n"]))
    print("JOBS OK " + " ".join("%s:%d:%.0f" % (k, len(d[k]), mib8(d, k)) for k in GR))
def same(q8, dst, only=None):
    Q, D = P.parse(q8), P.parse(dst); td = {t["n"]: t for t in D["T"]}; _, d = members(Q); n = 0
    with open(q8, "rb") as a, open(dst, "rb") as b:
        for k in ([only] if only else GR):
            for t in d[k]:
                x = td[t["n"]]; assert P.sha(a, Q["ds"] + t["off"], t["nb"]) == P.sha(b, D["ds"] + x["off"], t["nb"]), "differs: " + t["n"]; n += 1
    print("SAME OK %d" % n)
def chk(sp, q8, real):
    S = spec(sp); Q, D = P.parse(q8), P.parse(real); _, d = members(Q); w = {t["n"]: S.get(k, "q8_0") for k in GR for t in d[k]}; tq = {t["n"]: t for t in Q["T"]}; ch = 0
    assert set(tq) == set(t["n"] for t in D["T"]), "names"
    with open(q8, "rb") as a, open(real, "rb") as b:
        for t in D["T"]:
            u = tq[t["n"]]; e = TY[w[t["n"]]] if t["n"] in w else u["ty"]; assert t["ty"] == e and t["dims"] == u["dims"], (t["n"], t["ty"], e)
            if t["ty"] == u["ty"]: assert P.sha(a, Q["ds"] + u["off"], u["nb"]) == P.sha(b, D["ds"] + t["off"], t["nb"]), "bytes " + t["n"]
            else: ch += 1
    print("CHK OK changed %d size MiB %d" % (ch, os.path.getsize(real) >> 20))
def saved(S, sz): return sum(sz[k] * (1 - BPB[v] / 272) for k, v in S.items() if k != "te"), sum(sz[k] * (1 - BPB[v] / 272) for k, v in S.items())
def pick(lines, ka, buds, sz):
    D = {}
    for ln in lines:
        w = ln.split()
        if len(w) >= 4 and w[0] == "G": D[(w[1], w[2])] = max(0.0, float(w[3]) - ka)
    te = [t for t in ("q4_K", "q5_K", "q6_K") if D.get(("te", t), 9) <= 0.0004][:1]; out = []; ks = [k for k in GR if k != "te"]
    for b in buds:
        best = (-1, 0, {})
        for c in itertools.product(("q8_0", "q6_K", "q5_K", "q4_K"), repeat=len(ks)):
            S = {k: t for k, t in zip(ks, c) if t != "q8_0"}
            if any((k, t) not in D for k, t in S.items()): continue
            s = sum(D[x] for x in S.items())
            if s <= b and (saved(S, sz)[0], -s) > best[:2]: best = (saved(S, sz)[0], -s, S)
        S = dict(best[2]); 
        if te: S["te"] = te[0]
        out.append((",".join("%s=%s" % (k, S[k]) for k in GR if k in S) or "-", best[0], saved(S, sz)[1], -best[1]))
    return out
def selftest():
    sz = {"lm": 816, "dffn": 306, "shx": 740, "lat": 139, "gqkv": 1400, "gog": 300, "att": 400, "te": 816}
    g = ["G lm q4_K 0.0070", "G lm q6_K 0.0050", "G shx q4_K 0.0060", "G te q4_K 0.0051", "G gqkv q4_K 0.0500"]
    r = pick(g, 0.005, [0.0005, 0.001, 0.003], sz); assert [x[0] for x in r] == ["lm=q6_K,te=q4_K", "lm=q6_K,shx=q4_K,te=q4_K", "lm=q4_K,shx=q4_K,te=q4_K"], r
    assert abs(r[2][1] - (816 + 740) * 128 / 272) < 1e-6 and spec("-") == {}; print("SELFTEST OK")
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "selftest": selftest()
    elif a[0] == "jobs": jobs(*a[1:5])
    elif a[0] == "same": same(*a[1:])
    elif a[0] == "chk": chk(*a[1:4])
    elif a[0] == "args":
        R, _ = members(P.parse(a[2]))
        for k, v in spec(a[1]).items(): print("--tensor-type"); print(R[k] + "=" + v)
    elif a[0] in ("pick", "save"):
        q8 = os.environ["K16_Q80"]; _, d = members(P.parse(q8)); sz = {k: mib8(d, k) for k in GR}
        if a[0] == "save": print("%.0f %.0f" % saved(spec(a[1]), sz))
        else:
            for s, m, t, e in pick(open(a[1]).read().split("\n"), float(a[2]), [float(x) for x in a[3:]], sz): print("PICK %s read %.0f mem %.0f dsum %.5f" % (s, m, t, e))
