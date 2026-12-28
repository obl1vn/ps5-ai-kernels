#!/usr/bin/env python3
# sel8a_v2.py (H751, agent gemm, by obl1vn, GPL-3.0): sel8a_v1 + prune_m5_v1 with GGUF dims NORMALISED (trailing 1s stripped).
#   H750 bug: llama-quantize writes every tensor with 4 dims ([16,1,1,1]); prune_m5_v1.kind() asserts dims == [ne] -> tid / prune of a
#   quantized file tripped on blk.3.exp_probs_b.bias. Fix = wrap P.parse (monkeypatch, h733/h750 files untouched). Prune output keeps the
#   normalised (shorter) n_dims, which GGUF/llama accept.
#   CLI: selftest | tid A B | prune SRC SEL OUT | verify SRC OUT SEL | mk CEN LAY OUTDIR KBIG KSUB...
import sys, os, json, random, struct, tempfile
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "h733")); sys.path.insert(0, os.path.join(here, "..", "h750"))
import prune_m5_v1 as P
_parse0 = P.parse
def parse_n(p):
    G = _parse0(p)
    for t in G["T"]:
        d = list(t["dims"])
        while len(d) > 1 and d[-1] == 1: d.pop()
        t["dims"] = d
    return G
P.parse = parse_n
import sel8a_v1 as S1
assert S1.P is P
def toy4(path, ne, rnd):
    T = [("tok.weight", [32, 4], 0), ("blk.3.ffn_gate_inp.weight", [8, ne], 0), ("blk.3.exp_probs_b.bias", [ne], 0), ("blk.3.ffn_up_exps.weight", [32, 2, ne], 39),
         ("blk.3.ffn_down_exps.weight", [64, 1, ne], 39), ("blk.3.attn_q.weight", [32, 2], 30), ("blk.3.attn_k.weight", [32, 2], 8)]
    T = [(n, dm + [1] * (4 - len(dm)), ty) for n, dm, ty in T]
    kvb = b""; kvs = [("general.architecture", 8, "nemochonk"), ("nemochonk.expert_count", 4, ne), ("general.alignment", 4, 32)]
    for k, t, v in kvs:
        kb = k.encode(); kvb += struct.pack("<Q", len(kb)) + kb + struct.pack("<I", t)
        kvb += (struct.pack("<Q", len(v)) + v.encode()) if t == 8 else struct.pack("<I", v)
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(T), len(kvs)) + kvb; offs = []; o = 0
    for n, dm, ty in T: o = P.al_up(o, 32); offs.append(o); o += P.nbytes(ty, dm)
    for (n, dm, ty), of in zip(T, offs):
        nb = n.encode(); hdr += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dm)) + struct.pack("<" + "Q" * len(dm), *dm) + struct.pack("<IQ", ty, of)
    ds = P.al_up(len(hdr), 32); data = bytes(rnd.randrange(256) for _ in range(o))
    open(path, "wb").write(hdr + b"\0" * (ds - len(hdr)) + data)
def selftest():
    S1.selftest()
    d = tempfile.mkdtemp(); ne = 16
    try:
        a, b = os.path.join(d, "a.gguf"), os.path.join(d, "b4.gguf")
        S1.toy(a, ne, random.Random(5)); toy4(b, ne, random.Random(5))
        R = _parse0(b); t = [x for x in R["T"] if x["n"].endswith("exp_probs_b.bias")][0]; assert t["dims"] == [ne, 1, 1, 1], t["dims"]
        try: P.kind(t, ne); raw_trip = False
        except AssertionError: raw_trip = True
        assert raw_trip, "raw 4-D dims must trip kind() (the H750 bug)"
        S1.tid(a, b); S1.tid(b, a)
        rnd = random.Random(9); big = sorted(rnd.sample(range(ne), 12)); small = sorted(rnd.sample(big, 10))
        jb = dict(K=12, ne=ne, layers={"3": big}); js = dict(K=10, ne=ne, layers={"3": small}); su = S1.sub(jb, js)
        pb, ps, pu = (os.path.join(d, x) for x in ("b.json", "s.json", "u.json"))
        json.dump(jb, open(pb, "w")); json.dump(js, open(ps, "w")); json.dump(su, open(pu, "w"))
        g4, s4, s1 = (os.path.join(d, x) for x in ("g4.gguf", "s4.gguf", "s1.gguf"))
        P.prune(b, pb, g4); P.verify(b, g4, pb); P.prune(g4, pu, s4); P.verify(g4, s4, pu)
        P.prune(a, ps, s1); P.verify(a, s4, ps); S1.tid(s1, s4); S1.tid(g4, s4)
        print("SELFTEST OK v2 (4-D llama-quantize dims: raw kind() trips, normalised tid/prune/verify ok, nested prune of a 4-D file == direct prune)")
    finally:
        import shutil; shutil.rmtree(d, ignore_errors=True)
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "selftest": selftest()
    elif a[0] == "tid": S1.tid(a[1], a[2])
    elif a[0] == "prune": P.prune(a[1], a[2], a[3])
    elif a[0] == "verify": P.verify(a[1], a[2], a[3])
    elif a[0] == "mk": S1.mk(a[1], a[2], a[3], int(a[4]), [int(x) for x in a[5:]])
    else: sys.exit("usage")
