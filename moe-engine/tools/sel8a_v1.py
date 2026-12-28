#!/usr/bin/env python3
# sel8a_v1.py (H750, agent gemm, by obl1vn, GPL-3.0): STEP 8a helpers on top of h733/prune_m5_v1.py (Mistral 5 Nano / NemoChonk).
#   mk CEN LAY OUTDIR KBIG KSUB...  -> sel_K<k>.json (census top-K, prune_m5_v1.sel, all sessions) for KBIG and each KSUB, plus sub_K<k>.json =
#                                     KSUB as POSITIONS inside the KBIG file (ne = KBIG); asserts every KSUB layer set is a subset of KBIG's
#   tid A B                         -> every non-expert tensor (not _exps / gate_inp / exp_probs_b) has the same name/dims/type and identical sha256 in A and B
#   selftest                        -> toy: prune(src, K10) == prune(prune(src, K12), sub) byte-identical; tid ok + tamper detected; non-subset rejected
import sys, os, json, random, struct, tempfile, shutil
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "h733"))
import prune_m5_v1 as P
def sub(big, small):
    B = big["layers"]; S = small["layers"]; assert set(B) == set(S), "layer keys differ"
    out = {}
    for L, ids in S.items():
        b = B[L]; assert b == sorted(b) and ids == sorted(ids), "unsorted ids layer %s" % L
        pos = {e: i for i, e in enumerate(b)}; miss = [e for e in ids if e not in pos]
        assert not miss, "layer %s: %d ids not in the big set" % (L, len(miss))
        out[L] = [pos[e] for e in ids]
    return dict(K=small["K"], ne=big["K"], layers=out, parent_ne=big["ne"])
def mk(cen, lay, od, kb, ks):
    def one(k):
        p = os.path.join(od, "sel_K%d.json" % k); P.sel(cen, lay, k, p, set()); return json.load(open(p))
    big = one(kb)
    for k in ks:
        s = sub(big, one(k)); json.dump(s, open(os.path.join(od, "sub_K%d.json" % k), "w"))
        print("SUB OK K%d in K%d | layers %d" % (k, kb, len(s["layers"])))
    print("MK OK")
def tid(a, b):
    A = P.parse(a); B = P.parse(b); na = P.ekey(A)[2]; nb = P.ekey(B)[2]
    tb = {t["n"]: t for t in B["T"]}; n = 0; mib = 0.0
    with open(a, "rb") as fa, open(b, "rb") as fb:
        for t in A["T"]:
            if P.kind(t, na)[0] is not None: continue
            u = tb.get(t["n"]); assert u is not None, "missing " + t["n"]
            assert u["dims"] == t["dims"] and u["ty"] == t["ty"], "dims/type " + t["n"]
            assert P.sha(fa, A["ds"] + t["off"], t["nb"]) == P.sha(fb, B["ds"] + u["off"], u["nb"]), "bytes " + t["n"]
            n += 1; mib += t["nb"] / 1048576.0
    nx = sum(1 for t in B["T"] if P.kind(t, nb)[0] is None); assert nx == n, "non-expert count %d vs %d" % (n, nx)
    print("TID OK %d trunk tensors %.1f MiB sha-identical | experts %d vs %d" % (n, mib, na, nb))
def toy(path, ne, rnd):
    T = [("tok.weight", [32, 4], 0), ("blk.3.ffn_gate_inp.weight", [8, ne], 0), ("blk.3.exp_probs_b.bias", [ne], 0), ("blk.3.ffn_up_exps.weight", [32, 2, ne], 39),
         ("blk.3.ffn_down_exps.weight", [64, 1, ne], 39), ("blk.3.attn_q.weight", [32, 2], 30), ("blk.3.attn_k.weight", [32, 2], 8)]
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
    d = tempfile.mkdtemp(); rnd = random.Random(5); ne = 16
    try:
        src = os.path.join(d, "src.gguf"); toy(src, ne, rnd)
        big = sorted(rnd.sample(range(ne), 12)); small = sorted(rnd.sample(big, 10))
        jb = dict(K=12, ne=ne, layers={"3": big}); js = dict(K=10, ne=ne, layers={"3": small}); su = sub(jb, js)
        pb, ps, pu = (os.path.join(d, x) for x in ("b.json", "s.json", "u.json"))
        json.dump(jb, open(pb, "w")); json.dump(js, open(ps, "w")); json.dump(su, open(pu, "w"))
        gb, s1, s2 = (os.path.join(d, x) for x in ("b.gguf", "s1.gguf", "s2.gguf"))
        P.prune(src, pb, gb); P.prune(src, ps, s1); P.prune(gb, pu, s2); P.verify(gb, s2, pu)
        assert open(s1, "rb").read() == open(s2, "rb").read(), "direct K10 != K12 -> sub K10"
        tid(src, gb); tid(s1, gb)
        G = P.parse(gb); t = [x for x in G["T"] if x["n"] == "blk.3.attn_q.weight"][0]; bad = os.path.join(d, "bad.gguf"); shutil.copy(gb, bad)
        with open(bad, "r+b") as f: f.seek(G["ds"] + t["off"] + 5); c = f.read(1); f.seek(-1, 1); f.write(bytes([c[0] ^ 1]))
        try: tid(src, bad); ok1 = False
        except AssertionError: ok1 = True
        try: sub(jb, dict(K=10, ne=ne, layers={"3": sorted(set(range(ne)) - set(big))[:4] + small[:6]})); ok2 = False
        except AssertionError: ok2 = True
        assert ok1 and ok2, "tamper %s nonsubset %s" % (ok1, ok2)
        print("SELFTEST OK (sub-prune byte-identical to direct prune, tid + tamper, non-subset rejected)")
    finally: shutil.rmtree(d, ignore_errors=True)
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "selftest": selftest()
    elif a[0] == "mk": mk(a[1], a[2], a[3], int(a[4]), [int(x) for x in a[5:]])
    elif a[0] == "tid": tid(a[1], a[2])
    else: sys.exit("usage")
