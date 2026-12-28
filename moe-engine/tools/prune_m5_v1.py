#!/usr/bin/env python3
# prune_m5_v1.py (H733, agent gemm, by obl1vn, GPL-3.0) - Mistral 5 Nano (NemoChonk) STATIC expert-subset GGUF (STEP 3.2 / Q8_0-trunk KLD):
#   based on prune_v1.py (H713); NemoChonk: per MoE layer slice ffn_up_exps / ffn_down_exps (last dim), ffn_gate_inp rows (F32 [n_embd, ne]),
#   exp_probs_b.bias ([ne]); expert_count := K (same K every layer, incl. MTP block 40). Sigmoid router + score bias: picking top-10 among the
#   kept experts == the full model with the other experts' scores at -inf (exact static mask). Everything else is copied byte-exact.
#   sel CEN_DIR LAYERCSV K OUT.json [sid,...]  -> top-K per MoE layer by census routing weight (all rows of the given / all sessions);
#                                                MTP layer 40 gets the top-K of layer 37's ranking (no census for MTP; label it)
#   cover CEN_DIR LAYERCSV OUT.json sid,...    -> union of census top-16 (biased) per layer over the given sessions, padded to K = max union
#                                                with the next experts by weight (for the Q8_0-trunk TF KLD; exact while picks stay inside)
#   prune SRC SEL.json OUT.gguf               -> sliced GGUF; verify SRC OUT SEL.json -> exact byte checks; selftest
import sys, os, re, struct, json, hashlib, random, tempfile
SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
TT = {0: (1, 4), 1: (1, 2), 8: (32, 34), 30: (1, 2), 39: (32, 17), 2: (32, 18)}
REX = re.compile(r"^blk\.(\d+)\.ffn_(up|down)_exps\.weight$"); RGI = re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.weight$"); RPB = re.compile(r"^blk\.(\d+)\.exp_probs_b\.bias$")
CH = 64 << 20
def rd(f, fmt): return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))
def rs(f): n, = rd(f, "Q"); return f.read(n).decode("utf-8", "replace")
def skipv(f, t):
    if t in SC: f.seek(struct.calcsize(SC[t]), 1); return
    if t == 8: n, = rd(f, "Q"); f.seek(n, 1); return
    if t == 9:
        at, n = rd(f, "IQ")
        for _ in range(n): skipv(f, at)
        return
    raise ValueError("kv type %d" % t)
def al_up(x, a): return (x + a - 1) // a * a
def nbytes(ty, d):
    be, bb = TT[ty]; n = 1
    for x in d: n *= x
    assert n % be == 0; return n // be * bb
def parse(p):
    with open(p, "rb") as f:
        assert f.read(4) == b"GGUF"; v, nt, nkv = rd(f, "IQQ"); kv = []; al = 32
        for _ in range(nkv):
            s0 = f.tell(); k = rs(f); t, = rd(f, "I"); vpos = f.tell()
            if t in SC: val = rd(f, SC[t])[0]
            else: skipv(f, t); val = None
            if k == "general.alignment": al = val
            kv.append((k, t, val, s0, f.tell()))
        T = []
        for _ in range(nt):
            n = rs(f); nd, = rd(f, "I"); d = rd(f, "Q" * nd); ty, off = rd(f, "IQ"); T.append(dict(n=n, dims=list(d), ty=ty, off=off, nb=nbytes(ty, d)))
        ds = al_up(f.tell(), al)
    return dict(v=v, kv=kv, T=T, al=al, ds=ds)
def kind(t, ne):
    for rx, k in ((REX, "x"), (RGI, "g"), (RPB, "b")):
        m = rx.match(t["n"])
        if m:
            L = int(m.group(1))
            if k == "x": assert t["dims"][-1] == ne, t["n"]
            if k == "g": assert t["ty"] == 0 and len(t["dims"]) == 2 and t["dims"][1] == ne, t["n"]
            if k == "b": assert t["ty"] == 0 and t["dims"] == [ne], t["n"]
            return k, L
    assert not re.search(r"_exps|exp_probs|gate_inp", t["n"]), "unknown expert tensor %s" % t["n"]
    return None, -1
def newsize(t, ne, K):
    k, _ = kind(t, ne)
    if k == "x": return t["nb"] // ne * K
    if k == "g": return t["dims"][0] * 4 * K
    if k == "b": return 4 * K
    return t["nb"]
def ekey(G):
    ks = [x for x in G["kv"] if x[0].endswith(".expert_count")]; assert len(ks) == 1; return ks[0]
def copyr(fi, fo, off, n):
    fi.seek(off)
    while n > 0:
        b = fi.read(min(CH, n)); assert b, "short read"; fo.write(b); n -= len(b)
def ids_of(S, L):
    v = S["layers"].get(str(L)); assert v is not None and len(v) == S["K"] and len(set(v)) == S["K"], "sel layer %d" % L; return v
def prune(src, selp, out):
    S = json.load(open(selp)); K = S["K"]; G = parse(src); k = ekey(G); ne = k[2]; assert ne == S["ne"] and 10 <= K <= ne
    assert not os.path.exists(out), "exists: " + out
    T = G["T"]; noff = []; o = 0
    for t in T: o = al_up(o, G["al"]); noff.append(o); o += newsize(t, ne, K)
    tmp = out + ".part"
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        fo.write(b"GGUF" + struct.pack("<IQQ", G["v"], len(T), len(G["kv"])))
        for (kk, ty, x, s0, s1) in G["kv"]:
            if kk == k[0]: b = kk.encode(); fo.write(struct.pack("<Q", len(b)) + b + struct.pack("<I", ty) + struct.pack("<" + SC[ty], K))
            else: fi.seek(s0); fo.write(fi.read(s1 - s0))
        for t, no in zip(T, noff):
            b = t["n"].encode(); d = list(t["dims"]); kd, _ = kind(t, ne)
            if kd == "x": d[-1] = K
            if kd == "g": d[1] = K
            if kd == "b": d[0] = K
            fo.write(struct.pack("<Q", len(b)) + b + struct.pack("<I", len(d)) + struct.pack("<" + "Q" * len(d), *d) + struct.pack("<IQ", t["ty"], no))
        ds = al_up(fo.tell(), G["al"]); fo.write(b"\0" * (ds - fo.tell()))
        for t, no in zip(T, noff):
            fo.write(b"\0" * (ds + no - fo.tell())); assert fo.tell() == ds + no
            kd, L = kind(t, ne); base = G["ds"] + t["off"]
            if kd is None: copyr(fi, fo, base, t["nb"]); continue
            pe = {"x": t["nb"] // ne, "g": t["dims"][0] * 4, "b": 4}[kd]
            for e in ids_of(S, L): copyr(fi, fo, base + e * pe, pe)
        fo.flush(); os.fsync(fo.fileno())
    os.replace(tmp, out); print("PRUNE OK %s K %d MiB %d" % (out, K, os.path.getsize(out) >> 20))
def sha(f, off, n):
    h = hashlib.sha256(); f.seek(off)
    while n > 0: b = f.read(min(CH, n)); h.update(b); n -= len(b)
    return h.hexdigest()
def verify(src, out, selp, full=False):
    S = json.load(open(selp)); K = S["K"]; G = parse(src); O = parse(out); ne = ekey(G)[2]; assert ekey(O)[2] == K
    assert [t["n"] for t in G["T"]] == [t["n"] for t in O["T"]], "tensor order"
    assert [x[0] for x in G["kv"]] == [x[0] for x in O["kv"]], "kv keys"
    rnd = random.Random(7); nx = ns = 0
    with open(src, "rb") as fa, open(out, "rb") as fb:
        for a, b in zip(G["T"], O["T"]):
            kd, L = kind(a, ne); ba = G["ds"] + a["off"]; bb = O["ds"] + b["off"]
            if kd is None:
                assert a["dims"] == b["dims"] and a["ty"] == b["ty"]
                if full or a["nb"] <= (64 << 20): assert sha(fa, ba, a["nb"]) == sha(fb, bb, b["nb"]), "trunk bytes " + a["n"]; ns += 1
                continue
            pe = {"x": a["nb"] // ne, "g": a["dims"][0] * 4, "b": 4}[kd]; ids = ids_of(S, L)
            js = range(K) if (kd != "x" or full) else rnd.sample(range(K), 3)
            for j in js: assert sha(fa, ba + ids[j] * pe, pe) == sha(fb, bb + j * pe, pe), "slice %s j %d" % (a["n"], j); nx += 1
    print("VERIFY OK %s K %d | trunk tensors hashed %d | expert/router slices hashed %d" % (os.path.basename(out), K, ns, nx))
def cen_rows(cd, sids):
    import array
    for fn in sorted(os.listdir(cd)):
        if not fn.endswith(".bin"): continue
        if sids and int(fn[:-4]) not in sids: continue
        with open(os.path.join(cd, fn), "rb") as f:
            while True:
                h = f.read(32)
                if not h: break
                mg, sid, turn, kd, n, nl, nu, nk = struct.unpack("<8i", h)
                ids = array.array("h"); ids.frombytes(f.read(2 * n * nl * nu)); tid = array.array("h"); tid.frombytes(f.read(2 * n * nl * nk)); tp = array.array("f"); tp.frombytes(f.read(4 * n * nl * nk))
                yield n, nl, nu, nk, tid, tp
def sel(cd, lay, K, out, sids, cover=False):
    L = [int(x) for x in lay.split(",")]; ne = 512; W = [[0.0] * ne for _ in L]; U = [set() for _ in L]
    for n, nl, nu, nk, tid, tp in cen_rows(cd, sids):
        assert nl == len(L)
        for r in range(n):
            for l in range(nl):
                b = (r * nl + l) * nk; s = sum(max(tp[b + k], 0.0) for k in range(nu)) or 1.0
                for k in range(nu): W[l][tid[b + k]] += max(tp[b + k], 0.0) / s
                if cover:
                    for k in range(nk): U[l].add(tid[b + k])
    rank = [sorted(range(ne), key=lambda e: (-W[l][e], e)) for l in range(len(L))]
    if cover: K = max(len(u) for u in U)
    lays = {}
    for i, l in enumerate(L):
        ids = sorted(U[i]) if cover else []
        for e in rank[i]:
            if len(ids) >= K: break
            if e not in ids: ids.append(e)
        lays[str(l)] = sorted(ids)
    lays["40"] = sorted(rank[-1][:K])   # MTP block: no census -> layer 37 ranking (labelled)
    tot = [sum(W[i][e] for e in lays[str(l)]) / max(1e-12, sum(W[i])) for i, l in enumerate(L)]
    json.dump(dict(K=K, ne=ne, layers=lays, cover=cover, sids=sorted(sids)), open(out, "w"))
    print("SEL OK K %d layers %d | in-sample routing weight covered mean %.4f min %.4f%s" % (K, len(L), sum(tot) / len(tot), min(tot),
          (" | union top-16 per layer min %d max %d" % (min(len(u) for u in U), max(len(u) for u in U))) if cover else ""))
def selftest():
    d = tempfile.mkdtemp(); src = os.path.join(d, "a.gguf"); ne = 12; K = 10; rnd = random.Random(1)
    T = [("tok.weight", [32, 4], 0), ("blk.3.ffn_gate_inp.weight", [8, ne], 0), ("blk.3.exp_probs_b.bias", [ne], 0), ("blk.3.ffn_up_exps.weight", [32, 2, ne], 39),
         ("blk.3.ffn_down_exps.weight", [64, 1, ne], 39), ("blk.3.attn_q.weight", [32, 2], 30)]
    kvb = b""; kvs = [("general.architecture", 8, "nemochonk"), ("nemochonk.expert_count", 4, ne), ("general.alignment", 4, 32)]
    for k, t, v in kvs:
        kb = k.encode(); kvb += struct.pack("<Q", len(kb)) + kb + struct.pack("<I", t)
        kvb += (struct.pack("<Q", len(v)) + v.encode()) if t == 8 else struct.pack("<I", v)
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(T), len(kvs)) + kvb; offs = []; o = 0
    for n, dm, ty in T: o = al_up(o, 32); offs.append(o); o += nbytes(ty, dm)
    for (n, dm, ty), of in zip(T, offs): nb = n.encode(); hdr += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dm)) + struct.pack("<" + "Q" * len(dm), *dm) + struct.pack("<IQ", ty, of)
    ds = al_up(len(hdr), 32); data = bytearray(o)
    for i in range(o): data[i] = rnd.randrange(256)
    open(src, "wb").write(hdr + b"\0" * (ds - len(hdr)) + bytes(data))
    ids = sorted(rnd.sample(range(ne), K)); sp = os.path.join(d, "s.json"); json.dump(dict(K=K, ne=ne, layers={"3": ids}), open(sp, "w"))
    out = os.path.join(d, "o.gguf"); prune(src, sp, out); verify(src, out, sp, full=True)
    G = parse(src); O = parse(out); t = [x for x in O["T"] if x["n"] == "blk.3.exp_probs_b.bias"][0]; s = [x for x in G["T"] if x["n"] == "blk.3.exp_probs_b.bias"][0]
    with open(out, "rb") as fo, open(src, "rb") as fs:
        fo.seek(O["ds"] + t["off"]); a = fo.read(4 * K); fs.seek(G["ds"] + s["off"]); b = fs.read(4 * ne)
    assert a == b"".join(b[4 * e: 4 * e + 4] for e in ids) and ekey(O)[2] == K
    print("SELFTEST OK (toy 12 -> 10 experts, exps/gate_inp/probs_b slices + trunk exact)")
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "selftest": selftest()
    elif a[0] == "sel": sel(a[1], a[2], int(a[3]), a[4], set(int(x) for x in a[5].split(",")) if len(a) > 5 else set())
    elif a[0] == "cover": sel(a[1], a[2], 0, a[3], set(int(x) for x in a[4].split(",")), cover=True)
    elif a[0] == "prune": prune(a[1], a[2], a[3])
    elif a[0] == "verify": verify(a[1], a[2], a[3])
    else: sys.exit("usage")
