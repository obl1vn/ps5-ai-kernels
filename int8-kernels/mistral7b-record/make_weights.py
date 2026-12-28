#!/usr/bin/env python3
"""Converts the public Mistral-7B-Instruct-v0.3 Q4_0 GGUF into the int8 files the kernels read.
usage: make_weights.py MODEL.gguf OUT_DIR
Needs numpy and about 8 GB of disk. Every weight file is checked against the MD5 of the one used in my runs."""
import hashlib, os, re, sys
import numpy as np
import gguf_read as gg
here = os.path.dirname(os.path.abspath(__file__)); src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
K, NF, R, MP = 4096, 14336, 16, 4128; COMP = 0.0015
SHAPE = {"wqkv": ("qkv", 32, 6144), "wo": ("attn_out", 32, 4096), "wgu": ("gate_up", 32, 28672), "wdn9": ("down", 112, 4096)}
def offsets(shader):
    """Reads where each weight word sits in a 576-word block from the kernel itself."""
    t = open(os.path.join(here, "shaders", shader + ".comp")).read(); o = np.full((R, 33), -1, np.int64)
    term = re.compile(r"sdot\(x[a-d](\d+)_([01])\.([xyz]), WD\[wq_\2 \+ (\d+)\], 0\)")
    for r in range(R):
        ts = term.findall(re.search(r"^        int ia%d = (.*);$" % r, t, re.M).group(1)); assert len(ts) in (33, 66), (shader, r, len(ts))
        for j, g, c, w in ts:
            d = int(j) * 3 + "xyz".index(c); assert o[r, d] in (-1, int(w)); o[r, d] = int(w)
    assert (o >= 0).all() and o.max() < 576; return o
def pack(a):
    a = a.astype(np.int64) & 255; v = a[..., 0] | a[..., 1] << 8 | a[..., 2] << 16 | a[..., 3] << 24
    return np.where(v >= 1 << 31, v - (1 << 32), v).astype("<i4")
def convert(W, groups, off, pad=0):
    """One int8 scale per output row, then the packed 3-word layout the kernels use."""
    n, k = W.shape; words, scales = [], []
    for i in range(0, n, 2048):   # in steps, to keep memory use low
        w = W[i:i + 2048]; m = len(w); s = (np.abs(w).max(axis=1) / 127).astype(np.float32); s[s == 0] = 1
        q = pack(np.clip(np.rint(w / s[:, None]), -127, 127).reshape(m, k // 4, 4)).reshape(m // R, R, groups, 32)
        o = np.zeros((m // R, groups, 576), "<i4")
        for r in range(R): o[:, :, off[r, :32]] = q[:, r]
        o = o.reshape(m // R, groups * 576)
        if pad: o = np.concatenate([o, np.zeros((m // R, pad), "<i4")], axis=1)   # keeps rows out of the same cache lines
        words.append(o.tobytes()); scales.append((s * np.float32(1 + COMP)).astype("<f4").tobytes())
    return b"".join(words + scales)
def main():
    g = gg.GGUF(src); md5 = dict(reversed(l.split()) for l in open(os.path.join(here, "weights_md5.txt"))); bad = 0
    off = {f: offsets(s) for f, (s, _, _) in SHAPE.items()}
    for L in range(32):
        d = os.path.join(out, "l%d" % L); os.makedirs(d, exist_ok=True); b = "blk.%d." % L
        g.get(b + "attn_norm.weight").astype("<f4").tofile(d + "/gam1.bin"); g.get(b + "ffn_norm.weight").astype("<f4").tofile(d + "/gam2.bin")
        def weight(f):
            if f == "wqkv": return np.concatenate([g.get(b + "attn_%s.weight" % x) for x in "qkv"])
            if f == "wo": return g.get(b + "attn_output.weight")
            if f == "wdn9": return g.get(b + "ffn_down.weight")
            return np.stack([g.get(b + "ffn_%s.weight" % x).reshape(NF // 8, 8, K) for x in ("gate", "up")], axis=1).reshape(2 * NF, K)
        for f, (_, groups, _) in SHAPE.items():
            data = convert(weight(f), groups, off[f], 576 if f == "wdn9" else 0); open("%s/%s.bin" % (d, f), "wb").write(data)
            if hashlib.md5(data).hexdigest()[:12] != md5["w/l%d/%s.bin" % (L, f)]: bad += 1; print("DIFFERENT from my file: layer", L, f)
        print("layer", L, "done", flush=True)
    g.get("token_embd.weight").astype("<f2").tofile(out + "/emb16.bin")
    np.ascontiguousarray(g.get("output.weight").T).astype("<f2").tofile(out + "/wout16t.bin")
    g.get("output_norm.weight").astype("<f4").tofile(out + "/gout.bin")
    ang = np.arange(MP, dtype=np.float64)[:, None] * (1e6 ** (-np.arange(0, 128, 2, dtype=np.float64) / 128))[None, :]
    np.stack([np.cos(ang), np.sin(ang)], axis=2).astype("<f4").tofile(out + "/rope.bin")
    open(out + "/dummy.bin", "wb").write(bytes(16))
    print("ALL 128 WEIGHT FILES MATCH" if not bad else "%d files differ: is this the same Q4_0 model file?" % bad)
if __name__ == "__main__": main()
