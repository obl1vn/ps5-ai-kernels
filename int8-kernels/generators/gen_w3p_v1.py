#!/usr/bin/env python3
# gen_w3p_v1.py - H134: dense PACKED 3-dword weight triples for the 12-MAC GEMM family (5 triples per 16-dword chunk, never straddling).
# Agent gemm, by obl1vn (GPL-3.0).
# Why: H132 (dense ivec3 W) broke 132/528 12-MAC ops: the pass's triple_at needs each 3-dword triple (layout-P low [wA0 wA1 wB0] /
#   high [wB2 wB1 wA2]) as comps c..c+2 of ONE merged SMEM def, and the vectorizer cuts at 16-dword boundaries from the block base.
#   H133 (mix: 8 triples + 4 8-MAC pairs) got 0 triples because triple_pair() rejects chains with num_terms % 3 != 0 (pass line 381; 32 terms).
# ONE change vs the source x3 case (H131): W std140 ivec4 WT4 (xyz used, .w = 0 pad) -> scalar int WD[], per (nb,h) block the 176
#   3-dword groups g = (j*8 + p)*2 + half (same j-major order as WT4 index 16j + 2p + half) at dword (g//5)*16 + (g%5)*3, dword 15 of
#   each chunk = 0 -> 36 chunks = 576 dwords per block (x3 704, prod 512). X, chains (33 terms, 11 triples), everything else unchanged.
# Self-checks: every source term matches the layout-P model, W pads zero, no group straddles a 16-dword chunk, 300/300 sampled int dot
#   sums old == new, compile OK.
# usage: gen_w3p_v1.py SRC_X3_CASE OUT_CASE
import os, re, subprocess, sys, numpy as np
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
T = open(src + '/gemm.comp').read()
mw = re.search(r'layout\(std140, binding = 1\) uniform B1 \{ ivec4 WT4\[(\d+)\]; vec4 SW4\[(\d+)\]; \};', T); assert mw, 'B1 decl'
NW, NS = int(mw.group(1)), int(mw.group(2))
NJ, NP = 11, 8                      # 11 triples (33 k-dwords, last = pad) per group, 8 row pairs (16 rows) per (nb, h) block
NG = NJ * NP * 2; NCH = -(-NG // 5); BW = NCH * 16          # 176 groups -> 36 chunks -> 576 dwords per block
assert NW % (NJ * 16) == 0
NB = NW // (NJ * 16)
mq = re.search(r'const int wq = \(nb \* 32 \+ h\) \* 176;', T); assert mq, 'wq line'
cl = re.findall(r'(        int i([abc])(\d+) = (.+?);)\n', T); assert len(cl) == 48, len(cl)
term = re.compile(r'sdot\(x([abc])(\d+)\.([xyz]), WT4\[wq \+ (\d+)\]\.([xyz]), 0\)')
POSA = {0: 0, 1: 1, 2: 5}; POSB = {0: 2, 1: 4, 2: 3}      # position in six = [W(16j+2p).xyz, W(16j+2p+1).xyz]
C = 'xyz'
def goff(g): return (g // 5) * 16 + (g % 5) * 3
for g in range(NG): assert goff(g) // 16 == (goff(g) + 2) // 16, 'straddle'
for line, t, r, body in cl:
    r = int(r); p, e = r // 2, r % 2; tl = term.findall(body); assert len(tl) == 33, (t, r, len(tl))
    for (tt, j, xc, wo, wc) in tl:
        j, wo = int(j), int(wo); c = C.index(xc); assert tt == t
        pos = (POSA if e == 0 else POSB)[c]
        assert wo == 16 * j + 2 * p + pos // 3 and C.index(wc) == pos % 3, ('term model mismatch', t, r, j, xc, wo, wc)
def newterm(m):
    j, wo, wc = int(m.group(2)), int(m.group(4)), C.index(m.group(5))
    jj, rem = wo // 16, wo % 16; p, half = rem // 2, rem % 2; assert jj == j
    return f'sdot(x{m.group(1)}{j}.{m.group(3)}, WD[wq + {goff((j * NP + p) * 2 + half) + wc}], 0)'
T2 = T.replace(mw.group(0), f'layout(scalar, binding = 1) uniform B1 {{ int WD[{NB * BW}]; vec4 SW4[{NS}]; }};')
T2 = T2.replace(mq.group(0), f'const int wq = (nb * 32 + h) * {BW};')
NEW = {}
for line, t, r, body in cl:
    nb_ = term.sub(newterm, body); NEW[(t, int(r))] = nb_
    T2 = T2.replace(line, f'        int i{t}{r} = {nb_};')
assert 'WT4' not in T2
L = T2.split('\n')
L.insert(1, f'// H134 gen_w3p_v1.py (by obl1vn) from {os.path.basename(src)}: dense packed 3-dword W triples, 5 per 16-dword chunk (no straddle); only the W layout changed')
open(out + '/gemm.comp', 'w').write('\n'.join(L))
# ---- repack W
b1 = np.fromfile(os.path.realpath(src + '/b1.bin'), dtype='<i4'); assert b1.size == NW * 4 + NS * 4
W4 = b1[:NW * 4].reshape(NB, NG, 4); assert not W4[..., 3].any(), 'W pad words not zero'
G3 = np.zeros((NB, NCH * 5, 3), dtype='<i4'); G3[:, :NG] = W4[..., :3]
WN = np.zeros((NB, NCH, 16), dtype='<i4'); WN[:, :, :15] = G3.reshape(NB, NCH, 15)
np.concatenate([WN.reshape(-1), b1[NW * 4:]]).astype('<i4').tofile(out + '/b1.bin')
os.symlink(os.path.realpath(src + '/b0.bin'), out + '/b0.bin') if not os.path.lexists(out + '/b0.bin') else None
# ---- sampled exact check: old terms on old buffers == new terms on new buffers (int8x4 dot)
b0 = np.fromfile(os.path.realpath(src + '/b0.bin'), dtype='<i4')
mx = re.search(r'ivec3 X3\[(\d+)\]', T); NX = int(mx.group(1)); Xold = b0[:NX * 3].reshape(NX, 3)
def d4(a, b): return int(np.dot(np.array([a], '<i4').view(np.int8).astype(np.int64), np.array([b], '<i4').view(np.int8).astype(np.int64)))
Wold = b1[:NW * 4].reshape(NW, 4); Wnew = WN.reshape(-1)
NXB = NX // (NJ * 32)
nt = re.compile(r'sdot\(x([abc])(\d+)\.([xyz]), WD\[wq \+ (\d+)\], 0\)')
rng = np.random.default_rng(134); bad = 0
for s in range(300):
    blk, xb, lane = int(rng.integers(NB)), int(rng.integers(NXB)), int(rng.integers(32))
    _, t, r, body = cl[int(rng.integers(48))]
    so = sum(d4(Xold[(xb * NJ + int(j)) * 32 + lane][C.index(xc)], Wold[blk * NJ * 16 + int(wo)][C.index(wc)]) for (tt, j, xc, wo, wc) in term.findall(body))
    sn = sum(d4(Xold[(xb * NJ + int(m.group(2))) * 32 + lane][C.index(m.group(3))], Wnew[blk * BW + int(m.group(4))]) for m in nt.finditer(NEW[(t, int(r))]))
    bad += so != sn
assert bad == 0, f'{bad}/300 sampled dot sums differ'
for f in ('meta.txt', 'wg.txt', 'ref.npy'):
    s_, d_ = src + '/' + f, out + '/' + f
    if os.path.exists(s_) and not os.path.lexists(d_): os.symlink(os.path.realpath(s_), d_)
rc = subprocess.run(['glslangValidator', '--target-env', 'vulkan1.3', '-S', 'comp', '-o', out + '/gemm.spv', out + '/gemm.comp'], capture_output=True, text=True)
print(f'{out}: terms model OK, no straddle, W {NW * 16} -> {NB * BW * 4} B ({NB * BW * 4 / (NW * 16):.3f}x), 300/300 sampled sums exact, compile',
      'OK' if rc.returncode == 0 else 'FAIL\n' + rc.stdout[-1200:] + rc.stderr[-400:])
