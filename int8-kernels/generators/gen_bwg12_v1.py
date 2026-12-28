#!/usr/bin/env python3
# gen_bwg12_v1.py - H263 (agent gemm, by obl1vn, GPL-3.0): 12-MAC BIG-WG r0 W SHARING (H261 n4d mechanism) with ONE K body, on wm and on g2x (66-term chains).
# Why (M): H261 n4d (512 thr = 4 consecutive wm WGs, same nbw, W rows shared in K$ by 4 co-resident waves) = 0.9307x wm, 12-MAC best 94.6 TOPS; but n4d was made from
#   gen_stw_v1 m22d (two IDENTICAL K bodies under if(fol)) -> double code. H256 g2x (66-term chains + per-token X bases) = 0.9874x wm at V112 w9. Pre-registered H262 rule
#   (8-MAC big-WG closed) -> next = 12-MAC n4d + g2x. This generator replaces ONLY the wm mapping block of a wm-mapped shader (wm itself, or gen_lc2_v1 g2x) with the
#   gen_stn_v1 NH mapping WITHOUT the follower flag / second body: WG = NH consecutive old wm WGs (owg = WG*NH + HF; nested HF / RB loops; tl = tid & 31).
# Exactness: same tiles, same code per tile -> y md5 must == the input's md5 (wm 3d3533d5c2f3, g2x ef3ea14e7b7f).
# usage: gen_bwg12_v1.py WM_MAPPED_CASE_DIR OUT_CASE_DIR NH   (NH 2 -> 256 thr, 1376 WGs; NH 4 -> 512 thr, 688 WGs)
import os, sys
src, out, NH = sys.argv[1], sys.argv[2], int(sys.argv[3])
assert NH in (2, 4)
S = open(os.path.join(src, 'gemm.comp')).read()
L = S.split('\n')
OLD = ['    const int ks = int(gl_WorkGroupID.x) / 2752, wid = int(gl_WorkGroupID.x) % 2752;',
       '    const int rs = wid / 688, rr = wid % 688, tc = rr / 128;',
       '    int nbw, mb;',
       '    if (tc < 5) { const int inner = rr % 128; nbw = rs * 16 + inner / 8; mb = tc * 8 + inner % 8; }',
       '    else { const int inner = rr - 640; nbw = rs * 16 + inner / 3; mb = 40 + inner % 3; }',
       '    const int tid = int(gl_LocalInvocationIndex);',
       '    const int myrb = (tid >> 5) % 4, tl = (tid >> 5) / 4 * 32 + (tid & 31);',
       '    const int m0 = mb * 96 + tl;',
       '    for (int RB = 0; RB < 4; RB++) { if (RB == myrb) {',
       '    const int nb = nbw * 4 + RB;']
XTS = '    const int xts = 352 * int(gl_NumWorkGroups.y);   // H254/H256: = 352 (dispatch y = 1), opaque to the compiler (by obl1vn)'
a = L.index(OLD[0])
xts = L[a + 6] == XTS            # g2x / u2x: xts line sits right after the tid line
blk = L[a:a + 6] + L[a + 7:a + 11] if xts else L[a:a + 10]
assert blk == OLD, 'mapping block not wm form'
n_old = 11 if xts else 10
NEW = ['    const int tid = int(gl_LocalInvocationIndex);'] + ([XTS] if xts else []) + [
       f'    for (int HF = 0; HF < {NH}; HF++) {{ if (HF == (tid >> 7)) {{   // H263 gen_bwg12_v1: {NH} consecutive old wm WGs per WG, nested HF/RB loops, ONE K body (by obl1vn)',
       f'    const int owg = int(gl_WorkGroupID.x) * {NH} + HF;',
       '    const int ks = owg / 2752, wid = owg % 2752;',
       '    const int rs = wid / 688, rr = wid % 688, tc = rr / 128;',
       '    int nbw, mb;',
       '    if (tc < 5) { const int inner = rr % 128; nbw = rs * 16 + inner / 8; mb = tc * 8 + inner % 8; }',
       '    else { const int inner = rr - 640; nbw = rs * 16 + inner / 3; mb = 40 + inner % 3; }',
       '    const int myrb = (tid >> 5) % 4, tl = (tid & 31);',
       '    const int m0 = mb * 96 + tl;',
       '    for (int RB = 0; RB < 4; RB++) { if (RB == myrb) {',
       '    const int nb = nbw * 4 + RB;']
L = L[:a] + NEW + L[a + n_old:]
e = len(L) - 1
while L[e].strip() == '': e -= 1
assert L[e] == '}' and L[e - 1] == '    } }', (L[e - 1], L[e])
L.insert(e, '    } }   // H263 HF if/for')
ls = [i for i, l in enumerate(L) if l == 'layout(local_size_x = 128) in;']; assert len(ls) == 1
L[ls[0]] = f'layout(local_size_x = {128 * NH}) in;'
assert sum(l.count('gl_WorkGroupID') for l in L) == 1
assert sum(l.count('tid >> 5') for l in L) == 1 + 0 and sum(l.count('(tid >> 7)') for l in L) == 1

# python mirror (= gen_stn_v1): coverage once, W-row sharing per WG
def old_map(owg):
    ks, wid = divmod(owg, 2752); rs, rr = divmod(wid, 688); tc = rr // 128
    if tc < 5: inner = rr % 128; nbw = rs * 16 + inner // 8; mb = tc * 8 + inner % 8
    else: inner = rr - 640; nbw = rs * 16 + inner // 3; mb = 40 + inner % 3
    return nbw, mb, rr
G = 2752 // NH; cnt = {}; shared = 0
for j in range(G):
    hv = [old_map(j * NH + HF) for HF in range(NH)]
    for nbw, mb, rr in hv:
        for RB in range(4):
            t = (nbw * 4 + RB, mb); cnt[t] = cnt.get(t, 0) + 1
    if len({h[0] for h in hv}) == 1: shared += 1
    if hv[0][2] < 640: assert len({h[0] for h in hv}) == 1 and [h[1] for h in hv] == list(range(hv[0][1], hv[0][1] + NH)), (j, hv)
assert set(cnt) == {(nb, mb) for nb in range(256) for mb in range(43)} and all(v == 1 for v in cnt.values()), 'coverage'
assert shared == {2: 1344, 4: 640}[NH], shared
L.insert(1, f'// H263 gen_bwg12_v1.py (by obl1vn): {128 * NH}-thread WG = {NH} consecutive old wm WGs (nested HF/RB loops, ONE K body; W rows shared by {NH} waves per '
         f'row block in {shared}/{G} WGs, X shared by the 4 waves of each half); only the mapping changed vs the input')
S2 = '\n'.join(L)
for t in ('sdot(', 'X3[', 'float16_t(float(', 'Y['): assert S2.count(t) == S.count(t), t
assert S2.count('{') == S2.count('}'), (S2.count('{'), S2.count('}'))
os.makedirs(out, exist_ok=True)
open(os.path.join(out, 'gemm.comp'), 'w').write(S2)
for f in ('b0.bin', 'b1.bin'):
    p = os.path.join(out, f)
    if os.path.lexists(p): os.remove(p)
    os.symlink(os.path.realpath(os.path.join(src, f)), p)
open(os.path.join(out, 'wg.txt'), 'w').write(f'{G} {128 * NH}\n')
mt = open(os.path.join(src, 'meta.txt')).read().strip().replace('groups=2752', f'groups={G}')
assert f'groups={G}' in mt
open(os.path.join(out, 'meta.txt'), 'w').write(mt + f' BWG12=NH{NH}{"x" if xts else ""}\n')
print(f'gen_bwg12_v1: {out}: NH {NH}, {G} WGs x {128 * NH} thr, one body, xts {xts}, every tile once, W-row sharing in {shared}/{G} WGs, sdot {S2.count("sdot(") - 1}')
