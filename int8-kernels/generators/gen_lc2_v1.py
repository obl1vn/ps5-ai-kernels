#!/usr/bin/env python3
# gen_lc2_v1.py - H256 (agent gemm, by obl1vn, GPL-3.0): 200-TOPS lever (3) "longer chains" on the CURRENT 12-MAC best wm (w3h + H255 W mask),
# combined with lever (1)'s X base registers (H254) so the 2-group body has a chance to fit V128 w8 (12-MAC is fastest at w8, H254).
# Modes (each a 2-group K-loop body, hh 0..15, groups h0 = 2hh, h1 = 2hh+1):
#   u2  : body unrolled x2, chains and flushes UNCHANGED (48 chains of 33 terms per group, flush per group; control for the bigger body)
#   g2  : u2 + each output's two 33-term chains merged into ONE 66-term chain (= GS256 int sum), ONE flush with the h0 scale (SX tied per group pair in the data)
#   u2x / g2x : the same with per-token X base registers (gen_xbw_v1 idea: xq{t}_k + j*32 -> immediate offsets)
# u2 on data with SX[h1] == SX[h0] computes the same fp16 flush sequence as wm (h0 then h1) -> EQUIV (likely bit-identical); g2 differs only by fp16 chain rounding.
# usage: gen_lc2_v1.py SRC_CASE_DIR(wm) OUT_CASE_DIR MODE B0T_PATH
import os, re, shutil, sys
src, out, mode, b0t = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
assert mode in ('u2', 'g2', 'u2x', 'g2x')
merge = mode.startswith('g2'); xb = mode.endswith('x')
S = open(os.path.join(src, 'gemm.comp')).read()
assert 'xq0' not in S and 'xts' not in S and 'h0' not in S
L = S.split('\n')
fl = [i for i, l in enumerate(L) if l.strip() == 'for (int hh = ks * 32; hh < (ks + 1) * 32; hh++) {']
assert len(fl) == 1, fl
i0 = fl[0]
assert L[i0 + 1].strip() == '{ const int h = hh * 1 + 0;'
j = i0 + 2
while not (L[j].strip() == '}' and L[j + 1].strip() == '}'): j += 1
body = L[i0 + 2:j]
WQ = re.compile(r'^\s*const int wq = \(\(nb \* 32 \+ h\) \* 576\) & 0x7FFFFF;')
wql = [l for l in body if WQ.match(l)]; assert len(wql) == 1
gl = [l for l in body if l.strip() == 'const int g = h / 1;']; assert len(gl) == 1
XL = re.compile(r'^\s*const ivec3 (x[abc]\d+) = X3\[\(\(h \* 129 \+ mb \* 3 \+ ([012])\) \* 11 \+ (\d+)\) \* 32 \+ \(tid & 31\)\];$')
xl = [l for l in body if XL.match(l)]; assert len(xl) == 33
CH = re.compile(r'^\s*int (i[abc]\d+) = (.*);$')
chl = [l for l in body if CH.match(l)]; assert len(chl) == 48
SXL = re.compile(r'^\s*const float (sx[abc]) = SX\[g \* 4128 \+ m0 \+ (\d+)\] \* 0\.00390625;$')
sxl = [l for l in body if SXL.match(l)]; assert len(sxl) == 3
FL = re.compile(r'^\s*(f[abc]\d+) = float16_t\(float\(\1\) \+ float\((i[abc]\d+)\) \* (sx[abc])\);$')
fll = [l for l in body if FL.match(l)]; assert len(fll) == 48
assert len(body) == 1 + 1 + 33 + 48 + 3 + 48, len(body)
# body order: wq, g, 33 X, 48 chains, then (sx, 16 flushes) x 3
assert WQ.match(body[0]) and body[1].strip() == 'const int g = h / 1;'
ind = '        '
def sfx(text, k):   # rename per-group names: x[abc]N, i[abc]N, sx[abc], wq, g
    text = re.sub(r'\b(x[abc]\d+)\b', lambda m: f'{m.group(1)}_{k}', text)
    text = re.sub(r'\b(i[abc]\d+)\b', lambda m: f'{m.group(1)}_{k}', text)
    text = re.sub(r'\b(sx[abc])\b', lambda m: f'{m.group(1)}_{k}', text)
    text = re.sub(r'\bwq\b', f'wq_{k}', text)
    return text
def xload(l, k):
    m = XL.match(l); nm, t, jj = m.group(1), m.group(2), int(m.group(3))
    if xb: return f'{ind}const ivec3 {nm}_{k} = X3[xq{t}_{k} + {jj * 32}];'
    return f'{ind}const ivec3 {nm}_{k} = X3[((h{k} * 129 + mb * 3 + {t}) * 11 + {jj}) * 32 + (tid & 31)];'
nb = []
nb.append(f'      {{ const int h0 = hh * 2 + 0, h1 = hh * 2 + 1;   // H256 gen_lc2_v1 mode {mode}: 2 quant groups per K step (by obl1vn)')
nb.append(f'{ind}const int wq_0 = ((nb * 32 + h0) * 576) & 0x7FFFFF;')
nb.append(f'{ind}const int wq_1 = wq_0 + 576;')
if xb:
    for k in (0, 1):
        nb.append(f'{ind}const int xq0_{k} = (h{k} * 129 + mb * 3) * 352 + (tid & 31), xq1_{k} = xq0_{k} + xts, xq2_{k} = xq1_{k} + xts;')
for k in (0, 1):
    for l in xl: nb.append(xload(l, k))
if merge:
    for l in chl:
        m = CH.match(l); nm, rhs = m.group(1), m.group(2)
        nb.append(f'{ind}int {nm} = {sfx(rhs, 0)} + {sfx(rhs, 1)};')
    for l in body[83:]:
        nb.append(l.replace('SX[g * 4128', 'SX[h0 * 4128'))
else:
    for k in (0, 1):
        for l in chl: nb.append(sfx(l, k))
    for k in (0, 1):
        for l in body[83:]: nb.append(sfx(l, k).replace('SX[g * 4128', f'SX[h{k} * 4128'))
L2 = L[:i0] + ['    for (int hh = ks * 16; hh < (ks + 1) * 16; hh++) {'] + nb + L[j:]
if xb:
    a1 = [i for i, l in enumerate(L2) if l == '    const int tid = int(gl_LocalInvocationIndex);']; assert len(a1) == 1
    L2.insert(a1[0] + 1, '    const int xts = 352 * int(gl_NumWorkGroups.y);   // H254/H256: = 352 (dispatch y = 1), opaque to the compiler (by obl1vn)')
L2.insert(1, f'// H256 gen_lc2_v1.py (by obl1vn) mode {mode}: 2 quant groups per K step' + (' + 66-term chains (one flush per 2 groups, SX of h0; data has SX tied per pair)' if merge else ' (chains/flushes unchanged)') + (' + per-token X bases' if xb else ''))
S2 = '\n'.join(L2)
n_sd = S.count('sdot('); n_sd2 = S2.count('sdot(')
assert n_sd2 == 2 * (n_sd - 1) + 1, (n_sd, n_sd2)   # 1 = the declaration
assert S2.count('X3[') == 1 + 66
assert S2.count('float16_t(float(') == (48 if merge else 96)
os.makedirs(out, exist_ok=True)
open(os.path.join(out, 'gemm.comp'), 'w').write(S2)
for f, tgt in (('b0.bin', os.path.realpath(b0t)), ('b1.bin', os.path.realpath(os.path.join(src, 'b1.bin')))):
    p = os.path.join(out, f)
    if os.path.lexists(p): os.remove(p)
    os.symlink(tgt, p)
shutil.copy(os.path.join(src, 'meta.txt'), os.path.join(out, 'meta.txt'))
print(f'gen_lc2_v1: {out} mode {mode}: sdot {n_sd2 - 1}, X loads 66, flush lines {S2.count("float16_t(float(")}, b0 -> {b0t}')
