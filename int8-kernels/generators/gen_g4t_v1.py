#!/usr/bin/env python3
# gen_g4t_v1.py - H311 (agent gemm, by obl1vn, GPL-3.0): lever "bigger tiles" on the gate/up GEMM best g4s (H294, 113.9 TOPS).
# ONE change vs g4s: T = 3 -> 4 token sets per lane (R = 16 rows unchanged) = 64 chains per wave instead of 48.
#   Why (M, H288 ladder on the same body): W scalar-hit latency 17.3 % + W misses 6.2 % of n4s time; W events per ML op scale 1/T -> T4 = 0.75x W per ML,
#   and each x16 W SGPR slot now feeds 4/3 more ML ops (ring cover ~650 -> ~870 clk). X per ML (1/R) unchanged. Never measured on the 12-MAC n4s body
#   (H193 T4 R12 kept 48 chains = X/ML x1.33; it lost on X). Also: mb tile 96 -> 128 tokens = 32 mb exactly (no M padding tail: T3 computes 4128 tokens for 4096).
# Mapping: per rs (16 nbw of 64 rows) 4 x 128 old WGs (tc = rr / 128 < 4, no tail); the 4 HF of every 512-thr WG share nbw (100 %; g4s 640/688).
# Text edits vs g4s (all asserted): mapping 3 lines, m0 = mb * 128, X bases mb * 4 + xq3 = xq2 + xts, 2 x 11 xd loads, 16 id chains (= ic text with xc -> xd),
#   sxd (m0 + 96) + 16 fd flushes, fd/actd declarations, 4 actd epilogue blocks (= actc text, fc -> fd, m0 + 64 -> m0 + 96).
#   Every chain keeps its exact term order, W offsets and flush -> every (row, token) output must be BIT-IDENTICAL to g4s (Y2 md5 gate, pad tokens 4096..4127 are 0 in both).
# usage: gen_g4t_v1.py G4S_CASE OUT_DIR -> OUT/g4t (gemm.comp + .spv, meta.txt, wg.txt, b0/b1 symlinks). env G4T_GLSLANG (default: glslangValidator in distrobox mesa-dev; 'true' = skip)
import os, re, subprocess, sys
src, outd = sys.argv[1], sys.argv[2]
S = open(src + '/gemm.comp').read()
meta = open(src + '/meta.txt').read().strip()
assert open(src + '/wg.txt').read().split() == ['4816', '512']
assert ' T=3 ' in ' ' + meta + ' ' and ' groups=4816 ' in ' ' + meta + ' ' and 'G6=g4s' in meta
L = S.split('\n')
def one(pred, what):
    idx = [i for i, l in enumerate(L) if pred(l)]; assert len(idx) == 1, (what, len(idx)); return idx[0]
# 1 header
i = one(lambda l: l == '#version 460', 'version')
L.insert(i + 1, '// g4t (gen_g4t_v1.py H311, by obl1vn): g4s with T=4 token sets per lane (R 16, 64 chains, 128-token mb tile, 32 mb, no M pad tail); ONLY the tile T changed')
# 2 mapping
i = one(lambda l: 'const int ks = owg / 19264, wid = owg % 19264;' in l, 'ks')
L[i] = '    const int ks = owg / 14336, wid = owg % 14336;   // H311 gen_g4t_v1: T4 = 448 nbw x 32 mb = 14336 old WGs (by obl1vn)'
i = one(lambda l: l.strip() == 'const int rs = wid / 688, rr = wid % 688, tc = rr / 128;', 'rs')
L[i] = '    const int rs = wid / 512, rr = wid % 512, tc = rr / 128;'
i = one(lambda l: l.strip() == 'if (tc < 5) { const int inner = rr % 128; nbw = rs * 16 + inner / 8; mb = tc * 8 + inner % 8; }', 'tc<5')
assert L[i + 1].strip() == 'else { const int inner = rr - 640; nbw = rs * 16 + inner / 3; mb = 40 + inner % 3; }'
L[i] = '    { const int inner = rr % 128; nbw = rs * 16 + inner / 8; mb = tc * 8 + inner % 8; }   // H311: tc < 4 always, no tail'
del L[i + 1]
i = one(lambda l: l.strip() == 'const int m0 = mb * 96 + tl;', 'm0')
L[i] = '    const int m0 = mb * 128 + tl;'
# 3 X bases
for g in '01':
    old = f'        const int xq0_{g} = (h{g} * 129 + mb * 3) * 352 + (tid & 31), xq1_{g} = xq0_{g} + xts, xq2_{g} = xq1_{g} + xts;'
    i = one(lambda l, o=old: l == o, 'xq' + g)
    L[i] = f'        const int xq0_{g} = (h{g} * 129 + mb * 4) * 352 + (tid & 31), xq1_{g} = xq0_{g} + xts, xq2_{g} = xq1_{g} + xts, xq3_{g} = xq2_{g} + xts;'
# 4 X loads xd (after xc10_g)
for g in '01':
    i = one(lambda l, g=g: l == f'        const ivec3 xc10_{g} = X3[xq2_{g} + 320];', 'xc10' + g)
    for j in range(11): assert L[i - 10 + j] == f'        const ivec3 xc{j}_{g} = X3[xq2_{g} + {32 * j}];'
    L[i + 1:i + 1] = [f'        const ivec3 xd{j}_{g} = X3[xq3_{g} + {32 * j}];' for j in range(11)]
# 5 chains id = ic text with xc -> xd
ic = [i for i, l in enumerate(L) if re.match(r'^        int ic\d+ = ', l)]
assert len(ic) == 16 and ic == list(range(ic[0], ic[0] + 16))
idl = []
for k, i in enumerate(ic):
    l = L[i]; assert l.startswith(f'        int ic{k} = ')
    n = re.sub(r'\bxc(\d+)_', r'xd\1_', l).replace(f'int ic{k} = ', f'int id{k} = ', 1)
    assert 'xc' not in n and n.count('sdot(') == l.count('sdot(') == 66; idl.append(n)
L[ic[-1] + 1:ic[-1] + 1] = idl
# 6 scale + flush fd (after the 16 fc flushes)
i = one(lambda l: l == '        const float sxc = SX[h0 * 4128 + m0 + 64] * 0.00390625;', 'sxc')
for k in range(16): assert L[i + 1 + k] == f'        fc{k} = float16_t(float(fc{k}) + float(ic{k}) * sxc);', k
L[i + 17:i + 17] = ['        const float sxd = SX[h0 * 4128 + m0 + 96] * 0.00390625;'] + [f'        fd{k} = float16_t(float(fd{k}) + float(id{k}) * sxd);' for k in range(16)]
# 7 declarations
i = one(lambda l: l.startswith('    float16_t fc0 = float16_t(0.0),'), 'fc decl')
L.insert(i + 1, L[i].replace('fc', 'fd'))
i = one(lambda l: l.startswith('    float acta0, acta1,') and 'actc7;' in l, 'act decl')
L[i] = L[i].replace('actc7;', 'actc7, ' + ', '.join(f'actd{k}' for k in range(8)) + ';', 1)
# 8 epilogue actd blocks = actc blocks (fc -> fd, actc -> actd, m0 + 64] -> m0 + 96])
c0 = one(lambda l: l.startswith('    { const float g = float(fc0) *'), 'actc start')
ye = [i for i, l in enumerate(L) if l.startswith('    Y2[') and 'm0 + 64] = packHalf2x16(vec2(actc' in l]
assert len(ye) == 4 and ye[0] > c0 and ye[-1] == c0 + 19, (ye, c0)
blk = L[c0:ye[-1] + 1]
nb_ = [re.sub(r'\bfc(\d+)\b', r'fd\1', l).replace('actc', 'actd').replace('m0 + 64]', 'm0 + 96]') for l in blk]
assert all('fc' not in l and 'actc' not in l for l in nb_) and sum('m0 + 96]' in l for l in nb_) == 4
L[ye[-1] + 1:ye[-1] + 1] = nb_
T = '\n'.join(L)
# self-checks
assert T.count('sdot(') - 1 == (S.count('sdot(') - 1) * 4 // 3 == 64 * 66, T.count('sdot(')   # -1 = the spirv_instruction declaration
assert len(re.findall(r'= X3\[', T)) == 88 and T.count('packHalf2x16') == 17 and T.count('exp(-g)') == 32
for t, off in zip('abcd', (0, 32, 64, 96)):
    assert T.count(f'SX[h0 * 4128 + m0 + {off}]') == 1
# mapping mirror: every (nbw, mb) tile once, HF of one WG share nbw
seen = set(); share = 0
for wg in range(3584):
    nbws = set()
    for HF in range(4):
        owg = wg * 4 + HF; ks, wid = owg // 14336, owg % 14336; rs, rr = wid // 512, wid % 512; tc = rr // 128; inner = rr % 128
        nbw, mb = rs * 16 + inner // 8, tc * 8 + inner % 8; assert ks == 0 and 0 <= mb < 32 and 0 <= nbw < 448
        seen.add((nbw, mb)); nbws.add(nbw)
    share += len(nbws) == 1
assert len(seen) == 448 * 32 and share == 3584, (len(seen), share)
o = outd + '/g4t'; os.makedirs(o, exist_ok=True)
open(o + '/gemm.comp', 'w').write(T)
open(o + '/meta.txt', 'w').write(meta.replace(' T=3 ', ' T=4 ').replace(' groups=4816 ', ' groups=3584 ') + ' G4T=g4t\n')
open(o + '/wg.txt', 'w').write('3584 512\n')
for b in ('b0.bin', 'b1.bin'):
    p = o + '/' + b
    if os.path.lexists(p): os.remove(p)
    os.symlink(os.path.realpath(src + '/' + b), p)
gl = os.environ.get('G4T_GLSLANG', '')
if gl != 'true':
    cmd = ([gl] if gl else ['distrobox', 'enter', 'mesa-dev', '--', 'glslangValidator']) + ['--target-env', 'vulkan1.3', '-S', 'comp', '-o', o + '/gemm.spv', o + '/gemm.comp']
    r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    print('g4t compile', 'OK' if r.returncode == 0 else 'FAIL\n' + r.stdout[-1500:] + r.stderr[-500:])
print(f'gen_g4t_v1: {o}: sdot {T.count("sdot(")} (g4s {S.count("sdot(")}), X loads 88, chains 64, mapping 14336 tiles once, nbw shared by all 4 HF in 3584/3584 WGs')
