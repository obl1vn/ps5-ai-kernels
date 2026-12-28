#!/usr/bin/env python3
# gen_d4t_v1.py - H313 (agent gemm, by obl1vn, GPL-3.0): T=4 token sets per lane on the production DOWN GEMM (cases/int1_v1/dn = d4h + real-weight constant,
#   4096 x 4096 x 14336, K split in 4 slices of 14 K steps -> 4 Y2 slices reduced by 'red'). Same text transform as gen_g4t_v2.py (H311/H312 gate/up: 0.848x standalone,
#   in-prefill gu stage 0.85x, bit-identical), adapted to the down epilogue (8 packHalf2x16 row-pair stores per token set, no SiLU).
# ONE change vs dn: T = 3 -> 4 (R 16 unchanged) = 64 chains per wave, 128-token mb tile (32 mb, no M pad tail: pad tokens 4096..4127 are no longer written).
# Mapping: per ks slice 4 rs x 512 old WGs (was 4 x 688) -> 8192 old WGs = 2048 WGs of 512 threads (was 2752); the 4 HF of every WG share nbw (100 %).
# Every chain keeps its terms/order/flush -> every real (row, token) output bit-identical to dn (prefill HREAL gate).
# usage: gen_d4t_v1.py SRC_DIR(cases/int1_v1/dn) OUT_DIR NAME -> OUT/NAME/gemm.comp (+ .spv, wg.txt). env D4T_GLSLANG (default glslangValidator in distrobox mesa-dev; 'true' = skip)
import os, re, subprocess, sys
src, outd, NAME = sys.argv[1], sys.argv[2], sys.argv[3]
S = open(src + '/gemm.comp').read()
assert 'layout(local_size_x = 512) in;' in S and 'd4h' in S and 'ks * 8454144' in S
L = S.split('\n')
def one(pred, what):
    idx = [i for i, l in enumerate(L) if pred(l)]; assert len(idx) == 1, (what, len(idx)); return idx[0]
# 1 header
i = one(lambda l: l == '#version 460', 'version')
L.insert(i + 1, '// d4t (gen_d4t_v1.py H313, by obl1vn): production down dn with T=4 token sets per lane (R 16, 64 chains, 128-token mb tile, 32 mb, no M pad tail); ONLY the tile T changed')
# 2 mapping
i = one(lambda l: l.strip() == 'const int ks = owg / 2752, wid = owg % 2752;', 'ks')
L[i] = '    const int ks = owg / 2048, wid = owg % 2048;   // H313 gen_d4t_v1: T4 = 64 nbw x 32 mb = 2048 old WGs per K slice (by obl1vn)'
i = one(lambda l: l.strip() == 'const int rs = wid / 688, rr = wid % 688, tc = rr / 128;', 'rs')
L[i] = '    const int rs = wid / 512, rr = wid % 512, tc = rr / 128;'
i = one(lambda l: l.strip() == 'if (tc < 5) { const int inner = rr % 128; nbw = rs * 16 + inner / 8; mb = tc * 8 + inner % 8; }', 'tc<5')
assert L[i + 1].strip() == 'else { const int inner = rr - 640; nbw = rs * 16 + inner / 3; mb = 40 + inner % 3; }'
L[i] = '    { const int inner = rr % 128; nbw = rs * 16 + inner / 8; mb = tc * 8 + inner % 8; }   // H313: tc < 4 always, no tail'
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
# 8 epilogue: 8 fd stores = the 8 fc stores (fc -> fd, m0 + 64] -> m0 + 96])
ye = [i for i, l in enumerate(L) if l.startswith('    Y2[ks * 8454144 + ') and 'm0 + 64] = packHalf2x16(vec2(float(fc' in l]
assert len(ye) == 8 and ye == list(range(ye[0], ye[0] + 8)), ye
nb_ = [re.sub(r'\bfc(\d+)\b', r'fd\1', L[i]).replace('m0 + 64]', 'm0 + 96]') for i in ye]
assert all('fc' not in l and l.count('m0 + 96]') == 1 for l in nb_)
L[ye[-1] + 1:ye[-1] + 1] = nb_
T = '\n'.join(L)
# self-checks
assert T.count('sdot(') - 1 == (S.count('sdot(') - 1) * 4 // 3 == 64 * 66, T.count('sdot(')   # -1 = the spirv_instruction declaration
assert len(re.findall(r'= X3\[', T)) == 88 and T.count('packHalf2x16') == S.count('packHalf2x16') + 8 == 33   # 32 stores + 1 header comment
for t, off in zip('abcd', (0, 32, 64, 96)):
    assert T.count(f'SX[h0 * 4128 + m0 + {off}]') == 1
    assert T.count(f'm0 + {off}] = packHalf2x16') == 8
# mapping mirror: every (ks, nbw, mb) tile once, HF of one WG share nbw; max token index 4095 (pad 4096..4127 unwritten)
seen = set(); share = 0
for wg in range(2048):
    nbws = set()
    for HF in range(4):
        owg = wg * 4 + HF; ks, wid = owg // 2048, owg % 2048; rs, rr = wid // 512, wid % 512; tc = rr // 128; inner = rr % 128
        nbw, mb = rs * 16 + inner // 8, tc * 8 + inner % 8; assert 0 <= ks < 4 and 0 <= mb < 32 and 0 <= nbw < 64
        assert mb * 128 + 31 + 96 <= 4095
        seen.add((ks, nbw, mb)); nbws.add(nbw)
    share += len(nbws) == 1
assert len(seen) == 4 * 64 * 32 and share == 2048, (len(seen), share)
o = outd + '/' + NAME; os.makedirs(o, exist_ok=True)
open(o + '/gemm.comp', 'w').write(T)
open(o + '/wg.txt', 'w').write('2048 512\n')
gl = os.environ.get('D4T_GLSLANG', '')
if gl != 'true':
    cmd = ([gl] if gl else ['distrobox', 'enter', 'mesa-dev', '--', 'glslangValidator']) + ['--target-env', 'vulkan1.3', '-S', 'comp', '-o', o + '/gemm.spv', o + '/gemm.comp']
    r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    print('d4t compile', 'OK' if r.returncode == 0 else 'FAIL\n' + r.stdout[-1500:] + r.stderr[-500:])
print(f'gen_d4t_v1: {o}: sdot {T.count("sdot(")} (dn {S.count("sdot(")}), X loads 88, chains 64, stores 32, mapping 8192 tiles (4 K slices) once, nbw shared by all 4 HF in 2048/2048 WGs')
