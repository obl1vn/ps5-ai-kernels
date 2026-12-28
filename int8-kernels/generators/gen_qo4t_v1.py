#!/usr/bin/env python3
# gen_qo4t_v1.py - H340 (agent gemm, by obl1vn, GPL-3.0): T=4 token sets per lane on the production QKV and O GEMMs (cases/int1_v1/qkv: 4096 x 6144 x 4096, packHalf2x16
#   Y2 row pairs | cases/int1_v1/o: 4096 x 4096 x 4096, fp32 residual read-modify-write Y = v + Y). Same text transform as gen_d4t_v1.py (H313 down: standalone 0.924x, chain
#   down/layer 0.9317x, bit-identical) and gen_g4t_v2.py (gu: 0.848x), adapted to the qkv / o mapping and epilogues.
# ONE change vs the source: T = 3 -> 4 (R 16 unchanged) = 64 chains per wave, 128-token mb tile (32 mb, no M pad tail: pad tokens 4096..4127 are no longer written).
# Mapping (1 K slice, ks = 0): qkv 6 rs x 512 = 3072 old WGs = 768 WGs (was 4128 / 1032) | o 4 rs x 512 = 2048 old WGs = 512 WGs (was 2752 / 688); the 4 HF of a WG share nbw.
# Every chain keeps its terms/order/flush -> every real (row, token) output bit-identical to the source (prefill HREAL gate).
# usage: gen_qo4t_v1.py SRC_DIR MODE(qkv|o) OUT_DIR NAME -> OUT/NAME/gemm.comp (+ .spv, wg.txt). env QO4T_GLSLANG (default glslangValidator in distrobox mesa-dev; 'none' = skip)
import os, re, subprocess, sys
src, mode, outd, NAME = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
assert mode in ('qkv', 'o'), mode
S = open(src + '/gemm.comp').read()
assert 'layout(local_size_x = 512) in;' in S
NRS = {'qkv': 6, 'o': 4}[mode]; NW = NRS * 512; NWG = NW // 4; OLDW = {'qkv': 4128, 'o': 2752}[mode]
if mode == 'qkv': assert 'q4h' in S and 'ks * 12681216' in S and 'uint Y2[12681216]' in S
else: assert 'o4r' in S and 'ks * 16908288' in S and 'float Y[16908288]' in S
L = S.split('\n')
def one(pred, what):
    idx = [i for i, l in enumerate(L) if pred(l)]; assert len(idx) == 1, (what, len(idx)); return idx[0]
# 1 header
i = one(lambda l: l == '#version 460', 'version')
L.insert(i + 1, f'// {mode}4t (gen_qo4t_v1.py H340, by obl1vn): production {mode} with T=4 token sets per lane (R 16, 64 chains, 128-token mb tile, 32 mb, no M pad tail); ONLY the tile T changed')
# 2 mapping
i = one(lambda l: l.strip().startswith(f'const int ks = owg / {OLDW}, wid = owg % {OLDW};'), 'ks')
L[i] = f'    const int ks = owg / {NW}, wid = owg % {NW};   // H340 gen_qo4t_v1: T4 = {NRS * 16} nbw x 32 mb = {NW} old WGs (by obl1vn)'
i = one(lambda l: l.strip() == 'const int rs = wid / 688, rr = wid % 688, tc = rr / 128;', 'rs')
L[i] = '    const int rs = wid / 512, rr = wid % 512, tc = rr / 128;'
i = one(lambda l: l.strip() == 'if (tc < 5) { const int inner = rr % 128; nbw = rs * 16 + inner / 8; mb = tc * 8 + inner % 8; }', 'tc<5')
assert L[i + 1].strip() == 'else { const int inner = rr - 640; nbw = rs * 16 + inner / 3; mb = 40 + inner % 3; }'
L[i] = '    { const int inner = rr % 128; nbw = rs * 16 + inner / 8; mb = tc * 8 + inner % 8; }   // H340: tc < 4 always, no tail'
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
# 8 epilogue: the fc stores -> fd stores (fc -> fd, m0 + 64] -> m0 + 96]); qkv 8 packed row-pair stores, o 16 fp32 RMW (m0 + 64] twice per line)
if mode == 'qkv': pre, NS, per = '    Y2[ks * 12681216 + ', 8, 1
else: pre, NS, per = '    Y[ks * 16908288 + ', 16, 2
ye = [i for i, l in enumerate(L) if l.startswith(pre) and 'm0 + 64]' in l and re.search(r'\bfc\d+\b', l)]
assert len(ye) == NS and ye == list(range(ye[0], ye[0] + NS)), ye
assert all(L[i].count('m0 + 64]') == per for i in ye)
nb_ = [re.sub(r'\bfc(\d+)\b', r'fd\1', L[i]).replace('m0 + 64]', 'm0 + 96]') for i in ye]
assert all('fc' not in l and l.count('m0 + 96]') == per for l in nb_)
L[ye[-1] + 1:ye[-1] + 1] = nb_
T = '\n'.join(L)
# self-checks
assert T.count('sdot(') - 1 == (S.count('sdot(') - 1) * 4 // 3 == 64 * 66, T.count('sdot(')   # -1 = the spirv_instruction declaration
assert len(re.findall(r'= X3\[', T)) == 88
for t, off in zip('abcd', (0, 32, 64, 96)):
    assert T.count(f'SX[h0 * 4128 + m0 + {off}]') == 1
    assert sum(l.startswith(pre) for l in T.split('\n') if f'm0 + {off}]' in l) == NS, (t, off)
assert sum(l.startswith(pre) for l in T.split('\n')) == 4 * NS
# mapping mirror: every (nbw, mb) tile once, HF of one WG share nbw; max token index 4095 (pad 4096..4127 unwritten); X / SX / Y index bounds
seen = set(); share = 0
for wg in range(NWG):
    nbws = set()
    for HF in range(4):
        owg = wg * 4 + HF; ks, wid = owg // NW, owg % NW; rs, rr = wid // 512, wid % 512; tc = rr // 128; inner = rr % 128
        nbw, mb = rs * 16 + inner // 8, tc * 8 + inner % 8; assert ks == 0 and 0 <= mb < 32 and 0 <= nbw < NRS * 16
        assert mb * 128 + 31 + 96 <= 4095
        seen.add((nbw, mb)); nbws.add(nbw)
    share += len(nbws) == 1
assert len(seen) == NRS * 16 * 32 and share == NWG, (len(seen), share)
assert (31 * 129 + 31 * 4) * 352 + 31 + 3 * 352 + 320 < 1453056 and 31 * 4128 + 4095 < 132096
o = outd + '/' + NAME
assert not os.path.exists(o + '/gemm.comp'), o + ' exists (never overwrite)'
os.makedirs(o, exist_ok=True)
open(o + '/gemm.comp', 'w').write(T)
open(o + '/wg.txt', 'w').write(f'{NWG} 512\n')
ok = True
gl = os.environ.get('QO4T_GLSLANG', '')
if gl != 'none':
    cmd = (gl.split() if gl else ['distrobox', 'enter', 'mesa-dev', '--', 'glslangValidator']) + ['--target-env', 'vulkan1.3', '-S', 'comp', '-o', o + '/gemm.spv', o + '/gemm.comp']
    r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL); ok = r.returncode == 0
    print(f'{NAME} compile', 'OK' if ok else 'FAIL\n' + r.stdout[-1500:] + r.stderr[-500:])
print(f'gen_qo4t_v1: {o} ({mode}): sdot {T.count("sdot(")} (src {S.count("sdot(")}), X loads 88, chains 64, stores {4 * NS}, mapping {NW} tiles once, nbw shared by all 4 HF in {NWG}/{NWG} WGs')
sys.exit(0 if ok else 1)
