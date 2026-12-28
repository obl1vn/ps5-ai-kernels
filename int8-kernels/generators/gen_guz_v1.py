#!/usr/bin/env python3
# gen_guz_v1.py - H333 (agent gemm, by obl1vn, GPL-3.0): chain gate/up shader cases/g4t_v2/gu4 (= g4t + real-weight output constant, H312 v18 chain) with the
# H331 WG raster z8 (full-N stripes of 8 token tiles, cases/rz_v1/g4z8; H331 best-dispatch 0.965x s2, H332 0.975x s2). ONE change: the single WG -> (nbw, mb)
# mapping line, copied VERBATIM from rz_v1/g4z8 (whose python bijection + range checks ran in gen_rz_v1/gen_rz_v2). Tile permutation only -> Y bit-identical.
# Checks: g4t -> g4z8 differ by exactly the mapping line (+ header); gu4 -> g4t differ only by the output constant (+ header) -> same mapping context;
#   result differs from gu4 by exactly 1 line (+ header). Never overwrites. usage: gen_guz_v1.py OUT_CASE_DIR   (env GZ_GLSLANG=none: skip compile)
import os, subprocess, sys
G = os.path.dirname(os.path.abspath(__file__))
rd = lambda p: open(os.path.join(G, p)).read()
GU, T0, Z = rd('cases/g4t_v2/gu4/gemm.comp'), rd('cases/g4t_v1/g4t/gemm.comp'), rd('cases/rz_v1/g4z8/gemm.comp')
L = '    { const int inner = rr % 128; nbw = rs * 16 + inner / 8; mb = tc * 8 + inner % 8; }   // H311: tc < 4 always, no tail'
NL = [l for l in Z.split('\n') if 'H331 gen_rz_v1 (by obl1vn): full-N stripes of 8 token tiles' in l]
assert len(NL) == 1 and NL[0].startswith('    { const int st = wid / 3584, sr = wid % 3584; nbw = sr / 8; mb = st * 8 + sr % 8; }'), NL
NL = NL[0]
# (1) g4t -> g4z8: header + mapping line only
zl = Z.split('\n'); zl = zl[:1] + zl[2:]
t0l = T0.split('\n'); assert len(t0l) == len(zl)
dz = [(a, b) for a, b in zip(t0l, zl) if a != b]; assert dz == [(L, NL)], dz
# (2) gu4 -> g4t: header + output constant only
gl = GU.split('\n'); hi = [i for i, l in enumerate(gl) if l.startswith('// H297 gen_int1_v1.py')]; assert len(hi) == 1, hi
gl2 = gl[:hi[0]] + gl[hi[0] + 1:]; assert len(gl2) == len(t0l)
dg = [(a, b) for a, b in zip(t0l, gl2) if a != b]
assert dg and all(b == a.replace('256.0)', '256.6193482256615)') for a, b in dg), 'gu4 differs from g4t beyond the output constant'
assert GU.count(L) == 1 and GU.count('const int ks = owg / 14336, wid = owg % 14336;') == 1 and GU.count('const int owg = int(gl_WorkGroupID.x) * 4 + HF;') == 1
# (3) build
T = GU.replace(L, NL, 1).replace('#version 460\n', '#version 460\n// H333 gen_guz_v1.py (by obl1vn): gu4z8 = cases/g4t_v2/gu4 with the H331 WG raster z8 mapping line '
                                  '(full-N stripes ST 8, verbatim from rz_v1/g4z8); ONLY the tile order changed\n', 1)
a_l, b_l = GU.split('\n'), T.split('\n'); b_l = b_l[:1] + b_l[2:]
assert len(a_l) == len(b_l) and [(x, y) for x, y in zip(a_l, b_l) if x != y] == [(L, NL)]
o = sys.argv[1]
assert not os.path.exists(o + '/gemm.comp'), o + ' exists (never overwrite)'
os.makedirs(o, exist_ok=True)
open(o + '/gemm.comp', 'w').write(T)
open(o + '/wg.txt', 'w').write(rd('cases/g4t_v2/gu4/wg.txt'))
gl_ = os.environ.get('GZ_GLSLANG', '')
if gl_ != 'none':
    cmd = (gl_.split() if gl_ else ['distrobox', 'enter', 'mesa-dev', '--', 'glslangValidator']) + ['--target-env', 'vulkan1.3', '-S', 'comp', '-o', o + '/gemm.spv', o + '/gemm.comp']
    r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    print('gen_guz_v1: compile', 'OK' if r.returncode == 0 else 'FAIL\n' + r.stdout[-1500:] + r.stderr[-500:])
    if r.returncode: sys.exit(1)
print(f'gen_guz_v1: {o}: g4t->g4z8 = mapping line only, gu4->g4t = output constant only ({len(dg)} lines), gu4z8 = gu4 + 1 mapping line; wg {open(o + "/wg.txt").read().strip()}')
