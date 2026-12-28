#!/usr/bin/env python3
# gen_rzd_v1.py - H337 (agent gemm, by obl1vn, GPL-3.0): REAL WG raster (tile permutation, results bit-identical) on the T4 DOWN GEMM text (gen_d4t_v1 output,
#   4096 x 4096 x 14336, 4 K slices of 3584, per slice 64 nbw x 32 mb = 2048 old WGs). Same transform as gen_rz_v1.py (H331 gate/up: s2z8 0.966-0.981x s2, md5 identical).
# Source mapping (per K slice): wid = rs*512 + tc*128 + nbw_lo*8 + mb_lo -> resident ~240 old WGs = ~16 nbw x 16 mb (X window 16 token tiles = 7.3 MB per slice, E).
# ONE change per variant: the single mapping line -> full-N stripes of ST token tiles inside each K slice: st = wid / (64*ST), sr = wid % (64*ST); nbw = sr / ST; mb = st*ST + sr % ST.
#   ST 8 -> resident ~8 mb x 30 nbw (X 3.7 MB, the gu z8 window ~4.2 MB); ST 4 -> 4 mb x 60 nbw. Every output keeps its terms -> Y2 md5 == source.
# usage: gen_rzd_v1.py SRC_CASE OUT_DIR NAME:ST [NAME:ST ...]   (env RZ_GLSLANG: glslangValidator command, 'none' = skip compile)
import os, subprocess, sys
src, outd = sys.argv[1], sys.argv[2]
S = open(src + '/gemm.comp').read()
meta = open(src + '/meta.txt').read().strip()
wg = open(src + '/wg.txt').read().split()
L = '    { const int inner = rr % 128; nbw = rs * 16 + inner / 8; mb = tc * 8 + inner % 8; }   // H313: tc < 4 always, no tail'
assert S.count(L) == 1, 'mapping line'
assert wg == ['2048', '512'], wg
assert S.count('const int ks = owg / 2048, wid = owg % 2048;') == 1 and S.count('const int rs = wid / 512, rr = wid % 512, tc = rr / 128;') == 1
assert ' T=4 ' in ' ' + meta + ' ' and ' KS=4 ' in ' ' + meta + ' ' and 'N=4096 K=14336' in meta
NW, NBW, NMB = 2048, 64, 32
def cur(w):
    rs, rr = w // 512, w % 512; tc, inner = rr // 128, rr % 128; return rs * 16 + inner // 8, tc * 8 + inner % 8
def rz(w, st):
    a, b = w // (NBW * st), w % (NBW * st); return b // st, a * st + b % st
assert sorted(cur(w) for w in range(NW)) == [(n, m) for n in range(NBW) for m in range(NMB)]
def compile_(o):
    gl = os.environ.get('RZ_GLSLANG', '')
    if gl == 'none': return True
    cmd = (gl.split() if gl else ['distrobox', 'enter', 'mesa-dev', '--', 'glslangValidator']) + ['--target-env', 'vulkan1.3', '-S', 'comp', '-o', o + '/gemm.spv', o + '/gemm.comp']
    r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    print(os.path.basename(o), 'compile', 'OK' if r.returncode == 0 else 'FAIL\n' + r.stdout[-1500:] + r.stderr[-500:])
    return r.returncode == 0
ok = True
for spec in sys.argv[3:]:
    name, st = spec.split(':'); st = int(st)
    assert st in (4, 8, 16), st
    M = [rz(w, st) for w in range(NW)]
    assert sorted(M) == [(n, m) for n in range(NBW) for m in range(NMB)], 'bijection'
    for w in range(0, NW, 4):   # one WG = 4 consecutive old WGs (HF): same nbw (W shared), 4 distinct mb (as the source)
        q = M[w:w + 4]; assert len({n for n, _ in q}) == 1 and len({m for _, m in q}) == 4, (w, q)
    res = M[:240]
    win = (len({m for _, m in res}), len({n for n, _ in res})); wc = (len({m for _, m in map(cur, range(240))}), len({n for n, _ in map(cur, range(240))}))
    T = S.replace(L, f'    {{ const int st = wid / {NBW * st}, sr = wid % {NBW * st}; nbw = sr / {st}; mb = st * {st} + sr % {st}; }}   '
                     f'// H337 gen_rzd_v1 (by obl1vn): full-N stripes of {st} token tiles per K slice (was SR16 ST8)', 1)
    T = T.replace('#version 460\n', f'#version 460\n// H337 gen_rzd_v1.py (by obl1vn): {name} = source with WG raster full-N stripes ST {st}; ONLY the tile order changed\n', 1)
    a_l, b_l = S.split('\n'), T.split('\n'); b_l = b_l[:1] + b_l[2:]
    assert len(a_l) == len(b_l) and sum(1 for x, y in zip(a_l, b_l) if x != y) == 1
    o = os.path.join(outd, name)
    assert not os.path.exists(o + '/gemm.comp'), o + ' exists (never overwrite)'
    os.makedirs(o, exist_ok=True)
    open(o + '/gemm.comp', 'w').write(T)
    open(o + '/meta.txt', 'w').write(meta + f' RZ=ST{st}\n')
    open(o + '/wg.txt', 'w').write(' '.join(wg) + '\n')
    for b in ('b0.bin', 'b1.bin'): os.symlink(os.path.realpath(src + '/' + b), o + '/' + b)
    ok &= compile_(o)
    print(f'gen_rzd_v1: {name} ST{st} from {src}: bijection OK, WG = 1 nbw x 4 mb OK, resident-240 window (mb, nbw) {win} (source {wc}); 1 line changed')
sys.exit(0 if ok else 1)
