#!/usr/bin/env python3
# gen_fa16_v1.py - H177: xo2 (p64x4 + gen_xo_v1 MODE 2) with ONE change: the 48 loop-carried fp32 output accumulators become
# float16_t (ACO sub-dword RA can pack 2 per VGPR -> up to -24 VGPRs at the loop-carried peak; H176 l32: VGPR peak = 96 C-pair
# VGPRs + outputs + X/addresses, so outputs are the only part that can shrink without touching the pass's op rules).
# Flush: f = float16_t(float(f) + float(chain) * sx) (fp32 math, one RNE rounding to fp16 per K chunk; ACO may fold it into
# v_fma_mixlo/hi_f16). Epilogue: Y = float(f) * SW.
# PS=1: exact power-of-2 prescale: sx * 2^-8 and SW * 2^8 (same values up to fp16 overflow/underflow; keeps |f| <= 16.7 M in range).
# Not bit-identical by design (fp16 accumulation); numeric check vs xo2's y in the kit.
# Pure text transform (no numpy). Agent gemm, by obl1vn (GPL-3.0).
# usage: gen_fa16_v1.py SRC_CASE OUT_CASE PS(0|1)      (then glslangValidator; b0/b1/meta are the source case's)
import os, re, sys
src, out, PS = sys.argv[1], sys.argv[2], int(sys.argv[3])
L = open(os.path.join(src, 'gemm.comp')).read().split('\n')
ndecl = nupd = nout = nsx = next_ = 0
rdecl = re.compile(r'^(\s*)float (f[abc]0 = 0\.0, .*);$')
rupd = re.compile(r'^(\s*)(f[abc]\d+) \+= (float\([abc]\d+\) \* sx[abc]);$')
rsx = re.compile(r'^(\s*const float sx[abc] = )(SX\[[^\]]*\]);$')
rout = re.compile(r'= (f[abc]\d+) \* (SW4\[[^\]]*\]\.[xyzw]);')
for i, l in enumerate(L):
    m = rdecl.match(l)
    if m:
        L[i] = m.group(1) + 'float16_t ' + m.group(2).replace('= 0.0', '= float16_t(0.0)') + ';'; ndecl += 1; continue
    m = rupd.match(l)
    if m:
        L[i] = f'{m.group(1)}{m.group(2)} = float16_t(float({m.group(2)}) + {m.group(3)});'; nupd += 1; continue
    m = rsx.match(l)
    if m:
        if PS: L[i] = f'{m.group(1)}{m.group(2)} * 0.00390625;'
        nsx += 1; continue
    if l.strip().startswith('Y['):
        m = rout.search(l)
        if m:
            rep = f'= float({m.group(1)}) * ({m.group(2)} * 256.0);' if PS else f'= float({m.group(1)}) * {m.group(2)};'
            L[i] = l[:m.start()] + rep + l[m.end():]; nout += 1
    if l.startswith('#extension GL_EXT_spirv_intrinsics'):
        next_ += 1
assert ndecl == 3 and nupd == 48 and nout == 48 and nsx == 3 and next_ == 1, f'decl {ndecl} upd {nupd} out {nout} sx {nsx} ext {next_}'
e = [i for i, l in enumerate(L) if l.startswith('#extension GL_EXT_spirv_intrinsics')][0]
L.insert(e + 1, '#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require')
if L[1].startswith('//'): L[1] += f' | H177 gen_fa16_v1.py PS={PS}: 48 output accumulators float16_t, by obl1vn'
os.makedirs(out, exist_ok=True)
open(os.path.join(out, 'gemm.comp'), 'w').write('\n'.join(L))
for f in ('b0.bin', 'b1.bin'):
    p = os.path.join(out, f)
    if os.path.lexists(p): os.remove(p)
    os.symlink(os.path.realpath(os.path.join(src, f)), p)
open(os.path.join(out, 'meta.txt'), 'w').write(open(os.path.join(src, 'meta.txt')).read())
print(f'gen_fa16_v1 {out}: PS {PS}, decl {ndecl}, updates {nupd}, outputs {nout}, sx {nsx}')
