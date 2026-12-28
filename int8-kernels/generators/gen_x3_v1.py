#!/usr/bin/env python3
# gen_x3_v1.py - H131: dense 3-dword X for the 12-MAC GEMM family (g12_v1 / g12R / r32x8). Agent gemm, by obl1vn (GPL-3.0).
# ONE change vs the source case: the padded activation layout X4 (ivec4 [x_s x_s+1 x_s+2 0], 16 B per triple, std430) becomes
# X3 (ivec3 [x_s x_s+1 x_s+2], 12 B per triple, GL_EXT_scalar_block_layout) - same element index formulas, same SX, same weights.
# The pass orders terms by x load (cmp_term) and each x load still holds exactly the 3 terms of one triple -> same chains, same
# 12-MAC triples, same op forms (0x23/0x24 as already emitted); only the VMEM load width (dwordx4 -> dwordx3) and the X bytes change
# (1.375x -> 1.031x of the dense activations). Output must be BIT-IDENTICAL to the source.
# Self-checks: every padding word of the source X4 is 0 (nothing is dropped), no '.w' / 'X4' left in the shader, x vars only read .x/.y/.z.
# usage: gen_x3_v1.py SRC_CASE OUT_CASE
import os, re, subprocess, sys, numpy as np
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
T = open(src + '/gemm.comp').read()
m = re.search(r'layout\(std430, binding = 0\) readonly buffer B0 \{ ivec4 X4\[(\d+)\]; float SX\[(\d+)\]; \};', T)
assert m, 'B0 declaration not found'
NX, NS = int(m.group(1)), int(m.group(2))
xv = set(re.findall(r'const ivec4 (x\w+) = X4\[', T)); assert xv, 'no X4 loads'
assert not re.search(r'\b(' + '|'.join(sorted(xv)) + r')\.(w|[xyzw]{2,})', T), 'x var read as .w or swizzle'
assert not re.search(r'\b(' + '|'.join(sorted(xv)) + r')\b(?!\.[xyz]\b)(?! = X4\[)', T.replace('const ivec4 ', '')), 'x var used without .x/.y/.z'
T2 = T.replace(m.group(0), f'layout(scalar, binding = 0) readonly buffer B0 {{ ivec3 X3[{NX}]; float SX[{NS}]; }};')
T2 = re.sub(r'const ivec4 (x\w+) = X4\[', r'const ivec3 \1 = X3[', T2)
assert 'X4' not in T2 and T2.count('X3[') == len(re.findall(r'X4\[', T)), 'X4 left or count mismatch'
L = T2.split('\n'); i = next(j for j, l in enumerate(L) if l.startswith('#extension'))
L.insert(i, '#extension GL_EXT_scalar_block_layout : require')
L.insert(1, f'// H131 gen_x3_v1.py (by obl1vn) from {os.path.basename(src)}: X4 padded ivec4 -> X3 dense ivec3 (scalar layout); only the X layout changed')
open(out + '/gemm.comp', 'w').write('\n'.join(L))
b0s = os.path.realpath(src + '/b0.bin'); b0 = np.fromfile(b0s, dtype='<i4')
assert b0.size == NX * 4 + NS, (b0.size, NX, NS)
X4 = b0[:NX * 4].reshape(NX, 4); assert not X4[:, 3].any(), 'padding words not all zero'
np.concatenate([np.ascontiguousarray(X4[:, :3]).reshape(-1), b0[NX * 4:]]).astype('<i4').tofile(out + '/b0.bin')
for f in ('b1.bin', 'meta.txt', 'wg.txt', 'ref.npy'):
    s, d = src + '/' + f, out + '/' + f
    if os.path.exists(s) and not os.path.lexists(d): os.symlink(os.path.realpath(s), d)
r = subprocess.run(['glslangValidator', '--target-env', 'vulkan1.3', '-S', 'comp', '-o', out + '/gemm.spv', out + '/gemm.comp'], capture_output=True, text=True)
print(f'{out}: {len(xv)} x loads ivec4->ivec3, X {NX * 16} -> {NX * 12} B, pads all zero, compile', 'OK' if r.returncode == 0 else 'FAIL\n' + r.stdout[-1200:] + r.stderr[-400:])
