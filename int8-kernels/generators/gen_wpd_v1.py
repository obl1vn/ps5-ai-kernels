#!/usr/bin/env python3
# gen_wpd_v1.py - H357 (agent gemm, by obl1vn, GPL-3.0): W ROW-BLOCK STRIDE PAD for a T4 12-MAC GEMM case (gu g4t or down dz8), BIT-EXACT layout change.
# Why (M, H356): W0 (all W SMEM loads on a 4-group footprint) made gu 16.2 % SLOWER and down 2.7 % slower instead of faster -> W address concentration hurts.
#   Row-block stride is gu 32 x 576 ints = 73728 B = 18 x 4 KB, down 112 x 576 = 258048 B = 63 x 4 KB: the W chunk of every row block at the same K group
#   starts at the same 4 KB offset -> the ~8 row blocks live on one WGP map to the same scalar-cache sets (and the same L2 channel pattern under a 4 KB interleave).
# ONE change: row block nb starts at nb * (G * 576 + PAD) ints instead of nb * G * 576 (PAD ints of zeros after each row block); same data, same loads,
#   same offsets inside a block -> Y must be bit-identical. Shader edits (2 lines): WD[] size, wq_0 base expression (mask kept, asserted identity).
# usage: gen_wpd_v1.py SRC_CASE OUT_DIR NAME:PAD [NAME:PAD ...]   (env WPD_GLSLANG: glslangValidator command, 'none' = skip compile; WPD_NODATA=1 = text only)
import os, re, subprocess, sys
src, outd = sys.argv[1], sys.argv[2]
S = open(src + '/gemm.comp').read()
meta = open(src + '/meta.txt').read().strip()
wg = open(src + '/wg.txt').read().split()
assert ' T=4 ' in ' ' + meta + ' ' and wg[1] == '512', (meta, wg)
DL = re.findall(r'uniform B1 \{ int WD\[(\d+)\]; vec4 SW4\[(\d+)\]; \};', S)
WL = re.findall(r'const int wq_0 = \(\(nb \* (\d+) \+ h0\) \* 576\) & 0x1FFFFFF;', S)
assert len(DL) == 1 and len(WL) == 1, (DL, WL)
NWD, NSW = int(DL[0][0]), int(DL[0][1]); G = int(WL[0])
assert G in (32, 112) and NWD % (G * 576) == 0, (G, NWD)
NB = NWD // (G * 576)
assert (G, NB) in ((32, 1792), (112, 256)), (G, NB)
assert S.count('wq_0') >= 2 and S.count('int WD[') == 1
b1 = os.path.realpath(src + '/b1.bin'); b0 = os.path.realpath(src + '/b0.bin')
assert os.path.getsize(b1) == NWD * 4 + NSW * 16, (os.path.getsize(b1), NWD, NSW)
def compile_(o):
    gl = os.environ.get('WPD_GLSLANG', '')
    if gl == 'none': return True
    cmd = (gl.split() if gl else ['distrobox', 'enter', 'mesa-dev', '--', 'glslangValidator']) + ['--target-env', 'vulkan1.3', '-S', 'comp', '-o', o + '/gemm.spv', o + '/gemm.comp']
    r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    print(os.path.basename(o), 'compile', 'OK' if r.returncode == 0 else 'FAIL\n' + r.stdout[-1500:] + r.stderr[-500:])
    return r.returncode == 0
ok = True; raw = None
for spec in sys.argv[3:]:
    name, pad = spec.split(':'); pad = int(pad)
    assert pad > 0 and pad % 16 == 0, pad   # 64 B multiples (SMEM x16 loads stay 64 B aligned)
    st = G * 576 + pad; nwd = NB * st
    assert nwd - 1 <= 0x1FFFFFF, 'mask 0x1FFFFFF would not be identity'   # every wq_0 + offset < nwd <= 2^25
    T = S.replace(f'uniform B1 {{ int WD[{NWD}]; vec4 SW4[{NSW}]; }};', f'uniform B1 {{ int WD[{nwd}]; vec4 SW4[{NSW}]; }};', 1)
    T = T.replace(f'const int wq_0 = ((nb * {G} + h0) * 576) & 0x1FFFFFF;', f'const int wq_0 = (nb * {st} + h0 * 576) & 0x1FFFFFF;   // H357 gen_wpd_v1 (by obl1vn): row-block pad {pad} ints', 1)
    T = T.replace('#version 460\n', f'#version 460\n// H357 gen_wpd_v1.py (by obl1vn): {name} = source with W row-block stride {G}x576+{pad} ints (bit-exact W layout pad); ONLY that edit\n', 1)
    a_l, b_l = S.split('\n'), T.split('\n'); b_l = b_l[:1] + b_l[2:]
    assert len(a_l) == len(b_l) and sum(1 for x, y in zip(a_l, b_l) if x != y) == 2, name
    o = os.path.join(outd, name)
    assert not os.path.exists(o + '/gemm.comp'), o + ' exists (never overwrite)'
    os.makedirs(o, exist_ok=True)
    open(o + '/gemm.comp', 'w').write(T)
    open(o + '/meta.txt', 'w').write(meta + f' WPAD={pad} WPADSRC={src}\n')
    open(o + '/wg.txt', 'w').write(' '.join(wg) + '\n')
    if os.environ.get('WPD_NODATA') != '1':
        if raw is None: raw = open(b1, 'rb').read()
        cb = G * 576 * 4; out = bytearray(nwd * 4 + NSW * 16); zp = bytes(pad * 4)
        for nb in range(NB):
            out[nb * st * 4: nb * st * 4 + cb] = raw[nb * cb:(nb + 1) * cb]
        out[nwd * 4:] = raw[NWD * 4:]
        for nb in (0, 1, NB // 2, NB - 1):   # spot-check the relayout + pads are zero
            assert out[nb * st * 4: nb * st * 4 + cb] == raw[nb * cb:(nb + 1) * cb] and out[nb * st * 4 + cb:(nb + 1) * st * 4] == zp
        assert out[nwd * 4:] == raw[NWD * 4:] and len(out) == nwd * 4 + NSW * 16
        open(o + '/b1.bin', 'wb').write(out); del out
        os.symlink(b0, o + '/b0.bin')
    ok = compile_(o) and ok
    print(f'{name}: PAD {pad} ints ({pad * 4} B), stride {st} ints = {st * 4} B ({st * 4 / 4096:.4f} x 4 KB), WD {nwd}, b1 {nwd * 4 + NSW * 16} B')
sys.exit(0 if ok else 1)
