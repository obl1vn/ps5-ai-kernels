#!/usr/bin/env python3
# gen_o6_v1.py - H296 (agent gemm, by obl1vn, GPL-3.0): n4s PORT step 4 = the 4096-prefill o-proj (M 4096 tokens, N 4096, K 4096 = the n4s shape itself)
# with the PRODUCTION opk16 epilogue: fp32 residual-stream read-modify-write  Y[i] = (value) + Y[i]  (opk16: 2752 x 128-thr WGs, KS=1, fp32 Y in place).
# H293-H295: the n4s body beat production qkv (0.855x), gu (0.895x), down (0.900x). o = the last GEMM; production opk16 is the slowest 4096 GEMM (87 TOPS, pxp_v1).
# ONE change vs n4g text: B2 'writeonly buffer' -> 'buffer', and each of the 48 stores 'Y[idx] = v;' -> 'Y[idx] = v + Y[idx];' (same idx, same v expression,
# 256.0 kept for the exact gate like q4h/g4s/d4h; the production 256.3578632 bias fold is the integration step). Same X3/W/SW buffers as n4g (b0/b1 links).
# Data: yinit.bin = residual R [4096][4128] fp32, deterministic (shake_256 seed 'o6_v1 residual by obl1vn' -> int32 * 2^-25 -> fp32, |R| < 64 ~ realistic vs max|y| 263).
#   Gate (o6_check_v1.py): dump o4r with GEMM_YINIT=R, INNER 1 -> every value = R + p (p = n4s's exact fp16 accumulator * fp32 scale) rounded once (fma model)
#   or y_n4s + R rounded (separate model); best model >= 99.99 % and every value within 1 fp32 ulp of the exact R + p.
# usage: gen_o6_v1.py N4G_CASE OUT_DIR   -> OUT/o4r (gemm.comp + .spv, meta.txt, wg.txt, b0/b1 links, yinit.bin link), OUT/r_o6.bin, OUT/po (production opk16 links)
#        env O6_GLSLANG (default glslangValidator; 'true' = skip compile), O6_PO = production opk16 case dir (default cases/pkc_v1/opk16)
import array, hashlib, os, subprocess, sys
src, outd = sys.argv[1], sys.argv[2]
s = open(src + '/gemm.comp').read()
meta = open(src + '/meta.txt').read().strip()
assert open(src + '/wg.txt').read().split() == ['688', '512']
assert ' N=4096 ' in ' ' + meta + ' ' and ' groups=688 ' in ' ' + meta + ' ' and ' ybytes=67633152 ' in ' ' + meta + ' '
def rep(t, a, b, n=1):
    c = t.count(a); assert c == n, (a[:90], c, n); return t.replace(a, b)
B2O = 'layout(std430, binding = 2) writeonly buffer B2 { float Y[16908288]; };'
t = rep(s, B2O, 'layout(std430, binding = 2) buffer B2 { float Y[16908288]; };   // H296 o4r: residual read-modify-write (production opk16 form)')
L = t.split('\n')
st = [i for i, l in enumerate(L) if l.startswith('    Y[ks * 16908288 + (nb * 16 + ')]
assert len(st) == 48 and st == list(range(st[0], st[0] + 48))
k = 0
for sn, off in (('a', 0), ('b', 32), ('c', 64)):
    for r in range(16):
        idx = f'ks * 16908288 + (nb * 16 + {r}) * 4128 + m0 + {off}'
        old = f'    Y[{idx}] = float(f{sn}{r}) * (SW4[nb * 4 + {r // 4}].{"xyzw"[r % 4]} * 256.0);'
        assert L[st[k]] == old, (L[st[k]], old)
        L[st[k]] = f'    Y[{idx}] = float(f{sn}{r}) * (SW4[nb * 4 + {r // 4}].{"xyzw"[r % 4]} * 256.0) + Y[{idx}];'
        k += 1
o4r = '\n'.join(L)
assert o4r.count('+ Y[ks * 16908288') == 48 and o4r.count('writeonly') == s.count('writeonly') - 1
os.makedirs(outd, exist_ok=True)
# residual data
NE = 4096 * 4128
raw = hashlib.shake_256(b'o6_v1 residual by obl1vn').digest(NE * 4)
ii = array.array('i'); ii.frombytes(raw); assert len(ii) == NE
rr = array.array('f', (v * 2.0 ** -25 for v in ii))
rb = rr.tobytes(); assert len(rb) == NE * 4
rp = os.path.join(outd, 'r_o6.bin')
if not (os.path.exists(rp) and open(rp, 'rb').read() == rb): open(rp, 'wb').write(rb)
hdr = '// o4r (gen_o6_v1.py H296, by obl1vn): n4g/n4s body + production opk16 epilogue (fp32 residual read-modify-write Y = v + Y); 256.0 kept for the exact gate'
txt = o4r.replace('\n', '\n' + hdr + '\n', 1)
assert txt.count('{') == txt.count('}') and txt.count('sdot(') == s.count('sdot(')
d = os.path.join(outd, 'o4r'); os.makedirs(d, exist_ok=True)
open(d + '/gemm.comp', 'w').write(txt)
for f, tg in (('b0.bin', os.path.realpath(src + '/b0.bin')), ('b1.bin', os.path.realpath(src + '/b1.bin')), ('yinit.bin', os.path.realpath(rp))):
    p = os.path.join(d, f)
    if os.path.lexists(p): os.remove(p)
    os.symlink(tg, p)
open(d + '/meta.txt', 'w').write(meta + ' O6=o4r\n')
open(d + '/wg.txt', 'w').write('688 512\n')
gl = os.environ.get('O6_GLSLANG', 'glslangValidator')
r = subprocess.run([gl, '--target-env', 'vulkan1.3', '-S', 'comp', '-o', d + '/gemm.spv', d + '/gemm.comp'], capture_output=True, text=True)
ok = r.returncode == 0
print(f'o4r: {txt.count(chr(10))} lines, sdot {txt.count("sdot(") - 1}, RMW stores {txt.count("+ Y[ks")}, compile {"OK" if ok else "FAIL " + r.stdout[-600:] + r.stderr[-300:]}')
po = os.environ.get('O6_PO', 'cases/pkc_v1/opk16'); d = os.path.join(outd, 'po'); os.makedirs(d, exist_ok=True)
for f in ('gemm.spv', 'gemm.comp', 'b0.bin', 'b1.bin'):
    p = os.path.join(d, f)
    if os.path.lexists(p): os.remove(p)
    os.symlink(os.path.realpath(os.path.join(po, f)), p)
open(d + '/meta.txt', 'w').write('M=4096 N=4096 K=4096 groups=2752 ybytes=67633152 O6=po (production opk16, plan_K4, fp32 residual RMW)\n')
open(d + '/wg.txt', 'w').write('2752 128\n')
print(f'gen_o6_v1: {outd}: o4r (688 x 512), r_o6.bin {len(rb)} B (|R| max {max(abs(x) for x in rr[:1000000]):.3f} in first 1M), po -> {po}')
sys.exit(0 if ok else 1)
