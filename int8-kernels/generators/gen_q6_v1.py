#!/usr/bin/env python3
# gen_q6_v1.py - H291 (agent gemm, by obl1vn, GPL-3.0): n4s PORT step 1 = the 4096-prefill qkv SHAPE (M 4096 tokens, N 6144, K 4096).
# H290 closed the wave-role lever (n4s order best); pre-registered next = port n4s (GEMM best 110.2 TOPS on 4096^3) into the 4096 prefill shapes.
# qkv only changes N vs n4s: X (tokens, K, GS256-tied SX) is the SAME buffer, so b0 = n4g's b0. W gets 384 row blocks of 16 (nb) instead of 256.
# Data (exact-gate trick, no new reference): W rows 4096..6143 = COPIES of rows 0..2047 (WD of nb 0..127 appended, SW rows 0..2047 appended).
#   -> y rows 0..4095 must be BYTE-IDENTICAL to n4s's y (md5 18fa922538a7) and rows 4096..6143 must equal rows 0..2047 (same data, same code per tile).
# Shader edits vs n4g text (asserted counts):
#   q4f: B1 WD 4718592 -> 7077888 ints, SW4 1024 -> 1536; B2 Y 16908288 -> 25362432 floats (ks * stride same); old-WG split 2752 -> 4128 (rs 0..5 = 6 row
#        super-blocks of 16 nbw x 43 mb, same tc/inner order as production qkvpk16: 'ks = WG / 4128, wid = WG % 4128'); WG count 688 -> 1032 (512 thr).
#        wq mask 0x7FFFFF stays an identity (max wq = 7077887 < 8388607) -> same folded W offsets.
#   q4h: q4f + ONE change: the production Y2 epilogue layout (uint Y2[12681216] = packHalf2x16 row pairs, Y2[(nb*8 + i)*4128 + m0 + off] = (row 2i, row 2i+1)),
#        same fp32 expression per value as q4f (float(f) * (SW * 256.0)) -> Y2 must equal fp16(q4f y) exactly (checked by q6_check_v1.py, RNE or RTZ model).
#        (The 12-MAC truncation-bias constant (production 256.3578632, H268 256.619) is NOT folded here: kept 256.0 so the exact gate holds; integration step.)
# usage: gen_q6_v1.py N4G_CASE OUT_DIR      -> OUT/q4f, OUT/q4h (gemm.comp + .spv, meta.txt, wg.txt, b0 symlink), OUT/b1q.bin (shared W), OUT/pq (production qkvpk16 links)
#        env Q6_GLSLANG (default glslangValidator; 'true' = skip compile), Q6_PQ = production qkvpk16 case dir (default cases/pkc_v1/qkvpk16)
import os, subprocess, sys
src, outd = sys.argv[1], sys.argv[2]
s = open(src + '/gemm.comp').read()
meta = open(src + '/meta.txt').read().strip()
assert open(src + '/wg.txt').read().split() == ['688', '512']
assert ' N=4096 ' in ' ' + meta + ' ' and ' groups=688 ' in ' ' + meta + ' ' and ' ybytes=67633152 ' in ' ' + meta + ' '
def rep(t, a, b, n=1):
    c = t.count(a); assert c == n, (a[:90], c, n); return t.replace(a, b)
B1O = 'layout(scalar, binding = 1) uniform B1 { int WD[4718592]; vec4 SW4[1024]; };'
B1N = 'layout(scalar, binding = 1) uniform B1 { int WD[7077888]; vec4 SW4[1536]; };'
B2O = 'layout(std430, binding = 2) writeonly buffer B2 { float Y[16908288]; };'
MAPO = '    const int ks = owg / 2752, wid = owg % 2752;'
MAPN = '    const int ks = owg / 4128, wid = owg % 4128;   // H291 gen_q6_v1: qkv N 6144 = 96 nbw x 43 mb = 4128 old WGs (by obl1vn)'
assert s.count('& 0x7FFFFF') == 1 and (383 * 32 + 31) * 576 + 575 < 0x7FFFFF
t = rep(s, B1O, B1N); t = rep(t, MAPO, MAPN)
assert t.count('ks * 16908288') == 48 and t.count('Y[') == 48 + 1
q4f = rep(t, B2O, 'layout(std430, binding = 2) writeonly buffer B2 { float Y[25362432]; };')
q4f = rep(q4f, 'ks * 16908288', 'ks * 25362432', 48)
# q4h: replace the 48 fp32 stores by 24 packed row-pair stores (production qkvpk16 Y2 layout)
L = t.split('\n')
st = [i for i, l in enumerate(L) if l.startswith('    Y[ks * 16908288 + (nb * 16 + ')]
assert len(st) == 48 and st == list(range(st[0], st[0] + 48))
exp = {}
for sname, off in (('a', 0), ('b', 32), ('c', 64)):
    for r in range(16):
        exp[(sname, r)] = (f'    Y[ks * 16908288 + (nb * 16 + {r}) * 4128 + m0 + {off}] = float(f{sname}{r}) * (SW4[nb * 4 + {r // 4}].{"xyzw"[r % 4]} * 256.0);', off)
assert [L[i] for i in st] == [exp[(sn, r)][0] for sn in 'abc' for r in range(16)], 'store block not n4g form'
V = lambda sn, r: f'float(f{sn}{r}) * (SW4[nb * 4 + {r // 4}].{"xyzw"[r % 4]} * 256.0)'
NEWST = []
for sn, off in (('a', 0), ('b', 32), ('c', 64)):
    for i in range(8):
        NEWST.append(f'    Y2[ks * 12681216 + (nb * 8 + {i}) * 4128 + m0 + {off}] = packHalf2x16(vec2({V(sn, 2 * i)}, {V(sn, 2 * i + 1)}));')
Lh = L[:st[0]] + NEWST + L[st[0] + 48:]
q4h = '\n'.join(Lh)
q4h = rep(q4h, B2O, 'layout(std430, binding = 2) writeonly buffer B2 { uint Y2[12681216]; };')
assert 'Y[' not in q4h.replace('Y2[', '') and q4h.count('packHalf2x16') == 24
# python mirror of the mapping: 1032 WGs x 4 HF x 4 RB -> every (nb 0..383, mb 0..42) tile exactly once
def old_map(owg):
    ks, wid = divmod(owg, 4128); rs, rr = divmod(wid, 688); tc = rr // 128
    if tc < 5: inner = rr % 128; nbw = rs * 16 + inner // 8; mb = tc * 8 + inner % 8
    else: inner = rr - 640; nbw = rs * 16 + inner // 3; mb = 40 + inner % 3
    return ks, nbw, mb
cnt = {}; wsh = 0
for g in range(1032):
    hv = [old_map(g * 4 + HF) for HF in range(4)]
    assert all(h[0] == 0 for h in hv)
    wsh += len({h[1] for h in hv}) == 1
    for _, nbw, mb in hv:
        for RB in range(4): cnt[(nbw * 4 + RB, mb)] = cnt.get((nbw * 4 + RB, mb), 0) + 1
assert set(cnt) == {(nb, mb) for nb in range(384) for mb in range(43)} and all(v == 1 for v in cnt.values()), 'coverage'
assert wsh == 960, wsh   # 6 rs x 160 WGs whose 4 HF share one nbw (n4s: 640/688)
# data: W rows 4096..6143 = copies of rows 0..2047
os.makedirs(outd, exist_ok=True)
b1 = open(os.path.realpath(src + '/b1.bin'), 'rb').read()
NWD = 4718592 * 4; assert len(b1) == NWD + 4096 * 4
wd, sw = b1[:NWD], b1[NWD:]
b1q = wd + wd[:128 * 32 * 576 * 4] + sw + sw[:2048 * 4]
assert len(b1q) == (7077888 + 1536 * 4) * 4
bq = os.path.join(outd, 'b1q.bin')
if not (os.path.exists(bq) and open(bq, 'rb').read() == b1q): open(bq, 'wb').write(b1q)
hdr = {'q4f': '// q4f (gen_q6_v1.py H291, by obl1vn): n4g/n4s body at the 4096-prefill qkv shape N 6144 (fp32 Y); W rows 4096.. = copies of rows 0..2047 in the data',
       'q4h': '// q4h (gen_q6_v1.py H291, by obl1vn): q4f + production qkvpk16 Y2 epilogue (packHalf2x16 row pairs); same fp32 values as q4f before the fp16 pack'}
yb = {'q4f': 6144 * 4128 * 4, 'q4h': 12681216 * 4}
bad = 0
for nm, txt in (('q4f', q4f), ('q4h', q4h)):
    txt = txt.replace('\n', '\n' + hdr[nm] + '\n', 1)
    assert txt.count('{') == txt.count('}') and txt.count('sdot(') == s.count('sdot(')
    d = os.path.join(outd, nm); os.makedirs(d, exist_ok=True)
    open(d + '/gemm.comp', 'w').write(txt)
    for f, tg in (('b0.bin', os.path.realpath(src + '/b0.bin')), ('b1.bin', os.path.realpath(bq))):
        p = os.path.join(d, f)
        if os.path.lexists(p): os.remove(p)
        os.symlink(tg, p)
    m = meta.replace(' N=4096 ', ' N=6144 ').replace('groups=688', 'groups=1032').replace('ybytes=67633152', f'ybytes={yb[nm]}')
    open(d + '/meta.txt', 'w').write(m + f' Q6={nm}\n')
    open(d + '/wg.txt', 'w').write('1032 512\n')
    gl = os.environ.get('Q6_GLSLANG', 'glslangValidator')
    r = subprocess.run([gl, '--target-env', 'vulkan1.3', '-S', 'comp', '-o', d + '/gemm.spv', d + '/gemm.comp'], capture_output=True, text=True)
    ok = r.returncode == 0; bad += not ok
    print(f'{nm}: {txt.count(chr(10))} lines, sdot {txt.count("sdot(") - 1}, stores {txt.count("Y[") + txt.count("Y2[") - 1}, ybytes {yb[nm]}, compile {"OK" if ok else "FAIL " + r.stdout[-600:] + r.stderr[-300:]}')
# production qkv (H230 K = plan_K4 qkv shader) as the same-shape timing reference
pq = os.environ.get('Q6_PQ', 'cases/pkc_v1/qkvpk16'); d = os.path.join(outd, 'pq'); os.makedirs(d, exist_ok=True)
for f in ('gemm.spv', 'gemm.comp', 'b0.bin', 'b1.bin'):
    p = os.path.join(d, f)
    if os.path.lexists(p): os.remove(p)
    os.symlink(os.path.realpath(os.path.join(pq, f)), p)
open(d + '/meta.txt', 'w').write('M=4096 N=6144 K=4096 groups=4128 ybytes=50724864 Q6=pq (production qkvpk16, plan_K4)\n')
open(d + '/wg.txt', 'w').write('4128 128\n')
print(f'gen_q6_v1: {outd}: mapping 1032 WGs covers 384 x 43 tiles once, W-sharing WGs {wsh}/1032; b1q {len(b1q)} B (rows 4096.. = rows 0..2047); pq -> {pq}')
sys.exit(1 if bad else 0)
