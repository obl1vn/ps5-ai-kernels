#!/usr/bin/env python3
# gen_g6_v1.py - H294 (agent gemm, by obl1vn, GPL-3.0): n4s PORT step 2 = the 4096-prefill gate/up SHAPE (M 4096 tokens, N 28672, K 4096) + fused SiLU.
# H293: the n4s body won on qkv (q4h 0.8551x production qkvpk16, 114.1 TOPS). Pre-registered next = gu (N 28672 + SiLU) port. Made from gen_q6_v1.py (qkv port).
# gu only changes N vs n4s: X is the SAME buffer (b0 = n4g's b0). W gets 1792 row blocks of 16 (nb) instead of 256 (28 row super-blocks rs of 64 nb).
# Data (exact-gate trick, no new reference): W rows 4096k .. 4096k+4095 = COPIES of rows 0..4095 for k = 1..6 (WD + SW replicated 7x)
#   -> each 4096-row block of g4f's fp32 y must be BYTE-IDENTICAL to n4s's y (md5 18fa922538a7).
# Shader edits vs n4g text (asserted counts):
#   g4f: B1 WD 4718592 -> 33030144 ints, SW4 1024 -> 7168; B2 Y 16908288 -> 118358016 floats; old-WG split 2752 -> 19264 (28 rs x 688);
#        WG count 688 -> 4816 (512 thr). W base mask 0x7FFFFF -> 0x1FFFFFF (still an identity: max wq + 575 = 33030143 < 33554431; same folding argument).
#   g4s: g4f + ONE change: the production gupk16 SiLU epilogue (GU=1 GUACT=silu): per 16-row block, rows 0..7 = gate, rows 8..15 = up (production W layout),
#        act(r) = g / (1.0 + exp(-g)) * u with g = row r, u = row r + 8 (same fp32 value expression as g4f, constant 256.0 kept for the exact gate),
#        uint Y2[29589504] = packHalf2x16(act(2j), act(2j+1)) at Y2[(nb * 4 + j) * 4128 + m0 + off] (= production gupk16 Y2 layout and size).
# usage: gen_g6_v1.py N4G_CASE OUT_DIR -> OUT/g4f, OUT/g4s (gemm.comp + .spv, meta.txt, wg.txt, b0/b1 symlinks), OUT/b1g.bin (shared W), OUT/pg (production gupk16 links)
#        env G6_GLSLANG (default glslangValidator; 'true' = skip compile), G6_PG = production gupk16 case dir (default cases/pkc_v1/gupk16)
import os, subprocess, sys
src, outd = sys.argv[1], sys.argv[2]
s = open(src + '/gemm.comp').read()
meta = open(src + '/meta.txt').read().strip()
assert open(src + '/wg.txt').read().split() == ['688', '512']
assert ' N=4096 ' in ' ' + meta + ' ' and ' groups=688 ' in ' ' + meta + ' ' and ' ybytes=67633152 ' in ' ' + meta + ' '
def rep(t, a, b, n=1):
    c = t.count(a); assert c == n, (a[:90], c, n); return t.replace(a, b)
NBK = 1792; NOWG = 28 * 688; NWG = NOWG // 4; YF = 28672 * 4128; Y2N = NBK * 4 * 4128
assert NOWG == 19264 and NWG == 4816 and YF == 118358016 and Y2N == 29589504
B1O = 'layout(scalar, binding = 1) uniform B1 { int WD[4718592]; vec4 SW4[1024]; };'
B1N = f'layout(scalar, binding = 1) uniform B1 {{ int WD[{NBK * 32 * 576}]; vec4 SW4[{NBK * 4}]; }};'
B2O = 'layout(std430, binding = 2) writeonly buffer B2 { float Y[16908288]; };'
MAPO = '    const int ks = owg / 2752, wid = owg % 2752;'
MAPN = '    const int ks = owg / 19264, wid = owg % 19264;   // H294 gen_g6_v1: gu N 28672 = 448 nbw x 43 mb = 19264 old WGs (by obl1vn)'
MSKO = '        const int wq_0 = ((nb * 32 + h0) * 576) & 0x7FFFFF;'
MSKN = '        const int wq_0 = ((nb * 32 + h0) * 576) & 0x1FFFFFF;   // H294: identity for nb < 1792 (by obl1vn)'
assert (NBK - 1) * 32 * 576 + 31 * 576 + 575 < 0x1FFFFFF
t = rep(s, B1O, B1N); t = rep(t, MAPO, MAPN); t = rep(t, MSKO, MSKN)
assert t.count('& 0x') == 1 and t.count('ks * 16908288') == 48 and t.count('Y[') == 48 + 1
g4f = rep(t, B2O, f'layout(std430, binding = 2) writeonly buffer B2 {{ float Y[{YF}]; }};')
g4f = rep(g4f, 'ks * 16908288', f'ks * {YF}', 48)
# g4s: replace the 48 fp32 stores by 24 SiLU(gate) * up values in 12 packed stores (production gupk16 Y2 layout)
L = t.split('\n')
st = [i for i, l in enumerate(L) if l.startswith('    Y[ks * 16908288 + (nb * 16 + ')]
assert len(st) == 48 and st == list(range(st[0], st[0] + 48))
exp = {}
for sname, off in (('a', 0), ('b', 32), ('c', 64)):
    for r in range(16):
        exp[(sname, r)] = f'    Y[ks * 16908288 + (nb * 16 + {r}) * 4128 + m0 + {off}] = float(f{sname}{r}) * (SW4[nb * 4 + {r // 4}].{"xyzw"[r % 4]} * 256.0);'
assert [L[i] for i in st] == [exp[(sn, r)] for sn in 'abc' for r in range(16)], 'store block not n4g form'
V = lambda sn, r: f'float(f{sn}{r}) * (SW4[nb * 4 + {r // 4}].{"xyzw"[r % 4]} * 256.0)'
NEWST = []
for sn, off in (('a', 0), ('b', 32), ('c', 64)):
    for r in range(8):
        NEWST.append(f'    {{ const float g = {V(sn, r)}, u = {V(sn, r + 8)};')
        NEWST.append(f'      act{sn}{r} = g / (1.0 + exp(-g)) * u; }}')
        if r % 2 == 1:
            NEWST.append(f'    Y2[ks * {Y2N} + (nb * 4 + {r // 2}) * 4128 + m0 + {off}] = packHalf2x16(vec2(act{sn}{r - 1}, act{sn}{r}));')
DECL = '    float ' + ', '.join(f'act{sn}{r}' for sn in 'abc' for r in range(8)) + ';   // H294 gen_g6_v1: production gupk16 SiLU epilogue (by obl1vn)'
Lh = L[:st[0]] + [DECL] + NEWST + L[st[0] + 48:]
g4s = '\n'.join(Lh)
g4s = rep(g4s, B2O, f'layout(std430, binding = 2) writeonly buffer B2 {{ uint Y2[{Y2N}]; }};')
assert 'Y[' not in g4s.replace('Y2[', '') and g4s.count('packHalf2x16') == 12 and g4s.count('exp(-g)') == 24
# python mirror of the mapping: 4816 WGs x 4 HF x 4 RB -> every (nb 0..1791, mb 0..42) tile exactly once
def old_map(owg):
    ks, wid = divmod(owg, NOWG); rs, rr = divmod(wid, 688); tc = rr // 128
    if tc < 5: inner = rr % 128; nbw = rs * 16 + inner // 8; mb = tc * 8 + inner % 8
    else: inner = rr - 640; nbw = rs * 16 + inner // 3; mb = 40 + inner % 3
    return ks, nbw, mb
cnt = {}; wsh = 0
for gw in range(NWG):
    hv = [old_map(gw * 4 + HF) for HF in range(4)]
    assert all(h[0] == 0 for h in hv)
    wsh += len({h[1] for h in hv}) == 1
    for _, nbw, mb in hv:
        for RB in range(4): cnt[(nbw * 4 + RB, mb)] = cnt.get((nbw * 4 + RB, mb), 0) + 1
assert set(cnt) == {(nb, mb) for nb in range(NBK) for mb in range(43)} and all(v == 1 for v in cnt.values()), 'coverage'
assert wsh == 28 * 160, wsh   # 28 rs x 160 WGs whose 4 HF share one nbw (n4s: 640/688)
# data: W rows 4096k.. = copies of rows 0..4095 (k = 1..6)
os.makedirs(outd, exist_ok=True)
b1 = open(os.path.realpath(src + '/b1.bin'), 'rb').read()
NWD = 4718592 * 4; assert len(b1) == NWD + 4096 * 4
wd, sw = b1[:NWD], b1[NWD:]
b1g = wd * 7 + sw * 7
assert len(b1g) == (NBK * 32 * 576 + NBK * 4 * 4) * 4
bq = os.path.join(outd, 'b1g.bin')
if not (os.path.exists(bq) and os.path.getsize(bq) == len(b1g) and open(bq, 'rb').read() == b1g): open(bq, 'wb').write(b1g)
hdr = {'g4f': '// g4f (gen_g6_v1.py H294, by obl1vn): n4g/n4s body at the 4096-prefill gate/up shape N 28672 (fp32 Y); W rows 4096k.. = copies of rows 0..4095 in the data',
       'g4s': '// g4s (gen_g6_v1.py H294, by obl1vn): g4f + production gupk16 SiLU epilogue (rows 0..7 gate, 8..15 up per 16-row block; packHalf2x16 act pairs)'}
yb = {'g4f': YF * 4, 'g4s': Y2N * 4}
bad = 0
for nm, txt in (('g4f', g4f), ('g4s', g4s)):
    txt = txt.replace('\n', '\n' + hdr[nm] + '\n', 1)
    assert txt.count('{') == txt.count('}') and txt.count('sdot(') == s.count('sdot(')
    d = os.path.join(outd, nm); os.makedirs(d, exist_ok=True)
    open(d + '/gemm.comp', 'w').write(txt)
    for f, tg in (('b0.bin', os.path.realpath(src + '/b0.bin')), ('b1.bin', os.path.realpath(bq))):
        p = os.path.join(d, f)
        if os.path.lexists(p): os.remove(p)
        os.symlink(tg, p)
    m = meta.replace(' N=4096 ', ' N=28672 ').replace('groups=688', f'groups={NWG}').replace('ybytes=67633152', f'ybytes={yb[nm]}')
    open(d + '/meta.txt', 'w').write(m + f' G6={nm}\n')
    open(d + '/wg.txt', 'w').write(f'{NWG} 512\n')
    gl = os.environ.get('G6_GLSLANG', 'glslangValidator')
    r = subprocess.run([gl, '--target-env', 'vulkan1.3', '-S', 'comp', '-o', d + '/gemm.spv', d + '/gemm.comp'], capture_output=True, text=True)
    ok = r.returncode == 0; bad += not ok
    print(f'{nm}: {txt.count(chr(10))} lines, sdot {txt.count("sdot(") - 1}, stores {txt.count("Y[") + txt.count("Y2[") - 1}, ybytes {yb[nm]}, compile {"OK" if ok else "FAIL " + r.stdout[-600:] + r.stderr[-300:]}')
# production gate/up (H230 K = plan_K4 gu shader) as the same-shape timing reference
pg = os.environ.get('G6_PG', 'cases/pkc_v1/gupk16'); d = os.path.join(outd, 'pg'); os.makedirs(d, exist_ok=True)
for f in ('gemm.spv', 'gemm.comp', 'b0.bin', 'b1.bin'):
    p = os.path.join(d, f)
    if os.path.lexists(p): os.remove(p)
    os.symlink(os.path.realpath(os.path.join(pg, f)), p)
open(d + '/meta.txt', 'w').write('M=4096 N=28672 K=4096 groups=19264 ybytes=118358016 G6=pg (production gupk16, plan_K4)\n')
open(d + '/wg.txt', 'w').write('19264 128\n')
print(f'gen_g6_v1: {outd}: mapping {NWG} WGs covers {NBK} x 43 tiles once, W-sharing WGs {wsh}/{NWG}; b1g {len(b1g)} B (rows 4096k.. = rows 0..4095); pg -> {pg}')
sys.exit(1 if bad else 0)
