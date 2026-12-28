#!/usr/bin/env python3
# gen_d6_v1.py - H295 (agent gemm, by obl1vn, GPL-3.0): n4s PORT step 3 = the 4096-prefill DOWN shape (M 4096 tokens, N 4096, K 14336 = 112 quant groups of 128).
# H294: the n4s body won on gate/up (g4s 0.8947x production gupk16, 113.9 TOPS). Pre-registered next = down port (K 14336). Made from gen_g6_v1.py / gen_q6_v1.py.
# Down only changes K vs n4s: N 4096 = the same 256 row blocks nb and the same 688-old-WG tile mapping; X gets 112 groups instead of 32 (per-group stride
# 129 x 352 ivec3 unchanged), W gets 112 groups per row block (wq = (nb * 112 + h0) * 576), the K loop runs over 56 (KS=1) or 14 (KS=4) steps of 2 groups.
# Variants (one change each vs the n4s text):
#   d4f: KS=4 split-K exactly like production dnpk16 ('ks = WG / 2752', 28 groups = 14 K steps per slice), 2752 WGs of 512 thr, fp32 Y 4 slices [4][4096][4128].
#   d4h: d4f + production dnpk16 Y2 epilogue: uint Y2[33816576], Y2[ks * 8454144 + (nb * 8 + i) * 4128 + m0 + off] = packHalf2x16(row 2i, row 2i+1)
#        (= production layout/size -> same reduce kernel downstream; constant 256.0 kept for the gate, the truncation-bias SWF is an integration step).
#   d1f: KS=1 (whole K in one WG, 56 K steps, 688 WGs) fp32 Y [4096][4128] -> would remove the 4-slice reduce (fewer launches / bytes) if accurate + fast.
#   d1h: d1f + the same packHalf2x16 epilogue, one slice (uint Y2[8454144]).
# Exact gates (no new reference needed; zero X groups add exactly +0 to an fp16 accumulator that is +0 / finite):
#   n4t  = n4s SPIR-V on n4g data with X groups 28..31 zeroed -> reference y = 14 of n4s's 16 K steps (md5 measured in-run).
#   d1z  = d1f SPIR-V on data D1: X groups 0..83 = 0, groups 84..111 = n4g groups 0..27  -> y must equal n4t (proves K addressing up to h0 = 111, nb * 112).
#   d4f  on data D4: X/SX group h = n4g group h % 28 (dense, realistic power) -> every one of the 4 slices must equal n4t (proves the split-K slices).
#   W (shared by D1/D4): WD group h of row block nb = n4g WD group h % 28 of nb; SW4 = n4g's.
#   d4h vs RTZ(fp16(d4f y)) 1-ulp gate (q6_check_v3); d1f (D4) vs the float64 sum of d4f's 4 slices: max rel < 1e-2, mean < 1e-3 (d6_eq_v1 sum).
# usage: gen_d6_v1.py N4G_CASE OUT_DIR  -> OUT/{n4t,d1z,d1f,d1h,d4f,d4h,pd} + OUT/x_n4t.bin, x_d1.bin, x_d4.bin, b1d.bin
#        env D6_GLSLANG (default glslangValidator; 'true' = skip compile), D6_PD = production dnpk16 case dir (default cases/pkc_v1/dnpk16)
import os, subprocess, sys
src, outd = sys.argv[1], sys.argv[2]
s = open(src + '/gemm.comp').read()
meta = open(src + '/meta.txt').read().strip()
assert open(src + '/wg.txt').read().split() == ['688', '512']
assert ' K=4096 ' in ' ' + meta + ' ' and ' groups=688 ' in ' ' + meta + ' ' and ' ybytes=67633152 ' in ' ' + meta + ' '
def rep(t, a, b, n=1):
    c = t.count(a); assert c == n, (a[:90], c, n); return t.replace(a, b)
NG = 112; XG = 129 * 352; NX3 = NG * XG; NSX = NG * 4128; NWD = 256 * NG * 576
assert NX3 == 5085696 and NSX == 462336 and NWD == 16515072
B0O = 'layout(scalar, binding = 0) readonly buffer B0 { ivec3 X3[1453056]; float SX[132096]; };'
B0N = f'layout(scalar, binding = 0) readonly buffer B0 {{ ivec3 X3[{NX3}]; float SX[{NSX}]; }};'
B1O = 'layout(scalar, binding = 1) uniform B1 { int WD[4718592]; vec4 SW4[1024]; };'
B1N = f'layout(scalar, binding = 1) uniform B1 {{ int WD[{NWD}]; vec4 SW4[1024]; }};'
B2O = 'layout(std430, binding = 2) writeonly buffer B2 { float Y[16908288]; };'
LPO = '    for (int hh = ks * 16; hh < (ks + 1) * 16; hh++) {'
LPN = lambda n: f'    for (int hh = ks * {n}; hh < (ks + 1) * {n}; hh++) {{   // H295 gen_d6_v1: down K 14336, {n} K steps of 2 groups per slice (by obl1vn)'
MSKO = '        const int wq_0 = ((nb * 32 + h0) * 576) & 0x7FFFFF;'
MSKN = '        const int wq_0 = ((nb * 112 + h0) * 576) & 0x1FFFFFF;   // H295: 112 groups per row block; identity (max 16515071) (by obl1vn)'
assert (255 * NG + 111) * 576 + 575 < 0x1FFFFFF
assert (111 * 129 + 42 * 3 + 2) * 352 + 31 + 320 == NX3 - 1 and 111 * 4128 + 42 * 96 + 31 + 64 < NSX
t = rep(s, B0O, B0N); t = rep(t, B1O, B1N); t = rep(t, MSKO, MSKN)
assert t.count('& 0x') == 1 and t.count('ks * 16908288') == 48 and t.count('Y[') == 48 + 1 and t.count('nb * 32') == 0
assert t.count('const int ks = owg / 2752, wid = owg % 2752;') == 1
VAR = {}
for ks_n, steps, tag in ((4, 14, 'd4'), (1, 56, 'd1')):
    u = rep(t, LPO, LPN(steps))
    VAR[tag + 'f'] = rep(u, B2O, f'layout(std430, binding = 2) writeonly buffer B2 {{ float Y[{ks_n * 16908288}]; }};')
    L = u.split('\n')
    st = [i for i, l in enumerate(L) if l.startswith('    Y[ks * 16908288 + (nb * 16 + ')]
    assert len(st) == 48 and st == list(range(st[0], st[0] + 48))
    exp = []
    for sn, off in (('a', 0), ('b', 32), ('c', 64)):
        for r in range(16):
            exp.append(f'    Y[ks * 16908288 + (nb * 16 + {r}) * 4128 + m0 + {off}] = float(f{sn}{r}) * (SW4[nb * 4 + {r // 4}].{"xyzw"[r % 4]} * 256.0);')
    assert [L[i] for i in st] == exp, 'store block not n4g form'
    V = lambda sn, r: f'float(f{sn}{r}) * (SW4[nb * 4 + {r // 4}].{"xyzw"[r % 4]} * 256.0)'
    NEWST = [f'    Y2[ks * 8454144 + (nb * 8 + {i}) * 4128 + m0 + {off}] = packHalf2x16(vec2({V(sn, 2 * i)}, {V(sn, 2 * i + 1)}));'
             for sn, off in (('a', 0), ('b', 32), ('c', 64)) for i in range(8)]
    h = '\n'.join(L[:st[0]] + NEWST + L[st[0] + 48:])
    h = rep(h, B2O, f'layout(std430, binding = 2) writeonly buffer B2 {{ uint Y2[{ks_n * 8454144}]; }};')
    assert 'Y[' not in h.replace('Y2[', '') and h.count('packHalf2x16') == 24
    VAR[tag + 'h'] = h
# python mirror of the mappings: d4 = 2752 WGs x 4 HF -> (ks 0..3, nb 0..255, mb 0..42) once, ks uniform per WG; d1 = 688 WGs, ks 0
def old_map(owg):
    ks, wid = divmod(owg, 2752); rs, rr = divmod(wid, 688); tc = rr // 128
    if tc < 5: inner = rr % 128; nbw = rs * 16 + inner // 8; mb = tc * 8 + inner % 8
    else: inner = rr - 640; nbw = rs * 16 + inner // 3; mb = 40 + inner % 3
    return ks, nbw, mb
WSH = {}
for tag, nwg, nks in (('d4', 2752, 4), ('d1', 688, 1)):
    cnt = {}; wsh = 0
    for gw in range(nwg):
        hv = [old_map(gw * 4 + HF) for HF in range(4)]
        assert len({x[0] for x in hv}) == 1
        wsh += len({x[1] for x in hv}) == 1
        for ks, nbw, mb in hv:
            for RB in range(4): cnt[(ks, nbw * 4 + RB, mb)] = cnt.get((ks, nbw * 4 + RB, mb), 0) + 1
    assert set(cnt) == {(k, nb, mb) for k in range(nks) for nb in range(256) for mb in range(43)} and all(v == 1 for v in cnt.values()), tag
    assert wsh == 640 * nks, (tag, wsh); WSH[tag] = wsh
# K coverage: slice ks covers groups ks*28 .. ks*28+27 (d4) / 0..111 (d1), in pairs (2hh, 2hh+1)
assert sorted(g for ks in range(4) for hh in range(ks * 14, (ks + 1) * 14) for g in (2 * hh, 2 * hh + 1)) == list(range(112))
# ---- data ----
os.makedirs(outd, exist_ok=True)
b0 = open(os.path.realpath(src + '/b0.bin'), 'rb').read(); b1 = open(os.path.realpath(src + '/b1.bin'), 'rb').read()
XB = XG * 12; SB = 4128 * 4; WB = 576 * 4
assert len(b0) == 32 * XB + 32 * SB and len(b1) == 4718592 * 4 + 1024 * 16
xg = [b0[g * XB:(g + 1) * XB] for g in range(32)]; sx = b0[32 * XB:]; sg = [sx[g * SB:(g + 1) * SB] for g in range(32)]
Z = bytes(XB)
x_n4t = b''.join(xg[:28]) + Z * 4 + sx
x_d1 = Z * 84 + b''.join(xg[:28]) + b''.join(sg[h % 28] for h in range(NG))
x_d4 = b''.join(xg[h % 28] for h in range(NG)) + b''.join(sg[h % 28] for h in range(NG))
wd = b1[:4718592 * 4]; sw = b1[4718592 * 4:]
b1d = b''.join(wd[(nb * 32 + h % 28) * WB:(nb * 32 + h % 28 + 1) * WB] for nb in range(256) for h in range(NG)) + sw
assert len(x_n4t) == len(b0) and len(x_d1) == len(x_d4) == NX3 * 12 + NSX * 4 and len(b1d) == NWD * 4 + 1024 * 16
assert x_d4[84 * XB:112 * XB] == x_d1[84 * XB:112 * XB] == b0[:28 * XB]
def wr(name, data):
    p = os.path.join(outd, name)
    if not (os.path.exists(p) and os.path.getsize(p) == len(data) and open(p, 'rb').read() == data): open(p, 'wb').write(data)
    return os.path.realpath(p)
P = {'x_n4t': wr('x_n4t.bin', x_n4t), 'x_d1': wr('x_d1.bin', x_d1), 'x_d4': wr('x_d4.bin', x_d4), 'b1d': wr('b1d.bin', b1d)}
def link(d, f, tg):
    p = os.path.join(d, f)
    if os.path.lexists(p): os.remove(p)
    os.symlink(tg, p)
HDR = {'d4f': '// d4f (gen_d6_v1.py H295, by obl1vn): n4g/n4s body at the 4096-prefill down shape K 14336, KS=4 split like production dnpk16 (fp32 Y 4 slices)',
       'd4h': '// d4h (gen_d6_v1.py H295, by obl1vn): d4f + production dnpk16 Y2 epilogue (packHalf2x16 row pairs, 4 slices, same layout/size)',
       'd1f': '// d1f (gen_d6_v1.py H295, by obl1vn): n4g/n4s body at the down shape K 14336, KS=1 (whole K per WG, 56 K steps; fp32 Y, no reduce needed)',
       'd1h': '// d1h (gen_d6_v1.py H295, by obl1vn): d1f + packHalf2x16 row-pair epilogue (one slice of the dnpk16 Y2 layout)'}
YB = {'d4f': 4 * 16908288 * 4, 'd4h': 4 * 8454144 * 4, 'd1f': 16908288 * 4, 'd1h': 8454144 * 4}
GR = {'d4f': 2752, 'd4h': 2752, 'd1f': 688, 'd1h': 688}
bad = 0
gl = os.environ.get('D6_GLSLANG', 'glslangValidator')
for nm in ('d4f', 'd4h', 'd1f', 'd1h'):
    txt = VAR[nm].replace('\n', '\n' + HDR[nm] + '\n', 1)
    assert txt.count('{') == txt.count('}') and txt.count('sdot(') == s.count('sdot(')
    d = os.path.join(outd, nm); os.makedirs(d, exist_ok=True)
    open(d + '/gemm.comp', 'w').write(txt)
    link(d, 'b0.bin', P['x_d4']); link(d, 'b1.bin', P['b1d'])
    m = meta.replace(' K=4096 ', ' K=14336 ').replace(' KS=1 ', f' KS={4 if nm[1] == "4" else 1} ').replace('groups=688', f'groups={GR[nm]}').replace('ybytes=67633152', f'ybytes={YB[nm]}')
    open(d + '/meta.txt', 'w').write(m + f' D6={nm}\n'); open(d + '/wg.txt', 'w').write(f'{GR[nm]} 512\n')
    r = subprocess.run([gl, '--target-env', 'vulkan1.3', '-S', 'comp', '-o', d + '/gemm.spv', d + '/gemm.comp'], capture_output=True, text=True)
    ok = r.returncode == 0; bad += not ok
    print(f'{nm}: {txt.count(chr(10))} lines, sdot {txt.count("sdot(") - 1}, stores {txt.count("Y[") + txt.count("Y2[") - 1}, groups {GR[nm]}, ybytes {YB[nm]}, compile {"OK" if ok else "FAIL " + r.stdout[-600:] + r.stderr[-300:]}')
# gate-only cases: n4t (n4s SPIR-V, X groups 28..31 zeroed) and d1z (d1f SPIR-V, zero-prefix data D1)
for nm, spv, b0p, b1p, mt, gr in (('n4t', os.path.realpath(src + '/gemm.spv'), P['x_n4t'], os.path.realpath(src + '/b1.bin'), meta + ' D6=n4t', 688),
                                  ('d1z', os.path.realpath(os.path.join(outd, 'd1f', 'gemm.spv')), P['x_d1'], P['b1d'], open(os.path.join(outd, 'd1f', 'meta.txt')).read().strip().replace('D6=d1f', 'D6=d1z'), 688)):
    d = os.path.join(outd, nm); os.makedirs(d, exist_ok=True)
    link(d, 'gemm.spv', spv); link(d, 'b0.bin', b0p); link(d, 'b1.bin', b1p)
    open(d + '/meta.txt', 'w').write(mt + '\n'); open(d + '/wg.txt', 'w').write(f'{gr} 512\n')
# production down (dnpk16 = plan_K4 dn shader, KS=4, 11008 x 128 thr) as the same-shape timing reference
pd = os.environ.get('D6_PD', 'cases/pkc_v1/dnpk16'); d = os.path.join(outd, 'pd'); os.makedirs(d, exist_ok=True)
for f in ('gemm.spv', 'gemm.comp', 'b0.bin', 'b1.bin'): link(d, f, os.path.realpath(os.path.join(pd, f)))
open(d + '/meta.txt', 'w').write('M=4096 N=4096 K=14336 KS=4 groups=11008 ybytes=135266304 D6=pd (production dnpk16, plan_K4)\n')
open(d + '/wg.txt', 'w').write('11008 128\n')
print(f'gen_d6_v1: {outd}: d4 2752 WGs / d1 688 WGs cover (ks, 256 nb, 43 mb) once, W-sharing WGs d4 {WSH["d4"]}/2752 d1 {WSH["d1"]}/688; '
      f'x_d1/x_d4 {len(x_d4)} B, b1d {len(b1d)} B (W group h = n4g group h % 28); pd -> {pd}')
sys.exit(1 if bad else 0)
