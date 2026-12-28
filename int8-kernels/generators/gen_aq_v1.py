#!/usr/bin/env python3
# gen_aq_v1.py - H363 (agent gemm, by obl1vn, GPL-3.0): ATTENTION + o-INPUT QUANTIZER FUSION with GS128 o-input scales.
#   Text transforms only (asserted), three shaders + plans into OUT_DIR:
#   attq/attn.comp  = cases/at21/attn.comp (production attention v21) with the fp32 O epilogue replaced by the qo quantizer at GS128 (one head = one
#                     quant group): per-wave amax over its 32 dims, LDS exchange of the 4 waves (1 barrier, outside every branch), fp16-RTZ scale
#                     (packHalf2x16 as qo_R), roundEven * inv, clamp +-127, 33-dword 12-MAC layout, pad dword 32 = 0, SX[head * 4128 + m] = d.
#                     Output buffer = the qo output buffer (X3D int8 + SX) instead of fp32 AO.
#   qo128/quant.comp = cases/qpx_v1/qo_R/quant.comp minus the partner-group amax line (GS256 -> GS128). GPU reference for attq (must be bit-identical).
#   o128/gemm.comp  = cases/ob_v1/ob2/gemm.comp (production o) with each 66-term chain split into its two 33-term GS128 halves (_0 / _1 X terms,
#                     same term order) and two flushes per accumulator per K step (SX[h0], then SX[h1]). ONLY the X-scale granularity changes.
#   plan_dump.txt / plan_t1.txt / plan_t2.txt (gemm3 plans: at36 A attention prefix + both paths; t2 = new path first).
#   wdec.txt: decoded W offsets (row r, dword k) -> WD offset, parsed from ob2 (for the fp64 reference in aq_check_v1.py).
# usage: gen_aq_v1.py OUT_DIR   (env AQ_GLSLANG: glslangValidator command, 'none' = skip compile)
import os, re, subprocess, sys
G = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
assert not os.path.exists(OUT) or not os.listdir(OUT), OUT + ' exists and is not empty'
ATT = open(G + '/cases/at21/attn.comp').read()
QO = open(G + '/cases/qpx_v1/qo_R/quant.comp').read()
OB = open(G + '/cases/ob_v1/ob2/gemm.comp').read()
HDR = '// H363 gen_aq_v1.py (by obl1vn, GPL-3.0): '

# ---------- attq ----------
a = ATT
old_b2 = 'layout(std430, binding = 2) writeonly buffer B2 { float O[16908288]; };'
assert a.count(old_b2) == 1
a = a.replace(old_b2, 'layout(std430, binding = 2) writeonly buffer B2 { int X3D[4359168]; float SX[132096]; };   // H363: fused qo output (GS128)')
old_sh = 'shared float LM[32 * 5]; shared int PP[32 * 17]; shared float LS[32 * 5];'
assert a.count(old_sh) == 1
a = a.replace(old_sh, old_sh + ' shared float QAM[128];')
i0 = a.index('    if (m < 4096u) {\n        const float il = 1.0 / ls;\n')
tail = a[i0:]
lines = tail.split('\n')
assert lines[2].startswith('        O[(hq * 128u + w * 32u + 0u) * 4128u + m] = o0 * il;')
for d in range(32):
    assert lines[2 + d] == f'        O[(hq * 128u + w * 32u + {d}u) * 4128u + m] = o{d} * il;', lines[2 + d]
assert lines[34] == '    }' and lines[35] == '}' and all(l.strip() == '' for l in lines[36:])
assert a.count(' O[') == 32
E = []
E.append('    {   // H363 gen_aq_v1 (by obl1vn): fused GS128 o-input quantizer (= qo128 on the fp32 values o_d * il that v21 wrote to AO)')
E.append('        const float il = 1.0 / ls;')
for d in range(32):
    E.append(f'        const float v{d} = o{d} * il;')
E.append('        float amax = 0.0;')
for d in range(32):
    E.append(f'        amax = max(amax, abs(v{d}));')
E.append('        memoryBarrierShared();')
E.append('        QAM[w * 32u + l] = amax;')
E.append('        memoryBarrierShared();')
E.append('        barrier();   // workgroup-uniform: after the kb loop, outside every branch')
E.append('        amax = max(max(QAM[l], QAM[32u + l]), max(QAM[64u + l], QAM[96u + l]));')
E.append('        const float d = unpackHalf2x16(packHalf2x16(vec2(amax / 127.0, 0.0))).x;')
E.append('        const float inv = d > 0.0 ? 1.0 / d : 0.0;')
E.append('        if (m < 4096u) {')
E.append('            const uint xb = (hq * 129u + m / 32u) * 352u + (m % 32u);')
for i in range(8):
    E.append(f'            {{ const uint k = w * 8u + {i}u; const ivec4 q = ivec4(clamp(roundEven(vec4(v{4*i}, v{4*i+1}, v{4*i+2}, v{4*i+3}) * inv), -127.0, 127.0)) & 255;'
             f' X3D[(xb + (k / 3u) * 32u) * 3u + k % 3u] = q.x | (q.y << 8) | (q.z << 16) | (q.w << 24); }}')
E.append('            if (w == 3u) X3D[(xb + 320u) * 3u + 2u] = 0;   // pad dword 32 (12-MAC triple 10, z)')
E.append('            if (w == 0u) SX[hq * 4128u + m] = d;')
E.append('        }')
E.append('    }')
E.append('}')
a = a[:i0] + '\n'.join(E) + '\n'
assert a.startswith('#version')
a = a.replace('\n', '\n' + HDR + 'attq = cases/at21/attn.comp with the fp32 O epilogue -> fused GS128 qo quantizer (X3D + SX); ONLY the epilogue changed\n', 1)
assert a.startswith('#version')
assert re.search(r'[^A-Z]O\[', a) is None, 'fp32 O store left'

# ---------- qo128 ----------
q = QO
pl = '    amax = max(amax, PAM[t ^ 32u]);\n'
assert q.count(pl) == 1
q = q.replace(pl, '')
q = q.replace('\n', '\n' + HDR + 'qo128 = cases/qpx_v1/qo_R/quant.comp minus the partner-group amax line (GS256 -> GS128); ONLY that line\n', 1)
assert q.startswith('#version')

# ---------- o128 (g1x: ONE GS128 group per K step, 32 steps; = the pre-H256 loop form on the ob2 tile) ----------
o = OB
lines = o.split('\n')
CH = re.compile(r'^(\s*)int (i[abcd])(\d+) = (.*);$')
TERM = re.compile(r'sdot\((x[abcd]\d+_([01])\.[xyz]), WD\[wq_([01]) \+ (\d+)\], 0\)')
nch = 0; out = []; wdec = {}; nx1 = 0
for l in lines:
    mt = CH.match(l)
    if mt:
        ind, nm, r, body = mt.groups()
        terms = [m_.group(0) for m_ in TERM.finditer(body)]
        assert ' + '.join(terms) == body, (nm, r, 'term parse')
        assert len(terms) == 66, (nm, r, len(terms))
        g0 = []
        for t in terms:
            mm = TERM.fullmatch(t); assert mm, t
            xv, xg, wg, off = mm.groups(); assert xg == wg
            if xg == '0': g0.append(t)
            j_ = int(re.match(r'x[abcd](\d+)_', xv).group(1)); c = 'xyz'.index(xv[-1]); k = 3 * j_ + c
            wdec.setdefault(nm[1], {})[(int(r), k, xg)] = int(off)
        assert len(g0) == 33
        out.append(f'{ind}int {nm}{r} = ' + ' + '.join(g0) + ';')
        nch += 1; continue
    if re.match(r'^\s*const ivec3 x[abcd]\d+_1 = X3\[xq[0-3]_1 \+ \d+\];$', l):
        nx1 += 1; continue
    if l.strip().startswith('const int xq0_1 = ') or l.strip() == 'const int wq_1 = wq_0 + 576;':
        nx1 += 100; continue
    out.append(l)
assert nch == 64 and nx1 == 44 + 200, (nch, nx1)
o = '\n'.join(out)
L1 = '    for (int hh = ks * 16; hh < (ks + 1) * 16; hh++) {\n'
L2 = '      { const int h0 = hh * 2 + 0, h1 = hh * 2 + 1;   // H256 gen_lc2_v1 mode g2x: 2 quant groups per K step (by obl1vn)\n'
assert o.count(L1) == 1 and o.count(L2) == 1
o = o.replace(L1, '    for (int hh = ks * 32; hh < (ks + 1) * 32; hh++) {   // H363 gen_aq_v1 g1x: 32 K steps of ONE GS128 group (by obl1vn)\n')
o = o.replace(L2, '      { const int h0 = hh;   // H363 gen_aq_v1 g1x: one quant group per K step, own SX scale (by obl1vn)\n')
assert '_1' not in re.sub(r'//.*', '', o.split('void main')[1]).replace('sx', ''), 'group-1 reference left'
assert o.count('const float sx') == 4 and o.count('= float16_t(float(f') == 64
o = o.replace('\n', '\n' + HDR + 'o128 = cases/ob_v1/ob2/gemm.comp in g1x form: one GS128 group (33-term chains, own SX[h0] scale) per K step, 32 steps; ONLY the X-scale granularity changed\n', 1)
# W decode table: offsets identical for all 4 token sets and both groups
base = wdec['a']
for ts in 'bcd':
    assert wdec[ts] == base, ts
for r in range(16):
    for k in range(33):
        assert base[(r, k, '0')] == base[(r, k, '1')]
os.makedirs(OUT, exist_ok=True)
for sub, fn, txt in (('attq', 'attn.comp', a), ('qo128', 'quant.comp', q), ('o128', 'gemm.comp', o)):
    os.makedirs(f'{OUT}/{sub}', exist_ok=True); open(f'{OUT}/{sub}/{fn}', 'w').write(txt)
with open(OUT + '/wdec.txt', 'w') as f:
    f.write('# r k off  (W row r of a 16-row block, X dword k of a GS128 group; WD index = (nb*32 + h)*576 + off; from ob2 by gen_aq_v1, by obl1vn)\n')
    for r in range(16):
        for k in range(33):
            f.write(f'{r} {k} {base[(r, k, "0")]}\n')
# ---------- plans ----------
P = G + '/cases/at36/A/plan.txt'
pre = [l for l in open(P).read().split('\n') if l.startswith('buf ') and not l.startswith('buf AO ')]
dq = [l for l in open(P).read().split('\n') if l.startswith('disp ') and not l.startswith('disp attn ')]
assert len(pre) == 5 and len(dq) == 3, (pre, dq)
B = [f'buf AO - 67633152', 'buf QO3 - 17965056', 'buf QR - 17965056', 'buf QN - 17965056',
     f'buf WO {G}/cases/int32_v1/w/l2/wo.bin 0', 'buf RS - 67633152', 'buf RSN - 67633152']
D_OLD = [f'disp attn {G}/cases/at21/attn.spv 4128 QQ KVU AO', f'disp qo {G}/cases/qpx_v1/qo_R/quant.spv 2064 AO DUM QO3',
         f'disp o {G}/cases/ob_v1/ob2/gemm.spv 512 QO3 WO RS']
D_NEW = [f'disp attq {OUT}/attq/attn.spv 4128 QQ KVU QN', f'disp o128 {OUT}/o128/gemm.spv 512 QN WO RSN']
H = ['# H363 gen_aq_v1.py (by obl1vn): attention (at36 A prefix: qqr kmean kvr) + OLD attn -> qo (GS256) -> o  vs  NEW attq (fused GS128 qo) -> o128']
open(OUT + '/plan_dump.txt', 'w').write('\n'.join(H + pre + B + dq + D_OLD + [f'disp qo128 {OUT}/qo128/quant.spv 2064 AO DUM QR'] + D_NEW
    + [f'out AO {OUT}/run/ao.bin', f'out QO3 {OUT}/run/qo3.bin', f'out QR {OUT}/run/qr.bin', f'out QN {OUT}/run/qn.bin',
       f'out RS {OUT}/run/rs.bin', f'out RSN {OUT}/run/rsn.bin']) + '\n')
open(OUT + '/plan_t1.txt', 'w').write('\n'.join(H + pre + B + dq + D_OLD + D_NEW) + '\n')
open(OUT + '/plan_t2.txt', 'w').write('\n'.join(H + pre + B + dq + D_NEW + D_OLD) + '\n')
os.makedirs(OUT + '/run', exist_ok=True)
gl = os.environ.get('AQ_GLSLANG', '')
ok = True
if gl != 'none':
    for sub, fn, spv in (('attq', 'attn.comp', 'attn.spv'), ('qo128', 'quant.comp', 'quant.spv'), ('o128', 'gemm.comp', 'gemm.spv')):
        cmd = (gl.split() if gl else ['distrobox', 'enter', 'mesa-dev', '--', 'glslangValidator']) + ['--target-env', 'vulkan1.3', '-S', 'comp', '-o', f'{OUT}/{sub}/{spv}', f'{OUT}/{sub}/{fn}']
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0: print('COMPILE FAIL', sub, r.stdout[-800:], r.stderr[-800:]); ok = False
print('gen_aq_v1:', 'OK' if ok else 'FAIL', OUT, '| o128 chains split', nch, '| attq epilogue lines', len(E))
sys.exit(0 if ok else 1)
