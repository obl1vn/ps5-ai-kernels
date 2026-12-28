#!/usr/bin/env python3
# gen_int1_v1.py - H297 = PREFILL INTEGRATION step 1 (agent gemm, by obl1vn, GPL-3.0): everything the n4s-family GEMMs (q4h qkv / o4r o / g4s gu / d4h down,
# H292-H296) need to run inside the PRODUCTION 4096 prefill (plan_K4, v14), built for ONE layer (layer 0) + the plans of the H297 kit.
#   1. quantizers n (RMSNorm+quant), qo, q14 -> X3 12-MAC layout (33-dword padded lane ivec3, pad dword d = 32 = 0) + GS256 scale (H266 form: the thread (g, m) also takes
#      the amax over the partner group g^1 -> both 128-groups of a pair get the same fp16 scale; the 66-term chains need ONE X scale per 256 K). rk: only the X array size.
#   2. GEMMs = H292-H296 texts with ONE constant change: '* 256.0)' (exact-gate constant) -> '* C)' with C = 256 * SWF * 1.00102 (production SWF from the pkc_v1 headers;
#      x1.00102 = the H268 66-term 12-MAC truncation-bias compensation).
#   3. layer-0 weights: production files (cases/ppl2/l0, [nb][kd][r] int8 dwords + SW*(1+COMP)) -> w3p blocks [nb][h][576] at the kernel's own parsed offsets OFF[r][d]
#      (d = 32 and the 48 chunk pads = 0), same rows (gu: 8 gate + 8 up per block), same SW floats.
#   4. plans: P1 (production layer 0), PX (P1 without red0 + SHADOW new quantizers/GEMMs on the production intermediates -> exact per-GEMM gates), N1 (new layer 0 chain).
# CPU self-checks: X3 store map covers every (g, m<4096, d) once and nothing else; W conversion round trip; KERNEL-TEXT dot check (parsed X loads + 66 terms of each new
# GEMM on a synthetic X3 made by the quantizer store map == direct int dot of the production W layout); compile of all shaders.
#   gen_int1_v1.py OUTDIR        (run inside distrobox mesa-dev: numpy + glslangValidator; env INT1_GLSLANG=true skips compiling)
import os, re, sys, subprocess, numpy as np
G = os.path.dirname(os.path.abspath(__file__)); os.chdir(G)
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
GL = os.environ.get('INT1_GLSLANG', 'glslangValidator')
TAG = 'H297 gen_int1_v1.py (by obl1vn)'
MP, M = 4128, 4096
def compile_(comp):
    if GL == 'true': return 'skipped'
    r = subprocess.run([GL, '--target-env', 'vulkan1.3', '-S', 'comp', '-o', comp[:-5] + '.spv', comp], capture_output=True, text=True)
    assert r.returncode == 0, (comp, r.stdout[-800:], r.stderr[-400:]); return 'OK'
# ---------------- 1. quantizers
YQ = 'cases/c4096yq'
QS = {  # name: (src, groups G, amax anchor line, partner line)
 'n': (f'{YQ}/n/quant.comp', 32,
       '    for (uint k = 0u; k < 128u; k++) { const float h = XF[base + k * 4128u]; ss += h * h; amax = max(amax, abs(h * GAM4[(g * 128u + k) / 4u][k % 4u])); }',
       '    { const uint pb = (g ^ 1u) * 128u * 4128u + m; for (uint k = 0u; k < 128u; k++) amax = max(amax, abs(XF[pb + k * 4128u] * GAM4[((g ^ 1u) * 128u + k) / 4u][k % 4u])); }'),
 'qo': (f'{YQ}/qo/quant.comp', 32,
       '    for (uint k = 0u; k < 128u; k++) amax = max(amax, abs(XF[base + k * 4128u]));',
       '    { const uint pb = (g ^ 1u) * 128u * 4128u + m; for (uint k = 0u; k < 128u; k++) amax = max(amax, abs(XF[pb + k * 4128u])); }'),
 'q14': (f'{YQ}/q14/quant.comp', 112,
       '    for (uint k = 0u; k < 128u; k++) amax = max(amax, abs(xf(g * 128u + k, m)));',
       '    for (uint k = 0u; k < 128u; k++) amax = max(amax, abs(xf((g ^ 1u) * 128u + k, m)));'),
}
STORE = '        X4[(((kd / 32u) * 129u + m / 32u) * 8u + (kd % 32u) / 4u) * 32u + (m % 32u)] = p;'
NSTORE = '        { const uint xb = (g * 129u + m / 32u) * 352u + (m % 32u); for (uint w = 0u; w < 4u; w++) { const uint dd = c * 4u + w; X3D[(xb + (dd / 3u) * 32u) * 3u + dd % 3u] = p[w]; } }'
PAD = '    X3D[((g * 129u + m / 32u) * 352u + (m % 32u) + 320u) * 3u + 2u] = 0;   // pad dword d = 32 (12-MAC triple 10, z)'
def nx3(Gn): return Gn * 129 * 352 * 3
for q, (src, Gn, anc, ins) in QS.items():
    L = open(src).read().split('\n')
    for x in (anc, STORE, '    SX[g * 4128u + m] = d;', f'    if (g >= {Gn}u || m >= 4096u) return;', '    for (uint c = 0u; c < 8u; c++) {'):
        assert L.count(x) == 1, (q, x)
    i = L.index(anc); L.insert(i + 1, ins)
    L[L.index(STORE)] = NSTORE
    L.insert(L.index('    SX[g * 4128u + m] = d;'), PAD)
    dl = [j for j, l in enumerate(L) if 'binding = 2) writeonly buffer B2 { ivec4 X4[' in l]; assert len(dl) == 1
    mm = re.search(r'ivec4 X4\[(\d+)\];', L[dl[0]]); assert int(mm.group(1)) * 4 == Gn * 129 * 32 * 32
    L[dl[0]] = L[dl[0]].replace(mm.group(0), f'int X3D[{nx3(Gn)}];')
    L[1] += f' | {TAG}: X3 12-MAC layout (33-dword lanes, pad d=32 = 0) + GS256 scale (partner-group amax, H266 form)'
    assert 'X4' not in '\n'.join(L)
    os.makedirs(f'{OUT}/{q}', exist_ok=True); open(f'{OUT}/{q}/quant.comp', 'w').write('\n'.join(L))
    print(f'quant {q}: G {Gn}, X3D {nx3(Gn)} dwords, compile {compile_(f"{OUT}/{q}/quant.comp")}')
L = open(f'{YQ}/rk/rk.comp').read().split('\n'); s = '\n'.join(L)
assert s.count('int X1[4227072];') == 1 and 'G=32' in L[1]
s = s.replace('int X1[4227072];', f'int X1[{nx3(32)}];', 1).split('\n'); s[1] += f' | {TAG}: X array size for the X3 layout (SX/SSP offsets follow)'
os.makedirs(f'{OUT}/rk', exist_ok=True); open(f'{OUT}/rk/rk.comp', 'w').write('\n'.join(s)); print(f'rk: compile {compile_(f"{OUT}/rk/rk.comp")}')
# X3 store-map self-check (python mirror of NSTORE + PAD): every (g, m < 4096, d in 0..32) exactly once, inside the array, nothing for m >= 4096
for Gn in (32, 112):
    g, m, c, w = np.meshgrid(np.arange(Gn), np.arange(M), np.arange(8), np.arange(4), indexing='ij')
    xb = (g * 129 + m // 32) * 352 + m % 32; dd = c * 4 + w; a = ((xb + (dd // 3) * 32) * 3 + dd % 3).ravel()
    gp, mp = np.meshgrid(np.arange(Gn), np.arange(M), indexing='ij'); ap = (((gp * 129 + mp // 32) * 352 + mp % 32 + 320) * 3 + 2).ravel()
    allw = np.concatenate([a, ap]); assert allw.max() < nx3(Gn) and np.unique(allw).size == allw.size == Gn * M * 33
    # expected positions: element ((g*129+tb)*11 + j)*32 + lane, comp -> d = 3j + comp
    g2, m2, d2 = np.meshgrid(np.arange(Gn), np.arange(M), np.arange(33), indexing='ij')
    ex = ((((g2 * 129 + m2 // 32) * 11 + d2 // 3) * 32 + m2 % 32) * 3 + d2 % 3).ravel(); assert np.array_equal(np.sort(ex), np.sort(allw))
print('X3 store map: every (g, m<4096, d 0..32) written once, pad = d 32, in range (G 32 and 112)')
# ---------------- 2. GEMMs
SWFs = set(re.search(r'SWF=([0-9.]+)', open(f'cases/pkc_v1/{k}/gemm.comp').read()).group(1) for k in ('qkvpk16', 'opk16', 'gupk16', 'dnpk16')); assert len(SWFs) == 1
SWF = float(SWFs.pop()); CONST = 256.0 * SWF * 1.00102; CS = repr(CONST)
GM = {  # label: (src case, weight file, groups per row block NG, rows N, plan WG count)
 'qkv': ('cases/q6_v1/q4h', 'wqkv', 32, 6144), 'o': ('cases/o6_v1/o4r', 'wo', 32, 4096),
 'gu': ('cases/g6_v1/g4s', 'wgu', 32, 28672), 'dn': ('cases/d6_v1/d4h', 'wdn', 112, 4096)}
TERM = re.compile(r'sdot\(xa(\d+)_([01])\.([xyz]), WD\[wq_\2 \+ (\d+)\], 0\)')
XL = re.compile(r'const ivec3 xa(\d+)_([01]) = X3\[xq0_\2 \+ (\d+)\];')
OFFS = {}
for lb, (src, wf, NG, N) in GM.items():
    T = open(f'{src}/gemm.comp').read()
    n = len(re.findall(r'\* 256\.0\)', T)); assert n == 48, (lb, n)
    T2 = re.sub(r'\* 256\.0\)', f'* {CS})', T); L2 = T2.split('\n')
    L2.insert(1, f'// {TAG}: {os.path.basename(src)} with the real-weight output constant 256*SWF*1.00102 = {CS} (production SWF {SWF!r} x H268 12-MAC comp); nothing else changed')
    os.makedirs(f'{OUT}/{lb}', exist_ok=True); open(f'{OUT}/{lb}/gemm.comp', 'w').write('\n'.join(L2))
    assert sum(1 for a, b in zip(T.split('\n'), T2.split('\n')) if a != b) == sum(1 for a in T.split('\n') if re.search(r'\* 256\.0\)', a))
    OFF = np.full((16, 33), -1, np.int64)
    for r in range(16):
        ln = re.search(r'^        int ia%d = (.*);$' % r, T, re.M).group(1); ts = TERM.findall(ln); assert len(ts) == 66, (lb, r, len(ts))
        for j, gq, cc, o in ts:
            d = int(j) * 3 + 'xyz'.index(cc)
            if gq == '0': assert OFF[r, d] < 0; OFF[r, d] = int(o)
            else: assert OFF[r, d] == int(o)
    assert (OFF >= 0).all() and len(set(OFF.ravel().tolist())) == 528 and OFF.max() < 576
    xl = {(int(j), int(gq)): int(o) for j, gq, o in XL.findall(T)}; assert len(xl) == 22 and all(xl[(j, gq)] == 32 * j for j in range(11) for gq in (0, 1)), lb
    OFFS[lb] = OFF
    print(f'gemm {lb}: {os.path.basename(src)} constant 256.0 -> {CS} (48 sites), OFF parsed (528 unique, X loads xa_j = +32j), compile {compile_(f"{OUT}/{lb}/gemm.comp")}')
assert all(np.array_equal(OFFS['qkv'], v) for v in OFFS.values()); OFF = OFFS['qkv']
# ---------------- 3. layer-0 weights
WS = 'cases/ppl2/l0'; os.makedirs(f'{OUT}/w', exist_ok=True)
rng = np.random.default_rng(297)
for lb, (src, wf, NG, N) in GM.items():
    K = NG * 128; NB = N // 16; NWD = N * K // 4
    raw = np.fromfile(f'{WS}/{wf}.bin', '<i4'); assert raw.size == NWD + N, (lb, raw.size)
    Pv = raw[:NWD].reshape(NB, NG, 32, 16)                       # [nb][h][d][r] (production [nb][kd][r], kd = h*32 + d)
    WD = np.zeros((NB, NG, 576), '<i4')
    for r in range(16):
        WD[:, :, OFF[r, :32]] = Pv[:, :, :, r]
    used = np.zeros(576, bool); used[OFF[:, :32].ravel()] = True; assert used.sum() == 512 and not WD[:, :, ~used].any()
    back = np.stack([WD[:, :, OFF[r, :32]] for r in range(16)], axis=3); assert np.array_equal(back, Pv), lb
    np.concatenate([WD.reshape(-1), raw[NWD:]]).astype('<i4').tofile(f'{OUT}/w/{wf}.bin')
    # kernel-text dot check: synthetic int8 X for 8 tokens x 2 groups (h0 = 2p, h1 = 2p+1) through the X3 store map vs direct production-layout dots
    for s in range(6):
        nb, p, tok = int(rng.integers(NB)), int(rng.integers(NG // 2)), rng.integers(0, M, 8)
        X8 = rng.integers(-127, 128, (2, 8, 128)).astype(np.int64)
        X3 = np.zeros((2, 8, 33), np.int64); X3[:, :, :32] = (X8.reshape(2, 8, 32, 4) & 255) @ (256 ** np.arange(4)); X3 = np.where(X3 >= 2**31, X3 - 2**32, X3)
        def i8(v): return np.array([v], '<i4').view(np.int8).astype(np.int64)
        for r in range(16):
            for t in range(8):
                kt = sum(int(np.dot(i8(X3[gq, t, OFF_d]), i8(WD[nb, 2 * p + gq, OFF[r, OFF_d]]))) for gq in (0, 1) for OFF_d in range(33))
                W8 = np.concatenate([Pv[nb, 2 * p + gq, :, r].astype('<i4').view(np.int8).astype(np.int64) for gq in (0, 1)])
                assert kt == int(np.dot(W8, X8[:, t].reshape(-1))), (lb, nb, p, r, t)
    print(f'weights {wf}: {NB} blocks x {NG} groups -> w3p {WD.size * 4 + N * 4} B (prod {raw.size * 4}), round trip OK, kernel-text dots == production dots (6 x 16 rows x 8 tokens)')
# ---------------- 4. plans
PL = open('cases/prodk_v1/plan_K4.txt').read().split('\n')
bufs = {l.split()[1]: l for l in PL if l.startswith('buf ')}
L0 = ['emb', 'n10', 'r10', 'qkv0', 'qq0', 'kmean0', 'kv0', 'attn0', 'qo0', 'o0', 'n20', 'r20', 'gu0', 'q140', 'down0', 'red0']
disp = {l.split()[1]: l for l in PL if l.startswith('disp ') and l.split()[1] in L0}; assert len(disp) == 16
need = []
for lb in L0:
    for b in disp[lb].split()[4:7]:
        b = b.split('@')[0]
        if b not in need: need.append(b)
assert all(b in bufs for b in need), [b for b in need if b not in bufs]
SZ = {'QA3': (nx3(32) + 2 * 132096) * 4, 'QM3': (nx3(32) + 2 * 132096) * 4, 'QO3': (nx3(32) + 132096) * 4, 'QD3': (nx3(112) + 462336) * 4,
      'YQKV3': 12681216 * 4, 'YA3': 29589504 * 4, 'RS3': 16908288 * 4, 'H0': 16908288 * 4, 'RSD3': 33816576 * 4}
O = os.path.abspath(OUT)
NEWB = [f'buf {k} - {v}' for k, v in SZ.items()] + [f'buf {w.upper()}3_0 {O}/w/{w}.bin 0' for w in ('wqkv', 'wo', 'wgu', 'wdn')]
def dl(lb, spv, gr, b0, b1, b2): return f'disp {lb} {spv} {gr} {b0} {b1} {b2}'
Q = {k: f'{O}/{k}/quant.spv' for k in ('n', 'qo', 'q14')}; RK = f'{O}/rk/rk.spv'; GS = {k: f'{O}/{k}/gemm.spv' for k in GM}
hdr = f'# {TAG}: '
P1 = [hdr + 'P1 = production plan_K4 layer 0 only (16 dispatches unchanged)'] + [bufs[b] for b in need] + [disp[lb] for lb in L0] \
   + [f'out {b} OUTDIR/{b.lower()}.bin' for b in ('RS', 'YQKV', 'QQ', 'KVU', 'AO')]
AT = [hdr + 'AT = attention attn0 alone on the QQ/KVU dumped by a P1 run (P1DIR): env-equivalence test of the attention compile', bufs['QQ'].replace(' - ', ' P1DIR/qq.bin ').rsplit(' ', 1)[0] + ' 0',
      bufs['KVU'].replace(' - ', ' P1DIR/kvu.bin ').rsplit(' ', 1)[0] + ' 0', bufs['AO'], disp['attn0'], 'out AO OUTDIR/ao.bin']
PX = [hdr + 'PX = P1 without red0 + SHADOW new quantizers/GEMMs on the production intermediates (exact per-GEMM gates); shadows write only *3/H0/RSD3 buffers'] \
   + [bufs[b] for b in need] + NEWB
sh = {'emb': [dl('embH', disp['emb'].split()[2], 132096, 'EMB', 'TOK', 'H0'), dl('embS', disp['emb'].split()[2], 132096, 'EMB', 'TOK', 'RS3')],
      'r10': [dl('n10s', Q['n'], 2064, 'RS', 'GAM_0', 'QA3'), dl('r10s', RK, 65, 'QA3', 'DUM', 'DUM')],
      'qkv0': [dl('qkv0s', GS['qkv'], 1032, 'QA3', 'WQKV3_0', 'YQKV3')],
      'qo0': [dl('qo0s', Q['qo'], 2064, 'AO', 'DUM', 'QO3')],
      'o0': [dl('o0s', GS['o'], 688, 'QO3', 'WO3_0', 'RS3')],
      'r20': [dl('n20s', Q['n'], 2064, 'RS', 'GAM2_0', 'QM3'), dl('r20s', RK, 65, 'QM3', 'DUM', 'DUM')],
      'gu0': [dl('gu0s', GS['gu'], 4816, 'QM3', 'WGU3_0', 'YA3')],
      'q140': [dl('q140s', Q['q14'], 7224, 'YA', 'DUM', 'QD3')],
      'down0': [dl('down0s', GS['dn'], 2752, 'QD3', 'WDN3_0', 'RSD3')]}
for lb in L0[:-1]:
    PX.append(disp[lb]); PX += sh.get(lb, [])
PX += [f'out {b} OUTDIR/{b.lower()}.bin' for b in ('H0', 'RS3', 'RSD3', 'QA', 'QA3', 'YQKV', 'YQKV3', 'QO', 'QO3', 'QM', 'QM3', 'YA', 'YA3', 'QD', 'QD3', 'RS')]
N1 = [hdr + 'N1 = layer 0 with the n4s-family GEMMs + X3/GS256 quantizers (attention, qq/kmean/kv, red = production)'] + [bufs[b] for b in need if b not in ('QA', 'QO', 'QM', 'QD', 'WQKV_0', 'WO_0', 'WGU_0', 'WDN_0')] \
   + [f'buf {k} - {SZ[k]}' for k in ('QA3', 'QO3', 'QM3', 'QD3')] + [f'buf {w.upper()}3_0 {O}/w/{w}.bin 0' for w in ('wqkv', 'wo', 'wgu', 'wdn')]
rep = {'n10': dl('n10', Q['n'], 2064, 'RS', 'GAM_0', 'QA3'), 'r10': dl('r10', RK, 65, 'QA3', 'DUM', 'DUM'), 'qkv0': dl('qkv0', GS['qkv'], 1032, 'QA3', 'WQKV3_0', 'YQKV'),
       'qo0': dl('qo0', Q['qo'], 2064, 'AO', 'DUM', 'QO3'), 'o0': dl('o0', GS['o'], 688, 'QO3', 'WO3_0', 'RS'),
       'n20': dl('n20', Q['n'], 2064, 'RS', 'GAM2_0', 'QM3'), 'r20': dl('r20', RK, 65, 'QM3', 'DUM', 'DUM'), 'gu0': dl('gu0', GS['gu'], 4816, 'QM3', 'WGU3_0', 'YA'),
       'q140': dl('q140', Q['q14'], 7224, 'YA', 'DUM', 'QD3'), 'down0': dl('down0', GS['dn'], 2752, 'QD3', 'WDN3_0', 'RS@135266304')}
N1 += [rep.get(lb, disp[lb]) for lb in L0] + ['out RS OUTDIR/rs.bin']
for nm, P in (('P1', P1), ('PX', PX), ('N1', N1), ('AT', AT)):
    open(f'{OUT}/plan_{nm}.txt', 'w').write('\n'.join(P) + '\n')
    nd = sum(1 for l in P if l.startswith('disp ')); nb_ = sum(1 for l in P if l.startswith('buf '))
    for l in P:
        if l.startswith('disp '):
            for b in l.split()[4:7]: assert any(x.startswith(f'buf {b.split("@")[0]} ') for x in P), (nm, b)
    print(f'plan {nm}: {nd} dispatches, {nb_} buffers')
open(f'{OUT}/meta.txt', 'w').write(f'CONST={CS} SWF={SWF!r} COMP=0.0029 NX3_32={nx3(32)} NX3_112={nx3(112)} LAYER=0\n')
print(f'gen_int1_v1 done: {OUT}')
