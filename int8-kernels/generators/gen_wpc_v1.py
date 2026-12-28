#!/usr/bin/env python3
# gen_wpc_v1.py - H358 (agent gemm, by obl1vn, GPL-3.0): CHAIN PORT of the H357 W row-block stride pad for the DOWN GEMM (pad 576 ints = 2304 B per row block,
#   best measured pad dP9 0.9155 paired, 5/5 < 1, monotone). gu stays unpadded (H357: every gu pad slower).
# Writes into OUT_DIR (default cases/wpc_v1):
#   dn9/gemm.comp (+ .spv) = cases/dzc_v1/dn4z8 (the chain down GEMM) through gen_wpd_v1.py (WPD_NODATA=1) with pad 576 -> 2 shader lines changed (WD size, wq_0 base)
#   cq_dn9.comp (+ .spv)   = cases/cq4_v1/c5/cq_dn.comp (w4 -> int8 down converter) with the same padded row-block stride: 2 lines changed (W size, store base ob)
#   w/l<L>/wdn9.bin        = cases/int32_v1/w/l<L>/wdn.bin relaid: row block nb at nb * 65088 ints, 576 zero ints after each block, SW4 tail unchanged (int8 plan files)
#   manifest_v1.txt        = md5 (16 hex) of every padded file + its source, used by the kit's verify mode
# Values are identical by construction (same ints at the same in-block offsets; the GEMM never reads a pad) -> chain h md5 must stay == the v32 records.
# usage: gen_wpc_v1.py [OUT_DIR]          (env WPC_GLSLANG: glslangValidator command, 'none' = skip compile; WPC_NODATA=1 = shaders only)
#        gen_wpc_v1.py --verify [OUT_DIR] (re-derive all padded weight md5s from the sources, compare with the manifest + files; prints WPC VERIFY OK / FAIL)
import hashlib, os, re, subprocess, sys
G = os.path.dirname(os.path.abspath(__file__))
args = [a for a in sys.argv[1:] if a != '--verify']; VER = '--verify' in sys.argv[1:]
OUT = os.path.abspath(args[0]) if args else os.path.join(G, 'cases/wpc_v1')
NB, GR, PAD = 256, 112, 576
CB = GR * 576 * 4; ST = GR * 576 + PAD; NWD, NWDP, TAIL = NB * GR * 576, NB * ST, 1024 * 16
assert NWD == 16515072 and NWDP == 16662528 and NWDP - 1 <= 0x1FFFFFF
SRCW = lambda l: os.path.join(G, f'cases/int32_v1/w/l{l}/wdn.bin')


def padded(raw):
    assert len(raw) == NWD * 4 + TAIL, len(raw)
    zp = bytes(PAD * 4); out = bytearray()
    for nb in range(NB):
        out += raw[nb * CB:(nb + 1) * CB]; out += zp
    out += raw[NWD * 4:]
    assert len(out) == NWDP * 4 + TAIL
    return bytes(out)


md = lambda b: hashlib.md5(b).hexdigest()[:16]
if VER:
    man = dict(l.split()[:2] for l in open(OUT + '/manifest_v1.txt') if l.strip() and not l.startswith('#'))
    bad = []
    for l in range(32):
        raw = open(SRCW(l), 'rb').read(); p = padded(raw)
        f = f'{OUT}/w/l{l}/wdn9.bin'
        if man.get(f'w/l{l}/wdn9.bin') != md(p) or man.get(f'src/l{l}/wdn.bin') != md(raw) or not os.path.exists(f) or md(open(f, 'rb').read()) != md(p): bad.append(l)
    print('WPC VERIFY ' + ('OK: 32/32 padded down W files == relayout of cases/int32_v1/w/l*/wdn.bin (manifest md5s match)' if not bad else f'FAIL: layers {bad}'))
    sys.exit(1 if bad else 0)

gl = os.environ.get('WPC_GLSLANG', '')


def compile_(comp, spv):
    if gl == 'none': return True
    cmd = (gl.split() if gl else ['distrobox', 'enter', 'mesa-dev', '--', 'glslangValidator']) + ['--target-env', 'vulkan1.3', '-S', 'comp', '-o', spv, comp]
    r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    print(os.path.basename(comp), 'compile', 'OK' if r.returncode == 0 else 'FAIL\n' + r.stdout[-1500:] + r.stderr[-500:])
    return r.returncode == 0


os.makedirs(OUT, exist_ok=True); ok = True
# 1) the padded chain down GEMM via the H357 generator (text only)
assert not os.path.exists(OUT + '/dn9'), OUT + '/dn9 exists (never overwrite)'
env = dict(os.environ, WPD_NODATA='1', WPD_GLSLANG=gl if gl else '')
if not gl: env.pop('WPD_GLSLANG')
r = subprocess.run([sys.executable, '-I', os.path.join(G, 'gen_wpd_v1.py'), os.path.join(G, 'cases/dzc_v1/dn4z8'), OUT, f'dn9:{PAD}'], capture_output=True, text=True, env=env, cwd=G)
print(r.stdout.strip()[-600:], r.stderr.strip()[-600:]); ok = ok and r.returncode == 0
T = open(OUT + '/dn9/gemm.comp').read()
assert f'int WD[{NWDP}]' in T and f'(nb * {ST} + h0 * 576) & 0x1FFFFFF' in T
# 2) the padded w4 -> int8 down converter
C = open(os.path.join(G, 'cases/cq4_v1/c5/cq_dn.comp')).read()
a1 = 'layout(std430, binding = 2) buffer B2 { int W[16515072]; float SW[4096]; };'
a2 = '    const uint ob = (nb * 112u + 2u * hp) * 576u;'
assert C.count(a1) == 1 and C.count(a2) == 1 and C.count('W[ob + i] = L[i]') == 1 and len(re.findall(r'\bW\[', C)) == 2
D = C.replace(a1, f'layout(std430, binding = 2) buffer B2 {{ int W[{NWDP}]; float SW[4096]; }};   // H358 gen_wpc_v1 (by obl1vn): row-block pad {PAD} ints', 1)
D = D.replace(a2, f'    const uint ob = nb * {ST}u + 2u * hp * 576u;   // H358 gen_wpc_v1 (by obl1vn): padded row-block stride (was (nb * 112u + 2u * hp) * 576u)', 1)
D = D.replace('#version 460\n', f'#version 460\n// H358 gen_wpc_v1.py (by obl1vn): cq_dn9 = cq4_v1/c5/cq_dn.comp with the down W row-block stride 112x576+{PAD} ints (matches cases/wpc_v1/dn9); ONLY that edit\n', 1)
a_l, b_l = C.split('\n'), D.split('\n'); b_l = b_l[:1] + b_l[2:]
assert len(a_l) == len(b_l) and sum(x != y for x, y in zip(a_l, b_l)) == 2
assert not os.path.exists(OUT + '/cq_dn9.comp')
open(OUT + '/cq_dn9.comp', 'w').write(D); ok = compile_(OUT + '/cq_dn9.comp', OUT + '/cq_dn9.spv') and ok
# 3) padded int8 down weights for the 32 layers + manifest (skipped with env WPC_NODATA=1: text-only regen check)
if os.environ.get('WPC_NODATA') == '1':
    print(f'gen_wpc_v1: text only (dn9 + cq_dn9) in {OUT}; ok {ok}'); sys.exit(0 if ok else 1)
man = ['# H358 gen_wpc_v1.py (by obl1vn) manifest: name md5(16 hex)']
for l in range(32):
    raw = open(SRCW(l), 'rb').read(); p = padded(raw)
    for nb in (0, 1, 128, 255):
        assert p[nb * ST * 4: nb * ST * 4 + CB] == raw[nb * CB:(nb + 1) * CB] and p[nb * ST * 4 + CB:(nb + 1) * ST * 4] == bytes(PAD * 4)
    assert p[NWDP * 4:] == raw[NWD * 4:]
    f = f'{OUT}/w/l{l}/wdn9.bin'; assert not os.path.exists(f), f
    os.makedirs(os.path.dirname(f), exist_ok=True); open(f, 'wb').write(p)
    man += [f'w/l{l}/wdn9.bin {md(p)} {len(p)}', f'src/l{l}/wdn.bin {md(raw)} {len(raw)}']
open(OUT + '/manifest_v1.txt', 'w').write('\n'.join(man) + '\n')
print(f'gen_wpc_v1: dn9 + cq_dn9 + 32 padded wdn9.bin ({NWDP * 4 + TAIL} B each, stride {ST} ints = {ST * 4} B) in {OUT}; ok {ok}')
sys.exit(0 if ok else 1)
