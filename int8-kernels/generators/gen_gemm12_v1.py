#!/usr/bin/env python3
# gen_gemm12_v1.py - Peak TOPS push H95: first REAL 12-MAC GEMM. Agent gemm, by obl1vn (GPL-3.0). Pass-emitted forms only (no raw code).
# H94 census: the production GEMM (8-MAC, C32, T=3 R=16) runs 768 ML ops in a 1141-instr loop: 0.673 x E9 L0 (127.7) = 86 TOPS = measured 85.8
# -> it is issue-slot bound and the 8-MAC form caps it at ~128 TOPS. 12-MAC ops carry 1.5x the MACs per issue slot.
# ONE change vs the production GEMM cases/xlc32_full (gen_gemm_v35 XL=1 GS=128 T=3 R=16 C=32): the 12-MAC layout that H84/H93 proved forms
# triples - each GS128 activation group (32 dwords) padded to 33 dwords = 11 padded x groups [x_s x_s+1 x_s+2 0] (one ivec4 each), and
# layout-P weights (per output pair p and triple j: [wA_s wA_s+1 wB_s 0 | wB_s+2 wB_s+1 wA_s+2 0]); chains = 33-term sums per output and group.
# Same data (repacked from xlc32_full b0/b1, so ref.npy + the checker are reused), same dispatch mapping, flush, row scales and store.
# usage: gen_gemm12_v1.py gen SRC_CASE OUT_CASE
import os, sys, numpy as np
NB, H, BLK, LN, MP = 256, 32, 129, 32, 4128
NJ = 11                                   # padded triples per GS128 group
NXV = H * BLK * NJ * LN                   # X4 ivec4 count
NWV = NB * H * NJ * 16                    # WT4 ivec4 count (11 triples x 8 pairs x 2 ivec4)
POS = {0: (0, 1, 6), 1: (2, 5, 4)}        # layout P position of term r (0..2) for the A (even) / B (odd) output of a pair

def load(src):
    b0 = np.fromfile(src + '/b0.bin', dtype='<i4'); b1 = np.fromfile(src + '/b1.bin', dtype='<i4')
    nx = H * BLK * 8 * LN * 4; nw = NB * H * 128 * 4
    assert b0.size == nx + H * MP and b1.size == nw + 4096, (b0.size, b1.size)
    return b0[:nx].reshape(H, BLK, 8, LN, 4), b0[nx:], b1[:nw].reshape(NB, H, 32, 4, 4), b1[nw:]

def pack(X, W):
    xd = X.transpose(0, 1, 3, 2, 4).reshape(H, BLK, LN, 32)                                 # [h][blk][lane][d]
    xd = np.concatenate([xd, np.zeros((H, BLK, LN, 1), np.int32)], axis=3).reshape(H, BLK, LN, NJ, 3)
    xp = np.concatenate([xd, np.zeros((H, BLK, LN, NJ, 1), np.int32)], axis=4).transpose(0, 1, 3, 2, 4)   # [h][blk][j][lane][4]
    w = W.reshape(NB, H, 32, 16)                                                             # [nb][h][d][r]
    w = np.concatenate([w, np.zeros((NB, H, 1, 16), np.int32)], axis=2).reshape(NB, H, NJ, 3, 8, 2)  # [nb][h][j][r3][p][ab]
    A = w[..., 0]; B = w[..., 1]; z = np.zeros_like(A[:, :, :, 0])
    P = np.stack([A[:, :, :, 0], A[:, :, :, 1], B[:, :, :, 0], z, B[:, :, :, 2], B[:, :, :, 1], A[:, :, :, 2], z], axis=-1)  # [nb][h][j][p][8]
    return np.ascontiguousarray(xp).reshape(-1), np.ascontiguousarray(P).reshape(-1)

def dot4(a, b):
    return int((np.array([a], '<i4').view(np.int8).astype(np.int64) * np.array([b], '<i4').view(np.int8).astype(np.int64)).sum())

def selfcheck(X, W, xp, P, n=3000):
    # the shader's exact index formulas vs the original layout, on random (nb, h, r, blk, lane)
    rng = np.random.default_rng(95); X4 = xp.reshape(-1, 4); WT = P.reshape(-1, 4)
    for _ in range(n):
        nb, h, r, blk, ln = (int(rng.integers(0, v)) for v in (NB, H, 16, BLK, LN))
        ref = sum(dot4(X[h, blk, d // 4, ln, d % 4], W[nb, h, d, r // 4, r % 4]) for d in range(32))
        wq = (nb * 32 + h) * 176; got = 0
        for t in range(33):
            j, q = divmod(t, 3); pos = POS[r % 2][q]
            got += dot4(X4[((h * 129 + blk) * 11 + j) * 32 + ln][q], WT[wq + (j * 8 + r // 2) * 2 + pos // 4][pos % 4])
        assert got == ref, (nb, h, r, blk, ln, got, ref)
    return n

def shader(name):
    S = 'abc'; L = ['#version 460',
        f'// {name}: gemm12_v1 = production gemm_v35 XL=1 GS=128 T=3 R=16 (cases/xlc32_full) with ONE change: 12-MAC layout (GS128 groups padded',
        '// to 33 dwords = 11 padded ivec4 x groups, layout-P weights, 33-term chains). (gen_gemm12_v1.py), agent gemm, by obl1vn, GPL-3.0',
        '#extension GL_EXT_spirv_intrinsics : require',
        'spirv_instruction(extensions = ["SPV_KHR_integer_dot_product"], capabilities = [6018, 6019], id = 4450)',
        'int sdot(int a, int b, spirv_literal int fmt);', 'layout(local_size_x = 128) in;',
        f'layout(std430, binding = 0) readonly buffer B0 {{ ivec4 X4[{NXV}]; float SX[{H * MP}]; }};',
        f'layout(std140, binding = 1) uniform B1 {{ ivec4 WT4[{NWV}]; vec4 SW4[1024]; }};',
        'layout(std430, binding = 2) writeonly buffer B2 { float Y[16908288]; };',
        'void main() {',
        '    const int ks = int(gl_WorkGroupID.x) / 2752, wid = int(gl_WorkGroupID.x) % 2752;',
        '    const int rs = wid / 688, rr = wid % 688, tc = rr / 128;', '    int nbw, mb;',
        '    if (tc < 5) { const int inner = rr % 128; nbw = rs * 16 + inner / 8; mb = tc * 8 + inner % 8; }',
        '    else { const int inner = rr - 640; nbw = rs * 16 + inner / 3; mb = 40 + inner % 3; }',
        '    const int tid = int(gl_LocalInvocationIndex);',
        '    const int myrb = (tid >> 5) % 4, tl = (tid >> 5) / 4 * 32 + (tid & 31);',
        '    const int m0 = mb * 96 + tl;', '    for (int RB = 0; RB < 4; RB++) { if (RB == myrb) {', '    const int nb = nbw * 4 + RB;']
    for s in S: L.append('    float ' + ', '.join(f'f{s}{o} = 0.0' for o in range(16)) + ';')
    L += ['    for (int hh = ks * 32; hh < (ks + 1) * 32; hh++) {', '      { const int h = hh * 1 + 0;',
          '        const int wq = (nb * 32 + h) * 176;', '        const int g = h / 1;']
    for si, s in enumerate(S):
        for j in range(NJ): L.append(f'        const ivec4 x{s}{j} = X4[((h * 129 + mb * 3 + {si}) * 11 + {j}) * 32 + (tid & 31)];')
    for s in S:
        for o in range(16):
            terms = []
            for t in range(33):
                j, q = divmod(t, 3); pos = POS[o % 2][q]
                terms.append(f'sdot(x{s}{j}.{"xyz"[q]}, WT4[wq + {(j * 8 + o // 2) * 2 + pos // 4}].{"xyzw"[pos % 4]}, 0)')
            L.append(f'        int i{s}{o} = ' + ' + '.join(terms) + ';')
    for si, s in enumerate(S):
        L.append(f'        const float sx{s} = SX[g * 4128 + m0 + {32 * si}];')
        for o in range(16): L.append(f'        f{s}{o} += float(i{s}{o}) * sx{s};')
    L += ['      }', '    }']
    for si, s in enumerate(S):
        for o in range(16):
            L.append(f'    Y[ks * 16908288 + (nb * 16 + {o}) * 4128 + m0 + {32 * si}] = f{s}{o} * SW4[nb * 4 + {o // 4}].{"xyzw"[o % 4]};')
    L += ['    } }', '}']
    return '\n'.join(L) + '\n'

if __name__ == '__main__':
    assert sys.argv[1] == 'gen'; src, out = sys.argv[2], sys.argv[3]; os.makedirs(out, exist_ok=True)
    X, SX, W, SW = load(src); xp, P = pack(X, W)
    assert xp.size == NXV * 4 and P.size == NWV * 4
    print(f'selfcheck: {selfcheck(X, W, xp, P)} random (nb,h,r,blk,lane) chains exact vs the original layout')
    np.concatenate([xp, SX]).astype('<i4').tofile(out + '/b0.bin')
    np.concatenate([P, SW]).astype('<i4').tofile(out + '/b1.bin')
    open(out + '/gemm.comp', 'w').write(shader(os.path.basename(out)))
    mt = open(src + '/meta.txt').read().strip()
    open(out + '/meta.txt', 'w').write(mt + ' LAYOUT=12MAC_P33 SRC=' + src + '\n')
    r = out + '/ref.npy'
    if not os.path.exists(r): os.symlink(os.path.abspath(src + '/ref.npy'), r)
    print(f'wrote {out}: b0 {os.path.getsize(out + "/b0.bin")} B, b1 {os.path.getsize(out + "/b1.bin")} B, gemm.comp {os.path.getsize(out + "/gemm.comp")} B')
