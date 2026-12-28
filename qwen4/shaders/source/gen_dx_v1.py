# gen_dx_v1.py (agent gemm, by obl1vn, GPL-3.0): H575 WASTE rows 3/4 kit 2 = BITWISE all-lanes iq3_s MoE down dmmv_id (k = 512).
#   usage: gen_dx_v1.py <vulkan-shaders dir> <out .comp>  |  gen_dx_v1.py --selftest (lane map / LDS index / row owner known answer)
#   No define = the stock SPIR-V byte-identical (the kit checks with cmp).
#   H574 D32 (32 lanes per superblock) was 18 % faster per op but NEAR (text changed). DX keeps the stock reduction tree exactly:
#   phase 1: lane (sb, ib32, l) = (tid>>5, (tid>>2)&7, tid&3) computes the STOCK inner 8-fma sum of its l-step for every row (all 64 lanes busy;
#   stock: 16 lanes, 4 l-steps each). phase 2: the stock owner lane (sb*8 + ib32 inside an aligned 16-lane block) folds the 4 sums in stock order
#   temp = fma(dscale, sum_l, temp), l = 0..3, from an opaque +0 (H563 rule) -> per-lane temp == stock, every other lane +0, subgroupAdd per row
#   = the stock 16-lane DPP tree + exact zeros (H561 RL proof: any aligned 16-lane block is bitwise) -> BITWISE by construction.
#   -DVIOLA_DX=1 sums through LDS (viola_dxs[NUM_ROWS*64]) | =2 subgroupShuffle (wave64 shuffle is emulated on GFX10).
#   -DVIOLA_DXR (DX=1 only): owners of row n sit in 16-lane block n & 3 -> each lane folds NUM_ROWS/4 rows instead of 16 lanes folding all.
#   Other shapes (num_blocks_per_row != 2 or NUM_COLS != 1): the stock superblock loop with the opaque +0 start (= H562 RZ, bitwise).
import os, re, sys
NL = chr(10)
def selftest():
    n = 0
    seen = {}
    for tid in range(64):
        sb, ib, l = tid >> 5, (tid >> 2) & 7, tid & 3
        assert (sb, ib, l) not in seen; seen[(sb, ib, l)] = tid
        assert sb * 32 + ib * 4 + l == tid; n += 1
    assert len(seen) == 64
    for rows in (4, 8, 16):
        for dxr in (0, 1):
            own = {}
            for tid in range(64):
                ob, osb, oib = tid >> 4, (tid >> 3) & 1, tid & 7
                assert ob * 16 + osb * 8 + oib == tid
                rws = [4 * k + ob for k in range((rows + 3) // 4) if 4 * k + ob < rows] if dxr else (list(range(rows)) if ob == 0 else [])
                for r in rws:
                    assert (r, osb, oib) not in own; own[(r, osb, oib)] = tid
                    assert (tid & 15) == osb * 8 + oib                 # stock relative position inside the 16-lane block
                    assert (tid >> 4) == ((r & 3) if dxr else 0)        # aligned block
                    for l in range(4):                                  # reader index == writer lane of (osb, oib, l)
                        assert r * 64 + osb * 32 + oib * 4 + l == r * 64 + seen[(osb, oib, l)]; n += 1
            assert len(own) == rows * 16, (rows, dxr, len(own))
    print('dxmap ok %d' % n)
if sys.argv[1:] == ['--selftest']:
    selftest(); sys.exit(0)
SH, OUT = sys.argv[1], sys.argv[2]
s = open(os.path.join(SH, 'mul_mat_vec_iq3_s.comp')).read()
def rep(s, old, new, what):
    c = s.count(old)
    if c != 1: sys.exit('%s: anchor count %d (want 1): %r' % (what, c, old[:100]))
    return s.replace(old, new, 1)
ext = '#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require' + NL
s = rep(s, ext, ext + '#ifdef VIOLA_DX' + NL + '#if VIOLA_DX == 2' + NL + '#extension GL_KHR_shader_subgroup_shuffle : require' + NL + '#endif' + NL + '#endif' + NL, 'ext')
ls = 'layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;' + NL
s = rep(s, ls, '#ifdef VIOLA_DX' + NL + 'layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;   // H575 viola dx: one wave64' + NL + '#else' + NL + ls + '#endif' + NL, 'ls')
# stock math text, copied verbatim (grid lines + the inner 8-fma sum)
g = re.search(r'( *const vec4 grid0 = [^\n]*\n *const vec4 grid1 = [^\n]*\n)', s)
m = re.search(r'( *const FLOAT_TYPE sum =\n(?:[^\n]*\n)*? *FLOAT_TYPE\(0\.0\)\)\)\)\)\)\)\)\);\n)', s)
if not g or not m or s.count('const FLOAT_TYPE sum =') != 1: sys.exit('stock grid/sum text not found')
def ind(t, k):
    return ''.join(' ' * k + x.lstrip() + NL for x in t.rstrip(NL).split(NL))
GRID = ind(g.group(1), 12); SUM = ind(m.group(1), 12)
if SUM.count('fma(') != 8 or GRID.count('viola_g3s(') != 2: sys.exit('stock grid/sum text changed')
for a in ('const float dscale = d * (1 + 2 * scale);', 'const uint scale = (data_a[ibi].scales[ib32/2] >> (4 * (ib32 & 1))) & 0xF;',
          'const u8vec2 qs = unpack8(uint32_t(data_a_packed16[ibi].qs[4 * ib32 + l])).xy;', 'const uint sign = data_a[ibi].signs[4 * ib32 + l];',
          'const uint qh = data_a[ibi].qh[ib32];', 'const float d = float(data_a[ibi].d);', 'temp[j][n] = fma(dscale, sum, temp[j][n]);',
          'const uint TPB = NUM_COLS <= 4 ? 8 : 16;', 'reduce_result(temp, d_offset, first_row, num_rows, tid);'):
    if s.count(a) != 1: sys.exit('stock anchor changed: ' + a)
FOLD_HEAD = '''                const uint ibi = a_offset + (first_row + n) * 2u + osb;
                const float d = float(data_a[ibi].d);
                const uint scale = (data_a[ibi].scales[oib/2] >> (4 * (oib & 1))) & 0xF;
                const float dscale = d * (1 + 2 * scale);
'''
DX = r'''// H575 viola dx (agent gemm, by obl1vn, GPL-3.0): bitwise all-lanes iq3_s dmmv_id for k = 512, see qw4/h575/gen_dx_v1.py.
#if VIOLA_DX == 1
shared FLOAT_TYPE viola_dxs[NUM_ROWS * 64];
#elif VIOLA_DX != 2
#error VIOLA_DX must be 1 or 2
#endif
#if defined(VIOLA_DXR) && VIOLA_DX != 1
#error VIOLA_DXR needs VIOLA_DX=1
#endif
void compute_outputs(const uint32_t first_row, const uint32_t num_rows) {
    uint a_offset, b_offset, d_offset;
    get_offsets(a_offset, b_offset, d_offset);

    const uint num_blocks_per_row = VIOLA_NBPR(p.ncols / QUANT_K); // H414 viola zskip
    const uint tid = gl_LocalInvocationID.x;
    const FLOAT_TYPE vz = FLOAT_TYPE(uintBitsToFloat(p.ncols & 0x80000000u));   // H575: opaque +0 accumulator start (H563 rule)

    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint i = 0; i < NUM_ROWS; ++i) {
            temp[j][i] = vz;
        }
    }

    if (num_blocks_per_row == 2u && NUM_COLS == 1) {
        // phase 1: lane (sb, ib32, l) -> stock inner sum of l-step l of superblock sb, every row
        const uint sb   = tid >> 5;
        const uint ib32 = (tid >> 2) & 7u;
        const uint l    = tid & 3u;
        const uint y_idx = sb * QUANT_K + 32 * ib32;
        const vec4 b0 = vec4(data_b_v4[(b_offset + y_idx) / 4 + 2*l + 0]);
        const vec4 b4 = vec4(data_b_v4[(b_offset + y_idx) / 4 + 2*l + 1]);
#if VIOLA_DX == 2
        FLOAT_TYPE sv[NUM_ROWS];
#endif
        [[unroll]] for (uint n = 0; n < NUM_ROWS; ++n) {
#if VIOLA_DX == 2
            sv[n] = vz;
#endif
            if (n < num_rows) {
            const uint ibi = a_offset + (first_row + n) * 2u + sb;
            const uint qh = data_a[ibi].qh[ib32];
            const u8vec2 qs = unpack8(uint32_t(data_a_packed16[ibi].qs[4 * ib32 + l])).xy; // vec4 used due to #12147
            const uint sign = data_a[ibi].signs[4 * ib32 + l];
@GRID@
@SUM@
#if VIOLA_DX == 1
            viola_dxs[n * 64u + tid] = sum;
#else
            sv[n] = sum;
#endif
            }
        }
#if VIOLA_DX == 1
        barrier();
#endif
        // phase 2: stock owner lane (osb*8 + oib in 16-lane block ob) folds its 4 sums in stock order
        const uint ob  = tid >> 4;
        const uint osb = (tid >> 3) & 1u;
        const uint oib = tid & 7u;
#ifdef VIOLA_DXR
        [[unroll]] for (uint k = 0; k < (NUM_ROWS + 3u) / 4u; ++k) {
            const uint n = 4u * k + ob;
            FLOAT_TYPE t = vz;
            if (n < num_rows) {
@FOLD_HEAD@
                [[unroll]] for (uint ll = 0; ll < 4u; ++ll) {
                    t = fma(dscale, viola_dxs[n * 64u + osb * 32u + oib * 4u + ll], t);
                }
            }
            [[unroll]] for (uint mm = 0; mm < 4u; ++mm) {
                if (4u * k + mm < NUM_ROWS && ob == mm) {
                    temp[0][4u * k + mm] = t;
                }
            }
        }
#else
        [[unroll]] for (uint n = 0; n < NUM_ROWS; ++n) {
#if VIOLA_DX == 2
            const FLOAT_TYPE g0 = subgroupShuffle(sv[n], osb * 32u + oib * 4u + 0u);
            const FLOAT_TYPE g1 = subgroupShuffle(sv[n], osb * 32u + oib * 4u + 1u);
            const FLOAT_TYPE g2 = subgroupShuffle(sv[n], osb * 32u + oib * 4u + 2u);
            const FLOAT_TYPE g3 = subgroupShuffle(sv[n], osb * 32u + oib * 4u + 3u);
#endif
            if (n < num_rows && ob == 0u) {
@FOLD_HEAD@
                FLOAT_TYPE t = temp[0][n];
#if VIOLA_DX == 1
                [[unroll]] for (uint ll = 0; ll < 4u; ++ll) {
                    t = fma(dscale, viola_dxs[n * 64u + osb * 32u + oib * 4u + ll], t);
                }
#else
                t = fma(dscale, g0, t);
                t = fma(dscale, g1, t);
                t = fma(dscale, g2, t);
                t = fma(dscale, g3, t);
#endif
                temp[0][n] = t;
            }
        }
#endif
    } else {
        // other shapes: stock loop (opaque +0 start = H562 RZ, bitwise)
        const uint blocks_per_wg = gl_WorkGroupSize.x/TPB;
        const uint itid = tid % TPB;
        const uint ix = tid / TPB;
        [[unroll]] for (uint i = ix; i < num_blocks_per_row; i += blocks_per_wg)
            calc_superblock(a_offset, b_offset, itid, i, num_blocks_per_row, first_row, num_rows);
    }

    reduce_result(temp, d_offset, first_row, num_rows, tid);
}

'''
DX = DX.replace('@GRID@' + NL, GRID).replace('@SUM@' + NL, SUM).replace('@FOLD_HEAD@' + NL, FOLD_HEAD)
if '@' in DX: sys.exit('template placeholder left')
i = s.find('void compute_outputs('); j = s.find('void main() {')
if i < 0 or j < i or s.count('void compute_outputs(') != 1 or s.count('void main() {') != 1: sys.exit('compute_outputs/main anchors changed')
s = s[:i] + '#ifdef VIOLA_DX' + NL + DX + '#else' + NL + s[i:j] + '#endif' + NL + s[j:]
open(OUT, 'w', newline=NL).write(s)
print('gen_dx_v1 ok %d lines, H575 marks %d' % (len(s.split(NL)), s.count('H575')))
