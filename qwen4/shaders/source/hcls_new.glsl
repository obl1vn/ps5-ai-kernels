// H533 (agent gemm, by obl1vn, GPL-3.0): HCUP_PRE latency-chain variant, same math in the same order (bitwise by construction).
//   Stock chain = 3 dependent DRAM round trips: b -> silu -> barrier -> W (17 u16 / lane) -> reduce -> barrier -> xn.
//   VIOLA_NEW issues b, the WG's W rows and (mode 2, t < 8) xn up front, so the three round trips overlap.
//   LS_W 0 = W per lane from a16 after the barrier (stock) | 1 = the WG's 4 chunks (8 rows x 272 B = 544 dwords each)
//   staged into LDS with coalesced dword loads | 4 = same with uvec4 loads. Unaligned w16 -> u16-pair fallback (same bytes).
//   XH 1 = xn loads hoisted to the start (mode 2), 0 = after the second barrier (stock order).
#ifndef LS_W
#define LS_W 0
#endif
#ifndef XH
#define XH 1
#endif
#if LS_W > 0
layout(binding = 0, std430) readonly buffer A32 { uint a32[]; };
shared uint sw[2176];
#endif
#if LS_W == 4
layout(binding = 0, std430) readonly buffer A128 { uvec4 a128[]; };
#endif
uint hc_row0(const uint c, const uint wg) {
    return pc.mode == 2u ? c * pc.nembd + wg * 8u : wg * 32u + c * 8u;
}
uint hc_pair(const uint hw) {
    return uint(a16[hw]) | (uint(a16[hw + 1u]) << 16);
}
void main() {
    const uint t = gl_LocalInvocationID.x;
    const uint wg = gl_WorkGroupID.x;
    const float bt = bv[pc.b4 + t];
#if LS_W == 1
    uint wv[9];
    if ((pc.w16 & 1u) == 0u) {
        [[unroll]] for (uint n = 0; n < 9u; n++) {
            const uint i = t + 256u * n; wv[n] = 0u;
            if (i < 2176u) {
                const uint c = i / 544u; const uint w = i - c * 544u; const uint r0 = hc_row0(c, wg);
                if (r0 + w / 68u < pc.nrows) { wv[n] = a32[(pc.w16 >> 1) + r0 * 68u + w]; }
            }
        }
    } else {
        [[unroll]] for (uint n = 0; n < 9u; n++) {
            const uint i = t + 256u * n; wv[n] = 0u;
            if (i < 2176u) {
                const uint c = i / 544u; const uint w = i - c * 544u; const uint r0 = hc_row0(c, wg);
                if (r0 + w / 68u < pc.nrows) { wv[n] = hc_pair(pc.w16 + 2u * (r0 * 68u + w)); }
            }
        }
    }
#elif LS_W == 4
    uvec4 wv[3];
    if ((pc.w16 & 7u) == 0u) {
        [[unroll]] for (uint n = 0; n < 3u; n++) {
            const uint i = t + 256u * n; wv[n] = uvec4(0u);
            if (i < 544u) {
                const uint c = i / 136u; const uint w = i - c * 136u; const uint r0 = hc_row0(c, wg);
                if (r0 + w / 17u < pc.nrows) { wv[n] = a128[(pc.w16 >> 3) + r0 * 17u + w]; }
            }
        }
    } else {
        [[unroll]] for (uint n = 0; n < 3u; n++) {
            const uint i = t + 256u * n; wv[n] = uvec4(0u);
            if (i < 544u) {
                const uint c = i / 136u; const uint w = i - c * 136u; const uint r0 = hc_row0(c, wg);
                if (r0 + w / 17u < pc.nrows) {
                    const uint h0 = pc.w16 + 8u * (r0 * 17u + w);
                    wv[n] = uvec4(hc_pair(h0), hc_pair(h0 + 2u), hc_pair(h0 + 4u), hc_pair(h0 + 6u));
                }
            }
        }
    }
#endif
#if XH == 1
    float xp[4];
    if (pc.mode == 2u && t < 8u) {
        const uint i0 = wg * 8u + t;
        [[unroll]] for (uint h = 0; h < 4u; h++) { xp[h] = xv[pc.x4 + i0 + h * pc.xs1]; }
    }
#endif
    {
        const float v = bt * pc.s;
        sb[t] = v / (1.0 + exp(-v));
    }
#if LS_W == 1
    [[unroll]] for (uint n = 0; n < 9u; n++) { const uint i = t + 256u * n; if (i < 2176u) { sw[i] = wv[n]; } }
#elif LS_W == 4
    [[unroll]] for (uint n = 0; n < 3u; n++) {
        const uint i = t + 256u * n;
        if (i < 544u) { sw[4u * i] = wv[n].x; sw[4u * i + 1u] = wv[n].y; sw[4u * i + 2u] = wv[n].z; sw[4u * i + 3u] = wv[n].w; }
    }
#endif
    barrier();
    const uint r = t >> 3;
    const uint j = t & 7u;
    uint row;
    if (pc.mode == 2u) {
        row = (r >> 3) * pc.nembd + wg * 8u + (r & 7u);
    } else {
        row = wg * 32u + r;
    }
    float acc = 0.0;
    if (row < pc.nrows) {
        uint16_t hq[17];
#if LS_W == 0
        const uint base = pc.w16 + (row * 8u + j) * 17u;
        [[unroll]] for (uint e = 0; e < 17u; e++) { hq[e] = a16[base + e]; }
#else
        const uint off = (r & 7u) * 136u + j * 17u;
        const uint hb = off & 1u;
        const uint wb = (r >> 3) * 544u + (off >> 1);
        uint w9[9];
        [[unroll]] for (uint i = 0; i < 9u; i++) { w9[i] = sw[wb + i]; }
        [[unroll]] for (uint e = 0; e < 17u; e++) {
            const uint lo = (e & 1u) == 0u ? (w9[e >> 1] & 0xffffu) : (w9[e >> 1] >> 16);
            const uint hi = (e & 1u) == 0u ? (w9[e >> 1] >> 16) : (w9[(e + 1u) >> 1] & 0xffffu);
            hq[e] = uint16_t(hb == 0u ? lo : hi);
        }
#endif
        const float dd = float(uint16BitsToFloat16(hq[0]));
        const uint bb = j * 32u;
        float sum = 0.0;
        [[unroll]] for (uint k = 0; k < 16u; k++) {
            const int q = int(int16_t(hq[1u + k]));
            sum += float((q << 24) >> 24) * sb[bb + 2u * k] + float(q >> 8) * sb[bb + 2u * k + 1u];
        }
        acc = dd * sum;
    }
    acc = subgroupClusteredAdd(acc, 8);
    if (pc.mode == 2u) {
        if (j == 0u) {
            sg[r] = acc;
        }
        barrier();
        if (t < 8u) {
            const uint i0 = wg * 8u + t;
            float res = 0.0;
            [[unroll]] for (uint h = 0; h < 4u; h++) {
                const float g = sg[h * 8u + t];
#if XH == 1
                res = fma(xp[h], 1.0 / (1.0 + exp(-g)), res);
#else
                res = fma(xv[pc.x4 + i0 + h * pc.xs1], 1.0 / (1.0 + exp(-g)), res);
#endif
            }
            dv[pc.d4 + i0] = pc.hs * res;
        }
    } else if (j == 0u && row < pc.nrows) {
        dv[pc.d4 + row] = acc;
    }
}
