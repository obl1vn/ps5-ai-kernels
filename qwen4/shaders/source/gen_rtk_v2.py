#!/usr/bin/env python3
# gen_rtk_v2.py - H531 viola rtk2 (agent gemm, by obl1vn, GPL-3.0): rtk.comp (from h517/gen_rtk_v1.py) -> rtk2.comp with 3 optional variants.
#   no variant define = the v1 text plus #if lines only -> must rebuild the v1 rtk_w32/w64 SPIR-V byte-identical (checked in the kit).
#   -DRTK_FAST : the same picks in the same order as the stock topk_moe butterfly (max selection prob, lowest expert on ties),
#                but 2 subgroup reductions per pick (orderable uint key: subgroupMax, then subgroupMin of the expert among lanes holding it).
#   -DRTK_L1   : POISON diag: picks fixed (k*37+5) % n, weights from probs[0] (softmax stays live) = cost of the stock pick loop.
#   -DRTK_L2   : POISON diag: the last WG writes fixed ids/weights without reading logits = cost of the whole tail after the counter.
# usage: gen_rtk_v2.py <rtk.comp from v1> <out dir>
import os, sys

def sub1(s, old, new):
    n = s.count(old)
    if n != 1:
        sys.exit("gen_rtk_v2: anchor count %d (want 1): %r" % (n, old[:60]))
    return s.replace(old, new)

def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    nl = chr(10)
    s = open(src).read()
    # 1) key helpers before rtk_topk_main (only under RTK_FAST)
    helpers = nl.join([
        "#ifdef RTK_FAST",
        "// H531 viola rtk2 (by obl1vn): orderable key of a float (both zeros -> +0, -inf lowest); key order == float order for non-NaN values",
        "uint rtk_key(const float f) {",
        "    const uint u = (f == 0.0) ? 0u : floatBitsToUint(f);",
        "    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);",
        "}",
        "float rtk_unkey(const uint k) {",
        "    return uintBitsToFloat((k & 0x80000000u) != 0u ? (k & 0x7FFFFFFFu) : ~k);",
        "}",
        "#endif"]) + nl
    s = sub1(s, nl + "void rtk_topk_main() {" + nl, nl + helpers + "void rtk_topk_main() {" + nl)
    # 2) the stock pick loop -> #if RTK_FAST / RTK_L1 / stock
    a0 = "    for (int k = 0; k < n_expert_used; k++) {" + nl
    b0 = "    if (with_norm != 0) {" + nl
    if s.count(a0) != 1 or s.count(b0) != 1:
        sys.exit("gen_rtk_v2: pick loop anchors not unique (%d %d)" % (s.count(a0), s.count(b0)))
    ia = s.index(a0); ib = s.index(b0)
    if ib < ia:
        sys.exit("gen_rtk_v2: anchors out of order")
    stock = s[ia:ib]
    if "subgroupShuffleXor" not in stock:
        sys.exit("gen_rtk_v2: stock loop has no butterfly")
    tailk = nl.join([
        "        if ((k & (WARP_SIZE - 1)) == lane) {",
        "            output_weights[k / WARP_SIZE] = max_val;",
        "        }",
        "        if ((max_expert & (WARP_SIZE - 1)) == lane) {",
        "            selection_probs[max_expert / WARP_SIZE] = -INFINITY;",
        "            ids[ids_offset + k] = max_expert;",
        "            wt_sum += max_val;",
        "        }",
        "    }"]) + nl
    fast = nl.join([
        "    // H531 RTK_FAST (by obl1vn): per lane the stock strict-greater scan (lowest expert on ties), then max key + min expert = the stock butterfly result",
        "    for (int k = 0; k < n_expert_used; k++) {",
        "        uint bk = 0u;",
        "        uint be = 0xFFFFFFFFu;",
        "        [[unroll]]",
        "        for (uint i = 0; i < n_experts; i += WARP_SIZE) {",
        "            const uint expert = i + lane;",
        "            if (n_experts % WARP_SIZE == 0 || expert < n_experts) {",
        "                const uint kk = rtk_key(selection_probs[i / WARP_SIZE]);",
        "                if (be == 0xFFFFFFFFu || kk > bk) {",
        "                    bk = kk;",
        "                    be = expert;",
        "                }",
        "            }",
        "        }",
        "        const uint gk = subgroupMax(bk);",
        "        const uint max_expert = subgroupMin(bk == gk ? be : 0xFFFFFFFFu);",
        "        float max_val;",
        "        if (has_bias == 0u) {",
        "            max_val = rtk_unkey(gk);",
        "        } else {",
        "            float pv = probs[0];",
        "            [[unroll]]",
        "            for (uint i = 1; i < experts_per_thread; i++) {",
        "                if (i == max_expert / WARP_SIZE) { pv = probs[i]; }",
        "            }",
        "            max_val = subgroupShuffle(pv, max_expert & (WARP_SIZE - 1));",
        "        }"]) + nl + tailk
    l1 = nl.join([
        "    // H531 RTK_L1 POISON diag (by obl1vn): fixed picks, softmax kept live through probs[0]",
        "    for (int k = 0; k < n_expert_used; k++) {",
        "        const uint max_expert = (uint(k) * 37u + 5u) % n_experts;",
        "        const float max_val = probs[0];"]) + nl + tailk
    s = s[:ia] + "#if defined(RTK_FAST)" + nl + fast + "#elif defined(RTK_L1)" + nl + l1 + "#else" + nl + stock + "#endif" + nl + s[ib:]
    # 3) RTK_L2: the last WG skips the whole stock tail
    l2 = nl.join([
        "#ifdef RTK_L2",
        "    // H531 RTK_L2 POISON diag (by obl1vn): no logits read / softmax / picks",
        "    if (gl_LocalInvocationIndex < n_expert_used) {",
        "        ids[gl_LocalInvocationIndex] = (gl_LocalInvocationIndex * 37u + 5u) % RTK_NEXP;",
        "        weights[gl_LocalInvocationIndex] = 0.125;",
        "    }",
        "#else",
        "    rtk_topk_main();",
        "#endif"]) + nl
    s = sub1(s, "    rtk_topk_main();" + nl + "}" + nl, l2 + "}" + nl)
    with open(os.path.join(out, "rtk2.comp"), "w", newline=nl) as f:
        f.write(s)
    print("gen_rtk_v2: wrote %s (%d B, stock loop %d B)" % (os.path.join(out, "rtk2.comp"), len(s), len(stock)))

if __name__ == "__main__":
    main()
