#!/usr/bin/env python3
# gen_wfo_v1.py - H255 (agent gemm, by obl1vn, GPL-3.0): 200-TOPS lever (2) "SGPR budget for 12-MAC" MEASURED as: free the per-load soffset SGPRs.
# Why (M, cases/xbwrun_v1/{w3h,pkh10}.dis final BB8): every W s_buffer_load gets its OWN soffset SGPR from an s_add_u32 (w3h 35 adds / 36 loads, only 3 folded;
# pkh10 33 adds / 32 loads, 0 folded), living in s96-s105/vcc/ring space. ACO's smem_combine folds base+const into the SMEM immediate only when the add is NUW,
# and apply_nuw_to_offsets / nir_opt_offsets prove NUW by range analysis, which fails on wq = (nb*32 + h)*S (workgroup id / loop phi -> unbounded).
# ONE change: wq = ((nb*32 + h)*S) & MASK with MASK = 2^ceil(log2(size of the W array)) - 1 >= every valid index -> identity on all valid inputs
# (y bit-identical by construction), but the upper bound of wq*4 + const is now provable -> all W loads share one base SGPR + immediate offsets (E).
# usage: gen_wfo_v1.py SRC_CASE_DIR OUT_CASE_DIR
import os, re, shutil, sys
src, out = sys.argv[1], sys.argv[2]
S = open(os.path.join(src, 'gemm.comp')).read()
m = re.search(r'uniform B1 \{ (?:int WD|ivec4 WT4)\[(\d+)\];', S); assert m, 'W array not found'
size = int(m.group(1)); mask = (1 << (size - 1).bit_length()) - 1; assert size - 1 <= mask < 2 * size
pat = re.compile(r'const int wq = (\(nb \* 32 \+ h\) \* (\d+));')
hits = pat.findall(S); assert len(hits) == 1, hits
stride = int(hits[0][1])
arr = 'WD' if 'int WD[' in S else 'WT4'
offs = [int(x) for x in re.findall(arr + r'\[wq \+ (\d+)\]', S)]; assert offs and max(offs) < stride
assert (255 * 32 + 31) * stride + max(offs) < size, 'max valid index exceeds the W array'
S2 = pat.sub(lambda q: f'const int wq = ({q.group(1)}) & 0x{mask:X};   // H255 gen_wfo_v1: identity mask (valid wq < {size}) -> provable NUW -> W offsets fold into the SMEM immediate (by obl1vn)', S)
hl = S2.split('\n')
hl.insert(1, f'// H255 gen_wfo_v1.py (by obl1vn): W base wq masked with 0x{mask:X} (identity, provable bound) so ACO folds every W load offset into the immediate; only wq changed')
S2 = '\n'.join(hl)
os.makedirs(out, exist_ok=True)
open(os.path.join(out, 'gemm.comp'), 'w').write(S2)
for f in ('b0.bin', 'b1.bin'):
    p = os.path.join(out, f)
    if os.path.lexists(p): os.remove(p)
    os.symlink(os.path.realpath(os.path.join(src, f)), p)
shutil.copy(os.path.join(src, 'meta.txt'), os.path.join(out, 'meta.txt'))
if os.path.exists(os.path.join(src, 'wg.txt')): shutil.copy(os.path.join(src, 'wg.txt'), os.path.join(out, 'wg.txt'))
print(f'gen_wfo_v1: {out}: {arr}[{size}] stride {stride} max off {max(offs)} -> wq & 0x{mask:X} ({len(offs)} W loads in the source)')
