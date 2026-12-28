#!/usr/bin/env python3
# gguf_read_v1.py - agent gemm, by obl1vn (GPL-3.0). Minimal GGUF reader (v2/v3 format): metadata, tensor infos, and
# dequantization of F32 / F16 / Q4_0 / Q8_0 / Q6_K tensors to float32 numpy (memmap, reads only what is asked for).
#   list FILE            -> metadata summary + tensors (name, type, shape)
import sys, struct
import numpy as np

T_F32, T_F16, T_Q4_0, T_Q8_0, T_Q6_K = 0, 1, 2, 8, 14
TNAME = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K'}


class GGUF:
    def __init__(self, path):
        self.f = open(path, 'rb'); self.mm = np.memmap(path, dtype=np.uint8, mode='r')
        r = self._r
        magic, ver = r('<4sI')
        assert magic == b'GGUF', magic
        nt, nkv = r('<QQ')
        self.meta = {}
        for _ in range(nkv):
            k = self._str(); self.meta[k] = self._val(r('<I')[0])
        self.tensors = {}
        for _ in range(nt):
            name = self._str(); nd = r('<I')[0]; dims = r(f'<{nd}Q'); typ = r('<I')[0]; off = r('<Q')[0]
            self.tensors[name] = (typ, tuple(dims), off)
        align = self.meta.get('general.alignment', 32)
        p = self.f.tell(); self.data = (p + align - 1) // align * align

    def _r(self, fmt):
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))

    def _str(self):
        n = self._r('<Q')[0]; return self.f.read(n).decode('utf-8', 'replace')

    def _val(self, t):
        fm = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}
        if t in fm:
            return self._r(fm[t])[0]
        if t == 8:
            return self._str()
        if t == 9:
            et = self._r('<I')[0]; n = self._r('<Q')[0]
            vals = [self._val(et) for _ in range(n)]
            return vals if n <= 16 else f'<array {n}>'
        raise ValueError(t)

    def get(self, name):
        """float32 array with shape (rows, cols) = (dims[1], dims[0]) for 2-D tensors (ggml order: dims[0] contiguous)."""
        typ, dims, off = self.tensors[name]
        n = int(np.prod(dims)); base = self.data + off
        if typ == T_F32:
            a = np.frombuffer(self.mm, dtype=np.float32, count=n, offset=base).copy()
        elif typ == T_F16:
            a = np.frombuffer(self.mm, dtype=np.float16, count=n, offset=base).astype(np.float32)
        elif typ == T_Q4_0:
            nb = n // 32; b = np.frombuffer(self.mm, dtype=np.uint8, count=nb * 18, offset=base).reshape(nb, 18)
            d = b[:, :2].copy().view(np.float16).astype(np.float32)
            qs = b[:, 2:]
            lo = (qs & 15).astype(np.int8) - 8; hi = (qs >> 4).astype(np.int8) - 8
            a = (np.concatenate([lo, hi], axis=1).astype(np.float32) * d).reshape(-1)
        elif typ == T_Q8_0:
            nb = n // 32; b = np.frombuffer(self.mm, dtype=np.uint8, count=nb * 34, offset=base).reshape(nb, 34)
            d = b[:, :2].copy().view(np.float16).astype(np.float32)
            a = (b[:, 2:].copy().view(np.int8).astype(np.float32) * d).reshape(-1)
        elif typ == T_Q6_K:
            nb = n // 256; b = np.frombuffer(self.mm, dtype=np.uint8, count=nb * 210, offset=base).reshape(nb, 210)
            ql = b[:, :128].astype(np.int32); qh = b[:, 128:192].astype(np.int32)
            sc = b[:, 192:208].copy().view(np.int8).astype(np.float32); d = b[:, 208:210].copy().view(np.float16).astype(np.float32)
            y = np.zeros((nb, 256), np.float32)
            for half in range(2):
                qlh = ql[:, 64 * half:64 * half + 64]; qhh = qh[:, 32 * half:32 * half + 32]; sch = sc[:, 8 * half:8 * half + 8]
                for l in range(32):
                    is_ = l // 16
                    q1 = ((qlh[:, l] & 15) | (((qhh[:, l] >> 0) & 3) << 4)) - 32
                    q2 = ((qlh[:, l + 32] & 15) | (((qhh[:, l] >> 2) & 3) << 4)) - 32
                    q3 = ((qlh[:, l] >> 4) | (((qhh[:, l] >> 4) & 3) << 4)) - 32
                    q4 = ((qlh[:, l + 32] >> 4) | (((qhh[:, l] >> 6) & 3) << 4)) - 32
                    o = 128 * half
                    y[:, o + l] = d[:, 0] * sch[:, is_ + 0] * q1
                    y[:, o + l + 32] = d[:, 0] * sch[:, is_ + 2] * q2
                    y[:, o + l + 64] = d[:, 0] * sch[:, is_ + 4] * q3
                    y[:, o + l + 96] = d[:, 0] * sch[:, is_ + 6] * q4
            a = y.reshape(-1)
        else:
            raise NotImplementedError(TNAME.get(typ, typ))
        return a.reshape(tuple(reversed(dims))) if len(dims) > 1 else a


if __name__ == '__main__':
    g = GGUF(sys.argv[2])
    for k, v in g.meta.items():
        if not str(v).startswith('<array') and 'token' not in k:
            print(f'meta {k} = {v}')
    for n, (t, d, o) in list(g.tensors.items())[:14]:
        print(f'tensor {n} {TNAME.get(t, t)} {d}')
    print(f'{len(g.tensors)} tensors; types: ' + ', '.join(sorted({TNAME.get(t, str(t)) for t, _, _ in g.tensors.values()})))
