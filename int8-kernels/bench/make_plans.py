#!/usr/bin/env python3
"""Writes the test data and run plans for the four int8 matrix kernels.
QKV uses random numbers. The other three use zeros, as in my 21 December test.
usage: make_plans.py SPV_DIR OUT_DIR"""
import array, os, random, sys
spv, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.makedirs(out, exist_ok=True)
r = random.Random(847)
def f32(n): return array.array("f", [r.uniform(0.5e-3, 1.5e-3) for _ in range(n)]).tobytes()
x = r.randbytes(1453056 * 12) + f32(132096); x += bytes(18493440 - len(x))
w = r.randbytes(7077888 * 4) + f32(1536 * 4)
open(out + "/x.bin", "wb").write(x); open(out + "/w.bin", "wb").write(w)
# name, buffers, shader, workgroups, bindings, jobs per run, billions of operations per job (2 x M x N x K)
K = [("qkv", [("X", out + "/x.bin", 0), ("W", out + "/w.bin", 0), ("Y", "-", 101449728)], "qkv", 768, "X W Y", 4, 2 * 4096 * 6144 * 4096 / 1e9),
     ("gate_up", [("X", "-", 18493440), ("W", "-", 132235264), ("Y", "-", 236716032)], "gate_up", 3584, "X W Y", 2, 2 * 4096 * 28672 * 4096 / 1e9),
     ("down", [("X", "-", 62877696), ("W", "-", 66666496), ("Y", "-", 405798912)], "down", 2048, "X W Y@135266304", 2, 2 * 4096 * 4096 * 14336 / 1e9),
     ("attn_out", [("X", "-", 17965056), ("W", "-", 18890752), ("Y", "-", 67633152)], "attn_out", 512, "X W Y", 2, 2 * 4096 * 4096 * 4096 / 1e9)]
with open(out + "/tests.txt", "w") as t:
    for name, bufs, s, g, bind, jobs, gops in K:
        with open(f"{out}/{name}.plan", "w") as p:
            for b in bufs: p.write("buf %s %s %d\n" % b)
            for i in range(jobs): p.write(f"disp {name}{i} {spv}/{s}.spv {g} {bind}\n")
        t.write(f"{name} {jobs} {gops:.6f}\n")
print("plans written to", out)
