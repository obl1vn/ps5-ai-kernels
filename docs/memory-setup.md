# Memory setup on a PS5 Pro

Check this before you test the 95B engine or Qwen4 on a PS5 Pro. If it is wrong, everything still runs, but it can be several times slower.

## Why it matters

The PS5 Pro has 16 GB of fast GDDR6 and 2 GB of slower DDR5. Newer PS5 Linux loaders and kernels give both to Linux as one pool. The GPU can then put parts of a model in the slow DDR5 without any warning.

I measured this on 19 December 2026:

| | DDR5 mixed in | DDR5 kept apart |
|---|---|---|
| GPU reads from video memory | 539 GB/s | 538 GB/s |
| GPU reads from shared memory | 40 to 120 GB/s | 535 to 540 GB/s |
| Qwen4, plain chat | 45.9 tok/s | 144.5 tok/s before the DDR5 was added |

## My settings

| Setting | Value | What it does |
|---|---|---|
| `movablecore=2000M` on the kernel command line | | Puts the DDR5 in a zone the GPU's shared memory does not use. The system and programs fill it first |
| `ttm.pages_limit=3407872` on the kernel command line | 13 GB | The most shared memory the GPU can use |
| `vram.txt` on the boot partition | `0x80000000`, 2 GB | Fixed video memory |

That gives the GPU 15 GB of fast memory. About 0.8 GB of GDDR6 is left for the kernel, and the system runs mostly in the DDR5.

**A wrong boot setting can stop the console from starting Linux.** Back up the files first, change one thing at a time, and make sure the boot partition is not full. How you edit these depends on your Linux image.

## Check it

```
grep -o "movablecore=[^ ]*" /proc/cmdline
lsmem -o RANGE,SIZE,ZONES
awk '/^Node/{z=$4} /pages free/{f=$3} $1=="managed"&&$2>0{printf "%s total %d MiB, free %d MiB\n",z,$2/256,f/256}' /proc/zoneinfo
```

The 2 GB range at `0x0000000880000000` should say `Movable`. Its free memory should be low, because the system is using it. This is mine on 28 December, with nothing running:

```
Normal total 12167 MiB, free 11290 MiB
Movable total 1711 MiB, free 26 MiB
```

If `lsmem` shows no range at that address, your loader or kernel does not give Linux the DDR5. The GPU cannot land in it, so you do not need `movablecore`.

A base PS5 has no DDR5 like this. See [base-ps5.md](base-ps5.md).
