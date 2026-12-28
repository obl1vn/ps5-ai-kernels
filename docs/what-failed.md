# What did not work

Failed ideas save other people time, so here they are.

## Expert engine, Mistral 5 Nano

| Idea | Result |
|---|---|
| Swap in a new set of experts at each topic change | No better. Too many unrelated experts are used anyway |
| Replace a missing expert with its average output | Worse than using another loaded expert (KL 0.074 against 0.047) |
| Drop a missing expert completely | Worse too (0.062 against 0.047) |
| Add a late expert's result a few layers later | Added about 0.013 KL on one text. Not used |
| Guess experts from the token alone | Would catch about 15% of late reads. I needed 30% |
| Compress the expert file | At most 7.6% smaller. Not worth the time to unpack |
| Built-in multi-token prediction, 3 tokens | Slower: 63.6 to 56.5 tok/s |
| Evict experts by use count | About the same number of reads, worse quality |
| Read the next two layers early for big batches | No gain |

## Qwen3.8-Flash-Next, 125B

I tried this one on 18 December, before Mistral 5 Nano, and dropped it. Tests H722 to H731.

- Cut down to fit in memory, it wrote at 53 to 54 tok/s.
- In full, only about 15% of its experts fit in memory. Keeping only those and never reading the SSD gave a KL divergence of 0.486, which is unusable.
- Reading the important missing experts from the SSD brought that to 0.079, but I estimated only 14 to 22 tok/s.

AIEngineOnSmallUniMem runs this model much faster on a base PS5, with smaller experts and a different design.

## Qwen4-35B-A3B

| Idea | Result |
|---|---|
| Check draft tokens with int8 maths | 14.4% slower and less accurate |
| Share work between tokens that use the same expert | No gain. The cost is per pair, not per byte |
| Split small matrix jobs further | Slower. Each job already sits at its start-up cost |

## Int8 kernels

| Idea | Result |
|---|---|
| Bake one weight word into the code for the full 16 multiply-adds | Correct results, but only 85.4 TOPS so far. Bigger code fell to 44 |
| Change wave priority | No gain |
| Padding on 4096-wide layers | No gain. It only helped the "down" layer |

## GPU hangs

| Date | What was running | Cause |
|---|---|---|
| 24 Nov | A compiler change that moved loads earlier | Not found. I dropped the change |
| 11 Dec, twice | Replay of a recorded command buffer | One of its buffers had been resized, so the GPU wrote to memory it no longer owned |
| 19 Dec | Mistral 5 Nano test at 128K context | Not found |

If you replay command buffers, throw the recording away whenever a buffer changes size.
