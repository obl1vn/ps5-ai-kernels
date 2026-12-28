# Timeline

About 890 numbered tests in five weeks, from the first int8 kernel to the 95B engine. Test IDs (H341 and so on) match the raw logs.

## 1. First int8 kernels: 21 to 24 November 2026

| Date | What happened |
|---|---|
| 21 Nov | First matrix kernel: 66 TOPS. By the end of the day: 82. Stock llama.cpp read a 4,096-token Mistral 7B prompt at 1,024 tok/s. |
| 21 Nov | Attention moved to the int8 instructions: 29.2 ms down to 4.85 ms for each layer. |
| 22 Nov | Found that an instruction with 12 multiply-adds beats the 8 version only when the weights are packed for it. |
| 24 Nov | First GPU hang (H217), while moving loads around in the compiler. |

## 2. The big gains: 25 November to 4 December

| Date | What happened |
|---|---|
| 25 Nov | 99.6 TOPS in the morning, 114 by midday with longer chains and shared weights. |
| 25 Nov, evening | Four sets of tokens per lane: **134.6 TOPS** (H311). |
| 26 Nov | A whole 4,096-token Mistral 7B prompt in 652.7 ms: **6,275 tok/s** (H341). |
| 4 Dec | Better cache order and padded weights: 144.5 TOPS on gate and up, 138.1 on down and QKV. The whole prompt now takes 613.5 ms: **6,676 tok/s** (H373). |

## 3. Qwen4-35B-A3B: 5 to 13 December

| Date | What happened |
|---|---|
| 7 to 10 Dec | Small GPU jobs merged into bigger ones. Recorded command buffers replayed for each token. |
| 11 Dec | Two GPU hangs. Cause: replaying a recording after one of its buffers had changed size (H627). |
| 13 Dec | About 144 tok/s, and about 210 on code with a DFlash2 draft model. |

## 4. Mistral 5 Nano, 95B: 19 to 27 December

On 18 December I tested Qwen3.8-Flash-Next (125B) and dropped it. See [what failed](what-failed.md).

Writing speed. "Overall" includes the slow start of each reply.

| Date | What happened | Overall |
|---|---|---|
| 19 Dec | Stock llama.cpp, experts read through the file cache | 3.1 tok/s |
| 19 Dec | First engine: experts in memory slots, each one read in parallel chunks (H762) | 11.0 |
| 20 Dec | The GPU predicts the next layer's experts (H781) | 15.9 |
| 20 Dec | Smaller waits between CPU and GPU, slots shared out by layer (H814) | 24.8 |
| 26 Dec | The same settings, measured again on a fresh SSD copy (H887) | 31.9 |
| 26 Dec | Lighter trunk, more slots, merged GPU jobs (H887) | **39.2**, 49.4 steady |

Reading a 16,384-token prompt with the full model:

| Date | What happened | Speed |
|---|---|---|
| 20 Dec | Stock kernels with my SSD streaming | 235 tok/s |
| 20 Dec | Int8 kernels added (H818) | 404 |
| 20 Dec | Less waiting between layers (H819) | 452 |
| 21 Dec | Direct SSD reads into GPU memory (H837) | 781 |
| 21 Dec | Fresh copy of the model file (H843) | **851** |

Other events:

- **19 Dec:** a GPU fault during a 128K test stopped all work until a restart (H751).
- **19 Dec:** the GPU was using the slow DDR5 memory. A boot setting fixed it (H764 to H767). See [memory setup](memory-setup.md).
- **24 Dec:** tests showed that using a loaded expert in place of a missing one beats leaving it out (H849).
- **26 Dec:** 36.4 tok/s with about 127,000 tokens already in the context (H886).
