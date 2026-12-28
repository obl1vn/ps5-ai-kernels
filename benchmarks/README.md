# Raw logs

These are the original test logs. I only shortened home folder paths to `~` and removed my name.

| File | Test |
|---|---|
| `p30` | Mistral 7B, 4,096-token prompt, 6,676 tok/s (row V44) |
| `aqc` | Perplexity of that version (row g36n) |
| `prod24` | An earlier version, 6,275 tok/s |
| `h843` | Mistral 5 Nano, 16,384-token prompt, 850.65 tok/s |
| `h847` | Int8 kernels on their own, re-test of 21 December |
| `int8_bench_2026-12-28` | The same kernels, run with the script in this repo |
| `h755`, `h860`, `h861` | Steps in the 95B engine |
| `h886` | 128K setup with the context nearly full |
| `h887` | The final speed and quality modes |
| `h675`, `h691`, `llv_*` | Qwen4 |

All 1,126 logs are in [history/test-logs.tar.xz](../history).

Words you will meet in them: `akld` is the average KL divergence from the full model (lower is better), `memav` is free memory in MiB, and `EXACT` means the output matched bit for bit.
