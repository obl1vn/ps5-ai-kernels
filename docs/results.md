# Results

One PS5 Pro, 60 CUs unless noted. "Test" is the ID in my logs. A file name means the raw log is in [benchmarks/raw](../benchmarks/raw).

## Prompt reading

| Date | Test | What | Result |
|---|---|---|---|
| 21 Nov 2026 | b12343 | Stock llama.cpp, Mistral 7B Q4_0, 4,096 tokens | 1,024 tok/s |
| 21 Nov 2026 | b12343 | The same, 512 tokens | 1,222 tok/s |
| 26 Nov 2026 | H341, `prod24` | Mistral 7B int8, 4,096 tokens, median of 5 | 652.7 ms, 6,275 tok/s, peak 91 °C |
| 4 Dec 2026 | H373, `p30` | The same, final version, median of 7 (606.8 to 615.9 ms) | **613.5 ms, 6,676 tok/s**, peak 91.9 °C |
| Nov 2026 | v17 | Mistral 7B int8, 8,192 tokens | 1,840 ms, 4,452 tok/s, with cooling pauses included |
| 19 Dec 2026 | H741, H748 | Mistral 5 Nano cut to 16 experts per layer, 512 to 8,192 tokens | 449 to 494 stock, 1,212 to 1,584 mine |
| 20 Dec 2026 | H818 | Mistral 5 Nano in full, 16,384 tokens, stock kernels with my streaming | 235 tok/s |
| 21 Dec 2026 | H843, `h843` | The same with int8 kernels, mean of 3 (854, 832, 866) | 850.65 tok/s |

The stock Mistral 7B runs had Mesa's Viola pass turned off, because stock llama.cpp was faster that way (545 tok/s with it on). Both start from the same Q4_0 model file, and mine converts it to int8 first. My times are GPU time from a separate program.

## Int8 kernels alone

| Date | Test | Gate and up | QKV | Down | Attention output |
|---|---|---|---|---|---|
| 4 Dec 2026 | v44 | 144.5 to 144.9 best, 139.4 median of 9 | 138.1 | 138.1 | 115.3 |
| 21 Dec 2026 | H847, `h847` | 108.6 | 111.2 | 106.6 | 88.2 |
| 28 Dec 2026 | `int8_bench_2026-12-28` | 118.1 | 134.9 | 135.0 | 106.0 |

All in TOPS. The median GPU clock in the second test was 2061 MHz, and it reached 2350 at times.

## Writing, Mistral 5 Nano 95B

H887, 26 December 2026, GPU governor on "performance", two rounds in swapped order, three texts. Raw log: `h887`.

| Setting | Steady | Overall | KL divergence, texts 1 / 2 / 3 |
|---|---|---|---|
| Old settings (20 Dec) | 37.5 tok/s | 31.9 | 0.047 / 0.068 / 0.046 |
| Speed mode | 49.4 | 39.2 | 0.047 / 0.065 / 0.048 |
| Quality mode | 46.6 | 37.4 | 0.031 / 0.054 / 0.036 |

**Steady** leaves out the slow start of a reply. **Overall** includes it.

What each mode does per token:

| | Quality | Speed |
|---|---|---|
| Expert picks replaced by a loaded one, of 280 | 66 to 78 | 71 to 84 |
| Share of routing weight those carried | 14 to 17% | 16 to 19% |
| Experts read from SSD because they were too important to replace | 2.3 to 3.7 | 1.0 to 1.7 |
| Data read from SSD | 35 to 48 MB | 31 to 42 MB |
| Picks already in memory | 71 to 76% | 69 to 74% |

More results:

| Date | Test | What | Result |
|---|---|---|---|
| 19 Dec 2026 | H735 | Stock llama.cpp, same model | 3.1 tok/s |
| 24 Dec 2026 | H856, H865 | 36 CUs, Pro GPU firmware not loaded | 24.2 to 29.6 tok/s steady, see [base-ps5.md](base-ps5.md) |
| 26 Dec 2026 | H886, `h886` | 128K setup, about 127,000 tokens already in the context | 27.45 ms per token (36.4 tok/s), 30 of 30 questions right |
| 26 Dec 2026 | H887 | Every expert in memory, no SSD reads | 17.8 ms per token, 13.8 with merged jobs |
| 27 Dec 2026 | Real use | One long reply, quality mode | About 53 tok/s at the start, 46.7 average over 48,200 tokens. No raw log |

## Qwen4-35B-A3B

13 December 2026. Raw logs: `h675`, `h691`.

| Test | Without draft | With DFlash2 draft |
|---|---|---|
| Chat | about 144 tok/s | 134.5 to 137.8 |
| Code | about 144 | 209.5 to 210.9 |
| Maths | about 146 | 218.8 to 221.3 |
