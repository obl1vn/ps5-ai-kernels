# How the int8 kernels work

## The instructions

The PS5 Pro GPU ("Viola") has a group of matrix instructions that normal RDNA 2 chips do not have. Borchev documented them. I use three:

| Op | What it does | Peak I measured |
|---|---|---|
| `0x23`, `0x24` | int8 matrix times vector, two outputs per lane | 285.4 TOPS |
| `0x42` | fp16 multiply-add, four per lane | 71.8 TFLOPS |

For comparison, normal packed fp16 reached 36.1 TFLOPS.

Two details shape everything else:

1. **Weights must be the same for the whole wave.** They come from scalar registers. Activations can differ per lane. That suits prompt reading, where many tokens use the same weights: one token per lane.
2. **The full 16 multiply-adds need one weight word baked into the instruction.** With all weights loaded from memory, you get 12. The production kernels use the 12 form. Its limit on this chip is about 208 TOPS.

## Rules that came out of testing

- Use at least 8 separate running totals per wave. One long chain leaves the unit waiting.
- Run at least 4 waves per SIMD. One wave alone reaches about a third of the rate.
- Every other instruction takes a slot from the matrix unit, so unroll loops a lot.
- Load a weight once and use it for several sets of tokens. This was the biggest single lever.
- Watch the chain length. The total is kept in fp16 and rounds toward zero, so long chains lose accuracy. The final kernels use 66 terms and a small correction factor.
- Keep the code small. One shader that outgrew the instruction cache took about 40% longer.
- Do not use subgroup operations in these shaders. With them, the Mesa pass stops using the matrix instructions.

## Speed by layer shape

Mistral 7B shapes, each tested on its own:

| Layer | 25 Nov | 4 Dec | 21 Dec | 28 Dec |
|---|---|---|---|---|
| Gate and up | about 114 TOPS | 144.5 to 144.9 best, 139.4 median of 9 | 108.6 | 118.1 |
| Down | about 110 | 138.1 | 106.6 | 135.0 |
| Q, K and V | about 104 | 138.1 | 111.2 | 134.9 |
| Attention output | about 88 | 115.3 | 88.2 | 106.0 |

The system was newer for the last two tests, and less memory was set aside as video memory (2 GB instead of 6). Two of the kernels still came within 3% of their best on 28 December, so the memory setting is not the whole reason. On 21 December the median clock was 2061 MHz. I did not record it on 28 December.

You can run this test yourself: see [int8-kernels/bench](../int8-kernels/bench).

## What made it faster

- Four sets of tokens per lane, so each loaded weight does more work
- Walking the work in a z-shaped order, which reuses the cache better
- Padding the weight rows of the "down" layer, which stopped cache clashes: 126.5 to 138.1 TOPS
- Joining small steps, such as the residual add and the next norm

## Accuracy

| Mistral 7B | Perplexity |
|---|---|
| The Q4_0 model file in 32-bit maths | 6.262 |
| The same file in stock llama.cpp | 6.265 |
| The same file converted to int8, the version that ran at 6,676 tok/s | 6.275 |

This is one 4,096-token text, so small differences mean little.

## Mistral 5 Nano

This model needed three groups of kernels:

1. **Trunk.** Each block of 256 values goes through a Hadamard transform before it is rounded to int8. That spreads out large values and keeps the error low.
2. **Experts.** They are stored as MXFP4, which converts to int8 exactly. Tokens are sorted by expert first, so each expert runs once on all of its tokens.
3. **Hyper-connections.** These small mixing steps use exact 32-bit maths, with the same output as stock.

On a version cut to 16 experts per layer, which fits in memory:

| Prompt / batch | Stock | Mine | Gain |
|---|---|---|---|
| 512 / 512 | 464 tok/s | 1,212 | 2.6x |
| 2,048 / 2,048 | 494 | 1,500 | 3.0x |
| 8,192 / 2,048 | 463 | 1,584 | 3.4x |

Perplexity rose by 0.16%, from 172.95 to 173.22. Both are high because the cut-down model is only good for speed tests.

With the full model streaming from a fresh SSD copy, a 16,384-token prompt took 19.26 s, or 850.65 tok/s. An older copy of the same file gave 792.88.
