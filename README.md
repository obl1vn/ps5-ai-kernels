# PS5 AI Kernels

**A 95-billion-parameter AI model, sized for a data centre GPU, writing at 47 tokens per second on a games console.**

![Speed on one PS5 Pro. 95B model writing: 3.1 tok/s with stock llama.cpp, 46.6 with this repo. Mistral 7B reading a 4,096-token prompt: 1,024 tok/s stock, 6,676 with this repo.](docs/speed.svg)

The model file is 60 GB. The PS5 Pro's GPU can use 15. It should not fit, and it doesn't: most of the model stays on the SSD, and the engine pulls in the parts it needs while it is writing. The parts it streams are the original 4-bit weights, not a 2-bit squeeze.

The other half of this repo is a set of kernels for the PS5 Pro's int8 matrix instructions, which other RDNA 2 chips do not have. With them, a 4,096-token prompt that took 4 seconds now takes **0.6**.

As far as I know, these are the first language-model kernels for that hardware. If you know of earlier ones, open an issue and I will link them.

There are trade-offs, and I list them: [read this before quoting the numbers](#read-this-before-quoting-the-numbers). To try it yourself, start with [how to run it](docs/reproduce.md).

By **obl1vn**. Code is GPL-3.0.

## Results

Measured on one PS5 Pro: 60 CUs, Bazzite Linux, fans at 100% for most tests. Each number has a date and test ID in [docs/results.md](docs/results.md), and the raw logs are in [benchmarks/raw](benchmarks/raw).

### Reading a prompt

| Model | Stock kernels | Mine | Gain |
|---|---|---|---|
| Mistral 7B, 4,096 tokens | 1,024 tok/s (llama.cpp) | **6,676 tok/s** (my own test program) | 6.5x |
| Mistral 5 Nano cut down to fit in memory, 8,192 tokens | 463 tok/s | **1,584 tok/s** | 3.4x |
| Mistral 5 Nano 95B in full, streamed from SSD, 16,384 tokens | 235 tok/s (stock kernels, my streaming) | **850 tok/s** | 3.6x |

### Writing a reply

| Model | Stock llama.cpp | Mine |
|---|---|---|
| Mistral 5 Nano 95B, quality mode | 3.1 tok/s | **46.6 tok/s** steady, 37.4 with the slow start |
| Mistral 5 Nano 95B, speed mode | 3.1 tok/s | **49.4 tok/s** steady, 39.2 with the slow start |
| Qwen4-35B-A3B, 3-bit | not listed | about 144 tok/s, or about 210 on code with a draft model |

**Speed in long chats.** The 95B model slows down as the context fills up, but it stays usable even when it is nearly full:

| How full the context is | Speed |
|---|---|
| Start of a chat | about 53 tok/s |
| Average over one reply of 48,200 tokens | 46.7 tok/s |
| About 127,000 tokens already in it (128K setup) | 36.4 tok/s |

The first two are from my own use in quality mode. The last is a test with its own 128K settings, where it also answered 30 of 30 questions about that text. Speed also depends on what it is writing.

### The int8 kernels on their own

Best speed for each layer shape in Mistral 7B, 4 December:

| Gate and up | Down | Q, K and V | Attention output |
|---|---|---|---|
| **144.9 TOPS** | 138.1 | 138.1 | 115.3 |

## How it works, in short

- **Int8 kernels:** each GPU lane handles four sets of tokens and shares the same weights between them, so less time goes on loading weights. A patch to the Mesa driver lets each instruction do 12 multiply-adds instead of 8. [More](docs/int8-kernels.md)
- **95B engine:** the experts used most stay in memory. The engine guesses which ones the next layer needs and reads them from the SSD early. If a missing expert matters little, a loaded one takes its place. [More](docs/moe-engine.md)
- **Memory:** the Pro's extra 2 GB of DDR5 is slow. If the GPU lands in it, reads drop from about 538 GB/s to between 40 and 120. The guide shows how to keep it for the system only. [More](docs/memory-setup.md)

## Why the 95B model matters

Mistral 5 Nano has 95.2 billion parameters and uses 6.7 billion for each token. Mistral says it is small enough for a single data centre GPU, an H100 or H200. The model file is 60 GB. On my PS5 Pro, the GPU can use 15 GB.

**It scores far above Qwen4, the best model I run fully in memory.** These scores are from [Mistral's model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), run by Artificial Analysis on version 5.0.2 of its Intelligence Index:

| Model | Parameters, total / active | Intelligence Index |
|---|---|---|
| **Mistral 5 Nano** (max effort) | 95.2B / 6.7B | **35.6** |
| Qwen3.8-Flash-Next | 125B / 6B | 28.2 |
| Qwen4-35B-A3B (extra-high effort) | 35B / 3B | 24.7 |

The index has changed since then. On version 5.1.1, [Artificial Analysis](https://artificialanalysis.ai/models/mistral-5-0-nano) gives Mistral 5 Nano 34, against a median of 23 for open models of 40B to 150B. All of these scores are for the full model. My setup swaps some experts, so it may score lower, and I have not measured that yet.

**The experts are not squeezed below 4 bits.** The usual way to fit a big model on a small machine is to shrink it to 2 or 3 bits, which can cost quality. I kept the experts exactly as Mistral released them:

| Part | As released | In my engine |
|---|---|---|
| Experts, 45.7 GB | 4-bit (MXFP4) | **The same 4-bit weights, unchanged** |
| Everything else (the trunk) | 16-bit | Mostly 4 to 8 bits, about 5.6 on average |

So no part of the Mistral model is below 4 bits. The cost is that only 113 of the 512 experts in each layer fit in memory at once. The rest stay on the SSD, and the engine decides which to read and which to replace. Smaller experts would be faster, because more of them would fit. (Qwen4 in this repo is different: that one is a 3-bit model.)

Stock llama.cpp can also stream this model from the SSD, at 3.1 tok/s on the same console. Getting from there to 46.6 is what the engine is for.

## Read this before quoting the numbers

- **The 95B model is not running at full quality.** Its experts keep their original 4-bit weights, but only about 22% of them fit in memory. When a missing expert has a low weight, the engine uses a loaded one instead. In quality mode that is 24 to 28% of the picks, carrying 14 to 17% of the routing weight.
- **I have not run a standard benchmark on it yet.** I measured how far the output drifts from the full model: average KL divergence of 0.031, 0.054 and 0.036 on three texts. It got 12 of 12 short maths questions right. That is a small test.
- **6,676 tok/s comes from my own test program, not from llama.cpp.** It is GPU time for the whole model, with no word generation. Both sides start from the same Q4_0 model file; mine converts it to int8. Perplexity on one 4,096-token text was 6.275, against 6.262 for the same file in full 32-bit maths.
- **Kernel speed varies between tests.** The gate and up kernel reached 144.5 TOPS on 4 December, 108.6 on 21 December and 118.1 on 28 December. The Q, K, V and down kernels were back within 3% of their best on 28 December. I have not found the cause. The 6,676 figure is from 4 December and has not been repeated since.
- **Not every script has been run on a PS5.** The int8 speed test has. The driver build, the Mistral 7B run and the two engine setups are new scripts around code that ran on my PS5, and the patches match my source exactly.

## What is in here

| Folder | Contents |
|---|---|
| [int8-kernels](int8-kernels/) | The driver patch, the kernels, a speed test, and the full Mistral 7B run |
| [moe-engine](moe-engine/) | The 95B engine, as patches for llama.cpp, with settings and tools |
| [qwen4](qwen4/) | The Qwen4 engine, as a patch for llama.cpp, with its shaders and settings |
| [benchmarks](benchmarks/) | The main raw logs |
| [history](history/) | Everything else: 232 engine versions, 1,126 test logs and all the kernel experiments |
| [docs](docs/) | [Timeline](docs/timeline.md), [how the kernels work](docs/int8-kernels.md), [how the engine works](docs/moe-engine.md), [what failed](docs/what-failed.md), [base PS5](docs/base-ps5.md), [memory setup](docs/memory-setup.md), [all results](docs/results.md), [how to run it](docs/reproduce.md) |

## What you need

- A PS5 Pro that already runs Linux with its Pro GPU firmware loaded (60 active CUs). For a base PS5, see below
- On a PS5 Pro, the right [memory setup](docs/memory-setup.md), or the GPU may use slow memory
- For the int8 kernels: Mesa 26.2.6, with Borchev's Viola patch and the patch from this repo
- For the 95B model: about 100 GB free on a fast M.2 SSD

**Be careful.** Wrong GPU code can hang the console until you power it off, and these kernels draw a lot of power. My tests stop at 92 °C.

This repo does not include or explain a jailbreak. It contains no Sony code, firmware or keys, and no model weights.

## On a base PS5

The 95B engine should run on a base PS5 too. The int8 kernels will not, because that console does not have the instructions.

| Part | Base PS5 |
|---|---|
| 95B engine, writing and chat | **Should work.** It uses no int8 instructions |
| Int8 kernels, the 6,676 and 850 tok/s prompt results | Pro only |
| Qwen4 setup | Not as it is. It loads int8 shaders and my patched driver |

**I have not run it on a real base PS5.** The closest test I have is my Pro started without its Pro GPU firmware, which leaves 36 CUs, the same as a base PS5. The engine gave correct output there and wrote at 26.4 to 29.6 tok/s in speed mode. A base PS5 also has slower memory and less of it, so expect less than that.

It has less memory for experts, so there is a separate `base` setup that keeps 92 per layer instead of 113.

Full steps and the test numbers: [docs/base-ps5.md](docs/base-ps5.md). If you try it, please open an issue with your speed.

## What's next

These are plans, not promises. Nothing here has been measured yet.

**Image generation is the main one.** An image model works on thousands of tokens at once and repeats the same large matrix multiplications at every step. That is the same kind of work as reading a prompt, which is where the int8 kernels help most. Writing text one token at a time is mostly limited by memory speed, so it uses far less of the int8 hardware.

- [ ] **Image generation model:** port the int8 kernels to a diffusion transformer, then measure seconds per image and image quality against the stock version
- [ ] **Vision encoder:** run the image-reading part of a vision model on the int8 kernels, as a smaller first test
- [ ] **One engine:** join the fast prompt reader and the fast writer for Mistral 5 Nano, which are two separate builds today
- [ ] **Base PS5:** test the engine on a real one
- [ ] **Quality:** run a standard benchmark on the 95B model
- [ ] **Kernels:** find out why the gate and up kernel is slower than it was on 4 December, and repeat the full Mistral 7B run
- [ ] **Int8 video upscaler:** clean up my earlier work and release it in its own repo

If you want to help or have a model to suggest, open an issue.

## Credits

- **[Borchev](https://github.com/Borchev/mesa_viola_support)** published the PS5 Pro's int8 instructions and a Mesa patch for them. None of the int8 work here would exist without that.
- **[llama.cpp and ggml](https://github.com/ggml-org/llama.cpp)**: the engine is built on them.
- **[Mesa](https://www.mesa3d.org/)**, **[ps5-linux](https://github.com/ps5-linux)** and **[PS5 Bazzite Deck](https://github.com/VivaLaVent/ps5-bazzite-deck)**
- **Mistral AI** and the **Qwen** team for the models

Most of the code was written and tested by AI agents (Claude Code), following my plans and rules on my hardware.

## Related work

Streaming experts from an SSD on a PS5 is not a new idea. For a base PS5, look at these first:

- **[AIEngineOnSmallUniMem](https://github.com/LaRazaDelSol/AIEngineOnSmallUniMem)**: runs a 125B model at 49 to 57 tok/s on a base PS5, with experts at roughly 3 bits
- **[PS5LM](https://github.com/cobanov/PS5LM)**: llama.cpp as a PS5 app, with expert streaming
- **[ps5-linux-llm](https://github.com/ilukinov/ps5-linux-llm)**: Qwen4 on a base PS5

Not affiliated with Sony, AMD, Mistral AI or Alibaba.
