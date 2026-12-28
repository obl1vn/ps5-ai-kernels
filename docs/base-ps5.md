# Running the 95B engine on a base PS5

**Status:** not tested on a real base PS5. The settings below come from tests on my PS5 Pro while it was running with 36 CUs. If you try this, please open an issue with your result, good or bad.

## What is different

| | PS5 Pro | Base PS5 |
|---|---|---|
| Active CUs | 60 | 36 |
| Memory speed | 576 GB/s | 448 GB/s |
| Int8 matrix instructions | Yes | No |
| Memory | 16 GB, plus 2 GB for the system | 16 GB |

The writing engine uses ordinary shaders, so it does not need the int8 instructions or my patched driver. The smaller memory is the main problem. The normal setup uses about 13.6 GB of GPU memory, which is too much here. The `base` setup keeps 92 experts per layer in memory instead of 113 and used about 11.8 GB in my test.

## Steps

You need a base PS5 that already runs Linux, a working Vulkan driver (RADV), about 100 GB free on a fast M.2 SSD, and no desktop or game running.

1. Give the GPU enough memory. The video memory and the shared (GTT) memory together should come to at least 13 GB. How you set this depends on your Linux image.
2. Copy the settings file and edit the folders in it: `cp config.example.sh config.sh`
3. Put `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` in the model folder.
4. Build it, make the model file and start it:

```
moe-engine/build.sh server
moe-engine/make_model.sh base
moe-engine/serve.sh base
```

Then open `http://127.0.0.1:8080`. This uses speed mode with 8K of context. For more context, start it with `CTX=16384 moe-engine/serve.sh base`.

The script stops the server if free memory stays under 1.5 GB. If that happens, close other programs first. If it still happens, lower every number in the second column of `moe-engine/lists/slots_base.txt` by about 5, delete `slots_base.gguf` and run `make_model.sh base` again. Fewer experts in memory means more reading from the SSD and lower quality.

## What I measured at 36 CUs

On 24 December 2026 my PS5 Pro was running without its Pro GPU firmware. That gives 36 CUs and no int8 instructions, but it keeps the Pro's extra 2 GB of memory.

| Test | Experts per layer | Merged GPU jobs | Steady speed, tok/s | KL divergence | GPU memory |
|---|---|---|---|---|---|
| H856, texts 1 / 2 | 92 | No | 24.2 / 25.8 | 0.052 / 0.070 | 11.8 GB |
| H865, texts 1 / 2 / 3 | 113 | Yes | 26.4 / 29.6 / 26.8 | 0.047 / 0.065 / 0.048 | 13.6 GB |

Both used a miss budget of 0.45, the same as speed mode. The `base` setup is a mix of the two: 92 experts, with the merged jobs. I have not timed that exact mix. The logs are in `history/test-logs.tar.xz`. The SSD was slow at the time, at about 2.6 to 3.4 GB/s.

A real base PS5 has slower memory, so expect lower speeds than these.

## What does not work on a base PS5

- **The int8 kernels**, and the prompt speeds that come from them. Long prompts will be slow.
- **The Qwen4 setup in this repo.** It loads int8 shaders and uses my patched driver. For Qwen4 on a base PS5, use [ps5-linux-llm](https://github.com/ilukinov/ps5-linux-llm).

[AIEngineOnSmallUniMem](https://github.com/LaRazaDelSol/AIEngineOnSmallUniMem) was built and tuned on a base PS5. It runs a different large model there at 49 to 57 tok/s.
