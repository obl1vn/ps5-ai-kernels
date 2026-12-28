# Qwen4-35B-A3B

A 3-bit version of this model fits in memory, so nothing streams from the SSD.

1. Build the driver: `int8-kernels/driver/build_driver.sh`
2. Build the engine: `qwen4/build.sh`
3. Start it: `qwen4/serve.sh plain MODEL.gguf`, or `qwen4/serve.sh draft MODEL.gguf DRAFT.gguf`

I used the file `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, and a DFlash2 draft model that I shrank to Q4_K_M.

| File | Contents |
|---|---|
| `qwen4.patch` | Changes to llama.cpp tag b12997: merged GPU jobs, replayed command buffers and faster 3-bit kernels |
| `settings-*.env.sh` | The exact settings from my final runs |
| `shaders/compiled` | The compiled shaders from my final runs |
| `shaders/source` | Their source |

Three compiled files come out of the llama.cpp build itself: `q5s.spv` and the two `u_iq3_s.spv` files. Their source is in the patch.

- **Keep `-ub` at 8 or lower.** A batch of 16 was running when the GPU hung on 11 December.
- The first replies are slow while the driver compiles the shaders.
- `serve.sh` is new and has not been run on a PS5 yet.
