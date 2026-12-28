# How to run this

**Status:** the patches and settings match the ones on my PS5. The int8 speed test in step 3 has been run there. The other scripts were written for this repo and have not been run on a console yet. If a step fails, please open an issue.

## 1. Check the console

```
journalctl -k -b | grep -iE "using Viola firmware|active_cu_number"
```

On a PS5 Pro you need `active_cu_number 60`. With 36, the Pro GPU firmware is not loaded and the speeds will not match. On a base PS5, 36 is normal: follow [base-ps5.md](base-ps5.md) instead.

On a PS5 Pro, also check that the GPU is not using the slow DDR5: [memory-setup.md](memory-setup.md). This made Qwen4 three times slower for me.

## 2. Settings file

```
cp config.example.sh config.sh
```

Edit the folders in it. Every script reads this file.

## 3. Test the int8 kernels

You do not need a model for this.

```
int8-kernels/driver/build_driver.sh
int8-kernels/bench/run_bench.sh
```

The first command builds a separate Mesa driver and leaves your system driver alone. The second prints TOPS for each of the four kernels. Turn the fans up first. If your compilers live in a distrobox, run it there with `BUILD_ONLY=1`, then run it again outside.

## 4. Run the 95B model

Put `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (60 GB) in the folder from step 2. You need about 40 GB more for the files made here.

```
moe-engine/build.sh server
moe-engine/make_model.sh 16k
moe-engine/serve.sh quality
```

Then open `http://127.0.0.1:8080`. Use `speed` in place of `quality` for the faster mode.

For 128K context: `build.sh server128k`, then `make_model.sh 128k`, then `serve.sh 128k`.

The first request at each batch size is slow. Send a few short prompts before you time anything.

## 5. Prompt reading with the full model

```
moe-engine/build.sh prefill
int8-kernels/mistral5-prefill/build_shaders.sh ~/ps5-ai-build/spv
. ./config.sh; . int8-kernels/driver/env.sh; export SPV=~/ps5-ai-build/spv; . moe-engine/env/prefill.env.sh
$WORK/llama-prefill/build/bin/llama-bench -m "$MODEL" -lm mmap -t 8 -ngl 99 -ncmoe 41 -p 16384 -b 16384 -ub 4096 -n 0 -r 1 --no-warmup
```

This is a benchmark only. The fast prompt reader and the fast writer are still two separate builds.

## 6. For fair timing

- If the model file is more than a few hours old, copy it first. `moe-engine/tools/copy_v1.c` makes a fresh copy and checks it.
- Set the GPU governor to `performance`: `echo performance | sudo tee /sys/class/devfreq/ps5-gpufreq/governor`. Set it back to `simple_ondemand` afterwards.
- Run each setting at least twice, in swapped order.
- Stop at 92 °C.

When you report numbers, include the kernel version, Mesa version, active CUs, SSD model and read speed.

## 7. Mistral 7B and Qwen4

- The 6,676 tok/s run: [int8-kernels/mistral7b-record](../int8-kernels/mistral7b-record).
- Qwen4: [qwen4](../qwen4).

## What to expect

The models are not in this repo. You need to download them yourself.

My accuracy texts are not here either, because they were my own notes and chats. You can repeat the speed tests, but you need your own text for perplexity and KL divergence.
