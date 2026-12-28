# 95B engine

Patches for llama.cpp commit `28c8a81a` (18 December 2026).

| Patch | Use |
|---|---|
| `decode.patch` | The build I timed for writing speed |
| `server.patch` | The same engine for `llama-server`, up to 48K context |
| `server128k.patch` | For 128K context |
| `prefill.patch` | Fast prompt reading with the full model. Benchmark only |

Each patch holds all of its changes, so apply only one.

| Folder or script | Contents |
|---|---|
| `build.sh` | Downloads llama.cpp, applies one patch and builds it |
| `make_model.sh` | Makes the lighter trunk and the slot file from the original model |
| `serve.sh` | Starts the server on this machine only |
| `env/` | The exact settings, one file per mode |
| `lists/` | How many experts each layer keeps in memory |
| `tools/` | The Python and C tools the scripts use |

For a base PS5, use `make_model.sh base` and `serve.sh base`. See [docs/base-ps5.md](../docs/base-ps5.md).

How it works: [docs/moe-engine.md](../docs/moe-engine.md). The main code is in `src/llama-viola-eng.h` inside each patch.
