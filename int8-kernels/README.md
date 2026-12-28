# Int8 kernels

| Folder | Contents |
|---|---|
| `driver/` | A patch for Mesa's shader compiler, on top of Borchev's, plus a build script and the settings |
| `bench/` | A speed test for the four matrix kernels. It needs no model |
| `mistral7b-record/` | The full Mistral 7B run at 6,676 tok/s: kernels, run plan, weight converter and script |
| `mistral7b-kernels/` | The final version of each kernel, used by the speed test |
| `mistral5-prefill/` | The kernels that read prompts for Mistral 5 Nano, with a build script |
| `generators/` | The scripts that produced the Mistral 7B matrix kernels, one change at a time. For reading |

How they work: [docs/int8-kernels.md](../docs/int8-kernels.md).

The kernels are plain GLSL with standard dot-product calls. The patched driver turns those calls into the PS5 Pro's matrix instructions. Without the patch they still run, but much slower.

The driver patch is the exact version behind the 6,676 tok/s run and the Mistral 5 Nano results.
