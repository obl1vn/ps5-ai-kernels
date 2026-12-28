# History

Everything I built on the way, kept as a record. You do not need it to run anything.

| Archive | Contents |
|---|---|
| `engine-versions.tar.xz` | A patch for each of the 232 llama.cpp versions. `BASES.txt` says which commit each one applies to |
| `kernel-work.tar.xz` | The shaders, generators, test scripts and driver patches from every experiment |
| `test-logs.tar.xz` | All 1,126 result logs |

Unpack one with `tar -xf NAME.tar.xz`.

**Do not run the test scripts blindly.** They expect my folders, change fan settings, and some try undocumented GPU instructions that may hang the console.

In `BASES.txt`, `f65fab3` is my local copy of llama.cpp tag b12997.

I replaced my name, home folder and network addresses. In the logs, `OWNER` means me.
