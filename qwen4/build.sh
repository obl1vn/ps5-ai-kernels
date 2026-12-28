#!/usr/bin/env bash
# Builds llama.cpp tag b12997 with the Qwen4 patch. Needs git, cmake, ninja, a C++ compiler, glslc and the Vulkan headers.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); . "$here/../config.sh"; D="$WORK/llama-qwen4"
[ ! -e "$D" ] || { echo "STOP: $D already exists"; exit 1; }
git clone -q --depth 1 -b b12997 https://github.com/ggml-org/llama.cpp.git "$D"
git -C "$D" apply "$here/qwen4.patch"
cmake -S "$D" -B "$D/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build "$D/build" --target llama-server
echo "ready: $D/build/bin"
