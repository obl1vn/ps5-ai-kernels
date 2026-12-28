#!/usr/bin/env bash
# Builds llama.cpp with one of the patches. usage: build.sh decode | server | server128k | prefill
# Needs: git, cmake, ninja, a C++ compiler, glslc and the Vulkan headers.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); . "$here/../config.sh"; k=${1:?decode, server, server128k or prefill}
[ -s "$here/patches/$k.patch" ] || { echo "no such patch: $k"; exit 1; }
D="$WORK/llama-$k"; [ ! -e "$D" ] || { echo "STOP: $D already exists"; exit 1; }
mkdir -p "$D"; git -C "$D" init -q
git -C "$D" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp.git 28c8a81a98cf68ddd47af5d12aa1aacdd1ca6d34
git -C "$D" checkout -q FETCH_HEAD
git -C "$D" apply "$here/patches/$k.patch"
cmake -S "$D" -B "$D/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build "$D/build" --target llama-server llama-bench llama-quantize
echo "ready: $D/build/bin"
