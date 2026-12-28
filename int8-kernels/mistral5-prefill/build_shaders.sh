#!/usr/bin/env bash
# Compiles the prompt-reading shaders. usage: build_shaders.sh OUT_DIR   (needs glslc and glslangValidator)
set -euo pipefail; here=$(cd "$(dirname "$0")" && pwd); O=${1:?OUT_DIR}; mkdir -p "$O/trunk" "$O/experts"; cd "$here"
g() { glslc -fshader-stage=compute --target-env=vulkan1.2 -O "$@"; }; v() { glslangValidator --target-env vulkan1.3 -V "$1" -o "$2" > /dev/null; }
g -DM1O=2 -DHO=0 -DHR=2 -DHACC=0 hcmm.comp -o "$O/hcmm.spv"
g -DRSIGN=0 vq.comp -o "$O/trunk/vq.spv"; g -DRSIGN=0 vw2.comp -o "$O/trunk/vw2.spv"
for k in 768 1536 3072 4096 12288; do v gemm_k$k.comp "$O/trunk/gemm_k$k.spv"; done
for s in xroute xtile idmark; do g $s.comp -o "$O/experts/$s.spv"; done
for s in vqid2 vwmx2; do g -DROT=0 $s.comp -o "$O/experts/$s.spv"; done
for k in 768 4096; do v gemm_kid2_$k.comp "$O/experts/gemm_kid2_$k.spv"; v gemm_kis_$k.comp "$O/experts/gemm_kis_$k.spv"; done
echo "shaders ready: $O"
