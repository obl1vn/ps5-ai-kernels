#!/usr/bin/env bash
# Makes the slot file the engine loads. usage: make_model.sh 16k | 128k | base
# Run "build.sh decode" (or server) first. The original model file is only read.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); . "$here/../config.sh"; T="$here/tools"; L="$here/lists/slots_${1:?16k, 128k or base}.txt"
[ -s "$L" ] || { echo "no list for $1"; exit 1; }
QB=$(ls "$WORK"/llama-*/build/bin/llama-quantize | head -1); cd "$MODEL_DIR"
if [ ! -s trunk.gguf ]; then
  python3 "$T/first16.py" "$MODEL" first16.json
  [ -s small.gguf ] || python3 "$T/prune_m5_v1.py" prune "$MODEL" first16.json small.gguf
  KEEP=(--allow-requantize --pure --tensor-type '_exps=mxfp4' --tensor-type 'hc_=f32' --tensor-type 'indexer\.proj=f32' --tensor-type 'ffn_gate_inp=f32' --tensor-type 'exp_probs_b=f32')
  [ -s small_q8.gguf ] || "$QB" "${KEEP[@]}" small.gguf small_q8.gguf Q8_0 8
  mapfile -t MIX < <(python3 "$T/tq_v2.py" args lm=q5_K,dffn=q6_K,shx=q6_K,gqkv=q4_K,att=q6_K,te=q4_K small_q8.gguf)
  "$QB" "${KEEP[@]}" "${MIX[@]}" small.gguf trunk.part.gguf Q8_0 8; mv trunk.part.gguf trunk.gguf
fi
O="slots_$1.gguf"; [ ! -e "$O" ] || { echo "STOP: $O already exists"; exit 1; }
python3 "$T/mkslot_v3.py" mk trunk.gguf "$MODEL" 92 "$L" "$O.part"
python3 "$T/mkslot_v3.py" verify "$O.part" trunk.gguf "$MODEL" 92 "$L" | grep "^VERIFY2 OK"
mv "$O.part" "$O"; echo "ready: $MODEL_DIR/$O"
