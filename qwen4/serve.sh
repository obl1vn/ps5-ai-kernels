#!/usr/bin/env bash
# Starts Qwen4-35B-A3B on this machine only. usage: serve.sh plain MODEL.gguf [port]
#                                                    serve.sh draft MODEL.gguf DRAFT.gguf [port]
# Keep -ub at 8 or lower. A batch of 16 was running when the GPU hung on 11 December.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); . "$here/../config.sh"; m=${1:?plain or draft}; M=${2:?MODEL.gguf}; SH="$here/shaders/compiled"
. "$here/../int8-kernels/driver/env.sh"; . "$here/settings-$m.env.sh"
a=(-m "$M" -lm mmap -lzm on -ot per_layer_token_embd=CPU -ngl 999 -fit off -t 4 -np 1 -b 256 -ub 8 -bs --cache-ram 0 --ctx-checkpoints 0 --host 127.0.0.1)
case $m in
plain) a+=(-c 2048 --port "${3:-8080}");;
draft) a+=(-c 8192 --port "${4:-8080}" --spec-type draft-dflash2 -md "${3:?DRAFT.gguf}" -ngld 99 --spec-draft-n-max 5 --spec-draft-p-min 0);;
*) echo "plain or draft"; exit 1;; esac
exec "$WORK/llama-qwen4/build/bin/llama-server" "${a[@]}"
