#!/usr/bin/env bash
# Starts llama-server on this machine only. usage: serve.sh quality | speed | 128k | base [port]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); . "$here/../config.sh"; m=${1:?quality, speed, 128k or base}; port=${2:-8080}
. "$here/env/common.env.sh"
case $m in
quality|speed) . "$here/env/$m.env.sh"; . "$here/env/server.env.sh"; b=server; l=16k; c=${CTX:-16384};;
128k) . "$here/env/quality.env.sh"; . "$here/env/server128k.env.sh"; b=server128k; l=128k; c=131072;;
base) . "$here/env/speed.env.sh"; . "$here/env/server.env.sh"; b=server; l=base; c=${CTX:-8192};;   # base PS5: fewer experts in memory
*) echo "quality, speed, 128k or base"; exit 1;; esac
export GGML_VIOLA_ENG_SL="$here/lists/slots_$l.txt"; S="$MODEL_DIR/slots_$l.gguf"
export GGML_VIOLA_ENG_RES="$here/lists/start_experts.txt"   # which experts to load first
[ -s "$S" ] || { echo "STOP: run make_model.sh $l first"; exit 1; }
"$WORK/llama-$b/build/bin/llama-server" -m "$S" -c "$c" -b 128 -ub 128 -t 4 -tb 4 -lm dio -np 1 -ngl 99 -nr \
  -fit off --no-warmup -ctxcp 0 -cram 0 --host 127.0.0.1 --port "$port" & p=$!
trap 'kill $p 2>/dev/null; wait $p' INT TERM
low=0; while kill -0 $p 2>/dev/null; do   # stop before the machine runs out of memory
  a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); [ "$a" -lt 1500 ] && low=$((low+1)) || low=0
  [ $low -lt 3 ] || { echo "STOP: only $a MiB of memory left"; kill -9 $p; exit 1; }; sleep 1 || true; done
