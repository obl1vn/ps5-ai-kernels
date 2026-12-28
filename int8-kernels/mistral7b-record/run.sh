#!/usr/bin/env bash
# Runs the 4,096-token Mistral 7B prompt and prints tokens per second.
# usage: run.sh MODEL.gguf [TOKENS.bin]     MODEL = the public Mistral-7B-Instruct-v0.3 Q4_0 GGUF
# TOKENS.bin = 4,096 token ids as 32-bit numbers. Without it, random ids are used, which take the same time.
# Set the fans high first. The run stops itself at 92 C.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); . "$here/../../config.sh"; . "$here/../driver/env.sh"
M=${1:?MODEL.gguf}; D="$WORK/mistral7b"; P="$D/spv"; mkdir -p "$P"; ROUNDS=${ROUNDS:-5}
[ -s "$VK_ICD_FILENAMES" ] || { echo "STOP: driver not built"; exit 1; }
[ -s "$D/ready" ] || { python3 "$here/make_weights.py" "$M" "$D" && echo ok > "$D/ready"; }
gcc -O2 -o "$D/runner" "$here/../bench/runner.c" -lvulkan
for f in "$here"/shaders/*.comp; do n=$(basename "$f" .comp); glslangValidator --target-env vulkan1.3 -V "$f" -o "$P/$n.spv" > "$D/$n.txt" || { cat "$D/$n.txt"; exit 1; }; done
python3 - "$D/tokens.bin" "${2:-}" <<'T'
import array, random, sys
a = array.array("I")
if sys.argv[2]: a.frombytes(open(sys.argv[2], "rb").read()[:16384])
else: r = random.Random(5); a.extend(r.randrange(1000, 32768) for _ in range(4096))
assert len(a) == 4096, "need 4,096 tokens"
a.extend([0] * 32); open(sys.argv[1], "wb").write(a.tobytes())
T
sed -e "s#@DATA@#$D#g" -e "s#@SPV@#$P#g" "$here/plan.txt" > "$D/run.plan"
sensor=$(for h in /sys/class/hwmon/hwmon*; do [ "$(cat "$h/name")" = amdgpu ] && ls "$h"/temp1_input; done 2>/dev/null | head -1 || true)
[ -n "$sensor" ] || { echo "STOP: no GPU temperature sensor found"; exit 1; }
for r in $(seq "$ROUNDS"); do
  while [ "$(cat "$sensor")" -ge 60000 ]; do sleep 1; done
  timeout 600 "$D/runner" "$D/run.plan" 1 > "$D/run.$r.log" 2>&1 & p=$!
  while kill -0 $p 2>/dev/null; do [ "$(cat "$sensor")" -lt 92000 ] || { kill $p; echo "STOP: 92 C reached"; exit 1; }; sleep 0.05; done
  wait $p || { echo FAILED; tail -3 "$D/run.$r.log"; exit 1; }
done
python3 - "$D" "$ROUNDS" <<'T'
import array, re, statistics, sys
d, n = sys.argv[1], int(sys.argv[2])
v = [float(re.search(r"median ([0-9.]+) ms", open(f"{d}/run.{r}.log").read()).group(1)) for r in range(1, n + 1)]
l = array.array("f"); l.frombytes(open(d + "/logits.bin", "rb").read()); m = statistics.median(v)
print("rounds (ms):", *("%.1f" % x for x in v)); print("median %.1f ms = %.0f tok/s" % (m, 4096000 / m))
print("most likely next token id:", max(range(len(l)), key=lambda i: l[i]))
T
