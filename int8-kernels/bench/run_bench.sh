#!/usr/bin/env bash
# Speed test for the four int8 matrix kernels. Prints trillions of operations per second (TOPS).
# Set the fans high first. The test stops itself at 90 C.
# If your compilers live in a distrobox: run it there once with BUILD_ONLY=1, then run it again outside.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); top="$here/../.."; . "$top/config.sh"; . "$here/../driver/env.sh"
O="$WORK/int8-bench"; mkdir -p "$O/spv"; export MESA_SHADER_CACHE_DIR="$O/cache"; ROUNDS=${ROUNDS:-3}; REPS=${REPS:-13}
[ -s "$VK_ICD_FILENAMES" ] || { echo "STOP: driver not built: $VK_ICD_FILENAMES"; exit 1; }
if command -v gcc >/dev/null && command -v glslangValidator >/dev/null; then
gcc -O2 -o "$O/runner" "$here/runner.c" -lvulkan
for s in qkv gate_up down attn_out; do glslangValidator --target-env vulkan1.3 -V "$here/../mistral7b-kernels/$s.comp" -o "$O/spv/$s.spv" > "$O/$s.txt" || { cat "$O/$s.txt"; exit 1; }; done
python3 "$here/make_plans.py" "$O/spv" "$O"
elif [ ! -x "$O/runner" ] || [ ! -s "$O/tests.txt" ]; then echo "STOP: gcc and glslangValidator are needed"; exit 1; fi
[ -z "${BUILD_ONLY:-}" ] || { echo "BUILD OK"; exit 0; }
sensor=$(for h in /sys/class/hwmon/hwmon*; do [ "$(cat "$h/name")" = amdgpu ] && ls "$h"/temp1_input; done 2>/dev/null | head -1 || true)
[ -n "$sensor" ] || [ -n "${BENCH_ALLOW_CPU:-}" ] || { echo "STOP: no GPU temperature sensor found"; exit 1; }
hot() { [ -n "$sensor" ] && [ "$(cat "$sensor")" -ge 90000 ]; }
for r in $(seq "$ROUNDS"); do while read -r name jobs gops; do
  while [ -n "$sensor" ] && [ "$(cat "$sensor")" -ge 60000 ]; do sleep 1; done
  timeout 300 "$O/runner" "$O/$name.plan" "$REPS" > "$O/$name.$r.log" 2>&1 & p=$!
  while kill -0 $p 2>/dev/null; do if hot; then kill $p; echo "STOP: 90 C reached"; exit 1; fi; sleep 0.05; done
  wait $p || { echo "FAILED: $name"; tail -3 "$O/$name.$r.log"; exit 1; }
done < "$O/tests.txt"; done
python3 - "$O" "$ROUNDS" <<'P'
import re, statistics, sys
o, n = sys.argv[1], int(sys.argv[2])
print(open(f"{o}/qkv.1.log").readline().strip())
for l in open(o + "/tests.txt"):
    name, jobs, g = l.split()
    v = [float(re.search(r"median ([0-9.]+) ms", open(f"{o}/{name}.{r}.log").read()).group(1)) / int(jobs) for r in range(1, n + 1)]
    m = statistics.median(v); print(f"{name:9s} {m:8.3f} ms  {float(g) / m:7.1f} TOPS")
P
