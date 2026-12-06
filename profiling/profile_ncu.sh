#!/usr/bin/env bash
# Collect real reports after activating the CUDA Python environment.
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/generated
command -v ncu >/dev/null || { echo "ncu is required" >&2; exit 2; }
mkdir -p "$out"
metrics=dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active
ncu --profile-from-start off --kernel-name-base function \
  --kernel-name 'regex:_decode_(split|merge)' \
  --launch-count 2 --metrics "$metrics" --force-overwrite --export "$out/compute" \
  python -m benchmarks.bench_decode profile --batches 4 --lengths 4096 \
  --backends triton --profile-iters 1 --profile-metadata "$out/compute.json"
LC_ALL=C ncu --import "$out/compute.ncu-rep" --page raw --csv --print-units base > "$out/compute.csv"
python -m benchmarks.report compute
