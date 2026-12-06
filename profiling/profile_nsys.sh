#!/usr/bin/env bash
# Collect real reports after activating the CUDA Python environment.
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/generated
command -v nsys >/dev/null || { echo "nsys is required" >&2; exit 2; }
mkdir -p "$out"
nsys profile --trace=cuda,nvtx --sample=none --capture-range=cudaProfilerApi \
  --capture-range-end=stop --force-overwrite=true --output="$out/systems" \
  python -m benchmarks.bench_decode profile --batches 4 --lengths 4096 \
  --profile-metadata "$out/systems.json"
nsys export --type=sqlite --force-overwrite=true --output="$out/systems.sqlite" \
  "$out/systems.nsys-rep"
nsys stats --report cuda_gpu_kern_sum --format csv --output "$out/systems" \
  --force-overwrite=true "$out/systems.sqlite"
python -m benchmarks.report systems
