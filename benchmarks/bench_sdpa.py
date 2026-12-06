"""Run the shared benchmark with the PyTorch SDPA Flash backend."""
from pathlib import Path

from .bench_decode import main

if __name__ == "__main__":
    raise SystemExit(main(default_backends=("sdpa_flash",),
                          default_out=Path("results/generated/sdpa")))
