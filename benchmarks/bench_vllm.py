"""Run the shared benchmark with vLLM paged FlashAttention 2."""
from pathlib import Path

from .bench_decode import main

if __name__ == "__main__":
    raise SystemExit(main(default_backends=("vllm_flash2",),
                          default_out=Path("results/generated/vllm")))
