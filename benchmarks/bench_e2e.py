"""Compare vLLM engine latency and throughput in fresh processes."""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from integration.plugin import require_vllm_version

BACKENDS = ("CUSTOM", "FLASH_ATTN")
PROMPTS = ("The capital of France is", "The first three prime numbers are")


def run_backend(args):
    require_vllm_version()
    import torch
    from vllm import LLM, SamplingParams

    if not torch.cuda.is_available():
        raise RuntimeError("vLLM E2E benchmark requires CUDA")
    engine = LLM(model=args.model, dtype="float16", enforce_eager=True, max_model_len=512,
                 block_size=16, max_num_seqs=len(PROMPTS), max_num_batched_tokens=512,
                 enable_prefix_caching=False, disable_cascade_attn=True,
                 kv_cache_memory_bytes=128 * 1024**2)
    sampling = SamplingParams(temperature=0, max_tokens=args.tokens, ignore_eos=True)

    def generate():
        requests = engine.generate(list(PROMPTS), sampling, use_tqdm=False)
        tokens = [list(request.outputs[0].token_ids) for request in requests]
        if len(tokens) != len(PROMPTS) or any(len(out) != args.tokens for out in tokens):
            raise RuntimeError("Unexpected number of generated tokens")
        return tokens

    expected = generate()
    times = []
    for _ in range(args.samples):
        start = time.perf_counter()
        tokens = generate()
        times.append(time.perf_counter() - start)
        if tokens != expected:
            raise RuntimeError("Greedy output changed between samples")
    for tokens in expected:
        print("TOKENS", tokens, flush=True)

    return {
        "backend": args.backend,
        "model": args.model,
        "gpu": torch.cuda.get_device_name(0),
        "batch": len(PROMPTS),
        "tokens_per_request": args.tokens,
        "latency_samples_ms": [duration * 1000 for duration in times],
        "p50_batch_ms": statistics.median(times) * 1000,
        "p95_batch_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1] * 1000,
        "output_tokens_per_second": len(times) * len(PROMPTS) * args.tokens / sum(times),
        "token_ids": expected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--backend", choices=("both", *BACKENDS),
                        default=os.getenv("VLLM_ATTENTION_BACKEND", "both"))
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("results/generated/e2e"))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.samples <= 0 or not 2 <= args.tokens <= 128:
        parser.error("expected positive samples and 2–128 generated tokens")
    if args.backend not in ("both", *BACKENDS):
        parser.error("expected backend both, CUSTOM, or FLASH_ATTN")
    if args.worker:
        result = run_backend(args)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"{args.backend}.json").write_text(json.dumps(result, indent=2) + "\n")
        return 0

    require_vllm_version()
    backends = BACKENDS if args.backend == "both" else (args.backend,)
    results = []
    for backend in backends:
        env = {**os.environ, "VLLM_ATTENTION_BACKEND": backend}
        if backend == "CUSTOM" and "VLLM_PLUGINS" in env:
            plugins = [name for name in env["VLLM_PLUGINS"].split(",") if name]
            env["VLLM_PLUGINS"] = ",".join(dict.fromkeys([*plugins, "paged_decode"]))
        subprocess.run(
            [sys.executable, "-m", "benchmarks.bench_e2e", "--worker", "--backend", backend,
             "--model", args.model, "--samples", str(args.samples), "--tokens", str(args.tokens),
             "--out", str(args.out)],
            env=env, check=True,
        )
        results.append(json.loads((args.out / f"{backend}.json").read_text()))

    tokens_match = len(results) == 2 and results[0]["token_ids"] == results[1]["token_ids"]
    if len(results) == 2:
        (args.out / "comparison.json").write_text(
            json.dumps({"tokens_match": tokens_match, "backends": results}, indent=2) + "\n"
        )
    for row in results:
        print(f'{row["backend"]}: p50={row["p50_batch_ms"]:.2f} ms, '
              f'p95={row["p95_batch_ms"]:.2f} ms, '
              f'{row["output_tokens_per_second"]:.2f} output tokens/s')
    if len(results) == 2 and not tokens_match:
        raise RuntimeError("CUSTOM and FLASH_ATTN generated different greedy tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
