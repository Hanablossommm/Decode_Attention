"""Matched single-token attention benchmark and warm-then-capture workload."""
import argparse
import csv
import json
import math
import platform
import shutil
import statistics
import subprocess
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

BACKENDS = ("triton", "sdpa_flash", "vllm_flash2")
DECODE_VARIANTS = ("naive", "online", "flash")


def environment():
    info = {"platform": platform.platform(), "python": platform.python_version()}
    for package in ("torch", "triton", "vllm"):
        try:
            info[package] = version(package)
        except PackageNotFoundError:
            info[package] = None
    for tool in ("nvidia-smi", "nvcc", "nsys", "ncu"):
        executable = shutil.which(tool)
        if executable:
            args = ["-L"] if tool == "nvidia-smi" else ["--version"]
            run = subprocess.run([executable, *args], capture_output=True, text=True, timeout=15)
            info[tool] = (run.stdout + run.stderr).strip()
        else:
            info[tool] = None
    try:
        import torch

        info["cuda_build"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        if info["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            free, total = torch.cuda.mem_get_info()
            info.update(gpu=props.name, capability=list(torch.cuda.get_device_capability(0)),
                        free_bytes=free, total_bytes=total)
    except (ImportError, OSError) as exc:
        info["torch_import_error"] = str(exc)
        info["cuda_available"] = False
    return info


def logical_bytes(batch, length, heads, kv_heads, dim):
    # FP16/BF16 Q, K, V, O. Count each logical KV element once, including GQA.
    return 2 * batch * dim * (2 * heads + 2 * length * kv_heads)


def make_case(lengths, heads, kv_heads, dim, page, dtype, device="cuda", hnd=False):
    import torch

    batch = len(lengths)
    width = math.ceil(max(lengths) / page)
    pages = batch * width
    gen = torch.Generator(device=device).manual_seed(2026)
    shape = (pages, kv_heads, page, dim) if hnd else (pages, page, kv_heads, dim)
    key, value = (torch.randn(shape, generator=gen, device=device, dtype=dtype)
                  for _ in range(2))
    if hnd:
        key, value = (tensor.transpose(1, 2) for tensor in (key, value))
    query = torch.randn((batch, heads, dim), generator=gen, device=device, dtype=dtype)
    table = torch.randperm(pages, generator=gen, device=device).int().view(batch, width)
    lens = torch.tensor(lengths, dtype=torch.int32, device=device)
    return query, key, value, table, lens


def dense_cache(key, value, table, length):
    batch = table.shape[0]
    return tuple(tensor[table.long()].reshape(batch, -1, tensor.shape[2], tensor.shape[3])
                 [:, :length].transpose(1, 2).contiguous()
                 for tensor in (key, value))


def reference(case, max_length, scale):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention

    q, k, v, table, lens = case
    k, v = dense_cache(k, v, table, max_length)
    mask = torch.arange(max_length, device=q.device)[None, :] < lens[:, None]
    group = q.shape[1] // k.shape[1]
    k, v = (x.float().repeat_interleave(group, dim=1) for x in (k, v))
    with sdpa_kernel(SDPBackend.MATH):
        return scaled_dot_product_attention(q.float().unsqueeze(2), k, v,
                                            attn_mask=mask[:, None, None], scale=scale,
                                            is_causal=False).squeeze(2)


def workload(backend, case, length, scale):
    import torch

    q, k, v, table, lens = case
    if backend == "triton":
        from integration.custom_ops import attention_out

        out = torch.empty_like(q)

        def call():
            attention_out(q, k, v, table, lens, out, length, scale)
            return out

    elif backend in DECODE_VARIANTS:
        k_dense, v_dense = (tensor.transpose(1, 2) for tensor in dense_cache(k, v, table, length))
        if backend == "flash":
            from kernels.flash_decode import decode_into

            out = torch.empty_like(q)

            def call():
                decode_into(q, k_dense, v_dense, lens, out, length, scale)
                return out
        else:
            from kernels import naive_decode, online_softmax

            decode = naive_decode.decode if backend == "naive" else online_softmax.decode

            def call():
                return decode(q, k_dense, v_dense, lens, scale)

    elif backend == "sdpa_flash":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from torch.nn.functional import scaled_dot_product_attention

        k_dense, v_dense = dense_cache(k, v, table, length)
        q_dense = q.unsqueeze(2)

        def call():
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return scaled_dot_product_attention(
                    q_dense, k_dense, v_dense, scale=scale,
                    enable_gqa=q.shape[1] != k.shape[2], is_causal=False,
                ).squeeze(2)

    elif backend == "vllm_flash2":
        from integration.plugin import require_vllm_version

        require_vllm_version()
        from vllm.attention.utils.fa_utils import flash_attn_varlen_func

        cu_q = torch.arange(q.shape[0] + 1, dtype=torch.int32, device=q.device)
        out = torch.empty_like(q)

        def call():
            return flash_attn_varlen_func(
                q=q, k=k, v=v, out=out, cu_seqlens_q=cu_q, seqused_k=lens,
                max_seqlen_q=1, max_seqlen_k=length, softmax_scale=scale,
                causal=True, block_table=table, fa_version=2,
            )
    else:
        raise ValueError(f"Unknown backend: {backend}")

    return call


def timed(call, samples, replays, warmup):
    import torch

    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        # Keep all Python outputs alive for the duration of graph capture and replay.
        outputs = [call() for _ in range(replays)]
    graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(samples):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / len(outputs))
    return times


def profile(args):
    import torch
    from torch.cuda import profiler

    length = args.lengths[0]
    batch = args.batches[0]
    case = make_case([length] * batch, args.heads, args.kv_heads, args.dim, args.page,
                     getattr(torch, args.dtype))
    jobs = [workload(name, case, length, args.dim ** -0.5) for name in args.backends]
    for call in jobs:
        for _ in range(args.warmup):
            call()
    torch.cuda.synchronize()
    profiler.start()
    try:
        for name, call in zip(args.backends, jobs):
            with torch.cuda.nvtx.range("decode/" + name):
                for _ in range(args.profile_iters):
                    call()
                torch.cuda.synchronize()
    finally:
        profiler.stop()


def write_metadata(path, args, info, **payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"recorded_utc": datetime.now(timezone.utc).isoformat(),
                                "environment": info, "arguments": vars(args), **payload},
                               indent=2, default=str) + "\n", encoding="utf-8")


def benchmark(args, info):
    import torch

    rows = []
    failures = 0
    dtype = getattr(torch, args.dtype)
    for batch in args.batches:
        for length in args.lengths:
            case = make_case([length] * batch, args.heads, args.kv_heads,
                             args.dim, args.page, dtype)
            scale = args.dim ** -0.5
            q, k, v, table, lens = case
            expected = torch.cat([
                reference((q[i:i + 1], k, v, table[i:i + 1], lens[i:i + 1]), length, scale)
                for i in range(batch)
            ])
            del q, k, v, table, lens
            for name in args.backends:
                size = logical_bytes(batch, length, args.heads, args.kv_heads, args.dim)
                row = dict(backend=name, batch=batch, context=length, heads=args.heads,
                           kv_heads=args.kv_heads, dim=args.dim, page=args.page, dtype=args.dtype,
                           logical_bytes=size, peak_gbps=args.peak_gbps, status="ok")
                call = None
                try:
                    call = workload(name, case, length, scale)
                    got = call()
                    torch.testing.assert_close(got.float(), expected, atol=0.015, rtol=0.015)
                    del got
                    times = timed(call, args.samples, args.replays, args.warmup)
                    median = statistics.median(times)
                    p95 = sorted(times)[math.ceil(0.95 * len(times)) - 1]
                    if median <= 0:
                        raise RuntimeError("CUDA events returned an invalid elapsed time")
                    gbps = size / median / 1000
                    row.update(p50_us=median, p95_us=p95, effective_gbps=gbps,
                               effective_util_pct=100 * gbps / args.peak_gbps)
                except (RuntimeError, ImportError, OSError, AssertionError, PackageNotFoundError) as exc:
                    row.update(status="error", error=str(exc))
                    failures += 1
                finally:
                    del call
                rows.append(row)
                print(name, batch, length, row.get("p50_us", row.get("error")), flush=True)
            del case, expected
    args.out.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.out / "benchmark.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    write_metadata(args.out / "benchmark.json", args, info, rows=rows)
    return bool(failures)


def main(argv=None, *, default_backends=BACKENDS, default_out=Path("results/generated")):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("env", "benchmark", "profile"))
    parser.add_argument("--out", type=Path, default=default_out)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 2048, 4096, 8192])
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--dim", type=int, choices=(32, 64, 128), default=128)
    parser.add_argument("--page", type=int, choices=(16, 32, 64), default=16)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--backends", nargs="+", choices=BACKENDS + DECODE_VARIANTS,
                        default=default_backends)
    parser.add_argument("--peak-gbps", type=float, help="Board DRAM peak in decimal GB/s")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--replays", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--profile-iters", type=int, default=3)
    parser.add_argument("--profile-metadata", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "profile" and (len(args.batches) != 1 or len(args.lengths) != 1):
        parser.error("profile requires exactly one batch size and context length")
    if (min(*args.batches, *args.lengths, args.heads, args.kv_heads, args.samples,
            args.replays, args.warmup, args.profile_iters) <= 0 or args.heads % args.kv_heads
            or max(args.lengths) > 16384 or (args.peak_gbps is not None
            and (not math.isfinite(args.peak_gbps) or args.peak_gbps <= 0))):
        parser.error("invalid geometry, sample count, or DRAM peak")
    info = environment()
    if args.mode == "env" or not info["cuda_available"]:
        print(json.dumps(info, indent=2))
        if args.mode != "env":
            print("SKIPPED: CUDA is unavailable; no measurements written.")
            return 2
        return 0
    if args.mode == "profile":
        profile(args)
        if args.profile_metadata:
            write_metadata(args.profile_metadata, args, info)
        return 0
    if args.peak_gbps is None:
        parser.error("benchmark requires the board DRAM peak via --peak-gbps")
    return benchmark(args, info)


if __name__ == "__main__":
    raise SystemExit(main())
