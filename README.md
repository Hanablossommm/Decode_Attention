# Decode Attention · 阶段一

单 GPU、单请求单查询 token 的 decoder attention。Triton 直接读取 paged KV cache，支持 FP16/BF16、MHA/GQA/MQA、不同序列长度、任意页顺序，以及 NHD/HND 的 KV 布局。目标配置是 RTX 3060 6 GB，优先使用 FP16。

## 本次验证结果

当前主机为 Apple M5（macOS ARM64）。已在临时 CPU PyTorch 环境验证 naive 和 online softmax 的数值、结果解析和包安装。GPU 正确性、vLLM dispatch、benchmark 和 Nsight 实测均待在 NVIDIA 环境执行。[结果状态](results/STATUS.md) · [本机检查记录](results/host-check.txt)

## 环境与运行

在 Linux x86-64 的 NVIDIA 主机打开本目录。使用与 vLLM 0.11.2 CUDA wheel 兼容的 NVIDIA 驱动，并单独安装 Nsight Systems 和 Nsight Compute。vLLM 0.11.2 的 CUDA 依赖指定 PyTorch 2.9.0。安装前可核对 [vLLM 0.11.2 的 GPU 安装文档](https://docs.vllm.ai/en/v0.11.2/getting_started/installation/gpu/) 和 [该版本的 CUDA 依赖](https://github.com/vllm-project/vllm/blob/v0.11.2/requirements/cuda.txt)。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pip install .
python -m pip check
export CUDA_VISIBLE_DEVICES=0

mkdir -p results/generated
python -m benchmarks.bench_decode env | tee results/generated/environment.json
python -m unittest discover -s tests -v
```

测试覆盖单 split、跨页、跨 split、空行、不同 KV 长度、非连续 block table、FP16/BF16、不同 head 分组、16K 上限，以及 SDPA 和 vLLM 基线。vLLM 专项测试检查实际 CUDA 平台的 backend 选择、写入新 token 的 KV、custom op 调用、输出复用和 profiling 回退。PyTorch 侧使用 `opcheck` 和 `torch.compile(fullgraph=True)` 验证可变输出 schema。没有依赖的主机也可在本目录直接运行 unittest，CUDA 测试会标记为跳过。

### Benchmark

从实际显卡或笔记本规格取得显存峰值带宽。若规格只给有效速率和位宽，用 `Gb/s 每 pin × 位宽 bit ÷ 8` 得出十进制 GB/s。下例中的 336 只是命令示例，运行时换成实际板卡值。

```bash
PEAK_GBPS=336
# 先跑最小用例，再跑默认矩阵
python -m benchmarks.bench_decode benchmark --peak-gbps "$PEAK_GBPS" \
  --batches 1 --lengths 128 512 --out results/generated/smoke
python -m benchmarks.bench_decode benchmark --peak-gbps "$PEAK_GBPS"
python -m benchmarks.report benchmark
```

独立运行 SDPA 或 vLLM，或对比四个 decode 变体：

```bash
python -m benchmarks.bench_sdpa benchmark --peak-gbps "$PEAK_GBPS"
python -m benchmarks.bench_vllm benchmark --peak-gbps "$PEAK_GBPS"
python -m benchmarks.bench_decode benchmark --peak-gbps "$PEAK_GBPS" \
  --backends naive online flash triton --batches 1 --lengths 128 512 2048 \
  --out results/generated/variants
python -m benchmarks.report benchmark --out results/generated/variants
```

默认矩阵为 B=1/4/8、L=128/512/2048/4096/8192，Hq/Hkv=32/8、D=128、页 16、FP16。最长最大 batch 的单份 paged KV 约 256 MiB，Triton split 工作区约 8 MiB。参考结果按单序列计算以控制 FP32 开销。基准不加载模型，每次仅准备一个形状和一个待测后端。显存峰值仍受框架、驱动和其他进程影响。

- **Triton** 通过 `paged_decode::attention_out` 读取分页缓存。
- **PyTorch SDPA** 固定使用 Flash backend，提前生成与 paged KV 等价的连续输入。查询是序列最后一个 token，传入的 K/V 全部可见，因此使用 `is_causal=False`。分页到连续的准备时间排除在计时外。
- **vLLM** 直接调用该版本随包提供的 FA2 `flash_attn_varlen_func`，使用相同分页缓存、block table、长度、scale 和输出预分配。

每行先对照 PyTorch FP32 Math SDPA，再用 CUDA Events 记录已预热的 CUDA Graph。每个样本含 16 次同形状调用，默认 30 个样本，输出每调用 p50 和 p95。页表生成、KV 写入、模型与调度均在计时范围外。失败行保留错误信息并使命令返回非零。`results/generated/benchmark.html` 展示三个后端的延迟、有效带宽和利用率。同目录保留原始 CSV、带环境及参数的 JSON，以及 `benchmark.svg` 趋势图。

有效字节数 `dtype_bytes × B × D × (2 × Hq + 2 × L × Hkv)`，包括读取 Q、K、V 和写入 O。有效带宽 `bytes / p50_us / 1000` 得 GB/s，利用率 `有效 GB/s / 输入峰值 GB/s × 100%`。GQA 的逻辑 KV 只计一次，页表、临时缓冲和重复读取均不计。小工作集反复使用时，L2 命中可使这个估算超过标称 DRAM 峰值。Nsight Compute 报告的 DRAM 指标来自硬件计数器，分母和含义独立于 benchmark 的有效利用率。

### Nsight Systems 和 Nsight Compute

```bash
bash profiling/profile_nsys.sh
bash profiling/profile_ncu.sh
```

两次采集默认使用 B=4、L=4096，在预热后开始捕获。Systems 比较三个实现，产生 `systems.nsys-rep`、`systems_cuda_gpu_kern_sum.csv`、SQLite 和 `systems-timeline.svg`。时间线以每个后端的 NVTX 起点为零，使用共享时间尺度，并标出 kernel 启动数和累计 GPU kernel 时间。Compute 采集 Triton split 和 merge，输出 `compute.ncu-rep`、CSV 和 `compute-metrics.svg`，包含 DRAM 吞吐、SM 吞吐和 achieved occupancy。`systems.json` 和 `compute.json` 记录采集环境和工作负载。若 NCU 报 `ERR_NVGPUCTRPERM`，需在允许收集 GPU 硬件计数器的主机上运行。两个原生报告可用各自的 Nsight GUI 查看。

解读时先用 Systems 观察 CUDA kernel 持续时间、launch 数和空隙，再比较 Compute 的 split/merge 指标。当前实现按 query head 分配 CTA，GQA 的多个 CTA 可能重复读取 KV。利用率和可优化瓶颈需结合实测判断。参考 [Nsight Systems CLI](https://docs.nvidia.com/nsight-systems/UserGuide/) 和 [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)。

### vLLM 端到端基准

```bash
mkdir -p results/generated
set -o pipefail
python -m benchmarks.bench_e2e 2>&1 | tee results/generated/vllm-e2e.log
rg -F 'Dispatched paged_decode::attention_out through vLLM' results/generated/vllm-e2e.log
```

默认分别在两个独立进程启动 CUSTOM 和 FLASH_ATTN。两种配置使用同一个模型、同一组两个请求，预热后各测 10 批，每请求生成 8 个 token。记录整批生成的 p50/p95 延迟、输出 tokens/s 和每个请求的 greedy token ID。计时涵盖引擎调度、prefill、decode 等生成开销，模型加载和预热排除在外。结果位于 `results/generated/e2e/`。模型默认为 Qwen2.5-0.5B，可用 `--model /path/to/model` 指定本地模型。用 `--backend CUSTOM` 或 `--backend FLASH_ATTN` 可单独运行。

## 接口与实现范围

`attention_out(Q, K, V, block_table, seq_lens, out, max_seq_len, scale)` 使用同一 CUDA 设备。Q/out 为 `[B,Hq,D]`，K/V 为 `[pages,page,Hkv,D]`，页表 `int32[B,width]`，长度 `int32[B]`。支持 D=32/64/128，页 16/32/64，`1 <= max_seq_len <= 16384`。Q/K/V 最后一维 stride 为 1，out 连续且不与输入重叠。调用方负责页索引有效和 `0 <= seq_lens[i] <= max_seq_len`，避免热路径对 GPU metadata 做主机同步。0 长度行输出 0。每个非空 split 以 FP32 归约 logits、指数权重与加权 V，空 split 直接写入合并所需的中性状态。各 split 按最大值做稳定合并。128 tokens 内只启动一个 kernel。

插件通过 `vllm.general_plugins` 在引擎及 worker 注册 `AttentionBackendEnum.CUSTOM`，由 CUDA attention selector 加载。仅在显式设置 `VLLM_ATTENTION_BACKEND=CUSTOM` 时注册。vLLM 0.11.2 的 `CUSTOM` 与 `TORCH_SDPA` 是枚举别名，集成验证范围为纯文本 decoder。插件继承上游 FlashAttention 的页布局和 metadata builder。满足条件时先复用 vLLM 的原生 KV 写入，再通过 `torch.library.custom_op` 写入 vLLM 的 output buffer。Prefill、混合或多 token query、CUDA Graph capture、滑窗、ALiBi、soft-cap、sinks、量化 KV、级联和 DCP 走原 FlashAttention 路径。此版本没有把 `LinearMethod` 用作 attention 接口。

接口依据见 [vLLM 0.11.2 registry](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/attention/backends/registry.py)、[CUDA dispatch](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/platforms/cuda.py)、[FlashAttention backend](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/flash_attn.py) 和 [PyTorch custom op API](https://docs.pytorch.org/docs/2.9/library.html)。

## 目录

- `kernels/` 包含 naive、online softmax、dense flash decode 和 paged decode。
- `benchmarks/` 提供算子对比、独立 SDPA/vLLM 基准、端到端基准和结果导出。
- `integration/` 提供 PyTorch custom op 和 vLLM backend 注册。
- `profiling/` 采集 Nsight Systems 和 Compute。
- `tests/` 验证数值、注册和结果解析。
- `results/` 保存验证状态及测量输出。
- `docs/` 说明各实现的输入布局和算法。[实现说明](docs/algorithms.md)
