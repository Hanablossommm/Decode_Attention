# 阶段一验证状态

- Apple M5 / macOS ARM64 上使用临时 CPU PyTorch 环境运行测试。4 项通过，7 项 CUDA 测试跳过。测试覆盖 naive、online softmax 与 SDPA 基准对照，并检查空序列、变长 GQA 和跨 tile 归约。
- 包安装、各命令入口、vLLM 插件入口解析和语法检查通过。用模拟子进程验证了端到端对比的 backend 配置及 JSON 汇总。此前已用临时数据验证 benchmark 表和两种 Nsight 图的导出。
- 本机没有 CUDA、`nsys` 或 `ncu`。Triton GPU 正确性、真实 vLLM dispatch、性能数值及 Nsight 采集待 NVIDIA 主机验证。

[本机检查记录](host-check.txt) · [GPU 复现步骤](../README.md)
