# 单 token Decode Attention

每个请求传入一个查询 token，Q 形状为 `[B, Hq, D]`。GQA 按 `kv_head = query_head // (Hq / Hkv)` 映射。对每个请求只处理长度内的 KV token，空请求输出零。

- `naive_decode.py` 用 PyTorch 物化完整的 FP32 logits 和 softmax 权重，便于对照。
- `online_softmax.py` 用 PyTorch 分块遍历 KV。每块更新运行最大值、权重和与加权 V，把临时 logits 限定在一个 tile 内。
- `flash_decode.py` 用 Triton 并行处理 dense KV。每个 CTA 独立归约一个 query head 的一个 KV split。第二个 kernel 合并各 split 的 FP32 状态。单 split 直接写输出。
- `paged_decode.py` 在相同的 Triton split-KV 计算中通过页表将逻辑 token 映射到物理页。

前三种读取 dense `[B, L, Hkv, D]` 的 K/V。Paged decode 读取 `[pages, page, Hkv, D]`、`int32[B, width]` 页表和 `int32[B]` 长度。Triton 接口使用 FP16/BF16 输入和调用者预分配的输出。调用者保证每个长度不超过传入的最大长度，且各有效 token 的页索引存在。

当合并状态的最大值由 `m_old` 更新为 `m_new` 时，旧权重和与加权 V 都乘上 `exp(m_old - m_new)`。Triton 内部把 logits 换算到以 2 为底后用 `exp2`。这样可以按任意分块顺序归约，并避免对大 logits 直接取指数。
