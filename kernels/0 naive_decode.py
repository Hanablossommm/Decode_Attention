"""Materialized FP32 PyTorch decode over dense [B, L, Hkv, D] caches."""


def decode(query, key, value, seq_lens, scale):
    """Return [B, Hq, D]; an empty row produces zero."""
    import torch

    batch, heads, dim = query.shape
    kv_heads = key.shape[2]
    q = query.float().reshape(batch, kv_heads, heads // kv_heads, dim)
    logits = torch.einsum("bhgd,blhd->bhgl", q, key.float()) * scale
    valid = torch.arange(key.shape[1], device=query.device)[None, :] < seq_lens[:, None]
    logits = logits.masked_fill(~valid[:, None, None, :], -torch.inf)
    logits = torch.where((seq_lens > 0)[:, None, None, None], logits, 0.0)
    weights = logits.softmax(dim=-1).masked_fill(~valid[:, None, None, :], 0.0)
    v = value.float().masked_fill(~valid[:, :, None, None], 0.0)
    out = torch.einsum("bhgl,blhd->bhgd", weights, v)
    return out.reshape_as(query).to(query.dtype)
