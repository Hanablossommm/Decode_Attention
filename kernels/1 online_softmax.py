"""Tiled FP32 PyTorch online softmax over dense [B, L, Hkv, D] caches."""


def decode(query, key, value, seq_lens, scale, *, tile_size=128):
    """Return [B, Hq, D] while materializing logits for only one tile."""
    import torch

    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    batch, heads, dim = query.shape
    kv_heads = key.shape[2]
    q = query.float().reshape(batch, kv_heads, heads // kv_heads, dim)
    acc = torch.zeros_like(q)
    norm = torch.zeros_like(q[..., 0])
    maximum = torch.full_like(norm, -torch.inf)
    for start in range(0, key.shape[1], tile_size):
        end = min(start + tile_size, key.shape[1])
        logits = torch.einsum("bhgd,blhd->bhgl", q, key[:, start:end].float()) * scale
        valid = torch.arange(start, end, device=query.device)[None, :] < seq_lens[:, None]
        logits = logits.masked_fill(~valid[:, None, None, :], -torch.inf)
        next_max = torch.maximum(maximum, logits.amax(dim=-1))
        safe_max = torch.where(next_max == -torch.inf, 0.0, next_max)
        correction = torch.exp(maximum - safe_max)
        weights = torch.exp(logits - safe_max[..., None])
        v = value[:, start:end].float().masked_fill(~valid[:, :, None, None], 0.0)
        acc = acc * correction[..., None] + torch.einsum("bhgl,blhd->bhgd", weights, v)
        norm = norm * correction + weights.sum(dim=-1)
        maximum = next_max
    out = acc / torch.where(norm > 0, norm, 1.0)[..., None]
    return out.reshape_as(query).to(query.dtype)
