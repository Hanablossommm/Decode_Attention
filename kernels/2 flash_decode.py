"""Triton split-KV decode for dense [B, L, Hkv, D] key/value caches."""

from .paged_decode import HEAD_SIZES, MAX_CONTEXT, _launch_decode, _validate_buffers


def decode_into(query, key, value, seq_lens, out, max_seq_len, scale):
    """Write [B, Hq, D] given int32 [B] lengths bounded by max_seq_len."""
    if query.ndim != 3 or key.ndim != 4 or key.shape != value.shape:
        raise ValueError("Expected Q [B,Hq,D] and matching K/V [B,L,Hkv,D]")
    batch, heads, dim = query.shape
    kv_batch, capacity, kv_heads, kv_dim = key.shape
    if (batch != kv_batch or min(batch, heads, kv_heads) <= 0 or heads % kv_heads
            or dim != kv_dim or dim not in HEAD_SIZES):
        raise ValueError("Unsupported head geometry")
    if (seq_lens.shape != (batch,) or out.shape != query.shape
            or not 0 < max_seq_len <= min(capacity, MAX_CONTEXT)):
        raise ValueError("Invalid output shape, length shape or max_seq_len")
    _validate_buffers(query, key, value, seq_lens, out, scale)
    _launch_decode(query, key, value, None, seq_lens, out, max_seq_len, scale)
