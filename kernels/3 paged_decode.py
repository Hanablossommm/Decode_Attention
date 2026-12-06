"""Inference-only attention over a paged KV cache."""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _decode_split(
    Q, K, V, TABLE, LENS, OUT, PART,
    Q0: tl.constexpr, Q1: tl.constexpr, O0: tl.constexpr, O1: tl.constexpr,
    K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr,
    V0: tl.constexpr, V1: tl.constexpr, V2: tl.constexpr,
    T0: tl.constexpr, T1: tl.constexpr, L0: tl.constexpr,
    H: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr,
    PAGE: tl.constexpr, PAGES: tl.constexpr, TABLE_WIDTH: tl.constexpr,
    TILE: tl.constexpr, SPLITS: tl.constexpr, SCALE_LOG2: tl.constexpr,
    PAGED: tl.constexpr,
):
    sequence = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.program_id(2)
    token = split * TILE + tl.arange(0, TILE)
    col = tl.arange(0, D)
    length = tl.load(LENS + sequence * L0)
    # Ragged batches still launch a rectangular grid. Empty splits contribute
    # the neutral softmax state without loading Q or reducing a full tile.
    if split * TILE < length:
        live = token < length
        if PAGED:
            live = live & (token // PAGE < TABLE_WIDTH)
            page = tl.load(TABLE + sequence * T0 + (token // PAGE) * T1, live, other=-1)
            live = live & (page >= 0) & (page < PAGES)
            storage = tl.where(live, page, 0).to(tl.int64)
            offset = token % PAGE
        else:
            storage = sequence.to(tl.int64)
            offset = token
        kv_head = head // GROUP
        q = tl.load(Q + sequence * Q0 + head * Q1 + col).to(tl.float32)
        k_base = storage * K0 + offset * K1 + kv_head * K2
        k = tl.load(K + k_base[:, None] + col[None, :], live[:, None], other=0)
        scores = tl.sum(k.to(tl.float32) * q[None, :], axis=1) * SCALE_LOG2
        scores = tl.where(live, scores, -float("inf"))
        maximum = tl.max(scores, axis=0)
        safe_max = tl.where(maximum == -float("inf"), 0., maximum)
        weights = tl.exp2(scores - safe_max)
        norm = tl.sum(weights, axis=0)
        v_base = storage * V0 + offset * V1 + kv_head * V2
        v = tl.load(V + v_base[:, None] + col[None, :], live[:, None], other=0)
        acc = tl.sum(weights[:, None] * v.to(tl.float32), axis=0)
    else:
        maximum = tl.full((), -float("inf"), tl.float32)
        norm = tl.full((), 0., tl.float32)
        acc = tl.full((D,), 0., tl.float32)

    if SPLITS == 1:
        tl.store(OUT + sequence * O0 + head * O1 + col,
                 acc / tl.where(norm > 0, norm, 1.))
    else:
        row = ((sequence * H + head) * SPLITS + split) * (D + 2)
        tl.store(PART + row + col, acc)
        tl.store(PART + row + D, maximum)
        tl.store(PART + row + D + 1, norm)


@triton.jit
def _decode_merge(
    PART, OUT, H: tl.constexpr, D: tl.constexpr,
    SPLITS: tl.constexpr, BLOCK: tl.constexpr,
    O0: tl.constexpr, O1: tl.constexpr,
):
    sequence = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.arange(0, BLOCK)
    col = tl.arange(0, D)
    row = ((sequence * H + head) * SPLITS + split) * (D + 2)
    maximum = tl.load(PART + row + D, split < SPLITS, other=-float("inf"))
    norm = tl.load(PART + row + D + 1, split < SPLITS, other=0.)
    global_max = tl.max(maximum, axis=0)
    safe_max = tl.where(global_max == -float("inf"), 0., global_max)
    correction = tl.exp2(maximum - safe_max)
    acc = tl.load(PART + row[:, None] + col[None, :], split[:, None] < SPLITS, other=0.)
    numerator = tl.sum(acc * correction[:, None], axis=0)
    denominator = tl.sum(norm * correction, axis=0)
    tl.store(OUT + sequence * O0 + head * O1 + col,
             numerator / tl.where(denominator > 0, denominator, 1.))


HEAD_SIZES = (32, 64, 128)
PAGE_SIZES = (16, 32, 64)
MAX_CONTEXT = 16384
TILE = 128


def decode_into(query, key, value, block_table, seq_lens, out, max_seq_len, scale):
    """Write [B, Hq, D] output. Metadata contents must describe valid cache pages."""
    if query.ndim != 3 or key.ndim != 4 or key.shape != value.shape:
        raise ValueError("Expected Q [B,Hq,D] and matching K/V [pages,page,Hkv,D]")
    batch, heads, dim = query.shape
    pages, page, kv_heads, kv_dim = key.shape
    if (min(batch, heads, pages, kv_heads) <= 0 or heads % kv_heads
            or dim != kv_dim or dim not in HEAD_SIZES or page not in PAGE_SIZES):
        raise ValueError("Unsupported head or page geometry")
    if (block_table.ndim != 2 or block_table.shape[0] != batch
            or seq_lens.shape != (batch,) or out.shape != query.shape
            or not 0 < max_seq_len <= min(block_table.shape[1] * page, MAX_CONTEXT)):
        raise ValueError("Invalid output shape, metadata shape or max_seq_len")
    _validate_buffers(query, key, value, seq_lens, out, scale)
    if block_table.dtype != torch.int32 or block_table.device != query.device:
        raise ValueError("Block table must use int32 on the query device")

    _launch_decode(query, key, value, block_table, seq_lens, out, max_seq_len, scale)


def _validate_buffers(query, key, value, seq_lens, out, scale):
    if seq_lens.dtype != torch.int32:
        raise ValueError("Lengths must use int32")
    if (query.dtype not in (torch.float16, torch.bfloat16)
            or any(t.dtype != query.dtype or t.stride(-1) != 1 for t in (query, key, value, out))
            or any(t.device != query.device for t in (key, value, out, seq_lens))
            or not query.is_cuda or not math.isfinite(scale)):
        raise ValueError("Expected one CUDA device, matching FP16/BF16, unit D stride and finite scale")
    if not out.is_contiguous():
        raise ValueError("Output must be contiguous and must not alias an input")


def _launch_decode(query, key, value, block_table, seq_lens, out, max_seq_len, scale):
    batch, heads, dim = query.shape
    paged = block_table is not None
    table = block_table if paged else seq_lens
    table_strides = table.stride() if paged else (0, 0)
    table_width = table.shape[1] if paged else 0
    splits = triton.cdiv(max_seq_len, TILE)
    with torch.cuda.device(query.device):
        part = (torch.empty((batch, heads, splits, dim + 2), device=query.device,
                            dtype=torch.float32) if splits > 1 else out)
        _decode_split[(batch, heads, splits)](
            query, key, value, table, seq_lens, out, part,
            *query.stride()[:2], *out.stride()[:2], *key.stride()[:3],
            *value.stride()[:3], *table_strides, seq_lens.stride(0),
            heads, heads // key.shape[2], dim, key.shape[1] if paged else 1,
            key.shape[0], table_width, TILE, splits, scale * math.log2(math.e), paged,
            num_warps=8,
        )
        if splits > 1:
            _decode_merge[(batch, heads)](
                part, out, heads, dim, splits, triton.next_power_of_2(splits),
                *out.stride()[:2], num_warps=8,
            )
