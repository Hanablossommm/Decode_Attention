"""PyTorch dispatcher entry for the caller-owned output buffer."""
import torch

from kernels.paged_decode import decode_into


@torch.library.custom_op("paged_decode::attention_out", mutates_args={"out"},
                         device_types="cuda")
def attention_out(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                  block_table: torch.Tensor, seq_lens: torch.Tensor, out: torch.Tensor,
                  max_seq_len: int, scale: float) -> None:
    decode_into(query, key, value, block_table, seq_lens, out, max_seq_len, scale)


@attention_out.register_fake
def _fake_attention_out(query, key, value, block_table, seq_lens, out, max_seq_len, scale):
    # The real op changes values only. Shape, stride, device and dtype are unchanged.
    return None
