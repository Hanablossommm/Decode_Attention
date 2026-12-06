"""FlashAttention-compatible vLLM 0.11.2 backend with a paged decode path."""
import logging

import torch
from vllm.attention.backends.abstract import AttentionType
from vllm.attention.utils.fa_utils import reshape_and_cache_flash
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl

from kernels.paged_decode import HEAD_SIZES, MAX_CONTEXT, PAGE_SIZES
from .custom_ops import attention_out

logger = logging.getLogger(__name__)


class PagedDecodeBackend(FlashAttentionBackend):
    @staticmethod
    def get_name():
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return PagedDecodeImpl


class PagedDecodeImpl(FlashAttentionImpl):
    _logged_dispatch = False

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output=None, output_scale=None, output_block_scale=None):
        metadata = attn_metadata
        eligible = (
            metadata is not None and metadata.causal and not metadata.use_cascade
            and metadata.max_query_len == 1 and metadata.num_actual_tokens > 0
            and metadata.seq_lens.numel() == metadata.num_actual_tokens
            and metadata.query_start_loc.numel() == metadata.num_actual_tokens + 1
            and 0 < metadata.max_seq_len <= MAX_CONTEXT
            and self.attn_type == AttentionType.DECODER
            and self.dcp_world_size == 1 and self.kv_cache_dtype == "auto"
            and self.alibi_slopes is None and self.sliding_window == (-1, -1)
            and not self.logits_soft_cap and self.sinks is None
            and not self.batch_invariant_enabled
            and output is not None and output_scale is None and output_block_scale is None
            and output.ndim == 3 and output.is_contiguous()
            and query.is_cuda and query.stride(-1) == 1 and query.shape[-1] in HEAD_SIZES
            and query.dtype in (torch.float16, torch.bfloat16)
            and kv_cache.ndim == 5 and kv_cache.shape[2] in PAGE_SIZES
            and kv_cache.stride(-1) == 1 and kv_cache.dtype == output.dtype == query.dtype
            and metadata.block_table.dtype == metadata.seq_lens.dtype == torch.int32
            and not torch.cuda.is_current_stream_capturing()
        )
        if not eligible:
            return super().forward(layer, query, key, value, kv_cache, attn_metadata,
                                   output, output_scale, output_block_scale)

        key_cache, value_cache = kv_cache.unbind(0)
        if self.kv_sharing_target_layer_name is None and key is not None and value is not None:
            reshape_and_cache_flash(key, value, key_cache, value_cache, metadata.slot_mapping,
                                    self.kv_cache_dtype, layer._k_scale, layer._v_scale)

        batch = metadata.num_actual_tokens
        attention_out(query[:batch], key_cache, value_cache, metadata.block_table[:batch],
                      metadata.seq_lens, output[:batch], metadata.max_seq_len, self.scale)
        if not PagedDecodeImpl._logged_dispatch:
            logger.info("Dispatched paged_decode::attention_out through vLLM")
            PagedDecodeImpl._logged_dispatch = True
        return output
