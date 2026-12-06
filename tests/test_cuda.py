import os
import unittest
from importlib.metadata import PackageNotFoundError, version
from unittest.mock import patch

from benchmarks.bench_decode import make_case, reference, workload
from integration.plugin import VLLM_VERSION

try:
    import torch
except (ImportError, OSError):
    torch = None

HAS_CUDA = torch is not None and torch.cuda.is_available()
try:
    HAS_TARGET_VLLM = version("vllm") == VLLM_VERSION
except PackageNotFoundError:
    HAS_TARGET_VLLM = False


@unittest.skipUnless(HAS_CUDA, "requires CUDA PyTorch")
class CudaTests(unittest.TestCase):
    def test_paging_ragged_mha_gqa_mqa_and_bf16(self):
        from integration.custom_ops import attention_out

        geometries = (
            ([1], 4, 4, 32, 16, "float16", False),
            ([16, 17, 127], 8, 2, 64, 16, "float16", False),
            ([0, 129, 511], 4, 1, 128, 32, "float16", True),
            ([1, 4097], 8, 2, 64, 64, "bfloat16", True),
            ([129, 16384], 4, 1, 128, 16, "float16", False),
        )
        for lengths, heads, kv_heads, dim, page, dtype, hnd in geometries:
            with self.subTest(lengths=lengths, dtype=dtype, hnd=hnd):
                if dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
                    continue
                q, k, v, table, lens = make_case(lengths, heads, kv_heads, dim, page,
                                                getattr(torch, dtype), hnd=hnd)
                scale = 0.7 * dim ** -0.5
                length = max(lengths)
                expected = reference((q, k, v, table, lens), length, scale)
                masked_table = torch.full((len(lengths), table.shape[1] * 2), -1,
                                          device=q.device, dtype=torch.int32)[:, ::2]
                for i, count in enumerate(lengths):
                    live = (count + page - 1) // page
                    masked_table[i, :live] = table[i, :live]
                out = torch.full_like(q, float("nan"))
                attention_out(q, k, v, masked_table, lens, out, length, scale)
                torch.testing.assert_close(out.float(), expected, atol=0.012, rtol=0.012)
                if 0 in lengths:
                    self.assertEqual(out[lengths.index(0)].count_nonzero().item(), 0)

    def test_opcheck_and_compiled_mutation(self):
        from integration.custom_ops import attention_out

        case = make_case([129], 4, 1, 64, 16, torch.float16)
        out = torch.empty_like(case[0])
        torch.library.opcheck(attention_out, (*case, out, 129, 0.125))

        @torch.compile(backend="aot_eager", fullgraph=True)
        def compiled(q, k, v, table, lens):
            result = torch.empty_like(q)
            attention_out(q, k, v, table, lens, result, 129, 0.125)
            return result

        torch.testing.assert_close(compiled(*case).float(), reference(case, 129, 0.125),
                                   atol=0.01, rtol=0.01)

    def test_sdpa_flash_baseline(self):
        case = make_case([193] * 2, 8, 2, 64, 16, torch.float16)
        actual = workload("sdpa_flash", case, 193, 0.125)()
        torch.testing.assert_close(actual.float(), reference(case, 193, 0.125),
                                   atol=0.01, rtol=0.01)

    def test_dense_flash_matches_paged_reference(self):
        case = make_case([0, 129, 259], 8, 2, 64, 16, torch.float16)
        actual = workload("flash", case, 259, 0.125)()
        torch.testing.assert_close(actual.float(), reference(case, 259, 0.125),
                                   atol=0.01, rtol=0.01)

    @unittest.skipUnless(HAS_TARGET_VLLM, f"requires vLLM {VLLM_VERSION}")
    def test_vllm_paged_baseline(self):
        case = make_case([193, 79], 8, 2, 64, 16, torch.float16)
        actual = workload("vllm_flash2", case, 193, 0.125)()
        torch.testing.assert_close(actual.float(), reference(case, 193, 0.125),
                                   atol=0.01, rtol=0.01)

    @unittest.skipUnless(HAS_TARGET_VLLM, f"requires vLLM {VLLM_VERSION}")
    def test_vllm_selector_resolves_plugin(self):
        from integration.plugin import register
        from integration.vllm_backend import PagedDecodeBackend
        from vllm.attention.backends.registry import AttentionBackendEnum
        from vllm.platforms import current_platform

        custom = AttentionBackendEnum.CUSTOM
        saved = custom.get_path() if custom.is_overridden() else None
        try:
            with patch.dict(os.environ, {"VLLM_ATTENTION_BACKEND": "CUSTOM"}):
                register()
                register()
                self.assertIs(custom.get_class(), PagedDecodeBackend)
                path = current_platform.get_attn_backend_cls(
                    custom, 64, torch.float16, "auto", 16, False, False, False,
                )
                self.assertEqual(path, "integration.vllm_backend.PagedDecodeBackend")
        finally:
            custom.clear_override()
            if saved:
                from vllm.attention.backends.registry import register_backend

                register_backend(custom, class_path=saved)

    @unittest.skipUnless(HAS_TARGET_VLLM, f"requires vLLM {VLLM_VERSION}")
    def test_vllm_forward_writes_cache_then_dispatches(self):
        from types import SimpleNamespace

        from integration.vllm_backend import PagedDecodeImpl, attention_out

        q, k, v, table, lens = make_case([129, 61], 4, 2, 64, 16, torch.float16)
        cache = torch.stack((k, v))
        new_key, new_value = (torch.randn_like(q[:, :2]).contiguous() for _ in range(2))
        request = torch.arange(q.shape[0], device=q.device)
        last = lens.long() - 1
        page = table[request, last // 16].long()
        offset = last % 16
        metadata = SimpleNamespace(
            causal=True, use_cascade=False, max_query_len=1, max_seq_len=129,
            seq_lens=lens, num_actual_tokens=2, block_table=table,
            query_start_loc=torch.arange(3, dtype=torch.int32, device=q.device),
            slot_mapping=page * 16 + offset,
        )
        scale = torch.ones((), device=q.device)
        layer = SimpleNamespace(_k_scale=scale, _v_scale=scale)
        impl = PagedDecodeImpl(4, 64, 0.125, 2, None, None, "auto")
        out = torch.empty_like(q)
        with patch("integration.vllm_backend.attention_out", wraps=attention_out) as dispatched:
            self.assertIs(impl.forward(layer, q, new_key, new_value, cache, metadata, out), out)
            dispatched.assert_called_once()
            torch.testing.assert_close(cache[0, page, offset], new_key, atol=0, rtol=0)
            torch.testing.assert_close(cache[1, page, offset], new_value, atol=0, rtol=0)
            expected = reference((q, cache[0], cache[1], table, lens), 129, 0.125)
            torch.testing.assert_close(out.float(), expected, atol=0.01, rtol=0.01)
            self.assertIs(impl.forward(layer, q, new_key, new_value, cache, None, out), out)
            self.assertEqual(dispatched.call_count, 1)
            self.assertEqual(out.count_nonzero().item(), 0)
