import unittest

from kernels import naive_decode, online_softmax

try:
    import torch
except (ImportError, OSError):
    torch = None


@unittest.skipUnless(torch is not None, "requires PyTorch")
class DenseReferenceTests(unittest.TestCase):
    def test_ragged_and_empty_gqa_across_tiles(self):
        generator = torch.Generator().manual_seed(2026)
        q = torch.randn(3, 8, 32, generator=generator)
        k = torch.randn(3, 271, 2, 32, generator=generator)
        v = torch.randn(3, 271, 2, 32, generator=generator)
        lens = torch.tensor([0, 17, 271], dtype=torch.int32)
        valid = torch.arange(271)[None, :] < lens[:, None]
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.unsqueeze(2),
            k.transpose(1, 2).repeat_interleave(4, dim=1),
            v.transpose(1, 2).repeat_interleave(4, dim=1),
            attn_mask=valid[:, None, None, :],
            scale=0.25,
        ).squeeze(2)
        k = k.masked_fill(~valid[:, :, None, None], float("nan"))
        v = v.masked_fill(~valid[:, :, None, None], float("nan"))
        for decode in (naive_decode.decode, online_softmax.decode):
            with self.subTest(decode=decode.__module__):
                torch.testing.assert_close(decode(q, k, v, lens, 0.25), expected,
                                           atol=1e-5, rtol=1e-5)
