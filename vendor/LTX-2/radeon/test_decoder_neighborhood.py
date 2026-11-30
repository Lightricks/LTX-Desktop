"""Regression tests for the compact Windows Radeon DiffVAE query plan."""
import unittest
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ltx_core.model.video_vae.transformer.fallback_na import eager


class DecoderNeighborhoodTests(unittest.TestCase):
    def test_windows_gfx1151_dispatch(self):
        x = torch.zeros(1, 1, 1, 1, 1, 1)
        for platform, gfx1151, expected in (
            ("win32", True, True), ("win32", False, False), ("linux", True, False), ("darwin", False, False)
        ):
            with (
                self.subTest(platform=platform, gfx1151=gfx1151),
                patch.object(eager.sys, "platform", platform),
                patch.object(eager, "is_gfx1151", return_value=gfx1151),
                patch.object(eager, "_na3d") as run,
            ):
                eager.na3d(x, x, x, (1, 1, 1))
                self.assertIs(run.call_args.kwargs["compact_queries"], expected)

    def test_compact_windows_match_full_reference(self):
        # Each axis crosses a query tile. Uneven last tiles, a longer-than-axis
        # kernel, and asymmetric causal windows test distinct border semantics.
        batch, t, h, w, heads, depth = 2, 5, 8, 9, 2, 8
        coordinates = torch.cartesian_prod(torch.arange(t), torch.arange(h), torch.arange(w))
        rng = torch.Generator().manual_seed(395)
        for dtype, causal, kernel in (
            (torch.float32, (False, False, False), (3, 3, 5)),
            (torch.bfloat16, (True, False, True), (7, 3, 4)),
        ):
            with self.subTest(dtype=dtype, causal=causal):
                q, k, v = [torch.randn(batch, t, h, w, heads, depth, generator=rng, dtype=dtype) for _ in range(3)]
                visible = torch.ones(len(coordinates), len(coordinates), dtype=torch.bool)
                for axis, (size, radius, is_causal) in enumerate(zip((t, h, w), kernel, causal, strict=True)):
                    positions = coordinates[:, axis]
                    if is_causal:
                        left = (positions - radius + 1).clamp_min(0)
                        right = positions + 1
                    else:
                        extent = min(radius, size)
                        left = (positions - extent // 2).clamp(0, size - extent)
                        right = left + extent
                    visible &= (positions[None, :] >= left[:, None]) & (positions[None, :] < right[:, None])
                qh, kh, vh = [x.float().view(batch, -1, heads, depth).transpose(1, 2) for x in (q, k, v)]
                logits = (qh @ kh.transpose(-1, -2)) * 0.5
                weights = logits.masked_fill(~visible, float("-inf")).softmax(-1)
                reference = (weights @ vh).transpose(1, 2).reshape(q.shape)
                with sdpa_kernel(SDPBackend.MATH):
                    result = eager._na3d(q, k, v, kernel, list(causal), 0.5, compact_queries=True)
                tolerance = 1e-5 if dtype == torch.float32 else 0.012
                torch.testing.assert_close(result.float(), reference, atol=tolerance, rtol=tolerance)

    def test_compact_tiles_reduce_masked_pairs(self):
        x = torch.zeros(1, 5, 12, 14, 1, 1)

        def count_pairs(compact):
            total = 0

            def count(q, k, v, **kwargs):
                nonlocal total
                total += q.shape[0] * q.shape[1] * q.shape[2] * k.shape[2]
                return torch.zeros_like(q)

            with patch.object(eager.functional, "scaled_dot_product_attention", side_effect=count):
                eager._na3d(x, x, x, (3, 5, 5), compact_queries=compact)
            return total

        self.assertLess(count_pairs(True), count_pairs(False) // 2)


if __name__ == "__main__":
    unittest.main()
