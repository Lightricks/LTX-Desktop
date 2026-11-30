"""Compare the packaged LTX Radeon attention implementation with full PyTorch attention.

Run with --device cuda inside the bundled ROCm interpreter for a device-side check.
Without it, this is a kernel-independent regression test of the indexing and masks.
"""
import argparse
from importlib.metadata import version
from unittest.mock import patch

import torch
from ltx_core.model.transformer.attention import RadeonSdpaAttention, automatic_attention
from ltx_core.model.video_vae.transformer.apply import resolve_attention_for_host
from ltx_core.model.video_vae.transformer.config import DiffVAEMode, NAttentionKind
from ltx_core.model.video_vae.transformer.fallback_na.eager import na3d


def check_attention(device: torch.device, dtype: torch.dtype) -> None:
    torch.manual_seed(183)
    batch, queries, keys, heads, width = 2, 9, 13, 2, 8
    q = torch.randn(batch, queries, heads * width, dtype=dtype, device=device)
    k = torch.randn(batch, keys, heads * width, dtype=dtype, device=device)
    v = torch.randn_like(k)
    attention = RadeonSdpaAttention()
    attention.score_elements = 3 * batch * heads * keys
    # Three query tiles. A key-only mask must broadcast on each one; pairwise
    # masks must use the pairwise rows for that tile, including the batch case.
    for shape in (None, (1, keys), (queries, keys), (batch, queries, keys), (1, heads, queries, keys)):
        mask = None if shape is None else torch.randn(shape, dtype=dtype, device=device)
        actual = attention(q, k, v, heads, mask)
        qh, kh, vh = (t.float().reshape(batch, -1, heads, width).transpose(1, 2) for t in (q, k, v))
        logits = qh @ kh.transpose(-1, -2) * width ** -0.5
        if mask is not None:
            reference_mask = mask.unsqueeze(1) if mask.ndim == 3 else mask
            logits = logits + reference_mask.float()
        expected = (logits.softmax(-1) @ vh).transpose(1, 2).reshape_as(q)
        torch.testing.assert_close(actual.float(), expected, atol=0.023 if dtype == torch.bfloat16 else 1e-5,
                                   rtol=0.023 if dtype == torch.bfloat16 else 1e-5)
        assert actual.device == q.device


def check_packed_attention(device: torch.device, dtype: torch.dtype) -> None:
    """Exercise the production packed branch on CPU or HIP and compare with community.10 math SDPA."""
    torch.manual_seed(395)
    batch, heads, queries, keys, width = 2, 3, 29, 37, 32
    attention = RadeonSdpaAttention()
    attention.score_elements = 3 * batch * heads * keys
    packed_limit = 2 * attention.score_elements
    q = torch.randn(batch, queries, heads * width, device=device, dtype=dtype)
    k = torch.randn(batch, keys, heads * width, device=device, dtype=dtype)
    v = torch.randn_like(k)
    paired = torch.rand(batch, queries, keys, device=device) > 0.3
    paired[:, 0, :] = False  # Includes a completely masked query.
    bias = torch.randn(1, heads, queries, keys, device=device, dtype=dtype)
    functional = torch.nn.functional
    sdpa = functional.scaled_dot_product_attention
    for mask in (None, paired, paired[:, :1], bias):
        with patch.object(attention, "_packed_score_limit", return_value=0):
            reference = attention(q, k, v, heads, mask)
        with patch.object(attention, "_packed_score_limit", return_value=packed_limit), \
             patch.object(functional, "scaled_dot_product_attention", wraps=sdpa) as calls:
            actual = attention(q, k, v, heads, mask)
        assert actual.dtype == q.dtype and actual.shape == q.shape
        torch.testing.assert_close(actual, reference, rtol=0.002, atol=0.002 if dtype == torch.bfloat16 else 2e-5)
        assert actual.isfinite().all()
        assert len(calls.call_args_list) == 5
        for operand in (1, 2):
            tiled_inputs = [call.args[operand] for call in calls.call_args_list]
            assert all(t.dtype == torch.float32 and t.is_contiguous() for t in tiled_inputs)
            assert len({t.data_ptr() for t in tiled_inputs}) == 1
    run_tile = attention._tiled
    def simulate_pressure(*args, packed):
        if packed:
            raise torch.OutOfMemoryError("synthetic allocation pressure")
        return run_tile(*args, packed=False)
    with patch.object(attention, "_packed_score_limit", return_value=packed_limit), \
         patch.object(attention, "_tiled", side_effect=simulate_pressure):
        recovered = attention(q, k, v, heads, bias)
    torch.testing.assert_close(recovered, reference, rtol=0, atol=0)
    kv_elements = k.numel() + v.numel()
    base_scratch = kv_elements * 4 + attention.score_elements * 12
    assert attention._score_limit_for_budget(base_scratch - 1, kv_elements) == 0
    assert attention._score_limit_for_budget(base_scratch, kv_elements) == attention.score_elements
    assert attention._score_limit_for_budget(100 * base_scratch, kv_elements) == 8 * attention.score_elements


def check_neighborhood(device: torch.device) -> None:
    torch.manual_seed(5331)
    shape = (1, 2, 3, 4, 2, 8)
    q, k, v = [torch.randn(shape, device=device) for _ in range(3)]
    actual = na3d(q, k, v, kernel_size=[1, 2, 3], scale=1.0)
    expected = torch.empty_like(actual)
    for t in range(shape[1]):
        for h in range(shape[2]):
            for w in range(shape[3]):
                sh = min(max(0, h - 1), shape[2] - 2)
                sw = min(max(0, w - 1), shape[3] - 3)
                kh, vh = [x[:, t, sh:sh+2, sw:sw+3].reshape(1, 6, 2, 8) for x in (k, v)]
                scores = (kh * q[:, t, h, w].unsqueeze(1)).sum(-1)
                expected[:, t, h, w] = (scores.softmax(1).unsqueeze(-1) * vh).sum(1)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    device = torch.device(parser.parse_args().device)
    if device.type == 'cuda':
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("PyTorch on ROCm with a visible Radeon device is required.")
        print(f"Device: {torch.cuda.get_device_name(device)}; HIP: {torch.version.hip}")
        assert isinstance(automatic_attention(), RadeonSdpaAttention)
        effective = resolve_attention_for_host(DiffVAEMode.CHUNKED_EAGER.resolve())
        assert effective.attention == NAttentionKind.EAGER_SDPA and not effective.compile_blocks
    check_attention(device, torch.float32)
    check_attention(device, torch.bfloat16)
    check_packed_attention(device, torch.float32)
    check_packed_attention(device, torch.bfloat16)
    check_neighborhood(device)
    print(f"PASS: masked and unmasked, FP32 and BF16 denoising and DiffVAE neighborhood attention. "
          f"device={device}; ltx-core={version('ltx-core')}; torch={torch.__version__}")


if __name__ == '__main__':
    main()
