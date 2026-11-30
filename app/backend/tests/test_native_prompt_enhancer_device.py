from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from services.prompt_enhancer_pipeline import ltx_prompt_enhancer_pipeline as enhancer


def test_windows_gfx1151_loads_local_enhancer_weights_without_hip_allocation(tmp_path, monkeypatch):
    from ltx_core.loader.sd_ops import SDOps
    from ltx_core.text_encoders import gemma

    # Keep the real checkpoint reader, builder and storage allocator. A single
    # linear layer is enough to reach the allocation that crashed on Windows.
    weights = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    save_file({"weight": weights}, tmp_path / "model.safetensors")

    class TinyEncoder:
        @classmethod
        def from_metadata(cls, metadata):
            return torch.nn.Linear(3, 2, bias=False, device="meta")

    monkeypatch.setattr(gemma.GemmaTextEncoderConfigurator, "with_gemma_model_path", lambda root: TinyEncoder)
    monkeypatch.setattr(gemma, "get_gemma_ops", lambda root: (SDOps("identity").with_matching(prefix="weight"), ()))
    monkeypatch.setattr(enhancer, "platform", SimpleNamespace(system=lambda: "Windows"))
    monkeypatch.setattr(torch.version, "hip", "7.13.0")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(
        name="AMD Radeon(TM) 8060S Graphics", gcnArchName="gfx1151"
    ))

    model = enhancer.LtxPromptEnhancerPipeline(str(tmp_path), "cuda:0")._build_text_encoder()
    assert model.weight.device.type == "cpu"
    torch.testing.assert_close(model.weight, weights)
