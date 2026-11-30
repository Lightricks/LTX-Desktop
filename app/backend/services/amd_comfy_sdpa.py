"""Backport ComfyUI #16726 to the pinned private ROCm worker.

The SDPA changes are adapted from Comfy-Org/ComfyUI commit
7d9e5a045c13c563a5dcd18c617a985efa6332da (GPL-3.0-or-later).
"""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

_UPSTREAM_SHA256 = "bf063b4a1b6517e017e3e73e8948caa494177025d71366ae712aaca73f6b9dff"
_PATCHED_SHA256 = "ef629a48f8a9195ae94de28ba1a8b8d90abba691bca134a8bac5b70e41d8addd"
_SDPA_DEF = b"            def scaled_dot_product_attention(q, k, v, *args, **kwargs):"
_SDPA_CALL = b"                with sdpa_kernel(SDPA_BACKEND_PRIORITY, set_priority=True):"

_CACHE_PROBE = b'''            SDPA_KV_L2_BYTES = 0
            if comfy.model_management.is_amd():
                try:
                    props = torch.cuda.get_device_properties(comfy.model_management.get_torch_device())
                    if getattr(props, "gcnArchName", "").split(":")[0] == "gfx1151":
                        SDPA_KV_L2_BYTES = max(0, int(getattr(props, "L2_cache_size", 0) or 0))
                except (AttributeError, RuntimeError, TypeError, ValueError) as error:
                    logging.debug("Could not read Radeon SDPA cache size: %s", error)
                if SDPA_KV_L2_BYTES:
                    logging.info("Radeon gfx1151 SDPA layout optimization available (L2: %d bytes)", SDPA_KV_L2_BYTES)

'''

_COPY_STRIDED_KV = b'''                if SDPA_KV_L2_BYTES and k.device.type == "cuda":
                    # On gfx1151, AOTriton benefits from contiguous K/V once the
                    # strided rows for one attention head exceed the L2 cache.
                    strided_bytes = sum(t.shape[-2] * t.shape[-1] * t.element_size()
                                        for t in (k, v) if not t.is_contiguous())
                    if strided_bytes > SDPA_KV_L2_BYTES:
                        k, v = k.contiguous(), v.contiguous()
'''


def prepare_rocm_sdpa(core: Path) -> bool:
    """Patch only the known source, atomically. Re-extract an unknown private core."""
    source = core / "comfy" / "ops.py"
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest == _PATCHED_SHA256:
        return True
    if digest != _UPSTREAM_SHA256:
        return False
    patched = data.replace(_SDPA_DEF, _CACHE_PROBE + _SDPA_DEF).replace(_SDPA_CALL, _COPY_STRIDED_KV + _SDPA_CALL)
    if hashlib.sha256(patched).hexdigest() != _PATCHED_SHA256:
        raise ValueError("Unexpected Radeon SDPA backport for the bundled ComfyUI core.")
    with TemporaryDirectory(dir=source.parent, prefix=".ltx-sdpa-") as temporary:
        staged = Path(temporary) / source.name
        staged.write_bytes(patched)
        staged.replace(source)
    return True
