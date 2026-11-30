"""Allocator policy must run before the first torch import, including source launches."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
_ALLOC_KEYS = ("PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")


@pytest.mark.parametrize(("platform", "settings", "expected"), [
    ("win32", {"LTX_GPU_RUNTIME": "rocm"}, {}),
    ("win32", {"LTX_REQUIRE_ROCM": "1"}, {}),
    ("win32", {}, {}),
    ("win32", {"LTX_GPU_RUNTIME": "api"}, {}),
    ("win32", {"LTX_GPU_RUNTIME": "cuda"}, {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}),
    ("linux", {}, {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}),
    *(("win32", {"LTX_GPU_RUNTIME": "cuda", key: "max_split_size_mb:128"}, {key: "max_split_size_mb:128"})
      for key in _ALLOC_KEYS),
])
def test_default_allocator_import(platform, settings, expected):
    env = dict(os.environ)
    for key in (*_ALLOC_KEYS, "LTX_GPU_RUNTIME", "LTX_REQUIRE_ROCM"):
        env.pop(key, None)
    env.update(settings)
    code = f"""
import os, sys
sys.platform = {platform!r}
sys.path.insert(0, {str(_BACKEND)!r})
import inference
assert 'torch' not in sys.modules
assert {{k: os.environ[k] for k in {_ALLOC_KEYS!r} if k in os.environ}} == {expected!r}
"""
    subprocess.run([sys.executable, "-IS", "-c", code], env=env, check=True)
