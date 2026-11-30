r"""Time the installed Radeon worker's SDPA layout fix using synthetic tensors.

From the extracted source root, run in Windows PowerShell:

    & "$env:LOCALAPPDATA\Programs\LTXDesktopAMD\application\resources\python\python.exe" -I -B .\checks\check_gfx1151_sdpa.py

Prepare and start the updated LTX-managed engine once, then close the app.
The check uses the installed core and GPU selection without loading models.
"""

import argparse
import logging
import os
from pathlib import Path
import site
import statistics
import sys
import time
from unittest.mock import patch


def exercise(torch, ops, device, l2_bytes):
    # More than one head gives token-major K/V a non-contiguous head stride.
    # Keep Q short to bound workspace even if PyTorch falls back to math SDPA.
    heads, width, queries = 8, 128, 512
    dtype = torch.bfloat16
    keys = max(8192, (l2_bytes // (2 * width * dtype.itemsize * 256) + 1) * 256)
    if keys > 16384:
        raise SystemExit("The reported L2 cache exceeds the size supported by this small test.")
    generator = torch.Generator().manual_seed(41275)

    def strided_tensor(length):
        return torch.randn((1, length, heads, width), generator=generator, dtype=dtype).to(device).transpose(1, 2)

    q, k, v = (strided_tensor(length) for length in (queries, keys, keys))
    sdpa = ops.scaled_dot_product_attention
    functional = torch.nn.functional
    original = functional.scaled_dot_product_attention
    print(f"Testing {heads} heads, {queries} queries, {keys} keys, BF16, L2 {l2_bytes:,} bytes.", flush=True)
    with torch.inference_mode():
        # Observe the inputs to the real backend before measuring with no observer.
        outputs = []
        for threshold in (0, l2_bytes):
            with patch.object(ops, "SDPA_KV_L2_BYTES", threshold):
                with patch.object(functional, "scaled_dot_product_attention", wraps=original) as observed:
                    outputs.append(sdpa(q, k, v))
                    observed.assert_called_once()
                    actual_k, actual_v = observed.call_args.args[1:3]
                    if any(t.is_contiguous() != bool(threshold) for t in (actual_k, actual_v)):
                        raise RuntimeError("The installed wrapper did not dispatch the expected K/V layout.")
        torch.testing.assert_close(outputs[0], outputs[1], rtol=0.01, atol=0.001)
        if not all(t.isfinite().all().item() for t in outputs):
            raise RuntimeError("The synthetic attention produced non-finite output.")
        print(f"PASS: verified K/V dispatch and numerical agreement (bit-identical: {torch.equal(*outputs)}).")
        timings = {0: [], l2_bytes: []}
        for trial in range(4):
            for threshold in ((0, l2_bytes) if trial % 2 == 0 else (l2_bytes, 0)):
                with patch.object(ops, "SDPA_KV_L2_BYTES", threshold):
                    torch.cuda.synchronize(device)
                    start = time.perf_counter()
                    sdpa(q, k, v)
                    torch.cuda.synchronize(device)
                    timings[threshold].append(1000 * (time.perf_counter() - start))
    stock, optimized = (statistics.median(timings[key]) for key in (0, l2_bytes))
    print(f"Median of four warm runs: stock {stock:.2f} ms, optimized {optimized:.2f} ms "
          f"(stock / optimized = {stock / optimized:.2f}x). These timings cover one synthetic attention call.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine-root", type=Path, help="Override the default Windows managed-comfy data folder.")
    args = parser.parse_args()
    if sys.platform != "win32":
        raise SystemExit("Run this check with the Windows LTX Desktop Radeon interpreter.")
    resources = Path(sys.executable).resolve().parents[1]
    if not (resources / "gpu-runtime.json").is_file():
        raise SystemExit("Use the installed LTX Desktop application/resources/python/python.exe interpreter.")
    sys.path[:0] = [str(resources / "backend"), str(resources.parent)]
    from gpu_selection import child_environment, read_selection
    from server_utils.win_dll_search import remove_cwd_from_dll_search_path
    remove_cwd_from_dll_search_path()
    selection = read_selection(resources)
    if selection["backend"] != "rocm":
        raise SystemExit(f"The Windows installer selected {selection['backend']}. This check requires Radeon ROCm.")
    env = child_environment(selection)
    os.environ.clear()
    os.environ.update(env)
    from services.amd_comfy_provision import ManagedComfyLayout, private_comfy_command
    root = args.engine_root or Path(os.environ["LOCALAPPDATA"]) / "LTXDesktopAMD" / "managed-comfy"
    layout = ManagedComfyLayout(root, resources, "rocm")
    command, env, cwd = private_comfy_command(layout, 8188)
    os.environ.clear()
    os.environ.update(env)
    os.chdir(cwd)
    sys.argv = [str(layout.main_py), *command[command.index(str(layout.extra_packages)) + 1:]]
    sys.path[:0] = [str(layout.core_dir), str(layout.extra_packages)]
    site.addsitedir(str(layout.extra_packages))
    logging.basicConfig(level=logging.INFO)
    import comfy.options
    comfy.options.enable_args_parsing()
    import torch
    from comfy import model_management, ops
    from comfy.ldm.modules import attention
    device = model_management.get_torch_device()
    if not torch.version.hip or device.type != "cuda":
        raise SystemExit("The private worker did not select a HIP GPU.")
    props = torch.cuda.get_device_properties(device)
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx1151":
        raise SystemExit(f"The selected GPU is {props.name}. The backport targets gfx1151.")
    if attention.optimized_attention is not attention.attention_pytorch:
        raise SystemExit("The worker selected a different attention backend. The Radeon SDPA backport is inactive.")
    l2_bytes = getattr(ops, "SDPA_KV_L2_BYTES", 0)
    if not l2_bytes:
        raise SystemExit("The SDPA backport is inactive. Prepare the updated private engine and check its worker log.")
    print(f"{props.name}, PyTorch {torch.__version__}, HIP {torch.version.hip}", flush=True)
    exercise(torch, ops, device, l2_bytes)


if __name__ == "__main__":
    main()
