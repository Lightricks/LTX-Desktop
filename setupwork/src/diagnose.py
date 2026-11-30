"""Exercise the installed GPU or API runtime using temporary app data."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
from statistics import median
from time import perf_counter

# The isolated Windows interpreter omits the script directory from sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_selection import child_environment, read_selection


def probe(application):
    backend = application / "resources/backend"
    sys.path.insert(0, str(backend))
    # Match the Electron launcher and let the backend perform its actual GPU checks.
    selected = os.environ["LTX_GPU_RUNTIME"]
    print(f"Starting the backend with the installed {selected} runtime...", flush=True)
    import ltx2_server
    from transformers import PreTrainedModel, ProcessorMixin
    from ltx_core.text_encoders.gemma import LTXGemmaTextEncoder
    import ltx_pipelines.ic_lora
    if selected == "rocm":
        # These modules exercise the AMD single-process torch compatibility patches.
        import diffusers.hooks.context_parallel
        import diffusers.models._modeling_parallel
    import av
    import torchaudio
    import torchvision

    if not callable(ltx2_server.app):
        raise RuntimeError("The backend did not create its FastAPI application.")
    import torch
    from runtime_config.accelerator import accelerator_backend

    actual = accelerator_backend()
    expected = "cpu" if selected == "api" else selected
    if actual != expected:
        raise RuntimeError(f"Selected {selected} runtime, but PyTorch reports {actual}.")
    if selected == "cuda":
        device = torch.device("cuda", 0)
        with torch.inference_mode():
            x = torch.ones((8, 8), device=device, dtype=torch.float16)
            product = x @ x
            if product.device != device or not bool((product == 8).all().item()):
                raise RuntimeError("NVIDIA GPU matrix multiplication returned an incorrect result.")
    if selected != "api":
        props = torch.cuda.get_device_properties(0)
        arch = getattr(props, "gcnArchName", "") if selected == "rocm" else ""
        architecture = f", {arch}" if arch else ""
        print(f"Active GPU: {props.name}{architecture}, {props.total_memory / 2**30:.1f} GiB, PyTorch {torch.__version__}")
    print(f"PASS: {selected} runtime, video pipeline imports and backend initialization.")


def time_native_kernels(application):
    """Compare the installed native operations on the selected GPU without loading weights."""
    if os.environ.get("LTX_GPU_RUNTIME") != "rocm":
        raise RuntimeError("Native Radeon timing requires a Windows ROCm installation.")
    sys.path.insert(0, str(application / "resources/backend"))
    from server_utils.win_dll_search import remove_cwd_from_dll_search_path
    remove_cwd_from_dll_search_path()
    import torch
    import logging
    from ltx_core.model.transformer.attention import RadeonSdpaAttention
    from ltx_core.model.video_vae.transformer.fallback_na.eager import _na3d, na3d

    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    if not torch.version.hip or getattr(props, "gcnArchName", "").split(":")[0] != "gfx1151":
        raise RuntimeError(f"The selected GPU is {props.name}. This comparison requires gfx1151.")
    print(f"{props.name} | torch {torch.__version__} | HIP {torch.version.hip}", flush=True)
    logging.basicConfig(level=logging.INFO)
    generator = torch.Generator().manual_seed(304)

    def inputs(shape):
        return tuple(torch.randn(shape, generator=generator, dtype=torch.bfloat16).to(device) for _ in range(3))

    def compare(label, reference, current):
        expected, actual = reference(), current()
        if not torch.isfinite(expected).all().item() or not torch.isfinite(actual).all().item():
            raise ValueError(f"{label} produced non-finite output.")
        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.02)
        times = [[], []]
        for trial in range(4):
            for index in ((0, 1) if trial % 2 == 0 else (1, 0)):
                torch.cuda.synchronize(device)
                start = perf_counter()
                (reference, current)[index]()
                torch.cuda.synchronize(device)
                times[index].append(1000 * (perf_counter() - start))
        old, new = map(median, times)
        print(f"{label}: reference {old:.1f} ms, installed {new:.1f} ms, "
              f"{old/new:.2f}x. Outputs agree within BF16 tolerance.", flush=True)

    class ReferenceAttention(RadeonSdpaAttention):
        def _packed_score_limit(self, q, k, v):
            return 0

    with torch.inference_mode():
        # Multiple query tiles in the original implementation, within a short GPU test.
        heads = 8
        q, k, v = inputs((1, 3072, heads * 64))
        original, installed = ReferenceAttention(), RadeonSdpaAttention()
        compare("Native denoiser attention", lambda: original(q, k, v, heads),
                lambda: installed(q, k, v, heads))
        q, k, v = inputs((1, 10, 18, 18, 8, 32))
        kernel = (3, 7, 7)
        compare("DiffVAE neighborhood attention", lambda: _na3d(q, k, v, kernel, compact_queries=False),
                lambda: na3d(q, k, v, kernel))
    print("Timings are for synthetic attention calls. A full video also includes model loading and other stages.")


def diagnose(application, native_timing=False):
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetConsoleTitleW("LTX Desktop - AMD 395 MAX Diagnostics")
    local = Path(os.environ["LOCALAPPDATA"])
    logs = local / "LTXDesktopAMD/logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / ("native-radeon-timing.txt" if native_timing else "gpu-diagnostic.txt")
    print(f"Diagnostic log: {log}", flush=True)
    with log.open("w", encoding="utf-8", buffering=1) as stream:
        def output(message):
            print(message, file=stream)
            print(message, flush=True)
        try:
            output("LTX Desktop - AMD 395 MAX Diagnostics")
            output(f"{datetime.now().isoformat(timespec='seconds')} | {sys.version} | {sys.executable}")
            # A fresh process both exercises real import order and releases SQLite/driver
            # handles before we remove the temporary data directory on Windows.
            selection = read_selection(application / "resources")
            output(f"Installed target: {selection['backend']} ({selection['deviceName']})")
            with tempfile.TemporaryDirectory(prefix="ltx-gpu-check-") as scratch:
                env = child_environment(selection)
                env.update(LTX_APP_DATA_DIR=scratch, LTX_ASSETS_DIR="",
                           LTX_DEV_MODE="0", LTX_ANALYTICS_SINK_URL="", LTX_ANALYTICS_TOKEN="",
                           BACKEND_DEBUG="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                           HF_HUB_DISABLE_TELEMETRY="1", LTX_PORT="41956", LTX_REMOTE_PORT="41957")
                command = [sys.executable, "-u", "-X", "utf8", str(Path(__file__).resolve()),
                           "--probe", "--application", str(application)]
                if native_timing:
                    command.append("--native-timing")
                with subprocess.Popen(command, env=env, cwd=application / "resources/backend",
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, encoding="utf-8", errors="replace") as child:
                    for line in child.stdout:
                        output(line.rstrip())
                    code = child.wait()
                if code:
                    output(f"FAIL: Backend diagnostic process exited with code {code}.")
                return int(code != 0)
        except Exception:
            output(traceback.format_exc())
            return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--application", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--native-timing", action="store_true", help="Time native Radeon attention without model downloads.")
    args = parser.parse_args()
    if args.probe:
        if args.native_timing:
            time_native_kernels(args.application.resolve())
        else:
            probe(args.application.resolve())
    else:
        sys.exit(diagnose(args.application.resolve(), args.native_timing))
