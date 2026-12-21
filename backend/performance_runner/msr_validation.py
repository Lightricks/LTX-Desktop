"""Run the Licon MSR Validation-V2 cases on a local GPU, without the app UI.

Each case folder holds subject images (01, 02), a scene image (03), optional voice clips
(01.mp3, 02.mp3), an English prompt file and the authors' result (V2.mp4). The runner builds
the app's MSR pipeline from the app's downloaded LTX-2.5 models, runs each case, writes the
result, a side-by-side with V2.mp4 (when ffmpeg is on PATH) and one JSON line of timings and
peak memory per case.

    cd backend
    uv run python performance_runner/msr_validation.py \
        --models-dir "<app data>/models" --download --out ../msr-validation
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO_ID = "LiconStudio/LTX-2.5-Multiple-Subject-Reference"
LORA_FILENAME = "LTX-2.5-Licon-MSR-V2.safetensors"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".jfif", ".webp")
_DESCRIPTION_LINE = re.compile(r"^(Image|Audio)\s*\d+\s*:", re.IGNORECASE)

logger = logging.getLogger("msr-validation")


def parse_prompt(text: str) -> tuple[str, list[str]]:
    """``Image N:`` / ``Audio N:`` lines are the descriptions. The rest is the script, by paragraph."""
    descriptions: list[str] = []
    script_lines: list[str] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        if _DESCRIPTION_LINE.match(line.strip()):
            descriptions.append(line.strip())
        else:
            script_lines.append(line)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", "\n".join(script_lines)) if p.strip()]
    return "\n\n".join(descriptions), paragraphs


def _one(folder: Path, stem: str, suffixes: tuple[str, ...]) -> Path | None:
    for suffix in suffixes:
        candidate = folder / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def _english_prompt(folder: Path) -> Path:
    for path in sorted(folder.glob("prompt*.txt")):
        name = path.name.lower()
        if "en" in name.replace("prompt", "") and "cn" not in name:
            return path
    raise FileNotFoundError(f"No English prompt file in {folder}")


def _reference_video(path: Path) -> tuple[int, int, int, float] | None:
    import cv2

    if not path.exists():
        return None
    cap = cv2.VideoCapture(str(path))
    try:
        return (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            float(cap.get(cv2.CAP_PROP_FPS)),
        )
    finally:
        cap.release()


def _snap_frames(frames: int) -> int:
    return max(9, (frames - 1) // 8 * 8 + 1)


def _download(dest: Path) -> tuple[Path, Path]:
    from huggingface_hub import snapshot_download

    root = Path(
        snapshot_download(
            REPO_ID, allow_patterns=[LORA_FILENAME, "Validation-V2/*"], local_dir=str(dest)
        )
    )
    return root / LORA_FILENAME, root / "Validation-V2"


def _build_pipeline(args: argparse.Namespace, lora_path: Path):  # noqa: ANN202
    import torch
    from ltx_core.loader import LoraPathStrengthAndSDOps
    from ltx_core.loader.sd_ops import LTXV_LORA_COMFY_RENAMING_MAP
    from ltx_core.quantization.fp8_cast import build_policy as build_fp8_cast_policy
    from ltx_pipelines.utils.types import OffloadMode

    from inference.common import build_model_paths
    from inference.device import device_supports_fp8
    from inference.msr.checkpoint import load_msr_checkpoint
    from inference.msr.pipeline import MsrPipeline
    from runtime_config.ltx_runtime_paths import resolve_ltx_runtime_paths
    from runtime_config.model_download_specs import get_existing_cp_path, get_ltx_model_spec

    models_dir = Path(args.models_dir)
    gemma_root = str(get_existing_cp_path(models_dir, get_ltx_model_spec(args.model_id).text_encoder_cp))
    paths = resolve_ltx_runtime_paths(models_dir, args.model_id, gemma_root=gemma_root, use_conv_vae=args.conv_vae)
    device = torch.device(args.device)
    return MsrPipeline(
        model_paths=build_model_paths(
            paths.checkpoint_path,
            paths.gemma_root,
            video_vae_path=paths.video_vae_path,
            audio_vae_path=paths.audio_vae_path,
            duration_head_path=paths.duration_head_path,
        ),
        checkpoint=load_msr_checkpoint(lora_path),
        spatial_upsampler_path=paths.upsampler_path,
        loras=[LoraPathStrengthAndSDOps(str(lora_path), args.strength, LTXV_LORA_COMFY_RENAMING_MAP)],
        device=device,
        quantization=build_fp8_cast_policy(paths.checkpoint_path) if device_supports_fp8(device) else None,
        offload_mode=OffloadMode(args.offload),
    )


def _run_case(pipeline, folder: Path, args: argparse.Namespace, out_dir: Path) -> dict[str, object]:  # noqa: ANN001
    import torch

    from inference.common import auto_tiling_config, encode_segments_output, video_chunks_number
    from inference.msr.msr_pipeline_protocol import MsrInputs
    from inference.msr.prompt_relay import SEGMENT_SEPARATOR

    descriptions, paragraphs = parse_prompt(_english_prompt(folder).read_text(encoding="utf-8"))
    joiner = f" {SEGMENT_SEPARATOR} " if args.relay == "paragraphs" else "\n\n"
    subjects = [p for p in (_one(folder, "01", IMAGE_SUFFIXES), _one(folder, "02", IMAGE_SUFFIXES)) if p]
    audio = {slot: folder / f"0{slot}.mp3" for slot in (1, 2) if (folder / f"0{slot}.mp3").exists()}
    request = MsrInputs(
        descriptions=descriptions,
        script=joiner.join(paragraphs),
        subjects=[str(p) for p in subjects],
        scene=str(scene) if (scene := _one(folder, "03", IMAGE_SUFFIXES)) else None,
        audio_refs={slot: str(path) for slot, path in audio.items()},
        relay_min_segments=1 if args.relay == "single" else 2,
    )
    reference = _reference_video(folder / "V2.mp4")
    fps = args.fps or (round(reference[3]) if reference else 24)
    seconds = args.seconds or ((reference[2] / reference[3]) if reference else 15.0)
    frames = _snap_frames(round(seconds * fps))
    width, height = (int(v) for v in args.size.lower().split("x"))
    output = out_dir / f"{folder.name}-{args.relay}.mp4"
    cuda = torch.cuda.is_available() and args.device.startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    with torch.inference_mode():
        segments, num_frames, tiling = pipeline.stream_msr(
            request, seed=args.seed, height=height, width=width,
            num_frames=frames, frame_rate=float(fps), tiling_config=auto_tiling_config(),
        )
        encode_segments_output(
            segments, fps=fps, output_path=str(output),
            video_chunks_number_value=video_chunks_number(num_frames, tiling),
        )
    record: dict[str, object] = {
        "case": folder.name, "relay": args.relay, "segments": len(paragraphs) if args.relay == "paragraphs" else 1,
        "subjects": len(subjects), "scene": request.scene is not None, "audio_refs": sorted(audio),
        "size": f"{width}x{height}", "frames": num_frames, "fps": fps, "seed": args.seed,
        "seconds_wall": round(time.monotonic() - started, 1), "output": str(output),
    }
    if cuda:
        record["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        record["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    if shutil.which("ffmpeg") and (folder / "V2.mp4").exists():
        compare = out_dir / f"{folder.name}-{args.relay}-vs-V2.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(folder / "V2.mp4"), "-i", str(output),
             "-filter_complex", "[0:v]scale=-2:480[a];[1:v]scale=-2:480[b];[a][b]hstack=inputs=2[v]",
             "-map", "[v]", "-map", "1:a?", "-shortest", str(compare)],
            check=False,
        )
        record["compare"] = str(compare)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-dir", required=True, help="The app models folder (<LTX_APP_DATA_DIR>/models).")
    parser.add_argument("--model-id", default="ltx-2.5-22b-distilled")
    parser.add_argument("--download", action="store_true", help="Fetch the LoRA and Validation-V2 into --cache.")
    parser.add_argument("--cache", default="msr-cache")
    parser.add_argument("--lora", help="The MSR V2 LoRA file. Default: from --cache.")
    parser.add_argument("--cases-dir", help="The Validation-V2 folder. Default: from --cache.")
    parser.add_argument("--cases", default="", help="Comma list, e.g. 01,07. Default: every case.")
    parser.add_argument("--out", default="msr-validation")
    parser.add_argument("--relay", choices=("off", "single", "paragraphs"), default="off",
                        help="off: the script is one segment and gets no bias. "
                             "single: one segment with the edge bias of the authors' node. "
                             "paragraphs: each paragraph is a Prompt Relay segment.")
    parser.add_argument("--size", default="1280x704", help="Output WxH. Stage 1 runs at half. Must divide by 64.")
    parser.add_argument("--seconds", type=float, default=0.0, help="Default: the length of V2.mp4.")
    parser.add_argument("--fps", type=int, default=0, help="Default: the rate of V2.mp4.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--offload", choices=("none", "cpu", "disk"), default="none")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--conv-vae", action="store_true", help="Use the 2.5 conv VAE instead of DiffVAE.")
    parser.add_argument("--residency", choices=("off", "on"), default="off",
                        help="on: stage 2 reuses the stage 1 transformer within a case, like the app's "
                             "'Diffusion stage cache' setting. Released before the decode and when the next case starts.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    from inference import transformer_residency
    from inference.apply_patches import apply_patches

    apply_patches()
    transformer_residency.set_enabled(args.residency == "on")
    if args.download:
        lora_path, cases_dir = _download(Path(args.cache))
    else:
        lora_path, cases_dir = Path(args.cache) / LORA_FILENAME, Path(args.cache) / "Validation-V2"
    lora_path = Path(args.lora) if args.lora else lora_path
    cases_dir = Path(args.cases_dir) if args.cases_dir else cases_dir
    wanted = {c.strip() for c in args.cases.split(",") if c.strip()}
    folders = [f for f in sorted(cases_dir.iterdir()) if f.is_dir() and (not wanted or f.name in wanted)]
    if not folders:
        logger.error("No case folders in %s", cases_dir)
        return 2
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = _build_pipeline(args, lora_path)
    failures = 0
    with open(out_dir / "results.jsonl", "a", encoding="utf-8") as results:
        for folder in folders:
            logger.info("case %s", folder.name)
            try:
                # Also frees the transformer the previous case kept, failed or not.
                transformer_residency.bind(pipeline)
                record = _run_case(pipeline, folder, args, out_dir) | {"residency": args.residency}
            except Exception as exc:  # one failing case must not stop the sweep
                logger.error("case %s failed: %s: %s", folder.name, type(exc).__name__, exc)
                record = {
                    "case": folder.name,
                    "relay": args.relay,
                    "residency": args.residency,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                failures += 1
            results.write(json.dumps(record) + "\n")
            results.flush()
            logger.info("%s", record)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
