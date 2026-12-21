# LTX-2 1.6.3 upgrade: analysis and decisions

This document records the move from `ltx-core` and `ltx-pipelines` v1.6.0 to v1.6.3
(release notes: <https://github.com/Lightricks/LTX-2/releases/tag/v1.6.3>). Version 1.6.3 includes 1.6.1 and 1.6.2.
The manual checks are at the end of this document. The 1.6.0 test plan (`docs/ltx-2-1-6-0-manual-test-plan.md`) still applies to the loader.

## What changed in Desktop

| Area | Change |
| --- | --- |
| Pins | `backend/pyproject.toml` pins `ltx-core==1.6.3`, `ltx-pipelines==1.6.3`, tag `v1.6.3`, and the two `dependency-metadata` versions. |
| Lock | `backend/uv.lock` has the new version and commit `c3a7efb18256cba2d76cc32f5b47811d7c9ad642`. No other dependency changed. |
| A2V | `DistilledA2VPipeline` passes `num_frames` to `images_for_chunk` and `image_conditionings_for_chunk`, as upstream `a2vid_two_stage.py` does. |
| Layout to Render (tiled IC-LoRA) | The look still at frame -1 goes through upstream `image_conditionings_for_chunk` with `OutOfClipGuideRepeat.PER_CHUNK`. Every window gets the still, as before. The token order stays `[frame images, reference video, still]`. |
| IC-LoRA wrapper | `LTXIcLoraPipeline._run_inference` passes `out_of_clip_guides=PER_CHUNK`. `PipelineKwargs` has the new field. |
| Transformer cache | `inference/transformer_residency.py` replaces the `diffusion_stage_cache` monkey-patch. It uses upstream `DiffusionStage.with_active_weights` and `release_transformer`. |
| MSR | No pipeline change. `msr_validation.py` has a new `--residency on|off` option. |
| IC-LoRA sampler | New catalog setting `default_settings.sampler` (`euler` or `euler_ancestral`). Layout to Render uses `euler_ancestral`, as ltxv-api does. See "IC-LoRA additions". |
| IC-LoRA source audio | A recipe with the catalog setting `condition_on_source_audio` (only Layout to Render) and `audio_mode: "source"` uses a source track that covers the clip as frozen audio conditioning on every stage. Other `"source"` recipes still mux the track. |
| IC-LoRA residency | A two-stage IC-LoRA or MSR job with a full load on CUDA keeps one transformer for both stages, also with the setting off. |
| IC-LoRA frame rate | The encode no longer rounds the frame rate. It used `round(frame_rate)`, so a 29.97 fps clip played at 30 fps. |
| Image pipeline eviction | An evicted Z-Image pipeline is dropped, not parked in RAM. The CPU slot (`CpuSlot`) is removed. See "Image pipeline eviction". |
| Patches | `diffusion_stage_cache` is deleted. All other patches stay. Version comments say 1.6.3. |

## Upstream API map

| 1.6.0 | 1.6.3 |
| --- | --- |
| `images_for_chunk(chunk, images)` | `images_for_chunk(chunk, images, num_frames, out_of_clip_guides=ONCE)` |
| `image_conditionings_for_chunk(chunk, images, video_encoder)` | `image_conditionings_for_chunk(chunk, *, images, num_frames, video_encoder, out_of_clip_guides=ONCE)` |
| `assert_image_frames_in_clip` rejects every binding outside the clip | It skips `ImageGuide`. Only `ImageReplace` must lie inside the clip. |
| `ICLoraPipeline.__call__` / `stream_chunks` / `_prepare_run` | New keyword `out_of_clip_guides` (default `ONCE`). `_ICLoraRunContext.out_of_clip_guides`. |
| `ModelBuilder.keeps_gpu_resident_weights` | Removed. Desktop never read it. |
| No shared transformer between stage calls | `DiffusionStage.with_active_weights(dict)` and `release_transformer()` |
| CUDA-graph compile accepted a `StreamingBuilder` | CUDA-graph compile needs `active_weights` on CUDA. A `StreamingBuilder` raises `ValueError`. Desktop uses the default `CompilationConfig()` (no CUDA graphs), so this does not apply. |
| `get_timestep_embedding` computes in float32 | It promotes to the timestep dtype. Desktop passes float32 sigmas, so the result is the same. |

## Behavior change: a guide outside the clip

In 1.6.3, an `ImageGuide` may sit before frame 0 or after the last frame. The Fast, A2V and skip-stage-2 paths no longer fail for such a guide.

- The request layer (`keyframe_request.py`) still checks the range of user keyframes. No user path sends a guide outside the clip to these pipelines.
- `ImageReplace` outside the clip still fails. The tests for skip-stage-2 and A2V now use a replace binding.
- `LTXIcLoraPipeline.generate` keeps its guard: a negative-frame still needs the IC-LoRA on stage 2. Without the guard, upstream feeds the still to a stage without the IC-LoRA as a plain guide. The LoRA was not trained for that.
- Layout to Render must use `PER_CHUNK`. With the upstream default `ONCE`, only the first window gets the still, and the look fades in later windows.

## Transformer residency (replaces `diffusion_stage_cache`)

Decisions:

- Keep the Settings toggle "Diffusion stage cache" and its key `diffusion_stage_cache_enabled` (default off). Only the implementation changes.
- Two-stage IC-LoRA and MSR jobs with a full load on CUDA turn residency on for themselves (see the last point below).
- An explicit `DIFFUSION_STAGE_CACHE_ENABLED=0` in the backend environment is a global kill switch. It turns residency off for every job and overrides both the Settings toggle and the job request. The log shows `Settings toggle refused`, `job request refused`, or `Settings toggle and job request refused` for the generation. An unset variable changes nothing: the Settings toggle or the job request decides.
- Do not enable CUDA-graph compile in this PR. 1.6.3 allows it with `active_weights`, but it needs its own measurement.

Lifetime, per generation:

1. `GenerationHandler.start_generation` pushes the setting with `set_enabled`, then calls `bind(gpu_slot.active_pipeline)`.
2. `bind` releases the previous binding. It walks the slot `.pipeline` chain (state, wrapper, upstream pipeline) and replaces each `stage` / `_diffusion_stage` with `stage.with_active_weights({} if enabled else None)`. Each owner gets one fresh dict.
3. Stage 1 fills the dict. Stage 2 reuses it, or rewrites only the weights that a LoRA switch touches (IC-LoRA, MSR). Copies made with `with_loras` share the dict.
4. `evict()` calls `release_transformer()` once for each filled dict and always calls `cleanup_memory()`. The queue runner, the direct generate path, the GPU lease, API generations and the DiffVAE decode call it.

Points to know:

- `bind` with residency on gives a plain builder one load unit per transformer block (`_loads_per_block`). A later bind with residency off takes that split off again, so a warm pipeline with residency off loads exactly as a cold one.
- `evict()` keeps the binding. A chunked run decodes a window and then builds the next window into the same dict, and the next `evict()` must free it again.
- `forget()` releases and drops the binding. `PipelinesHandler` calls it where the GPU slot drops a pipeline (unload, swap, evict for prompt enhancement or the budget retry). Without it, the record keeps the old pipeline's stages and its `ModelRegistry` alive until the next job.
- A streaming stage (CPU or disk offload) ignores the dict upstream. Residency is a no-op there.
- Logs, all tagged `[transformer-residency]`. Upstream logs no build or reuse, so `logged_stage_call` (run by the `diffusion_interrupt` wrapper of `DiffusionStage.__call__`) adds them:
  - `on for generation <id> (Settings toggle|requested by the job)` when a job starts with residency on.
  - `bound N stage(s)` at bind.
  - `stage builds the transformer into the resident dict`, then `stage built the resident transformer in X s; Y GiB resident`.
  - `stage reuses the resident transformer (Y GiB)`, then `stage ran on the resident transformer in X s; Y GiB resident`.
  - `stage streams its weights; residency does not apply`, then `stage streamed in X s; the resident dict stays empty`, for a streaming stage.
  - `released Y GiB of resident transformer weights` when a filled dict is freed.
- The IC-LoRA handler logs its per-job decision: `[ic-lora] resident transformer on|off (stages=..., load=..., device=...)`.
- The hardware budgets do not change. Residency holds one transformer per generation, the same as the old cache.
- IC-LoRA turns residency on for one job, with the setting off, when the job has two stages, the budget picks a full load, and the device is CUDA (`IcLoraHandler._resident_transformer`, `start_generation(resident_transformer=True)`). The full load needs 7 GiB of headroom (`_IC_LORA_FULL_HEADROOM_GIB`), and the decode evicts the transformer first. With residency, the transformer stays in VRAM while the spatial upsampler and the stage 2 reference encode run. Without it, upstream frees the transformer after stage 1. Manual check 6 measures this overlap.
- MSR uses the same gate (always two stages). Its full load needs the same 7 GiB of headroom on the generic full curve, so on an RTX 5090 (31.82 GiB) a 1024x576 MSR job loads in full and gets residency up to about 6 s (seq 25,344). At 8 s (seq 28,800) the full curve asks 25.0 + 7 GiB, and the job streams. 720p (1280x704) streams at every length. A Mac always streams.
- The `_generate_ic_lora` reload after preprocessing (a new load mode or tiling) cannot get a pipeline that `bind` did not see. The reload swaps the pipeline after `start_generation`, and `_ensure_no_running_generation` refuses that swap ("Generation already running; cannot swap pipelines"). This failure is older than this PR (it is on `main` too) and needs a separate fix.

## IC-LoRA additions

These come from a comparison with the ltxv-api IC-LoRA pipeline (ltx-2-internal).

- Sampler. `IcLoraSettings.sampler` is a catalog setting; a request cannot set it. With `euler_ancestral`, `TiledICLoraPipeline.stream_chunks` gives upstream an `AncestralStage` for the time it builds the chunk stream. Each `with_loras` call starts one stage and takes that stage's loop: noise seed `seed + 10000` on stage 1 and `seed + 20000` on stage 2, plus one for each chunk, as public `DistilledPipeline` does. The ancestral loop applies the conditioning mask again after it adds noise, so frozen tokens stay clean.
- Source audio. Only a recipe whose catalog `default_settings` sets `condition_on_source_audio: true` conditions on its track (Layout to Render, the recipe this was validated on). A request cannot set it. For such a recipe, `conditioning_audio` decodes the track and runs the upstream coverage check (`_validate_source_audio`). If the track covers the clip, the pipeline gets `audio=AudioInput(path)` and `refine_audio=False`. Every stage freezes the audio, upstream skips the audio decoder, and each chunk carries the source waveform. Otherwise (no track, or a track shorter than the clip) the old mux path runs. `TiledICLoraPipeline._decode_source_audio` makes the track stereo, because the audio VAE takes stereo only.
- Frame rate. `encode_segments_output` takes a float. Upstream turns it into `Fraction(fps).limit_denominator(1000)`. 30000/1001 has a denominator above 1000, so a 29.97 clip is written as 19001/634 (29.970032 fps). The drift is about 0.2 ms per hour; at 30 fps it was about 3.6 s per hour. An exact NTSC rate needs an upstream change.

## Patch decisions

| Patch or fork | Decision | Reason |
| --- | --- | --- |
| `diffusion_stage_cache` | Delete | `with_active_weights` replaces it. |
| `diffusion_interrupt` | Keep | `DiffusionStage.__call__` did not change. |
| `diffvae_decode_vram` | Keep | `VideoDecoder` did not change. It now calls `transformer_residency.evict()`. |
| `safetensors_metadata_fix`, `gemma_assets_positional_read`, `pinned_pool_fix`, `natten_libnatten_gate`, `nag_cross_attention` | Keep | Their target files did not change in 1.6.1 to 1.6.3. |
| Darwin `services/patches/*` | Keep | `streaming_transport.py` and `modality_tiling.py` did not change. |
| `DistilledPipelineWithSkipStage2._call_stage_1_only` | Keep | `DistilledPipeline.__call__` did not change. Only `_video_conditionings` changed, and the fork does not copy it. |
| `TiledICLoraPipeline._video_conditionings` | Keep, adapted | Re-diffed against upstream `ICLoraPipeline`. The still now uses the upstream chunk helper. |
| `MsrPipeline` | Keep | It calls `_prepare_run` with keywords and `images=[]`. It builds its own conditionings. |
| `AncestralStage` and `TiledICLoraPipeline.stream_chunks` | New | Public 1.6.3 `ICLoraPipeline` has no sampler setting. The hook needs one `with_loras` call per stage, in stage order. |
| `TiledICLoraPipeline._decode_source_audio` | New | Upstream encodes the track with its own channel count. A mono or 5.1 track must become stereo. |

## Manual checks

Run these on a CUDA card before the merge. The full RTX 5090 prompt is in the upgrade plan, section 9. Change that prompt as follows:

- Use `--residency on|off` where it says `--cache on|off`.
- "One build and one reuse" are the `stage builds ...` and `stage reuses ...` lines (see "Logs" above).
- A two-stage IC-LoRA or MSR job with a full load is resident also with the setting off. For every "cache off" run (check C3, and D3 against D2, and any run where the Settings toggle is saved on), start the backend with `DIFFUSION_STAGE_CACHE_ENABLED=0`. That turns residency off whatever the setting and the job ask, and the log shows `... refused for generation`.

1. Layout to Render, chunked (two or more windows, `[ic-lora] chunked:` in the log), with the look still. The look holds in every window. Compare with BASE (45 dB or more).
2. MSR with residency off and on (`msr_validation.py --residency off|on`). Same output. Less wall time with residency on. The script ignores the budget (`--offload none` by default), so use `--offload none` only for 1024x576 (or smaller) cases of 6 s or less, and `--offload cpu` for the others. That matches the app on a 32 GB card. A streamed case shows `stage streamed` lines and no saving.
3. Fast and IC-LoRA two-stage with the cache setting on. Same output as off (for IC-LoRA, "off" needs `DIFFUSION_STAGE_CACHE_ENABLED=0`). No paging. The reserved peak is not more than 1 GiB above off.
4. Cancel during stage 1 with the cache on, then start a new job at once. Reserved VRAM falls to the idle floor before the text encode. The new job passes.
5. The cache on with CPU offload (streaming). The job completes, and the log has no `released` line.
6. IC-LoRA two-stage with the cache setting off and a full load (a short clip on a 32 GB card). The log has `[ic-lora] resident transformer on`, `on for generation ... (requested by the job)`, one `bound` line, one build line, one reuse line, and one `released` line. Do check 3 for this job too: no paging, and the reserved peak is not more than 1 GiB above the same job with `DIFFUSION_STAGE_CACHE_ENABLED=0`. Record the reserved peak during the spatial upsample and the stage 2 reference encode: the transformer is resident there. Use the largest canvas and duration that the budget still loads in full.
7. Layout to Render with `euler_ancestral`. Compare it with the same seed on the old code and with an ltxv-api output. The look holds, and there is no added grain.
8. Layout to Render on a clip with speech or music. The output track is the source track, and the motion follows it. Do it again with a mono clip, and with a clip whose audio ends before the video (the log has `source audio muxed, not conditioned`).
9. A 29.97 fps clip through any video IC-LoRA. `ffprobe` shows `19001/634` (not `30/1`), and the output length equals the source length.

## Image pipeline eviction

`PipelinesHandler` evicts the GPU slot before a pipeline swap, prompt enhancement, or the budget retry. Before this PR, an evicted Z-Image pipeline was moved to CPU and kept in the CPU slot, and the next image job moved it back.

- Now every evicted pipeline is dropped, Z-Image included. The CPU slot, its restore branch, and its invariant are removed.
- Trade-off: RAM for reload time. A parked Z-Image sat in RAM under the next video job. On a 48 GB Mac, `smoke_t2i` then `smoke_t2v_270p` raised swap by 6.1 GB; with the drop, 0.4 GB. An image job after a video job now reads Z-Image from disk again. On an RTX 5090 that was 24.8 s after video jobs against 35.7 s cold, because the OS file cache still held the weights.
- Open, not fixed here: on CUDA, the dropped Z-Image does not give back its host RAM (it runs with `enable_model_cpu_offload()`). Backend private memory stays about 30 GB higher after a T2I job.

## Packaging

- `uv.lock` changes, so the Python deps hash changes. Windows and Linux users download a new Python environment on first start.
- Build and upload the archive for the new hash before the release (`electron/python-setup.ts`, `scripts/prepare-python.*`).
- Developers run `uv sync --extra desktop` in `backend/` after they pull.

## Follow-ups (not in this PR)

- CUDA-graph compile (`mode="reduce-overhead"` or `capture=True`) with residency on. Measure it on a 32 GB card first.
- Remove the toggle and make residency the default, if the 5090 checks pass on Windows and Linux.
