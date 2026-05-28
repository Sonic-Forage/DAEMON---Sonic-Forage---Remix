# Stable Audio 3 Integration Manual

**Branch**: `feature/stable-audio-3-integration`  
**Status**: Planning + Initial Setup Complete (Plan + Manual added)  
**Goal**: Add a lightweight, GPU-optimized version of Stability AI's Stable Audio 3 as an optional backend in DEMON.

## Overview
This integration adds `backend="stable_audio_3"` support to the DEMON engine. It focuses on **inference only** (text-to-audio), with heavy optimizations for lower VRAM and faster generation:
- Quantization (int8/FP8)
- TensorRT export + refit
- Streaming ring-buffer adapter (matches existing `StreamPipeline`)
- VAE windowing and dynamic batching
- Custom wrapper for IP protection (no full upstream code/weights committed)

**Supported models (optimized for small GPUs)**: `small`, `small-sfx`, `medium` (all v3.0). Auto-downloads from Hugging Face on first use. Full Windows compatibility.

See `PLAN_STABLE_AUDIO_3.md` for the complete technical plan, critical files, code reuse, and verification steps.
See `STABLE_AUDIO_3_REVIEW.md` for the detailed compatibility audit (no blockers found).

## Setup Instructions

1. **Checkout the branch**
   ```bash
   cd Z:\M0DD1NG\Git-Repos\DAEMON---Sonic-Forage---Remix
   git checkout feature/stable-audio-3-integration
   ```

2. **Install dependencies**
   ```bash
   uv sync
   # Additional deps (if needed after implementation):
   # uv add diffusers transformers torchao  # quantization/TRT helpers
   ```

3. **Download Model Weights** (HF cache — never commit)
   ```bash
   # Will be handled automatically by the wrapper once implemented
   # Expected path: ~/.cache/huggingface/hub/models--stabilityai--stable-audio-3-*
   ```

4. **Build TRT Engines** (for maximum speed / lowest VRAM)
   ```bash
   # After implementation:
   uv run python -m acestep.engine.trt.build --backend stable_audio_3 --duration 60
   ```

5. **Run with Stable Audio 3 Backend**
   ```bash
   # Example (once implemented)
   uv run python examples/text_to_music.py \
     --backend stable_audio_3 \
     --prompt "epic orchestral cyberpunk chase scene" \
     --duration 30 \
     --accel tensorrt \
     --vae-accel tensorrt
   ```

   Web demo:
   ```bash
   uv run python -m demos.realtime_motion_graph_web.run -- --backend stable_audio_3 --accel tensorrt
   ```

## Configuration Options (planned)
- `backend="stable_audio_3"` in `Session(...)`
- Quantization level (`fp16`, `int8`, `fp8`)
- TRT vs compile vs eager
- VAE window size (for streaming)
- LoRA support (via our existing hot-swap system)
- Custom conditioning curves (reuses existing node system)

## Low-GPU Windows Configuration (Your Hardware)
For small GPUs, the integration prioritizes the three requested variants:

| Model              | Recommended GPU | VRAM Target (30s) | Use Case                  |
|--------------------|-----------------|-------------------|---------------------------|
| `small`            | 6-10 GB        | 6-9 GB            | General music / default   |
| `small-sfx`        | 6-10 GB        | 5-8 GB            | Short effects & clips     |
| `medium` + quant   | 10-14 GB       | 10-13 GB          | Higher quality (with opts)|

**Windows auto-download**:
- Models are fetched automatically via `huggingface_hub` into your `ACESTEP_MODELS_DIR` (defaults to `~/.daydream-scope/models/demon/checkpoints/`).
- No manual download needed. First run on Windows (PowerShell) will pull the correct files.
- Set `ACESTEP_MODELS_DIR=Z:\path\to\models` if you want a custom location.

**Recommended launch flags for small GPU**:
```bash
uv run python examples/text_to_music.py \
  --backend stable_audio_3 \
  --sa3-model small \
  --quant int8 \
  --vae-window 3.0 \
  --accel tensorrt
```

## Performance Targets
- VRAM: <12 GB for 30s+ audio (via quantization + windowing)
- Speed: >5 generations/second (TRT + streaming)
- Quality: Competitive with or better than current ACE-Step turbo

## Development Notes
- All changes stay on this branch until reviewed.
- IP protection: Weights loaded dynamically from Hugging Face cache. Upstream code is wrapped/abstracted.
- Testing: Use `tests/test_session.py` and `examples/` scripts. Compare against baseline with `--backend acestep`.
- Next: Implement `acestep/engine/stable_audio_3_wrapper.py`, update `session.py` and nodes, add TRT export support.

## Troubleshooting
- Missing weights → Run model downloader or let wrapper auto-fetch.
- High VRAM → Enable quantization + smaller VAE window (`vae_window=3.0`).
- TRT build failures → Check `scripts/benchmarks/` and `acestep/engine/trt/` logs.

See `PLAN_STABLE_AUDIO_3.md` for full architecture and file-by-file plan.

---

**This manual was added to ensure the Stable Audio 3 feature is documented from day one.** It will be expanded as implementation progresses.  
Last updated: $(Get-Date -Format "yyyy-MM-dd")  
Branch: feature/stable-audio-3-integration
