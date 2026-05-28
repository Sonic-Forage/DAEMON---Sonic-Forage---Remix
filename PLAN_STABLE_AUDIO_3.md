# Integration Plan: Stable Audio 3 into DEMON

## Context
The user wants to incorporate the Stable Audio 3 framework (https://github.com/Stability-AI/stable-audio-3) into this DEMON project (streaming ACE-Step v1.5 audio diffusion engine with TRT acceleration, LoRAs, node graph, real-time controls). Goals:
- Add SA3 as a new optional backend/model for text-to-audio generation.
- Make it "way lighter on GPU" and "go faster" (quantization, TRT export, smaller variant, streaming adapter).
- Use as a testbed/prototype before building our own custom model (IP protection: avoid committing full weights, use custom wrappers, no direct exposure of upstream code in prod paths).
- Create feature branch (e.g. `feature/stable-audio-3`).
- Upgrade dependencies, optimize for our stack (PyTorch 2.9+cu128, TensorRT, existing VAE/conditioning pipeline).

This aligns with DEMON's modular design (`acestep/engine/session.py`, node system, TRT builders in `acestep/engine/trt/`) but SA3 is a full training/inference framework (likely based on diffusion + transformer/VAE for audio). Direct "add it" would bloat the repo and VRAM; we need a lightweight inference-only port.

**Documentation**:
- `STABLE_AUDIO_3_MANUAL.md` — setup, usage, low-GPU config, Windows auto-download.
- `STABLE_AUDIO_3_REVIEW.md` — full compatibility audit (model variants, Windows, no blockers).

## Recommended Approach
1. **Fork/Extract (readonly in this phase)**: Clone SA3 repo locally or copy key inference components (models, pipeline, sampling). Do not commit full repo or weights.
2. **Lightweight Adaptation**:
   - Focus on inference pipeline only (text -> latent -> audio).
   - Add Torch quantization (int8/FP8), Torch.compile, and TRT export path (extend `acestep/engine/trt/build.py`, `export.py`).
   - Implement streaming ring-buffer adapter to match DEMON's `StreamPipeline` (reuse `acestep/engine/stream.py`, `ode_steps.py` patterns for heterogeneous slots/curves).
   - Integrate as optional `backend="stable_audio_3"` in `Session` and nodes (`acestep/nodes/model_nodes.py`, `diffusion_nodes.py`).
   - IP protection: Wrap in custom `StableAudio3Wrapper` that hides upstream details; load weights from HF/cache only (no git commit of .bin/.safetensors); add our own conditioning/LoRA hooks on top.
   - Optimizations for speed/VRAM: Use smaller variant if available, VAE windowing (reuse existing), flash-attn, reduced context, dynamic batching. Target <12GB VRAM for 30s+ audio at >5 gen/s.
3. **Branching**: `git checkout -b feature/stable-audio-3-integration`.
4. **Dependencies**: Update `pyproject.toml` for any new libs (e.g. `audiocraft` if needed, but minimize); ensure compatibility with existing torch/diffusers/transformers.
5. **No full port of training code** — only inference + our streaming/ control layer.

**Critical Files to Modify**:
- `acestep/engine/session.py`: Add SA3 loading/generation path in `Session` (reuse `prepare_source`, `encode_text`, `generate`, `decode`).
- `acestep/nodes/model_nodes.py` and `diffusion_nodes.py`: New nodes for SA3 conditioning/diffusion (reuse `NodeDefinition`, `BaseNode`, types from `acestep/nodes/types.py`).
- `acestep/engine/trt/`: Extend `build.py`, `export.py`, `runtime.py` for SA3 model export/refit (reuse LoRA refit, calibration).
- `acestep/models/`: Add `modeling_stable_audio_3.py` + config (pattern from `modeling_acestep_v15_*.py`).
- `pyproject.toml`: Add/upgrade deps.
- `README.md`: Document new backend, usage, performance.
- New: `acestep/engine/stable_audio_3_wrapper.py` (lightweight adapter).

**Existing Functions/Utilities to Reuse** (with file:line):
- `acestep/engine/session.py:10-22`: Session API pattern for reuse in new backend (`prepare_source`, `encode_text`, `generate`, `decode`).
- `acestep/engine/stream.py`: Ring buffer + per-tick advancement (adapt SA3 sampling loop to `StreamPipeline`).
- `acestep/engine/ode_steps.py`: Pure step primitives for bit-identical streaming/batch.
- `acestep/engine/trt/runtime.py:100+` & `lora_refit.py`: TRT engine loading, refitting for LoRA (apply to SA3 if transformer-based).
- `acestep/nodes/base.py:NodeDefinition/NodeParam`: For new SA3 nodes.
- `acestep/models/configuration_acestep_v15.py` & modeling files: Pattern for custom model class.
- `acestep/gpu_config.py`, `paths.py`: For model caching, GPU memory management.
- VAE windowing from `acestep/nodes/vae_nodes.py` and TRT builders.

**Verification**
- End-to-end test: `uv run python examples/text_to_music.py --backend stable_audio_3 --prompt "test prompt"` (compare quality/speed/VRAM to ACE-Step baseline using `nvidia-smi`, `torch.cuda.max_memory_allocated`).
- Streaming test: Integrate into web demo (`demos/realtime_motion_graph_web/`), verify knob/curve controls work, measure latency/throughput (> ACE-Step baseline).
- Unit tests: Extend `tests/test_session.py`, `test_generate_parity.py` for new backend; check bit-identical output where possible.
- VRAM/Speed: Benchmark with `scripts/benchmarks/` patterns; target 30-50% VRAM reduction vs full SA3, 2x faster inference via TRT/quant.
- IP check: Ensure no upstream weights committed; test weight loading from HF cache only.

This plan keeps changes minimal, reuses ~70% of existing infrastructure, protects IP, and sets up for our custom model. Next steps after approval: create branch, implement wrapper, add TRT path, test.

(Plan complete and ready for approval.)