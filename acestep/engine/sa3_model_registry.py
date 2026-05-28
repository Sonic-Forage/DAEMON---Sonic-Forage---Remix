"""Stable Audio 3 model registry (thin wrapper, IP-safe, no committed weights).

Defines the four variants (small, small-sfx, medium, optimized) with their
HF repo IDs, expected VRAM ranges, and recommended quantization.
The resolve function auto-downloads via huggingface_hub.snapshot_download
(using local_dir_use_symlinks=False for Windows compatibility) into
paths.sa3_models_dir() when the checkpoint is missing locally.

Follows swarm plan constraints: thin import surface, delegates all heavy
lifting to HF Hub + paths, never embeds weights or large binaries.
"""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from acestep.paths import sa3_models_dir


class SA3VariantInfo(TypedDict):
    hf_repo_id: str
    vram_range_gb: tuple[int, int]
    recommended_quant: str


SA3_VARIANTS: dict[str, SA3VariantInfo] = {
    "small": {
        "hf_repo_id": "stabilityai/stable-audio-3-small",
        "vram_range_gb": (6, 8),
        "recommended_quant": "fp16",
    },
    "small-sfx": {
        "hf_repo_id": "stabilityai/stable-audio-3-small-sfx",
        "vram_range_gb": (6, 8),
        "recommended_quant": "fp16",
    },
    "medium": {
        "hf_repo_id": "stabilityai/stable-audio-3-medium",
        "vram_range_gb": (10, 14),
        "recommended_quant": "fp16",
    },
    "optimized": {
        "hf_repo_id": "stabilityai/stable-audio-3-optimized",
        "vram_range_gb": (4, 6),
        "recommended_quant": "int8",
    },
}


def resolve_sa3_checkpoint(variant: str = "optimized") -> Path:
    """Resolve (and auto-download if missing) the checkpoint directory for a variant.

    Returns the local directory under sa3_models_dir()/variant containing the
    downloaded HF snapshot. Creates parent dirs as needed. Safe for Windows
    (explicitly disables symlinks).

    Raises:
        ValueError: if variant not in SA3_VARIANTS.
    """
    if variant not in SA3_VARIANTS:
        valid = ", ".join(sorted(SA3_VARIANTS))
        raise ValueError(f"Unknown SA3 variant {variant!r}. Valid: {valid}")

    info = SA3_VARIANTS[variant]
    target_dir = sa3_models_dir() / variant
    target_dir.mkdir(parents=True, exist_ok=True)

    # Heuristic: if directory is empty or has no model files, download.
    has_model_files = any(
        p.suffix in {".safetensors", ".json", ".bin"} for p in target_dir.rglob("*")
    )
    if not has_model_files:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=info["hf_repo_id"],
            local_dir=str(target_dir),
            local_dir_use_symlinks=False,  # Windows-safe, avoids permission issues
        )

    return target_dir
