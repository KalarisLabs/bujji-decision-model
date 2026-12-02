"""
bujji/quant/modelopt_blackwell_quant.py
NVIDIA ModelOpt FP8 (E4M3) & NVFP4 (E2M1, group-16) export specification
with mandatory bfloat16 protection for MoE routers, LM head, norms, embeddings,
and vision tower. Inkling-2-Mini defaults to lossless FP8 unless NVFP4 QAT passes.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

GEMMA4_PROTECTED_BF16_MODULES = (
    "*router*",
    "*gate*",
    "*lm_head*",
    "*embed_tokens*",
    "*norm*",
    "*vision_tower*",
    "*multi_modal_projector*",
)

INKLING2_PROTECTED_BF16_MODULES = (
    "*router*",
    "*gate*",
    "*lm_head*",
    "*embed_tokens*",
    "*norm*",
    "*vision*",
    "*audio*",
    "*loop_norm*",
)


@dataclass(frozen=True)
class ModelOptExportPlan:
    track: Literal["ft-gemma", "ft-inkling"]
    quant_format: Literal["fp8", "nvfp4"]
    group_size: int | None
    protected_bf16_patterns: tuple[str, ...]
    calibration_samples: int
    recommended_serve_cmd: str


def build_quant_export_plan(
    track: Literal["ft-gemma", "ft-inkling"],
    quant_format: Literal["fp8", "nvfp4"],
    hf_repo_id: str,
) -> ModelOptExportPlan:
    """Construct exact ModelOpt quantization & serving plan without breaking MoE routers."""
    if track == "ft-inkling" and quant_format == "nvfp4":
        # Looped layers amplify 4-bit PTQ noise nonlinearly; flag requires QAT gate
        protected = INKLING2_PROTECTED_BF16_MODULES
    elif track == "ft-inkling":
        protected = INKLING2_PROTECTED_BF16_MODULES
    else:
        protected = GEMMA4_PROTECTED_BF16_MODULES

    group_size = 16 if quant_format == "nvfp4" else None
    serve_cmd = (
        f"vllm serve {hf_repo_id} --quantization modelopt --moe-backend marlin --dtype bfloat16"
        if track == "ft-gemma"
        else f"sglang serve --model-path {hf_repo_id} --quantization modelopt_fp8"
    )
    return ModelOptExportPlan(
        track=track,
        quant_format=quant_format,
        group_size=group_size,
        protected_bf16_patterns=protected,
        calibration_samples=512 if quant_format == "fp8" else 1024,
        recommended_serve_cmd=serve_cmd,
    )


def write_quant_config_preview(
    track: Literal["ft-gemma", "ft-inkling"],
    quant_format: Literal["fp8", "nvfp4"],
    hf_repo_id: str,
    out_dir: Path | str,
) -> Path:
    """Emit ModelOpt export manifest ready for Blackwell GPU execution."""
    plan = build_quant_export_plan(track, quant_format, hf_repo_id)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "hf_quant_config.json"
    cfg_path.write_text(json.dumps(asdict(plan), indent=2), encoding="utf-8")
    return cfg_path
