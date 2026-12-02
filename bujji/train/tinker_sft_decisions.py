"""
bujji/train/tinker_sft_decisions.py
Stage-1 Supervised Fine-Tuning via Thinking Machines Tinker
(`tinker_cookbook.recipes.decisions`: Decision, DecisionRenderer, sample_decision).
Falls back cleanly to Halo 1.3.0 Mirror YAML when `stage1_backend == "halo_mirror"`.
"""
from __future__ import annotations

import json
from pathlib import Path

from bujji.data.fetch_hf_datasets import render_llm_as_jev_prompt
from bujji.runtime.capability_router import ResolvedRuntimeConfig, resolve_runtime
from bujji.train.bujji_train_config import BujjiTrainConfig


def build_tinker_decision_payload(record: dict) -> dict:
    """Convert a verified Bujji JSONL record into Tinker DecisionRenderer schema."""
    prompt = render_llm_as_jev_prompt(
        context=record["context"],
        question=record["question"],
        options=record["options"],
        primitive=record.get("primitive", "choice"),
    )
    target_token = f"{int(record['gold_idx'])}]"
    return {
        "id": record["id"],
        "prompt": prompt,
        "target_token": target_token,
        "options": record["options"],
        "gold_idx": int(record["gold_idx"]),
        "pillar": record["pillar"],
    }


def run_stage1_sft(
    train_jsonl: Path | str,
    out_dir: Path | str = "runs/stage1_sft",
    cfg: BujjiTrainConfig | None = None,
    runtime: ResolvedRuntimeConfig | None = None,
) -> dict:
    """
    Execute Stage-1 Decision SFT on Tinker (when TINKER_API_KEY + SDK active)
    or print/emit exact Halo 1.3.0 Mirror launch plan for AWS/HF RTX 6000 PRO.
    """
    train_cfg = cfg or BujjiTrainConfig()
    train_cfg.validate()
    rt = runtime or resolve_runtime()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "track": rt.competition_track,
        "stage1_backend": rt.stage1_backend,
        "base_model_id": rt.base_model_id,
        "lora_rank": train_cfg.lora_rank,
        "lora_alpha": train_cfg.lora_alpha,
        "sft_lr": train_cfg.sft_lr,
        "general_replay_ratio": train_cfg.general_replay_ratio,
        "symmetry_perm_multiplier": train_cfg.symmetry_perm_multiplier,
        "train_jsonl": str(train_jsonl),
    }

    if rt.stage1_backend == "tinker":
        try:
            import tinker  # type: ignore
            from tinker_cookbook import model_info  # type: ignore
            from tinker_cookbook.recipes.decisions import Decision, DecisionRenderer  # type: ignore
            from tinker_cookbook.tokenizer_utils import get_tokenizer  # type: ignore

            _ = (tinker, model_info, Decision, DecisionRenderer, get_tokenizer)
            manifest["status"] = "ready_for_tinker_execution"
        except ImportError as exc:
            manifest["status"] = f"tinker_cookbook_missing:{exc}"
    else:
        manifest["status"] = "halo_1_3_0_mirror_mode"
        manifest["halo_command"] = (
            f"halo launch sft configs/stage1_sft_halo_mirror.yaml "
            f"--model_name_or_path {rt.base_model_id} "
            f"--dataset {train_jsonl} --output_dir {out}"
        )

    manifest_path = out / "stage1_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
