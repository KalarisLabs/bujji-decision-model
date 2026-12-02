"""
bujji/runtime/capability_router.py
Autonomous runtime capability auto-detection for Project Bujji.
Routes between ft-gemma (primary), ft-inkling (fallback), and Halo 1.3.0
standalone mirror mode (for White Circle AWS Top-5 retrain with no Tinker key).

Note: Meta and Baseten are intentionally omitted per solo setup.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

PRIMARY_GEMMA_ID = "google/gemma-4-26B-A4B-it"
FALLBACK_INKLING_ID = "thinkingmachines/Inkling-2-Mini"

ENV_KEY_ROLES = {
    "FIRECRAWL_API_KEY": "Live unseen eval factory (10,000 cr + free Research/Gov indexes)",
    "HF_TOKEN": "HF dataset pull, HF Jobs RTX 6000 PRO ($150 cr), weights-only Hub push",
    "TINKER_API_KEY": "Stage-1 SFT via Thinking Machines Tinker (optional in halo_mirror mode)",
    "MODAL_TOKEN_ID": "Stage-2 Modal B200 GRPO & NVFP4 QAT ($200 cr)",
    "MODAL_TOKEN_SECRET": "Stage-2 Modal B200 GRPO & NVFP4 QAT ($200 cr)",
    "BREV_API_KEY": "NVIDIA Brev Blackwell VM ($100 cr)",
    "WHITE_CIRCLE_API_KEY": "Stage-2 Policy RL grading ($500 cr)",
    "NEBIUS_API_KEY": "RLAF Teacher #1 ($125 Token Factory + $25 Cloud)",
    "OPENAI_API_KEY": "RLAF Teacher #2 ($100)",
    "MISTRAL_API_KEY": "RLAF Teacher #3 ($100 + 2mo Pro)",
    "OPENROUTER_API_KEY": "Frontier closed-model baseline evals ($15)",
}


@dataclass(frozen=True)
class ResolvedRuntimeConfig:
    resolved_at_utc: str
    competition_track: Literal["ft-gemma", "ft-inkling"]
    stage1_backend: Literal["tinker", "halo_mirror"]
    stage2_backend: Literal["halo_1_3_0"]
    halo_version: str
    halo_container: str
    base_model_id: str
    hf_org: str
    hf_repos: dict[str, str]
    total_params_b: float
    active_params_b: float
    nvfp4_default: bool
    tinker_probe_status: str
    available_tinker_models: list[str]
    env_readiness: dict[str, bool]


def check_env_readiness(env_path: Path | str = ".env") -> dict[str, bool]:
    """Load .env safely and report presence (boolean only — never returns raw secret values)."""
    env_file = Path(env_path)
    if env_file.exists():
        load_dotenv(env_file, override=False)
    return {k: bool(os.getenv(k, "").strip()) for k in ENV_KEY_ROLES}


def _probe_tinker_models() -> tuple[list[str], str]:
    """Probe Tinker ServiceClient.get_server_capabilities() if key & SDK are available."""
    tinker_key = os.getenv("TINKER_API_KEY", "").strip()
    if not tinker_key:
        return [], "missing_tinker_api_key"
    try:
        import tinker  # type: ignore

        client = tinker.ServiceClient()
        caps = client.get_server_capabilities()
        models = [m.model_name for m in getattr(caps, "supported_models", [])]
        return models, "ok"
    except ImportError:
        return [], "tinker_sdk_not_installed"
    except Exception as exc:  # pragma: no cover - network/SDK failure path
        return [], f"tinker_probe_error:{type(exc).__name__}"


def _match_model(available: list[str], target: str) -> str | None:
    target_lower = target.lower()
    for name in available:
        if name.lower() == target_lower or target_lower in name.lower():
            return name
    return None


def resolve_runtime(
    env_path: Path | str = ".env",
    out_path: Path | str = "runs/resolved_runtime.json",
    force_halo_mirror: bool | None = None,
    probe_tinker: bool = True,
) -> ResolvedRuntimeConfig:
    """Resolve track, base model, and Stage-1 backend without hardcoding."""
    readiness = check_env_readiness(env_path)
    hf_org = os.getenv("HF_ORG", "Kalarislabs").strip() or "Kalarislabs"

    if force_halo_mirror is None:
        force_halo_mirror = os.getenv("BUJJI_FORCE_HALO_MIRROR", "0").strip() == "1"

    available_models: list[str] = []
    probe_status = "forced_halo_mirror"
    if not force_halo_mirror and probe_tinker:
        available_models, probe_status = _probe_tinker_models()
    elif not probe_tinker and not force_halo_mirror:
        probe_status = "probe_skipped"

    gemma_match = _match_model(available_models, PRIMARY_GEMMA_ID) or _match_model(
        available_models, "gemma-4-26b-a4b"
    )
    inkling_match = _match_model(available_models, FALLBACK_INKLING_ID) or _match_model(
        available_models, "inkling-2-mini"
    )

    if force_halo_mirror or not readiness["TINKER_API_KEY"] or probe_status != "ok":
        # Standalone Halo 1.3.0 Mirror defaults to primary ft-gemma (Bison 31B 8x-cheaper twin)
        stage1_backend: Literal["tinker", "halo_mirror"] = "halo_mirror"
        track: Literal["ft-gemma", "ft-inkling"] = "ft-gemma"
        base_model = PRIMARY_GEMMA_ID
        total_b, active_b = 25.2, 3.8
        nvfp4_default = True
        hf_repos = {
            "bf16": f"{hf_org}/Bujji-26B-A4B-BF16",
            "fp8": f"{hf_org}/Bujji-26B-A4B-FP8",
            "nvfp4": f"{hf_org}/Bujji-26B-A4B-NVFP4",
        }
    elif gemma_match:
        stage1_backend = "tinker"
        track = "ft-gemma"
        base_model = gemma_match
        total_b, active_b = 25.2, 3.8
        nvfp4_default = True
        hf_repos = {
            "bf16": f"{hf_org}/Bujji-26B-A4B-BF16",
            "fp8": f"{hf_org}/Bujji-26B-A4B-FP8",
            "nvfp4": f"{hf_org}/Bujji-26B-A4B-NVFP4",
        }
    elif inkling_match:
        stage1_backend = "tinker"
        track = "ft-inkling"
        base_model = inkling_match
        total_b, active_b = 26.0, 5.4
        nvfp4_default = False
        hf_repos = {
            "bf16": f"{hf_org}/Bujji-Inkling2-Mini-BF16",
            "fp8": f"{hf_org}/Bujji-Inkling2-Mini-FP8",
            "nvfp4": f"{hf_org}/Bujji-Inkling2-Mini-NVFP4",
        }
    else:
        # Neither model exposed on Tinker key -> fall back cleanly to Halo 1.3.0 Mirror on Gemma 4
        stage1_backend = "halo_mirror"
        track = "ft-gemma"
        base_model = PRIMARY_GEMMA_ID
        total_b, active_b = 25.2, 3.8
        nvfp4_default = True
        hf_repos = {
            "bf16": f"{hf_org}/Bujji-26B-A4B-BF16",
            "fp8": f"{hf_org}/Bujji-26B-A4B-FP8",
            "nvfp4": f"{hf_org}/Bujji-26B-A4B-NVFP4",
        }

    cfg = ResolvedRuntimeConfig(
        resolved_at_utc=datetime.now(timezone.utc).isoformat(),
        competition_track=track,
        stage1_backend=stage1_backend,
        stage2_backend="halo_1_3_0",
        halo_version="1.3.0",
        halo_container="ghcr.io/whitecircle-ai/halo:blackwell-1.3.0",
        base_model_id=base_model,
        hf_org=hf_org,
        hf_repos=hf_repos,
        total_params_b=total_b,
        active_params_b=active_b,
        nvfp4_default=nvfp4_default,
        tinker_probe_status=probe_status,
        available_tinker_models=available_models,
        env_readiness=readiness,
    )

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    return cfg
