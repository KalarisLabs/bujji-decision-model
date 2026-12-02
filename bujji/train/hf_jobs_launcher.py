"""
bujji/train/hf_jobs_launcher.py
Maximizes the $150 Hugging Face Jobs credit pool on Blackwell GPUs
(RTX 6000 PRO 96GB @ $2.75/hr = 54.5 hrs, or H200 141GB @ $5.00/hr = 30 hrs).

Enforces `--timeout 8h` (overriding HF's 30-min default) and targets the
Halo `:blackwell-1.3.0` container so Stage-1 SFT, Stage-2 Offline/Online GRPO,
3-seed evals, and ModelOpt FP8 PTQ can run 100% inside the $150 HF budget.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"

HF_GPU_RATES_USD = {
    "rtx-pro-6000": 2.75,  # 96 GB Blackwell — best $/VRAM-hr (54.5 hrs per $150)
    "h200": 5.00,          # 141 GB Hopper (30.0 hrs per $150)
}

PURE_HF_150_PLAN = (
    {"stage": "stage1_sft_lora", "flavor": "rtx-pro-6000", "hours": 14.0, "cost_usd": 38.50},
    {"stage": "stage2_grpo_rlaf", "flavor": "rtx-pro-6000", "hours": 18.0, "cost_usd": 49.50},
    {"stage": "evals_3seed_and_temp", "flavor": "rtx-pro-6000", "hours": 10.0, "cost_usd": 27.50},
    {"stage": "modelopt_fp8_parity", "flavor": "rtx-pro-6000", "hours": 4.0, "cost_usd": 11.00},
)


@dataclass(frozen=True)
class HFJobCommand:
    stage: str
    flavor: str
    timeout: str
    est_cost_usd: float
    command: list[str]


def build_hf_job_command(
    stage: str,
    script_or_cmd: str,
    flavor: str = "rtx-pro-6000",
    timeout: str = "8h",
    namespace: str = "Kalarislabs",
    est_hours: float = 4.0,
) -> HFJobCommand:
    """Build exact `hf jobs run` CLI invocation with mandatory >30m timeout."""
    if flavor not in HF_GPU_RATES_USD:
        raise ValueError(f"Unsupported HF Jobs GPU flavor '{flavor}'")
    if timeout.endswith("m") and int(timeout[:-1]) <= 30:
        raise ValueError("HF Jobs timeout must exceed 30m default (use e.g. 4h, 8h, 12h)")

    cmd = [
        "hf",
        "jobs",
        "run",
        "--flavor",
        flavor,
        "--timeout",
        timeout,
        "--namespace",
        namespace,
        "--image",
        HALO_BLACKWELL_IMAGE,
        "--secrets",
        "HF_TOKEN",
        "--",
        "bash",
        "-lc",
        script_or_cmd,
    ]
    est_cost = round(HF_GPU_RATES_USD[flavor] * est_hours, 2)
    return HFJobCommand(
        stage=stage,
        flavor=flavor,
        timeout=timeout,
        est_cost_usd=est_cost,
        command=cmd,
    )


def summarize_pure_hf_150_plan() -> dict:
    total_hours = sum(x["hours"] for x in PURE_HF_150_PLAN)
    total_cost = sum(x["cost_usd"] for x in PURE_HF_150_PLAN)
    return {
        "pool_usd": 150.00,
        "planned_hours": total_hours,
        "planned_cost_usd": round(total_cost, 2),
        "reserve_usd": round(150.00 - total_cost, 2),
        "reserve_hours_rtx6000_pro": round((150.00 - total_cost) / 2.75, 2),
        "stages": [dict(x) for x in PURE_HF_150_PLAN],
    }


def probe_hf_jobs_readiness(token: str | None = None) -> dict:
    """Read-only check of HF account billing/Jobs readiness without spending compute."""
    tok = (token or os.getenv("HF_TOKEN", "")).strip()
    if not tok:
        return {"ok": False, "reason": "missing_hf_token"}
    from huggingface_hub import HfApi

    api = HfApi(token=tok)
    who = api.whoami()
    jobs_status = "unknown"
    try:
        if hasattr(api, "list_jobs"):
            _ = list(api.list_jobs())
            jobs_status = "jobs_api_accessible"
        else:
            jobs_status = "list_jobs_not_in_client"
    except Exception as exc:
        jobs_status = f"jobs_api_blocked_or_unbilled:{type(exc).__name__}"

    return {
        "ok": True,
        "user": who.get("name"),
        "orgs": [o.get("name") for o in who.get("orgs", [])],
        "is_pro": bool(who.get("isPro", False)),
        "jobs_status": jobs_status,
    }
