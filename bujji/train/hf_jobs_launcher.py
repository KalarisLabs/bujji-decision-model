"""
bujji/train/hf_jobs_launcher.py
Maximizes the $150 Hugging Face Jobs credit pool on Blackwell GPUs
(RTX PRO 6000 96GB @ $2.75/hr = 54.5 hrs, or H200 141GB @ $5.00/hr = 30 hrs).

Verified live against `huggingface_hub==2.5.0` and `whitehalo==1.3.0`:
- Exact HF Jobs flavor string: `rtx-pro-6000` ($0.045833/min = $2.75/hr, 96 GB VRAM, 475 GB NVMe).
- Exact official Halo Blackwell container: `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- Exact `hf jobs run` CLI syntax: `IMAGE` is positional (NOT `--image`).
- Billing namespace defaults to `sayanchowdhuryai` (personal account where $150 pre-paid credits live),
  while reading private `Kalarislabs/Bujji-Stage1-SFT` and pushing clean weights-only artifacts
  to private `Kalarislabs/Bujji-26B-A4B-BF16` via `--secrets HF_TOKEN`.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
DEFAULT_BILLING_NAMESPACE = "sayanchowdhuryai"
DEFAULT_HF_ORG = "Kalarislabs"

HF_GPU_RATES_USD = {
    "rtx-pro-6000": 2.75,  # 96 GB Blackwell — best $/VRAM-hr (54.5 hrs per $150)
    "h200": 5.00,          # 141 GB Hopper (30.0 hrs per $150)
}

STAGE1_MAX_BUDGET_USD = 38.50
HF_POOL_USD = 150.00

PURE_HF_150_PLAN = (
    {"stage": "stage1_sft_lora", "flavor": "rtx-pro-6000", "hours": 14.0, "cost_usd": 38.50},
    {"stage": "stage2_grpo_rlaf", "flavor": "rtx-pro-6000", "hours": 18.0, "cost_usd": 49.50},
    {"stage": "evals_3seed_and_temp", "flavor": "rtx-pro-6000", "hours": 10.0, "cost_usd": 27.50},
    {"stage": "modelopt_fp8_parity", "flavor": "rtx-pro-6000", "hours": 4.0, "cost_usd": 11.00},
)

_TIMEOUT_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class HFJobCommand:
    stage: str
    flavor: str
    timeout: str
    est_cost_usd: float
    command: list[str]
    namespace: str = DEFAULT_BILLING_NAMESPACE
    max_cost_usd: float = 0.0
    image: str = HALO_BLACKWELL_IMAGE


def parse_timeout_hours(timeout: str) -> float:
    """Parse HF Jobs timeout strings (`30m`, `8h`, `1d`, `3600s`) into hours."""
    m = _TIMEOUT_RE.match(timeout)
    if not m:
        raise ValueError(f"Invalid HF Jobs timeout format: '{timeout}' (use e.g. '4h', '8h', '12h')")
    val = float(m.group(1))
    unit = (m.group(2) or "s").lower()
    if unit == "s":
        return val / 3600.0
    if unit == "m":
        return val / 60.0
    if unit == "h":
        return val
    if unit == "d":
        return val * 24.0
    raise ValueError(f"Unsupported timeout unit '{unit}'")


def build_hf_job_command(
    stage: str,
    script_or_cmd: str,
    flavor: str = "rtx-pro-6000",
    timeout: str = "8h",
    namespace: str = DEFAULT_BILLING_NAMESPACE,
    est_hours: float = 4.0,
    image: str = HALO_BLACKWELL_IMAGE,
    name: str | None = None,
    volumes: list[str] | None = None,
    env: dict[str, str] | None = None,
    detach: bool = True,
    max_budget_usd: float | None = None,
) -> HFJobCommand:
    """
    Build exact `hf jobs run` CLI invocation (`huggingface_hub>=2.5.0`) with mandatory >30m timeout.
    Note: `IMAGE` is a positional argument in `hf jobs run [OPTIONS] IMAGE COMMAND...`.
    """
    if flavor not in HF_GPU_RATES_USD:
        raise ValueError(f"Unsupported HF Jobs GPU flavor '{flavor}' (allowed: {sorted(HF_GPU_RATES_USD)})")
    timeout_hours = parse_timeout_hours(timeout)
    if timeout_hours <= 0.5:
        raise ValueError("HF Jobs timeout must exceed 30m default (use e.g. 4h, 8h, 12h)")

    rate = HF_GPU_RATES_USD[flavor]
    est_cost = round(rate * est_hours, 2)
    worst_case_cost = round(rate * timeout_hours, 2)
    if max_budget_usd is not None and worst_case_cost > max_budget_usd:
        raise ValueError(
            f"Worst-case HF Job cost (${worst_case_cost:.2f} for {timeout} on {flavor}) "
            f"exceeds stage budget cap (${max_budget_usd:.2f})"
        )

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
        "--secrets",
        "HF_TOKEN",
    ]
    if detach:
        cmd.append("--detach")
    if name:
        cmd.extend(["--name", name])
    for vol in volumes or []:
        cmd.extend(["--volume", vol])
    for k, v in (env or {}).items():
        cmd.extend(["--env", f"{k}={v}"])
    # Positional IMAGE followed by COMMAND...
    cmd.extend([image, "bash", "-lc", script_or_cmd])

    return HFJobCommand(
        stage=stage,
        flavor=flavor,
        timeout=timeout,
        est_cost_usd=est_cost,
        command=cmd,
        namespace=namespace,
        max_cost_usd=worst_case_cost,
        image=image,
    )


def summarize_pure_hf_150_plan() -> dict:
    total_hours = sum(x["hours"] for x in PURE_HF_150_PLAN)
    total_cost = sum(x["cost_usd"] for x in PURE_HF_150_PLAN)
    return {
        "pool_usd": HF_POOL_USD,
        "planned_hours": total_hours,
        "planned_cost_usd": round(total_cost, 2),
        "reserve_usd": round(HF_POOL_USD - total_cost, 2),
        "reserve_hours_rtx6000_pro": round((HF_POOL_USD - total_cost) / 2.75, 2),
        "stages": [dict(x) for x in PURE_HF_150_PLAN],
    }


def probe_base_model_access(model_id: str, token: str | None = None) -> dict[str, Any]:
    """Verify exact HF repo existence, gated status, and live config.json download access."""
    tok = (token or os.getenv("HF_TOKEN", "")).strip()
    from huggingface_hub import HfApi, hf_hub_url

    api = HfApi(token=tok or None)
    try:
        info = api.model_info(model_id)
    except Exception as exc:
        return {
            "model_id": model_id,
            "exists": False,
            "can_download": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    can_download = False
    download_err = None
    try:
        meta = api.get_hf_file_metadata(url=hf_hub_url(model_id, "config.json"))
        can_download = meta.size is not None and meta.size > 0
    except Exception as exc:
        download_err = f"{type(exc).__name__}: {exc}"

    return {
        "model_id": model_id,
        "exists": True,
        "gated": bool(getattr(info, "gated", False)),
        "private": bool(getattr(info, "private", False)),
        "sha": getattr(info, "sha", None),
        "can_download": can_download,
        "download_error": download_err,
    }


def probe_hf_jobs_readiness(token: str | None = None) -> dict[str, Any]:
    """Read-only check of HF billing namespaces, hardware flavors, and Jobs API readiness."""
    tok = (token or os.getenv("HF_TOKEN", "")).strip()
    if not tok:
        return {"ok": False, "reason": "missing_hf_token"}
    from huggingface_hub import HfApi

    api = HfApi(token=tok)
    who = api.whoami()
    user_name = who.get("name")
    user_can_pay = bool(who.get("canPay", False))
    orgs = [
        {
            "name": o.get("name"),
            "role": o.get("roleInOrg"),
            "can_pay": bool(o.get("canPay", False)),
        }
        for o in who.get("orgs", [])
    ]

    # Pick billing namespace with active pre-paid/billing eligibility
    billing_namespace = user_name if user_can_pay else None
    if billing_namespace is None:
        for o in orgs:
            if o["can_pay"]:
                billing_namespace = o["name"]
                break

    jobs_status = "unknown"
    rtx6000_info = None
    try:
        if hasattr(api, "list_jobs"):
            _ = list(api.list_jobs(namespace=billing_namespace))
            jobs_status = "jobs_api_accessible"
        else:
            jobs_status = "list_jobs_not_in_client"
        if hasattr(api, "list_jobs_hardware"):
            for hw in api.list_jobs_hardware():
                if hw.name == "rtx-pro-6000":
                    rtx6000_info = {
                        "name": hw.name,
                        "pretty_name": hw.pretty_name,
                        "vram": hw.accelerator.vram if hw.accelerator else None,
                        "ephemeral_storage": hw.ephemeral_storage,
                        "usd_per_min": hw.unit_cost_usd,
                        "usd_per_hr": round(hw.unit_cost_usd * 60.0, 2) if hw.unit_cost_usd else 2.75,
                    }
                    break
    except Exception as exc:
        jobs_status = f"jobs_api_blocked_or_unbilled:{type(exc).__name__}"

    return {
        "ok": True,
        "user": user_name,
        "user_can_pay": user_can_pay,
        "orgs": [o["name"] for o in orgs],
        "org_billing": orgs,
        "recommended_billing_namespace": billing_namespace,
        "is_pro": bool(who.get("isPro", False)),
        "jobs_status": jobs_status,
        "rtx_pro_6000": rtx6000_info,
    }


def submit_hf_job_api(
    *,
    stage: str,
    script: str,
    flavor: str = "rtx-pro-6000",
    timeout: str = "8h",
    namespace: str = DEFAULT_BILLING_NAMESPACE,
    image: str = HALO_BLACKWELL_IMAGE,
    name: str | None = None,
    dataset_volume_repo: str | None = None,
    env: dict[str, str] | None = None,
    max_budget_usd: float = STAGE1_MAX_BUDGET_USD,
    token: str | None = None,
) -> dict[str, Any]:
    """Submit a live Hugging Face Job directly via `HfApi.run_job` with hard budget/timeout guards."""
    tok = (token or os.getenv("HF_TOKEN", "")).strip()
    if not tok:
        raise RuntimeError("HF_TOKEN is required to launch a live Hugging Face Job")

    # Re-use all timeout & budget ceiling assertions
    _ = build_hf_job_command(
        stage=stage,
        script_or_cmd=script,
        flavor=flavor,
        timeout=timeout,
        namespace=namespace,
        image=image,
        name=name,
        max_budget_usd=max_budget_usd,
    )

    from huggingface_hub import HfApi
    from huggingface_hub._jobs_api import Volume

    api = HfApi(token=tok)
    volumes = None
    if dataset_volume_repo:
        volumes = [Volume(type="dataset", source=dataset_volume_repo, mount_path="/data", read_only=True)]

    job = api.run_job(
        image=image,
        command=["bash", "-lc", script],
        env=env
        or {
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HALO_FLEX_SLIDING": "0",  # Required on RTX PRO 6000 (SM120 99KB shmem < 144KB FlexAttn kernel)
        },
        secrets={"HF_TOKEN": tok},
        flavor=flavor,
        timeout=timeout,
        name=name or f"bujji-{stage}",
        labels={"project": "bujji", "stage": stage, "org": DEFAULT_HF_ORG.lower()},
        volumes=volumes,
        namespace=namespace,
    )
    return {
        "job_id": job.id,
        "url": job.url,
        "namespace": namespace,
        "flavor": flavor,
        "timeout": timeout,
        "stage": getattr(job.status, "stage", None),
        "image": image,
    }
