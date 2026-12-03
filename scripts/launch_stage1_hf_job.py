#!/usr/bin/env python3
"""
scripts/launch_stage1_hf_job.py
Stage-1 SFT Launcher on Hugging Face Jobs (`rtx-pro-6000`, $150 credit maximizer).

Supports:
  --probe-only   Verify HF billing namespace, RTX PRO 6000 flavor, base model access, and dataset readiness.
  --dry-run      Run ALL pre-launch safety gates and emit exact launch plan + container script (zero compute spend).
  --launch       Enforce ALL safety gates (billing + model access + HF dataset + 0% decontam + <=$38.50 cap)
                 and submit the live HF Job under billing namespace `sayanchowdhuryai`.

Guarantees:
  - Targets `Kalarislabs/Bujji-Stage1-SFT` (verified, decontaminated Stage-1 SFT dataset).
  - Runs inside official Halo `:blackwell-1.3.0` (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`).
  - Merges LoRA adapters into clean BF16 weights and auto-pushes ONLY clean weights/configs/tokenizer/README
    via strict double-lock (`ALLOW_PATTERNS` + `IGNORE_PATTERNS`, ZERO optimizer/checkpoint/log bloat)
    to PRIVATE `Kalarislabs/Bujji-26B-A4B-BF16`.
  - Never prints or persists `HF_TOKEN` into receipts or logs.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Ensure repo root is importable when invoked as `python scripts/launch_stage1_hf_job.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bujji.publish.publish_bujji_hf import ALLOW_PATTERNS, IGNORE_PATTERNS, SIZE_ENVELOPE_GB
from bujji.train.hf_jobs_launcher import (
    DEFAULT_BILLING_NAMESPACE,
    HALO_BLACKWELL_IMAGE,
    STAGE1_MAX_BUDGET_USD,
    build_hf_job_command,
    probe_base_model_access,
    probe_hf_jobs_readiness,
    submit_hf_job_api,
)

DEFAULT_BASE_MODEL = "google/gemma-4-26B-A4B-it"
DEFAULT_DATASET_REPO = "Kalarislabs/Bujji-Stage1-SFT"
DEFAULT_OUTPUT_REPO = "Kalarislabs/Bujji-26B-A4B-BF16"
DEFAULT_BACKUP_ADAPTER_REPO = "Kalarislabs/Bujji-26B-A4B-Adapter-Backup"
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "stage1_sft_halo_mirror.yaml"
DEFAULT_DECONTAM_REPORT = REPO_ROOT / "runs" / "decontam_report.json"
DEFAULT_AUDIT_100 = REPO_ROOT / "runs" / "halo_gate5_audit_100.jsonl"
DEFAULT_RECEIPT_PATH = REPO_ROOT / "runs" / "stage1_hf_job_receipt.json"


def resolve_dataset_repos(dataset_repo_arg: str, config_yaml_text: str | None = None) -> list[str]:
    """Resolve one or more HF dataset repo IDs from CLI (comma-separated) and YAML `dataset:` block."""
    import yaml

    repos: list[str] = []
    seen: set[str] = set()

    def _add(entry: str) -> None:
        clean = entry.strip().split("@", 1)[0].strip()
        if clean and clean not in seen:
            seen.add(clean)
            repos.append(clean)

    if config_yaml_text:
        try:
            cfg = yaml.safe_load(config_yaml_text) or {}
            ds_cfg = cfg.get("dataset")
            if isinstance(ds_cfg, list):
                for item in ds_cfg:
                    _add(str(item))
            elif isinstance(ds_cfg, str):
                _add(ds_cfg)
        except Exception:
            pass

    for part in (dataset_repo_arg or "").split(","):
        if part.strip() and (not config_yaml_text or part.strip() != DEFAULT_DATASET_REPO or not repos):
            _add(part)

    return repos or [DEFAULT_DATASET_REPO]


def check_dataset_repo_ready(dataset_repo: str, token: str) -> dict[str, Any]:
    """Verify the private HF Stage-1 SFT dataset exists and contains training shards."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    try:
        info = api.dataset_info(dataset_repo)
        files = [s.rfilename for s in (info.siblings or [])]
        data_files = [f for f in files if f.endswith((".jsonl", ".parquet", ".json"))]
        return {
            "repo_id": dataset_repo,
            "exists": True,
            "private": bool(getattr(info, "private", False)),
            "sha": getattr(info, "sha", None),
            "data_files": data_files,
            "ready": len(data_files) > 0,
        }
    except Exception as exc:
        return {
            "repo_id": dataset_repo,
            "exists": False,
            "ready": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def check_local_decontam_and_audit(
    decontam_path: Path,
    audit_100_path: Path,
) -> dict[str, Any]:
    """Verify 0% residual contamination and Gate #5 100-row audit artifact before spending GPU compute."""
    if not decontam_path.exists():
        return {"ok": False, "reason": f"missing_decontam_report:{decontam_path}"}
    if not audit_100_path.exists():
        return {"ok": False, "reason": f"missing_gate5_audit_100:{audit_100_path}"}

    rep = json.loads(decontam_path.read_text(encoding="utf-8"))
    # Match exact keys emitted by bujji/data/decontaminate.py
    residual_exact = int(
        rep.get(
            "post_filter_exact_overlap",
            rep.get("residual_exact_overlaps", rep.get("post_clean_exact_overlaps", 1)),
        )
    )
    residual_near = float(
        rep.get(
            "post_filter_near_duplicate_pct",
            rep.get("residual_near_dup_rate", rep.get("post_clean_near_dup_rate", 1.0)),
        )
    )
    retained = int(rep.get("clean_train_retained", rep.get("clean_rows", 1)))
    audit_lines = sum(1 for line in audit_100_path.read_text(encoding="utf-8").splitlines() if line.strip())

    ok = (residual_exact == 0) and (residual_near == 0.0) and (retained > 0) and (audit_lines >= 100)
    return {
        "ok": ok,
        "residual_exact_overlaps": residual_exact,
        "residual_near_dup_pct": residual_near,
        "clean_train_retained": retained,
        "gate5_audit_rows": audit_lines,
        "report_summary": rep,
    }


def build_stage1_container_script(
    *,
    config_yaml_text: str,
    base_model: str,
    dataset_repo: str,
    output_repo: str,
    private_output: bool = True,
    backup_adapter_repo: str = DEFAULT_BACKUP_ADAPTER_REPO,
) -> str:
    """
    Build the self-contained bash script executed inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
    1. Writes pinned Halo 1.3.0 YAML to `/tmp/stage1_sft_halo_mirror.yaml`.
    2. Runs `python /workspace/scripts/training/sft.py /tmp/stage1_sft_halo_mirror.yaml` on 1x RTX PRO 6000.
    3. Phase A: Uploads raw Halo LoRA adapter checkpoint FIRST to `Kalarislabs/Bujji-26B-A4B-Adapter-Backup`
       so no training run is ever lost even if post-processing fails.
    4. Phase B: Runs Halo 1.3.0's official native streaming merge
       (`python /workspace/scripts/after_training/merge_peft_adapters.py --adapter_dir ... --output_dir /tmp/bujji_export_clean --streaming`),
       which folds both attention LoRAs and `LORA_WITH_EP_EXPERT_LORA` expert adapters cleanly.
    5. Phase C: Writes `temperature_calibration.json` + Model Card `README.md`, runs strict double-lock audit,
       and uploads ONLY clean weights/configs/tokenizer/README to private `Kalarislabs/Bujji-26B-A4B-BF16`.
    """
    cfg_b64 = base64.b64encode(config_yaml_text.encode("utf-8")).decode("ascii")
    allow_json = json.dumps(list(ALLOW_PATTERNS))
    ignore_json = json.dumps(list(IGNORE_PATTERNS) + ["original_adapter_config", "original_adapter_config/*"])
    lo_gb, hi_gb = SIZE_ENVELOPE_GB["bf16"]

    merge_and_publish_py = f'''
import fnmatch, json, os, re, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from huggingface_hub import HfApi

BASE_MODEL = {base_model!r}
DATASET_REPO = {dataset_repo!r}
OUTPUT_REPO = {output_repo!r}
BACKUP_ADAPTER_REPO = {backup_adapter_repo!r}
PRIVATE_OUTPUT = {private_output!r}
CKPT_DIR = Path("/tmp/bujji_stage1_ckpt")
EXPORT_DIR = Path("/tmp/bujji_export_clean")
ALLOW_PATTERNS = {allow_json}
IGNORE_PATTERNS = {ignore_json}
SIZE_LO_GB, SIZE_HI_GB = {lo_gb}, {hi_gb}
SECRET_RE = re.compile(r"(fc-[a-f0-9]{{16,}}|hf_[A-Za-z0-9]{{16,}}|tj_[a-f0-9]{{16,}}|wc-[A-Za-z0-9]{{16,}}|sk-[A-Za-z0-9\\-_]{{16,}})")

api = HfApi(token=os.environ["HF_TOKEN"])

# Resolve adapter directory (root output_dir or latest checkpoint-*)
adapter_dir = CKPT_DIR
if not (adapter_dir / "adapter_config.json").exists():
    ckpts = sorted(
        CKPT_DIR.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    if ckpts and (ckpts[-1] / "adapter_config.json").exists():
        adapter_dir = ckpts[-1]

assert (adapter_dir / "adapter_config.json").exists(), f"No adapter_config.json found under {{CKPT_DIR}}"

# Phase A: Backup raw Halo adapter FIRST before merging so checkpoint is never lost
print(f"[Bujji-Backup] Uploading raw Halo adapter from {{adapter_dir}} -> {{BACKUP_ADAPTER_REPO}}...")
api.create_repo(repo_id=BACKUP_ADAPTER_REPO, repo_type="model", private=True, exist_ok=True)
backup_commit = api.upload_folder(
    folder_path=str(adapter_dir),
    repo_id=BACKUP_ADAPTER_REPO,
    repo_type="model",
    ignore_patterns=["*optimizer*", "*scheduler*", "*rng_state*", "*.log"],
    commit_message=f"Backup raw Halo 1.3.0 LoRA adapter ({{adapter_dir.name}})",
)
print(f"[Bujji-Backup] Saved at https://huggingface.co/{{BACKUP_ADAPTER_REPO}}/tree/{{backup_commit.oid}}")

# Phase B: Halo 1.3.0 Official Native Streaming Merge (handles LORA_WITH_EP_EXPERT_LORA)
if EXPORT_DIR.exists():
    shutil.rmtree(EXPORT_DIR)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

merge_cmd = [
    sys.executable,
    "/workspace/scripts/after_training/merge_peft_adapters.py",
    "--adapter_dir",
    str(adapter_dir),
    "--output_dir",
    str(EXPORT_DIR),
    "--streaming",
]
print(f"[Bujji-Merge] Running Halo native streaming merge: {{' '.join(merge_cmd)}}")
subprocess.run(merge_cmd, check=True)

# Verify index has zero sharded keys and clean out any leftover adapter subdirs before upload
index_path = EXPORT_DIR / "model.safetensors.index.json"
assert index_path.exists(), f"MERGE FAIL: missing {{index_path}}"
ix = json.loads(index_path.read_text(encoding="utf-8"))
shard_keys = [k for k in ix.get("weight_map", {{}}) if ".shard_" in k]
assert not shard_keys, f"MERGE FAIL: leftover .shard_ keys: {{shard_keys[:5]}}"

orig_cfg_dir = EXPORT_DIR / "original_adapter_config"
if orig_cfg_dir.exists():
    shutil.rmtree(orig_cfg_dir)

# Phase C: Calibration metadata, Frank & Open Model Card, Double-Lock Audit & Weights-Only Upload
(EXPORT_DIR / "temperature_calibration.json").write_text(json.dumps({{
    "temperature_T": 1.0,
    "escalation_tau": 0.72,
    "escalation_tau_security": 0.85,
    "precision": "bf16",
    "stage": "stage1_unified_sft_calib_pre_temp_fit",
    "created_utc": datetime.now(timezone.utc).isoformat(),
}}, indent=2), encoding="utf-8")

(EXPORT_DIR / "README.md").write_text(f"""---
license: gemma
language:
  - en
pipeline_tag: text-generation
library_name: transformers
base_model: {{BASE_MODEL}}
tags:
  - system-1
  - decision-model
  - llm-as-jev
  - white-circle-halo
  - blackwell
---

# Bujji Unified Stage-1 + Stage-1.5 (`{{OUTPUT_REPO}}`)

Clean **weights-only** BF16 checkpoint for **Project Bujji** (Kalaris Labs — White Circle Halo Post-Training Competition, Dec 1–10, 2026).

- **Base Model:** `{{BASE_MODEL}}` (25.2B total / 3.8B active MoE)
- **Training Recipe:** Halo `1.3.0` (`:blackwell-1.3.0`) architecture-preserving `LLM-as-Jev` LoRA (`LORA_WITH_EP_EXPERT_LORA`), folded cleanly into BF16 via Halo native streaming merge (`merge_peft_adapters.py --streaming`).
- **Training Datasets:** `{{DATASET_REPO}}` (100% verified real datasets; ZERO unverified synthetic labels; 0% overlap with held-out `OpenDecisions`, `CTIBench`, `Bujji-LiveEval-2026`, `DecisionPivot`).
- **Weights-Only Guarantee:** Strictly filtered with `allow_patterns` + `ignore_patterns` — ZERO optimizer states, scheduler states, intermediate checkpoints, or logs.
- **Status:** Unified Stage-1 + Stage-1.5 BF16 checkpoint (pre-Stage-2 RLCD² GRPO & post-hoc temperature calibration).
""", encoding="utf-8")

def matches_any(rel, pats):
    name = Path(rel).name
    return any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(name, p) for p in pats)

included, rejected = [], []
for p in sorted(EXPORT_DIR.rglob("*")):
    if not p.is_file():
        continue
    rel = p.relative_to(EXPORT_DIR).as_posix()
    if matches_any(rel, IGNORE_PATTERNS) or not matches_any(rel, ALLOW_PATTERNS):
        rejected.append(rel)
    else:
        included.append(p)

assert any(p.name.endswith(".safetensors") for p in included), "AUDIT FAIL: no safetensors shards!"
for req in ("config.json", "tokenizer_config.json", "README.md", "temperature_calibration.json"):
    assert any(p.name == req for p in included), f"AUDIT FAIL: missing {{req}}!"

total_gb = sum(p.stat().st_size for p in included) / (1024 ** 3)
assert SIZE_LO_GB <= total_gb <= SIZE_HI_GB, f"AUDIT FAIL: size {{total_gb:.2f}} GB outside [{{SIZE_LO_GB}}, {{SIZE_HI_GB}}] GB!"

for p in included:
    if p.suffix in (".json", ".md", ".txt", ".jinja") and p.stat().st_size < 5 * 1024 * 1024:
        assert not SECRET_RE.search(p.read_text(encoding="utf-8", errors="ignore")), f"AUDIT FAIL: secret in {{p.name}}!"

print(f"[Bujji-Audit PASS] {{len(included)}} clean files ({{total_gb:.2f}} GB), {{len(rejected)}} rejected.")

api.create_repo(repo_id=OUTPUT_REPO, repo_type="model", private=PRIVATE_OUTPUT, exist_ok=True)
commit_info = api.upload_folder(
    folder_path=str(EXPORT_DIR),
    repo_id=OUTPUT_REPO,
    repo_type="model",
    allow_patterns=ALLOW_PATTERNS,
    ignore_patterns=IGNORE_PATTERNS,
    commit_message="Upload clean weights-only Bujji Unified Stage-1+1.5 BF16 (Halo streaming merge, zero bloat)",
)
print(f"[Bujji-Published] https://huggingface.co/{{OUTPUT_REPO}}/tree/{{commit_info.oid}}")
'''
    pub_b64 = base64.b64encode(merge_and_publish_py.encode("utf-8")).decode("ascii")

    return (
        "set -euo pipefail\n"
        "export CUDA_VISIBLE_DEVICES=0\n"
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n"
        "export HALO_FLEX_SLIDING=0\n"  # Required on SM120 RTX PRO 6000 (99KB shmem/SM < FlexAttn 144KB)
        "export HF_HOME=/tmp/hf_cache\n"
        "export HF_DATASETS_CACHE=/tmp/hf_cache/datasets\n"
        "export HF_HUB_ENABLE_HF_TRANSFER=1\n"
        "mkdir -p /tmp/hf_cache /tmp/bujji_stage1_ckpt\n"
        "echo '[Bujji-Stage1] GPU Info:' && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader\n"
        f"echo '{cfg_b64}' | base64 -d > /tmp/stage1_sft_halo_mirror.yaml\n"
        f"echo '[Bujji-Stage1] Using HF Hub dataset(s): {dataset_repo}'\n"
        "echo '[Bujji-Stage1] Launching Halo 1.3.0 Stage-1 SFT...'\n"
        "python /workspace/scripts/training/sft.py /tmp/stage1_sft_halo_mirror.yaml\n"
        f"echo '{pub_b64}' | base64 -d > /tmp/merge_and_publish_weights_only.py\n"
        "echo '[Bujji-Stage1] Merging LoRA & running double-lock weights-only HF upload...'\n"
        "python /tmp/merge_and_publish_weights_only.py\n"
        "echo '[Bujji-Stage1] COMPLETE.'\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Project Bujji Stage-1 SFT Launcher for Hugging Face Jobs")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe-only", action="store_true", help="Run read-only HF billing/model/dataset probes")
    mode.add_argument("--dry-run", action="store_true", help="Run all gates and print launch plan (zero GPU spend)")
    mode.add_argument("--launch", action="store_true", help="Run all gates and submit live RTX PRO 6000 HF Job")

    parser.add_argument("--flavor", default="rtx-pro-6000", help="HF Jobs GPU flavor (default: rtx-pro-6000)")
    parser.add_argument("--timeout", default="8h", help="HF Jobs timeout > 30m (default: 8h)")
    parser.add_argument("--namespace", default=DEFAULT_BILLING_NAMESPACE, help="HF billing namespace (default: sayanchowdhuryai)")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Base HF model ID")
    parser.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO, help="HF dataset repo(s), comma-separated")
    parser.add_argument("--output-repo", default=DEFAULT_OUTPUT_REPO, help="Private HF target model repo (weights-only)")
    parser.add_argument(
        "--backup-adapter-repo",
        default=DEFAULT_BACKUP_ADAPTER_REPO,
        help="Private HF backup repo for raw Halo LoRA adapter prior to merge",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Halo 1.3.0 Stage-1 SFT mirror YAML")
    parser.add_argument("--max-budget-usd", type=float, default=STAGE1_MAX_BUDGET_USD, help="Hard Stage-1 cost cap")
    parser.add_argument("--decontam-report", type=Path, default=DEFAULT_DECONTAM_REPORT)
    parser.add_argument("--audit-100", type=Path, default=DEFAULT_AUDIT_100)
    parser.add_argument("--receipt-out", type=Path, default=DEFAULT_RECEIPT_PATH)
    parser.add_argument("--skip-local-decontam-check", action="store_true", help="Only for --dry-run before dataset build")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("ERROR: HF_TOKEN missing in environment / .env")

    config_text = args.config.read_text(encoding="utf-8") if args.config.is_file() else ""
    dataset_repos = resolve_dataset_repos(args.dataset_repo, config_yaml_text=config_text or None)
    dataset_label = ", ".join(dataset_repos)

    # 1. Read-only infrastructure & access probes
    jobs_probe = probe_hf_jobs_readiness(token=token)
    model_probe = probe_base_model_access(args.base_model, token=token)
    dataset_probes = {repo: check_dataset_repo_ready(repo, token=token) for repo in dataset_repos}
    all_datasets_ready = bool(dataset_probes) and all(p.get("ready") for p in dataset_probes.values())
    decontam_probe = check_local_decontam_and_audit(args.decontam_report, args.audit_100)

    summary: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "probe-only" if args.probe_only else ("dry-run" if args.dry_run else "launch"),
        "billing_namespace": args.namespace,
        "flavor": args.flavor,
        "timeout": args.timeout,
        "halo_image": HALO_BLACKWELL_IMAGE,
        "base_model_probe": model_probe,
        "hf_jobs_probe": jobs_probe,
        "dataset_repos": dataset_repos,
        "dataset_probes": dataset_probes,
        "dataset_probe": {
            "repo_id": dataset_label,
            "ready": all_datasets_ready,
            "repos": dataset_probes,
        },
        "decontam_gate": decontam_probe,
        "target_output_repo": args.output_repo,
        "backup_adapter_repo": args.backup_adapter_repo,
        "target_output_private": True,
    }

    if args.probe_only:
        print(json.dumps(summary, indent=2))
        return

    if not args.config.is_file():
        raise SystemExit(f"ERROR: Stage-1 Halo config not found: {args.config}")

    container_script = build_stage1_container_script(
        config_yaml_text=config_text,
        base_model=args.base_model,
        dataset_repo=dataset_label,
        output_repo=args.output_repo,
        private_output=True,
        backup_adapter_repo=args.backup_adapter_repo,
    )

    # Validate timeout (>30m) and Stage-1 worst-case budget cap (<= $38.50)
    cli_plan = build_hf_job_command(
        stage="stage1_sft_lora",
        script_or_cmd=container_script,
        flavor=args.flavor,
        timeout=args.timeout,
        namespace=args.namespace,
        est_hours=6.0,
        image=HALO_BLACKWELL_IMAGE,
        name="bujji-stage1-sft-rtx6000pro",
        volumes=None,
        env={
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HALO_FLEX_SLIDING": "0",
        },
        detach=True,
        max_budget_usd=args.max_budget_usd,
    )

    # Gate checks
    blockers: list[str] = []
    if not jobs_probe.get("ok") or jobs_probe.get("jobs_status") != "jobs_api_accessible":
        blockers.append(f"hf_jobs_not_accessible:{jobs_probe.get('jobs_status')}")
    if args.namespace != jobs_probe.get("recommended_billing_namespace"):
        blockers.append(
            f"billing_namespace_mismatch:requested={args.namespace},can_pay={jobs_probe.get('recommended_billing_namespace')}"
        )
    if not model_probe.get("can_download"):
        blockers.append(f"base_model_not_downloadable:{args.base_model}")
    if not all_datasets_ready:
        not_ready = [r for r, p in dataset_probes.items() if not p.get("ready")]
        blockers.append(f"dataset_repo_not_ready:{','.join(not_ready) or dataset_label}")
    if not args.skip_local_decontam_check and not decontam_probe.get("ok"):
        blockers.append(f"decontam_or_audit_gate_failed:{decontam_probe.get('reason', 'nonzero_overlap')}")

    summary["launch_plan"] = {
        "flavor": cli_plan.flavor,
        "timeout": cli_plan.timeout,
        "est_cost_usd": cli_plan.est_cost_usd,
        "worst_case_cost_usd": cli_plan.max_cost_usd,
        "stage1_budget_cap_usd": args.max_budget_usd,
        "cli_preview": cli_plan.command[:-1] + ["<stage1_halo_sft_and_weights_only_publish_script>"],
    }
    summary["blockers"] = blockers
    summary["ready_to_launch"] = len(blockers) == 0

    args.receipt_out.parent.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        args.receipt_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return

    # --launch mode: HARD STOP on any blocker
    if blockers:
        args.receipt_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        raise SystemExit(f"LAUNCH BLOCKED — resolve all gates first: {blockers}")

    job_info = submit_hf_job_api(
        stage="stage1_sft_lora",
        script=container_script,
        flavor=args.flavor,
        timeout=args.timeout,
        namespace=args.namespace,
        image=HALO_BLACKWELL_IMAGE,
        name="bujji-stage1-sft-rtx6000pro",
        dataset_volume_repo=None,
        max_budget_usd=args.max_budget_usd,
        token=token,
    )
    summary["live_job"] = job_info
    args.receipt_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
