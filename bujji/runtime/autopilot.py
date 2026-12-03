"""
bujji/runtime/autopilot.py
Atomic checkpoint state machine for autonomous end-to-end Project Bujji execution.

Tracks active Hugging Face Jobs across:
  STAGE1_TRAINING -> EVAL_STAGE1_3SEED -> STAGE1_5_CALIB_TRAIN ->
  STAGE2_RLCD2_GRPO -> QUANT_MODELOPT -> EVAL_FINAL_3SEED -> PACKAGE_READY

Enforces strict spend ceilings (<= $135/$150 HF Jobs, <= $40/$100 Mistral,
<= $380/$500 White Circle) and inspects live job status without losing state.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

STAGES_ORDER = (
    "STAGE1_TRAINING",
    "EVAL_STAGE1_3SEED",
    "STAGE1_5_CALIB_TRAIN",
    "STAGE2_RLCD2_GRPO",
    "QUANT_MODELOPT",
    "EVAL_FINAL_3SEED",
    "PACKAGE_READY",
)

BUDGET_CEILINGS_USD = {
    "hf_jobs_max_usd": 135.00,
    "mistral_max_usd": 40.00,
    "whitecircle_max_usd": 380.00,
}


def default_pipeline_state() -> dict[str, Any]:
    return {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "current_stage": "STAGE1_TRAINING",
        "namespace": "sayanchowdhuryai",
        "hf_org": "Kalarislabs",
        "active_job": {
            "stage": "STAGE1_TRAINING",
            "job_id": "6b1112ed219d723235d60bee",
            "flavor": "rtx-pro-6000",
            "url": "https://huggingface.co/jobs/sayanchowdhuryai/6b1112ed219d723235d60bee",
            "last_hf_stage": "RUNNING",
        },
        "completed_stages": [],
        "spend_usd": {
            "hf_jobs": 0.0,
            "mistral": 0.0,
            "whitecircle": 0.0,
        },
        "artifacts": {
            "stage1_dataset": "Kalarislabs/Bujji-Stage1-SFT",
            "live_eval_dataset": "Kalarislabs/Bujji-LiveEval-2026",
            "bf16_model_repo": "Kalarislabs/Bujji-26B-A4B-BF16",
        },
    }


def load_state(state_path: Path | str = "runs/pipeline_state.json") -> dict[str, Any]:
    p = Path(state_path)
    if not p.exists():
        state = default_pipeline_state()
        save_state(state, p)
        return state
    return json.loads(p.read_text(encoding="utf-8"))


def save_state(state: dict[str, Any], state_path: Path | str = "runs/pipeline_state.json") -> None:
    p = Path(state_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(p)


def assert_spend_within_ceilings(spend_usd: dict[str, float]) -> None:
    if float(spend_usd.get("hf_jobs", 0.0)) > BUDGET_CEILINGS_USD["hf_jobs_max_usd"]:
        raise RuntimeError(f"HF Jobs spend ceiling exceeded: {spend_usd['hf_jobs']} > 135.00")
    if float(spend_usd.get("mistral", 0.0)) > BUDGET_CEILINGS_USD["mistral_max_usd"]:
        raise RuntimeError(f"Mistral spend ceiling exceeded: {spend_usd['mistral']} > 40.00")
    if float(spend_usd.get("whitecircle", 0.0)) > BUDGET_CEILINGS_USD["whitecircle_max_usd"]:
        raise RuntimeError(f"White Circle spend ceiling exceeded: {spend_usd['whitecircle']} > 380.00")


def next_stage_after(stage: str) -> str:
    idx = STAGES_ORDER.index(stage)
    return STAGES_ORDER[min(idx + 1, len(STAGES_ORDER) - 1)]


def append_autopilot_log(event: dict[str, Any], log_path: Path | str = "runs/autopilot_log.jsonl") -> None:
    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts_utc": datetime.now(timezone.utc).isoformat(), **event}
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def check_hf_model_has_safetensors(repo_id: str, token: str) -> bool:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    return any(f.endswith(".safetensors") for f in files)


def poll_and_advance(
    state_path: Path | str = "runs/pipeline_state.json",
    env_path: Path | str = ".env",
    auto_launch: bool = False,
) -> dict[str, Any]:
    """Inspect active HF job, log progress, and advance state when ready."""
    if Path(env_path).exists():
        load_dotenv(env_path, override=False)

    state = load_state(state_path)
    assert_spend_within_ceilings(state["spend_usd"])

    active = state.get("active_job") or {}
    job_id = active.get("job_id")
    namespace = state.get("namespace", "sayanchowdhuryai")
    token = os.getenv("HF_TOKEN", "").strip()

    action = "no_active_job"
    hf_stage = "UNKNOWN"
    tail_line = ""

    if job_id and token:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        job = api.inspect_job(job_id=job_id, namespace=namespace)
        hf_stage = str(job.status.stage)
        active["last_hf_stage"] = hf_stage

        try:
            lines = []
            for ln in api.fetch_job_logs(job_id=job_id, namespace=namespace):
                lines.append(ln.rstrip())
                if len(lines) > 100:
                    lines.pop(0)
            for cand in reversed(lines):
                if cand.strip():
                    tail_line = cand.strip()[:220]
                    break
        except Exception:
            tail_line = ""

        if hf_stage == "COMPLETED":
            cur = state["current_stage"]
            weights_ready = True
            if cur in ("STAGE1_TRAINING", "STAGE2_RLCD2_GRPO"):
                weights_ready = check_hf_model_has_safetensors(
                    state["artifacts"]["bf16_model_repo"], token
                )
            if weights_ready:
                if cur not in state["completed_stages"]:
                    state["completed_stages"].append(cur)

                # Side-effects on completed eval or quant stages (best-effort local artifact sync)
                if cur == "EVAL_FINAL_3SEED":
                    try:
                        import shutil
                        from huggingface_hub import hf_hub_download
                        from bujji.evals.plot_drex_style_charts import generate_all_charts

                        p = hf_hub_download(
                            state["artifacts"]["live_eval_dataset"],
                            "results/eval_s2_3seed.json",
                            repo_type="dataset",
                            token=token,
                        )
                        Path("results").mkdir(parents=True, exist_ok=True)
                        shutil.copy2(p, "results/eval_s2_3seed.json")
                        generate_all_charts(report_path="results/eval_s2_3seed.json", charts_dir="runs/charts_stage2")
                    except Exception:
                        pass
                elif cur == "QUANT_MODELOPT":
                    try:
                        import shutil
                        from huggingface_hub import hf_hub_download
                        from bujji.publish.package_submission import write_halo_submission_bundle

                        p = hf_hub_download(
                            state["artifacts"]["live_eval_dataset"],
                            "results/quant_and_speed_report.json",
                            repo_type="dataset",
                            token=token,
                        )
                        Path("results").mkdir(parents=True, exist_ok=True)
                        shutil.copy2(p, "results/quant_and_speed_report.json")
                        write_halo_submission_bundle(
                            track="ft-gemma",
                            team_lead_github="kalaris-labs",
                            hf_model_repo=state["artifacts"]["bf16_model_repo"],
                        )
                    except Exception:
                        pass

                if cur == "EVAL_STAGE1_3SEED" and state.get("unified_stage1_plus_1_5"):
                    if "STAGE1_5_CALIB_TRAIN" not in state["completed_stages"]:
                        state["completed_stages"].append("STAGE1_5_CALIB_TRAIN")
                    nxt = "STAGE2_RLCD2_GRPO"
                elif cur == "STAGE2_RLCD2_GRPO":
                    nxt = "EVAL_FINAL_3SEED"
                elif cur == "EVAL_FINAL_3SEED":
                    nxt = "QUANT_MODELOPT" if "QUANT_MODELOPT" not in state["completed_stages"] else "PACKAGE_READY"
                elif cur == "QUANT_MODELOPT":
                    nxt = "PACKAGE_READY"
                else:
                    nxt = next_stage_after(cur)
                state["current_stage"] = nxt
                state["active_job"] = None
                action = f"advanced_to:{nxt}"

                if auto_launch and nxt in ("EVAL_STAGE1_3SEED", "EVAL_FINAL_3SEED"):
                    from scripts.launch_eval_hf_job import launch_eval_job

                    out_path = "results/eval_s2_3seed.json" if nxt == "EVAL_FINAL_3SEED" else "results/eval_s1_3seed.json"
                    eval_receipt = launch_eval_job(launch=True, output_repo_path=out_path)
                    state["active_job"] = {
                        "stage": nxt,
                        "job_id": eval_receipt.get("job_id"),
                        "flavor": "rtx-pro-6000",
                        "url": eval_receipt.get("job_url"),
                        "last_hf_stage": eval_receipt.get("stage", "SUBMITTED"),
                    }
                    action = f"launched:{nxt}:{eval_receipt.get('job_id')}"
                elif auto_launch and nxt == "QUANT_MODELOPT":
                    from scripts.launch_quant_and_speed_hf_job import launch_quant_speed_job

                    quant_receipt = launch_quant_speed_job(launch=True)
                    state["active_job"] = {
                        "stage": "QUANT_MODELOPT",
                        "job_id": quant_receipt.get("job_id"),
                        "flavor": "rtx-pro-6000",
                        "url": quant_receipt.get("job_url"),
                        "last_hf_stage": quant_receipt.get("stage", "SUBMITTED"),
                    }
                    action = f"launched:QUANT_MODELOPT:{quant_receipt.get('job_id')}"
            else:
                action = "completed_waiting_safetensors_check"
        elif hf_stage in ("ERROR", "FAILED", "CANCELED"):
            action = f"attention_needed:{hf_stage}"
        else:
            action = f"still_running:{hf_stage}"

    save_state(state, state_path)
    summary = {
        "current_stage": state["current_stage"],
        "hf_stage": hf_stage,
        "action": action,
        "tail": tail_line,
        "completed_stages": state["completed_stages"],
    }
    append_autopilot_log(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Project Bujji Autopilot State Machine")
    parser.add_argument("--tick", action="store_true", help="Inspect active job and advance state")
    parser.add_argument("--auto-launch", action="store_true", help="Automatically launch next HF Job on completion")
    args = parser.parse_args()

    if args.tick:
        res = poll_and_advance(auto_launch=args.auto_launch)
        print(json.dumps(res, indent=2))
    else:
        print(json.dumps(load_state(), indent=2))


if __name__ == "__main__":
    main()
