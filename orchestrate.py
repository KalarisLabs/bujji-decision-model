"""
orchestrate.py
Unified autonomous orchestrator for Project Bujji (Kalaris Labs).
Supports:
  --check-env       Safely inspect .env readiness & resolve runtime track (never prints raw secrets)
  --smoke-firecrawl Execute <= 3 low-cost live Firecrawl SDK calls & write verified sample JSONL
  --dry-run         Validate all configs, budget guardrails, and submission packaging offline
  --stage <name>    Run individual stages (resolve, smoke-eval, package)
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from bujji.autoresearch.run_autoresearch import dry_run_step
from bujji.evals.firecrawl_live_eval_factory import FirecrawlLiveEvalFactory
from bujji.publish.package_submission import write_halo_submission_bundle
from bujji.runtime.capability_router import check_env_readiness, resolve_runtime
from bujji.train.bujji_train_config import BujjiTrainConfig


def cmd_check_env() -> dict:
    readiness = check_env_readiness(".env")
    runtime = resolve_runtime(".env", probe_tinker=True)
    summary = {
        "competition_track": runtime.competition_track,
        "stage1_backend": runtime.stage1_backend,
        "stage2_backend": runtime.stage2_backend,
        "base_model_id": runtime.base_model_id,
        "hf_repos": runtime.hf_repos,
        "tinker_probe_status": runtime.tinker_probe_status,
        "env_readiness": readiness,
    }
    print(json.dumps(summary, indent=2))
    return summary


def cmd_smoke_firecrawl() -> dict:
    factory = FirecrawlLiveEvalFactory(env_path=".env")
    res = factory.run_smoke_test(
        out_path="runs/firecrawl_smoke_eval.jsonl",
        include_paid_scrape=True,
    )
    print(json.dumps(res, indent=2))
    return res


def cmd_dry_run() -> dict:
    runtime = resolve_runtime(".env", probe_tinker=False)
    cfg = BujjiTrainConfig()
    cfg.validate()
    ar = dry_run_step(stage="sft", hardware="hf_rtx6000_pro")
    bundle = write_halo_submission_bundle(
        track=runtime.competition_track,
        team_lead_github="kalaris-labs",
        hf_model_repo=runtime.hf_repos["bf16"],
        out_dir="runs/dry_run_competition",
        final_review=False,
    )
    res = {
        "runtime": asdict(runtime),
        "autoresearch_dry_run": ar,
        "submission_bundle": bundle,
    }
    print(json.dumps(res, indent=2))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Project Bujji Autonomous Orchestrator")
    parser.add_argument("--check-env", action="store_true", help="Inspect .env readiness and resolve track")
    parser.add_argument("--smoke-firecrawl", action="store_true", help="Run minimal live Firecrawl SDK smoke test")
    parser.add_argument("--dry-run", action="store_true", help="Validate full pipeline offline")
    parser.add_argument("--stage", choices=["resolve", "smoke-eval", "package"], help="Run a specific stage")
    args = parser.parse_args()

    if args.check_env or args.stage == "resolve":
        cmd_check_env()
    elif args.smoke_firecrawl or args.stage == "smoke-eval":
        cmd_smoke_firecrawl()
    elif args.dry_run or args.stage == "package":
        cmd_dry_run()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
