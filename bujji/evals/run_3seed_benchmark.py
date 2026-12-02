"""
bujji/evals/run_3seed_benchmark.py
3-seed ([42, 1337, 2026]) benchmark orchestrator comparing Bujji BF16/FP8/NVFP4
against Base, published AA Decision Index v2.1 baselines (Bison 31B, d1.3-ultra,
Drex Max, Sarvam Prism, MS-Decision-1.1, Jev 1.14), and optional OpenRouter calls.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Callable

from bujji.evals.aa_decision_index_v21 import (
    PUBLISHED_AA_BASELINES,
    check_general_capability_gate,
    evaluate_predictions,
)

DEFAULT_SEEDS = (42, 1337, 2026)


def aggregate_3seed_runs(seed_metrics: list[dict]) -> dict:
    """Aggregate 3-seed evaluation outputs into mean +/- std summary."""
    if not seed_metrics:
        raise ValueError("seed_metrics cannot be empty")

    keys = ("aa_proxy_v21", "accuracy", "mean_brier", "ece", "flip_rate")
    summary: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(m[k]) for m in seed_metrics]
        summary[k] = {
            "mean": round(statistics.mean(vals), 4),
            "std": round(statistics.pstdev(vals) if len(vals) > 1 else 0.0, 4),
        }

    return {
        "n_seeds": len(seed_metrics),
        "summary": summary,
        "published_aa_v21_baselines": PUBLISHED_AA_BASELINES,
    }


def run_benchmark_suite(
    eval_records: list[dict],
    predictor_fn: Callable[[list[dict], int], list[dict]],
    base_general_scores: dict[str, float],
    tuned_general_scores: dict[str, float],
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    out_path: Path | str = "runs/benchmark_3seed_report.json",
) -> dict:
    """Execute 3-seed decision benchmark + general capability regression check."""
    seed_results: list[dict] = []
    for seed in seeds:
        preds = predictor_fn(eval_records, seed)
        metrics = evaluate_predictions(preds)
        metrics["seed"] = seed
        seed_results.append(metrics)

    agg = aggregate_3seed_runs(seed_results)
    gate = check_general_capability_gate(base_general_scores, tuned_general_scores)

    report = {
        "seeds": list(seeds),
        "per_seed": seed_results,
        "aggregated": agg["summary"],
        "published_aa_v21_baselines": PUBLISHED_AA_BASELINES,
        "general_capability_gate": {
            "passed": gate.passed,
            "aggregate_drop_pct": gate.aggregate_drop_pct,
            "per_pillar_deltas_pct": gate.per_pillar_deltas_pct,
            "reasons": gate.reasons,
        },
        "flip_rate_gate_passed": agg["summary"]["flip_rate"]["mean"] <= 0.025,
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
