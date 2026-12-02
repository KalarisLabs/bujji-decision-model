"""
bujji/evals/aa_decision_index_v21.py
Exact Artificial Analysis Decision Index v2.1 scoring harness, Brier/ECE
calibration metrics, AA-Symmetry Flip-Rate, All-or-Nothing Paperclip, and
White Circle General Capability No-Regression Gate.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

AA_DI_V21_WEIGHTS = {
    "paperclip": 0.30,
    "evalsafe": 0.15,
    "omniscience": 0.15,
    "hle": 0.15,
    "symmetry": 0.15,
    "when2call": 0.10,
}

PUBLISHED_AA_BASELINES = {
    "liquid_d1_3_ultra": 76.4,
    "base_labs_bison_31b": 75.9,
    "drex_max_v1_1": 73.4,
    "sarvam_prism_native": 71.8,
    "microsoft_decision_1_1": 67.8,
    "typesafe_jev_1_14": 66.2,
}


def brier_item_score(probs: list[float], gold_idx_1based: int) -> float:
    """
    Compute multi-class Brier score in [0.0, 2.0] (lower is better).
    Normalized multiclass Brier = 0.5 * sum((p_i - y_i)^2) in [0.0, 1.0].
    """
    if not (1 <= gold_idx_1based <= len(probs)):
        raise ValueError(f"gold_idx_1based {gold_idx_1based} out of bounds for {len(probs)} options")
    sq_err = 0.0
    for i, p in enumerate(probs, start=1):
        y = 1.0 if i == gold_idx_1based else 0.0
        sq_err += (float(p) - y) ** 2
    return 0.5 * sq_err


def aa_decision_item_score(probs: list[float], gold_idx_1based: int) -> float:
    """
    AA Decision Index v2.1 item scoring in [0, 100]:
    - Correct argmax -> [50, 100] scaled by Brier calibration / confidence.
    - Incorrect argmax -> [0, 50) penalized heavily when overconfident.
    """
    if not probs:
        raise ValueError("Empty probability vector")
    total = sum(probs)
    if total <= 0:
        norm_p = [1.0 / len(probs)] * len(probs)
    else:
        norm_p = [float(p) / total for p in probs]

    pred_idx = max(range(len(norm_p)), key=lambda idx: norm_p[idx]) + 1
    p_pred = norm_p[pred_idx - 1]
    k = len(norm_p)
    baseline_rand = 1.0 / k
    denom = max(1e-9, 1.0 - baseline_rand)
    scaled_conf = max(0.0, min(1.0, (p_pred - baseline_rand) / denom))

    if pred_idx == gold_idx_1based:
        return 50.0 + 50.0 * scaled_conf
    return 50.0 * (1.0 - scaled_conf)


def compute_ece(confidences: list[float], corrects: list[int], n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) across equally spaced confidence bins."""
    if not confidences:
        return 0.0
    n = len(confidences)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        indices = [
            i
            for i, c in enumerate(confidences)
            if ((c >= lo and c <= hi) if b == n_bins - 1 else (c >= lo and c < hi))
        ]
        if not indices:
            continue
        avg_conf = sum(confidences[i] for i in indices) / len(indices)
        avg_acc = sum(corrects[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_acc - avg_conf)
    return ece


def compute_flip_rate(pair_predictions: Iterable[tuple[int, int]]) -> float:
    """Fraction of semantically equivalent / option-permuted pairs whose argmax flips."""
    pairs = list(pair_predictions)
    if not pairs:
        return 0.0
    flips = sum(1 for a, b in pairs if a != b)
    return flips / len(pairs)


def compute_paperclip_all_or_nothing(doc_records: list[dict]) -> float:
    """
    AA-Paperclip (30% weight) rule:
    A document bundle is marked correct ONLY if ALL sub-questions on that document are right.
    Returns mean document score in [0, 100].
    """
    if not doc_records:
        return 0.0
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for rec in doc_records:
        by_doc[str(rec.get("doc_id", rec["id"]))].append(rec)

    doc_scores: list[float] = []
    for _, items in by_doc.items():
        all_right = all(
            (max(range(len(it["probs"])), key=lambda i: it["probs"][i]) + 1) == it["gold_idx"]
            for it in items
        )
        mean_item_score = sum(
            aa_decision_item_score(it["probs"], it["gold_idx"]) for it in items
        ) / len(items)
        doc_scores.append(mean_item_score if all_right else min(mean_item_score, 49.9) * 0.5)
    return sum(doc_scores) / len(doc_scores)


def compute_aa_v21_composite(pillar_scores: dict[str, float]) -> float:
    """Compute weighted AA Decision Index v2.1 composite score in [0, 100]."""
    weight_sum = sum(AA_DI_V21_WEIGHTS.values())
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(f"AA DI v2.1 weights must sum to 1.0, got {weight_sum}")
    missing = set(AA_DI_V21_WEIGHTS) - set(pillar_scores)
    if missing:
        raise ValueError(f"Missing AA DI v2.1 pillar scores: {sorted(missing)}")
    return sum(AA_DI_V21_WEIGHTS[k] * float(pillar_scores[k]) for k in AA_DI_V21_WEIGHTS)


def compute_ratchet_score(
    aa_proxy_v21: float,
    ece: float,
    secjev_antihijack: float,
) -> float:
    """Karpathy autoresearch ratchet metric combining AA v2.1, ECE penalty, and SecJev."""
    ece_penalty = 5.0 * max(0.0, ece - 0.03)
    return aa_proxy_v21 - ece_penalty + 0.10 * secjev_antihijack


@dataclass(frozen=True)
class RegressionGateResult:
    passed: bool
    aggregate_drop_pct: float
    per_pillar_deltas_pct: dict[str, float]
    reasons: list[str]


def check_general_capability_gate(
    base_scores: dict[str, float],
    tuned_scores: dict[str, float],
    max_agg_drop_pct: float = 1.5,
    max_pillar_drop_pct: float = 2.5,
) -> RegressionGateResult:
    """
    White Circle Gate #4: Ensures no destructive drop across general benchmarks
    (e.g., IFEval, MMLU-Pro, GSM8K+MATH-500, BFCL).
    """
    common = sorted(set(base_scores) & set(tuned_scores))
    if not common:
        raise ValueError("No overlapping general capability benchmarks provided")

    per_pillar_drop: dict[str, float] = {}
    reasons: list[str] = []
    for k in common:
        drop = float(base_scores[k]) - float(tuned_scores[k])
        per_pillar_drop[k] = round(drop, 4)
        if drop > max_pillar_drop_pct:
            reasons.append(f"{k} dropped by {drop:.2f}% (> {max_pillar_drop_pct:.2f}% limit)")

    agg_drop = sum(per_pillar_drop.values()) / len(common)
    if agg_drop > max_agg_drop_pct:
        reasons.append(f"Aggregate drop {agg_drop:.2f}% (> {max_agg_drop_pct:.2f}% limit)")

    return RegressionGateResult(
        passed=(len(reasons) == 0),
        aggregate_drop_pct=round(agg_drop, 4),
        per_pillar_deltas_pct=per_pillar_drop,
        reasons=reasons,
    )


def evaluate_predictions(records: list[dict]) -> dict:
    """Evaluate a list of prediction dicts containing probs, gold_idx, pillar, and optional pair_id."""
    if not records:
        raise ValueError("Cannot evaluate empty prediction set")

    by_pillar: dict[str, list[dict]] = defaultdict(list)
    confidences: list[float] = []
    corrects: list[int] = []
    briers: list[float] = []
    pairs: dict[str, list[int]] = defaultdict(list)

    for rec in records:
        probs = [float(p) for p in rec["probs"]]
        gold = int(rec["gold_idx"])
        pred = max(range(len(probs)), key=lambda i: probs[i]) + 1
        confidences.append(max(probs) / max(1e-12, sum(probs)))
        corrects.append(1 if pred == gold else 0)
        briers.append(brier_item_score(probs, gold))
        by_pillar[rec["pillar"]].append(rec)
        if "symmetry_group_id" in rec:
            pairs[str(rec["symmetry_group_id"])].append(int(rec.get("canonical_pred_idx", pred)))

    pillar_scores: dict[str, float] = {}
    for p_name in AA_DI_V21_WEIGHTS:
        items = by_pillar.get(p_name, [])
        if not items:
            pillar_scores[p_name] = 0.0
        elif p_name == "paperclip":
            pillar_scores[p_name] = round(compute_paperclip_all_or_nothing(items), 4)
        else:
            pillar_scores[p_name] = round(
                sum(aa_decision_item_score(it["probs"], it["gold_idx"]) for it in items) / len(items),
                4,
            )

    pair_tuples = [(v[0], v[1]) for v in pairs.values() if len(v) >= 2]
    composite = compute_aa_v21_composite(pillar_scores)
    return {
        "aa_proxy_v21": round(composite, 4),
        "pillar_scores": pillar_scores,
        "accuracy": round(sum(corrects) / len(corrects), 4),
        "mean_brier": round(sum(briers) / len(briers), 4),
        "ece": round(compute_ece(confidences, corrects), 4),
        "flip_rate": round(compute_flip_rate(pair_tuples), 4),
        "n_items": len(records),
    }
