"""
bujji/data/cache_rlaf_teachers.py
3-Teacher RLAF Calibration Pool (Nebius Token Factory + OpenAI + Mistral).
Meta ($100) and Baseten ($200) are omitted per solo setup.

STRICT NO-SLOP RULE:
Teachers NEVER generate training questions, documents, or ground-truth labels.
They ONLY evaluate already-verified ground-truth records across two inverted
option orderings (position-debiased) and project the averaged distribution onto
the verified ground-truth argmax for Drex-style RLAF calibration.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

ACTIVE_TEACHERS = {
    "nebius": {
        "base_url": "https://api.tokenfactory.nebius.com/v1/",
        "env_key": "NEBIUS_API_KEY",
        "budget_cap_usd": 75.00,
    },
    "openai": {
        "base_url": "https://api.openai.com/v1/",
        "env_key": "OPENAI_API_KEY",
        "budget_cap_usd": 68.00,
    },
    "mistral": {
        "base_url": "https://api.mistral.ai/v1/",
        "env_key": "MISTRAL_API_KEY",
        "budget_cap_usd": 67.00,
    },
}


def project_to_verified_ground_truth(
    teacher_probs: list[float],
    gold_idx_1based: int,
    alpha_ground_truth: float = 0.35,
) -> list[float]:
    """
    Drex-style Adjusted Feedback projection:
    Mix teacher soft probabilities with verified ground-truth one-hot vector and
    guarantee the verified ground-truth index remains strictly the argmax.
    """
    k = len(teacher_probs)
    if k == 0 or not (1 <= gold_idx_1based <= k):
        raise ValueError("Invalid teacher_probs or gold_idx_1based")

    total = sum(max(0.0, float(p)) for p in teacher_probs)
    norm_t = [max(0.0, float(p)) / total for p in teacher_probs] if total > 0 else [1.0 / k] * k

    blended: list[float] = []
    for i, p_t in enumerate(norm_t, start=1):
        y = 1.0 if i == gold_idx_1based else 0.0
        blended.append((1.0 - alpha_ground_truth) * p_t + alpha_ground_truth * y)

    # Guarantee verified ground truth is the unique argmax
    g0 = gold_idx_1based - 1
    max_other = max((v for idx, v in enumerate(blended) if idx != g0), default=0.0)
    if blended[g0] <= max_other:
        blended[g0] = max_other + 0.05

    s = sum(blended)
    return [round(v / s, 6) for v in blended]


def debiased_teacher_average(
    probs_forward: list[float],
    probs_reversed: list[float],
) -> list[float]:
    """Average forward and reversed option-order probabilities to strip position bias."""
    if len(probs_forward) != len(probs_reversed):
        raise ValueError("Forward and reversed probability vectors must have equal length")
    unreversed = list(reversed(probs_reversed))
    avg = [0.5 * (float(a) + float(b)) for a, b in zip(probs_forward, unreversed)]
    s = sum(avg)
    return [v / s for v in avg] if s > 0 else [1.0 / len(avg)] * len(avg)


@dataclass
class RLAFCacheLedger:
    cache_path: Path
    total_api_usd: float = 0.0
    max_api_usd: float = 210.00  # $75 Nebius + $68 OpenAI + $67 Mistral

    def load_existing(self) -> dict[str, dict]:
        if not self.cache_path.exists():
            return {}
        out: dict[str, dict] = {}
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            out[str(rec["record_id"])] = rec
        return out

    def cache_key(self, record: dict) -> str:
        payload = f"{record['id']}|{record['provenance_sha256']}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def can_spend(self, next_cost_usd: float) -> bool:
        return (self.total_api_usd + next_cost_usd) <= self.max_api_usd
