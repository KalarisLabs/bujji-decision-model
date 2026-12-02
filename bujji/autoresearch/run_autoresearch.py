"""
bujji/autoresearch/run_autoresearch.py
Orchestrates time-boxed autoresearch iterations with strict ratchet gates.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from bujji.autoresearch.budget_guard import assert_can_launch, record_ledger_entry
from bujji.train.bujji_train_config import BujjiTrainConfig


@dataclass(frozen=True)
class RatchetOutcome:
    decision: str  # "KEEP" or "REVERT"
    reason: str


def evaluate_ratchet(
    ratchet_score: float,
    best_score: float,
    general_cap_drop_pct: float,
    flip_rate: float,
    min_gain: float = 0.15,
) -> RatchetOutcome:
    """Apply strict Halo + AA-Symmetry + Ratchet gates."""
    if general_cap_drop_pct > 1.5:
        return RatchetOutcome("REVERT", f"general_cap_drop {general_cap_drop_pct:.2f}% > 1.50%")
    if flip_rate > 0.025:
        return RatchetOutcome("REVERT", f"flip_rate {flip_rate*100:.2f}% > 2.50%")
    if ratchet_score < (best_score + min_gain):
        return RatchetOutcome(
            "REVERT",
            f"ratchet_score {ratchet_score:.3f} < best+gain {best_score + min_gain:.3f}",
        )
    return RatchetOutcome("KEEP", f"ratchet_score improved to {ratchet_score:.3f}")


def dry_run_step(
    stage: str = "sft",
    hardware: str = "hf_rtx6000_pro",
    ledger_path: Path | str = "runs/budget_ledger.jsonl",
) -> dict:
    """Validate train config + budget guardrails without booting remote GPUs."""
    cfg = BujjiTrainConfig()
    cfg.validate()
    projected_usd = assert_can_launch(stage=stage, hardware=hardware, ledger_path=ledger_path)
    return {
        "stage": stage,
        "hardware": hardware,
        "projected_run_cost_usd": projected_usd,
        "config_valid": True,
    }
