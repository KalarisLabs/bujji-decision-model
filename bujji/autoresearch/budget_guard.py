"""
bujji/autoresearch/budget_guard.py
Enforces hard per-run wall-clock caps and hard GPU dollar circuit-breakers
so the autonomous autoresearch loop can NEVER overspend the $475 solo GPU budget.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

HOURLY_RATES_USD = {
    "hf_rtx6000_pro": 2.75,
    "hf_h200": 5.00,
    "modal_b200": 6.25,
    "modal_h100": 3.95,
    "brev_b200": 6.00,
    "nebius_cloud": 3.75,
}

MAX_AUTORESEARCH_USD = 45.00
MAX_GLOBAL_GPU_USD = 425.00
MAX_CONSECUTIVE_REVERTS = 5
TIME_CAPS_SEC = {"sft": 720, "grpo": 900}


@dataclass(frozen=True)
class BudgetSnapshot:
    autoresearch_spent_usd: float
    global_gpu_spent_usd: float
    consecutive_reverts: int


def read_ledger(ledger_path: Path | str = "runs/budget_ledger.jsonl") -> BudgetSnapshot:
    path = Path(ledger_path)
    if not path.exists():
        return BudgetSnapshot(0.0, 0.0, 0)
    ar_usd, tot_usd, reverts = 0.0, 0.0, 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        cost = float(rec.get("cost_usd", 0.0))
        tot_usd += cost
        if rec.get("category") == "autoresearch":
            ar_usd += cost
            reverts = 0 if rec.get("decision") == "KEEP" else reverts + 1
    return BudgetSnapshot(round(ar_usd, 4), round(tot_usd, 4), reverts)


def record_ledger_entry(
    stage: str,
    hardware: str,
    cost_usd: float,
    decision: str,
    category: str = "autoresearch",
    ledger_path: Path | str = "runs/budget_ledger.jsonl",
) -> None:
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "stage": stage,
        "hardware": hardware,
        "cost_usd": round(float(cost_usd), 4),
        "decision": decision,
        "category": category,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def assert_can_launch(
    stage: str,
    hardware: str,
    ledger_path: Path | str = "runs/budget_ledger.jsonl",
) -> float:
    if stage not in TIME_CAPS_SEC:
        raise ValueError(f"Unknown stage '{stage}' (expected 'sft' or 'grpo')")
    if hardware not in HOURLY_RATES_USD:
        raise ValueError(f"Unknown hardware '{hardware}'")

    snap = read_ledger(ledger_path)
    max_sec = TIME_CAPS_SEC[stage]
    projected_run_cost = HOURLY_RATES_USD[hardware] * (max_sec / 3600.0) * 1.15

    if snap.consecutive_reverts >= MAX_CONSECUTIVE_REVERTS:
        raise RuntimeError(
            f"[Circuit-Breaker] {snap.consecutive_reverts} consecutive reverts; halting autoresearch loop."
        )
    if snap.autoresearch_spent_usd + projected_run_cost > MAX_AUTORESEARCH_USD:
        raise RuntimeError(
            f"[Circuit-Breaker] Autoresearch cap (${MAX_AUTORESEARCH_USD:.2f}) exceeded: "
            f"spent=${snap.autoresearch_spent_usd:.2f}, next=${projected_run_cost:.2f}"
        )
    if snap.global_gpu_spent_usd + projected_run_cost > MAX_GLOBAL_GPU_USD:
        raise RuntimeError(
            f"[Circuit-Breaker] Global GPU reserve cap (${MAX_GLOBAL_GPU_USD:.2f} / $475.00) exceeded: "
            f"spent=${snap.global_gpu_spent_usd:.2f}, next=${projected_run_cost:.2f}"
        )
    return round(projected_run_cost, 4)
