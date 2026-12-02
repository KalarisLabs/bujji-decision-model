"""
bujji/train/fit_temperature.py
Post-hoc L-BFGS Temperature Scaling (T*) on held-out calibration split (500 rows)
to push ECE < 0.02 at zero inference overhead, saved to temperature_calibration.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


def softmax_with_temp(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / max(1e-3, float(temperature))
    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(scaled)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def fit_temperature(
    logits_list: list[list[float]],
    gold_indices_1based: list[int],
    tau_default: float = 0.72,
    tau_security: float = 0.85,
    out_path: Path | str = "runs/temperature_calibration.json",
) -> dict:
    """Minimize negative log-likelihood over a scalar temperature T > 0."""
    logits = np.asarray(logits_list, dtype=np.float64)
    targets = np.asarray([int(g) - 1 for g in gold_indices_1based], dtype=np.int64)

    def nll(t_arr: np.ndarray) -> float:
        t = float(t_arr[0])
        probs = softmax_with_temp(logits, t)
        p_true = np.clip(probs[np.arange(len(targets)), targets], 1e-9, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize(nll, x0=np.array([1.0]), bounds=[(0.2, 5.0)], method="L-BFGS-B")
    best_t = float(res.x[0]) if math.isfinite(float(res.x[0])) else 1.0

    payload = {
        "temperature_T": round(best_t, 6),
        "nll_before": round(nll(np.array([1.0])), 6),
        "nll_after": round(nll(np.array([best_t])), 6),
        "tau_default": tau_default,
        "tau_security": tau_security,
        "n_calibration_rows": len(targets),
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
