"""
bujji/quant/verify_quant_parity.py
Automated parity gate asserting <= 0.5% degradation across Decision Score,
Brier Score, ECE, and AA-Symmetry Flip-Rate between BF16 and FP8/NVFP4.
Cryptographically binds the parity report to the staged safetensors weights.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def compute_weights_fingerprint(weights_dir: Path | str) -> str:
    """Compute deterministic SHA-256 fingerprint over sorted safetensors headers/files."""
    wdir = Path(weights_dir)
    if not wdir.exists():
        raise FileNotFoundError(f"Weights directory does not exist: {wdir}")
    files = sorted(wdir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors weight files found in {wdir}")
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode("utf-8"))
        h.update(str(f.stat().st_size).encode("utf-8"))
        with f.open("rb") as fh:
            while chunk := fh.read(1024 * 1024):
                h.update(chunk)
    return h.hexdigest()


def evaluate_quant_parity(
    bf16_metrics: dict,
    quant_metrics: dict,
    quant_format: str,
    weights_dir: Path | str | None = None,
    weights_fingerprint_sha256: str | None = None,
    max_delta_pct: float = 0.5,
    out_path: Path | str | None = None,
) -> dict:
    """
    Assert BF16 vs quantized delta <= 0.5% on:
    - aa_proxy_v21 (higher is better; drop = bf16 - quant)
    - mean_brier (lower is better; increase = (quant - bf16) * 100)
    - ece (lower is better; increase = (quant - bf16) * 100)
    - flip_rate (lower is better; increase = (quant - bf16) * 100)
    """
    aa_drop = float(bf16_metrics["aa_proxy_v21"]) - float(quant_metrics["aa_proxy_v21"])
    brier_inc_pct = (float(quant_metrics["mean_brier"]) - float(bf16_metrics["mean_brier"])) * 100.0
    ece_inc_pct = (float(quant_metrics["ece"]) - float(bf16_metrics["ece"])) * 100.0
    flip_inc_pct = (float(quant_metrics["flip_rate"]) - float(bf16_metrics["flip_rate"])) * 100.0

    deltas = {
        "aa_proxy_v21_drop_pts": round(aa_drop, 4),
        "brier_increase_pct": round(brier_inc_pct, 4),
        "ece_increase_pct": round(ece_inc_pct, 4),
        "flip_rate_increase_pct": round(flip_inc_pct, 4),
    }
    max_delta = max(aa_drop, brier_inc_pct, ece_inc_pct, flip_inc_pct, 0.0)
    passed = max_delta <= max_delta_pct

    fp = weights_fingerprint_sha256
    if fp is None and weights_dir is not None:
        fp = compute_weights_fingerprint(weights_dir)

    report = {
        "quant_format": quant_format,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "max_allowed_delta_pct": max_delta_pct,
        "max_observed_delta_pct": round(max_delta, 4),
        "passed": passed,
        "deltas": deltas,
        "bf16_metrics": bf16_metrics,
        "quant_metrics": quant_metrics,
        "weights_fingerprint_sha256": fp or "",
    }
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
