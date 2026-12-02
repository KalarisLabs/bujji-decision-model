"""
bujji/quant/qat_recover_nvfp4.py
Short Modal B200 Quantization-Aware Training (QAT) recovery specification
for NVFP4 (group size 16) when PTQ delta > 0.5%.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NVFP4QATConfig:
    max_steps: int = 300
    learning_rate: float = 5.0e-6
    group_size: int = 16
    kl_distill_to_bf16_weight: float = 0.50
    batch_size: int = 16
    hardware: str = "modal_b200"


def should_trigger_qat(ptq_parity_report: dict, max_delta_pct: float = 0.5) -> bool:
    """Trigger B200 NVFP4 QAT recovery if any parity metric exceeds 0.5% degradation."""
    return not bool(ptq_parity_report.get("passed", False)) or (
        float(ptq_parity_report.get("max_observed_delta_pct", 0.0)) > max_delta_pct
    )
