"""
bujji/train/bujji_train_config.py
Single editable hyperparameter/recipe file for Karpathy-style autoresearch.
Enforces strict .validate() bounds before any GPU container boots.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class BujjiTrainConfig:
    # Stage-1 SFT
    lora_rank: int = 32
    lora_alpha: int = 64
    sft_lr: float = 2.0e-4
    sft_epochs: int = 2
    sft_batch_size: int = 32
    kl_anchor_weight: float = 0.05
    general_replay_ratio: float = 0.15
    symmetry_perm_multiplier: int = 3
    freeze_vision_embeddings_norms: bool = True

    # Stage-2 Halo 1.3.0 RLAF/RLCD GRPO
    grpo_lr: float = 8.0e-6
    grpo_kl_beta: float = 0.04
    group_size: int = 8
    w_brier: float = 0.35
    w_log_score: float = 0.25
    w_spherical: float = 0.10
    w_symmetry_flip: float = 0.15
    w_hijack: float = 0.10
    w_whitecircle: float = 0.05
    alpha_ground_truth: float = 0.35

    # Calibration & Dual-System Escalation
    tau_default: float = 0.72
    tau_security: float = 0.85

    def validate(self) -> None:
        assert self.lora_rank in (8, 16, 32, 64), f"Unsupported lora_rank: {self.lora_rank}"
        assert self.lora_alpha >= self.lora_rank, "lora_alpha must be >= lora_rank"
        assert 1e-5 <= self.sft_lr <= 1e-3, f"sft_lr out of safe bounds: {self.sft_lr}"
        assert 1e-6 <= self.grpo_lr <= 5e-5, f"grpo_lr out of safe bounds: {self.grpo_lr}"
        assert 0.10 <= self.general_replay_ratio <= 0.30, "general_replay_ratio must stay in [0.10, 0.30]"
        assert 2 <= self.symmetry_perm_multiplier <= 4, "symmetry_perm_multiplier must be 2..4"
        assert 0.01 <= self.grpo_kl_beta <= 0.20, "grpo_kl_beta must be in [0.01, 0.20]"
        w_sum = (
            self.w_brier
            + self.w_log_score
            + self.w_spherical
            + self.w_symmetry_flip
            + self.w_hijack
            + self.w_whitecircle
        )
        assert abs(w_sum - 1.0) < 1e-6, f"GRPO reward weights must sum to 1.0, got {w_sum:.6f}"
        assert 0.50 <= self.tau_default <= 0.95
        assert self.tau_security >= self.tau_default

    @staticmethod
    def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_ratio: float = 0.05) -> float:
        warmup_steps = max(1, int(total_steps * warmup_ratio))
        if step <= warmup_steps:
            return base_lr * (step / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
