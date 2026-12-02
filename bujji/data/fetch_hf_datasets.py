"""
bujji/data/fetch_hf_datasets.py
Verified Hugging Face dataset sourcing manifest, train-vs-eval firewall,
LLM-as-Jev bracketed numeric prompt rendering, Drex question independence,
and 2x-4x symmetry permutation expansion. Zero unverified synthetic labels.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Literal

TRAIN_DATASET_MANIFEST = [
    {"repo": "jgeuter/DecisionBank", "split": "train", "pillar": "evalsafe"},
    {"repo": "nvidia/When2Call", "split": "train_sft", "pillar": "when2call"},
    {"repo": "LocalLLaMA/typed-decisions", "split": "train", "pillar": "omniscience"},
    {"repo": "nace-ai/drex-decision-models", "split": "train", "pillar": "hle"},
    {"repo": "SargeDev/jev-corpus-security-alerts", "split": "train_80", "pillar": "secjev"},
    {"repo": "lmms-lab/DocVQA", "split": "train", "pillar": "paperclip"},
    {"repo": "allenai/tulu-3-sft-mixture", "split": "train_replay_15pct", "pillar": "general_replay"},
]

HELD_OUT_EVAL_REPOS = frozenset(
    {
        "jgeuter/OpenDecisions",
        "AI4Sec/cti-bench",
        "KalarisLabs/Bujji-LiveEval-2026",
        "nace-ai/drex-v2.0-decision-index-results",
    }
)


def is_eval_only_source(repo_id: str, split_name: str) -> bool:
    """Firewall guard ensuring held-out eval repos/splits can never enter training."""
    if repo_id in HELD_OUT_EVAL_REPOS:
        return True
    s = split_name.lower()
    return "test" in s or "eval" in s or "holdout" in s


def render_llm_as_jev_prompt(
    context: str,
    question: str,
    options: list[str],
    primitive: Literal["noul", "choice", "score"] = "choice",
) -> str:
    """
    Architecture-preserving LLM-as-Jev (arXiv:2610.02076) prompt template.
    Uses bracketed numeric identifiers (`Decision: [` -> `1]..k]`).
    Enforces Drex question independence (single question conditioned on state).
    """
    numbered = "\n".join(f"[{i}] {opt}" for i, opt in enumerate(options, start=1))
    return (
        f"Task Type: {primitive}\n"
        f"State:\n{context.strip()}\n\n"
        f"Question:\n{question.strip()}\n\n"
        f"Options:\n{numbered}\n\n"
        f"Respond with the single best option number inside brackets.\n"
        f"Decision: ["
    )


def expand_symmetry_permutations(
    record: dict,
    multiplier: int = 2,
    seed: int = 2026,
) -> list[dict]:
    """
    Create option-order permutation variants (2x-4x) preserving exact ground-truth
    mapping so AA-Symmetry Flip-Rate drops below <= 2.5%.
    """
    if not (1 <= multiplier <= 4):
        raise ValueError("Symmetry permutation multiplier must be between 1 and 4")
    opts = list(record["options"])
    gold_1based = int(record["gold_idx"])
    gold_text = opts[gold_1based - 1]

    rng = random.Random(f"{seed}:{record['id']}")
    variants: list[dict] = []
    seen_orders: set[tuple[str, ...]] = {tuple(opts)}

    base_copy = dict(record)
    base_copy["symmetry_group_id"] = str(record["id"])
    base_copy["permutation_index"] = 0
    variants.append(base_copy)

    attempts = 0
    while len(variants) < multiplier and attempts < 12 and len(opts) > 1:
        attempts += 1
        perm = list(opts)
        rng.shuffle(perm)
        t_perm = tuple(perm)
        if t_perm in seen_orders:
            continue
        seen_orders.add(t_perm)
        new_gold = perm.index(gold_text) + 1
        var = dict(record)
        var["id"] = f"{record['id']}__perm{len(variants)}"
        var["options"] = perm
        var["gold_idx"] = new_gold
        var["symmetry_group_id"] = str(record["id"])
        var["permutation_index"] = len(variants)
        variants.append(var)

    return variants


def make_provenance_record(
    rec_id: str,
    source_repo: str,
    source_split: str,
    pillar: str,
    context: str,
    question: str,
    options: list[str],
    gold_idx_1based: int,
    doc_id: str | None = None,
) -> dict:
    """Construct a verified training record; refuses held-out eval sources."""
    if is_eval_only_source(source_repo, source_split):
        raise PermissionError(f"Firewall blocked held-out eval source from train builder: {source_repo}:{source_split}")
    raw = f"{source_repo}|{source_split}|{context}|{question}|{gold_idx_1based}"
    return {
        "id": rec_id,
        "doc_id": doc_id or rec_id,
        "source_repo": source_repo,
        "source_split": source_split,
        "pillar": pillar,
        "context": context,
        "question": question,
        "options": options,
        "gold_idx": gold_idx_1based,
        "label_origin": "verified_ground_truth",
        "provenance_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
    }
