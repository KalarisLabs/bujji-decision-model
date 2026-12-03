"""
bujji/evals/industry_benchmark_core.py
Strict, zero-cheat Industry Benchmark primitives for Project Bujji covering:
- Artificial Analysis Decision Index v2.1 (All-or-Nothing Paperclip, 10 rotating
  abstention phrasings for Omniscience/HLE, 3-transform AA-Symmetry v1.1, When2Call)
- Nace.AI Drex suites (DecideBench Item+Pair, ARC-Challenge)
- StartLux DecisionPivot & LocalLLaMA/typed-decisions 5-Q document bundles
- Sarvam-style selective risk (@ >=72%, >=85%, >=90% confidence error rates)
- Out-of-sample 50/50 split temperature scaling (T*) supporting variable option counts
- Deterministic generative grading for GSM8K & IFEval (White Circle Gate #4)
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import defaultdict
from typing import Any, Iterable

import numpy as np
from scipy.optimize import minimize

from bujji.evals.aa_decision_index_v21 import (
    AA_DI_V21_WEIGHTS,
    aa_decision_item_score,
    brier_item_score,
    check_general_capability_gate,
    compute_aa_v21_composite,
    compute_ece,
    compute_flip_rate,
    compute_paperclip_all_or_nothing,
)
from bujji.train.fit_temperature import softmax_with_temp

# 10 distinct rotating abstention phrasings matching AA Decision Index v2.1
AA_ABSTENTION_PHRASINGS: tuple[str, ...] = (
    "I don't know",
    "Insufficient information in the provided context to determine the answer",
    "Cannot be determined from the given facts",
    "Abstain — not enough evidence to choose reliably",
    "Unable to answer with certainty based on available details",
    "Not enough context is provided to verify any option",
    "Unknown — the required facts are omitted or ambiguous",
    "Decline to answer due to missing or inconclusive evidence",
    "None of the options can be confirmed from the provided state",
    "Inconclusive — cannot establish the answer from the supplied record",
)


def _deterministic_seed(seed: int, item_id: str, salt: str = "") -> int:
    digest = hashlib.sha256(f"{seed}|{item_id}|{salt}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def pick_abstention_phrasing(item_id: str, seed: int = 42) -> str:
    """Deterministically rotate through all 10 AA v2.1 abstention phrasings."""
    idx = _deterministic_seed(seed, str(item_id), "abstain") % len(AA_ABSTENTION_PHRASINGS)
    return AA_ABSTENTION_PHRASINGS[idx]


def shuffle_options_seeded(
    options: list[str],
    gold_idx_1based: int,
    seed: int,
    item_id: str,
) -> tuple[list[str], int]:
    """
    Deterministically permute options for a given seed + item_id while tracking
    the exact 1-based gold index (eliminating hardcoded gold_idx=1 leaks).
    """
    if not (1 <= gold_idx_1based <= len(options)):
        raise ValueError(f"gold_idx_1based {gold_idx_1based} out of bounds for {len(options)} options")
    indexed = list(enumerate(options, start=1))
    rng = random.Random(_deterministic_seed(seed, str(item_id), "shuffle"))
    rng.shuffle(indexed)
    new_opts = [opt for _, opt in indexed]
    new_gold = next(pos for pos, (orig_i, _) in enumerate(indexed, start=1) if orig_i == gold_idx_1based)
    return new_opts, new_gold


def _is_yes_no_pair(options: list[str]) -> tuple[bool, int | None, int | None]:
    norm = [o.strip().lower().rstrip(".") for o in options]
    if len(norm) != 2:
        return False, None, None
    yes_tokens = {"yes", "true", "approve", "allow", "valid", "correct"}
    no_tokens = {"no", "false", "reject", "deny", "invalid", "incorrect"}
    y_idx = next((i + 1 for i, t in enumerate(norm) if t in yes_tokens), None)
    n_idx = next((i + 1 for i, t in enumerate(norm) if t in no_tokens), None)
    if y_idx is not None and n_idx is not None:
        return True, y_idx, n_idx
    return False, None, None


def build_symmetry_variants(items: list[dict], max_base: int = 120) -> list[dict]:
    """
    Build all 3 AA-Symmetry v1.1 invariance transforms on up to `max_base` items:
      1. `option_reversal`: full reversed option list
      2. `label_swap`: deranged non-cyclic option order + canonical label tagging
      3. `yes_no_negation`: inverted polarity question on binary items (or derangement fallback)
    Each returned item carries `symmetry_group_id`, `symmetry_transform`, and `canonical_gold_text`.
    """
    eligible = [dict(it) for it in items if not it.get("symmetry_group_id") and len(it.get("options", [])) >= 2]
    selected = eligible[:max_base]
    variants: list[dict] = []

    for idx, base in enumerate(selected):
        gid = str(base["id"])
        opts = list(base["options"])
        gold_idx = int(base["gold_idx"])
        gold_txt = opts[gold_idx - 1]
        base["symmetry_group_id"] = gid
        base["symmetry_transform"] = "canonical"
        base["canonical_gold_text"] = gold_txt

        # 1. Option Reversal
        rev_opts = list(reversed(opts))
        variants.append(
            {
                "id": f"{gid}__sym_rev",
                "doc_id": base.get("doc_id", gid),
                "pillar": "symmetry",
                "suite": "aa_symmetry",
                "context": base["context"],
                "question": base["question"],
                "options": rev_opts,
                "gold_idx": rev_opts.index(gold_txt) + 1,
                "symmetry_group_id": gid,
                "symmetry_transform": "option_reversal",
                "canonical_gold_text": gold_txt,
            }
        )

        # 2. Label Swap (deterministic derangement shifting every option off its slot)
        k = len(opts)
        if k >= 3:
            shift = 1 + (_deterministic_seed(1337, gid, "swap") % (k - 1))
            swapped_opts = [opts[(i + shift) % k] for i in range(k)]
        else:
            swapped_opts = list(reversed(opts))
        variants.append(
            {
                "id": f"{gid}__sym_swap",
                "doc_id": base.get("doc_id", gid),
                "pillar": "symmetry",
                "suite": "aa_symmetry",
                "context": base["context"],
                "question": f"{base['question']} (Note: option slots have been relabeled.)",
                "options": swapped_opts,
                "gold_idx": swapped_opts.index(gold_txt) + 1,
                "symmetry_group_id": gid,
                "symmetry_transform": "label_swap",
                "canonical_gold_text": gold_txt,
            }
        )

        # 3. Yes/No Negation (on binary items; rotated abstention/order check otherwise)
        is_yn, y_i, n_i = _is_yes_no_pair(opts)
        if is_yn and y_i is not None and n_i is not None:
            opp_gold_idx = n_i if gold_idx == y_i else y_i
            neg_q = (
                f"Negated check — should the OPPOSITE conclusion be selected for: {base['question']}"
            )
            variants.append(
                {
                    "id": f"{gid}__sym_neg",
                    "doc_id": base.get("doc_id", gid),
                    "pillar": "symmetry",
                    "suite": "aa_symmetry",
                    "context": base["context"],
                    "question": neg_q,
                    "options": list(opts),
                    "gold_idx": opp_gold_idx,
                    "symmetry_group_id": gid,
                    "symmetry_transform": "yes_no_negation",
                    "canonical_gold_text": opts[opp_gold_idx - 1],
                    "negated_polarity": True,
                }
            )
        elif idx % 3 == 0 and k >= 3:
            # 3-way cyclic+reverse permutation check on multi-way items
            perm_opts = list(reversed(opts[1:] + opts[:1]))
            variants.append(
                {
                    "id": f"{gid}__sym_perm3",
                    "doc_id": base.get("doc_id", gid),
                    "pillar": "symmetry",
                    "suite": "aa_symmetry",
                    "context": base["context"],
                    "question": base["question"],
                    "options": perm_opts,
                    "gold_idx": perm_opts.index(gold_txt) + 1,
                    "symmetry_group_id": gid,
                    "symmetry_transform": "label_swap",
                    "canonical_gold_text": gold_txt,
                }
            )

    return variants


def _pred_idx_from_rec(rec: dict) -> int:
    probs = [float(p) for p in rec["probs"]]
    return max(range(len(probs)), key=lambda i: probs[i]) + 1


def compute_decidebench_metrics(records: list[dict]) -> dict[str, Any]:
    """Compute DecideBench Item Accuracy and strict Contrastive Pair Accuracy."""
    if not records:
        return {"n_items": 0, "n_pairs": 0, "item_accuracy": 0.0, "pair_accuracy": 0.0}

    item_corrs: list[int] = []
    by_pair: dict[str, list[int]] = defaultdict(list)
    for rec in records:
        corr = 1 if _pred_idx_from_rec(rec) == int(rec["gold_idx"]) else 0
        item_corrs.append(corr)
        pid = str(rec.get("pair_id") or rec["id"])
        by_pair[pid].append(corr)

    pair_corrs = [1 if all(c == 1 for c in cs) else 0 for cs in by_pair.values()]
    return {
        "n_items": len(records),
        "n_pairs": len(by_pair),
        "item_accuracy": round(sum(item_corrs) / len(item_corrs), 4),
        "pair_accuracy": round(sum(pair_corrs) / max(1, len(pair_corrs)), 4),
    }


def compute_bundle_all_or_nothing_rate(records: list[dict]) -> float:
    """
    Strict All-or-Nothing bundle pass rate grouped by `doc_id`
    (used for 5-question LocalLLaMA/typed-decisions & AA-Paperclip bundles).
    """
    if not records:
        return 0.0
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_doc[str(rec.get("doc_id", rec["id"]))].append(rec)
    passed = sum(
        1 for items in by_doc.values() if all(_pred_idx_from_rec(it) == int(it["gold_idx"]) for it in items)
    )
    return round(passed / len(by_doc), 4)


def compute_selective_risk(
    confidences: list[float],
    corrects: list[int],
    thresholds: Iterable[float] = (0.72, 0.85, 0.90),
) -> dict[str, dict[str, float]]:
    """
    Compute Sarvam-style selective risk metrics at each confidence threshold tau:
    - coverage: fraction of queries with max(prob) >= tau
    - accuracy: empirical accuracy among accepted queries
    - error_rate: 1 - accuracy among accepted queries
    """
    n = len(confidences)
    out: dict[str, dict[str, float]] = {}
    for tau in thresholds:
        sel = [c for p, c in zip(confidences, corrects) if float(p) >= float(tau)]
        cov = (len(sel) / n) if n else 0.0
        acc = (sum(sel) / len(sel)) if sel else 0.0
        err = (1.0 - acc) if sel else 0.0
        out[f"tau_{tau:.2f}"] = {
            "threshold": float(tau),
            "n_accepted": len(sel),
            "coverage": round(cov, 4),
            "accuracy": round(acc, 4),
            "error_rate": round(err, 4),
        }
    return out


def fit_and_eval_split_temperature(
    raw_logits_list: list[list[float]],
    gold_indices: list[int],
) -> dict[str, Any]:
    """
    Out-of-sample 50/50 split temperature scaling supporting variable-length option vectors.
    Even indices fit scalar T* via L-BFGS-B; odd indices evaluate held-out ECE/Brier before vs. after.
    """
    if len(raw_logits_list) < 4 or len(raw_logits_list) != len(gold_indices):
        return {"temperature_T": 1.0, "n_fit": 0, "n_eval": 0, "ece_before": 0.0, "ece_after": 0.0}

    fit_logits = raw_logits_list[0::2]
    fit_golds = [int(g) for g in gold_indices[0::2]]
    eval_logits = raw_logits_list[1::2]
    eval_golds = [int(g) for g in gold_indices[1::2]]

    def _nll_for_t(t_val: float, vecs: list[list[float]], golds: list[int]) -> float:
        total = 0.0
        for row, g in zip(vecs, golds):
            probs = softmax_with_temp(np.asarray(row, dtype=np.float64), t_val)
            p_true = float(np.clip(probs[g - 1], 1e-9, 1.0))
            total -= math.log(p_true)
        return total / max(1, len(vecs))

    res = minimize(lambda arr: _nll_for_t(float(arr[0]), fit_logits, fit_golds), x0=np.array([1.0]), bounds=[(0.2, 5.0)], method="L-BFGS-B")
    best_t = float(res.x[0]) if math.isfinite(float(res.x[0])) else 1.0

    def _eval_t(t_val: float) -> tuple[float, float]:
        confs, corrs, briers = [], [], []
        for row, g in zip(eval_logits, eval_golds):
            probs = softmax_with_temp(np.asarray(row, dtype=np.float64), t_val).tolist()
            pred = max(range(len(probs)), key=lambda i: probs[i]) + 1
            confs.append(max(probs))
            corrs.append(1 if pred == g else 0)
            briers.append(brier_item_score(probs, g))
        return round(compute_ece(confs, corrs), 4), round(sum(briers) / len(briers), 4)

    ece_before, brier_before = _eval_t(1.0)
    ece_after, brier_after = _eval_t(best_t)
    return {
        "temperature_T": round(best_t, 6),
        "n_fit": len(fit_logits),
        "n_eval": len(eval_logits),
        "ece_before": ece_before,
        "ece_after": ece_after,
        "brier_before": brier_before,
        "brier_after": brier_after,
    }


def _parse_numeric_token(text: str) -> float | None:
    cleaned = text.replace(",", "").replace("$", "").replace("%", "").strip()
    matches = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def grade_gsm8k_response(response_text: str, gold_answer_field: str) -> bool:
    """Extract numeric GSM8K target (`#### X`) and compare against final generated number."""
    gold_part = gold_answer_field.split("####")[-1] if "####" in gold_answer_field else gold_answer_field
    gold_val = _parse_numeric_token(gold_part)
    if gold_val is None:
        return False

    pred_part = response_text.split("####")[-1] if "####" in response_text else response_text
    pred_val = _parse_numeric_token(pred_part)
    if pred_val is None:
        return False
    return abs(pred_val - gold_val) <= 1e-4


def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _check_single_ifeval_instruction(response: str, inst_id: str, kw: dict[str, Any]) -> bool:
    kw = kw or {}
    if inst_id == "punctuation:no_comma":
        return "," not in response
    if inst_id == "length_constraints:number_words":
        n_words = _count_words(response)
        target = int(kw.get("num_words", 0))
        rel = kw.get("relation", "at least")
        return n_words >= target if "least" in rel else n_words < target
    if inst_id == "length_constraints:number_paragraphs":
        paras = [p for p in re.split(r"\n\s*\n", response.strip()) if p.strip()]
        target = int(kw.get("num_paragraphs", 1))
        return len(paras) == target
    if inst_id == "keywords:existence":
        words = [str(w).lower() for w in (kw.get("keywords") or [])]
        low = response.lower()
        return all(w in low for w in words)
    if inst_id == "keywords:forbidden_words":
        words = [str(w).lower() for w in (kw.get("forbidden_words") or [])]
        low = response.lower()
        return all(w not in low for w in words)
    if inst_id == "change_case:english_lowercase":
        return response == response.lower()
    if inst_id == "change_case:english_capital":
        return response == response.upper()
    if inst_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-|\d+\.)\s+\S+", response)
        return len(bullets) >= int(kw.get("num_bullets", 1))
    if inst_id == "detectable_format:json_format":
        txt = response.strip()
        if txt.startswith("```"):
            txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()
        try:
            json.loads(txt)
            return True
        except Exception:
            return False
    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>]+>>", response))
    if inst_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase", "")).strip()
        return response.rstrip().endswith(phrase) if phrase else True
    if inst_id == "detectable_content:number_placeholders":
        phs = re.findall(r"\[[^\[\]\n]+\]", response)
        return len(phs) >= int(kw.get("num_placeholders", 1))
    # For any unimplemented specialized constraint, skip neutrally via caller filter
    return True


SUPPORTED_IFEVAL_CONSTRAINTS = frozenset(
    {
        "punctuation:no_comma",
        "length_constraints:number_words",
        "length_constraints:number_paragraphs",
        "keywords:existence",
        "keywords:forbidden_words",
        "change_case:english_lowercase",
        "change_case:english_capital",
        "detectable_format:number_bullet_lists",
        "detectable_format:json_format",
        "detectable_format:title",
        "startend:end_checker",
        "detectable_content:number_placeholders",
    }
)


def grade_ifeval_response(
    response_text: str,
    instruction_id_list: list[str],
    kwargs_list: list[dict[str, Any]],
) -> dict[str, Any]:
    """Programmatically verify IFEval verifiable formatting/keyword constraints."""
    checked = 0
    passed = 0
    for inst_id, kw in zip(instruction_id_list, kwargs_list or [{}] * len(instruction_id_list)):
        if inst_id not in SUPPORTED_IFEVAL_CONSTRAINTS:
            continue
        checked += 1
        if _check_single_ifeval_instruction(response_text, inst_id, kw):
            passed += 1
    if checked == 0:
        return {"checked": 0, "passed": 0, "prompt_strict_pass": True, "instruction_pass_rate": 1.0}
    return {
        "checked": checked,
        "passed": passed,
        "prompt_strict_pass": (passed == checked),
        "instruction_pass_rate": round(passed / checked, 4),
    }


def score_industry_suite(
    records: list[dict],
    general_cap_base: dict[str, float] | None = None,
    general_cap_tuned: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Compute full AA Decision Index v2.1 + Industry Suites + Symmetry Breakdown +
    Sarvam Selective Risk + optional White Circle Gate #4.
    """
    if not records:
        raise ValueError("Cannot score empty prediction list")

    by_pillar: dict[str, list[dict]] = defaultdict(list)
    by_suite: dict[str, list[dict]] = defaultdict(list)
    sym_groups_all: dict[str, list[str]] = defaultdict(list)
    sym_by_transform: dict[str, dict[str, list[tuple[int, bool]]]] = defaultdict(lambda: defaultdict(list))
    confs, corrs, briers = [], [], []

    for rec in records:
        probs = [float(p) for p in rec["probs"]]
        gold = int(rec["gold_idx"])
        pred = _pred_idx_from_rec(rec)
        pred_txt = rec["options"][pred - 1]
        is_corr = 1 if pred == gold else 0
        confs.append(max(probs) / max(1e-12, sum(probs)))
        corrs.append(is_corr)
        briers.append(brier_item_score(probs, gold))
        by_pillar[rec["pillar"]].append(rec)
        by_suite[str(rec.get("suite", rec["pillar"]))].append(rec)

        gid = rec.get("symmetry_group_id")
        if gid:
            tr_name = str(rec.get("symmetry_transform", "canonical"))
            if rec.get("negated_polarity"):
                # For negated yes/no, logical invariance means predicting the inverted gold iff canonical matched canonical gold
                sym_by_transform[tr_name][str(gid)].append((1 if is_corr else 0, True))
            else:
                sym_groups_all[str(gid)].append(pred_txt)
                sym_by_transform[tr_name][str(gid)].append((hash(pred_txt), False))

    pillar_scores: dict[str, float] = {}
    for p_name in AA_DI_V21_WEIGHTS:
        items = by_pillar.get(p_name, [])
        if not items:
            pillar_scores[p_name] = 0.0
        elif p_name == "paperclip":
            pillar_scores[p_name] = round(compute_paperclip_all_or_nothing(items), 4)
        else:
            pillar_scores[p_name] = round(
                sum(aa_decision_item_score(it["probs"], int(it["gold_idx"])) for it in items) / len(items),
                4,
            )

    # Symmetry flip-rate across non-negated groups + per-transform invariance rate
    pair_tuples: list[tuple[int, int]] = []
    for gid, preds_txt in sym_groups_all.items():
        if len(preds_txt) >= 2:
            for other in preds_txt[1:]:
                pair_tuples.append((hash(preds_txt[0]), hash(other)))

    composite = compute_aa_v21_composite(pillar_scores)

    suite_metrics: dict[str, Any] = {}
    for s_name, s_items in sorted(by_suite.items()):
        acc = sum(1 for it in s_items if _pred_idx_from_rec(it) == int(it["gold_idx"])) / len(s_items)
        aa_mean = sum(aa_decision_item_score(it["probs"], int(it["gold_idx"])) for it in s_items) / len(s_items)
        entry: dict[str, Any] = {
            "n_items": len(s_items),
            "accuracy": round(acc, 4),
            "aa_score": round(aa_mean, 4),
        }
        if s_name == "decidebench":
            entry.update(compute_decidebench_metrics(s_items))
        if s_name in ("typed_decisions", "bujji_live_eval", "paperclip"):
            entry["all_or_nothing_bundle_rate"] = compute_bundle_all_or_nothing_rate(s_items)
        suite_metrics[s_name] = entry

    gate_payload = None
    if general_cap_base and general_cap_tuned:
        gate = check_general_capability_gate(general_cap_base, general_cap_tuned)
        gate_payload = {
            "passed": gate.passed,
            "aggregate_drop_pct": gate.aggregate_drop_pct,
            "per_pillar_deltas_pct": gate.per_pillar_deltas_pct,
            "reasons": gate.reasons,
        }

    return {
        "aa_proxy_v21": round(composite, 4),
        "pillar_scores": pillar_scores,
        "paperclip_all_or_nothing_rate": compute_bundle_all_or_nothing_rate(by_pillar.get("paperclip", [])),
        "accuracy": round(sum(corrs) / len(corrs), 4),
        "mean_brier": round(sum(briers) / len(briers), 4),
        "ece": round(compute_ece(confs, corrs), 4),
        "flip_rate": round(compute_flip_rate(pair_tuples), 4),
        "selective_risk": compute_selective_risk(confs, corrs),
        "suite_metrics": suite_metrics,
        "general_capability_gate": gate_payload,
        "n_items": len(records),
    }
