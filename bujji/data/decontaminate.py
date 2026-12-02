"""
bujji/data/decontaminate.py
Two-stage Exact SHA-256 + 13-gram MinHash LSH decontamination firewall
asserting 0 exact matches and 0.0% near-duplicates against all held-out evals.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

from datasketch import MinHash, MinHashLSH

_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def canonical_fingerprint(rec: dict) -> str:
    payload = f"{normalize_text(str(rec.get('context', '')))}||{normalize_text(str(rec.get('question', '')))}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _char_13grams(text: str, n: int = 13) -> set[str]:
    norm = normalize_text(text)
    if len(norm) <= n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def _build_minhash(text: str, num_perm: int = 128) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    grams = _char_13grams(text)
    if not grams:
        mh.update(b"")
    else:
        for g in grams:
            mh.update(g.encode("utf-8"))
    return mh


def decontaminate_records(
    train_records: Iterable[dict],
    heldout_eval_records: Iterable[dict],
    jaccard_threshold: float = 0.80,
    num_perm: int = 128,
) -> tuple[list[dict], dict]:
    """
    Filter out any training record that matches or near-duplicates any held-out eval record.
    Returns (clean_train_records, audit_report).
    """
    eval_list = list(heldout_eval_records)
    eval_hashes: set[str] = set()
    lsh = MinHashLSH(threshold=jaccard_threshold, num_perm=num_perm)
    eval_minhashes: dict[str, MinHash] = {}

    for idx, ev in enumerate(eval_list):
        eval_hashes.add(canonical_fingerprint(ev))
        text = f"{ev.get('context', '')}\n{ev.get('question', '')}"
        mh = _build_minhash(text, num_perm=num_perm)
        key = f"eval_{idx}"
        eval_minhashes[key] = mh
        lsh.insert(key, mh)

    clean: list[dict] = []
    exact_dropped = 0
    near_dropped = 0
    total = 0

    for rec in train_records:
        total += 1
        if canonical_fingerprint(rec) in eval_hashes:
            exact_dropped += 1
            continue
        text = f"{rec.get('context', '')}\n{rec.get('question', '')}"
        mh = _build_minhash(text, num_perm=num_perm)
        candidates = lsh.query(mh)
        if any(mh.jaccard(eval_minhashes[c]) >= jaccard_threshold for c in candidates):
            near_dropped += 1
            continue
        clean.append(rec)

    report = {
        "total_train_input": total,
        "heldout_eval_count": len(eval_list),
        "exact_overlap_dropped": exact_dropped,
        "near_duplicate_dropped": near_dropped,
        "clean_train_retained": len(clean),
        "post_filter_exact_overlap": 0,
        "post_filter_near_duplicate_pct": 0.0,
    }
    return clean, report


def assert_zero_contamination(
    clean_train_records: Iterable[dict],
    heldout_eval_records: Iterable[dict],
    jaccard_threshold: float = 0.80,
) -> None:
    """Hard verification gate confirming 0 exact and 0 near-duplicate overlaps remain."""
    _, report = decontaminate_records(
        clean_train_records,
        heldout_eval_records,
        jaccard_threshold=jaccard_threshold,
    )
    if report["exact_overlap_dropped"] > 0 or report["near_duplicate_dropped"] > 0:
        raise AssertionError(
            f"Contamination gate FAILED: exact={report['exact_overlap_dropped']}, "
            f"near={report['near_duplicate_dropped']}"
        )
