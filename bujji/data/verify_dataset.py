"""
bujji/data/verify_dataset.py
Local/Modal deterministic schema verifier (replaces Baseten REPL dependency).
Rejects synthetic_llm provenance, verifies 1-based gold_idx, and exports Halo
Eval Gate #5 mandatory 100-row human inspection sample.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

REQUIRED_KEYS = {
    "id",
    "source_repo",
    "source_split",
    "pillar",
    "context",
    "question",
    "options",
    "gold_idx",
    "provenance_sha256",
}


def verify_shard(
    jsonl_path: str | Path,
    audit_out: str | Path = "runs/halo_gate5_audit_100.jsonl",
    seed: int = 2026,
) -> dict:
    """Verify normalized JSONL decision dataset shard and export 100-row audit sample."""
    src = Path(jsonl_path)
    if not src.exists():
        raise FileNotFoundError(f"Dataset shard not found: {src}")

    rows: list[dict] = []
    errors: list[tuple[int, str]] = []
    seen_ids: set[str] = set()
    pillar_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()

    with src.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            rec = json.loads(line)
            missing = REQUIRED_KEYS - set(rec.keys())
            if missing:
                errors.append((line_no, f"missing_keys:{sorted(missing)}"))
                continue
            rec_id = str(rec["id"])
            if rec_id in seen_ids:
                errors.append((line_no, f"duplicate_id:{rec_id}"))
                continue
            seen_ids.add(rec_id)

            opts = rec["options"]
            gold = rec["gold_idx"]  # 1-indexed matching LLM-as-Jev Decision: [1]..[k]
            if not isinstance(opts, list) or not (2 <= len(opts) <= 9):
                errors.append(
                    (line_no, f"invalid_option_count:{len(opts) if isinstance(opts, list) else 'non-list'}")
                )
                continue
            if any((not isinstance(o, str) or not o.strip()) for o in opts):
                errors.append((line_no, "empty_option_text"))
                continue
            if len({o.strip().lower() for o in opts}) != len(opts):
                errors.append((line_no, "duplicate_option_text"))
                continue
            if not isinstance(gold, int) or isinstance(gold, bool) or not (1 <= gold <= len(opts)):
                errors.append((line_no, f"gold_idx_out_of_range:{gold}/{len(opts)}"))
                continue
            if rec.get("label_origin") == "synthetic_llm":
                errors.append((line_no, "FORBIDDEN_SYNTHETIC_LABEL"))
                continue

            pillar_counts[str(rec["pillar"])] += 1
            source_counts[str(rec["source_repo"])] += 1
            rows.append(rec)

    if errors:
        raise ValueError(f"Dataset integrity failed with {len(errors)} errors: {errors[:10]}")

    rng = random.Random(seed)
    sample_100 = rng.sample(rows, min(100, len(rows)))
    audit_path = Path(audit_out)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", encoding="utf-8") as out:
        for item in sample_100:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")

    shard_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    return {
        "total_verified_rows": len(rows),
        "error_count": 0,
        "shard_sha256": shard_sha,
        "audit_sample_path": str(audit_path),
        "audit_sample_count": len(sample_100),
        "pillar_distribution": dict(pillar_counts),
        "source_distribution": dict(source_counts),
    }
