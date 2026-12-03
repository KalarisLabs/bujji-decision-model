"""
bujji/publish/publish_bujji_hf.py
Automated Weights-Only Hugging Face Hub Publisher for Project Bujji.

Guarantees ZERO optimizer states, scheduler states, intermediate checkpoints,
or cache bloat ever reach Hugging Face Hub via a strict double-lock
(allow_patterns + ignore_patterns + pre-upload file/size/secret audit).
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
from pathlib import Path
from typing import Iterable

from bujji.quant.verify_quant_parity import compute_weights_fingerprint

ALLOW_PATTERNS = (
    "*.safetensors",
    "model.safetensors.index.json",
    "config.json",
    "generation_config.json",
    "hf_quant_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "preprocessor_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "temperature_calibration.json",
    "quant_parity_report.json",
    "README.md",
    "LICENSE",
    "NOTICE",
)

IGNORE_PATTERNS = (
    "*optimizer*",
    "*scheduler*",
    "*rng_state*",
    "*global_step*",
    "*checkpoint-*",
    "*.pt",
    "*.pth",
    "*.bin",
    "*.ckpt",
    "*.log",
    "*.sqlite",
    "*.db",
    "wandb/*",
    ".env*",
    "__pycache__/*",
    ".git/*",
)

SIZE_ENVELOPE_GB = {
    "bf16": (1.0, 56.0),
    "fp8": (0.5, 32.0),
    "nvfp4": (0.3, 19.0),
}

_SECRET_RE = re.compile(r"(fc-[a-f0-9]{16,}|hf_[A-Za-z0-9]{16,}|tj_[a-f0-9]{16,}|wc-[A-Za-z0-9]{16,}|sk-[A-Za-z0-9\-_]{16,})")


def _matches_any(rel_posix: str, patterns: Iterable[str]) -> bool:
    name = Path(rel_posix).name
    return any(fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(name, pat) for pat in patterns)


def filter_weights_only_files(staging_dir: Path | str) -> tuple[list[Path], list[Path]]:
    """
    Double-lock filter: a file is included ONLY IF it matches ALLOW_PATTERNS
    AND does NOT match IGNORE_PATTERNS. Returns (included, rejected).
    """
    root = Path(staging_dir)
    if not root.exists():
        raise FileNotFoundError(f"Staging directory not found: {root}")

    included: list[Path] = []
    rejected: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if _matches_any(rel, IGNORE_PATTERNS):
            rejected.append(p)
        elif _matches_any(rel, ALLOW_PATTERNS):
            included.append(p)
        else:
            rejected.append(p)
    return included, rejected


def audit_staging_export(
    staging_dir: Path | str,
    precision: str,
    require_parity_report: bool = True,
    enforce_size_envelope: bool = True,
) -> dict:
    """
    Pre-upload audit verifying:
    1. Clean double-lock file filtering (weights/config/tokenizer/README only).
    2. At least one .safetensors shard + config.json + README.md present.
    3. Zero hardcoded API keys in text configs/cards.
    4. Optional size envelope + cryptographic parity SHA binding check.
    """
    root = Path(staging_dir)
    included, rejected = filter_weights_only_files(root)
    names = {p.relative_to(root).as_posix() for p in included}

    if not any(n.endswith(".safetensors") for n in names):
        raise ValueError("Pre-upload audit FAILED: no .safetensors weight files found")
    for req in ("config.json", "README.md"):
        if req not in names:
            raise ValueError(f"Pre-upload audit FAILED: missing required file {req}")

    # Secret scan over small text artifacts
    for p in included:
        if p.suffix in {".json", ".md", ".txt", ".jinja"} and p.stat().st_size < 5 * 1024 * 1024:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if _SECRET_RE.search(txt):
                raise ValueError(f"Pre-upload audit FAILED: secret pattern detected in {p.name}")

    total_bytes = sum(p.stat().st_size for p in included)
    total_gb = total_bytes / (1024 ** 3)
    if enforce_size_envelope and precision in SIZE_ENVELOPE_GB:
        lo, hi = SIZE_ENVELOPE_GB[precision]
        if not (lo <= total_gb <= hi):
            raise ValueError(
                f"Pre-upload audit FAILED: {precision} size {total_gb:.2f} GB outside [{lo}, {hi}] GB envelope"
            )

    fingerprint = compute_weights_fingerprint(root)
    if require_parity_report and precision in ("fp8", "nvfp4"):
        rep_path = root / "quant_parity_report.json"
        if not rep_path.exists():
            raise ValueError(f"Pre-upload audit FAILED: missing quant_parity_report.json for {precision}")
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        if not rep.get("passed"):
            raise ValueError("Pre-upload audit FAILED: quant parity gate did not pass")
        if rep.get("weights_fingerprint_sha256") != fingerprint:
            raise ValueError("Pre-upload audit FAILED: parity report SHA does not match staged weights")

    return {
        "staging_dir": str(root),
        "precision": precision,
        "included_files": [p.relative_to(root).as_posix() for p in included],
        "rejected_files": [p.relative_to(root).as_posix() for p in rejected],
        "total_bytes": total_bytes,
        "total_gb": round(total_gb, 4),
        "weights_fingerprint_sha256": fingerprint,
    }


def publish_weights_only(
    staging_dir: Path | str,
    repo_id: str,
    precision: str,
    manifest_out: Path | str = "competition/weights_manifest.json",
    private: bool = False,
    dry_run: bool = False,
    enforce_size_envelope: bool = True,
) -> dict:
    """Audit and upload weights-only export to Hugging Face Hub, pinning 40-char commit SHA."""
    audit = audit_staging_export(
        staging_dir=staging_dir,
        precision=precision,
        require_parity_report=(precision in ("fp8", "nvfp4")),
        enforce_size_envelope=enforce_size_envelope,
    )

    if dry_run:
        return {"repo_id": repo_id, "dry_run": True, "audit": audit, "commit_sha": None}

    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN is required to publish weights to Hugging Face Hub")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    commit_info = api.upload_folder(
        folder_path=str(staging_dir),
        repo_id=repo_id,
        repo_type="model",
        allow_patterns=list(ALLOW_PATTERNS),
        ignore_patterns=list(IGNORE_PATTERNS),
        commit_message=f"Release Bujji ({precision}) weights-only [fp={audit['weights_fingerprint_sha256'][:12]}]",
    )
    commit_sha = getattr(commit_info, "oid", None) or str(commit_info)

    manifest_path = Path(manifest_out)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    existing[repo_id] = {
        "precision": precision,
        "commit_sha": commit_sha,
        "weights_fingerprint_sha256": audit["weights_fingerprint_sha256"],
        "total_gb": audit["total_gb"],
    }
    manifest_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return {"repo_id": repo_id, "commit_sha": commit_sha, "audit": audit}
