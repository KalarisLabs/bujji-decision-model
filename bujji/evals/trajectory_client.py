"""
bujji/evals/trajectory_client.py
Integration with Trajectory AI (`trajectory-sdk`) for continual-learning traces,
benchmark discovery, and post-training evaluation loops.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


def probe_trajectory_capabilities(
    env_path: Path | str = ".env",
    out_path: Path | str = "runs/trajectory_probe.json",
) -> dict[str, Any]:
    """Read-only capability & account probe against live Trajectory AI API."""
    if Path(env_path).exists():
        load_dotenv(env_path, override=False)

    api_key = os.getenv("TRAJECTORY_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("TRAJECTORY_API_KEY missing in environment / .env")

    from trajectory import Client

    client = Client(api_key=api_key)
    resources = [
        name
        for name in dir(client)
        if not name.startswith("_") and not name.startswith("with_") and name not in ("api_key", "base_url", "timeout", "max_retries", "close", "copy", "delete", "get", "get_api_list", "patch", "post", "put", "request", "qs", "auth_headers", "custom_auth", "default_headers", "default_query", "platform_headers", "user_agent", "is_closed")
    ]

    summary: dict[str, Any] = {
        "probed_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": str(getattr(client, "base_url", "https://api.trajectory.ai")),
        "resources": resources,
        "organization": None,
        "eval_models": [],
        "rl_trainable_models": [],
        "projects": [],
        "gemma4_in_trajectory_rl": False,
        "errors": {},
    }

    for key, fn in (
        ("organization", lambda: client.organizations.retrieve_current()),
        ("eval_models", lambda: client.evals.list_models()),
        ("rl_trainable_models", lambda: client.rl.list_models()),
        ("projects", lambda: client.projects.list()),
    ):
        try:
            resp = fn()
            if key == "organization":
                summary["organization"] = json.loads(resp.model_dump_json()) if hasattr(resp, "model_dump_json") else str(resp)
            elif key in ("eval_models", "rl_trainable_models"):
                items = getattr(resp, "items", resp) or []
                slugs = [getattr(m, "base_model_slug", str(m)) for m in list(items)]
                summary[key] = slugs
                if key == "rl_trainable_models":
                    summary["gemma4_in_trajectory_rl"] = any("gemma" in s.lower() for s in slugs)
            elif key == "projects":
                items = getattr(resp, "items", resp) or []
                summary["projects"] = [
                    {
                        "agent_id": getattr(p, "agent_id", None),
                        "name": getattr(p, "name", None),
                        "benchmark_count": getattr(p, "benchmark_count", 0),
                    }
                    for p in list(items)
                ]
        except Exception as exc:
            summary["errors"][key] = f"{type(exc).__name__}: {str(exc)[:240]}"

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def export_bujji_eval_to_trajectory_format(
    records: list[dict[str, Any]],
    model_name: str = "Kalarislabs/Bujji-26B-A4B-BF16",
    session_prefix: str = "bujji-liveeval",
) -> list[dict[str, Any]]:
    """Convert Bujji verified decision items into Trajectory event records."""
    now_iso = datetime.now(timezone.utc).isoformat()
    events: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        events.append(
            {
                "event_type": "decision.evaluated",
                "session_id": f"{session_prefix}-{rec.get('id', idx)}",
                "timestamp": now_iso,
                "properties": {
                    "model": model_name,
                    "pillar": rec.get("pillar", "unknown"),
                    "gold_idx": rec.get("gold_idx"),
                    "n_options": len(rec.get("options") or []),
                    "source_repo": rec.get("source_repo", "verified"),
                },
            }
        )
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description="Trajectory AI Probe & Trace Bridge for Project Bujji")
    parser.add_argument("--probe", action="store_true", help="Probe Trajectory AI resources, models & benchmarks")
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(probe_trajectory_capabilities(), indent=2, default=str))


if __name__ == "__main__":
    main()
