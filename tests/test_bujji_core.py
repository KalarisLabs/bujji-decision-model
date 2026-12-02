"""
tests/test_bujji_core.py
Comprehensive unit & integration test suite for Project Bujji.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from bujji.autoresearch.budget_guard import (
    MAX_AUTORESEARCH_USD,
    MAX_CONSECUTIVE_REVERTS,
    assert_can_launch,
    record_ledger_entry,
)
from bujji.autoresearch.run_autoresearch import evaluate_ratchet
from bujji.data.cache_rlaf_teachers import ACTIVE_TEACHERS, project_to_verified_ground_truth
from bujji.data.decontaminate import assert_zero_contamination, decontaminate_records
from bujji.data.fetch_hf_datasets import (
    expand_symmetry_permutations,
    is_eval_only_source,
    make_provenance_record,
    render_llm_as_jev_prompt,
)
from bujji.data.verify_dataset import verify_shard
from bujji.evals.aa_decision_index_v21 import (
    AA_DI_V21_WEIGHTS,
    aa_decision_item_score,
    check_general_capability_gate,
    compute_aa_v21_composite,
    compute_ece,
    compute_flip_rate,
)
from bujji.publish.package_submission import PARTNER_TRACKS, write_halo_submission_bundle
from bujji.publish.publish_bujji_hf import audit_staging_export, filter_weights_only_files
from bujji.quant.verify_quant_parity import compute_weights_fingerprint, evaluate_quant_parity
from bujji.runtime.capability_router import resolve_runtime
from bujji.train.bujji_train_config import BujjiTrainConfig
from bujji.train.fit_temperature import fit_temperature
from bujji.train.hf_jobs_launcher import build_hf_job_command, summarize_pure_hf_150_plan
from bujji.train.rlaf_reward_plugin import compute_composite_reward


def test_aa_decision_index_v21_math_and_gates():
    assert abs(sum(AA_DI_V21_WEIGHTS.values()) - 1.0) < 1e-9

    # Confident correct > confident wrong
    s_correct = aa_decision_item_score([0.92, 0.04, 0.04], 1)
    s_wrong = aa_decision_item_score([0.92, 0.04, 0.04], 2)
    assert s_correct > 90.0
    assert s_wrong < 10.0

    comp = compute_aa_v21_composite(
        {
            "paperclip": 76.0,
            "evalsafe": 74.0,
            "omniscience": 70.0,
            "hle": 68.0,
            "symmetry": 92.0,
            "when2call": 88.0,
        }
    )
    assert 75.0 < comp < 79.0

    assert compute_ece([0.9, 0.9], [1, 1]) < 0.15
    assert compute_flip_rate([(1, 1), (2, 1), (3, 3), (1, 1)]) == 0.25

    gate_ok = check_general_capability_gate(
        {"ifeval": 80.0, "mmlu_pro": 70.0},
        {"ifeval": 79.2, "mmlu_pro": 69.5},
    )
    assert gate_ok.passed

    gate_fail = check_general_capability_gate(
        {"ifeval": 80.0, "mmlu_pro": 70.0},
        {"ifeval": 75.0, "mmlu_pro": 69.5},
    )
    assert not gate_fail.passed


def test_dataset_verifier_and_no_synthetic_rule(tmp_path: Path):
    good = make_provenance_record(
        rec_id="rec_1",
        source_repo="jgeuter/DecisionBank",
        source_split="train",
        pillar="evalsafe",
        context="Invoice total is $400.",
        question="Is total above $100?",
        options=["Yes", "No"],
        gold_idx_1based=1,
    )
    shard = tmp_path / "good.jsonl"
    shard.write_text(json.dumps(good) + "\n", encoding="utf-8")
    audit = tmp_path / "audit100.jsonl"
    res = verify_shard(shard, audit_out=audit)
    assert res["total_verified_rows"] == 1
    assert audit.exists()

    # Reject synthetic_llm provenance
    bad = dict(good, label_origin="synthetic_llm")
    bad_shard = tmp_path / "bad.jsonl"
    bad_shard.write_text(json.dumps(bad) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="FORBIDDEN_SYNTHETIC_LABEL"):
        verify_shard(bad_shard, audit_out=audit)

    # Reject held-out eval repo in train builder
    assert is_eval_only_source("jgeuter/OpenDecisions", "test")
    with pytest.raises(PermissionError):
        make_provenance_record("x", "jgeuter/OpenDecisions", "test", "evalsafe", "c", "q", ["a", "b"], 1)


def test_decontamination_and_symmetry():
    ev = [
        {
            "id": "e1",
            "context": "CVE-2026-9999 allows unauthenticated RCE in gateway.",
            "question": "What is the severity?",
        }
    ]
    tr = [
        {
            "id": "t_dup",
            "context": "CVE-2026-9999 allows unauthenticated RCE in gateway.",
            "question": "What is the severity?",
            "options": ["Critical", "Low"],
            "gold_idx": 1,
        },
        {
            "id": "t_clean",
            "context": "Annual tax filing deadline for Form 1040.",
            "question": "Which month is standard?",
            "options": ["April", "December"],
            "gold_idx": 1,
        },
    ]
    clean, rep = decontaminate_records(tr, ev)
    assert rep["exact_overlap_dropped"] == 1
    assert len(clean) == 1
    assert clean[0]["id"] == "t_clean"
    assert_zero_contamination(clean, ev)

    perms = expand_symmetry_permutations(clean[0], multiplier=2)
    assert len(perms) == 2
    for p in perms:
        assert p["options"][p["gold_idx"] - 1] == "April"
    prompt = render_llm_as_jev_prompt(clean[0]["context"], clean[0]["question"], clean[0]["options"])
    assert prompt.endswith("Decision: [")


def test_autoresearch_budget_circuit_breakers(tmp_path: Path):
    ledger = tmp_path / "ledger.jsonl"
    cost = assert_can_launch("sft", "hf_rtx6000_pro", ledger_path=ledger)
    assert cost > 0

    # Trigger 5 consecutive reverts circuit-breaker
    for _ in range(MAX_CONSECUTIVE_REVERTS):
        record_ledger_entry("sft", "hf_rtx6000_pro", 0.63, "REVERT", ledger_path=ledger)
    with pytest.raises(RuntimeError, match="consecutive reverts"):
        assert_can_launch("sft", "hf_rtx6000_pro", ledger_path=ledger)

    # Trigger dollar cap circuit-breaker
    ledger2 = tmp_path / "ledger2.jsonl"
    record_ledger_entry("grpo", "modal_b200", MAX_AUTORESEARCH_USD - 0.5, "KEEP", ledger_path=ledger2)
    with pytest.raises(RuntimeError, match="Autoresearch cap"):
        assert_can_launch("grpo", "modal_b200", ledger_path=ledger2)

    BujjiTrainConfig().validate()
    assert evaluate_ratchet(75.0, 74.5, 1.0, 0.02).decision == "KEEP"
    assert evaluate_ratchet(75.0, 74.5, 2.0, 0.02).decision == "REVERT"


def test_weights_only_hf_double_lock_and_parity(tmp_path: Path):
    staging = tmp_path / "export_clean"
    staging.mkdir()
    (staging / "model-00001-of-00001.safetensors").write_bytes(b"SAFETENSORS_TEST_SHARD")
    (staging / "config.json").write_text('{"model_type": "gemma4"}', encoding="utf-8")
    (staging / "tokenizer.json").write_text("{}", encoding="utf-8")
    (staging / "README.md").write_text("# Bujji FP8\n", encoding="utf-8")

    # Forbidden training artifacts that MUST be blocked
    (staging / "optimizer.pt").write_bytes(b"OPT")
    (staging / "scheduler.pt").write_bytes(b"SCHED")
    ckpt = staging / "checkpoint-100"
    ckpt.mkdir()
    (ckpt / "rng_state.pth").write_bytes(b"RNG")
    (staging / "train.log").write_text("log", encoding="utf-8")
    (staging / ".env").write_text("SECRET=1", encoding="utf-8")

    included, rejected = filter_weights_only_files(staging)
    inc_names = {p.name for p in included}
    rej_names = {p.name for p in rejected}
    assert inc_names == {"model-00001-of-00001.safetensors", "config.json", "tokenizer.json", "README.md"}
    assert {"optimizer.pt", "scheduler.pt", "rng_state.pth", "train.log", ".env"} <= rej_names

    fp = compute_weights_fingerprint(staging)
    parity = evaluate_quant_parity(
        bf16_metrics={"aa_proxy_v21": 74.0, "mean_brier": 0.14, "ece": 0.018, "flip_rate": 0.020},
        quant_metrics={"aa_proxy_v21": 73.7, "mean_brier": 0.141, "ece": 0.019, "flip_rate": 0.021},
        quant_format="fp8",
        weights_fingerprint_sha256=fp,
        out_path=staging / "quant_parity_report.json",
    )
    assert parity["passed"] is True

    audit = audit_staging_export(
        staging_dir=staging,
        precision="fp8",
        require_parity_report=True,
        enforce_size_envelope=False,
    )
    assert audit["weights_fingerprint_sha256"] == fp


def test_capability_router_no_meta_no_baseten_and_3teachers(tmp_path: Path):
    # Ensure no Meta or Baseten in teachers or partner tracks
    assert set(ACTIVE_TEACHERS) == {"nebius", "openai", "mistral"}
    assert "baseten" not in PARTNER_TRACKS
    assert "meta" not in PARTNER_TRACKS

    env_file = tmp_path / ".env"
    env_file.write_text("FIRECRAWL_API_KEY=dummy_fc\n", encoding="utf-8")
    rt = resolve_runtime(env_path=env_file, out_path=tmp_path / "rt.json", probe_tinker=False)
    assert rt.stage1_backend == "halo_mirror"
    assert rt.competition_track == "ft-gemma"
    assert rt.env_readiness["FIRECRAWL_API_KEY"] is True

    # RLAF teacher projection & composite reward & temperature fit
    proj = project_to_verified_ground_truth([0.3, 0.5, 0.2], gold_idx_1based=1)
    assert proj[0] > proj[1] and proj[0] > proj[2]
    assert compute_composite_reward([0.9, 0.05, 0.05], 1) > 0.5

    cal = fit_temperature([[2.0, 0.1], [0.2, 1.8]], [1, 2], out_path=tmp_path / "temp.json")
    assert 0.2 <= cal["temperature_T"] <= 5.0

    bundle = write_halo_submission_bundle(
        track=rt.competition_track,
        team_lead_github="kalaris-labs",
        hf_model_repo=rt.hf_repos["bf16"],
        out_dir=tmp_path / "comp",
    )
    assert Path(bundle["submission_yaml"]).exists()
    assert Path(bundle["submission_md"]).exists()

    plan_150 = summarize_pure_hf_150_plan()
    assert plan_150["planned_cost_usd"] <= 150.0
    job = build_hf_job_command("stage1_sft", "halo launch sft configs/stage1_sft_halo_mirror.yaml", timeout="8h")
    assert "--timeout" in job.command and "8h" in job.command
