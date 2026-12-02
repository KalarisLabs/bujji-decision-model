"""
bujji/publish/package_submission.py
Generates Halo Competition `competition/submission.yaml` and `competition/SUBMISSION.md`
with mandatory 3-place partner disclosure (omitting Meta & Baseten).
"""
from __future__ import annotations

from pathlib import Path
import yaml

PARTNER_TRACKS = [
    "firecrawl",
    "white-circle",
    "modal",
    "nebius",
    "openrouter",
    "lovable",
]


def write_halo_submission_bundle(
    track: str,
    team_lead_github: str,
    hf_model_repo: str,
    hf_eval_repo: str = "Kalarislabs/Bujji-LiveEval-2026",
    writeup_url: str = "https://bujji.lovable.app",
    out_dir: Path | str = "competition",
    final_review: bool = False,
) -> dict[str, str]:
    """Write `submission.yaml` and `SUBMISSION.md` with synchronized 3-place partner disclosure."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    submission_yaml = {
        "project_name": "Bujji — Open-Weight System 1 Decision Model",
        "team_lead": f"@{team_lead_github.lstrip('@')}",
        "track": track,
        "halo_version": "1.3.0",
        "final_review": final_review,
        "setup_minutes_estimate": 21,
        "model_repo": hf_model_repo,
        "eval_dataset_repo": hf_eval_repo,
        "writeup_url": writeup_url,
        "partner_tracks": PARTNER_TRACKS,
        "partner": {
            "firecrawl": "Built zero-contamination Bujji-LiveEval-2026 via Research Index, Gov Index, and live Scrape.",
            "white-circle": "Stage-2 Halo 1.3.0 GRPO policy compliance & safety trajectory grading.",
            "modal": "Blackwell B200 Stage-2 GRPO, NVFP4 QAT recovery, and /v1/systemone serverless demo.",
            "nebius": "Nebius Token Factory RLAF calibration teacher & utility cloud.",
            "openrouter": "Frontier closed-model baseline comparisons on Bujji-LiveEval-2026.",
            "lovable": "Public zero-sign-in technical writeup & interactive System 1 Decision Arena.",
            "thinking-machines-tinker": "Stage-1 SFT via tinker_cookbook.recipes.decisions (with Halo 1.3.0 AWS mirror).",
            "huggingface": "RTX 6000 PRO HF Jobs + weights-only Model & LiveEval Dataset Hub hosting.",
        },
    }
    yaml_path = out / "submission.yaml"
    yaml_path.write_text(yaml.safe_dump(submission_yaml, sort_keys=False), encoding="utf-8")

    md_content = f"""# Bujji — Open-Weight System 1 Decision Model

**Team lead:** @{team_lead_github.lstrip('@')}  
**Track:** `{track}`  
**Halo Version:** `whitehalo==1.3.0`  
**Weights Repo:** `{hf_model_repo}`  
**Live Eval Repo:** `{hf_eval_repo}`  
**Public Writeup:** {writeup_url}  

## Platforms used
- **Firecrawl (`firecrawl`):** Harvested `Bujji-LiveEval-2026` using Research Index (41M+ papers), Gov Index, and live Scrape.
- **White Circle (`white-circle`):** Policy-based RL trajectory grading inside Halo 1.3.0 GRPO.
- **Modal (`modal`):** NVIDIA Blackwell B200 Stage-2 GRPO, NVFP4 QAT recovery, and live `/v1/systemone` serving.
- **Nebius Token Factory (`nebius`):** RLAF probability calibration teacher on verified ground-truth records + utility compute.
- **OpenRouter (`openrouter`):** Frontier closed-model baseline evaluation on `Bujji-LiveEval-2026`.
- **Lovable (`lovable`):** Public zero-sign-in writeup and interactive Decision Arena.
- **Thinking Machines Tinker & Hugging Face:** Stage-1 Tinker SFT (with reproducible `configs/stage1_sft_halo_mirror.yaml` for AWS retrain), HF Jobs `RTX 6000 PRO`, and weights-only Hub hosting.

*(Note: Meta and Baseten credits were intentionally unused.)*
"""
    md_path = out / "SUBMISSION.md"
    md_path.write_text(md_content, encoding="utf-8")
    return {"submission_yaml": str(yaml_path), "submission_md": str(md_path)}
