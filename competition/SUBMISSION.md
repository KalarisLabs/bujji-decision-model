# Bujji — Open-Weight System 1 Decision Model

**Team lead:** @kalaris-labs  
**Track:** `ft-gemma`  
**Halo Version:** `whitehalo==1.3.0`  
**Weights Repo:** `Kalarislabs/Bujji-26B-A4B-BF16`  
**Live Eval Repo:** `Kalarislabs/Bujji-LiveEval-2026`  
**Public Writeup:** https://bujji.lovable.app  

## Platforms used
- **Firecrawl (`firecrawl`):** Harvested `Bujji-LiveEval-2026` using Research Index (41M+ papers), Gov Index, and live Scrape.
- **White Circle (`white-circle`):** Policy-based RL trajectory grading inside Halo 1.3.0 GRPO.
- **Modal (`modal`):** NVIDIA Blackwell B200 Stage-2 GRPO, NVFP4 QAT recovery, and live `/v1/systemone` serving.
- **Nebius Token Factory (`nebius`):** RLAF probability calibration teacher on verified ground-truth records + utility compute.
- **OpenRouter (`openrouter`):** Frontier closed-model baseline evaluation on `Bujji-LiveEval-2026`.
- **Lovable (`lovable`):** Public zero-sign-in writeup and interactive Decision Arena.
- **Thinking Machines Tinker & Hugging Face:** Stage-1 Tinker SFT (with reproducible `configs/stage1_sft_halo_mirror.yaml` for AWS retrain), HF Jobs `RTX 6000 PRO`, and weights-only Hub hosting.

*(Note: Meta and Baseten credits were intentionally unused.)*
