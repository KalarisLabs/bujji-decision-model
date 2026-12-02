# Bujji — Open-Weight System 1 Decision Model (`<PRECISION>`)

**Organization:** Kalaris Labs  
**Base Model:** `<BASE_MODEL_ID>`  
**Halo Competition Track:** `<COMPETITION_TRACK>` (`whitehalo==1.3.0`)  
**License:** Base model weights license (`<BASE_LICENSE>`); separable recipes & evals under Apache 2.0  

---

## Frank & Open Summary

**Bujji** is an open-weight, architecture-preserving **System 1 Decision Model** built by a solo researcher at **Kalaris Labs** for the **White Circle Halo Post-Training Competition** (Dec 1–10, 2026).

Instead of generating verbose prose or attaching a destructive custom classification head, Bujji uses the **`LLM-as-Jev`** (`arXiv:2610.02076`) bracketed numeric logit interface (`Decision: [` $\rightarrow$ `1]..k]`), keeping general reasoning, math, vision, and tool-calling capabilities intact while returning calibrated probabilities in a single forward pass—and escalating to System 2 thinking when calibrated confidence $p_{\max} < \tau$.

### What Was Actually Used (Full Transparency)
- **Stage-1 SFT:** Thinking Machines Tinker (`tinker_cookbook.recipes.decisions`) + reproducible **Halo 1.3.0 Mirror YAML** (`configs/stage1_sft_halo_mirror.yaml`), trained on verified real Hugging Face datasets (`DecisionBank`, `nvidia/When2Call`, `LocalLLaMA/typed-decisions`, `nace-ai/drex-decision-models`, `SecJev-Corpus` 80% split, `DocVQA`/`CORD`/`Kleister-NDA`) + **15% verified general replay** + **2×–4× option-order symmetry permutations**.
- **Zero Unverified Synthetic Labels:** Teacher APIs (**Nebius Token Factory**, **OpenAI**, **Mistral**) were used strictly for Drex-style **RLAF** soft probability calibration on already-verified ground-truth records—never to fabricate labels. *(Meta and Baseten were intentionally not used.)*
- **Stage-2 RL:** **Halo 1.3.0** (`:blackwell-1.3.0`) **GRPO** optimizing strictly proper scoring rules (**Brier + Log + Spherical**), **AA-Symmetry Flip Penalty**, **Decision-Hijacking Penalty**, **White Circle Policy Grading**, and a **KL anchor**, followed by post-hoc **Temperature Scaling ($T^*$)** on 500 held-out rows.
- **Blackwell Quantization:** **NVIDIA ModelOpt** (`FP8` E4M3 / `NVFP4` E2M1 group-16) with MoE router gates, LM head, norms, embeddings, and vision tower protected in `bfloat16`.
- **Weights-Only Release:** This repository contains **only** clean weights, config, tokenizer, calibration metadata, and parity report—zero optimizer states or training checkpoints.

---

## Measured Benchmarks (3-Seed Mean ± Std)

> *All `<MEASURED>` cells are populated strictly from automated `run_3seed_benchmark.py` and `verify_quant_parity.py` outputs—never extrapolated.*

| Variant | AA Proxy v2.1 | Paperclip (30%) | EvalSafe (15%) | Omniscience (15%) | HLE (15%) | Symmetry (15%) | When2Call (10%) | ECE | Flip-Rate | Blackwell Latency (p50) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base Model | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` |
| **Bujji (BF16)** | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` |
| **Bujji (FP8)** | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` |
| **Bujji (NVFP4)** | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` | `<MEASURED>` |

### Honest Limitations
1. **Training Scale vs. Mega-Clusters:** Proprietary leaders (`Liquid d1.3-ultra` at `76.4`, `Base Labs Bison 31B` at `75.9`) trained on multi-million-row private corpora across multi-node clusters, whereas Bujji was trained solo within `$475` raw GPU + `$840` API competition credits.
2. **Public `AA-Paperclip` Proxy:** Official `AA-Paperclip` is private; our `Bujji-LiveEval-2026` uses externally verified live Firecrawl Research/Gov documents as a clean unseen proxy.
3. **Knowledge Cutoff & Tools:** Like any 25B–26B MoE, factual recall on rare entities relies on external context/retrieval (or System 2 escalation when $p_{\max} < \tau$).
