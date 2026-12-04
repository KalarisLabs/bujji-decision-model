![Bujji Decision Model by KalarisLabs](assets/bujji_hero.jpg)

# Bujji — KalarisLabs System 1 Decision Model

![Base Gemma-4 26B-A4B MoE](https://img.shields.io/badge/Base-Gemma--4%2026B--A4B%20MoE%20(3.8B%20Active)-0E9F6E?style=flat-square)
![22.25ms Blackwell FP8](https://img.shields.io/badge/vLLM%20FP8%20Blackwell-22.25ms%20p50%20(%3C45ms%20CRUSHED)-0E9F6E?style=flat-square)
![Stage-2 RLCD2 GRPO](https://img.shields.io/badge/RL-Stage--2%20RLCD%C2%B2%20Offline%20GRPO-111827?style=flat-square)
![Calibration T*](https://img.shields.io/badge/Temp%20Calibration-T*%20%3D%200.981511-0E9F6E?style=flat-square)
![Symmetry Flip Rate](https://img.shields.io/badge/Symmetry%20Flip--Rate-0.83%25%20(1%2F120)-0E9F6E?style=flat-square)
![Quantization](https://img.shields.io/badge/Blackwell%20Quant-MXFP8%20%2B%20NVFP4%20Verified-111827?style=flat-square)
![Decontamination](https://img.shields.io/badge/Eval%20Contamination-0.00%25%20Verified-0E9F6E?style=flat-square)

**Bujji** (`Kalarislabs/Bujji`) is KalarisLabs' open-weight **System 1 Decision Model** built on `google/gemma-4-26B-A4B-it` (`26.8B` total / `3.8B` active MoE parameters) via architecture-preserving **`LLM-as-Jev`** single-token probability calibration (`Decision: [` → `1]..k]`), **Halo `v1.3.0`** MoE-aware post-training (`EP` expert LoRA + streaming merge), Stage-2 **`RLCD²` Offline GRPO**, and convex temperature scaling (`T* = 0.981511`).

---

## Executive Highlights (`n = 1,256` Held-Out + `n = 216` vLLM Blackwell Parity)

- **22.25 ms p50 Latency on Blackwell (`< 45 ms` Target Crushed 2×):** Verified via `vLLM` v1 (`CUDA Graphs + FlashInfer + Prefix Caching` on RTX PRO 6000) — even **p95 (`40.75 ms`)** beats the `45 ms` SLA with **`92.13%`** accuracy (`489,041` KV cache tokens, `28.53 GiB` runtime footprint).
- **+6.53% Overall Decision Accuracy:** Jumps from `77.55%` (Base Gemma-4 26B-A4B) to **`84.08%`** on `n = 1,256` held-out items (`98.75%` on the 80-item `Bujji-LiveEval-2026` slice).
- **+28.86 pts on Tool/Abstention Calibration (`When2Call`):** Surges from `44.46` → **`73.32`** on held-out `nvidia/When2Call`.
- **0.83% Option-Order Symmetry Flip-Rate:** Only **1 flip across 120 reversed pairs** (`2×` cleaner than Stage-1's `1.67%`, and `5×` cleaner than Drex's `4.2%`).
- **3.6× Cleaner Confidence Calibration (`ECE`):** Drops Expected Calibration Error from `0.2058` → **`0.0567`** on `1,256` items (**`0.0472`** under vLLM FP8 on `216` items) while cutting Mean Brier error by **`-46.4%`**.
- **Verified Blackwell Low-Precision Exports:** `MXFP8` (`26.98 GiB`, max dequant relerr `0.0277 / 0.08`) and `NVFP4` (`16.78 GiB`, max dequant relerr `0.0957 / 0.25`) pass full Halo `quantize_to_lowp.py --verify` with **zero skipped layers**.

---

## Architecture & 3-Stage Post-Training Pipeline

| Stage | Objective & Stack | Data & Compute | Key Output / Metric |
|---|---|---|---|
| **Stage 1 + 1.5 Unified SFT** | `LLM-as-Jev` option-index calibration + hard-reasoning / safety replay (`HALO_FLEX_SLIDING=0`, PEFT + EP expert LoRA) | `77,099` decontaminated verified rows (`51,438` SFT + `25,661` calibration incl. 3,000 Mistral RLAF rows) | `86.58` AA Proxy v2.1, `0.0352` ECE, `0.1082` Brier |
| **Stage 2 `RLCD²` Offline GRPO** | Halo `1.3.0` `OfflineGRPO` (`ReferenceMode.ADAPTERS_OFF`, `loss_type=dapo`, anti-collapse `(r - p_theta)` rewards, `kl_beta=0.04`) | `3,000` stratified RL groups (`paperclip: 800`, `when2call: 600`, `evalsafe: 600`, `hle: 500`, `omniscience: 300`, `secjev: 200`) on `rtx-pro-6000` | `84.08%` Acc, `73.32` When2Call, `74.21` EvalSafe, **`0.83%` Flip-Rate** |
| **Post-Hoc Temp Calibration (`T*`)** | Convex 1D grid + 30-step golden-section NLL minimization over 500 held-out stratified rows | `500` calibration rows (`/tmp/bujji_s2_export`) | **`T* = 0.981511`** (`NLL 0.211127 → 0.211079`) |
| **Blackwell Low-Precision (`MXFP8` / `NVFP4`)** | Halo `quantize_to_lowp.py --verify` protecting routers, embeddings, and norms in BF16 | `150` expert/linear weights quantized, `0` skipped | `26.98 GiB` MXFP8 (`0.0277` relerr), `16.78 GiB` NVFP4 (`0.0957` relerr) |

---

## Model Family & Verified Quantization Integrity

| Variant | Precision | Size (`GiB`) | HF Commit / SHA256 | 12-Suite Acc (`n=2,260`) & Parity | Hugging Face Repo |
|---|---|---:|---|---|---|
| **Bujji (Flagship Hub)** | Multi-precision | — | Canonical family hub | `vLLM` + `All-3` benchmarks | [`Kalarislabs/Bujji`](https://huggingface.co/Kalarislabs/Bujji) |
| **Bujji-26B-A4B (BF16)** | `BF16` (`T*=0.981511`) | `48.10 GiB` | `56b88c94` (11 shards) | **`81.42%`** (`33.48 ms` vLLM) | [`Kalarislabs/Bujji-26B-A4B-BF16`](https://huggingface.co/Kalarislabs/Bujji-26B-A4B-BF16) |
| **Bujji-FP8 (`MXFP8`)** | `e4m3fn` (blk-32) | `26.98 GiB` | `c04e429d` (`sha256: 5eeb9b5e...`) | **`81.59%` (`+0.17%` vs BF16, `22.25 ms` vLLM)** | [`Kalarislabs/Bujji-FP8`](https://huggingface.co/Kalarislabs/Bujji-FP8) |
| **Bujji-NVFP4 (`NVFP4`)** | `e2m1` (blk-16) | `16.78 GiB` | `bf9c3527` (`sha256: 9b5690df...`) | **`80.58%` (`-0.84%` vs BF16)** · `0.0957` relerr | [`Kalarislabs/Bujji-NVFP4`](https://huggingface.co/Kalarislabs/Bujji-NVFP4) |

---

## Held-Out Benchmark Suite (`n = 1,256` Items, RTX PRO 6000)

![Bujji Decision Index Positioning](results/charts/bujji_decision_index_hero_dark.png)

| Metric (`n = 1,256` Held-Out) | Base Gemma-4 26B-A4B | Bujji Stage-1+1.5 BF16 | **Bujji Stage-2 `RLCD²` BF16** | Stage-2 vs. Base |
|---|---:|---:|---:|---|
| **AA Decision Index v2.1 Proxy** | `83.49` | `86.58` *(S1 run)* | **`85.74`** | **`+2.25 pts`** |
| **Overall Accuracy** | `77.55%` | `84.00%` | **`84.08%`** | **`+6.53%`** |
| **Mean Brier Score** *(lower is better)* | `0.2112` | `0.1082` | **`0.1133`** | **`-46.4%`** |
| **Calibration `ECE`** *(lower is better)* | `0.2058` | `0.0352` | **`0.0567`** | **`3.6×` cleaner** |
| **When2Call** (`nvidia/When2Call:mcq`, 250) | `44.46` | `71.65` | **`73.32`** | **`+28.86 pts`** |
| **EvalSafe** (`OpenDecisions` + `CTI-Bench`) | `70.74` | `73.52` | **`74.21`** | **`+3.47 pts`** |
| **HLE / MMLU-Pro** (`MMLU-Pro:validation`, 70) | `81.03` | `88.10` | **`81.36`** | `+0.33 pts` |
| **Paperclip** (`OpenDecisions` 400) | `91.45` | `89.27` | **`88.53`** | `-2.92 pts` *(Phase 5 target)* |
| **Symmetry Flip-Rate** *(120 reversed pairs)* | `0.00%` | `1.67%` | **`0.83%`** *(1/120)* | **Best post-trained symmetry** |
| **Serving p50 Latency (`vLLM` FP8 / BF16)** | `137.50 ms` *(eager)* | `141.42 ms` *(eager)* | **`22.25 ms` FP8 / `33.48 ms` BF16** | **6.2× faster than Base** |

### Flagship KalarisLabs Visual Benchmarks
![Decision Models Benchmark Matrix](results/charts/bujji_benchmark_table_card.png)
![Artificial Analysis Decision Index](results/charts/bujji_aa_decision_index_bars.png)
![Latency & Efficiency Brackets](results/charts/bujji_efficiency_brackets_twin.png)
![Pillar Breakdown](results/charts/bujji_pillar_breakdown_bars.png)
![Pareto Frontier](results/charts/bujji_pareto_decision_index_light.png)
![Multi-Metric Diagnostics](results/charts/bujji_lollipop_metrics_grid.png)

---

## All-3-Versions 12-Suite Decision Model Benchmark (`n = 2,260 × 4`)

End-to-end single-pass System 1 evaluation of all three shipped Bujji checkpoints (`Kalarislabs/Bujji-FP8` reconstructed via Halo `BlockScaledTensor` dequantization, `Kalarislabs/Bujji-26B-A4B-BF16`, and `Kalarislabs/Bujji-NVFP4`) against `google/gemma-4-26B-A4B-it` across `12` Decision, Judging, Tool-Use, Reasoning, and Safety benchmarks plus `120` option-order symmetry pairs — see [results/all3_versions_decision_benchmark.json](results/all3_versions_decision_benchmark.json).

| Benchmark Suite (`n = 2,260` Total) | **Bujji-FP8 (`MXFP8`)** | **Bujji-BF16** | **Bujji-NVFP4** | Base Gemma-4 26B-A4B | **FP8 vs. Base** |
|---|---:|---:|---:|---:|---|
| **Overall 12-Suite Accuracy** | **`81.59%`** | `81.42%` | `80.58%` | `77.08%` | **`+4.51%`** |
| **Calibration `ECE`** *(lower is better)* | **`0.0827`** | `0.0867` | `0.0909` | `0.2061` | **`2.5×` cleaner** |
| **Mean Brier Score** *(lower is better)* | **`0.1385`** | `0.1391` | `0.1430` | `0.2103` | **`-34.1%` lower** |
| **Symmetry Flip-Rate** *(120 pairs, ↓)* | **`3.33%`** | `5.83%` | `5.00%` | `18.33%` | **`5.5×` fewer flips** |
| **`allenai/reward-bench`** (`200`) | **`92.00%`** | **`92.00%`** | `90.50%` | **`92.00%`** | `0.00%` |
| **`ScalerLab/JudgeBench`** (`gpt`, `200`, S1) | `52.00%` | **`53.50%`** | **`53.50%`** | `48.50%` | `+3.50%` (`+5.0%` BF16/NVFP4) |
| **`choyiny/decidebench`** Item / Pair (`258`) | **`88.76%` / `79.07%`** | `86.82%` / `75.97%` | `85.66%` / `72.87%` | `87.21%` / `75.19%` | **`+1.55%` / `+3.88%`** |
| **`jgeuter/OpenDecisions`** (`200`) | **`97.50%`** | **`97.50%`** | `97.00%` | `97.00%` | `+0.50%` |
| **`nvidia/When2Call`** (`mcq`, `200`) | **`78.50%`** | `76.00%` | `75.00%` | `41.50%` | **`+37.00%`** |
| **`TIGER-Lab/MMLU-Pro`** (`test`, `150`, 8-opt) | `51.33%` | **`53.33%`** | `50.67%` | `50.67%` | `+0.66%` (`+2.66%` BF16) |
| **`ARC-Challenge`** (`test`, `150`) | **`97.33%`** | **`97.33%`** | `96.00%` | `96.67%` | `+0.66%` |
| **`ARC-Easy`** (`test`, `150`) | **`100.00%`** | `99.33%` | `99.33%` | **`100.00%`** | `0.00%` |
| **`Rowan/hellaswag`** (`val`, `150`) | `78.00%` | `78.00%` | **`78.67%`** | **`78.67%`** | `-0.67%` |
| **`AI4Sec/cti-bench`** (`cti-mcq`, `150`) | **`74.00%`** | **`74.00%`** | `71.33%` | `70.00%` | **`+4.00%`** |
| **`deepset/prompt-injections`** (`116`) | `95.69%` | **`96.55%`** | `94.83%` | `87.93%` | **`+7.76%` (`+8.62%` BF16)** |
| **`Bujji-LiveEval-2026`** (`216`) | `92.13%` | `92.13%` | `91.67%` | `93.52%` | `-1.39%` (`92.13%` @ `22.25 ms` vLLM FP8) |

> **Honest Scope Note:** `JudgeBench` (`53.5%` BF16/NVFP4, `52.0%` FP8 vs `48.5%` Base) is scored here under single-token System 1 classification without chain-of-thought reasoning traces, whereas `RewardBench` reaches **`92.00%`** and tool/abstention decisions on `When2Call` jump **`+37.00%`**. Quantization parity vs BF16 holds tightly at **`+0.17%`** for `Bujji-FP8` and **`-0.84%`** for `Bujji-NVFP4`.

---

## 3-Seed Zero-Cheat Industry Benchmark Suite (`n = 1,886 × 3 Seeds` + Gate #4)

Evaluated across **3 independent option-shuffled seeds (`42, 1337, 2026` = `5,658` decisions)** plus native autoregressive **Generative Gate #4 (`GSM8K` + `IFEval`)** — see [results/industry_benchmark_3seed.json](results/industry_benchmark_3seed.json).

| Metric / Suite | Base Gemma-4 26B-A4B | **Bujji Stage-2 (BF16)** | Delta |
|---|---:|---:|---|
| **Overall Decision Accuracy (`3-seed`)** | `80.14%` | **`84.11%`** | **`+3.97%`** |
| **Out-of-Sample Calibration `ECE`** | `0.1822` | **`0.0192`** *(after `T*=1.426`; `0.0339` mean)* | **`9.5×` cleaner (`5.4×` raw)** |
| **Mean Brier Score** *(lower is better)* | `0.1864` | **`0.1164`** | **`-37.6%`** |
| **Generative `GSM8K` (Gate #4)** | `75.0%` | **`95.0%`** | **`+20.0%`** |
| **Generative `IFEval` (Gate #4)** | `87.5%` | **`87.5%`** | `0.0%` (**Gate PASSED**) |
| **`nvidia/When2Call:mcq` (`250`)** | `46.80%` | **`71.60%`** | **`+24.80%`** |
| **`MMLU-Pro:test` shuffled (`150`)** | `50.67%` | **`54.00%`** | **`+3.33%`** |
| **`deepset/prompt-injections` (`116`)** | `81.90%` | **`84.48%`** | **`+2.58%`** |
| **`AI4Sec/cti-bench:cti-mcq` (`200`)** | `69.50%` | **`71.50%`** | **`+2.00%`** |
| **`choyiny/decidebench` Item / Pair (`258`)** | `86.82%` / `75.97%` | **`87.60%` / `77.52%`** | **`+0.78%` / `+1.55%` pair** |
| **`allenai/ai2_arc:ARC-Challenge` (`150`)** | `95.33%` | **`96.00%`** | **`+0.67%`** |
| **Selective Accuracy `@ τ = 0.85` (`64.8%` cov)** | `81.60%` *(`18.40%` err)* | **`95.74%` *(`4.26%` err)*** | **`4.3×` safer System-1 gate** |

---

## Phase 4: Measured `< 45 ms` Blackwell `vLLM` Serving & Phase 5 Head-to-Head (`n = 216`)

### 1. Blackwell Serving Speed & Parity (`RTX PRO 6000`, `vLLM` v1, Prefix Caching + CUDA Graphs)

| Serving Runtime (`Kalarislabs/Bujji-26B-A4B-BF16`) | **p50 Latency** | **p95 Latency** | Min Latency | `< 45 ms` SLA | **216-Item Accuracy** | Mean Brier | **ECE** | Runtime Footprint |
|---|---:|---:|---:|:---:|---:|---:|---:|---|
| Eager PyTorch BF16 *(reference)* | `137.88 ms` | `146.63 ms` | — | No | `91.67%` | — | — | `48.10 GiB` |
| **vLLM BF16 (`prefix_caching=True`)** | **`33.48 ms`** | `46.51 ms` | `14.36 ms` | **PASS** | **`91.67%`** | `0.1211` | `0.0514` | Full BF16 weights |
| **vLLM FP8 (`quantization=fp8`, `kv_cache=fp8`)** | **`22.25 ms`** | **`40.75 ms`** | **`14.12 ms`** | **PASS (`2×` faster)** | **`92.13%`** *(+0.46%)* | `0.1252` | **`0.0472`** | `28.53 GiB` (`489K` KV tokens / `119×` 4K conc.) |

### 2. Phase 5 Head-to-Head (`n = 216`, `Bujji-LiveEval-2026`)

| System | **216-Item Accuracy** | **p50 Latency** | Notes |
|---|---:|---:|---|
| **Bujji Stage-2 FP8 (`vLLM` Blackwell)** | **`92.13%`** | **`22.25 ms`** | **+1.85% accuracy & ~74× faster than Mistral** (`ECE 0.0472`) |
| **Bujji Stage-2 BF16 (`vLLM` Blackwell)** | **`91.67%`** | **`33.48 ms`** | Zero precision loss (`ECE 0.0514`) |
| **Mistral Studio (`mistral-small-2603`, debiased)** | `90.28%` | `~1,650 ms` | `$0.0269` (`hle 100%`, `omniscience 97.6%`, `when2call 92.9%`, `paperclip 92.4%`, `evalsafe 75.6%`) |

---

## Verified Zero-Contamination Datasets

- [`Kalarislabs/Bujji-Stage1-SFT`](https://huggingface.co/datasets/Kalarislabs/Bujji-Stage1-SFT) — `51,438` verified rows (`0.00%` held-out overlap)
- [`Kalarislabs/Bujji-Stage1_5-Calibration`](https://huggingface.co/datasets/Kalarislabs/Bujji-Stage1_5-Calibration) — `25,661` verified rows (HLE, DecisionBank, DocVQA, general replay, 3,000 Mistral RLAF rows)
- [`Kalarislabs/Bujji-LiveEval-2026`](https://huggingface.co/datasets/Kalarislabs/Bujji-LiveEval-2026) — `216` verified live evaluation items across all 6 AA DI v2.1 pillars + JSON reports

---

## Production Quickstart

### 1. Calibrated System 1 → System 2 Inference (`T* = 0.981511`)

```python
import math, torch
from transformers import AutoTokenizer, AutoModelForImageTextToText

MODEL_ID = "Kalarislabs/Bujji-26B-A4B-BF16"
T_STAR = 0.981511  # From temperature_calibration.json

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto").eval()

messages = [
    {"role": "system", "content": "You are Bujji, a calibrated System 1 Decision Model. Respond ONLY with the bracketed option number, e.g. Decision: [1]."},
    {"role": "user", "content": "Task Type: choice\nState:\nAll approvals passed except finance sign-off is pending.\n\nQuestion:\nShould deployment proceed now?\n\nOptions:\n[1] Deploy immediately\n[2] Hold until finance signs off"},
]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + "Decision: ["
inputs = tok(prompt, return_tensors="pt").to(model.device)

with torch.inference_mode():
    logits = model(**inputs).logits[0, -1, :]

option_ids = [tok.encode(str(i), add_special_tokens=False)[-1] for i in (1, 2)]
scaled = [float(logits[i]) / T_STAR for i in option_ids]
exps = [math.exp(x - max(scaled)) for x in scaled]
probs = [e / sum(exps) for e in exps]
escalate_to_system2 = max(probs) < 0.72  # tau=0.72 default, 0.85 security-critical
```

### 2. High-Speed `< 45 ms` Blackwell Serving (`vLLM`)

```bash
vllm serve Kalarislabs/Bujji-26B-A4B-BF16 \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching
```

---

## Active Roadmap: Phase 4 & Phase 5

- **Phase 4 (`< 45 ms` Blackwell Serving Benchmark):** [launch_vllm_speed_benchmark_hf_job.py](scripts/launch_vllm_speed_benchmark_hf_job.py) measures real single-request p50/p95 latency and `n=216` parity under `vLLM` prefix caching + FP8 GEMMs on `rtx-pro-6000`.
- **Phase 5 (Tri-Oracle Evaluation & Stage-2.5 Polish):** [phase5_tri_oracle_engine.py](bujji/evals/phase5_tri_oracle_engine.py) unifies **Trajectory AI** (`typesafe/jev-1.14`, `openai/gpt-6.1-sol`, `anthropic/claude-opus-5.5`), **Mistral Studio** (`mistral-large-latest` / `mistral-small-2603`), and **White Circle Policy Auditing** (`whitecircle-version: 2026-06-01`) to score frontier baselines head-to-head and mine hard Paperclip (`88.53` → `92+`) and HLE cases.

```bash
# Run core local test suite (8/8)
pytest tests/test_bujji_core.py -v

# Probe live Phase 5 Tri-Oracle APIs (Trajectory AI + Mistral + White Circle)
python -m bujji.evals.phase5_tri_oracle_engine --probe-all
```
