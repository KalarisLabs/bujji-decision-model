![Bujji Decision Model by KalarisLabs](assets/bujji_hero.jpg)

# Bujji — KalarisLabs System 1 Decision Model

**Bujji** (`Kalarislabs/Bujji`) is KalarisLabs' open-weight **System 1 Decision Model** built on `google/gemma-4-26B-A4B-it` (`26.8B` total / `3.8B` active MoE) via architecture-preserving **`LLM-as-Jev`** log-probability calibration (`Decision: [` → `1]..k]`), unified Stage-1+1.5 LoRA SFT (`77,099` verified rows), Stage-2 **`RLCD²` Offline GRPO** (`ReferenceMode.ADAPTERS_OFF`), and post-hoc temperature scaling (`T* = 0.981511`).

## Model Family & Variants

| Variant | Precision | Hugging Face Repo | Purpose |
|---|---|---|---|
| **Bujji (Flagship Hub)** | `BF16` / `FP8` / `NVFP4` | [`Kalarislabs/Bujji`](https://huggingface.co/Kalarislabs/Bujji) | Canonical Bujji hub, benchmarks, and unified model family |
| **Bujji-26B-A4B (BF16)** | `BF16` | [`Kalarislabs/Bujji-26B-A4B-BF16`](https://huggingface.co/Kalarislabs/Bujji-26B-A4B-BF16) | Full-precision unified SFT + Stage-2 `RLCD²` calibrated checkpoint (`T* = 0.981511`) |
| **Bujji-FP8** | `MXFP8` (`e4m3fn`) | [`Kalarislabs/Bujji-FP8`](https://huggingface.co/Kalarislabs/Bujji-FP8) | High-speed Blackwell serving (`< 45 ms` target, router/norms protected in BF16) |
| **Bujji-NVFP4** | `NVFP4` (`e2m1` blk-16) | [`Kalarislabs/Bujji-NVFP4`](https://huggingface.co/Kalarislabs/Bujji-NVFP4) | Ultra-low-latency 4-bit Blackwell serving |

## Measured Benchmarks (`n = 1,256` Held-Out Items, RTX PRO 6000)

![Bujji Decision Index Positioning](results/charts/bujji_decision_index_hero_dark.png)

| Metric (`n = 1,256` Held-Out) | Base Gemma-4 26B-A4B | Bujji Stage-1+1.5 BF16 | **Bujji Stage-2 `RLCD²` BF16** | Stage-2 vs. Base |
|---|---:|---:|---:|---|
| **AA Decision Index v2.1 Proxy** | `83.49` | `86.58` *(S1 run)* | **`85.74`** | **`+2.25 pts`** |
| **Accuracy** | `77.55%` | `84.00%` | **`84.08%`** | **`+6.53%`** |
| **Mean Brier Score** *(lower is better)* | `0.2112` | `0.1082` | **`0.1133`** | **`-46.4%`** |
| **Calibration `ECE`** *(lower is better)* | `0.2058` | `0.0352` | **`0.0567`** | **`3.6×` cleaner** |
| **When2Call (`nvidia/When2Call:mcq`)** | `44.46` | `71.65` | **`73.32`** | **`+28.86 pts`** |
| **EvalSafe (`OpenDecisions` + `CTI-Bench`)** | `70.74` | `73.52` | **`74.21`** | **`+3.47 pts`** |
| **HLE / MMLU-Pro** | `81.03` | `88.10` | **`81.36`** | `+0.33 pts` |
| **Symmetry Flip-Rate** *(120 reversed pairs)* | `0.00%` | `1.67%` | **`0.83%`** *(1/120)* | **Best post-trained symmetry** |

![Pillar Breakdown](results/charts/bujji_pillar_breakdown_bars.png)
![Pareto Frontier](results/charts/bujji_pareto_decision_index_light.png)
![Multi-Metric Diagnostics](results/charts/bujji_lollipop_metrics_grid.png)
![Benchmark Matrix](results/charts/bujji_benchmark_table_card.png)

## Verified Zero-Contamination Datasets

- [`Kalarislabs/Bujji-Stage1-SFT`](https://huggingface.co/datasets/Kalarislabs/Bujji-Stage1-SFT) — `51,438` verified rows
- [`Kalarislabs/Bujji-Stage1_5-Calibration`](https://huggingface.co/datasets/Kalarislabs/Bujji-Stage1_5-Calibration) — `25,661` verified rows (HLE, DecisionBank, DocVQA, general replay, 3,000 Mistral RLAF rows)
- [`Kalarislabs/Bujji-LiveEval-2026`](https://huggingface.co/datasets/Kalarislabs/Bujji-LiveEval-2026) — `216` verified live evaluation items across all 6 AA DI v2.1 pillars + evaluation reports

## High-Speed `< 45 ms` Blackwell Serving

```bash
vllm serve Kalarislabs/Bujji-FP8 \
  --quantization modelopt \
  --moe-backend marlin \
  --enable-prefix-caching
```

## Quick Evaluation & Pipeline Commands

```bash
# Run Stage-1 / Stage-2 local test suite
pytest tests/test_bujji_core.py -v

# Advance / inspect automated HF Jobs pipeline
python -m bujji.runtime.autopilot --tick
```
