<p align="center">
  <img src="assets/bujji_hero.jpg" alt="Bujji, a decision model by Kalaris Labs" width="100%">
</p>

# Bujji

A calibrated System 1 decision model from [Kalaris Labs](https://kalarislabs.com).

[Hugging Face](https://huggingface.co/Kalarislabs/Bujji) · [Quickstart](#quickstart) · [Results](#results) · [Repository layout](#repository-layout) · [Citation](#citation)

Bujji is an open-weight decision model. Given a context, a question and a list of options, it returns the option it picks and a calibrated probability for every option in one forward pass, with no text generation. It is meant to sit in front of an application as a router, a gate or a classifier, and to be confident only when it should be.

The model has 26B parameters in total and about 3.8B active per token. It ships in three precisions on Hugging Face.

| Version | Weights | Notes |
|---|---:|---|
| [Bujji-FP8](https://huggingface.co/Kalarislabs/Bujji-FP8) | 29 GB | Best overall accuracy and lowest flip-rate |
| [Bujji-26B-A4B-BF16](https://huggingface.co/Kalarislabs/Bujji-26B-A4B-BF16) | 52 GB | Reference checkpoint |
| [Bujji-NVFP4](https://huggingface.co/Kalarislabs/Bujji-NVFP4) | 18 GB | Smallest footprint |

This repository holds the code that built and evaluated those checkpoints: data preparation, training, quantization, evaluation and publishing. The weights are not stored here.

![One forward pass, one calibrated decision](assets/charts/launch_bujji_pipeline.png)

## When to use it

Use Bujji for fast, structured judgements: routing a support ticket, choosing between tools, screening a prompt for injection, deciding whether an agent should act or abstain, or classifying content against a policy. Because its probabilities are calibrated, you can set a threshold and send low-confidence cases to a larger model or a person.

Do not use it for open-ended judging that needs reasoning. It answers with a single decision token, and its JudgeBench score (53.5%) is close to chance.

## Results

Every Bujji figure below is from Kalaris Labs' own evaluation and has not been independently reproduced. The raw reports are in [`results/`](results/).

On Kalaris Labs' own run of the Artificial Analysis Decision Index v2.1 pillars (BF16, mean of three seeds over 1,886 items), Bujji scores 85.1. The FP8 bar repeats the BF16 value. Bujji has not been submitted to Artificial Analysis, so this is not a leaderboard result and is not directly comparable with the scores published for other models.

![Decision Index](assets/charts/launch_decision_index.png)

On DecideBench, Bujji-FP8 reaches 88.76% item accuracy and 79.07% pair accuracy. The other models' figures come from the public 450-item leaderboard, while Bujji's come from a 258-item run, so its placement is indicative.

![DecideBench accuracy](assets/charts/launch_decidebench_accuracy.png)

Across Kalaris Labs' 12-suite benchmark (2,260 items), the three versions score 81.59% (FP8), 81.42% (BF16) and 80.58% (NVFP4). The FP8 version also has the lowest option-order flip-rate (3.33%) and the lowest calibration error (ECE 0.0827).

![Bujji across three versions](assets/charts/launch_bujji_versions.png)

![Consistency, calibration and speed](assets/charts/launch_bujji_reliability.png)

The DecideBench pair-accuracy chart is [here](assets/charts/launch_decidebench_pair.png). The full per-suite numbers are in [`results/all3_versions_decision_benchmark.json`](results/all3_versions_decision_benchmark.json).

### Compared with Sarvam Prism

Sarvam Prism is the other open-weight decision model most often compared with Bujji. The two have no benchmark in common, so the comparison covers what is measurable on both. Bujji is 26B parameters (about 3.8B active) and runs on one RTX PRO 6000 at 22.25 ms median latency with vLLM FP8 serving. Prism is built on a 105B base, needs about 120 GB of GPU memory and reports 44 ms on a B200. Prism uses the Apache 2.0 license and reports results on ten Indian languages. Bujji has been evaluated in English only. Latencies are from different GPUs.

![Bujji and Sarvam Prism](assets/charts/launch_bujji_vs_prism.png)

## Quickstart

```python
import math, torch
from transformers import AutoTokenizer, AutoModelForImageTextToText

MODEL_ID = "Kalarislabs/Bujji-26B-A4B-BF16"
T_STAR = 0.981511  # temperature calibration from the model repository

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID, dtype=torch.bfloat16, device_map="auto"
).eval()

messages = [
    {"role": "system", "content": "You are Bujji, a calibrated System 1 Decision Model. Respond ONLY with the bracketed option number, e.g. Decision: [1]."},
    {"role": "user", "content": (
        "Task Type: choice\nState:\nAll approvals passed except finance sign-off is pending.\n\n"
        "Question:\nShould deployment proceed now?\n\nOptions:\n[1] Deploy immediately\n[2] Hold until finance signs off"
    )},
]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + "Decision: ["
inputs = tok(prompt, return_tensors="pt").to(model.device)

with torch.inference_mode():
    logits = model(**inputs).logits[0, -1, :]

option_ids = [tok.encode(str(i), add_special_tokens=False)[-1] for i in (1, 2)]
scaled = [float(logits[i]) / T_STAR for i in option_ids]
exps = [math.exp(x - max(scaled)) for x in scaled]
probs = [e / sum(exps) for e in exps]
escalate = max(probs) < 0.72
```

The default escalation threshold is 0.72, and 0.85 for security-critical decisions.

To serve it with vLLM:

```bash
vllm serve Kalarislabs/Bujji-26B-A4B-BF16 --quantization fp8 --kv-cache-dtype fp8 --enable-prefix-caching
```

## Repository layout

| Path | Contents |
|---|---|
| `bujji/data/` | Dataset fetching, verified-pool building, decontamination and verification |
| `bujji/train/` | Supervised fine-tuning, GRPO reward plugin, temperature fitting and the Hugging Face Jobs launcher |
| `bujji/quant/` | FP8 and NVFP4 quantization for Blackwell GPUs, and parity checks against BF16 |
| `bujji/evals/` | Decision Index proxy, multi-seed benchmark runners and the live evaluation factory |
| `bujji/publish/` | Model card template, submission packaging and the serving script |
| `bujji/runtime/` | Capability router and autopilot |
| `configs/` | Training configurations |
| `scripts/` | Launchers for Hugging Face Jobs |
| `results/` | Evaluation and speed reports as JSON, plus earlier charts |
| `assets/` | Hero image, brand marks and the benchmark charts in `assets/charts/` |
| `tools/launch_charts/` | Scripts that build the charts in `assets/charts/` |
| `tests/` | Unit tests |

## Development

Install the package and run the tests:

```bash
pip install -e .
pytest tests/test_bujji_core.py -v
```

Optional dependency groups are `data`, `train` and `quant`, for example `pip install -e ".[quant]"`. Copy `.env.example` to `.env` and fill in the keys the scripts you use need.

The charts are rebuilt with the scripts in [`tools/launch_charts/`](tools/launch_charts/), which also explains the logo files they expect.

## Data

Training and evaluation data are published on Hugging Face: [Bujji-Stage1-SFT](https://huggingface.co/datasets/Kalarislabs/Bujji-Stage1-SFT) (51,438 rows), [Bujji-Stage1_5-Calibration](https://huggingface.co/datasets/Kalarislabs/Bujji-Stage1_5-Calibration) (25,661 rows) and [Bujji-LiveEval-2026](https://huggingface.co/datasets/Kalarislabs/Bujji-LiveEval-2026) (216 held-out items).

## License

The model weights are released under the Gemma terms of use. Review them before commercial use. A license for the code in this repository has not been added yet.

## Citation

```bibtex
@misc{kalarislabs2026bujji,
  title        = {Bujji: a calibrated System 1 decision model},
  author       = {Kalaris Labs},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/Kalarislabs/Bujji}}
}
```
