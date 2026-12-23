---
title: Kalaris Labs
emoji: ✨
colorFrom: gray
colorTo: green
sdk: static
pinned: false
---

<p align="center">
  <img src="assets/kalaris_org_banner.png" alt="Kalaris Labs — Open-weight models and infrastructure for the agentic era" width="100%" />
</p>

<p align="center">
  <a href="https://kalarislabs.com">kalarislabs.com</a> &nbsp;·&nbsp;
  <a href="https://github.com/KalarisLabs">GitHub</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/Kalarislabs/Bujji">Bujji</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/Kalarislabs/Tulsi">Tulsi</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/Kalarislabs/valmiki-9b">Valmiki-9B</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/Kalarislabs/Radha">Radha-STT</a>
</p>

Kalaris Labs builds open-weight models and infrastructure for the agentic era. Every release publishes its weights, evaluation scripts, and the results that did not go our way.

## Models

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://huggingface.co/Kalarislabs/Bujji">
        <img src="assets/bujji_hero.jpg" alt="Bujji — Calibrated System 1 Decision Model" width="100%" />
      </a>
      <br />
      <strong><a href="https://huggingface.co/Kalarislabs/Bujji">Bujji</a></strong> · System 1 Decision Model
      <br />
      Calibrated single-pass decision model on <code>Gemma-4 26B-A4B</code> (3.8B active). 22.25&nbsp;ms median vLLM FP8 latency, 81.59% 12-suite accuracy, 3.33% flip-rate.
      <br />
      <a href="https://huggingface.co/Kalarislabs/Bujji-FP8">FP8</a> ·
      <a href="https://huggingface.co/Kalarislabs/Bujji-26B-A4B-BF16">BF16</a> ·
      <a href="https://huggingface.co/Kalarislabs/Bujji-NVFP4">NVFP4</a> ·
      <a href="https://huggingface.co/Kalarislabs/Bujji-SFT-BF16">SFT-BF16</a> ·
      <a href="https://huggingface.co/Kalarislabs/Bujji/blob/main/Bujji_Technical_Report.pdf">Technical Report</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://huggingface.co/Kalarislabs/Tulsi">
        <img src="assets/tulsi_hero.jpg" alt="Tulsi — Medical Reasoning Vision-Language Model" width="100%" />
      </a>
      <br />
      <strong><a href="https://huggingface.co/Kalarislabs/Tulsi">Tulsi</a></strong> · Medical Reasoning VLM
      <br />
      <code>Qwen3.5-9B</code> trained with GRPO and merged (<code>Apache 2.0</code>). 82.4% MedQA, 71.9% MedMCQA, 89.3% MMLU Medical, 80.9% VQA-RAD.
      <br />
      <a href="https://huggingface.co/Kalarislabs/Tulsi">Model Card</a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://huggingface.co/Kalarislabs/valmiki-9b">
        <img src="assets/valmiki_hero.jpg" alt="Valmiki-9B — Human-Style Writing Research Model" width="100%" />
      </a>
      <br />
      <strong><a href="https://huggingface.co/Kalarislabs/valmiki-9b">Valmiki-9B</a></strong> · Writing Research Checkpoint
      <br />
      <code>Qwen3.5-9B</code> trained on 128,953 pre-2022 human documents (LoRA <code>r=64</code>, checkpoint 1400, <code>Apache 2.0</code>, not gate-passed).
      <br />
      <a href="https://huggingface.co/Kalarislabs/valmiki-9b">valmiki-9b</a> ·
      <a href="https://huggingface.co/Kalarislabs/valmiki-9b-lora">valmiki-9b-lora</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://huggingface.co/Kalarislabs/Radha">
        <img src="assets/radha_hero.jpg" alt="Radha-STT v1 — Indic and Global Speech-to-Text" width="100%" />
      </a>
      <br />
      <strong><a href="https://huggingface.co/Kalarislabs/Radha">Radha-STT v1</a></strong> · Speech-to-Text (Pre-Release)
      <br />
      Edge-to-cloud Indic, Hinglish &amp; multilingual ASR on <code>Qwen3-ASR-0.6B</code> via Multi-Task SFT + GSPO / Entity-GRPO (<code>Apache 2.0</code>).
      <br />
      <a href="https://huggingface.co/Kalarislabs/Radha">Model Card</a>
    </td>
  </tr>
</table>

## Public Datasets

| Dataset | Family | Description |
|---|---|---|
| [`Bujji-Stage1-SFT`](https://huggingface.co/datasets/Kalarislabs/Bujji-Stage1-SFT) | Bujji | 51,438 decontaminated, verified SFT rows |
| [`Bujji-Stage1_5-Calibration`](https://huggingface.co/datasets/Kalarislabs/Bujji-Stage1_5-Calibration) | Bujji | 25,661 verified calibration & replay rows |
| [`Bujji-LiveEval-2026`](https://huggingface.co/datasets/Kalarislabs/Bujji-LiveEval-2026) | Bujji | 216 held-out evaluation items and benchmark reports |
| [`valmikibench`](https://huggingface.co/datasets/Kalarislabs/valmikibench) | Valmiki | Writing evaluation benchmark dataset |
| [`valmikibench-harness`](https://huggingface.co/datasets/Kalarislabs/valmikibench-harness) | Valmiki | Evaluation harness for ValmiBench |
| [`valmikibench-results`](https://huggingface.co/datasets/Kalarislabs/valmikibench-results) | Valmiki | Published evaluation results for ValmiBench |

---

<p align="center">
  <a href="https://kalarislabs.com">kalarislabs.com</a> &nbsp;·&nbsp; <a href="https://github.com/KalarisLabs">github.com/KalarisLabs</a>
</p>
