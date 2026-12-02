"""
bujji/publish/serve_systemone.py
FastAPI `/v1/systemone` serving endpoint + System 1 -> System 2 escalation
designed for Modal Serverless ($200 pool) or HuggingFace Spaces (no Baseten).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from bujji.data.fetch_hf_datasets import render_llm_as_jev_prompt

app = FastAPI(title="Bujji /v1/systemone Decision API", version="1.0.0")


class SystemOneRequest(BaseModel):
    state: str
    question: str
    options: list[str] = Field(..., min_length=2, max_length=9)
    primitive: Literal["noul", "choice", "score"] = "choice"
    security_critical: bool = False


class SystemOneResponse(BaseModel):
    chosen_index_1based: int
    chosen_option: str
    probabilities: list[float]
    confidence: float
    escalate_to_system2: bool
    escalation_threshold: float
    temperature_T: float
    rendered_prompt: str


def apply_temperature_and_escalation(
    raw_logits: list[float],
    options: list[str],
    temperature_t: float = 1.0,
    tau_default: float = 0.72,
    tau_security: float = 0.85,
    security_critical: bool = False,
) -> dict:
    t = max(1e-3, float(temperature_t))
    scaled = [float(x) / t for x in raw_logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    denom = sum(exps)
    probs = [round(e / denom, 6) for e in exps]
    best_idx0 = max(range(len(probs)), key=lambda i: probs[i])
    conf = probs[best_idx0]
    tau = tau_security if security_critical else tau_default
    return {
        "chosen_index_1based": best_idx0 + 1,
        "chosen_option": options[best_idx0],
        "probabilities": probs,
        "confidence": conf,
        "escalate_to_system2": conf < tau,
        "escalation_threshold": tau,
    }


@app.post("/v1/systemone", response_model=SystemOneResponse)
def systemone_decide(req: SystemOneRequest) -> SystemOneResponse:
    cal_path = Path("runs/temperature_calibration.json")
    cal = (
        json.loads(cal_path.read_text(encoding="utf-8"))
        if cal_path.exists()
        else {"temperature_T": 1.0, "tau_default": 0.72, "tau_security": 0.85}
    )
    prompt = render_llm_as_jev_prompt(
        context=req.state,
        question=req.question,
        options=req.options,
        primitive=req.primitive,
    )
    # Placeholder uniform logits when running in offline schema-smoke mode without GPU backend
    logits = [0.0] * len(req.options)
    res = apply_temperature_and_escalation(
        raw_logits=logits,
        options=req.options,
        temperature_t=float(cal.get("temperature_T", 1.0)),
        tau_default=float(cal.get("tau_default", 0.72)),
        tau_security=float(cal.get("tau_security", 0.85)),
        security_critical=req.security_critical,
    )
    return SystemOneResponse(**res, temperature_T=float(cal.get("temperature_T", 1.0)), rendered_prompt=prompt)
