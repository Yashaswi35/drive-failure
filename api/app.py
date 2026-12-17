"""Drive failure scoring API.

POST /score with a drive's last 31+ days of SMART readings. Returns the probability of failure in the
next 30 days, a risk tier set by the weekly alert budget, and the top reasons (SHAP contributions
from the XGBoost model) so a data center technician knows what to check.

Run: uvicorn api.app:app --reload
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from api.features import FEATURES, build_features

ROOT = Path(__file__).resolve().parents[1]
MODEL = xgb.Booster()
MODEL.load_model(str(ROOT / "models/xgb.json"))
THRESH = json.loads((ROOT / "models/thresholds.json").read_text())
LABELS = {"s5": "reallocated sectors", "s187": "uncorrectable errors", "s188": "command timeouts",
          "s197": "pending sectors", "s198": "offline uncorrectable sectors", "s199": "interface CRC errors",
          "s194": "temperature", "age_years": "drive age", "s9": "power-on hours", "s12": "power cycles",
          "s192": "emergency retracts", "s193": "load cycles", "capacity_tb": "capacity"}

app = FastAPI(title="Drive Failure Risk API", version="1.0")


class DayReading(BaseModel):
    date: str
    smart: dict[str, float | None] = Field(description="SMART raw values keyed like 'smart_5_raw'")


class ScoreRequest(BaseModel):
    serial_number: str
    capacity_bytes: float
    days: list[DayReading] = Field(min_length=31, description="Daily readings, at least 31 days")


def explain(name: str) -> str:
    base = name.split("_")[0]
    what = LABELS.get(base, base)
    if name.endswith("_up30"):
        return f"{what}: days with an increase in the last 30"
    if name.endswith("_d7"):
        return f"{what}: change over 7 days"
    if name.endswith("_d30"):
        return f"{what}: change over 30 days"
    if name.endswith("_vs30"):
        return f"{what}: versus its 30-day average"
    return LABELS.get(name, name)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "features": len(FEATURES)}


@app.post("/score")
def score(req: ScoreRequest) -> dict:
    days = pd.DataFrame([{"date": d.date, **d.smart} for d in req.days]).sort_values("date")
    if days["date"].duplicated().any():
        raise HTTPException(422, "duplicate dates in readings")
    feats = build_features(days, req.capacity_bytes)
    dm = xgb.DMatrix(pd.DataFrame([feats])[FEATURES].astype(float), feature_names=FEATURES)
    p = float(MODEL.predict(dm)[0])
    contrib = MODEL.predict(dm, pred_contribs=True)[0][:-1]
    top = np.argsort(-contrib)[:3]
    reasons = [{"signal": explain(FEATURES[i]), "value": None if pd.isna(feats[FEATURES[i]]) else float(feats[FEATURES[i]]),
                "push": round(float(contrib[i]), 3)} for i in top if contrib[i] > 0]
    tier = ("Replace this week" if p >= THRESH["top_0.1pct"] else
            "Watch list" if p >= THRESH["top_1pct"] else "Normal")
    return {"serial_number": req.serial_number, "fail_30d_probability": round(p, 4),
            "tier": tier, "reasons": reasons, "as_of": str(days["date"].iloc[-1])}
