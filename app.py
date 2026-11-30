"""Kalimantan fire-risk API: a small web wrapper around predict_week.py.

Needs results/fire_model.json and results/latest_week.csv (notebook section 11).
Run without Docker:  uvicorn app:app --port 8000   then open /docs
"""
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from predict_week import load_model, risk_scores

RESULTS = Path(__file__).parent / "results"
MODEL = load_model(RESULTS / "fire_model.json")
LATEST = pd.read_csv(RESULTS / "latest_week.csv")
WEEK = str(LATEST["week_start"].iloc[0])[:10]
INPUTS = [c for c in MODEL["columns"]
          if not c.startswith("province_") and c != "week_start"]

app = FastAPI(
    title="Kalimantan fire-risk API",
    description="Chance that satellites detect a fire in each 0.25-degree "
                "cell of Kalimantan next week.")


@app.get("/")
def home():
    """Which model is running and the newest week of data."""
    return {"message": "Kalimantan fire-risk API", "model": MODEL["name"],
            "latest_week": WEEK, "try": "/docs"}


@app.get("/health")
def health():
    """Health check: returns 200 while the service is up."""
    return {"status": "ok"}


@app.get("/risk")
def risk_map(top: int = 20):
    """The highest-risk cells for the week after the newest week in the data."""
    risk = risk_scores(LATEST, MODEL)
    cells = LATEST[["cell_lat", "cell_lon", "province"]].assign(
        risk=risk.round(3), alert=risk >= MODEL["cutoff"])
    cells = cells.sort_values("risk", ascending=False)
    return {"data_week": WEEK, "forecast_for": "the following week",
            "model": MODEL["name"], "cutoff": round(MODEL["cutoff"], 3),
            "cells": len(cells), "alerts": int(cells["alert"].sum()),
            "top_cells": cells.head(top).to_dict("records")}


class CellWeek(BaseModel):
    """One cell-week sent to /predict."""
    week_start: str = Field(
        "2026-09-07",
        description="Monday of the observed week (YYYY-MM-DD); "
                    "the forecast is for the week after")
    province: str | None = None
    features: dict[str, float] = Field(
        default_factory=dict,
        description="Input values. Any input left out gets its training median.")
    model_config = {"json_schema_extra": {"examples": [{
        "week_start": "2026-09-07", "province": "Central Kalimantan",
        "features": {"cell_lat": -2.0, "cell_lon": 113.5, "fires": 3,
                     "fires_last_4w": 12, "days_since_rain": 20, "peat_frac": 0.6}}]}}


@app.post("/predict")
def predict(cell: CellWeek):
    """Fire risk for one cell-week described by its inputs."""
    unknown = [k for k in cell.features if k not in INPUTS]
    if unknown:
        raise HTTPException(status_code=400,
                            detail=f"Unknown inputs: {unknown}. Valid names: {INPUTS}")
    try:
        pd.Timestamp(cell.week_start)
    except ValueError as error:
        raise HTTPException(status_code=422,
                            detail="week_start must be a date like 2026-09-07") from error
    row = pd.DataFrame([{**cell.features, "week_start": cell.week_start,
                         "province": cell.province}])
    risk = float(risk_scores(row, MODEL)[0])
    return {"risk": round(risk, 3), "alert": risk >= MODEL["cutoff"],
            "cutoff": round(MODEL["cutoff"], 3)}
