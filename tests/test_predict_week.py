"""Tests for the forecast script. Run from the project folder with: pytest"""
from pathlib import Path

import numpy as np
import pandas as pd

from predict_week import load_model, risk_scores

RESULTS = Path(__file__).parent.parent / "results"
MODEL = load_model(RESULTS / "fire_model.json")
WEEK = pd.read_csv(RESULTS / "latest_week.csv")


def test_one_risk_per_cell():
    """Every cell in the week gets exactly one risk score."""
    risk = risk_scores(WEEK, MODEL)
    assert len(risk) == len(WEEK)


def test_risks_are_probabilities():
    """Every risk is a real number between 0 and 1."""
    risk = risk_scores(WEEK, MODEL)
    assert np.all(np.isfinite(risk))
    assert np.all((risk >= 0) & (risk <= 1))


def test_missing_inputs_are_filled():
    """A row with only a date and a province still gets a valid risk."""
    row = pd.DataFrame([{"week_start": "2026-09-07", "province": "Central Kalimantan"}])
    risk = risk_scores(row, MODEL)
    assert len(risk) == 1 and 0 <= risk[0] <= 1


def test_same_scores_as_notebook():
    """The script reproduces the scores the notebook computed (check_scores.csv)."""
    check = pd.read_csv(RESULTS / "check_scores.csv")
    risk = risk_scores(check, MODEL)
    assert np.allclose(risk, check["expected_risk"])
