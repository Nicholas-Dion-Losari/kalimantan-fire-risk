"""Batch forecast: one week of observations in, next-week fire risk out.

Usage:
    python predict_week.py results/latest_week.csv
    python predict_week.py my_week.csv --out results/next_week_risk.csv

The input file (.csv or .parquet) needs one row per cell, with the same
columns as data/partA_plus_extra.parquet (the answer columns are not needed).
Any missing input is filled with its median from the training years.
"""
import argparse
import json

import numpy as np
import pandas as pd


def load_model(path):
    """Read the model exported by the notebook (section 11)."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def model_inputs(rows, model):
    """Prepare rows exactly like the notebook's model_inputs.

    Date -> days since 2012, province -> 0/1 columns, gaps -> training
    median, then standardise with the training mean and scale.
    """
    table = rows.copy()
    week = pd.to_datetime(table["week_start"])
    table["week_start"] = (week - pd.Timestamp("2012-01-01")).dt.days
    calendar = {"year": week.dt.year, "month": week.dt.month,
                "week_of_year": week.dt.isocalendar().week.astype(int)}
    for name, value in calendar.items():
        if name not in table:          # calendar inputs come from the date
            table[name] = value
    table = pd.get_dummies(table, columns=["province"], dtype=float)

    columns = model["columns"]
    provinces = [c for c in columns if c.startswith("province_")]
    table = table.reindex(columns=columns)   # same columns and order as training
    table[provinces] = table[provinces].fillna(0)
    table = table.apply(pd.to_numeric, errors="coerce")
    table = table.fillna(pd.Series(model["median"]))
    scaled = (table - pd.Series(model["mean"])) / pd.Series(model["scale"])
    return scaled.to_numpy(dtype=float)


def sigmoid(value):
    """Turn any number into a probability between 0 and 1."""
    return 1 / (1 + np.exp(-np.clip(value, -40, 40)))


def tree_score(tree, X):
    """Follow each row down one tree.

    A branch is [column, cut, left, right]; a leaf is a number.
    """
    if not isinstance(tree, list):
        return np.full(len(X), tree)
    column, cut, left_tree, right_tree = tree
    left = X[:, column] <= cut
    scores = np.empty(len(X))
    scores[left] = tree_score(left_tree, X[left])
    scores[~left] = tree_score(right_tree, X[~left])
    return scores


def risk_scores(rows, model):
    """Fire risk (0 to 1) for every row."""
    X = model_inputs(rows, model)
    if model["kind"] == "logistic":
        return sigmoid(X @ np.array(model["weights"]) + model["intercept"])
    # a forest is the average of its trees (a single tree is a forest of one)
    return np.mean([tree_score(tree, X) for tree in model["trees"]], axis=0)


def main():
    """Score a week of observations and save the results as a CSV."""
    parser = argparse.ArgumentParser(
        description="Next-week fire risk for one week of observations.")
    parser.add_argument("week_file", help="CSV or parquet file, one row per cell")
    parser.add_argument("--model", default="results/fire_model.json")
    parser.add_argument("--out", default="results/next_week_risk.csv")
    args = parser.parse_args()

    model = load_model(args.model)
    if args.week_file.endswith(".parquet"):
        rows = pd.read_parquet(args.week_file)
    else:
        rows = pd.read_csv(args.week_file)
    weeks = pd.to_datetime(rows["week_start"]).dt.date.unique()
    if len(weeks) > 1:
        print(f"Note: the file has {len(weeks)} weeks; every row is scored separately.")

    risk = risk_scores(rows, model)
    out = rows[["week_start", "cell_lat", "cell_lon", "province"]].assign(
        risk=risk.round(4), alert=risk >= model["cutoff"])
    out = out.sort_values("risk", ascending=False)
    out.to_csv(args.out, index=False)

    print(f"Model: {model['name']} | cutoff {model['cutoff']:.3f}")
    print(f"Observed week: {weeks[0]} -> forecast for the following week")
    print(f"{len(out)} cells scored, {int(out['alert'].sum())} alerts. Saved to {args.out}")
    print(out.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
