# Kalimantan fire risk: one week ahead

![CI](https://github.com/Nicholas-Dion-Losari/kalimantan-fire-risk/actions/workflows/ci.yml/badge.svg)

61.501 Production Ready Machine Learning · Group 3 (Dion Losari, Magnus Widjaja)

For every 0.25° cell of Kalimantan, the model estimates the chance that satellites detect a fire **next week**.
Everything (logistic regression, decision tree, random forest, metrics) is written with numpy and pandas only. No scikit-learn.

## Folder layout

```
fire-risk-project/
├── Project_1.ipynb          the whole analysis: data, split, baseline, models, evaluation, audit, export
├── predict_week.py          batch forecast: one week of observations in, next-week risk out
├── app.py                   the same forecast as a web API (FastAPI)
├── Dockerfile               packages the API for EC2
├── requirements.txt         packages for the notebook and the script
├── requirements-api.txt     packages for the API container
├── requirements-dev.txt     packages for the automatic checks (pytest, pylint)
├── tests/                   automatic tests for the script and the API
├── .github/workflows/ci.yml CI pipeline run by GitHub on every push
├── data/                    put partA_plus_extra.parquet here (not on GitHub, too big)
└── results/                 made by the notebook: fire_model.json, latest_week.csv, check_scores.csv
```

## 1. Get the data

Download the processed dataset (about 28 MB) and save it as **`data/partA_plus_extra.parquet`**:

https://drive.google.com/file/d/1OEDgfVwOAayt7lRs8n-Cncj39BeuwbRq/view

It has one row per cell per week (798 cells, January 2012 to October 2026). It was built from NASA FIRMS VIIRS fire
detections, NASA POWER weather, CHIRPS rainfall, ONI/DMI climate indices, peat maps, Global Forest Change tree cover,
WorldPop population and OpenStreetMap roads and canals. The answer column is `fire_next_week` (1 = at least one fire next week).

## 2. Install

Python 3.10 or newer.

```
pip install -r requirements.txt
```

## 3. Run the notebook and recreate the figures

**On your laptop:** open a terminal in this folder, then

```
jupyter notebook Project_1.ipynb
```

and click **Kernel → Restart & Run All**.

**In Google Colab:** upload this whole folder (including `data/`) to Google Drive. Open `Project_1.ipynb` with Colab, remove the `#`
signs in the first code cell (change the path if you put the folder somewhere else), then click **Runtime → Run all**.

Running everything takes a few minutes, mostly for the random forest. All results are fixed by random seeds, so every run gives the same numbers.
The figures appear inside the notebook:

| Section | Output |
|---|---|
| 5 | Table 1: validation comparison (2022–2023); test tables for 2024–2025 and 2026; precision–recall curves; 2026 fire season; risk map of the last week |
| 6 | Feature importance chart for the selected model |
| 7 | Province audit (fire cases, caught, missed, recall) |
| 8 | Examples of mistakes: false alarms and missed fires |
| 9 | Drift check: training years vs 2026 |
| 10 | Weekly performance monitoring chart (2024–2026) and the retrain signal |
| 11 | Quality gate, then saves `fire_model.json`, `latest_week.csv` and `check_scores.csv` in `results/` |
| 12 | What we would monitor after deployment |

## 4. Forecast demo: one week in, next-week risk out

After the notebook has run (section 11 creates the model file):

```
python predict_week.py results/latest_week.csv
```

This scores every cell in the newest week and saves `results/next_week_risk.csv`, sorted from highest to lowest risk,
with an `alert` column (risk at or above the cutoff chosen on validation). To score a different week, give a CSV or parquet
file with the same columns as the dataset, one row per cell:

```
python predict_week.py my_week.csv --out my_week_risk.csv
```

## 5. The same forecast as an API (deployed on AWS EC2)

```
pip install -r requirements-api.txt
uvicorn app:app --port 8000
```

Then open http://localhost:8000/docs. The endpoints:
- `GET /health`: health check
- `GET /risk?top=20`: the riskiest cells for next week
- `POST /predict`: the risk for one cell-week described by its inputs

With Docker (from this folder, after the notebook has created `results/`):

```
docker build -t dionlosari/fire-risk-api:latest .
docker push dionlosari/fire-risk-api:latest
```

On the EC2 server:

```
docker pull dionlosari/fire-risk-api:latest
docker run -d --name fire-api -p 8000:8000 --restart unless-stopped dionlosari/fire-risk-api:latest
```

## 6. Automatic checks (tests and CI)

Run the checks on your own computer from this folder:

```
pip install -r requirements-api.txt -r requirements-dev.txt
pytest -v
pylint predict_week.py app.py tests
```

What is tested (`tests/`):
- the forecast script gives one risk per cell, and every risk is between 0 and 1
- missing inputs are filled with the training medians
- the script reproduces the notebook's own scores (`results/check_scores.csv`)
- the API's `/health`, `/risk` and `/predict` work, and unknown inputs are refused with error 400

**CI pipeline** (`.github/workflows/ci.yml`): on every push, GitHub runs two stages:
1. **Test:** pylint (code quality) and pytest.
2. **Build:** builds the Docker image, starts it and checks that `/health` answers.

The badge at the top of this page shows whether the latest push passed. Deployment to EC2 stays a manual
step (continuous *delivery*): a person decides when a tested image goes live.

## 7. Monitoring after deployment

See sections 10 and 12 of the notebook. In short, we would check five things every week:
1. whether the new data is complete
2. input drift (KS statistic against the training years)
3. the weekly fire rate
4. recall, precision and top-10% recall once the real answers arrive a week later
5. the API's health and response time

Retraining goes through the same quality gate, so a worse model never replaces a better one.
