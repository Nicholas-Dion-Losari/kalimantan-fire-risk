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
├── locustfile.py            load test for the deployed API (Locust)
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

Running everything takes about 10–30 minutes, mostly for tuning the random forest (9 settings of 25 trees each). All results are fixed by random seeds, so every run gives the same numbers.
The figures appear inside the notebook:

| Section | Output |
|---|---|
| 5 | Hyperparameter tuning tables (every setting tried, with its validation F1); Table 1: validation comparison (2022–2023); test tables for 2024–2025 and 2026; precision–recall curves; 2026 fire season; risk map of the last week |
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
- `GET /risk?top=20`: the riskiest cells for next week
- `POST /predict`: the risk for one cell-week described by its inputs
- `GET /health` and `GET /ping`: "is the service alive?" checks
- `GET /metrics`: resource monitoring since the service started (requests, 4xx/5xx errors, average and p95 response time)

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
- the API's `/health`, `/ping`, `/risk` and `/predict` work, and unknown inputs are refused with error 400
- `/metrics` counts every request and counts a bad input as a 4xx error

**CI pipeline** (`.github/workflows/ci.yml`): on every push, GitHub runs two stages:
1. **Test:** pylint (code quality) and pytest.
2. **Build:** builds the Docker image, starts it and checks that `/health` answers.

The badge at the top of this page shows whether the latest push passed. Deployment to EC2 stays a manual
step (continuous *delivery*): a person decides when a tested image goes live.

## 7. Monitoring after deployment

**Performance level (is the model still right?):** notebook section 9 (input drift, KS statistic) and section 10
(weekly recall and precision once the real answers arrive a week later, with a retrain signal for the fire season).

**Resource level (is the service healthy?):** the four golden signals.

| Signal | Where to see it |
|---|---|
| Latency | `/metrics` → average and p95 response time; load test results |
| Traffic | `/metrics` → number of requests per endpoint |
| Errors | `/metrics` → 4xx (bad input) and 5xx (server) counts and error rate |
| Saturation | AWS Console → EC2 → instance → **Monitoring** tab (CPU utilisation) |

**Load test (Locust).** Simulates 20 users of a fire-agency dashboard for 2 minutes against the deployed API.
Each user waits 1–3 s between requests: mostly `/risk`, sometimes `/predict` and `/health` (see `locustfile.py`).

```
pip install locust
locust -f locustfile.py --host http://<EC2-IP>:8000 --headless -u 20 -r 2 -t 2m --csv results/load_test --html results/load_test.html
```

It saves `results/load_test_stats.csv` (the numbers) and `results/load_test.html` (charts). A red
"I/O operation on closed file" message at the very end is a harmless Locust shutdown glitch.

**Measured on EC2 (30 Nov 2026, 20 users for 2 minutes):**

| Endpoint | Requests | Failed | Median | p95 | Slowest |
|---|---|---|---|---|---|
| `/health` | 244 | 0 | 130 ms | 160 ms | 267 ms |
| `/predict` | 200 | 0 | 180 ms | 250 ms | 350 ms |
| `/risk?top=20` | 599 | 0 | 200 ms | 500 ms | 721 ms |
| **All** | **1,043** | **0** | **180 ms** | **460 ms** | **721 ms** |

- About 8.8 requests per second with no failures. `/metrics` on the server: 0 server errors (5xx), average processing time 85 ms, p95 329 ms.
- CPU peaked at about 2% (5-minute average in the EC2 Monitoring tab):

![EC2 CPU during the load test](results/load_test_cpu.png)

What this means:
1. The free-tier server handles a realistic load easily: 20 users at once, no failures, CPU almost idle.
2. `/health` does no work but still takes about 130 ms: that is the travel time between our laptop and Sydney.
   Hosting in the Singapore region, closer to Indonesian users, would cut roughly 100 ms from every request.
3. `/risk` scores all 798 cells on every call, although the answer only changes once a week.
   Computing it once per week (caching) would make it almost instant.

Retraining goes through the same quality gate, so a worse model never replaces a better one.
