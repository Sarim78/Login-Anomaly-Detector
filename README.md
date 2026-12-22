# Login Anomaly Detector

Flags suspicious logins using rules and machine learning.

## What it does

Login Anomaly Detector reads login records, learns each user's normal habits, and gives every login a risk score from 0 to 100. Each alert comes with a plain reason, so you know why it was flagged.

## What it catches

Rules look for known attack patterns:

- Brute force: many failed attempts on one account in a short time
- Password spraying: one IP address failing against many accounts
- Impossible travel: two logins too far apart for the time between them

An Isolation Forest model, trained on normal behaviour, catches unusual logins the rules do not describe: odd hours for that user, new devices, new countries, and combinations of weak signals.

## How it works

1. Ingest: load and clean the login logs (`ingest.py`)
2. Features: hour of day, how far that is from the user's usual time, failed attempts in the last 10 minutes (per user and per IP), new device, new country, distance and speed since the last login (`features.py`)
3. Rules: brute force, password spraying and impossible travel, each with a short reason (`rules.py`)
4. Model: Isolation Forest trained on the first 10 days, which are treated as normal (`model.py`)
5. Score: risk = rule points + model score, capped at 100. A risk of 60 or more is an alert (`scoring.py`)
6. Show: view alerts through the API and the dashboard (`api.py`, `dashboard/app.py`)

## Tech stack

Python, pandas, scikit-learn, PostgreSQL (SQLite fallback), FastAPI, Streamlit, Docker

## Getting started

You need Python 3.10+. Docker is optional: without it the project uses a local SQLite file.

```bash
git clone https://github.com/Sarim78/Login-Anomaly-Detector.git
cd Login-Anomaly-Detector

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env            # Windows: copy .env.example .env
docker compose up -d            # optional: starts PostgreSQL
```

If PostgreSQL cannot be reached, the code logs a warning and falls back to SQLite (`data/lad.db`). To skip the Postgres check entirely, set `DB_BACKEND=sqlite` in `.env`.

## Usage

```bash
export PYTHONPATH=src           # Windows PowerShell: $env:PYTHONPATH="src"

python scripts/generate_logs.py   # fake logs -> data/raw/ (and a small sample in data/sample/)
python scripts/run_pipeline.py    # ingest, features, train, score, save to the database
python scripts/evaluate.py        # precision/recall vs the planted attacks (updates Results below)
pytest                            # run the tests

uvicorn detector.api:app --reload # API on http://localhost:8000 (docs at /docs)
streamlit run dashboard/app.py    # dashboard on http://localhost:8501
```

Run the API and the dashboard in separate terminals, with `PYTHONPATH` set in each.

To try the pipeline on the small sample instead: `python scripts/run_pipeline.py --input data/sample/logins_sample.csv`. Add `--no-db` to skip the database. A pipeline run replaces the saved model and `data/raw/scored_logins.csv`, so run it on the full data again before `evaluate.py`. The sample has no labels for brute force or impossible travel, so use the full data for the Results.

### API

| Endpoint | What it does |
|---|---|
| `GET /health` | API status, database type, and whether a model is trained |
| `GET /alerts?limit=50&min_risk=60` | Newest alerts first |
| `POST /score` | Score one login against the stored history (the login is not saved) |

```bash
curl -X POST http://localhost:8000/score -H "Content-Type: application/json" -d '{
  "timestamp": "2026-11-20T03:12:00", "username": "user05", "ip": "198.51.100.77",
  "country": "RO", "city": "Bucharest", "latitude": 44.4268, "longitude": 26.1025,
  "device": "Linux-Curl", "success": true}'
```

The response has `risk_score`, `is_alert`, `reason`, `model_score` and which rules fired.

## Results

Rules only, model only and the combined score, compared on the attacks planted by `generate_logs.py`. Run `python scripts/evaluate.py` to refresh this section.

<!-- results:start -->
Evaluated on 2,102 logins after the 10-day baseline (249 planted attack rows). A login counts as caught when the method flags it.

| Method | Precision | Recall | F1 | Attack rows caught | False alarms |
|---|---|---|---|---|---|
| Rules only | 1.00 | 0.82 | 0.90 | 205 of 249 | 1 |
| Model only | 0.97 | 0.94 | 0.95 | 234 of 249 | 8 |
| Combined score | 0.99 | 0.96 | 0.98 | 239 of 249 | 2 |

Recall by attack type (share of that attack's rows caught):

| Attack type | Rows | Rules only | Model only | Combined score |
|---|---|---|---|---|
| brute_force | 147 | 0.89 | 1.00 | 1.00 |
| password_spraying | 86 | 0.79 | 1.00 | 1.00 |
| impossible_travel | 6 | 1.00 | 0.17 | 1.00 |
| odd_hour_new_device | 10 | 0.00 | 0.00 | 0.00 |
<!-- results:end -->

What the numbers show (fake data, default seed):

- Rules almost never raise a false alarm, but they miss the first few attempts of each brute-force or spraying run (below the thresholds) and every odd-hour or new-device login.
- The model catches the attack bursts, including those first attempts, because failed logins from a new country on a new device look unusual. It catches almost none of the impossible-travel logins: they score just under its flag line.
- The combined score keeps the strengths of both. Its few false alarms are users' own logins right after a planted compromise, which the travel rule compares against the attacker's login.
- No method catches the odd-hour and new-device logins. The model scores them 45 to 48 out of 100, just below the flag line of 50, so they show up in the dashboard's top risky logins with a reason, but they do not become alerts.

How the model was set up: the flag line is the 99th percentile of baseline scores, chosen before comparing with the labels. The "how far from the user's usual time" feature was added after a first run showed odd-hour logins were not separating from normal ones.

## Roadmap

- [x] Fake log generator with planted attacks and a labels file
- [x] Ingest, features, rules, Isolation Forest, combined risk score with reasons
- [x] PostgreSQL storage with automatic SQLite fallback
- [x] FastAPI endpoints (health, alerts, score one login)
- [x] Streamlit dashboard (alert counts, top risky logins, alerts over time, map)
- [x] Precision and recall for rules, model and combined score
- [x] Unit tests for ingest, features and rules
- [ ] Verify the Postgres path against a running Docker container (not tested yet, Docker was not available when this was built)
- [ ] Catch odd-hour and new-device logins reliably (they currently score just under the model's flag line)
- [ ] Let `/score` optionally save the login, so repeated attempts build up history
- [ ] Read real log formats and add API authentication

## Project structure

```
src/detector/   config, ingest, database, features, rules, model, scoring, api
scripts/        generate_logs.py, run_pipeline.py, evaluate.py
dashboard/      Streamlit alert dashboard
data/sample/    small fake log file and labels for demos
data/raw/       generated logs, labels and scored output (git-ignored)
models/         trained model (git-ignored)
notebooks/      exploration.ipynb
tests/          unit tests for ingest, features and rules
```

## Note

This is a learning project. All data is fake, so no real user information is included. The numbers in Results come from synthetic data with clear-cut attacks, so real logs will be harder. Thresholds (rule limits, the 99th-percentile model flag line, the alert score of 60) were set by hand and checked on this fake data only.

## License

This project is licensed under the terms in the [LICENSE](LICENSE) file.
