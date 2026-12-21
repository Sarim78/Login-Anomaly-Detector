# Login Anomaly Detector

Flags suspicious logins using rules and machine learning.

## What it does

Login Anomaly Detector reads login records, learns each user's normal habits, and gives every new login a risk score. Each alert comes with a reason, so you know why it was flagged.

## What it catches

- Brute force: many failed attempts in a short time
- Password spraying: one IP address trying many accounts
- Impossible travel: two logins too far apart for the time between them
- Unusual behaviour: odd hours, new devices or new locations

## How it works

1. Ingest: load and clean the login logs
2. Features: work out hour, location, device and recent failures
3. Rules: check for known attack patterns
4. Model: use Isolation Forest to find unusual logins
5. Score: combine rules and model into one risk score
6. Show: view alerts through the API and dashboard

## Tech stack

Python, pandas, scikit-learn, PostgreSQL, FastAPI, Streamlit, Docker

## Getting started

You need Python 3.10+ and Docker.

```bash
git clone https://github.com/Sarim78/login-anomaly-detector.git
cd login-anomaly-detector

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
docker compose up -d
```

## Usage

```bash
export PYTHONPATH=src           # Windows PowerShell: $env:PYTHONPATH="src"

python scripts/generate_logs.py
python scripts/run_pipeline.py
uvicorn detector.api:app --reload
streamlit run dashboard/app.py
```

Run the API and the dashboard in separate terminals, with `PYTHONPATH` set in each.

## Project structure

```
src/detector/   core code
scripts/        log generator and pipeline runner
dashboard/      alert dashboard
data/sample/    small fake log file for demos
tests/          unit tests
```

## Note

This is a learning project. The sample data is fake, so no real user information is included.

## License

This project is licensed under the terms in the [LICENSE](LICENSE) file.
