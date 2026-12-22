"""Settings: paths, detection thresholds and database connection details."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy.engine import URL

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")  # does nothing if there is no .env file

# ---- Paths -----------------------------------------------------------------
RAW_DIR = ROOT / "data" / "raw"
SAMPLE_DIR = ROOT / "data" / "sample"
RAW_LOGS = RAW_DIR / "logins.csv"
RAW_LABELS = RAW_DIR / "labels.csv"
SCORED_CSV = RAW_DIR / "scored_logins.csv"
MODEL_PATH = ROOT / "models" / "isolation_forest.joblib"

# ---- Feature window --------------------------------------------------------
WINDOW_MINUTES = 10  # "recent" window for failed-attempt counts

# ---- Rule thresholds -------------------------------------------------------
BRUTE_FORCE_MIN_FAILS = 5  # failed attempts on one user inside the window
SPRAY_MIN_USERS = 5  # distinct users failing from one IP inside the window
TRAVEL_MIN_KM = 500  # ignore short hops (GeoIP is imprecise)
TRAVEL_MIN_SPEED_KMH = 900  # faster than a passenger jet

# ---- Scoring ---------------------------------------------------------------
# Points added to the risk score when a rule fires. The model adds 0-100.
RULE_POINTS = {
    "brute_force": 60,
    "password_spraying": 60,
    "impossible_travel": 70,
}
ALERT_THRESHOLD = 60  # risk score at or above this becomes an alert

# ---- Model -----------------------------------------------------------------
BASELINE_DAYS = 10  # first days of data are treated as normal behaviour
MODEL_FLAG_PERCENTILE = 99  # model flags logins scoring above this share of training data
RANDOM_SEED = 42

# ---- Database --------------------------------------------------------------
DB_BACKEND = os.getenv("DB_BACKEND", "postgres").lower()  # "postgres" or "sqlite"
SQLITE_PATH = ROOT / os.getenv("SQLITE_PATH", "data/lad.db")


def postgres_url() -> URL:
    """Build the Postgres connection URL from environment variables."""
    return URL.create(
        "postgresql+psycopg2",
        username=os.getenv("POSTGRES_USER", "lad_user"),
        password=os.getenv("POSTGRES_PASSWORD", "change_me_locally"),
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "login_anomaly"),
    )


def sqlite_url() -> str:
    """Connection URL for the SQLite fallback file."""
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{SQLITE_PATH.as_posix()}"
