"""Isolation Forest trained on normal behaviour, with save and load."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from detector.config import BASELINE_DAYS, MODEL_FLAG_PERCENTILE, MODEL_PATH, RANDOM_SEED

MODEL_FEATURES = [
    "hour_sin",
    "hour_cos",
    "hour_offset",
    "failed_user_10m",
    "failed_ip_10m",
    "ip_users_10m",
    "new_device",
    "new_country",
    "log_distance",
    "log_speed",
    "success_int",
]


def model_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric inputs for the model, built from the feature columns."""
    angle = 2 * np.pi * df["hour"] / 24  # hour as a circle, so 23:00 is close to 00:00
    return pd.DataFrame(
        {
            "hour_sin": np.sin(angle),
            "hour_cos": np.cos(angle),
            "hour_offset": df["hour_offset"],
            "failed_user_10m": df["failed_user_10m"],
            "failed_ip_10m": df["failed_ip_10m"],
            "ip_users_10m": df["ip_users_10m"],
            "new_device": df["new_device"],
            "new_country": df["new_country"],
            "log_distance": np.log1p(df["distance_km"]),  # log keeps huge distances from dominating
            "log_speed": np.log1p(df["speed_kmh"]),
            "success_int": df["success"].astype(int),
        },
        index=df.index,
    )[MODEL_FEATURES]


def baseline_cutoff(df: pd.DataFrame) -> pd.Timestamp:
    """End of the baseline period: the first BASELINE_DAYS days of data count as normal."""
    return df["timestamp"].min().normalize() + pd.Timedelta(days=BASELINE_DAYS)


@dataclass
class AnomalyModel:
    """An Isolation Forest plus the numbers needed to turn its output into a 0-100 score."""

    forest: IsolationForest
    low: float  # raw anomaly value that maps to 0 (the median training login)
    flag_at: float  # raw anomaly value that maps to 50 (the flag line)
    high: float  # raw anomaly value that maps to 100

    def raw_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Anomaly value per row: higher means more unusual."""
        return -self.forest.score_samples(model_matrix(df))

    def scores(self, df: pd.DataFrame) -> np.ndarray:
        """Model score from 0 to 100. 50 is the flag line (top 1% of training logins)."""
        if df.empty:
            return np.zeros(0)
        return np.interp(self.raw_scores(df), [self.low, self.flag_at, self.high], [0, 50, 100])


def train_model(normal: pd.DataFrame, n_trees: int = 200) -> AnomalyModel:
    """Fit on feature rows that represent normal behaviour."""
    if len(normal) < 50:
        raise ValueError("Need at least 50 normal logins to train the model")
    forest = IsolationForest(n_estimators=n_trees, contamination="auto", random_state=RANDOM_SEED)
    forest.fit(model_matrix(normal))
    raw = -forest.score_samples(model_matrix(normal))
    flag_at = float(np.percentile(raw, MODEL_FLAG_PERCENTILE))
    # Isolation Forest values rarely pass ~0.8 even for extreme rows, so 0.8 is the "100" mark
    return AnomalyModel(
        forest=forest,
        low=float(np.percentile(raw, 50)),
        flag_at=flag_at,
        high=max(0.8, flag_at + 0.05),
    )


def save_model(model: AnomalyModel, path: str | Path = MODEL_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path: str | Path = MODEL_PATH) -> AnomalyModel:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run scripts/run_pipeline.py first.")
    return joblib.load(path)
