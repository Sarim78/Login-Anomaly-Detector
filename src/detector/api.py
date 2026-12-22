"""FastAPI app: health check, list alerts, score a single login.

Run with:  uvicorn detector.api:app --reload      (with PYTHONPATH=src)
"""
from __future__ import annotations

from datetime import datetime
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import text

from detector import config
from detector.database import get_alerts, get_engine, get_history
from detector.model import AnomalyModel, load_model
from detector.scoring import score_single

app = FastAPI(title="Login Anomaly Detector", version="0.1.0")


class LoginIn(BaseModel):
    """One login attempt to score."""

    timestamp: datetime
    username: str = Field(min_length=1)
    ip: str
    country: str
    city: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    device: str
    success: bool

    model_config = {
        "json_schema_extra": {
            "example": {
                "timestamp": "2026-11-20T03:12:00",
                "username": "user05",
                "ip": "198.51.100.77",
                "country": "RO",
                "city": "Bucharest",
                "latitude": 44.4268,
                "longitude": 26.1025,
                "device": "Linux-Curl",
                "success": True,
            }
        }
    }


@lru_cache(maxsize=1)
def _model() -> AnomalyModel:
    return load_model()


@app.get("/health")
def health() -> dict:
    """Is the API up, is the database reachable, is a model trained?"""
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        database = get_engine().dialect.name
    except Exception:
        database = "unreachable"
    return {
        "status": "ok" if database != "unreachable" else "degraded",
        "database": database,
        "model_trained": config.MODEL_PATH.exists(),
    }


@app.get("/alerts")
def list_alerts(
    limit: int = Query(50, ge=1, le=500),
    min_risk: int = Query(0, ge=0, le=100),
) -> list[dict]:
    """Newest alerts first. Run scripts/run_pipeline.py to fill the database."""
    df = get_alerts(limit=limit, min_risk=min_risk)
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    return df.to_dict(orient="records")


@app.post("/score")
def score(login: LoginIn) -> dict:
    """Score one login against the stored history. The login itself is not saved."""
    try:
        model = _model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    ts = pd.Timestamp(login.timestamp)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    history = get_history(login.username.strip().lower(), login.ip.strip(), ts)
    try:
        return score_single({**login.model_dump(), "timestamp": ts}, history, model)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
