"""Database access: connect, create tables, save scored logins and alerts, read them back.

Uses PostgreSQL when it is reachable. If not (for example Docker is not running),
it falls back to a local SQLite file so the project still works.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from functools import lru_cache

import pandas as pd
from sqlalchemy import (
    Boolean, Column, DateTime, Engine, Float, Integer, MetaData, String, Table, Text,
    create_engine, delete, func, select, text,
)

from detector import config

logger = logging.getLogger(__name__)
metadata = MetaData()

scored_logins = Table(
    "scored_logins",
    metadata,
    Column("row_id", Integer, primary_key=True, autoincrement=False),
    Column("timestamp", DateTime, nullable=False, index=True),
    Column("username", String(64), nullable=False, index=True),
    Column("ip", String(45), nullable=False, index=True),
    Column("country", String(8)),
    Column("city", String(64)),
    Column("latitude", Float),
    Column("longitude", Float),
    Column("device", String(64)),
    Column("success", Boolean),
    Column("hour", Integer),
    Column("failed_user_10m", Integer),
    Column("failed_ip_10m", Integer),
    Column("ip_users_10m", Integer),
    Column("new_device", Integer),
    Column("new_country", Integer),
    Column("hour_offset", Float),
    Column("distance_km", Float),
    Column("speed_kmh", Float),
    Column("rule_brute_force", Boolean),
    Column("rule_password_spraying", Boolean),
    Column("rule_impossible_travel", Boolean),
    Column("rule_points", Integer),
    Column("model_score", Float),
    Column("risk_score", Integer, index=True),
    Column("is_alert", Boolean, index=True),
    Column("reason", Text),
)

alerts = Table(
    "alerts",
    metadata,
    Column("alert_id", Integer, primary_key=True, autoincrement=True),
    Column("row_id", Integer, nullable=False),
    Column("timestamp", DateTime, nullable=False, index=True),
    Column("username", String(64), nullable=False),
    Column("ip", String(45)),
    Column("country", String(8)),
    Column("city", String(64)),
    Column("risk_score", Integer, nullable=False),
    Column("reason", Text),
    Column("created_at", DateTime, nullable=False),
)

LOGIN_COLUMNS = [c.name for c in scored_logins.columns]
ALERT_COLUMNS = ["row_id", "timestamp", "username", "ip", "country", "city", "risk_score", "reason"]
HISTORY_COLUMNS = ["row_id", "timestamp", "username", "ip", "country", "city", "latitude", "longitude", "device", "success"]


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Connect to Postgres, or fall back to SQLite. Creates the tables. Cached per process."""
    engine = None
    if config.DB_BACKEND != "sqlite":
        try:
            candidate = create_engine(config.postgres_url(), connect_args={"connect_timeout": 3})
            with candidate.connect() as conn:
                conn.execute(text("SELECT 1"))
            engine = candidate
        except Exception as exc:  # any connection problem means "use SQLite instead"
            logger.warning("PostgreSQL is not available (%s). Falling back to SQLite at %s",
                           type(exc).__name__, config.SQLITE_PATH)
    if engine is None:
        engine = create_engine(config.sqlite_url())
    metadata.create_all(engine)
    logger.info("Using %s database", engine.dialect.name)
    return engine


def save_results(scored: pd.DataFrame, engine: Engine | None = None) -> tuple[int, int]:
    """Replace the stored scored logins and alerts with `scored`. Returns (logins, alerts) saved."""
    engine = engine or get_engine()
    logins = scored[LOGIN_COLUMNS]
    alert_rows = scored.loc[scored["is_alert"], ALERT_COLUMNS].assign(created_at=datetime.now(timezone.utc).replace(tzinfo=None))
    with engine.begin() as conn:
        conn.execute(delete(alerts))
        conn.execute(delete(scored_logins))
        logins.to_sql("scored_logins", conn, if_exists="append", index=False, chunksize=500)
        alert_rows.to_sql("alerts", conn, if_exists="append", index=False, chunksize=500)
    return len(logins), len(alert_rows)


def _read(query, engine: Engine) -> pd.DataFrame:
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def get_alerts(engine: Engine | None = None, limit: int = 50, min_risk: int = 0) -> pd.DataFrame:
    """Newest alerts first, at or above `min_risk`."""
    q = (select(alerts).where(alerts.c.risk_score >= min_risk)
         .order_by(alerts.c.timestamp.desc(), alerts.c.alert_id).limit(limit))
    return _read(q, engine or get_engine())


def get_scored_logins(engine: Engine | None = None) -> pd.DataFrame:
    """All stored scored logins, oldest first."""
    return _read(select(scored_logins).order_by(scored_logins.c.timestamp), engine or get_engine())


def count_logins(engine: Engine | None = None) -> int:
    with (engine or get_engine()).connect() as conn:
        return int(conn.execute(select(func.count()).select_from(scored_logins)).scalar_one())


def get_history(username: str, ip: str, timestamp: pd.Timestamp, engine: Engine | None = None,
                max_user_rows: int = 500) -> pd.DataFrame:
    """Earlier logins needed to score a new one: this user's recent history, plus this IP's last 10 minutes."""
    t = timestamp.to_pydatetime()
    window_start = t - pd.Timedelta(minutes=config.WINDOW_MINUTES).to_pytimedelta()
    t_user = select(*[scored_logins.c[c] for c in HISTORY_COLUMNS]).where(
        scored_logins.c.username == username, scored_logins.c.timestamp <= t
    ).order_by(scored_logins.c.timestamp.desc()).limit(max_user_rows)
    t_ip = select(*[scored_logins.c[c] for c in HISTORY_COLUMNS]).where(
        scored_logins.c.ip == ip, scored_logins.c.timestamp <= t, scored_logins.c.timestamp > window_start
    )
    frames = [_read(q, engine or get_engine()) for q in (t_user, t_ip)]
    frames = [f for f in frames if not f.empty]  # empty results have untyped columns
    if not frames:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    both = pd.concat(frames, ignore_index=True).drop_duplicates("row_id")
    return both.sort_values("timestamp").reset_index(drop=True)
