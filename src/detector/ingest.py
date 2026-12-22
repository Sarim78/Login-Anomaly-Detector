"""Load login logs from CSV and clean them."""
from __future__ import annotations

import ipaddress
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["timestamp", "username", "ip", "country", "city", "latitude", "longitude", "device", "success"]
TEXT_COLUMNS = ["username", "ip", "country", "city", "device"]
TRUE_VALUES = {"true", "1", "yes", "y", "success"}
FALSE_VALUES = {"false", "0", "no", "n", "failure", "fail"}


def _valid_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False


def _to_bool(value: object) -> bool | None:
    """Map common spellings of true/false to a bool; anything else becomes None."""
    text = str(value).strip().lower()
    if text in TRUE_VALUES:
        return True
    if text in FALSE_VALUES:
        return False
    return None


def clean_logs(raw: pd.DataFrame) -> pd.DataFrame:
    """Fix types and drop bad rows.

    Adds `row_id` (the row's position in the raw file, so labels can still be
    matched after rows are dropped). Returns rows sorted by time.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = raw[REQUIRED_COLUMNS].copy()
    df.insert(0, "row_id", range(len(df)))
    start = len(df)

    # Times: parse, convert to UTC, then drop the timezone so everything is plain UTC
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True).dt.tz_localize(None)

    # Text: strip spaces; empty strings count as missing
    for col in TEXT_COLUMNS:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].mask(df[col] == "")
    df["username"] = df["username"].str.lower()
    df["country"] = df["country"].str.upper()

    # Numbers and flags
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["success"] = df["success"].map(_to_bool).astype("boolean")

    # Drop rows with missing values, impossible coordinates or invalid IPs
    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df[df["latitude"].between(-90, 90) & df["longitude"].between(-180, 180)]
    df = df[df["ip"].map(_valid_ip)]

    # Drop exact duplicate records (ignoring row_id)
    df = df.drop_duplicates(subset=REQUIRED_COLUMNS, keep="first")

    df["success"] = df["success"].astype(bool)
    for col in TEXT_COLUMNS:
        df[col] = df[col].astype(str)
    df = df.sort_values(["timestamp", "row_id"]).reset_index(drop=True)

    logger.info("Cleaned logs: kept %d of %d rows", len(df), start)
    return df


def load_logs(path: str | Path) -> pd.DataFrame:
    """Read a login CSV and return the cleaned rows."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    return clean_logs(raw)
