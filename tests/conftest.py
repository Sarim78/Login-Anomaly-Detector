"""Shared test helpers."""
from __future__ import annotations

import pandas as pd
import pytest

DEFAULTS = {
    "username": "user01",
    "ip": "203.0.113.1",
    "country": "US",
    "city": "New York",
    "latitude": 40.7128,
    "longitude": -74.0060,
    "device": "Mac-Chrome",
    "success": True,
}


@pytest.fixture
def make_logins():
    """Build a cleaned-style login frame from short dicts; missing fields get defaults."""

    def build(rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame([{**DEFAULTS, **row} for row in rows])
        df.insert(0, "row_id", range(len(df)))
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["success"] = df["success"].astype(bool)
        return df

    return build
