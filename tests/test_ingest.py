"""Tests for loading and cleaning logs."""
from __future__ import annotations

import pandas as pd
import pytest

from detector import config
from detector.ingest import REQUIRED_COLUMNS, clean_logs, load_logs

GOOD = {
    "timestamp": "2026-11-01 10:00:00",
    "username": "user01",
    "ip": "203.0.113.5",
    "country": "US",
    "city": "New York",
    "latitude": "40.71",
    "longitude": "-74.00",
    "device": "Mac-Chrome",
    "success": "True",
}


def raw(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame([{**GOOD, **r} for r in rows], dtype=str)


def test_good_row_is_kept_with_correct_types():
    df = clean_logs(raw({}))
    assert len(df) == 1
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    assert df["success"].dtype == bool
    assert df["latitude"].dtype == float
    assert df["row_id"].tolist() == [0]


@pytest.mark.parametrize(
    "bad",
    [
        {"timestamp": "not-a-time"},
        {"username": ""},
        {"ip": "999.1.1.1"},
        {"latitude": "999"},
        {"longitude": "-500"},
        {"success": "maybe"},
        {"latitude": "abc"},
    ],
)
def test_bad_rows_are_dropped(bad):
    df = clean_logs(raw({}, bad))
    assert df["row_id"].tolist() == [0]  # only the good row survives


def test_exact_duplicates_are_dropped():
    assert len(clean_logs(raw({}, {}))) == 1


def test_row_id_keeps_position_in_original_file():
    df = clean_logs(raw({}, {"username": ""}, {"username": "user02", "timestamp": "2026-11-01 11:00:00"}))
    assert df["row_id"].tolist() == [0, 2]  # row 1 was dropped, ids are not renumbered


def test_text_is_normalised():
    df = clean_logs(raw({"username": "  User01 ", "country": "us", "success": "yes"}))
    row = df.iloc[0]
    assert row["username"] == "user01"
    assert row["country"] == "US"
    assert bool(row["success"]) is True


def test_timezone_is_converted_to_naive_utc():
    df = clean_logs(raw({"timestamp": "2026-11-01T12:00:00+02:00"}))
    assert df.loc[0, "timestamp"] == pd.Timestamp("2026-11-01 10:00:00")
    assert df["timestamp"].dt.tz is None


def test_rows_are_sorted_by_time():
    df = clean_logs(raw({"timestamp": "2026-11-02 10:00:00"}, {"timestamp": "2026-11-01 10:00:00", "username": "user02"}))
    assert df["timestamp"].is_monotonic_increasing
    assert df["row_id"].tolist() == [1, 0]


def test_missing_column_raises():
    with pytest.raises(ValueError, match="Missing required columns"):
        clean_logs(raw({}).drop(columns=["ip"]))


def test_load_sample_file():
    path = config.SAMPLE_DIR / "logins_sample.csv"
    if not path.exists():
        pytest.skip("sample file not generated (run scripts/generate_logs.py)")
    df = load_logs(path)
    assert not df.empty
    assert list(df.columns) == ["row_id"] + REQUIRED_COLUMNS
    assert df["timestamp"].is_monotonic_increasing
