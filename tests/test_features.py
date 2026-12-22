"""Tests for feature engineering."""
from __future__ import annotations

import pytest

from detector.features import FEATURE_COLUMNS, build_features, haversine_km

LONDON = {"country": "GB", "city": "London", "latitude": 51.5074, "longitude": -0.1278}
PARIS = {"country": "FR", "city": "Paris", "latitude": 48.8566, "longitude": 2.3522}


def test_haversine_known_distance_and_zero():
    assert haversine_km(51.5074, -0.1278, 48.8566, 2.3522) == pytest.approx(344, abs=5)
    assert haversine_km(10.0, 20.0, 10.0, 20.0) == pytest.approx(0)


def test_all_feature_columns_present_and_sorted_by_time(make_logins):
    df = make_logins([{"timestamp": "2026-11-01 11:00:00"}, {"timestamp": "2026-11-01 10:00:00"}])
    out = build_features(df)
    assert set(FEATURE_COLUMNS) <= set(out.columns)
    assert out["timestamp"].is_monotonic_increasing


def test_hour_of_day(make_logins):
    out = build_features(make_logins([{"timestamp": "2026-11-01 03:30:00"}]))
    assert out.loc[0, "hour"] == 3


def test_failed_attempts_per_user_in_10_minutes(make_logins):
    df = make_logins([
        {"timestamp": "2026-11-01 10:00:00", "success": False},
        {"timestamp": "2026-11-01 10:01:00", "success": False},
        {"timestamp": "2026-11-01 10:02:00", "success": False},
        {"timestamp": "2026-11-01 10:30:00", "success": False},  # earlier failures are now too old
        {"timestamp": "2026-11-01 10:31:00", "success": True},  # a success does not add to the count
    ])
    assert build_features(df)["failed_user_10m"].tolist() == [1, 2, 3, 1, 1]


def test_failure_exactly_10_minutes_old_is_outside_window(make_logins):
    df = make_logins([
        {"timestamp": "2026-11-01 10:00:00", "success": False},
        {"timestamp": "2026-11-01 10:10:00", "success": False},
    ])
    assert build_features(df)["failed_user_10m"].tolist() == [1, 1]


def test_failed_attempts_are_counted_per_user_and_per_ip(make_logins):
    df = make_logins([
        {"timestamp": "2026-11-01 10:00:00", "username": "a", "ip": "198.51.100.1", "success": False},
        {"timestamp": "2026-11-01 10:01:00", "username": "b", "ip": "198.51.100.1", "success": False},
        {"timestamp": "2026-11-01 10:02:00", "username": "a", "ip": "198.51.100.2", "success": False},
    ])
    out = build_features(df)
    assert out["failed_user_10m"].tolist() == [1, 1, 2]
    assert out["failed_ip_10m"].tolist() == [1, 2, 1]


def test_distinct_users_failing_from_one_ip(make_logins):
    df = make_logins([
        {"timestamp": "2026-11-01 10:00:00", "username": "a", "ip": "198.51.100.1", "success": False},
        {"timestamp": "2026-11-01 10:01:00", "username": "a", "ip": "198.51.100.1", "success": False},  # same user again
        {"timestamp": "2026-11-01 10:02:00", "username": "b", "ip": "198.51.100.1", "success": False},
        {"timestamp": "2026-11-01 10:20:00", "username": "c", "ip": "198.51.100.1", "success": False},  # a and b are too old
    ])
    assert build_features(df)["ip_users_10m"].tolist() == [1, 1, 2, 1]


def test_new_device_and_country_flags(make_logins):
    df = make_logins([
        {"timestamp": "2026-11-01 10:00:00"},  # first login ever: nothing to compare with
        {"timestamp": "2026-11-02 10:00:00", "device": "Linux-Firefox", **PARIS},
        {"timestamp": "2026-11-03 10:00:00"},  # back to the first device and country
        {"timestamp": "2026-11-04 10:00:00", "device": "Linux-Firefox", **PARIS},  # now both are known
    ])
    out = build_features(df)
    assert out["new_device"].tolist() == [0, 1, 0, 0]
    assert out["new_country"].tolist() == [0, 1, 0, 0]


def test_failed_login_does_not_make_a_device_known(make_logins):
    df = make_logins([
        {"timestamp": "2026-11-01 10:00:00"},
        {"timestamp": "2026-11-02 10:00:00", "device": "Attacker-Box", "success": False},
        {"timestamp": "2026-11-02 10:00:30", "device": "Attacker-Box", "success": False},
    ])
    assert build_features(df)["new_device"].tolist() == [0, 1, 1]


def test_flags_are_per_user(make_logins):
    df = make_logins([
        {"timestamp": "2026-11-01 10:00:00", "username": "a", "device": "X"},
        {"timestamp": "2026-11-01 11:00:00", "username": "b", "device": "Y"},
        {"timestamp": "2026-11-02 10:00:00", "username": "a", "device": "Y"},  # b's device, but new for a
    ])
    assert build_features(df)["new_device"].tolist() == [0, 0, 1]


def test_distance_and_speed_since_last_success(make_logins):
    df = make_logins([
        {"timestamp": "2026-11-01 10:00:00", **LONDON},
        {"timestamp": "2026-11-01 11:00:00", **PARIS},
    ])
    out = build_features(df)
    assert out.loc[0, "distance_km"] == 0 and out.loc[0, "speed_kmh"] == 0  # no earlier login
    assert out.loc[1, "distance_km"] == pytest.approx(344, abs=5)
    assert out.loc[1, "speed_kmh"] == pytest.approx(344, abs=5)  # 344 km in 1 hour


def test_last_login_means_last_successful_login(make_logins):
    df = make_logins([
        {"timestamp": "2026-11-01 10:00:00", **LONDON},
        {"timestamp": "2026-11-01 10:30:00", "success": False, **PARIS},
        {"timestamp": "2026-11-01 11:00:00", **LONDON},  # compared with 10:00 London, not the failed Paris attempt
    ])
    out = build_features(df)
    assert out.loc[2, "distance_km"] < 5


def test_hour_offset_from_usual_time(make_logins):
    days = [f"2026-11-0{d} 10:00:00" for d in range(1, 6)]
    df = make_logins([{"timestamp": t} for t in days] + [{"timestamp": "2026-11-06 03:00:00"}, {"timestamp": "2026-11-07 10:30:00"}])
    out = build_features(df)
    assert out.loc[0, "hour_offset"] == 0  # first login has no history
    assert out.loc[5, "hour_offset"] == pytest.approx(7, abs=0.1)  # 03:00 vs usual 10:00
    assert out.loc[6, "hour_offset"] < 1.5


def test_empty_input_returns_empty_frame(make_logins):
    df = make_logins([{"timestamp": "2026-11-01 10:00:00"}]).iloc[0:0]
    out = build_features(df)
    assert out.empty and set(FEATURE_COLUMNS) <= set(out.columns)
