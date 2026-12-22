"""Tests for the attack rules."""
from __future__ import annotations

import pandas as pd

from detector.features import build_features
from detector.rules import RULES, apply_rules, brute_force, impossible_travel, password_spraying


def feature_row(**overrides) -> pd.DataFrame:
    """One row with quiet, normal feature values; override what a test needs."""
    row = {
        "ip": "203.0.113.1", "success": True, "failed_user_10m": 0, "ip_users_10m": 0,
        "distance_km": 0.0, "speed_kmh": 0.0,
    }
    return pd.DataFrame([{**row, **overrides}])


def test_brute_force_threshold():
    flag, reason = brute_force(feature_row(failed_user_10m=4))
    assert not flag[0] and reason[0] == ""
    flag, reason = brute_force(feature_row(failed_user_10m=5))
    assert flag[0] and "5 failed attempts" in reason[0]


def test_password_spraying_threshold():
    assert not password_spraying(feature_row(ip_users_10m=4))[0][0]
    flag, reason = password_spraying(feature_row(ip="198.51.100.9", ip_users_10m=6))
    assert flag[0] and "198.51.100.9" in reason[0] and "6 accounts" in reason[0]


def test_impossible_travel_flags_fast_long_jump():
    flag, reason = impossible_travel(feature_row(distance_km=8000.0, speed_kmh=9000.0))
    assert flag[0] and "8000 km" in reason[0] and "9000 km/h" in reason[0]


def test_impossible_travel_ignores_plausible_or_short_trips():
    assert not impossible_travel(feature_row(distance_km=1000.0, speed_kmh=500.0))[0][0]  # a flight is fine
    assert not impossible_travel(feature_row(distance_km=50.0, speed_kmh=5000.0))[0][0]  # tiny hop, GeoIP noise


def test_impossible_travel_only_applies_to_successful_logins():
    assert not impossible_travel(feature_row(distance_km=8000.0, speed_kmh=9000.0, success=False))[0][0]


def test_apply_rules_adds_flags_and_joins_reasons():
    df = feature_row(failed_user_10m=7, ip_users_10m=8, distance_km=8000.0, speed_kmh=9000.0)
    out = apply_rules(df)
    for name in RULES:
        assert out.loc[0, f"rule_{name}"]
    assert out.loc[0, "rule_flag"]
    assert out.loc[0, "rule_reason"].count(";") == 2  # three reasons joined


def test_apply_rules_on_quiet_row_flags_nothing():
    out = apply_rules(feature_row())
    assert not out.loc[0, "rule_flag"] and out.loc[0, "rule_reason"] == ""


def test_rules_on_real_features_brute_force(make_logins):
    rows = [{"timestamp": f"2026-11-01 10:00:{s:02d}", "success": False, "ip": "198.51.100.7"} for s in range(0, 40, 5)]
    out = apply_rules(build_features(make_logins(rows)))
    assert out["rule_brute_force"].tolist() == [False] * 4 + [True] * 4  # from the 5th failure on
    assert not out["rule_password_spraying"].any()


def test_rules_on_real_features_password_spraying(make_logins):
    rows = [
        {"timestamp": f"2026-11-01 10:0{i}:00", "username": f"user{i}", "ip": "198.51.100.7", "success": False}
        for i in range(6)
    ]
    out = apply_rules(build_features(make_logins(rows)))
    assert out["rule_password_spraying"].tolist() == [False] * 4 + [True] * 2
    assert not out["rule_brute_force"].any()  # each account only failed once


def test_rules_on_real_features_impossible_travel(make_logins):
    rows = [
        {"timestamp": "2026-11-01 10:00:00"},  # New York
        {"timestamp": "2026-11-01 10:30:00", "country": "GB", "city": "London", "latitude": 51.5, "longitude": -0.12},
        {"timestamp": "2026-11-03 10:00:00"},  # back home two days later: plenty of time
    ]
    out = apply_rules(build_features(make_logins(rows)))
    assert out["rule_impossible_travel"].tolist() == [False, True, False]
    assert out.loc[1, "rule_reason"].startswith("Impossible travel")
