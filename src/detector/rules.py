"""Rule checks for known attack patterns. Each rule returns (flag, reason) per row."""
from __future__ import annotations

from typing import Callable

import pandas as pd

from detector.config import (
    BRUTE_FORCE_MIN_FAILS,
    SPRAY_MIN_USERS,
    TRAVEL_MIN_KM,
    TRAVEL_MIN_SPEED_KMH,
    WINDOW_MINUTES,
)

RuleResult = tuple[pd.Series, pd.Series]  # (bool flag, short reason; "" when not flagged)


def _reasons(flag: pd.Series, text: pd.Series) -> pd.Series:
    """Keep the reason text only where the rule fired."""
    return text.where(flag, "")


def brute_force(df: pd.DataFrame) -> RuleResult:
    """Many failed attempts against one user in a short time."""
    flag = df["failed_user_10m"] >= BRUTE_FORCE_MIN_FAILS
    text = "Brute force: " + df["failed_user_10m"].astype(str) + f" failed attempts on this account in {WINDOW_MINUTES} min"
    return flag, _reasons(flag, text)


def password_spraying(df: pd.DataFrame) -> RuleResult:
    """One IP address failing against many different accounts."""
    flag = df["ip_users_10m"] >= SPRAY_MIN_USERS
    text = "Password spraying: " + df["ip"] + " failed against " + df["ip_users_10m"].astype(str) + f" accounts in {WINDOW_MINUTES} min"
    return flag, _reasons(flag, text)


def impossible_travel(df: pd.DataFrame) -> RuleResult:
    """A successful login too far from the previous one for the time that passed."""
    flag = df["success"] & (df["distance_km"] >= TRAVEL_MIN_KM) & (df["speed_kmh"] >= TRAVEL_MIN_SPEED_KMH)
    text = (
        "Impossible travel: "
        + df["distance_km"].round().astype(int).astype(str)
        + " km from the last login at "
        + df["speed_kmh"].round().astype(int).astype(str)
        + " km/h"
    )
    return flag, _reasons(flag, text)


RULES: dict[str, Callable[[pd.DataFrame], RuleResult]] = {
    "brute_force": brute_force,
    "password_spraying": password_spraying,
    "impossible_travel": impossible_travel,
}


def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Add one `rule_<name>` flag per rule, plus `rule_flag` (any rule) and `rule_reason`."""
    out = df.copy()
    reasons = []
    for name, rule in RULES.items():
        flag, reason = rule(out)
        out[f"rule_{name}"] = flag.astype(bool)
        reasons.append(reason)
    out["rule_flag"] = out[[f"rule_{name}" for name in RULES]].any(axis=1)
    # Join the reasons of every rule that fired, skipping empty ones
    if out.empty:
        out["rule_reason"] = pd.Series(dtype=str)
    else:
        out["rule_reason"] = pd.concat(reasons, axis=1).apply(lambda row: "; ".join(r for r in row if r), axis=1)
    return out
