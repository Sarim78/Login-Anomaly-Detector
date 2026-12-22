"""Combine the rules and the model into one 0-100 risk score with a plain-English reason."""
from __future__ import annotations

import pandas as pd

from detector.config import ALERT_THRESHOLD, RULE_POINTS, TRAVEL_MIN_KM
from detector.features import build_features
from detector.ingest import clean_logs
from detector.model import AnomalyModel
from detector.rules import RULES, apply_rules

MODEL_FLAG_SCORE = 50  # model scores at or above this count as "model flagged"
MODEL_EXPLAIN_SCORE = 40  # from here up, the reason text explains what looks unusual


def model_reason(row: pd.Series) -> str:
    """Explain a model score using the facts that make the login unusual."""
    facts = []
    if row["new_device"]:
        facts.append(f"new device ({row['device']})")
    if row["new_country"]:
        facts.append(f"new country ({row['country']})")
    if row["hour_offset"] >= 5:
        facts.append(f"login at {int(row['hour']):02d}:00 is {row['hour_offset']:.0f} h from this user's usual time")
    # Skip facts that a rule reason already states
    if row["failed_user_10m"] >= 3 and not row["rule_brute_force"]:
        facts.append(f"{int(row['failed_user_10m'])} recent failed attempts")
    if row["distance_km"] >= TRAVEL_MIN_KM and not row["rule_impossible_travel"]:
        facts.append(f"{row['distance_km']:.0f} km from the last login")
    label = "Unusual login (model)" if row["model_flag"] else "Slightly unusual (model)"
    return f"{label}: " + ("; ".join(facts) if facts else "unusual combination of signals")


def score_features(feats: pd.DataFrame, model: AnomalyModel) -> pd.DataFrame:
    """Score rows that already have features: apply rules, run the model, combine."""
    out = apply_rules(feats)
    out["model_score"] = model.scores(out).round(1)
    out["model_flag"] = out["model_score"] >= MODEL_FLAG_SCORE

    out["rule_points"] = sum(RULE_POINTS[name] * out[f"rule_{name}"].astype(int) for name in RULES)
    out["risk_score"] = (out["rule_points"] + out["model_score"]).clip(upper=100).round().astype(int)
    out["is_alert"] = out["risk_score"] >= ALERT_THRESHOLD

    # Reason text: rule reasons first, then the model's reason if its score is high enough to explain
    model_text = pd.Series("", index=out.index)
    explain = out.index[out["model_score"] >= MODEL_EXPLAIN_SCORE]
    if len(explain):
        model_text.loc[explain] = out.loc[explain].apply(model_reason, axis=1)
    reason = (out["rule_reason"] + "; " + model_text).str.strip("; ")
    out["reason"] = reason.where(reason != "", "Normal")
    return out


def score_logins(df: pd.DataFrame, model: AnomalyModel) -> pd.DataFrame:
    """Score cleaned logins from scratch (features, rules, model, combine)."""
    return score_features(build_features(df), model)


def score_single(login: dict, history: pd.DataFrame, model: AnomalyModel) -> dict:
    """Score one new login against the user's (and the IP's) recent history.

    `history` holds earlier rows with the same columns as cleaned logs.
    Raises ValueError if the login itself does not pass cleaning.
    """
    new = clean_logs(pd.DataFrame([login]))
    if new.empty:
        raise ValueError("Login failed validation (check timestamp, ip, coordinates and success).")
    new["row_id"] = -1  # marks the new row so we can find it after sorting
    if history.empty:
        combined = new
    else:
        past = history[new.columns].astype(new.dtypes.to_dict())  # same column types as the new row
        combined = pd.concat([past, new], ignore_index=True)
    scored = score_logins(combined, model)
    row = scored[scored["row_id"] == -1].iloc[0]
    return {
        "risk_score": int(row["risk_score"]),
        "is_alert": bool(row["is_alert"]),
        "reason": row["reason"],
        "model_score": float(row["model_score"]),
        "rules": {name: bool(row[f"rule_{name}"]) for name in RULES},
    }
