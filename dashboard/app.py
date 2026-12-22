"""Streamlit dashboard: alert counts, top risky logins, alerts over time, login map.

Run with:  streamlit run dashboard/app.py      (with PYTHONPATH=src)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works even without PYTHONPATH=src

from detector.config import ALERT_THRESHOLD  # noqa: E402
from detector.database import get_engine, get_scored_logins  # noqa: E402

st.set_page_config(page_title="Login Anomaly Detector", layout="wide")


@st.cache_data(ttl=60)
def load_data() -> tuple[pd.DataFrame, str]:
    """All scored logins from the database, and the database type (postgresql or sqlite)."""
    engine = get_engine()
    return get_scored_logins(engine), engine.dialect.name


st.title("Login Anomaly Detector")
logins, db_name = load_data()

if logins.empty:
    st.warning("No scored logins yet. Run these commands, then refresh:")
    st.code("python scripts/generate_logs.py\npython scripts/run_pipeline.py", language="bash")
    st.stop()

st.caption(f"Data source: {db_name} · alerts are logins with a risk score of {ALERT_THRESHOLD} or more · all data is fake")

# ---- Sidebar filters -------------------------------------------------------
first, last = logins["timestamp"].min().date(), logins["timestamp"].max().date()
dates = st.sidebar.date_input("Date range", value=(first, last), min_value=first, max_value=last)
if len(dates) == 2:
    start, end = dates
    logins = logins[(logins["timestamp"].dt.date >= start) & (logins["timestamp"].dt.date <= end)]
min_risk = st.sidebar.slider("Minimum risk score for the table", 0, 100, 40)
alerts = logins[logins["is_alert"]]

# ---- Alert counts ----------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Logins", f"{len(logins):,}")
c2.metric("Alerts", f"{len(alerts):,}")
c3.metric("Alert rate", f"{len(alerts) / max(len(logins), 1):.1%}")
c4.metric("Accounts with alerts", alerts["username"].nunique())

kinds = {
    "Brute force": int(alerts["rule_brute_force"].sum()),
    "Password spraying": int(alerts["rule_password_spraying"].sum()),
    "Impossible travel": int(alerts["rule_impossible_travel"].sum()),
    "Model only": int((alerts["rule_points"] == 0).sum()),
}
st.write("**Alerts by type:** " + " · ".join(f"{name}: {count}" for name, count in kinds.items()))

# ---- Top risky logins ------------------------------------------------------
st.subheader("Top risky logins")
top = (
    logins[logins["risk_score"] >= min_risk]
    .sort_values(["risk_score", "timestamp"], ascending=[False, False])
    .head(25)[["timestamp", "username", "ip", "country", "success", "risk_score", "reason"]]
)
st.dataframe(
    top,
    hide_index=True,
    width="stretch",
    column_config={
        "risk_score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d"),
        "reason": st.column_config.TextColumn("Why it was flagged", width="large"),
    },
)

# ---- Alerts over time ------------------------------------------------------
left, right = st.columns(2)
with left:
    st.subheader("Alerts over time")
    per_day = alerts.groupby(alerts["timestamp"].dt.date).size().rename("alerts")
    per_day = per_day.reindex(pd.date_range(logins["timestamp"].min().date(), logins["timestamp"].max().date()).date, fill_value=0)
    st.bar_chart(per_day)

# ---- Map -------------------------------------------------------------------
with right:
    st.subheader("Login locations")
    only_alerts = st.checkbox("Show alerts only", value=False)
    points = (alerts if only_alerts else logins)[["latitude", "longitude", "is_alert"]].copy()
    points["color"] = points["is_alert"].map({True: "#d62728", False: "#8c9aa8"})
    points["size"] = points["is_alert"].map({True: 150_000, False: 60_000})
    st.map(points, latitude="latitude", longitude="longitude", color="color", size="size")
    st.caption("Red = alert, grey = normal login")
