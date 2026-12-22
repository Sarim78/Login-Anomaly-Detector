"""Turn cleaned login rows into the numbers the rules and model use."""
from __future__ import annotations

import numpy as np
import pandas as pd

from detector.config import WINDOW_MINUTES

EARTH_RADIUS_KM = 6371.0

FEATURE_COLUMNS = [
    "hour",
    "hour_offset",
    "failed_user_10m",
    "failed_ip_10m",
    "ip_users_10m",
    "new_device",
    "new_country",
    "distance_km",
    "speed_kmh",
]


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Works on floats, numpy arrays and Series."""
    lat1, lon1, lat2, lon2 = (np.radians(v) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _seconds(ts: pd.Series) -> np.ndarray:
    """Timestamps as float seconds since 1970 (independent of datetime unit)."""
    return (ts - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()


def _window_sum(times: np.ndarray, values: np.ndarray, window_s: float) -> np.ndarray:
    """For each row, sum `values` over the window (t - window, t]. `times` must be sorted."""
    csum = np.concatenate(([0.0], np.cumsum(values)))
    first = np.searchsorted(times, times - window_s, side="right")
    return csum[np.arange(1, len(times) + 1)] - csum[first]


def _distinct_in_window(times: np.ndarray, keys: np.ndarray, active: np.ndarray, window_s: float) -> np.ndarray:
    """For each row, count distinct `keys` among `active` rows in the window (t - window, t]."""
    out = np.zeros(len(times), dtype=int)
    counts: dict = {}
    left = 0
    for i in range(len(times)):
        if active[i]:
            counts[keys[i]] = counts.get(keys[i], 0) + 1
        while times[left] <= times[i] - window_s:
            if active[left]:
                counts[keys[left]] -= 1
                if counts[keys[left]] == 0:
                    del counts[keys[left]]
            left += 1
        out[i] = len(counts)
    return out


def _failed_counts(df: pd.DataFrame, secs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Failed attempts per user, failed attempts per IP, and distinct users failing per IP."""
    window_s = WINDOW_MINUTES * 60
    failed = (~df["success"].to_numpy(dtype=bool)).astype(float)
    per_user = np.zeros(len(df))
    per_ip = np.zeros(len(df))
    ip_users = np.zeros(len(df), dtype=int)
    users = df["username"].to_numpy()

    for positions in df.groupby("username").indices.values():
        per_user[positions] = _window_sum(secs[positions], failed[positions], window_s)
    for positions in df.groupby("ip").indices.values():
        per_ip[positions] = _window_sum(secs[positions], failed[positions], window_s)
        ip_users[positions] = _distinct_in_window(secs[positions], users[positions], failed[positions] > 0, window_s)
    return per_user, per_ip, ip_users


def _habit_features(df: pd.DataFrame, secs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compare each login with what this user has done in earlier successful logins.

    Returns (new_device, new_country, hour_offset):
      new_device / new_country: 1 if never used before by this user
      hour_offset: hours between this login's time of day and the user's usual time of day
    A user's very first login has no history, so all three are 0 for it.
    """
    new_device = np.zeros(len(df), dtype=int)
    new_country = np.zeros(len(df), dtype=int)
    hour_offset = np.zeros(len(df))
    devices = df["device"].to_numpy()
    countries = df["country"].to_numpy()
    success = df["success"].to_numpy(dtype=bool)
    day_hours = (secs % 86400) / 3600  # time of day as a decimal hour
    angles = 2 * np.pi * day_hours / 24  # a circle, so 23:00 is close to 01:00

    for positions in df.groupby("username").indices.values():
        known_devices: set = set()
        known_countries: set = set()
        sin_sum = cos_sum = 0.0  # running average direction of the user's login times
        for p in positions:  # positions are in time order
            if known_devices:  # user has at least one earlier successful login
                new_device[p] = int(devices[p] not in known_devices)
                new_country[p] = int(countries[p] not in known_countries)
                usual = (np.arctan2(sin_sum, cos_sum) % (2 * np.pi)) * 24 / (2 * np.pi)
                gap = abs(day_hours[p] - usual)
                hour_offset[p] = min(gap, 24 - gap)
            if success[p]:
                known_devices.add(devices[p])
                known_countries.add(countries[p])
                sin_sum += np.sin(angles[p])
                cos_sum += np.cos(angles[p])
    return new_device, new_country, hour_offset


def _since_last_success(df: pd.DataFrame, secs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance (km) and speed (km/h) from the user's previous successful login."""
    grp = df["username"]
    ok = df["success"].astype(bool)
    prev = pd.DataFrame(
        {
            "lat": df["latitude"].where(ok),
            "lon": df["longitude"].where(ok),
            "t": pd.Series(secs, index=df.index).where(ok),
        }
    )
    # forward-fill the last success, then shift so a row only sees *earlier* logins
    prev = prev.groupby(grp).ffill().groupby(grp).shift(1)

    distance = haversine_km(prev["lat"], prev["lon"], df["latitude"], df["longitude"]).fillna(0.0)
    hours = ((pd.Series(secs, index=df.index) - prev["t"]) / 3600).clip(lower=1 / 60)  # at least 1 minute
    speed = (distance / hours).fillna(0.0)
    return distance.to_numpy(), speed.to_numpy()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add feature columns to cleaned logins. Returns a new frame sorted by time.

    Failed-attempt counts include the current row. "Last login" means the user's
    previous *successful* login.
    """
    out = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    if out.empty:
        return out.assign(**{c: pd.Series(dtype=float) for c in FEATURE_COLUMNS})

    secs = _seconds(out["timestamp"])
    out["hour"] = out["timestamp"].dt.hour
    out["failed_user_10m"], out["failed_ip_10m"], out["ip_users_10m"] = _failed_counts(out, secs)
    out["new_device"], out["new_country"], out["hour_offset"] = _habit_features(out, secs)
    out["distance_km"], out["speed_kmh"] = _since_last_success(out, secs)
    out["hour_offset"] = out["hour_offset"].round(2)
    for col in ("failed_user_10m", "failed_ip_10m", "ip_users_10m"):
        out[col] = out[col].astype(int)
    out["distance_km"] = out["distance_km"].round(1)
    out["speed_kmh"] = out["speed_kmh"].round(1)
    return out
