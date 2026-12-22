"""Generate fake login logs with planted attacks, plus a labels file.

Writes:
  data/raw/logins.csv     all logins (50 users, 30 days)
  data/raw/labels.csv     row_id, is_attack, attack_type  (row_id = row number in logins.csv)
  data/sample/            a small sample of both files (10 users)

Everything here is fake: made-up usernames, documentation IP ranges, real city coordinates.
Usage: python scripts/generate_logs.py [--seed 42]
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # lets the script run even without PYTHONPATH=src

from detector.config import BASELINE_DAYS, RAW_DIR, SAMPLE_DIR  # noqa: E402
from detector.features import haversine_km  # noqa: E402

START = datetime(2026, 11, 1)
DAYS = 30
N_USERS = 50
SAMPLE_USERS = 10
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
CITY = tuple[str, str, float, float]  # name, country, latitude, longitude

HOME_CITIES: list[CITY] = [
    ("New York", "US", 40.7128, -74.0060),
    ("London", "GB", 51.5074, -0.1278),
    ("Berlin", "DE", 52.5200, 13.4050),
    ("Toronto", "CA", 43.6532, -79.3832),
    ("Sydney", "AU", -33.8688, 151.2093),
    ("Mumbai", "IN", 19.0760, 72.8777),
    ("Singapore", "SG", 1.3521, 103.8198),
    ("Sao Paulo", "BR", -23.5505, -46.6333),
    ("Tokyo", "JP", 35.6762, 139.6503),
    ("Chicago", "US", 41.8781, -87.6298),
]
ATTACKER_CITIES: list[CITY] = [
    ("Lagos", "NG", 6.5244, 3.3792),
    ("Moscow", "RU", 55.7558, 37.6173),
    ("Hanoi", "VN", 21.0278, 105.8342),
    ("Bucharest", "RO", 44.4268, 26.1025),
]
DESKTOPS = ["Windows-Chrome", "Windows-Edge", "Mac-Safari", "Mac-Chrome", "Linux-Firefox"]
PHONES = ["iPhone-Safari", "Android-Chrome"]
ATTACK_TOOLS = ["Linux-Curl", "Linux-PythonRequests", "Windows-Headless"]

# Planted incidents (all start after the baseline period)
N_BRUTE_FORCE = 4
N_SPRAY = 3
N_TRAVEL = 6
N_ODD = 10
FIRST_ATTACK_DAY = BASELINE_DAYS + 1
LAST_ATTACK_DAY = DAYS - 2


@dataclass
class User:
    name: str
    city: CITY
    city_index: int
    ips: list[str]
    devices: list[str]
    start_hour: int
    end_hour: int
    rate: float  # average logins per weekday


def make_row(ts: datetime, user: str, ip: str, city: CITY, device: str, success: bool,
             rng: np.random.Generator, attack: str = "") -> dict:
    """One login record. `attack` is a hidden label that is removed before saving the logs."""
    name, country, lat, lon = city
    return {
        "timestamp": ts,
        "username": user,
        "ip": ip,
        "country": country,
        "city": name,
        "latitude": round(lat + rng.normal(0, 0.01), 4),
        "longitude": round(lon + rng.normal(0, 0.01), 4),
        "device": device,
        "success": success,
        "attack": attack,
    }


def make_users(rng: np.random.Generator) -> list[User]:
    users = []
    for i in range(1, N_USERS + 1):
        c = int(rng.integers(len(HOME_CITIES)))
        host_ids = rng.choice(np.arange(1, 21), size=2, replace=False)
        devices = [str(rng.choice(DESKTOPS))]
        if rng.random() < 0.5:
            devices.append(str(rng.choice(PHONES)))
        start = int(rng.integers(7, 11))
        users.append(User(
            name=f"user{i:02d}",
            city=HOME_CITIES[c],
            city_index=c,
            ips=[f"203.0.113.{c * 20 + int(h)}" for h in host_ids],  # 203.0.113.0/24 is a documentation range
            devices=devices,
            start_hour=start,
            end_hour=start + int(rng.integers(8, 11)),
            rate=float(rng.uniform(1.5, 3.5)),
        ))
    return users


def normal_logins(rng: np.random.Generator, users: list[User]) -> list[dict]:
    """Everyday behaviour: office-hours logins from familiar IPs and devices, a few typos."""
    rows = []
    for u in users:
        for day in range(DAYS):
            date = START + timedelta(days=day)
            n = rng.poisson(u.rate if date.weekday() < 5 else 0.3)
            for _ in range(n):
                ts = date + timedelta(seconds=int(rng.integers(u.start_hour * 3600, u.end_hour * 3600)))
                ip = u.ips[0] if rng.random() < 0.7 else u.ips[1]
                device = u.devices[0] if len(u.devices) == 1 or rng.random() < 0.75 else u.devices[1]
                if rng.random() < 0.04:  # mistyped password once or twice, then success
                    for k in range(int(rng.integers(1, 3))):
                        rows.append(make_row(ts - timedelta(seconds=30 * (k + 1)), u.name, ip, u.city, device, False, rng))
                rows.append(make_row(ts, u.name, ip, u.city, device, True, rng))
    return rows


def random_start(rng: np.random.Generator) -> datetime:
    day = int(rng.integers(FIRST_ATTACK_DAY, LAST_ATTACK_DAY + 1))
    return START + timedelta(days=day, seconds=int(rng.integers(0, 86400)))


def plant_brute_force(rng, users, rows, ip_counter) -> None:
    """One attacker IP hammers one account: 30-45 failures in a few minutes."""
    for _ in range(N_BRUTE_FORCE):
        victim = users[int(rng.integers(len(users)))]
        city = ATTACKER_CITIES[int(rng.integers(len(ATTACKER_CITIES)))]
        ip, tool = next(ip_counter), str(rng.choice(ATTACK_TOOLS))
        ts = random_start(rng)
        n = int(rng.integers(30, 46))
        for k in range(n):
            ts += timedelta(seconds=int(rng.integers(3, 9)))
            last_and_wins = k == n - 1 and rng.random() < 0.5
            rows.append(make_row(ts, victim.name, ip, city, tool, last_and_wins, rng, "brute_force"))


def plant_spraying(rng, users, rows, ip_counter) -> None:
    """One attacker IP tries a few passwords against many accounts, slowly."""
    for _ in range(N_SPRAY):
        n_targets = int(rng.integers(15, 21))
        targets = rng.choice(len(users), size=n_targets, replace=False)
        city = ATTACKER_CITIES[int(rng.integers(len(ATTACKER_CITIES)))]
        ip, tool = next(ip_counter), str(rng.choice(ATTACK_TOOLS))
        ts = random_start(rng)
        for t in targets:
            for _ in range(int(rng.integers(1, 3))):
                ts += timedelta(seconds=int(rng.integers(15, 31)))
                rows.append(make_row(ts, users[t].name, ip, city, tool, False, rng, "password_spraying"))
        if rng.random() < 0.3:  # one weak password gets through
            ts += timedelta(seconds=20)
            rows.append(make_row(ts, users[int(targets[-1])].name, ip, city, tool, True, rng, "password_spraying"))


def plant_impossible_travel(rng, users, rows, ip_counter) -> None:
    """A successful login from a far-away country shortly after the user's normal login."""
    by_name = {u.name: u for u in users}
    all_cities = HOME_CITIES + ATTACKER_CITIES
    earliest = START + timedelta(days=FIRST_ATTACK_DAY)
    candidates = [r for r in rows if r["success"] and not r["attack"] and r["timestamp"] >= earliest]
    for _ in range(N_TRAVEL):
        anchor = candidates[int(rng.integers(len(candidates)))]
        user = by_name[anchor["username"]]
        far = [c for c in all_cities if haversine_km(user.city[2], user.city[3], c[2], c[3]) > 5000]
        city = far[int(rng.integers(len(far)))]
        ts = anchor["timestamp"] + timedelta(minutes=int(rng.integers(15, 61)))
        device = user.devices[0] if rng.random() < 0.3 else str(rng.choice(ATTACK_TOOLS))
        rows.append(make_row(ts, user.name, next(ip_counter), city, device, True, rng, "impossible_travel"))
        # The account is locked for 14 hours afterwards, so no normal logins follow right away
        rows[:] = [r for r in rows if not (
            r["username"] == user.name and not r["attack"] and ts < r["timestamp"] <= ts + timedelta(hours=14)
        )]


def plant_odd_hour_new_device(rng, users, rows) -> None:
    """Successful logins at 01:00-04:59 and/or from a device the user has never used."""
    for k in range(N_ODD):
        user = users[int(rng.integers(len(users)))]
        day = int(rng.integers(FIRST_ATTACK_DAY, LAST_ATTACK_DAY + 1))
        odd_hour = k < 8  # 8 at a strange hour, 2 at a normal hour
        new_device = k < 6 or k >= 8  # 6 both, 2 hour-only (known device), 2 device-only
        hour = int(rng.integers(1, 5)) if odd_hour else int(rng.integers(user.start_hour, user.end_hour))
        ts = START + timedelta(days=day, hours=hour, minutes=int(rng.integers(0, 60)), seconds=int(rng.integers(0, 60)))
        device = f"Unknown-Device-{k + 1}" if new_device else user.devices[0]
        rows.append(make_row(ts, user.name, user.ips[int(rng.integers(len(user.ips)))], user.city, device, True, rng, "odd_hour_new_device"))


def ip_pool():
    """Endless supply of attacker IPs from the 198.51.100.0/24 documentation range."""
    n = 1
    while True:
        yield f"198.51.100.{n}"
        n += 1


def add_bad_rows(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Append a few broken rows so the ingest step has something to clean."""
    picks = df.sample(6, random_state=int(rng.integers(1_000_000))).copy()
    picks["success"] = picks["success"].astype(object)  # lets us store a non-boolean value
    picks.iloc[0, picks.columns.get_loc("timestamp")] = "not-a-time"
    picks.iloc[1, picks.columns.get_loc("username")] = ""
    picks.iloc[2, picks.columns.get_loc("latitude")] = 999.0
    picks.iloc[3, picks.columns.get_loc("ip")] = "999.1.1.1"
    picks.iloc[4, picks.columns.get_loc("success")] = "maybe"
    dup = df.iloc[[int(rng.integers(len(df)))]]  # an exact duplicate of a real row
    return pd.concat([df, picks.iloc[:5], dup], ignore_index=True)


def save(df: pd.DataFrame, attack: pd.Series, out_dir: Path, suffix: str = "") -> None:
    """Write logins and labels. row_id in the labels is the row number in the logins file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = pd.DataFrame({
        "row_id": np.arange(len(df)),
        "is_attack": (attack != "").to_numpy(),
        "attack_type": attack.replace("", "normal").to_numpy(),
    })
    df.to_csv(out_dir / f"logins{suffix}.csv", index=False)
    labels.to_csv(out_dir / f"labels{suffix}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    users = make_users(rng)
    rows = normal_logins(rng, users)
    ips = ip_pool()
    plant_brute_force(rng, users, rows, ips)
    plant_spraying(rng, users, rows, ips)
    plant_impossible_travel(rng, users, rows, ips)
    plant_odd_hour_new_device(rng, users, rows)

    data = pd.DataFrame(rows).sort_values("timestamp", kind="stable").reset_index(drop=True)
    attack = data.pop("attack")
    data["timestamp"] = data["timestamp"].dt.strftime(TIME_FORMAT)

    # Small sample: the first 10 users, row numbers restarted from 0
    keep = data["username"].isin([u.name for u in users[:SAMPLE_USERS]])
    save(data[keep].reset_index(drop=True), attack[keep].reset_index(drop=True), SAMPLE_DIR, "_sample")

    # Full dataset, with a few broken rows added at the end
    full = add_bad_rows(data, rng)
    full_attack = pd.concat([attack, pd.Series([""] * (len(full) - len(attack)))], ignore_index=True)
    save(full, full_attack, RAW_DIR)

    print(f"Wrote {len(full)} rows to {RAW_DIR} ({int((full_attack != '').sum())} attack rows)")
    print(attack[attack != ""].value_counts().to_string())
    print(f"Sample: {int(keep.sum())} rows in {SAMPLE_DIR}")


if __name__ == "__main__":
    main()
