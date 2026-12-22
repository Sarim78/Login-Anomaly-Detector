"""Run the whole pipeline: ingest -> features -> train model -> score -> save.

Usage:
  python scripts/run_pipeline.py                         # uses data/raw/logins.csv
  python scripts/run_pipeline.py --input data/sample/logins_sample.csv
  python scripts/run_pipeline.py --no-db                 # skip the database
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # lets the script run even without PYTHONPATH=src

from detector import config  # noqa: E402
from detector.features import build_features  # noqa: E402
from detector.ingest import load_logs  # noqa: E402
from detector.model import baseline_cutoff, save_model, train_model  # noqa: E402
from detector.scoring import score_features  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=config.RAW_LOGS, help="login CSV to process")
    parser.add_argument("--no-db", action="store_true", help="do not write to the database")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if not args.input.exists():
        sys.exit(f"{args.input} not found. Run: python scripts/generate_logs.py")

    print(f"1/5 Ingest: reading {args.input}")
    logins = load_logs(args.input)
    print(f"    {len(logins)} clean logins, {logins['username'].nunique()} users")

    print("2/5 Features")
    feats = build_features(logins)

    cutoff = baseline_cutoff(feats)
    baseline = feats[feats["timestamp"] < cutoff]
    print(f"3/5 Model: training on {len(baseline)} baseline logins before {cutoff:%Y-%m-%d}")
    model = train_model(baseline)
    print(f"    saved to {save_model(model)}")

    print("4/5 Scoring (rules + model)")
    scored = score_features(feats, model)
    scored.to_csv(config.SCORED_CSV, index=False)
    n_alerts = int(scored["is_alert"].sum())
    print(f"    {n_alerts} alerts out of {len(scored)} logins (risk >= {config.ALERT_THRESHOLD})")

    if args.no_db:
        print("5/5 Database: skipped (--no-db)")
    else:
        from detector.database import get_engine, save_results  # imported here so --no-db needs no DB

        engine = get_engine()
        n_logins, n_saved = save_results(scored, engine)
        print(f"5/5 Database ({engine.dialect.name}): saved {n_logins} logins and {n_saved} alerts")

    print(f"Scored logins also written to {config.SCORED_CSV}")


if __name__ == "__main__":
    main()
