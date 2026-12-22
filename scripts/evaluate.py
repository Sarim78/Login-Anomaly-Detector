"""Compare rules only vs model only vs combined score, using the planted attack labels.

Reads data/raw/scored_logins.csv (from run_pipeline.py) and data/raw/labels.csv,
prints the results, and writes them into the Results section of README.md.

Usage: python scripts/evaluate.py [--no-readme]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # lets the script run even without PYTHONPATH=src

from detector import config  # noqa: E402
from detector.model import baseline_cutoff  # noqa: E402

README = ROOT / "README.md"
START_MARK, END_MARK = "<!-- results:start -->", "<!-- results:end -->"
METHODS = {"Rules only": "rule_flag", "Model only": "model_flag", "Combined score": "is_alert"}
ATTACK_ORDER = ["brute_force", "password_spraying", "impossible_travel", "odd_hour_new_device"]


def precision_recall(flagged: pd.Series, is_attack: pd.Series) -> dict:
    """Row-level precision, recall and counts for one method."""
    tp = int((flagged & is_attack).sum())
    fp = int((flagged & ~is_attack).sum())
    fn = int((~flagged & is_attack).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def load_eval_rows() -> pd.DataFrame:
    """Scored logins joined to labels, keeping only rows after the baseline period."""
    scored = pd.read_csv(config.SCORED_CSV, parse_dates=["timestamp"])
    labels = pd.read_csv(config.RAW_LABELS)
    df = scored.merge(labels, on="row_id", how="left", validate="one_to_one")
    df["is_attack"] = df["is_attack"].fillna(False).astype(bool)
    return df[df["timestamp"] >= baseline_cutoff(scored)]


def build_report(df: pd.DataFrame) -> str:
    """Markdown tables with the comparison."""
    is_attack = df["is_attack"]
    results = {name: precision_recall(df[col].astype(bool), is_attack) for name, col in METHODS.items()}

    lines = [
        f"Evaluated on {len(df):,} logins after the {config.BASELINE_DAYS}-day baseline "
        f"({int(is_attack.sum())} planted attack rows). A login counts as caught when the method flags it.",
        "",
        "| Method | Precision | Recall | F1 | Attack rows caught | False alarms |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        caught = f"{r['tp']} of {r['tp'] + r['fn']}"
        lines.append(f"| {name} | {r['precision']:.2f} | {r['recall']:.2f} | {r['f1']:.2f} | {caught} | {r['fp']} |")

    lines += ["", "Recall by attack type (share of that attack's rows caught):", "",
              "| Attack type | Rows | Rules only | Model only | Combined score |", "|---|---|---|---|---|"]
    for kind in ATTACK_ORDER:
        part = df[df["attack_type"] == kind]
        if part.empty:
            continue
        cells = [f"{part[col].astype(bool).mean():.2f}" for col in METHODS.values()]
        lines.append(f"| {kind} | {len(part)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_readme(report: str) -> None:
    """Put the report between the results markers in README.md (adds them if missing)."""
    text = README.read_text(encoding="utf-8")
    block = f"{START_MARK}\n{report}\n{END_MARK}"
    if START_MARK in text and END_MARK in text:
        head, rest = text.split(START_MARK, 1)
        tail = rest.split(END_MARK, 1)[1]
        text = head + block + tail
    else:
        text = text.rstrip() + f"\n\n## Results\n\n{block}\n"
    README.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-readme", action="store_true", help="print only, do not edit README.md")
    args = parser.parse_args()

    for path in (config.SCORED_CSV, config.RAW_LABELS):
        if not path.exists():
            sys.exit(f"{path} not found. Run generate_logs.py and run_pipeline.py first.")

    report = build_report(load_eval_rows())
    print(report)
    if not args.no_readme:
        write_readme(report)
        print(f"\nResults written to {README}")


if __name__ == "__main__":
    main()
