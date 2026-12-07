"""Data and artifact schema validation run in CI/CD before model evaluation gates."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

METRICS_FILES = [Path("metrics.json"), Path("metrics_champion.json")]
BASELINE_FILES = [Path("models/baseline_stats.json"), Path("models/champion_baseline_stats.json")]
WINDOWS_FILES = [Path("data/features/mediapipe_windows.csv"), Path("data/features/champion_windows.csv")]


def validate_metrics_file(path: Path) -> list[str]:
    errs: list[str] = []
    if not path.exists():
        return [f"Missing metrics file: {path}"]
    data = json.loads(path.read_text())
    for key in ("f1", "precision", "recall", "false_positive_rate", "roc_auc", "latency_ms"):
        if key not in data:
            errs.append(f"{path}: missing key '{key}'")
            continue
        val = float(data[key])
        if not math.isfinite(val):
            errs.append(f"{path}: non-finite value for '{key}'")
        elif key != "latency_ms" and not (0.0 <= val <= 1.0):
            errs.append(f"{path}: '{key}'={val} outside [0, 1]")
        elif key == "latency_ms" and val <= 0.0:
            errs.append(f"{path}: latency_ms must be > 0")
    return errs


def validate_baseline_stats(path: Path) -> list[str]:
    errs: list[str] = []
    if not path.exists():
        return [f"Missing baseline stats: {path}"]
    data = json.loads(path.read_text())
    means = data.get("normal_means", {})
    stds = data.get("normal_stds", {})
    if not means or len(means) != len(stds):
        errs.append(f"{path}: empty or mismatched normal_means/normal_stds")
    for k, v in means.items():
        if not math.isfinite(float(v)) or not math.isfinite(float(stds[k])) or float(stds[k]) < 0:
            errs.append(f"{path}: invalid stats for '{k}'")
    return errs


def validate_windows_csv(path: Path) -> list[str]:
    errs: list[str] = []
    if not path.exists():
        return []  # Optional in weightless CI without DVC pull
    df = pd.read_csv(path)
    if df.empty:
        return [f"{path}: empty dataset"]
    for col in ("scenario", "subject", "flagged"):
        if col not in df.columns:
            errs.append(f"{path}: missing required column '{col}'")
    if df.isna().any().any():
        errs.append(f"{path}: contains NaN values")
    if "flagged" in df.columns and not set(df["flagged"].unique()).issubset({0, 1}):
        errs.append(f"{path}: invalid non-binary values in 'flagged'")
    return errs


def main() -> int:
    errors: list[str] = []
    for p in METRICS_FILES:
        errors.extend(validate_metrics_file(p))
    for p in BASELINE_FILES:
        errors.extend(validate_baseline_stats(p))
    for p in WINDOWS_FILES:
        errors.extend(validate_windows_csv(p))

    if errors:
        print("DATA VALIDATION FAILED:")
        for e in errors:
            print(" -", e)
        return 1

    print("DATA VALIDATION PASSED: all metrics, baseline stats, and available feature tables valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
