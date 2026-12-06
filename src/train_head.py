"""Train the QuietWatch flagging head on extracted sliding-window features."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

WINDOWS_PATH = Path("data/features/mediapipe_windows.csv")
MODEL_OUT = Path("models/head.pkl")
BASELINE_STATS_OUT = Path("models/baseline_stats.json")

META_COLS = {
    "scenario",
    "clip",
    "subject",
    "window_idx",
    "start_idx",
    "end_idx",
    "flagged_frac",
    "flagged",
    "window_n_frames",
}


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return sorted feature column names excluding metadata and label columns."""
    return [c for c in df.columns if c not in META_COLS]


def build_estimator(train_cfg: dict[str, Any]):
    """Construct the configured sklearn classifier from params.yaml."""
    kind = str(train_cfg.get("model", "random_forest")).lower()
    seed = int(train_cfg.get("random_state", 42))
    class_weight = train_cfg.get("class_weight", "balanced")

    if kind == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(train_cfg.get("n_estimators", 200)),
            max_depth=train_cfg.get("max_depth", 12),
            min_samples_leaf=int(train_cfg.get("min_samples_leaf", 3)),
            class_weight=class_weight,
            random_state=seed,
            n_jobs=-1,
        )
    if kind == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=seed)),
            ]
        )
    if kind == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=int(train_cfg.get("n_estimators", 150)),
            random_state=seed,
        )
    raise ValueError(f"Unsupported train.model: {kind}")


def main() -> None:
    params = yaml.safe_load(Path("params.yaml").read_text())
    train_cfg = params.get("train", {})
    threshold = float(train_cfg.get("threshold", 0.5))

    df = pd.read_csv(WINDOWS_PATH)
    feature_cols = get_feature_cols(df)
    X = df[feature_cols].to_numpy()
    y = df["flagged"].to_numpy(dtype=int)

    clf = build_estimator(train_cfg)
    clf.fit(X, y)

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "feature_cols": feature_cols,
            "threshold": threshold,
            "backend": "mediapipe_face_landmarker",
        },
        MODEL_OUT,
    )

    normal_df = df[df["flagged"] == 0][feature_cols]
    baseline_stats = {
        "n_windows": int(len(df)),
        "n_normal_windows": int(len(normal_df)),
        "n_features": int(len(feature_cols)),
        "normal_means": {c: round(float(normal_df[c].mean()), 6) for c in feature_cols},
        "normal_stds": {c: round(float(normal_df[c].std(ddof=0)), 6) for c in feature_cols},
    }
    BASELINE_STATS_OUT.write_text(json.dumps(baseline_stats, indent=2))
    print(f"Saved {MODEL_OUT} trained on {len(df)} windows ({len(feature_cols)} features)")


if __name__ == "__main__":
    main()
