"""Train the Champion flagging head on YOLOv8n-face + 6DRepNet360 + L2CS-Net window features."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import yaml

from src.train_head import build_estimator, get_feature_cols

WINDOWS_PATH = Path("data/features/champion_windows.csv")
MODEL_OUT = Path("models/head_champion.pkl")
BASELINE_STATS_OUT = Path("models/champion_baseline_stats.json")


def main() -> None:
    params = yaml.safe_load(Path("params.yaml").read_text())
    train_cfg = params.get("train", {})
    threshold = float(train_cfg.get("threshold", 0.8))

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
            "backend": "yolov8n_face_6drepnet360_l2cs",
        },
        MODEL_OUT,
    )

    normal_df = df[df["flagged"] == 0][feature_cols]
    baseline_stats = {
        "backend": "yolov8n_face_6drepnet360_l2cs",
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
