"""Evaluate the MediaPipe flagging head with Leave-One-Subject-Out CV and log to DagsHub MLflow."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut

from src.mlflow_utils import configure_mlflow
from src.train_head import build_estimator, get_feature_cols

WINDOWS_PATH = Path("data/features/mediapipe_windows.csv")
STATS_PATH = Path("data/features/extract_stats.json")
MODEL_PATH = Path("models/head.pkl")
BASELINE_STATS_PATH = Path("models/baseline_stats.json")
METRICS_OUT = Path("metrics.json")
REPORT_OUT = Path("reports/mediapipe_eval.txt")


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))
    fnr = float(fn / max(fn + tp, 1))
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def main() -> None:
    params = yaml.safe_load(Path("params.yaml").read_text())
    train_cfg = params.get("train", {})
    feat_cfg = params.get("features", {})
    threshold = float(train_cfg.get("threshold", 0.5))

    df = pd.read_csv(WINDOWS_PATH)
    feature_cols = get_feature_cols(df)
    X = df[feature_cols].to_numpy()
    y = df["flagged"].to_numpy(dtype=int)
    groups = df["subject"].to_numpy()

    logo = LeaveOneGroupOut()
    oof_prob = np.zeros(len(df), dtype=np.float64)
    per_subject: dict[str, dict[str, float]] = {}

    for train_idx, test_idx in logo.split(X, y, groups):
        subj = str(groups[test_idx[0]])
        clf = build_estimator(train_cfg)
        clf.fit(X[train_idx], y[train_idx])
        probs = clf.predict_proba(X[test_idx])[:, 1]
        oof_prob[test_idx] = probs
        preds = (probs >= threshold).astype(int)
        per_subject[subj] = _compute_metrics(y[test_idx], preds, probs)

    oof_pred = (oof_prob >= threshold).astype(int)
    overall = _compute_metrics(y, oof_pred, oof_prob)

    bundle = joblib.load(MODEL_PATH)
    full_model = bundle["model"]
    t0 = time.perf_counter()
    _ = full_model.predict_proba(X)
    head_ms = 1000.0 * (time.perf_counter() - t0) / max(len(X), 1)

    extract_stats = json.loads(STATS_PATH.read_text()) if STATS_PATH.exists() else {}
    extract_ms = float(extract_stats.get("avg_extract_latency_ms", 0.0))
    total_ms = round(extract_ms + head_ms, 2)
    fps = round(1000.0 / max(total_ms, 1e-6), 2)

    metrics = {
        **overall,
        "head_latency_ms": round(head_ms, 4),
        "extract_latency_ms": round(extract_ms, 2),
        "latency_ms": total_ms,
        "fps": fps,
        "face_detected_rate": float(extract_stats.get("face_detected_rate", 0.0)),
        "n_windows": int(len(df)),
        "n_features": int(len(feature_cols)),
    }
    for subj, sm in sorted(per_subject.items()):
        metrics[f"{subj}_f1"] = sm["f1"]
        metrics[f"{subj}_fpr"] = sm["false_positive_rate"]
        metrics[f"{subj}_roc_auc"] = sm["roc_auc"]

    METRICS_OUT.write_text(json.dumps(metrics, indent=2))

    report_lines = [
        "QuietWatch MediaPipe Baseline — Leave-One-Subject-Out (LOSO) Evaluation",
        f"Windows: {len(df)} | Features: {len(feature_cols)} | Threshold: {threshold}",
        "",
        classification_report(y, oof_pred, target_names=["normal", "flagged"], digits=4),
        "Confusion Matrix (rows=true [normal, flagged], cols=pred [normal, flagged]):",
        str(confusion_matrix(y, oof_pred, labels=[0, 1])),
        "",
        "Per-subject LOSO breakdown:",
        json.dumps(per_subject, indent=2),
    ]
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text("\n".join(report_lines))
    print("\n".join(report_lines))
    print("Saved", METRICS_OUT)

    uri = configure_mlflow("QuietWatch")
    print("Logging experiment to MLflow:", uri)
    with mlflow.start_run(run_name="baseline_mediapipe_rf") as run:
        mlflow.set_tags(
            {
                "backend": "mediapipe_face_landmarker",
                "split_strategy": "leave_one_subject_out_3fold",
                "dataset_doi": "10.17632/mjrfmvsh7d.1",
                "role": "challenger_baseline",
            }
        )
        mlflow.log_params(
            {
                "detector": "mediapipe_face_landmarker",
                "pose": "mediapipe_transformation_matrix",
                "gaze": "mediapipe_iris_and_blendshapes",
                "head_model": train_cfg.get("model", "random_forest"),
                "n_estimators": train_cfg.get("n_estimators", 200),
                "max_depth": train_cfg.get("max_depth", 12),
                "class_weight": str(train_cfg.get("class_weight", "balanced")),
                "threshold": threshold,
                "window_sec": feat_cfg.get("window_sec", 3),
                "stride_sec": feat_cfg.get("stride_sec", 1),
                "frame_skip": feat_cfg.get("frame_skip", 2),
            }
        )
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(METRICS_OUT))
        mlflow.log_artifact(str(REPORT_OUT))
        if STATS_PATH.exists():
            mlflow.log_artifact(str(STATS_PATH))
        if BASELINE_STATS_PATH.exists():
            mlflow.log_artifact(str(BASELINE_STATS_PATH))

        try:
            mlflow.sklearn.log_model(
                full_model,
                artifact_path="flag_head",
                registered_model_name="quietwatch-flag-head",
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )
        except Exception as exc:
            print("Model registry warning (logged artifact only):", exc)
            mlflow.sklearn.log_model(
                full_model,
                artifact_path="flag_head",
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )

        print("Logged MLflow run:", run.info.run_id)


if __name__ == "__main__":
    main()
