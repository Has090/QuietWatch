"""Evaluate QuietWatch end-to-end on real-world clips against a start_sec/end_sec/label CSV."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score

from app.champion_pipeline import ChampionPipeline
from app.pipeline import QuietWatchPipeline


def true_label_at(truth_df: pd.DataFrame, t_mid: float) -> str:
    """Return 'normal' or 'flagged' for timestamp t_mid from a video's ground-truth intervals."""
    hit = truth_df[(truth_df["start_sec"] <= t_mid) & (truth_df["end_sec"] > t_mid)]
    if hit.empty:
        return "normal"
    raw = str(hit["label"].iloc[0]).strip().lower()
    return "normal" if raw == "normal" else "flagged"


def evaluate_clip(
    video_path: Path,
    truth_df: pd.DataFrame,
    pipe,
    window_sec: float = 5.0,
    stride_sec: float = 2.0,
    sample_fps: float = 2.0,
) -> tuple[list[str], list[str], float, int]:
    """Run sliding-window inference on one video and align predictions with truth_df."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps / sample_fps)))
    feats_list: list[dict[str, float]] = []
    times: list[float] = []

    t0 = time.perf_counter()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            feats, _ = pipe.extractor.extract_bgr(frame)
            feats_list.append(feats)
            times.append(idx / fps)
        idx += 1
    cap.release()
    elapsed_s = time.perf_counter() - t0

    if not feats_list:
        return [], [], elapsed_s, 0

    duration = times[-1] + (1.0 / sample_fps)
    y_true: list[str] = []
    y_pred: list[str] = []
    start_t = 0.0
    while start_t < duration:
        end_t = min(duration, start_t + window_sec)
        idxs = [i for i, t in enumerate(times) if start_t <= t < end_t]
        if not idxs:
            idxs = [len(feats_list) - 1]
        pred = pipe.predict_window([feats_list[i] for i in idxs])
        y_true.append(true_label_at(truth_df, 0.5 * (start_t + end_t)))
        y_pred.append(pred["label"])
        if end_t >= duration:
            break
        start_t += stride_sec

    return y_true, y_pred, elapsed_s, len(feats_list)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate QuietWatch on real-world labeled video clips.")
    p.add_argument("--videos-dir", type=Path, required=True, help="Directory containing test .mp4/.webm clips.")
    p.add_argument("--labels-csv", type=Path, required=True, help="CSV with columns: video,start_sec,end_sec,label.")
    p.add_argument("--backend", choices=["mediapipe", "champion"], default="mediapipe")
    p.add_argument("--window-sec", type=float, default=5.0)
    p.add_argument("--stride-sec", type=float, default=2.0)
    p.add_argument("--out", type=Path, default=Path("reports/realworld_eval.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    truth = pd.read_csv(args.labels_csv)
    pipe = ChampionPipeline() if args.backend == "champion" else QuietWatchPipeline()
    sample_fps = 1.0 if args.backend == "champion" else 2.0

    all_true: list[str] = []
    all_pred: list[str] = []
    total_s = 0.0
    total_frames = 0

    for video_name, grp in truth.groupby("video", sort=True):
        vpath = args.videos_dir / str(video_name)
        yt, yp, sec, n_frames = evaluate_clip(
            vpath, grp, pipe, window_sec=args.window_sec, stride_sec=args.stride_sec, sample_fps=sample_fps
        )
        all_true.extend(yt)
        all_pred.extend(yp)
        total_s += sec
        total_frames += n_frames
        print(f"{video_name}: {len(yt)} windows, {n_frames} sampled frames in {sec:.1f}s")

    yt_bin = np.array([1 if v == "flagged" else 0 for v in all_true])
    yp_bin = np.array([1 if v == "flagged" else 0 for v in all_pred])
    tn, fp, fn, tp = confusion_matrix(yt_bin, yp_bin, labels=[0, 1]).ravel()
    summary = {
        "backend": args.backend,
        "windows": int(len(all_true)),
        "sampled_frames": int(total_frames),
        "f1": round(float(f1_score(yt_bin, yp_bin, zero_division=0)), 4),
        "precision": round(float(precision_score(yt_bin, yp_bin, zero_division=0)), 4),
        "recall": round(float(recall_score(yt_bin, yp_bin, zero_division=0)), 4),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
        "avg_frame_latency_ms": round(1000.0 * total_s / max(total_frames, 1), 2),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }
    print(classification_report(all_true, all_pred, labels=["normal", "flagged"], zero_division=0))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print("Saved", args.out, json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
