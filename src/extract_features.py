"""Extract MediaPipe per-frame and sliding-window features from labeled scenario frames."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd
import yaml

from app.pipeline import MediaPipeExtractor, aggregate_window

LABELS_PATH = Path("data/interim/frame_labels.csv")
SCENARIOS_DIR = Path("data/interim/scenarios")
FRAMES_OUT = Path("data/features/mediapipe_frames.csv")
WINDOWS_OUT = Path("data/features/mediapipe_windows.csv")
STATS_OUT = Path("data/features/extract_stats.json")


def _clip_prefix(stem: str) -> str:
    return stem.split("_", 1)[0]


def _subject_id(stem: str) -> str:
    m = re.match(r"^(S\d+)", stem)
    return m.group(1) if m else stem[:2]


def build_windows(
    frames_df: pd.DataFrame,
    window_frames: int,
    stride_frames: int,
) -> pd.DataFrame:
    """Group sampled frames by (scenario, clip) into non-leaking sliding windows."""
    window_rows: list[dict] = []
    for (scenario, clip), grp in frames_df.groupby(["scenario", "clip"], sort=True):
        grp = grp.sort_values("idx").reset_index(drop=True)
        n = len(grp)
        starts = [0] if n <= window_frames else list(range(0, n - window_frames + 1, stride_frames))
        if n > window_frames and starts[-1] + window_frames < n:
            starts.append(n - window_frames)

        for w_idx, s in enumerate(starts):
            sub = grp.iloc[s : s + window_frames]
            agg = aggregate_window(sub)
            agg["scenario"] = int(scenario)
            agg["clip"] = str(clip)
            agg["subject"] = str(sub["subject"].iloc[0])
            agg["window_idx"] = w_idx
            agg["start_idx"] = int(sub["idx"].iloc[0])
            agg["end_idx"] = int(sub["idx"].iloc[-1])
            agg["flagged_frac"] = float(sub["flagged"].mean())
            agg["flagged"] = int(agg["flagged_frac"] >= 0.5)
            window_rows.append(agg)

    return pd.DataFrame(window_rows)


def main() -> None:
    params = yaml.safe_load(Path("params.yaml").read_text())
    feat_cfg = params.get("features", {})
    frame_skip = max(1, int(feat_cfg.get("frame_skip", 2)))
    window_sec = float(feat_cfg.get("window_sec", 3))
    stride_sec = float(feat_cfg.get("stride_sec", 1))
    assumed_fps = float(feat_cfg.get("assumed_fps", 10))

    window_frames = max(1, round(window_sec * assumed_fps / frame_skip))
    stride_frames = max(1, round(stride_sec * assumed_fps / frame_skip))

    labels = pd.read_csv(LABELS_PATH)
    labels["clip"] = labels["file"].map(_clip_prefix)
    labels["subject"] = labels["file"].map(_subject_id)

    # Sample every frame_skip-th frame within each (scenario, clip) to preserve sequence order.
    sampled = (
        labels.sort_values(["scenario", "clip", "idx"])
        .groupby(["scenario", "clip"], group_keys=False)
        .nth(slice(None, None, frame_skip))
        .reset_index(drop=True)
    )

    extractor = MediaPipeExtractor()
    rows: list[dict] = []
    t_start = time.perf_counter()
    total_infer_s = 0.0

    try:
        for i, r in enumerate(sampled.itertuples(index=False), start=1):
            img_path = SCENARIOS_DIR / f"Scenario {r.scenario}" / f"{r.file}.jpg"
            t0 = time.perf_counter()
            feats = extractor.extract_path(img_path)
            total_infer_s += time.perf_counter() - t0

            row = {
                "scenario": int(r.scenario),
                "idx": int(r.idx),
                "file": r.file,
                "clip": r.clip,
                "subject": r.subject,
                "head_gt": r.head,
                "eye_gt": r.eye,
                "mouth_gt": r.mouth,
                "flagged": int(r.flagged),
            }
            row.update(feats)
            rows.append(row)

            if i % 1000 == 0 or i == len(sampled):
                elapsed = time.perf_counter() - t_start
                print(f"[{i}/{len(sampled)}] elapsed={elapsed:.1f}s avg_infer_ms={1000*total_infer_s/i:.1f}")
    finally:
        extractor.close()

    frames_df = pd.DataFrame(rows)
    FRAMES_OUT.parent.mkdir(parents=True, exist_ok=True)
    frames_df.to_csv(FRAMES_OUT, index=False)

    windows_df = build_windows(frames_df, window_frames=window_frames, stride_frames=stride_frames)
    windows_df.to_csv(WINDOWS_OUT, index=False)

    avg_ms = 1000.0 * total_infer_s / max(len(frames_df), 1)
    stats = {
        "backend": "mediapipe_face_landmarker",
        "total_labels": int(len(labels)),
        "sampled_frames": int(len(frames_df)),
        "windows": int(len(windows_df)),
        "frame_skip": frame_skip,
        "window_frames": window_frames,
        "stride_frames": stride_frames,
        "face_detected_rate": round(float(frames_df["face_detected"].mean()), 4),
        "flagged_frame_rate": round(float(frames_df["flagged"].mean()), 4),
        "flagged_window_rate": round(float(windows_df["flagged"].mean()), 4),
        "avg_extract_latency_ms": round(avg_ms, 2),
        "extract_fps": round(1000.0 / max(avg_ms, 1e-6), 2),
    }
    STATS_OUT.write_text(json.dumps(stats, indent=2))
    print("Extraction complete:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
