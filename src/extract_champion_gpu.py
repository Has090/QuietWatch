"""GPU-accelerated feature extraction for YOLOv8n-face + 6DRepNet360 + L2CS-Net."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
from l2cs.utils import getArch
from PIL import Image
from safetensors.torch import load_file
from ultralytics import YOLO

from app.champion_pipeline import (
    aggregate_champion_window,
    build_champion_frame_features,
    zero_champion_frame_features,
)
from app.sixdrepnet360 import compute_euler_angles_from_rotation_matrices, load_sixdrepnet360

LABELS_PATH = Path("data/interim/frame_labels.csv")
SCENARIOS_DIR = Path("data/interim/scenarios")
PRETRAINED_DIR = Path("models/pretrained")
FRAMES_OUT = Path("data/features/champion_frames.csv")
WINDOWS_OUT = Path("data/features/champion_windows.csv")
STATS_OUT = Path("data/features/champion_extract_stats.json")


def _clip_prefix(stem: str) -> str:
    return stem.split("_", 1)[0]


def _subject_id(stem: str) -> str:
    m = re.match(r"^(S\d+)", stem)
    return m.group(1) if m else stem[:2]


def build_champion_windows(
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
            agg = aggregate_champion_window(sub)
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract 3-model champion features on GPU or CPU.")
    p.add_argument("--frame-skip", type=int, default=2, help="Sample every Nth frame per clip.")
    p.add_argument("--window-sec", type=float, default=5.0, help="Sliding window duration in seconds.")
    p.add_argument("--stride-sec", type=float, default=1.0, help="Sliding window stride in seconds.")
    p.add_argument("--assumed-fps", type=float, default=10.0, help="Assumed source FPS for Mendeley clips.")
    p.add_argument("--batch-size", type=int, default=32, help="Batch size for GPU inference.")
    p.add_argument("--limit", type=int, default=0, help="Optional max frames for smoke testing (0 = all).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running champion extraction on device={device} (batch_size={args.batch_size})")

    window_frames = max(1, round(args.window_sec * args.assumed_fps / max(args.frame_skip, 1)))
    stride_frames = max(1, round(args.stride_sec * args.assumed_fps / max(args.frame_skip, 1)))

    labels = pd.read_csv(LABELS_PATH)
    labels["clip"] = labels["file"].map(_clip_prefix)
    labels["subject"] = labels["file"].map(_subject_id)

    sampled = (
        labels.sort_values(["scenario", "clip", "idx"])
        .groupby(["scenario", "clip"], group_keys=False)
        .nth(slice(None, None, max(args.frame_skip, 1)))
        .reset_index(drop=True)
    )
    if args.limit > 0:
        sampled = sampled.iloc[: args.limit].reset_index(drop=True)

    yolo = YOLO(str(PRETRAINED_DIR / "yolov8n-face.pt"))
    repnet = load_sixdrepnet360(
        PRETRAINED_DIR / "6DRepNet360_Full-Rotation_300W_LP+Panoptic.pth",
        device=device,
    )
    l2cs = getArch("ResNet50", 90)
    l2cs.load_state_dict(load_file(str(PRETRAINED_DIR / "l2cs_gaze360_resnet50.safetensors")))
    l2cs.to(device).eval()

    tfm6d = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    tfml2 = T.Compose(
        [
            T.Resize((448, 448)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    softmax = nn.Softmax(dim=1)
    idx_tensor = torch.arange(90, dtype=torch.float32, device=device)

    rows: list[dict] = []
    t_start = time.perf_counter()
    total_infer_s = 0.0
    records = list(sampled.itertuples(index=False))

    for start in range(0, len(records), args.batch_size):
        chunk = records[start : start + args.batch_size]
        bgrs = [cv2.imread(str(SCENARIOS_DIR / f"Scenario {r.scenario}" / f"{r.file}.jpg")) for r in chunk]

        t0 = time.perf_counter()
        yolo_results = yolo.predict(bgrs, device=0 if device.type == "cuda" else "cpu", verbose=False)

        crop_indices: list[int] = []
        crop_boxes: list[tuple[float, float, float, float]] = []
        crop_confs: list[float] = []
        batch_6d: list[torch.Tensor] = []
        batch_l2: list[torch.Tensor] = []

        for idx_in_chunk, (bgr, res) in enumerate(zip(bgrs, yolo_results)):
            if bgr is None or res.boxes is None or len(res.boxes) == 0:
                continue
            h, w = bgr.shape[:2]
            best_i = int(torch.argmax(res.boxes.conf).item())
            conf = float(res.boxes.conf[best_i].item())
            x1, y1, x2, y2 = res.boxes.xyxy[best_i].cpu().numpy().tolist()
            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
            ix2, iy2 = min(w, int(x2)), min(h, int(y2))
            if ix2 - ix1 < 8 or iy2 - iy1 < 8:
                continue

            crop_rgb = cv2.cvtColor(bgr[iy1:iy2, ix1:ix2], cv2.COLOR_BGR2RGB)
            pil_rgb = Image.fromarray(crop_rgb)
            crop_indices.append(idx_in_chunk)
            crop_boxes.append((ix1 / w, iy1 / h, ix2 / w, iy2 / h))
            crop_confs.append(conf)
            batch_6d.append(tfm6d(pil_rgb))
            batch_l2.append(tfml2(pil_rgb))

        chunk_feats: list[dict[str, float]] = [zero_champion_frame_features() for _ in chunk]

        if crop_indices:
            with torch.no_grad():
                x6d = torch.stack(batch_6d).to(device)
                rot = repnet(x6d)
                eulers = (compute_euler_angles_from_rotation_matrices(rot) * 180.0 / np.pi).cpu().numpy()

                xl2 = torch.stack(batch_l2).to(device)
                gp, gy = l2cs(xl2)
                g_pitch = (torch.sum(softmax(gp) * idx_tensor, dim=1) * 4.0 - 180.0).cpu().numpy()
                g_yaw = (torch.sum(softmax(gy) * idx_tensor, dim=1) * 4.0 - 180.0).cpu().numpy()

            for k, idx_in_chunk in enumerate(crop_indices):
                chunk_feats[idx_in_chunk] = build_champion_frame_features(
                    box_norm=crop_boxes[k],
                    conf=crop_confs[k],
                    pitch_deg=float(eulers[k, 0]),
                    yaw_deg=float(eulers[k, 1]),
                    roll_deg=float(eulers[k, 2]),
                    gaze_pitch_deg=float(g_pitch[k]),
                    gaze_yaw_deg=float(g_yaw[k]),
                )

        if device.type == "cuda":
            torch.cuda.synchronize()
        total_infer_s += time.perf_counter() - t0

        for r, feats in zip(chunk, chunk_feats):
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

        done = min(start + len(chunk), len(records))
        if done % 640 < args.batch_size or done == len(records):
            elapsed = time.perf_counter() - t_start
            print(f"[{done}/{len(records)}] elapsed={elapsed:.1f}s avg_ms={1000.0*total_infer_s/done:.1f}", flush=True)

    frames_df = pd.DataFrame(rows)
    FRAMES_OUT.parent.mkdir(parents=True, exist_ok=True)
    frames_df.to_csv(FRAMES_OUT, index=False)

    windows_df = build_champion_windows(frames_df, window_frames=window_frames, stride_frames=stride_frames)
    windows_df.to_csv(WINDOWS_OUT, index=False)

    avg_ms = 1000.0 * total_infer_s / max(len(frames_df), 1)
    stats = {
        "backend": "yolov8n_face_6drepnet360_l2cs",
        "device": str(device),
        "total_labels": int(len(labels)),
        "sampled_frames": int(len(frames_df)),
        "windows": int(len(windows_df)),
        "frame_skip": int(args.frame_skip),
        "window_sec": float(args.window_sec),
        "stride_sec": float(args.stride_sec),
        "window_frames": int(window_frames),
        "stride_frames": int(stride_frames),
        "face_detected_rate": round(float(frames_df["face_detected"].mean()), 4),
        "flagged_frame_rate": round(float(frames_df["flagged"].mean()), 4),
        "flagged_window_rate": round(float(windows_df["flagged"].mean()), 4),
        "avg_extract_latency_ms": round(avg_ms, 2),
        "extract_fps": round(1000.0 / max(avg_ms, 1e-6), 2),
    }
    STATS_OUT.write_text(json.dumps(stats, indent=2))
    print("Champion extraction complete:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
