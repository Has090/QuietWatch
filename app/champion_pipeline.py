"""Champion ONNX pipeline: YOLOv8n-face + 6DRepNet360 + L2CS-Net + multi-person ID tracking."""

from __future__ import annotations

import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from ultralytics import YOLO

from app.sixdrepnet360 import compute_euler_angles_from_rotation_matrices

DEFAULT_YOLO_ONNX = Path("models/onnx/yolov8n-face.onnx")
DEFAULT_REPNET_ONNX = Path("models/onnx/sixdrepnet360.onnx")
DEFAULT_L2CS_ONNX = Path("models/onnx/l2cs_gaze360.onnx")
DEFAULT_CHAMPION_HEAD = Path("models/head_champion.pkl")

CHAMPION_FRAME_FEATURE_COLS = (
    "face_detected",
    "face_conf",
    "face_xc",
    "face_yc",
    "face_w",
    "face_h",
    "pitch_deg",
    "yaw_deg",
    "roll_deg",
    "abs_yaw_deg",
    "abs_pitch_deg",
    "gaze_pitch_deg",
    "gaze_yaw_deg",
    "abs_gaze_pitch_deg",
    "abs_gaze_yaw_deg",
    "head_gaze_yaw_diff",
    "head_gaze_pitch_diff",
    "head_mag_deg",
    "gaze_mag_deg",
)


def zero_champion_frame_features() -> dict[str, float]:
    return {k: 0.0 for k in CHAMPION_FRAME_FEATURE_COLS}


def build_champion_frame_features(
    box_norm: tuple[float, float, float, float],
    conf: float,
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float,
    gaze_pitch_deg: float,
    gaze_yaw_deg: float,
) -> dict[str, float]:
    """Assemble the 19 numeric per-frame features for the 3-model champion pipeline."""
    x1, y1, x2, y2 = box_norm
    return {
        "face_detected": 1.0,
        "face_conf": float(conf),
        "face_xc": 0.5 * (x1 + x2),
        "face_yc": 0.5 * (y1 + y2),
        "face_w": max(x2 - x1, 0.0),
        "face_h": max(y2 - y1, 0.0),
        "pitch_deg": float(pitch_deg),
        "yaw_deg": float(yaw_deg),
        "roll_deg": float(roll_deg),
        "abs_yaw_deg": abs(float(yaw_deg)),
        "abs_pitch_deg": abs(float(pitch_deg)),
        "gaze_pitch_deg": float(gaze_pitch_deg),
        "gaze_yaw_deg": float(gaze_yaw_deg),
        "abs_gaze_pitch_deg": abs(float(gaze_pitch_deg)),
        "abs_gaze_yaw_deg": abs(float(gaze_yaw_deg)),
        "head_gaze_yaw_diff": abs(float(yaw_deg) - float(gaze_yaw_deg)),
        "head_gaze_pitch_diff": abs(float(pitch_deg) - float(gaze_pitch_deg)),
        "head_mag_deg": math.hypot(float(yaw_deg), float(pitch_deg)),
        "gaze_mag_deg": math.hypot(float(gaze_yaw_deg), float(gaze_pitch_deg)),
    }


def describe_movement(yaw_deg: float, pitch_deg: float, gaze_yaw_deg: float, gaze_pitch_deg: float) -> str:
    """Return a concise human-readable head/gaze movement cue."""
    cues: list[str] = []
    if yaw_deg <= -15.0:
        cues.append("Head Left")
    elif yaw_deg >= 15.0:
        cues.append("Head Right")
    if pitch_deg >= 14.0:
        cues.append("Head Down")
    elif pitch_deg <= -14.0:
        cues.append("Head Up")
    if not cues:
        if abs(gaze_yaw_deg) >= 18.0:
            cues.append("Gaze Side")
        elif abs(gaze_pitch_deg) >= 18.0:
            cues.append("Gaze Down/Up")
    return " + ".join(cues) if cues else "Centered"


def aggregate_champion_window(frame_rows: list[dict[str, float]] | pd.DataFrame) -> dict[str, float]:
    """Aggregate per-frame champion features into a fixed-length sliding-window vector."""
    df = pd.DataFrame(frame_rows) if not isinstance(frame_rows, pd.DataFrame) else frame_rows
    out: dict[str, float] = {
        "window_n_frames": float(len(df)),
        "face_detected_rate": float(df["face_detected"].mean()) if len(df) else 0.0,
    }
    stat_cols = [c for c in CHAMPION_FRAME_FEATURE_COLS if c != "face_detected"]
    for col in stat_cols:
        vals = df[col].to_numpy(dtype=np.float64)
        out[f"{col}_mean"] = float(np.mean(vals))
        out[f"{col}_std"] = float(np.std(vals))
        out[f"{col}_min"] = float(np.min(vals))
        out[f"{col}_max"] = float(np.max(vals))
    return out


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


def _crop_hist(bgr: np.ndarray | None, box: tuple[float, float, float, float]) -> np.ndarray | None:
    """Compute a normalized HSV appearance histogram for a normalized face box."""
    if bgr is None or bgr.size == 0:
        return None
    h, w = bgr.shape[:2]
    x1, y1 = max(0, int(box[0] * w)), max(0, int(box[1] * h))
    x2, y2 = min(w, int(box[2] * w)), min(h, int(box[3] * h))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    hsv = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    return hist


class PersonTracker:
    """Assigns persistent IDs (ID-1, ID-2, ...) using position, box scale, and appearance matching."""

    def __init__(self, window_len: int = 5, max_missed: int = 8) -> None:
        self.window_len = max(1, int(window_len))
        self.max_missed = max(1, int(max_missed))
        self._next_id = 1
        self._step = 0
        self._last_boxes: dict[str, tuple[float, float, float, float]] = {}
        self._last_seen: dict[str, int] = {}
        self._hists: dict[str, np.ndarray | None] = {}
        self.histories: dict[str, deque[dict[str, float]]] = {}

    def assign(
        self,
        boxes: list[tuple[float, float, float, float]],
        bgr: np.ndarray | None = None,
    ) -> list[str]:
        """Globally match detections to tracks using IoU, distance, scale ratio, and HSV appearance."""
        self._step += 1
        active_pids = [
            pid for pid, seen in self._last_seen.items() if (self._step - seen) <= self.max_missed
        ]
        det_hists = [_crop_hist(bgr, box) for box in boxes]

        candidates: list[tuple[float, int, str]] = []
        for det_i, box in enumerate(boxes):
            cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
            bw = max(box[2] - box[0], 0.03)
            bh = max(box[3] - box[1], 0.03)
            dh = det_hists[det_i]

            for pid in active_pids:
                prev = self._last_boxes[pid]
                pw = max(prev[2] - prev[0], 0.03)
                ph = max(prev[3] - prev[1], 0.03)

                # Reject depth/scale mismatches (prevents foreground person stealing occluded background ID).
                w_ratio = min(bw, pw) / max(bw, pw)
                h_ratio = min(bh, ph) / max(bh, ph)
                if w_ratio < 0.62 or h_ratio < 0.62:
                    continue

                iou = _box_iou(box, prev)
                pcx, pcy = 0.5 * (prev[0] + prev[2]), 0.5 * (prev[1] + prev[3])
                dist = math.hypot(cx - pcx, cy - pcy)
                max_dist = max(0.28, max(bw, pw) * 1.9)
                if iou < 0.10 and dist > max_dist:
                    continue

                scale_sim = 0.5 * (w_ratio + h_ratio)
                pos_sim = iou * 2.0 + max(0.0, 1.0 - dist / max_dist)
                app_sim = 0.0
                phist = self._hists.get(pid)
                if dh is not None and phist is not None:
                    app_sim = max(0.0, float(cv2.compareHist(dh, phist, cv2.HISTCMP_CORREL)))

                score = pos_sim + scale_sim * 1.5 + app_sim * 1.2
                candidates.append((score, det_i, pid))

        candidates.sort(key=lambda item: item[0], reverse=True)
        assigned: list[str | None] = [None] * len(boxes)
        used_pids: set[str] = set()

        for _, det_i, pid in candidates:
            if assigned[det_i] is not None or pid in used_pids:
                continue
            assigned[det_i] = pid
            used_pids.add(pid)
            self._last_boxes[pid] = boxes[det_i]
            self._last_seen[pid] = self._step
            if det_hists[det_i] is not None:
                prev_h = self._hists.get(pid)
                self._hists[pid] = (
                    det_hists[det_i] if prev_h is None else (0.75 * prev_h + 0.25 * det_hists[det_i])
                )

        for det_i, pid in enumerate(assigned):
            if pid is None:
                new_pid = f"ID-{self._next_id}"
                self._next_id += 1
                self.histories[new_pid] = deque(maxlen=self.window_len)
                self._last_boxes[new_pid] = boxes[det_i]
                self._last_seen[new_pid] = self._step
                self._hists[new_pid] = det_hists[det_i]
                assigned[det_i] = new_pid

        return [pid for pid in assigned if pid is not None]


def draw_annotated_frame(bgr: np.ndarray, detections: list[dict[str, Any]], timestamp_sec: float | None = None) -> np.ndarray:
    """Draw person IDs, green/red bounding boxes, movement cues, and head-direction arrows."""
    vis = bgr.copy()
    h, w = vis.shape[:2]

    if timestamp_sec is not None:
        stamp = f"QuietWatch | t={timestamp_sec:05.1f}s | Persons: {len(detections)}"
        cv2.rectangle(vis, (12, 10), (390, 40), (56, 34, 19), -1)  # Navy #132238 in BGR
        cv2.putText(vis, stamp, (20, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    for det in detections:
        box = det.get("box")
        if not box:
            continue
        x1, y1, x2, y2 = [int(v) for v in (box[0] * w, box[1] * h, box[2] * w, box[3] * h)]
        flagged = bool(det.get("flagged", False))
        color = (79, 83, 217) if flagged else (102, 158, 47)  # Coral #d9534f vs Green #2f9e66 (BGR)

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)

        pid = det.get("person_id", "ID-1")
        status_txt = "FLAGGED" if flagged else "NORMAL"
        prob = float(det.get("probability", 0.0))
        top_text = f"{pid} | {status_txt} ({prob:.2f})"
        (tw, th), _ = cv2.getTextSize(top_text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        ty1 = max(0, y1 - th - 10)
        cv2.rectangle(vis, (x1, ty1), (min(w, x1 + tw + 12), ty1 + th + 10), color, -1)
        cv2.putText(vis, top_text, (x1 + 6, ty1 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

        yaw = float(det.get("yaw_deg", 0.0))
        pitch = float(det.get("pitch_deg", 0.0))
        cue = det.get("movement", "Centered")
        bot_text = f"Yaw:{yaw:+.0f} Pitch:{pitch:+.0f} | {cue}"
        (bw, bh), _ = cv2.getTextSize(bot_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        by1 = min(h - bh - 8, y2 + 4)
        cv2.rectangle(vis, (x1, by1), (min(w, x1 + bw + 10), by1 + bh + 8), (56, 34, 19), -1)
        cv2.putText(vis, bot_text, (x1 + 5, by1 + bh + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        # Draw head-pose movement arrow from face center.
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        arrow_len = max(28, int(0.35 * (x2 - x1)))
        dx = int(arrow_len * math.sin(math.radians(yaw)))
        dy = int(arrow_len * math.sin(math.radians(pitch)))
        cv2.arrowedLine(vis, (cx, cy), (cx + dx, cy + dy), color, 3, tipLength=0.35)

    return vis


class ChampionONNXExtractor:
    """Runs YOLOv8n-face + 6DRepNet360 + L2CS-Net via ONNX Runtime on CPU."""

    def __init__(
        self,
        yolo_path: str | Path = DEFAULT_YOLO_ONNX,
        repnet_path: str | Path = DEFAULT_REPNET_ONNX,
        l2cs_path: str | Path = DEFAULT_L2CS_ONNX,
    ) -> None:
        import onnxruntime as ort

        self.yolo = YOLO(str(yolo_path), task="pose")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.rep_sess = ort.InferenceSession(str(repnet_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.l2_sess = ort.InferenceSession(str(l2cs_path), sess_options=opts, providers=["CPUExecutionProvider"])

        self.tfm6d = T.Compose(
            [
                T.Resize(256),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.tfml2 = T.Compose(
            [
                T.Resize((448, 448)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self._bins = np.arange(90, dtype=np.float32)

    def extract_all_faces_bgr(
        self, bgr: np.ndarray, conf_thresh: float = 0.45
    ) -> list[tuple[dict[str, float], tuple[float, float, float, float]]]:
        """Detect all faces in a BGR frame, deduplicate overlaps, and return sorted left-to-right."""
        h, w = bgr.shape[:2]
        res = self.yolo.predict(bgr, conf=conf_thresh, iou=0.45, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        candidates: list[tuple[int, int, int, int, float]] = []
        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        min_side = max(20, int(min(h, w) * 0.03))
        for box, conf in zip(boxes_xyxy, confs):
            ix1, iy1 = max(0, int(box[0])), max(0, int(box[1]))
            ix2, iy2 = min(w, int(box[2])), min(h, int(box[3]))
            if ix2 - ix1 >= min_side and iy2 - iy1 >= min_side:
                candidates.append((ix1, iy1, ix2, iy2, float(conf)))

        # Deduplicate any overlapping detections by keeping higher-confidence face box.
        candidates.sort(key=lambda d: d[4], reverse=True)
        raw_dets: list[tuple[int, int, int, int, float]] = []
        for det in candidates:
            b_norm = (det[0] / w, det[1] / h, det[2] / w, det[3] / h)
            if all(_box_iou(b_norm, (k[0] / w, k[1] / h, k[2] / w, k[3] / h)) < 0.40 for k in raw_dets):
                raw_dets.append(det)

        raw_dets.sort(key=lambda d: d[0])
        if not raw_dets:
            return []

        batch_6d: list[np.ndarray] = []
        batch_l2: list[np.ndarray] = []
        for ix1, iy1, ix2, iy2, _ in raw_dets:
            crop_rgb = cv2.cvtColor(bgr[iy1:iy2, ix1:ix2], cv2.COLOR_BGR2RGB)
            pil_rgb = Image.fromarray(crop_rgb)
            batch_6d.append(self.tfm6d(pil_rgb).numpy())
            batch_l2.append(self.tfml2(pil_rgb).numpy())

        x6d = np.stack(batch_6d, axis=0)
        rot = self.rep_sess.run(None, {"input": x6d})[0]
        eulers = (compute_euler_angles_from_rotation_matrices(torch.from_numpy(rot)) * 180.0 / np.pi).numpy()

        xl2 = np.stack(batch_l2, axis=0)
        gp, gy = self.l2_sess.run(None, {"input": xl2})
        gaze_pitches = np.sum(_softmax(gp) * self._bins, axis=1) * 4.0 - 180.0
        gaze_yaws = np.sum(_softmax(gy) * self._bins, axis=1) * 4.0 - 180.0

        results: list[tuple[dict[str, float], tuple[float, float, float, float]]] = []
        for i, (ix1, iy1, ix2, iy2, conf) in enumerate(raw_dets):
            box_norm = (
                float(np.clip(ix1 / w, 0.0, 1.0)),
                float(np.clip(iy1 / h, 0.0, 1.0)),
                float(np.clip(ix2 / w, 0.0, 1.0)),
                float(np.clip(iy2 / h, 0.0, 1.0)),
            )
            feats = build_champion_frame_features(
                box_norm=box_norm,
                conf=conf,
                pitch_deg=float(eulers[i, 0]),
                yaw_deg=float(eulers[i, 1]),
                roll_deg=float(eulers[i, 2]),
                gaze_pitch_deg=float(gaze_pitches[i]),
                gaze_yaw_deg=float(gaze_yaws[i]),
            )
            results.append((feats, box_norm))
        return results

    def extract_bgr(self, bgr: np.ndarray) -> tuple[dict[str, float], tuple[float, float, float, float] | None]:
        """Extract features and normalized face box for the highest-confidence face."""
        all_faces = self.extract_all_faces_bgr(bgr)
        if not all_faces:
            return zero_champion_frame_features(), None
        best = max(all_faces, key=lambda item: item[0]["face_conf"])
        return best[0], best[1]


class ChampionPipeline:
    """End-to-end ONNX 3-model + flagging head inference wrapper."""

    def __init__(
        self,
        yolo_path: str | Path = DEFAULT_YOLO_ONNX,
        repnet_path: str | Path = DEFAULT_REPNET_ONNX,
        l2cs_path: str | Path = DEFAULT_L2CS_ONNX,
        head_model_path: str | Path = DEFAULT_CHAMPION_HEAD,
    ) -> None:
        self.extractor = ChampionONNXExtractor(yolo_path, repnet_path, l2cs_path)
        bundle: dict[str, Any] = joblib.load(head_model_path)
        self.model = bundle["model"]
        self.feature_cols: list[str] = bundle["feature_cols"]
        self.threshold: float = float(bundle.get("threshold", 0.8))
        self._importances: np.ndarray = np.asarray(
            getattr(self.model, "feature_importances_", np.ones(len(self.feature_cols))),
            dtype=np.float64,
        )
        stats_path = Path("models/champion_baseline_stats.json")
        if stats_path.exists():
            stats = json.loads(stats_path.read_text())
            self._ref_means = stats.get("normal_means", {})
            self._ref_stds = stats.get("normal_stds", {})
        else:
            self._ref_means = {}
            self._ref_stds = {}

    def explain_window(self, agg: dict[str, float], top_k: int = 3) -> list[dict[str, Any]]:
        """Compute lightweight top-k feature contributions (importance * |z-score|) in <0.05ms."""
        scored: list[tuple[float, str, float, float]] = []
        for idx, col in enumerate(self.feature_cols):
            val = float(agg.get(col, 0.0))
            mean = float(self._ref_means.get(col, 0.0))
            std = max(float(self._ref_stds.get(col, 1.0)), 1e-3)
            z = abs(val - mean) / std
            imp = float(self._importances[idx]) if idx < len(self._importances) else 1.0
            scored.append((imp * z, col, val, z))
        scored.sort(key=lambda item: item[0], reverse=True)
        total = sum(s[0] for s in scored[:top_k]) or 1.0
        return [
            {
                "feature": col,
                "value": round(val, 2),
                "z_score": round(z, 2),
                "share_pct": round(100.0 * score / total, 1),
            }
            for score, col, val, z in scored[:top_k]
        ]

    def predict_window(self, frame_rows: list[dict[str, float]]) -> dict[str, Any]:
        agg = aggregate_champion_window(frame_rows)
        vec = np.array([[agg.get(c, 0.0) for c in self.feature_cols]], dtype=np.float64)
        prob = float(self.model.predict_proba(vec)[0, 1])
        flagged = prob >= self.threshold
        explanations = self.explain_window(agg, top_k=3)
        return {
            "label": "flagged" if flagged else "normal",
            "flagged": bool(flagged),
            "probability": round(prob, 4),
            "face_detected_rate": round(agg["face_detected_rate"], 4),
            "explanations": explanations,
            "top_reason": ", ".join(f"{e['feature']}={e['value']} ({e['share_pct']}%)" for e in explanations[:2]),
        }

    def predict_frame(self, bgr: np.ndarray, tracker: PersonTracker | None = None) -> dict[str, Any]:
        """Detect all persons in a single BGR frame, assign IDs, and predict normal/flagged."""
        t0 = time.perf_counter()
        faces = self.extractor.extract_all_faces_bgr(bgr)
        boxes = [box for _, box in faces]
        pids = tracker.assign(boxes, bgr=bgr) if tracker is not None else [f"ID-{i + 1}" for i in range(len(faces))]

        persons: list[dict[str, Any]] = []
        for (feats, box), pid in zip(faces, pids):
            if tracker is not None:
                tracker.histories[pid].append(feats)
                pred = self.predict_window(list(tracker.histories[pid]))
            else:
                pred = self.predict_window([feats])
            persons.append(
                {
                    "person_id": pid,
                    "box": list(box),
                    **pred,
                    "pitch_deg": round(feats["pitch_deg"], 1),
                    "yaw_deg": round(feats["yaw_deg"], 1),
                    "roll_deg": round(feats["roll_deg"], 1),
                    "gaze_pitch_deg": round(feats["gaze_pitch_deg"], 1),
                    "gaze_yaw_deg": round(feats["gaze_yaw_deg"], 1),
                    "movement": describe_movement(
                        feats["yaw_deg"], feats["pitch_deg"], feats["gaze_yaw_deg"], feats["gaze_pitch_deg"]
                    ),
                }
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if persons:
            primary = max(persons, key=lambda p: p["probability"])
            return {**primary, "persons": persons, "latency_ms": latency_ms}
        return {
            "person_id": None,
            "box": None,
            "label": "normal",
            "flagged": False,
            "probability": 0.0,
            "face_detected_rate": 0.0,
            "pitch_deg": 0.0,
            "yaw_deg": 0.0,
            "roll_deg": 0.0,
            "gaze_pitch_deg": 0.0,
            "gaze_yaw_deg": 0.0,
            "movement": "No Face",
            "persons": [],
            "latency_ms": latency_ms,
        }
