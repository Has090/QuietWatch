"""Champion ONNX pipeline: YOLOv8n-face + 6DRepNet360 + L2CS-Net + flagging head."""

from __future__ import annotations

import math
import time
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

    def extract_bgr(self, bgr: np.ndarray) -> tuple[dict[str, float], tuple[float, float, float, float] | None]:
        """Extract features and normalized face box (x1, y1, x2, y2) from a BGR frame."""
        h, w = bgr.shape[:2]
        res = self.yolo.predict(bgr, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return zero_champion_frame_features(), None

        best_idx = int(torch.argmax(res.boxes.conf).item())
        conf = float(res.boxes.conf[best_idx].item())
        x1, y1, x2, y2 = res.boxes.xyxy[best_idx].cpu().numpy().tolist()
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(w, int(x2)), min(h, int(y2))
        if ix2 - ix1 < 8 or iy2 - iy1 < 8:
            return zero_champion_frame_features(), None

        crop_rgb = cv2.cvtColor(bgr[iy1:iy2, ix1:ix2], cv2.COLOR_BGR2RGB)
        pil_rgb = Image.fromarray(crop_rgb)

        x6d = self.tfm6d(pil_rgb).unsqueeze(0).numpy()
        rot = self.rep_sess.run(None, {"input": x6d})[0]
        euler = (compute_euler_angles_from_rotation_matrices(torch.from_numpy(rot))[0] * 180.0 / np.pi).tolist()
        pitch_deg, yaw_deg, roll_deg = float(euler[0]), float(euler[1]), float(euler[2])

        xl2 = self.tfml2(pil_rgb).unsqueeze(0).numpy()
        gp, gy = self.l2_sess.run(None, {"input": xl2})
        gaze_pitch = float(np.sum(_softmax(gp) * self._bins, axis=1)[0] * 4.0 - 180.0)
        gaze_yaw = float(np.sum(_softmax(gy) * self._bins, axis=1)[0] * 4.0 - 180.0)

        box_norm = (
            float(np.clip(ix1 / w, 0.0, 1.0)),
            float(np.clip(iy1 / h, 0.0, 1.0)),
            float(np.clip(ix2 / w, 0.0, 1.0)),
            float(np.clip(iy2 / h, 0.0, 1.0)),
        )
        feats = build_champion_frame_features(
            box_norm=box_norm,
            conf=conf,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
            roll_deg=roll_deg,
            gaze_pitch_deg=gaze_pitch,
            gaze_yaw_deg=gaze_yaw,
        )
        return feats, box_norm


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
        self.threshold: float = float(bundle.get("threshold", 0.5))

    def predict_window(self, frame_rows: list[dict[str, float]]) -> dict[str, Any]:
        agg = aggregate_champion_window(frame_rows)
        vec = np.array([[agg.get(c, 0.0) for c in self.feature_cols]], dtype=np.float64)
        prob = float(self.model.predict_proba(vec)[0, 1])
        flagged = prob >= self.threshold
        return {
            "label": "flagged" if flagged else "normal",
            "flagged": bool(flagged),
            "probability": round(prob, 4),
            "face_detected_rate": round(agg["face_detected_rate"], 4),
        }

    def predict_frame(self, bgr: np.ndarray) -> dict[str, Any]:
        t0 = time.perf_counter()
        feats, box = self.extractor.extract_bgr(bgr)
        pred = self.predict_window([feats])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        pred["box"] = list(box) if box is not None else None
        pred["latency_ms"] = round(latency_ms, 2)
        pred["pitch_deg"] = round(feats["pitch_deg"], 2)
        pred["yaw_deg"] = round(feats["yaw_deg"], 2)
        pred["roll_deg"] = round(feats["roll_deg"], 2)
        pred["gaze_pitch_deg"] = round(feats["gaze_pitch_deg"], 2)
        pred["gaze_yaw_deg"] = round(feats["gaze_yaw_deg"], 2)
        return pred
