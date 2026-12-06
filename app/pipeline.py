"""MediaPipe FaceLandmarker feature extraction and flagging inference pipeline."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

DEFAULT_TASK_MODEL = Path("models/pretrained/face_landmarker.task")
DEFAULT_HEAD_MODEL = Path("models/head.pkl")

BLENDSHAPE_KEYS = (
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "jawOpen",
)

FRAME_FEATURE_COLS = (
    "face_detected",
    "pitch_deg",
    "yaw_deg",
    "roll_deg",
    "abs_yaw_deg",
    "abs_pitch_deg",
    "iris_x_left",
    "iris_y_left",
    "iris_x_right",
    "iris_y_right",
    "iris_x_mean",
    "iris_y_mean",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "jawOpen",
    "gaze_horiz_asym",
    "gaze_vert_asym",
    "face_xc",
    "face_yc",
    "face_w",
    "face_h",
)

# MediaPipe 478-point landmark indices for eye corners, lids, and iris centers.
_LEFT_EYE_OUTER = 33
_LEFT_EYE_INNER = 133
_LEFT_EYE_TOP = 159
_LEFT_EYE_BOTTOM = 145
_LEFT_IRIS_CENTER = 468

_RIGHT_EYE_INNER = 362
_RIGHT_EYE_OUTER = 263
_RIGHT_EYE_TOP = 386
_RIGHT_EYE_BOTTOM = 374
_RIGHT_IRIS_CENTER = 473


def _safe_ratio(val: float, low: float, high: float) -> float:
    span = high - low
    if abs(span) < 1e-6:
        return 0.5
    return float(np.clip((val - low) / span, -0.5, 1.5))


def _zero_frame_features() -> dict[str, float]:
    feats = {k: 0.0 for k in FRAME_FEATURE_COLS}
    for k in ("iris_x_left", "iris_y_left", "iris_x_right", "iris_y_right", "iris_x_mean", "iris_y_mean"):
        feats[k] = 0.5
    return feats


class MediaPipeExtractor:
    """Extracts head pose, iris gaze, and blendshape features using MediaPipe FaceLandmarker."""

    def __init__(self, model_path: str | Path = DEFAULT_TASK_MODEL, num_faces: int = 1) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"MediaPipe FaceLandmarker bundle not found: {model_path}")
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=num_faces,
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
        )
        self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        self.landmarker.close()

    def extract_bgr(self, bgr: np.ndarray) -> tuple[dict[str, float], tuple[float, float, float, float] | None]:
        """Extract numeric features and normalized face box (x1, y1, x2, y2) from a BGR image."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect(mp_img)

        feats = _zero_frame_features()
        if not res.face_landmarks:
            return feats, None

        lm = res.face_landmarks[0]
        feats["face_detected"] = 1.0

        xs = np.array([p.x for p in lm], dtype=np.float32)
        ys = np.array([p.y for p in lm], dtype=np.float32)
        x1, x2 = float(np.clip(xs.min(), 0.0, 1.0)), float(np.clip(xs.max(), 0.0, 1.0))
        y1, y2 = float(np.clip(ys.min(), 0.0, 1.0)), float(np.clip(ys.max(), 0.0, 1.0))
        feats["face_xc"] = (x1 + x2) * 0.5
        feats["face_yc"] = (y1 + y2) * 0.5
        feats["face_w"] = max(x2 - x1, 0.0)
        feats["face_h"] = max(y2 - y1, 0.0)

        if res.facial_transformation_matrixes:
            rot = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)[:3, :3]
            angles, _, _, _, _, _ = cv2.RQDecomp3x3(rot)
            pitch, yaw, roll = float(angles[0]), float(angles[1]), float(angles[2])
            feats["pitch_deg"] = pitch
            feats["yaw_deg"] = yaw
            feats["roll_deg"] = roll
            feats["abs_yaw_deg"] = abs(yaw)
            feats["abs_pitch_deg"] = abs(pitch)

        if len(lm) > _RIGHT_IRIS_CENTER:
            lx = _safe_ratio(lm[_LEFT_IRIS_CENTER].x, lm[_LEFT_EYE_OUTER].x, lm[_LEFT_EYE_INNER].x)
            ly = _safe_ratio(lm[_LEFT_IRIS_CENTER].y, lm[_LEFT_EYE_TOP].y, lm[_LEFT_EYE_BOTTOM].y)
            rx = _safe_ratio(lm[_RIGHT_IRIS_CENTER].x, lm[_RIGHT_EYE_INNER].x, lm[_RIGHT_EYE_OUTER].x)
            ry = _safe_ratio(lm[_RIGHT_IRIS_CENTER].y, lm[_RIGHT_EYE_TOP].y, lm[_RIGHT_EYE_BOTTOM].y)
            feats["iris_x_left"] = lx
            feats["iris_y_left"] = ly
            feats["iris_x_right"] = rx
            feats["iris_y_right"] = ry
            feats["iris_x_mean"] = (lx + rx) * 0.5
            feats["iris_y_mean"] = (ly + ry) * 0.5

        if res.face_blendshapes:
            bs = {b.category_name: float(b.score) for b in res.face_blendshapes[0]}
            for key in BLENDSHAPE_KEYS:
                feats[key] = bs.get(key, 0.0)
            look_left = 0.5 * (feats["eyeLookOutLeft"] + feats["eyeLookInRight"])
            look_right = 0.5 * (feats["eyeLookInLeft"] + feats["eyeLookOutRight"])
            look_up = 0.5 * (feats["eyeLookUpLeft"] + feats["eyeLookUpRight"])
            look_down = 0.5 * (feats["eyeLookDownLeft"] + feats["eyeLookDownRight"])
            feats["gaze_horiz_asym"] = abs(look_left - look_right)
            feats["gaze_vert_asym"] = abs(look_up - look_down)

        return feats, (x1, y1, x2, y2)

    def extract_path(self, image_path: str | Path) -> dict[str, float]:
        """Extract features from an image file path."""
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise ValueError(f"Failed to read image: {image_path}")
        feats, _ = self.extract_bgr(bgr)
        return feats


def aggregate_window(frame_rows: list[dict[str, float]] | pd.DataFrame) -> dict[str, float]:
    """Aggregate per-frame feature dicts into a fixed-length sliding-window feature vector."""
    df = pd.DataFrame(frame_rows) if not isinstance(frame_rows, pd.DataFrame) else frame_rows
    out: dict[str, float] = {
        "window_n_frames": float(len(df)),
        "face_detected_rate": float(df["face_detected"].mean()) if len(df) else 0.0,
    }
    stat_cols = [c for c in FRAME_FEATURE_COLS if c != "face_detected"]
    for col in stat_cols:
        vals = df[col].to_numpy(dtype=np.float64)
        out[f"{col}_mean"] = float(np.mean(vals))
        out[f"{col}_std"] = float(np.std(vals))
        out[f"{col}_min"] = float(np.min(vals))
        out[f"{col}_max"] = float(np.max(vals))
    return out


class QuietWatchPipeline:
    """End-to-end MediaPipe + sklearn flagging head inference wrapper."""

    def __init__(
        self,
        task_model_path: str | Path = DEFAULT_TASK_MODEL,
        head_model_path: str | Path = DEFAULT_HEAD_MODEL,
    ) -> None:
        self.extractor = MediaPipeExtractor(task_model_path)
        bundle: dict[str, Any] = joblib.load(head_model_path)
        self.model = bundle["model"]
        self.feature_cols: list[str] = bundle["feature_cols"]
        self.threshold: float = float(bundle.get("threshold", 0.5))

    def predict_window(self, frame_rows: list[dict[str, float]]) -> dict[str, Any]:
        """Run the flagging head on a list of extracted per-frame feature dicts."""
        agg = aggregate_window(frame_rows)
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
        """Run MediaPipe extraction and flagging head on a single BGR frame."""
        t0 = time.perf_counter()
        feats, box = self.extractor.extract_bgr(bgr)
        pred = self.predict_window([feats])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        pred["box"] = list(box) if box is not None else None
        pred["latency_ms"] = round(latency_ms, 2)
        pred["pitch_deg"] = round(feats["pitch_deg"], 2)
        pred["yaw_deg"] = round(feats["yaw_deg"], 2)
        pred["roll_deg"] = round(feats["roll_deg"], 2)
        return pred
