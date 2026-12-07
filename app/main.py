"""QuietWatch Flask backend: live webcam analysis, max-20s video upload, and /metrics."""

from __future__ import annotations

import base64
import json
import os
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

DEFAULT_TASK_MODEL = Path("models/pretrained/face_landmarker.task")
DEFAULT_HEAD_MODEL = Path("models/head.pkl")
DEFAULT_YOLO_ONNX = Path("models/onnx/yolov8n-face.onnx")
DEFAULT_REPNET_ONNX = Path("models/onnx/sixdrepnet360.onnx")
DEFAULT_L2CS_ONNX = Path("models/onnx/l2cs_gaze360.onnx")
DEFAULT_CHAMPION_HEAD = Path("models/head_champion.pkl")

MAX_VIDEO_SECONDS = 20.0
DEFAULT_WINDOW_SEC = 5.0
DEFAULT_STRIDE_SEC = 2.0

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB upload cap

_lock = threading.Lock()
_pipelines: dict[str, Any] = {}
_metrics_state: dict[str, Any] = {
    "requests_total": 0,
    "frame_requests": 0,
    "video_requests": 0,
    "errors_total": 0,
    "total_windows": 0,
    "flagged_windows": 0,
    "latencies_ms": deque(maxlen=200),
    "recent_yaws": deque(maxlen=200),
    "recent_pitches": deque(maxlen=200),
    "active_backend": "mediapipe",
}


def _backend_availability() -> dict[str, bool]:
    mp_ok = DEFAULT_TASK_MODEL.exists() and DEFAULT_HEAD_MODEL.exists()
    champ_ok = all(
        p.exists()
        for p in (DEFAULT_YOLO_ONNX, DEFAULT_REPNET_ONNX, DEFAULT_L2CS_ONNX, DEFAULT_CHAMPION_HEAD)
    )
    return {"mediapipe": mp_ok, "champion": champ_ok}


def get_pipeline(backend: str = "mediapipe"):
    """Lazily load and cache the requested inference pipeline."""
    backend = (backend or "mediapipe").lower().strip()
    if backend not in {"mediapipe", "champion"}:
        raise ValueError(f"Unknown backend '{backend}'. Use 'mediapipe' or 'champion'.")
    with _lock:
        if backend not in _pipelines:
            if backend == "mediapipe":
                from app.pipeline import QuietWatchPipeline

                _pipelines[backend] = QuietWatchPipeline(DEFAULT_TASK_MODEL, DEFAULT_HEAD_MODEL)
            else:
                from app.champion_pipeline import ChampionPipeline

                _pipelines[backend] = ChampionPipeline(
                    DEFAULT_YOLO_ONNX,
                    DEFAULT_REPNET_ONNX,
                    DEFAULT_L2CS_ONNX,
                    DEFAULT_CHAMPION_HEAD,
                )
        _metrics_state["active_backend"] = backend
        return _pipelines[backend]


def _draw_box_b64(bgr: np.ndarray, box: list[float] | None, label: str, prob: float) -> str:
    """Draw a green (normal) or red (flagged) bounding box and return a base64 JPEG."""
    vis = bgr.copy()
    h, w = vis.shape[:2]
    color = (0, 0, 255) if label == "flagged" else (0, 200, 0)
    text = f"{label.upper()} ({prob:.2f})"
    if box is not None:
        x1, y1, x2, y2 = [int(v) for v in (box[0] * w, box[1] * h, box[2] * w, box[3] * h)]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
        cv2.putText(vis, text, (x1, max(24, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    else:
        cv2.putText(vis, f"NO FACE | {text}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _decode_frame_request() -> tuple[np.ndarray | None, str]:
    """Decode an uploaded image file or base64 JSON payload into a BGR numpy array."""
    if "frame" in request.files:
        raw = request.files["frame"].read()
        backend = request.form.get("backend", "mediapipe")
    elif request.is_json:
        payload = request.get_json(silent=True) or {}
        b64 = str(payload.get("image", ""))
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        raw = base64.b64decode(b64) if b64 else b""
        backend = str(payload.get("backend", "mediapipe"))
    else:
        return None, "mediapipe"

    if not raw:
        return None, backend
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return bgr, backend


def _drift_summary() -> dict[str, Any]:
    """Compare incoming yaw/pitch distribution against saved normal baseline stats."""
    stats_path = Path("models/baseline_stats.json")
    if not stats_path.exists() or len(_metrics_state["recent_yaws"]) < 5:
        return {"status": "insufficient_data", "samples": len(_metrics_state["recent_yaws"])}
    base = json.loads(stats_path.read_text())
    yaw_ref = float(base.get("normal_means", {}).get("yaw_deg_mean", 0.0))
    yaw_std = max(float(base.get("normal_stds", {}).get("yaw_deg_mean", 10.0)), 1.0)
    cur_yaw = float(np.mean(_metrics_state["recent_yaws"]))
    z_yaw = abs(cur_yaw - yaw_ref) / yaw_std
    return {
        "status": "drift_warning" if z_yaw > 2.5 else "ok",
        "samples": len(_metrics_state["recent_yaws"]),
        "yaw_zscore": round(z_yaw, 2),
    }


@app.get("/")
def index():
    return render_template("index.html", backends=_backend_availability(), max_video_sec=int(MAX_VIDEO_SECONDS))


@app.get("/health")
def health():
    return jsonify(
        status="ok",
        app="QuietWatch",
        backends=_backend_availability(),
        max_video_sec=MAX_VIDEO_SECONDS,
        window_sec=DEFAULT_WINDOW_SEC,
    )


@app.get("/metrics")
def metrics():
    with _lock:
        lats = list(_metrics_state["latencies_ms"])
        avg_lat = float(np.mean(lats)) if lats else 0.0
        total_w = int(_metrics_state["total_windows"])
        flagged_w = int(_metrics_state["flagged_windows"])
        return jsonify(
            requests_total=int(_metrics_state["requests_total"]),
            frame_requests=int(_metrics_state["frame_requests"]),
            video_requests=int(_metrics_state["video_requests"]),
            errors_total=int(_metrics_state["errors_total"]),
            total_windows=total_w,
            flagged_windows=flagged_w,
            flag_rate=round(flagged_w / total_w, 4) if total_w else 0.0,
            avg_latency_ms=round(avg_lat, 2),
            avg_fps=round(1000.0 / avg_lat, 2) if avg_lat > 0 else 0.0,
            active_backend=_metrics_state["active_backend"],
            drift=_drift_summary(),
        )


@app.post("/analyze_frame")
def analyze_frame():
    bgr, backend = _decode_frame_request()
    if bgr is None:
        with _lock:
            _metrics_state["errors_total"] += 1
        return jsonify(error="Missing or unreadable frame image."), 400

    try:
        pipe = get_pipeline(backend)
        result = pipe.predict_frame(bgr)
        result["backend"] = backend
        with _lock:
            _metrics_state["requests_total"] += 1
            _metrics_state["frame_requests"] += 1
            _metrics_state["total_windows"] += 1
            if result["flagged"]:
                _metrics_state["flagged_windows"] += 1
            _metrics_state["latencies_ms"].append(float(result["latency_ms"]))
            _metrics_state["recent_yaws"].append(float(result.get("yaw_deg", 0.0)))
            _metrics_state["recent_pitches"].append(float(result.get("pitch_deg", 0.0)))
        return jsonify(result)
    except Exception as exc:
        with _lock:
            _metrics_state["errors_total"] += 1
        return jsonify(error=str(exc)), 500


@app.post("/analyze_video")
def analyze_video():
    if "video" not in request.files or not request.files["video"].filename:
        with _lock:
            _metrics_state["errors_total"] += 1
        return jsonify(error="No video file uploaded."), 400

    backend = request.form.get("backend", "mediapipe").lower().strip()
    window_sec = float(request.form.get("window_sec", DEFAULT_WINDOW_SEC))
    stride_sec = float(request.form.get("stride_sec", DEFAULT_STRIDE_SEC))
    sample_fps = 1.0 if backend == "champion" else 2.0

    uploaded = request.files["video"]
    suffix = Path(uploaded.filename).suffix or ".mp4"
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            uploaded.save(tmp.name)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return jsonify(error="Could not open uploaded video."), 400

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = frame_count / fps if frame_count > 0 else 0.0
        if duration_sec > MAX_VIDEO_SECONDS + 1.0:
            cap.release()
            return jsonify(
                error=f"Video is {duration_sec:.1f}s long. Maximum allowed duration is {int(MAX_VIDEO_SECONDS)}s."
            ), 400

        step = max(1, int(round(fps / sample_fps)))
        pipe = get_pipeline(backend)
        sampled_feats: list[dict[str, float]] = []
        sampled_times: list[float] = []
        sampled_boxes: list[tuple[float, float, float, float] | None] = []
        sampled_frames: list[np.ndarray] = []

        t_start = time.perf_counter()
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                t_sec = idx / fps
                if t_sec > MAX_VIDEO_SECONDS + 0.5:
                    break
                feats, box = pipe.extractor.extract_bgr(frame)
                sampled_feats.append(feats)
                sampled_times.append(t_sec)
                sampled_boxes.append(box)
                if len(sampled_frames) < 40:
                    sampled_frames.append(frame)
            idx += 1
        cap.release()

        if not sampled_feats:
            return jsonify(error="No readable frames found in video."), 400

        actual_duration = max(duration_sec, sampled_times[-1] + (1.0 / sample_fps))
        windows: list[dict[str, Any]] = []
        start_t = 0.0
        while start_t < actual_duration:
            end_t = min(actual_duration, start_t + window_sec)
            idxs = [i for i, t in enumerate(sampled_times) if start_t <= t < end_t]
            if not idxs:
                idxs = [len(sampled_feats) - 1]
            pred = pipe.predict_window([sampled_feats[i] for i in idxs])
            windows.append(
                {
                    "start_sec": round(start_t, 2),
                    "end_sec": round(end_t, 2),
                    **pred,
                }
            )
            if end_t >= actual_duration:
                break
            start_t += stride_sec

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        avg_frame_ms = elapsed_ms / max(len(sampled_feats), 1)
        flagged_count = sum(1 for w in windows if w["flagged"])

        # Pick highest-probability window's middle frame for the annotated preview.
        best_win = max(windows, key=lambda w: w["probability"])
        mid_t = 0.5 * (best_win["start_sec"] + best_win["end_sec"])
        best_i = min(range(len(sampled_times)), key=lambda i: abs(sampled_times[i] - mid_t))
        preview_b64 = ""
        if best_i < len(sampled_frames):
            box = sampled_boxes[best_i]
            preview_b64 = _draw_box_b64(
                sampled_frames[best_i],
                list(box) if box is not None else None,
                best_win["label"],
                best_win["probability"],
            )

        with _lock:
            _metrics_state["requests_total"] += 1
            _metrics_state["video_requests"] += 1
            _metrics_state["total_windows"] += len(windows)
            _metrics_state["flagged_windows"] += flagged_count
            _metrics_state["latencies_ms"].append(avg_frame_ms)
            for f in sampled_feats:
                _metrics_state["recent_yaws"].append(float(f.get("yaw_deg", 0.0)))
                _metrics_state["recent_pitches"].append(float(f.get("pitch_deg", 0.0)))

        return jsonify(
            backend=backend,
            duration_sec=round(actual_duration, 2),
            sampled_frames=len(sampled_feats),
            window_sec=window_sec,
            total_windows=len(windows),
            flagged_windows=flagged_count,
            flag_rate=round(flagged_count / max(len(windows), 1), 4),
            total_elapsed_ms=round(elapsed_ms, 1),
            avg_frame_latency_ms=round(avg_frame_ms, 2),
            windows=windows,
            preview_image=preview_b64,
        )
    except Exception as exc:
        with _lock:
            _metrics_state["errors_total"] += 1
        return jsonify(error=str(exc)), 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False, threaded=True)
