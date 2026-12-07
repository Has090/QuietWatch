import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.main import app
from app.pipeline import DEFAULT_HEAD_MODEL, DEFAULT_TASK_MODEL
from src.gate import evaluate_gate


def test_index_and_metrics():
    client = app.test_client()
    r = client.get("/")
    assert r.status_code == 200
    assert b"QuietWatch" in r.data

    m = client.get("/metrics")
    assert m.status_code == 200
    payload = m.get_json()
    for key in ("requests_total", "flag_rate", "avg_latency_ms", "drift"):
        assert key in payload


def test_analyze_endpoints_reject_missing_input():
    client = app.test_client()
    assert client.post("/analyze_frame").status_code == 400
    assert client.post("/analyze_video").status_code == 400


def test_analyze_frame_and_video_with_mediapipe():
    if not (DEFAULT_TASK_MODEL.exists() and DEFAULT_HEAD_MODEL.exists()):
        pytest.skip("MediaPipe model weights not present")

    client = app.test_client()
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", blank)
    assert ok

    rf = client.post(
        "/analyze_frame",
        data={"backend": "mediapipe", "frame": (io.BytesIO(enc.tobytes()), "frame.jpg")},
        content_type="multipart/form-data",
    )
    assert rf.status_code == 200
    fdata = rf.get_json()
    assert fdata["label"] in {"normal", "flagged"}
    assert "latency_ms" in fdata

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        vid_path = Path(tmp.name)
    try:
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
        for _ in range(20):
            writer.write(blank)
        writer.release()

        with vid_path.open("rb") as fh:
            rv = client.post(
                "/analyze_video",
                data={"backend": "mediapipe", "video": (fh, "clip.mp4")},
                content_type="multipart/form-data",
            )
        assert rv.status_code == 200
        vdata = rv.get_json()
        assert vdata["total_windows"] >= 1
        assert len(vdata["windows"]) == vdata["total_windows"]
        assert vdata["preview_image"].startswith("data:image/jpeg;base64,")
    finally:
        vid_path.unlink(missing_ok=True)


def test_evaluation_gate_pass_and_fail():
    gate_cfg = {"min_f1": 0.90, "max_fpr": 0.10, "max_latency_ms": 250}
    ok, reasons = evaluate_gate({"f1": 0.95, "false_positive_rate": 0.05, "latency_ms": 40}, gate_cfg)
    assert ok and reasons == []

    bad, reasons = evaluate_gate({"f1": 0.80, "false_positive_rate": 0.25, "latency_ms": 400}, gate_cfg)
    assert not bad
    assert len(reasons) == 3


def test_eval_videos_true_label_lookup():
    import pandas as pd
    from src.eval_videos import true_label_at

    truth = pd.DataFrame(
        [
            {"video": "c.mp4", "start_sec": 0, "end_sec": 10, "label": "normal"},
            {"video": "c.mp4", "start_sec": 10, "end_sec": 15, "label": "looking_away"},
        ]
    )
    assert true_label_at(truth, 5.0) == "normal"
    assert true_label_at(truth, 12.5) == "flagged"
    assert true_label_at(truth, 18.0) == "normal"
