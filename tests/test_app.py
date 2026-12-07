import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from app.champion_pipeline import (
    DEFAULT_CHAMPION_HEAD,
    DEFAULT_L2CS_ONNX,
    DEFAULT_REPNET_ONNX,
    DEFAULT_YOLO_ONNX,
    PersonTracker,
)
from app.main import _filter_ghost_events, _summarize_persons, app
from src.eval_videos import true_label_at
from src.gate import evaluate_gate


def test_index_health_and_metrics():
    client = app.test_client()
    r = client.get("/")
    assert r.status_code == 200
    assert b"QuietWatch" in r.data
    assert b"Capture &amp; Analyze" in r.data
    assert b"MediaPipe" not in r.data
    assert b"Group 19" not in r.data
    assert b"Usman Anwer" not in r.data

    assert client.get("/session").status_code in {200, 302}
    assert client.get("/timeline").status_code in {200, 302}

    h = client.get("/health")
    assert h.status_code == 200
    assert h.get_json()["status"] == "ok"

    m = client.get("/metrics")
    assert m.status_code == 200
    payload = m.get_json()
    for key in ("requests_total", "flag_rate", "avg_latency_ms", "drift"):
        assert key in payload

    prom = client.get("/metrics/prometheus")
    assert prom.status_code == 200
    assert b"quietwatch_requests_total" in prom.data
    assert b"quietwatch_drift_yaw_zscore" in prom.data


def test_analyze_endpoints_reject_missing_input():
    client = app.test_client()
    assert client.post("/analyze_frame").status_code == 400
    assert client.post("/analyze_video").status_code == 400
    assert client.get("/results/nonexistent").status_code == 404


def test_person_tracker_and_summary():
    tracker = PersonTracker(window_len=5)
    ids1 = tracker.assign([(0.1, 0.2, 0.3, 0.5), (0.6, 0.2, 0.8, 0.5)])
    # Simulate 1 missed second for ID-1, then reappearance slightly shifted -> must keep ID-1.
    ids_mid = tracker.assign([(0.61, 0.21, 0.81, 0.51)])
    ids2 = tracker.assign([(0.13, 0.22, 0.33, 0.52), (0.59, 0.2, 0.79, 0.5)])
    assert ids1 == ["ID-1", "ID-2"]
    assert ids_mid == ["ID-2"]
    assert ids2 == ["ID-1", "ID-2"]

    # Foreground person (large box, ID-2) leans left over occluded background person (small box, ID-1):
    # scale guard must prevent ID-2 from stealing ID-1.
    t_occ = PersonTracker(window_len=5)
    bg_small = (0.48, 0.45, 0.56, 0.60)  # small face in back row (w=0.08, h=0.15)
    fg_large = (0.68, 0.50, 0.86, 0.80)  # large face in front row (w=0.18, h=0.30)
    assert t_occ.assign([bg_small, fg_large]) == ["ID-1", "ID-2"]
    fg_leaned_over_bg = (0.45, 0.48, 0.63, 0.78)  # front person leans right over back person's spot
    assert t_occ.assign([fg_leaned_over_bg]) == ["ID-2"]

    raw_events = [
        {"second": 0, "person_id": "ID-1", "flagged": False},
        {"second": 1, "person_id": "ID-1", "flagged": True},
        {"second": 2, "person_id": "ID-1", "flagged": True},
        {"second": 2, "person_id": "ID-9", "flagged": False},  # 1-second ghost track
    ]
    cleaned = _filter_ghost_events(raw_events, sampled_seconds=5)
    assert all(e["person_id"] == "ID-1" for e in cleaned)

    events = [
        {"second": 0, "person_id": "ID-1", "flagged": False, "probability": 0.2, "yaw_deg": 2.0, "pitch_deg": 1.0},
        {"second": 1, "person_id": "ID-1", "flagged": True, "probability": 0.9, "yaw_deg": -25.0, "pitch_deg": 5.0},
        {"second": 2, "person_id": "ID-1", "flagged": True, "probability": 0.88, "yaw_deg": -28.0, "pitch_deg": 6.0},
        {"second": 3, "person_id": "ID-1", "flagged": False, "probability": 0.3, "yaw_deg": 0.0, "pitch_deg": 0.0},
        {"second": 4, "person_id": "ID-1", "flagged": True, "probability": 0.85, "yaw_deg": 20.0, "pitch_deg": 12.0},
    ]
    summary = _summarize_persons(events)
    assert len(summary) == 1
    assert summary[0]["person_id"] == "ID-1"
    assert summary[0]["times_flagged"] == 2
    assert summary[0]["flagged_duration_sec"] == 3
    assert summary[0]["tracked_duration_sec"] == 5
    assert summary[0]["max_abs_yaw"] == 28.0


def test_analyze_frame_and_video_end_to_end():
    ready = all(
        p.exists() for p in (DEFAULT_YOLO_ONNX, DEFAULT_REPNET_ONNX, DEFAULT_L2CS_ONNX, DEFAULT_CHAMPION_HEAD)
    )
    if not ready:
        pytest.skip("Champion ONNX models not present")

    client = app.test_client()
    sample_img = Path("data/interim/scenarios/Scenario 10/S1_00000715.jpg")
    frame = cv2.imread(str(sample_img)) if sample_img.exists() else np.zeros((240, 320, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", frame)
    assert ok

    rf = client.post(
        "/analyze_frame",
        data={"frame": (io.BytesIO(enc.tobytes()), "frame.jpg")},
        content_type="multipart/form-data",
    )
    assert rf.status_code == 200
    assert "persons" in rf.get_json()

    h, w = frame.shape[:2]
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        vid_path = Path(tmp.name)
    try:
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
        for _ in range(20):
            writer.write(frame)
        writer.release()

        with vid_path.open("rb") as fh:
            rv = client.post(
                "/analyze_video",
                data={"video": (fh, "clip.mp4")},
                content_type="multipart/form-data",
            )
        assert rv.status_code == 200
        vdata = rv.get_json()
        assert vdata["results_url"].startswith("/results/")
        assert vdata["video_url"].startswith("/video/")
        assert vdata["csv_url"].endswith(".csv")

        page2 = client.get(vdata["results_url"])
        assert page2.status_code == 200
        assert b"Session Overview" in page2.data
        assert b"Service Requests" not in page2.data

        page3 = client.get(vdata["timeline_url"])
        assert page3.status_code == 200
        assert b"Detailed Timeline Log" in page3.data
        assert b"per_second_timeline_report.csv" in page3.data

        vid_resp = client.get(vdata["video_url"])
        assert vid_resp.status_code == 200
        assert len(vid_resp.data) > 1000
        vid_resp.close()

        csv_resp = client.get(vdata["csv_url"])
        assert csv_resp.status_code == 200
        assert b"PERSON_SUMMARY" in csv_resp.data

        # Resetting session must clear old report and output video.
        reset_resp = client.post("/reset_session")
        assert reset_resp.status_code == 200
        assert client.get(vdata["results_url"]).status_code == 404
    finally:
        vid_path.unlink(missing_ok=True)


def test_evaluation_gate_pass_and_fail():
    gate_cfg = {"min_f1": 0.90, "max_fpr": 0.10, "max_latency_ms": 250}
    ok, reasons = evaluate_gate({"f1": 0.95, "false_positive_rate": 0.05, "latency_ms": 40}, gate_cfg)
    assert ok and reasons == []

    bad, reasons = evaluate_gate({"f1": 0.80, "false_positive_rate": 0.25, "latency_ms": 400}, gate_cfg)
    assert not bad
    assert len(reasons) == 3

    # Benchmark regression must be blocked even if absolute min_f1 is met.
    reg, r_reasons = evaluate_gate(
        {"f1": 0.91, "false_positive_rate": 0.09, "latency_ms": 40},
        gate_cfg,
        benchmark={"f1": 0.96, "false_positive_rate": 0.05},
    )
    assert not reg
    assert len(r_reasons) == 2


def test_eval_videos_true_label_lookup():
    truth = pd.DataFrame(
        [
            {"video": "c.mp4", "start_sec": 0, "end_sec": 10, "label": "normal"},
            {"video": "c.mp4", "start_sec": 10, "end_sec": 15, "label": "looking_away"},
        ]
    )
    assert true_label_at(truth, 5.0) == "normal"
    assert true_label_at(truth, 12.5) == "flagged"
    assert true_label_at(truth, 18.0) == "normal"
