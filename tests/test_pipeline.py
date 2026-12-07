import numpy as np
import pytest

from app.champion_pipeline import (
    CHAMPION_FRAME_FEATURE_COLS,
    aggregate_champion_window,
    build_champion_frame_features,
    zero_champion_frame_features,
)
from app.pipeline import (
    DEFAULT_HEAD_MODEL,
    DEFAULT_TASK_MODEL,
    FRAME_FEATURE_COLS,
    MediaPipeExtractor,
    QuietWatchPipeline,
    _zero_frame_features,
    aggregate_window,
)


def test_aggregate_window_single_and_multi():
    f1 = _zero_frame_features()
    f1["face_detected"] = 1.0
    f1["yaw_deg"] = 10.0

    f2 = _zero_frame_features()
    f2["face_detected"] = 0.0
    f2["yaw_deg"] = -10.0

    agg = aggregate_window([f1, f2])
    assert agg["window_n_frames"] == 2.0
    assert agg["face_detected_rate"] == pytest.approx(0.5)
    assert agg["yaw_deg_mean"] == pytest.approx(0.0)
    assert agg["yaw_deg_min"] == pytest.approx(-10.0)
    assert agg["yaw_deg_max"] == pytest.approx(10.0)
    assert agg["yaw_deg_std"] == pytest.approx(10.0)
    assert len(FRAME_FEATURE_COLS) == 29


def test_mediapipe_extractor_blank_frame():
    if not DEFAULT_TASK_MODEL.exists():
        pytest.skip("face_landmarker.task not downloaded")
    extractor = MediaPipeExtractor(DEFAULT_TASK_MODEL)
    try:
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        feats, box = extractor.extract_bgr(blank)
        assert feats["face_detected"] == 0.0
        assert box is None
    finally:
        extractor.close()


def test_pipeline_predict_frame_if_model_present():
    if not (DEFAULT_TASK_MODEL.exists() and DEFAULT_HEAD_MODEL.exists()):
        pytest.skip("Trained head.pkl or face_landmarker.task not present")
    pipe = QuietWatchPipeline(DEFAULT_TASK_MODEL, DEFAULT_HEAD_MODEL)
    try:
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        out = pipe.predict_frame(blank)
        assert out["label"] in {"normal", "flagged"}
        assert 0.0 <= out["probability"] <= 1.0
        assert out["latency_ms"] >= 0.0
    finally:
        pipe.extractor.close()


def test_champion_window_aggregation():
    f1 = build_champion_frame_features(
        box_norm=(0.2, 0.2, 0.6, 0.8),
        conf=0.9,
        pitch_deg=10.0,
        yaw_deg=-20.0,
        roll_deg=5.0,
        gaze_pitch_deg=12.0,
        gaze_yaw_deg=-15.0,
    )
    f2 = zero_champion_frame_features()
    agg = aggregate_champion_window([f1, f2])
    assert len(CHAMPION_FRAME_FEATURE_COLS) == 19
    assert agg["window_n_frames"] == 2.0
    assert agg["face_detected_rate"] == pytest.approx(0.5)
    assert agg["abs_yaw_deg_max"] == pytest.approx(20.0)
    assert agg["head_gaze_yaw_diff_max"] == pytest.approx(5.0)
