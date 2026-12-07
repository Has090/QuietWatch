"""QuietWatch Flask backend: 3-model Champion pipeline, 2-page UI, annotated video, and CSV report."""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, redirect, render_template, request, send_file, url_for

from app.champion_pipeline import (
    DEFAULT_CHAMPION_HEAD,
    DEFAULT_L2CS_ONNX,
    DEFAULT_REPNET_ONNX,
    DEFAULT_YOLO_ONNX,
    PersonTracker,
    draw_annotated_frame,
)

MAX_VIDEO_SECONDS = 20.0
WINDOW_SECONDS = 5
MAX_STORED_JOBS = 5

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024  # 60 MB upload cap

_lock = threading.Lock()
_pipeline: Any = None
_webcam_tracker = PersonTracker(window_len=WINDOW_SECONDS)
_jobs: dict[str, dict[str, Any]] = {}
_job_status: dict[str, dict[str, Any]] = {}
_job_order: deque[str] = deque()
_job_root = Path(tempfile.gettempdir()) / "quietwatch_jobs"
_job_root.mkdir(parents=True, exist_ok=True)

_metrics_state: dict[str, Any] = {
    "requests_total": 0,
    "frame_requests": 0,
    "video_requests": 0,
    "errors_total": 0,
    "total_events": 0,
    "flagged_events": 0,
    "latencies_ms": deque(maxlen=200),
    "recent_yaws": deque(maxlen=200),
    "recent_pitches": deque(maxlen=200),
}


def _champion_ready() -> bool:
    return all(
        p.exists()
        for p in (DEFAULT_YOLO_ONNX, DEFAULT_REPNET_ONNX, DEFAULT_L2CS_ONNX, DEFAULT_CHAMPION_HEAD)
    )


def get_pipeline():
    """Lazily load and cache the 3-model ONNX Champion pipeline."""
    global _pipeline
    with _lock:
        if _pipeline is None:
            from app.champion_pipeline import ChampionPipeline

            _pipeline = ChampionPipeline(
                DEFAULT_YOLO_ONNX,
                DEFAULT_REPNET_ONNX,
                DEFAULT_L2CS_ONNX,
                DEFAULT_CHAMPION_HEAD,
            )
        return _pipeline


def _transcode_h264(raw_mp4: Path, out_mp4: Path) -> Path:
    """Transcode OpenCV mp4v output to browser-playable H.264 MP4 when ffmpeg is available."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        shutil.move(str(raw_mp4), str(out_mp4))
        return out_mp4
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(raw_mp4),
        "-vcodec",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if res.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 0:
        raw_mp4.unlink(missing_ok=True)
        return out_mp4
    shutil.move(str(raw_mp4), str(out_mp4))
    return out_mp4


def _clear_all_jobs() -> None:
    """Remove all previously stored reports and rendered output videos."""
    global _webcam_tracker
    with _lock:
        for old in _jobs.values():
            if old.get("video_path"):
                Path(old["video_path"]).unlink(missing_ok=True)
        _jobs.clear()
        _job_order.clear()
        _job_status.clear()
        _webcam_tracker = PersonTracker(window_len=WINDOW_SECONDS)


def _store_job(job_id: str, payload: dict[str, Any]) -> None:
    with _lock:
        _jobs[job_id] = payload
        _job_order.append(job_id)
        while len(_job_order) > MAX_STORED_JOBS:
            old_id = _job_order.popleft()
            old = _jobs.pop(old_id, None)
            if old and old.get("video_path"):
                Path(old["video_path"]).unlink(missing_ok=True)


def _set_job_status(job_id: str, **fields: Any) -> None:
    with _lock:
        cur = _job_status.get(job_id, {})
        cur.update(fields)
        _job_status[job_id] = cur


def _decode_frame_request() -> np.ndarray | None:
    if "frame" in request.files:
        raw = request.files["frame"].read()
    elif request.is_json:
        payload = request.get_json(silent=True) or {}
        b64 = str(payload.get("image", ""))
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        raw = base64.b64decode(b64) if b64 else b""
    else:
        return None
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _drift_summary() -> dict[str, Any]:
    stats_path = Path("models/champion_baseline_stats.json")
    if not stats_path.exists() or len(_metrics_state["recent_yaws"]) < 5:
        return {"status": "ok", "samples": len(_metrics_state["recent_yaws"])}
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


def _summarize_persons(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build per-person flagging counts, flagged duration, and peak head angles."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        grouped.setdefault(ev["person_id"], []).append(ev)

    summary: list[dict[str, Any]] = []
    for pid in sorted(grouped.keys(), key=lambda s: int(s.split("-")[1]) if "-" in s else 0):
        rows = sorted(grouped[pid], key=lambda r: r["second"])
        flagged_secs = sum(1 for r in rows if r["flagged"])
        tracked_secs = len(rows)
        # Count distinct red-flag episodes (transitions from normal/start into flagged).
        episodes = 0
        prev_flag = False
        for r in rows:
            if r["flagged"] and not prev_flag:
                episodes += 1
            prev_flag = bool(r["flagged"])

        summary.append(
            {
                "person_id": pid,
                "status": "Flagged for review" if flagged_secs > 0 else "Normal",
                "flagged": flagged_secs > 0,
                "times_flagged": episodes,
                "flagged_duration_sec": flagged_secs,
                "tracked_duration_sec": tracked_secs,
                "flag_rate_pct": round(100.0 * flagged_secs / max(tracked_secs, 1), 1),
                "max_abs_yaw": round(max(abs(float(r["yaw_deg"])) for r in rows), 1),
                "max_abs_pitch": round(max(abs(float(r["pitch_deg"])) for r in rows), 1),
                "avg_prob": round(float(np.mean([float(r["probability"]) for r in rows])), 3),
            }
        )
    return summary


def _latest_job_id() -> str | None:
    with _lock:
        return _job_order[-1] if _job_order else None


def _filter_ghost_events(events: list[dict[str, Any]], sampled_seconds: int) -> list[dict[str, Any]]:
    """Drop 1-second stray ghost tracks on clips >= 4s when persistent tracks exist."""
    if sampled_seconds < 4 or not events:
        return events
    counts: dict[str, int] = {}
    for ev in events:
        counts[ev["person_id"]] = counts.get(ev["person_id"], 0) + 1
    persistent = {pid for pid, c in counts.items() if c >= 2}
    if not persistent:
        return events
    return [ev for ev in events if ev["person_id"] in persistent]


@app.get("/")
def index():
    return render_template(
        "index.html",
        ready=_champion_ready(),
        max_video_sec=int(MAX_VIDEO_SECONDS),
        latest_job_id=_latest_job_id(),
        active_page="capture",
    )


@app.get("/session")
def latest_session():
    jid = _latest_job_id()
    if jid:
        return redirect(url_for("results_page", job_id=jid))
    return render_template("results.html", job=None, latest_job_id=None, active_page="overview")


@app.get("/results/<job_id>")
def results_page(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        abort(404)
    return render_template("results.html", job=job, latest_job_id=job_id, active_page="overview")


@app.get("/timeline")
def latest_timeline():
    jid = _latest_job_id()
    if jid:
        return redirect(url_for("timeline_page", job_id=jid))
    return render_template("timeline.html", job=None, latest_job_id=None, active_page="timeline")


@app.get("/timeline/<job_id>")
def timeline_page(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        abort(404)
    return render_template("timeline.html", job=job, latest_job_id=job_id, active_page="timeline")


@app.get("/video/<job_id>")
def serve_video(job_id: str):
    job = _jobs.get(job_id)
    if job is None or not job.get("video_path"):
        abort(404)
    vpath = Path(job["video_path"])
    if not vpath.exists():
        abort(404)
    as_dl = request.args.get("download") == "1"
    return send_file(
        vpath,
        mimetype="video/mp4",
        as_attachment=as_dl,
        download_name=f"quietwatch_{job_id}.mp4",
    )


@app.get("/report/<job_id>.csv")
def download_csv(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        abort(404)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "section",
            "person_id",
            "second",
            "status",
            "times_flagged",
            "flagged_duration_sec",
            "tracked_duration_sec",
            "flag_rate_pct",
            "probability",
            "yaw_deg",
            "pitch_deg",
            "roll_deg",
            "gaze_yaw_deg",
            "gaze_pitch_deg",
            "movement",
        ]
    )
    for p in job["person_summary"]:
        writer.writerow(
            [
                "PERSON_SUMMARY",
                p["person_id"],
                "",
                p["status"],
                p["times_flagged"],
                p["flagged_duration_sec"],
                p["tracked_duration_sec"],
                p["flag_rate_pct"],
                p["avg_prob"],
                p["max_abs_yaw"],
                p["max_abs_pitch"],
                "",
                "",
                "",
                "",
            ]
        )
    for ev in job["events"]:
        writer.writerow(
            [
                "SECOND_EVENT",
                ev["person_id"],
                ev["second"],
                ev["label"].upper(),
                "",
                "",
                "",
                "",
                ev["probability"],
                ev["yaw_deg"],
                ev["pitch_deg"],
                ev["roll_deg"],
                ev["gaze_yaw_deg"],
                ev["gaze_pitch_deg"],
                ev["movement"],
            ]
        )

    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=quietwatch_report_{job_id}.csv"},
    )


@app.get("/health")
def health():
    return jsonify(
        status="ok",
        app="QuietWatch",
        pipeline="YOLOv8n-face + 6DRepNet360 + L2CS-Net (ONNX)",
        ready=_champion_ready(),
        max_video_sec=MAX_VIDEO_SECONDS,
        window_sec=WINDOW_SECONDS,
    )


@app.get("/metrics")
def metrics():
    with _lock:
        lats = list(_metrics_state["latencies_ms"])
        avg_lat = float(np.mean(lats)) if lats else 0.0
        total_e = int(_metrics_state["total_events"])
        flagged_e = int(_metrics_state["flagged_events"])
        return jsonify(
            requests_total=int(_metrics_state["requests_total"]),
            frame_requests=int(_metrics_state["frame_requests"]),
            video_requests=int(_metrics_state["video_requests"]),
            errors_total=int(_metrics_state["errors_total"]),
            total_events=total_e,
            flagged_events=flagged_e,
            flag_rate=round(flagged_e / total_e, 4) if total_e else 0.0,
            avg_latency_ms=round(avg_lat, 2),
            avg_fps=round(1000.0 / avg_lat, 2) if avg_lat > 0 else 0.0,
            pipeline="champion_3model_onnx",
            drift=_drift_summary(),
        )


@app.get("/metrics/prometheus")
def metrics_prometheus():
    """Expose live service latency, error rate, flag rate, and drift in Prometheus text format."""
    with _lock:
        lats = list(_metrics_state["latencies_ms"])
        avg_lat = float(np.mean(lats)) if lats else 0.0
        total_e = int(_metrics_state["total_events"])
        flagged_e = int(_metrics_state["flagged_events"])
        flag_rate = round(flagged_e / total_e, 4) if total_e else 0.0
        drift = _drift_summary()
        yaw_z = float(drift.get("yaw_zscore", 0.0))
        drift_warn = 1 if drift.get("status") == "drift_warning" else 0
        lines = [
            "# HELP quietwatch_requests_total Total inference requests handled.",
            "# TYPE quietwatch_requests_total counter",
            f"quietwatch_requests_total {int(_metrics_state['requests_total'])}",
            "# HELP quietwatch_frame_requests_total Total live webcam frame requests.",
            "# TYPE quietwatch_frame_requests_total counter",
            f"quietwatch_frame_requests_total {int(_metrics_state['frame_requests'])}",
            "# HELP quietwatch_video_requests_total Total video analysis requests.",
            "# TYPE quietwatch_video_requests_total counter",
            f"quietwatch_video_requests_total {int(_metrics_state['video_requests'])}",
            "# HELP quietwatch_errors_total Total inference errors.",
            "# TYPE quietwatch_errors_total counter",
            f"quietwatch_errors_total {int(_metrics_state['errors_total'])}",
            "# HELP quietwatch_flag_rate Fraction of person-second events flagged.",
            "# TYPE quietwatch_flag_rate gauge",
            f"quietwatch_flag_rate {flag_rate}",
            "# HELP quietwatch_avg_latency_ms Rolling average inference latency in milliseconds.",
            "# TYPE quietwatch_avg_latency_ms gauge",
            f"quietwatch_avg_latency_ms {round(avg_lat, 2)}",
            "# HELP quietwatch_drift_yaw_zscore Incoming head-yaw mean z-score vs normal baseline.",
            "# TYPE quietwatch_drift_yaw_zscore gauge",
            f"quietwatch_drift_yaw_zscore {yaw_z}",
            "# HELP quietwatch_drift_warning 1 when yaw z-score exceeds drift threshold (2.5), else 0.",
            "# TYPE quietwatch_drift_warning gauge",
            f"quietwatch_drift_warning {drift_warn}",
            "",
        ]
    return Response("\n".join(lines), mimetype="text/plain; version=0.0.4; charset=utf-8")


@app.post("/analyze_frame")
def analyze_frame():
    bgr = _decode_frame_request()
    if bgr is None:
        with _lock:
            _metrics_state["errors_total"] += 1
        return jsonify(error="Missing or unreadable frame image."), 400

    try:
        pipe = get_pipeline()
        result = pipe.predict_frame(bgr, tracker=_webcam_tracker)
        with _lock:
            _metrics_state["requests_total"] += 1
            _metrics_state["frame_requests"] += 1
            _metrics_state["total_events"] += max(len(result["persons"]), 1)
            _metrics_state["flagged_events"] += sum(1 for p in result["persons"] if p["flagged"])
            _metrics_state["latencies_ms"].append(float(result["latency_ms"]))
            for p in result["persons"]:
                _metrics_state["recent_yaws"].append(float(p["yaw_deg"]))
                _metrics_state["recent_pitches"].append(float(p["pitch_deg"]))
        return jsonify(result)
    except Exception as exc:
        with _lock:
            _metrics_state["errors_total"] += 1
        return jsonify(error=str(exc)), 500


@app.post("/reset_session")
def reset_session():
    """Clear previous reports, rendered videos, and webcam tracker state."""
    _clear_all_jobs()
    return jsonify(status="cleared")


@app.get("/status/<job_id>")
def job_status(job_id: str):
    with _lock:
        st = _job_status.get(job_id)
    if st is None:
        return jsonify(error="Job not found."), 404
    return jsonify(st)


def _probe_duration_sec(video_path: Path) -> float:
    """Fallback duration probe via ffprobe for WebM recordings without frame count headers."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 0.0
    res = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return max(0.0, float(res.stdout.strip()))
    except (ValueError, AttributeError):
        return 0.0


def _run_video_job(
    job_id: str,
    tmp_in: Path,
    filename: str,
    duration_hint: float = 0.0,
    mirror: bool = False,
) -> dict[str, Any]:
    """Process first 20s of a video, update live progress, render annotated MP4, and store results."""
    raw_out = _job_root / f"{job_id}_raw.mp4"
    final_out = _job_root / f"{job_id}.mp4"
    try:
        _set_job_status(job_id, status="processing", progress=5, stage="Reading video metadata...")
        cap = cv2.VideoCapture(str(tmp_in))
        if not cap.isOpened():
            raise ValueError("Could not open uploaded video.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1.0 or fps > 120.0:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = frame_count / fps if frame_count > 0 else 0.0
        if duration_sec <= 0.0:
            duration_sec = duration_hint if duration_hint > 0.0 else _probe_duration_sec(tmp_in)

        trimmed = duration_sec > MAX_VIDEO_SECONDS + 0.25
        effective_dur = min(duration_sec, MAX_VIDEO_SECONDS) if duration_sec > 0.0 else MAX_VIDEO_SECONDS
        est_secs = max(1, int(round(effective_dur)))

        _set_job_status(
            job_id,
            progress=10,
            stage=(
                f"Loading models (clip trimmed to first {int(MAX_VIDEO_SECONDS)}s)..."
                if trimmed
                else "Loading 3-model ONNX pipeline..."
            ),
        )
        pipe = get_pipeline()
        tracker = PersonTracker(window_len=WINDOW_SECONDS)
        writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

        t_start = time.perf_counter()
        events: list[dict[str, Any]] = []
        active_dets: list[dict[str, Any]] = []
        last_sec = -1
        frame_idx = 0
        sampled_seconds = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_sec = frame_idx / fps
            if t_sec >= MAX_VIDEO_SECONDS:
                trimmed = True
                break
            if mirror:
                frame = cv2.flip(frame, 1)

            cur_sec = int(t_sec)
            if cur_sec != last_sec:
                last_sec = cur_sec
                sampled_seconds += 1
                denom = max(est_secs, sampled_seconds)
                pct = min(85, 12 + int(73 * sampled_seconds / denom))
                _set_job_status(
                    job_id,
                    progress=pct,
                    stage=f"Analyzing second {sampled_seconds} of {denom}...",
                )
                pred = pipe.predict_frame(frame, tracker=tracker)
                active_dets = pred["persons"]
                for p in active_dets:
                    events.append(
                        {
                            "second": cur_sec,
                            "person_id": p["person_id"],
                            "label": p["label"],
                            "flagged": bool(p["flagged"]),
                            "probability": p["probability"],
                            "yaw_deg": p["yaw_deg"],
                            "pitch_deg": p["pitch_deg"],
                            "roll_deg": p["roll_deg"],
                            "gaze_yaw_deg": p["gaze_yaw_deg"],
                            "gaze_pitch_deg": p["gaze_pitch_deg"],
                            "movement": p["movement"],
                            "top_reason": p.get("top_reason", ""),
                        }
                    )

            annotated = draw_annotated_frame(frame, active_dets, timestamp_sec=t_sec)
            writer.write(annotated)
            frame_idx += 1

        cap.release()
        writer.release()

        if frame_idx == 0:
            raw_out.unlink(missing_ok=True)
            raise ValueError("No readable frames found in video.")

        _set_job_status(job_id, progress=92, stage="Encoding annotated output video...")
        video_out = _transcode_h264(raw_out, final_out)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        actual_duration = round(min(frame_idx / fps, MAX_VIDEO_SECONDS), 2)
        events = _filter_ghost_events(events, sampled_seconds)
        person_summary = _summarize_persons(events)
        flagged_events = sum(1 for e in events if e["flagged"])

        job_data = {
            "job_id": job_id,
            "filename": filename,
            "duration_sec": actual_duration,
            "trimmed": bool(trimmed),
            "sampled_seconds": sampled_seconds,
            "total_frames": frame_idx,
            "fps": round(fps, 1),
            "persons_detected": len(person_summary),
            "persons_flagged": sum(1 for p in person_summary if p["flagged"]),
            "total_events": len(events),
            "flagged_events": flagged_events,
            "elapsed_sec": round(elapsed_ms / 1000.0, 2),
            "avg_sec_latency_ms": round(elapsed_ms / max(sampled_seconds, 1), 1),
            "person_summary": person_summary,
            "events": events,
            "video_path": str(video_out),
            "video_url": f"/video/{job_id}",
            "csv_url": f"/report/{job_id}.csv",
            "results_url": f"/results/{job_id}",
            "timeline_url": f"/timeline/{job_id}",
        }
        _store_job(job_id, job_data)

        with _lock:
            _metrics_state["requests_total"] += 1
            _metrics_state["video_requests"] += 1
            _metrics_state["total_events"] += max(len(events), 1)
            _metrics_state["flagged_events"] += flagged_events
            _metrics_state["latencies_ms"].append(job_data["avg_sec_latency_ms"])
            for ev in events:
                _metrics_state["recent_yaws"].append(float(ev["yaw_deg"]))
                _metrics_state["recent_pitches"].append(float(ev["pitch_deg"]))

        _set_job_status(
            job_id,
            status="completed",
            progress=100,
            stage="Analysis complete! Output is ready in Session Overview.",
            results_url=job_data["results_url"],
            timeline_url=job_data["timeline_url"],
        )
        return job_data
    except Exception as exc:
        with _lock:
            _metrics_state["errors_total"] += 1
        raw_out.unlink(missing_ok=True)
        final_out.unlink(missing_ok=True)
        _set_job_status(job_id, status="error", progress=0, stage="Failed", error=str(exc))
        raise
    finally:
        if tmp_in.exists():
            tmp_in.unlink(missing_ok=True)


@app.post("/analyze_video")
def analyze_video():
    if "video" not in request.files or not request.files["video"].filename:
        with _lock:
            _metrics_state["errors_total"] += 1
        return jsonify(error="No video file uploaded."), 400

    # Clear any existing reports/outputs as soon as a new video is uploaded.
    _clear_all_jobs()

    uploaded = request.files["video"]
    filename = uploaded.filename
    suffix = Path(filename).suffix or ".mp4"
    job_id = uuid.uuid4().hex[:10]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        uploaded.save(tmp.name)
        tmp_in = Path(tmp.name)

    run_async = request.form.get("async", "0") == "1"
    mirror = request.form.get("mirror", "0") == "1"
    try:
        duration_hint = float(request.form.get("duration_sec", "0") or 0.0)
    except ValueError:
        duration_hint = 0.0

    if run_async:
        _set_job_status(job_id, status="processing", progress=2, stage="Upload received, starting analysis...")

        def _worker() -> None:
            try:
                _run_video_job(job_id, tmp_in, filename, duration_hint=duration_hint, mirror=mirror)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()
        return (
            jsonify(
                job_id=job_id,
                status="processing",
                status_url=f"/status/{job_id}",
                results_url=f"/results/{job_id}",
                timeline_url=f"/timeline/{job_id}",
            ),
            202,
        )

    try:
        job_data = _run_video_job(job_id, tmp_in, filename, duration_hint=duration_hint, mirror=mirror)
        resp = {k: v for k, v in job_data.items() if k != "video_path"}
        return jsonify(resp)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception as exc:
        return jsonify(error=str(exc)), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False, threaded=True)
