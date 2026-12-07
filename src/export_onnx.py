"""Export YOLOv8n-face, 6DRepNet360, and L2CS-Net to ONNX and benchmark CPU inference."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torchvision.transforms as T
from l2cs.utils import getArch, prep_input_numpy
from PIL import Image
from safetensors.torch import load_file
from ultralytics import YOLO

from app.sixdrepnet360 import compute_euler_angles_from_rotation_matrices, load_sixdrepnet360

PRETRAINED_DIR = Path("models/pretrained")
ONNX_DIR = Path("models/onnx")
SAMPLE_IMG = Path("data/interim/scenarios/Scenario 10/S1_00000715.jpg")


def export_models() -> tuple[Path, Path, Path]:
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    yolo_onnx = ONNX_DIR / "yolov8n-face.onnx"
    rep_onnx = ONNX_DIR / "sixdrepnet360.onnx"
    l2cs_onnx = ONNX_DIR / "l2cs_gaze360.onnx"

    if not yolo_onnx.exists():
        print("Exporting YOLOv8n-face to ONNX...")
        yolo = YOLO(str(PRETRAINED_DIR / "yolov8n-face.pt"))
        exported = Path(yolo.export(format="onnx", imgsz=640, opset=17, simplify=False))
        shutil.move(str(exported), str(yolo_onnx))

    if not rep_onnx.exists():
        print("Exporting 6DRepNet360 to ONNX...")
        rep = load_sixdrepnet360(PRETRAINED_DIR / "6DRepNet360_Full-Rotation_300W_LP+Panoptic.pth")
        dummy = torch.randn(1, 3, 224, 224)
        torch.onnx.export(
            rep,
            dummy,
            str(rep_onnx),
            input_names=["input"],
            output_names=["rotation_matrix"],
            dynamic_axes={"input": {0: "batch"}, "rotation_matrix": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )

    if not l2cs_onnx.exists():
        print("Exporting L2CS-Net to ONNX...")
        l2cs_m = getArch("ResNet50", 90)
        l2cs_m.load_state_dict(load_file(str(PRETRAINED_DIR / "l2cs_gaze360_resnet50.safetensors")))
        l2cs_m.eval()
        dummy = torch.randn(1, 3, 448, 448)
        torch.onnx.export(
            l2cs_m,
            dummy,
            str(l2cs_onnx),
            input_names=["input"],
            output_names=["gaze_pitch_logits", "gaze_yaw_logits"],
            dynamic_axes={
                "input": {0: "batch"},
                "gaze_pitch_logits": {0: "batch"},
                "gaze_yaw_logits": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )

    for p in (yolo_onnx, rep_onnx, l2cs_onnx):
        print(f"Ready: {p} ({p.stat().st_size / 1e6:.2f} MB)")
    return yolo_onnx, rep_onnx, l2cs_onnx


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def benchmark(yolo_onnx: Path, rep_onnx: Path, l2cs_onnx: Path, runs: int = 5) -> None:
    img = cv2.imread(str(SAMPLE_IMG))
    yolo = YOLO(str(yolo_onnx), task="pose")

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    rep_sess = ort.InferenceSession(str(rep_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    l2_sess = ort.InferenceSession(str(l2cs_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"])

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
    bins = np.arange(90, dtype=np.float32)

    def run_once() -> tuple[float, float, float, list[int], list[float], list[float]]:
        t0 = time.perf_counter()
        r = yolo.predict(img, verbose=False)[0]
        t_yolo = (time.perf_counter() - t0) * 1000.0
        box = r.boxes.xyxy[0].cpu().numpy().astype(int).tolist()
        x1, y1, x2, y2 = box
        crop_bgr = img[y1:y2, x1:x2]
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_rgb = Image.fromarray(crop_rgb)

        x6d = tfm6d(pil_rgb).unsqueeze(0).numpy()
        t1 = time.perf_counter()
        rot = rep_sess.run(None, {"input": x6d})[0]
        t_rep = (time.perf_counter() - t1) * 1000.0
        euler = (compute_euler_angles_from_rotation_matrices(torch.from_numpy(rot))[0] * 180.0 / np.pi).tolist()

        xl2 = tfml2(pil_rgb).unsqueeze(0).numpy()
        t2 = time.perf_counter()
        gp, gy = l2_sess.run(None, {"input": xl2})
        t_l2 = (time.perf_counter() - t2) * 1000.0
        g_pitch = float(np.sum(_softmax(gp) * bins, axis=1)[0] * 4.0 - 180.0)
        g_yaw = float(np.sum(_softmax(gy) * bins, axis=1)[0] * 4.0 - 180.0)
        return t_yolo, t_rep, t_l2, box, [round(v, 2) for v in euler], [round(g_pitch, 2), round(g_yaw, 2)]

    # Warmup
    _, _, _, box, euler, gaze = run_once()
    print(f"ONNX sample check -> box={box}, 6DRepNet360(p,y,r)={euler}, L2CS(p,y)={gaze}")

    ty, tr, tl = [], [], []
    for _ in range(runs):
        a, b, c, *_ = run_once()
        ty.append(a)
        tr.append(b)
        tl.append(c)

    avg_y, avg_r, avg_l = float(np.mean(ty)), float(np.mean(tr)), float(np.mean(tl))
    total = avg_y + avg_r + avg_l
    print(
        f"ONNX CPU avg ({runs} runs): YOLO={avg_y:.1f}ms | 6DRepNet360={avg_r:.1f}ms | "
        f"L2CS={avg_l:.1f}ms | TOTAL={total:.1f}ms ({1000.0/total:.2f} FPS)"
    )


if __name__ == "__main__":
    paths = export_models()
    benchmark(*paths)
