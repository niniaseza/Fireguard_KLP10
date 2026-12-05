"""Fungsi inti deteksi FireGuard: memuat model, inferensi, menggambar kotak, dan statistik."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "best.pt"

# Warna BGR (OpenCV)
COLOR_FIRE = (26, 122, 255)    # oranye
COLOR_SMOKE = (190, 190, 190)  # abu-abu
COLOR_OTHER = (255, 255, 255)  # putih (hanya untuk mode demo COCO)


@dataclass
class Detection:
    kind: str          # "fire" | "smoke" | "other"
    label: str         # nama kelas asli dari model
    conf: float
    box: tuple         # (x1, y1, x2, y2) piksel


def kind_of(name: str) -> str:
    n = str(name).lower()
    if "fire" in n or "flame" in n:
        return "fire"
    if "smoke" in n:
        return "smoke"
    return "other"


def get_device() -> str:
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def load_model(weights):
    """Memuat model YOLOv8 dari file bobot (.pt)."""
    from ultralytics import YOLO
    return YOLO(str(weights))


def detect(model, frame_bgr: np.ndarray, conf: float = 0.35, iou: float = 0.45,
           imgsz: int = 640) -> List[Detection]:
    """Menjalankan YOLOv8 pada satu frame BGR. Hanya mengembalikan hasil asli model."""
    results = model.predict(frame_bgr, conf=conf, iou=iou, imgsz=imgsz,
                            device=get_device(), verbose=False)
    dets: List[Detection] = []
    if not results:
        return dets
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return dets
    names = r.names
    xyxy = r.boxes.xyxy.cpu().numpy()
    confs = r.boxes.conf.cpu().numpy()
    clss = r.boxes.cls.cpu().numpy().astype(int)
    for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
        name = names.get(int(k), str(k)) if isinstance(names, dict) else names[int(k)]
        dets.append(Detection(kind_of(name), str(name), float(c),
                              (int(x1), int(y1), int(x2), int(y2))))
    return dets


def draw_detections(frame_bgr: np.ndarray, dets: List[Detection],
                    overlay_counts: bool = False) -> np.ndarray:
    """Menggambar bounding box + label + confidence pada salinan frame."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    scale = max(0.5, min(w, h) / 800)
    thick = max(2, int(round(2 * scale)))
    for d in dets:
        color = {"fire": COLOR_FIRE, "smoke": COLOR_SMOKE}.get(d.kind, COLOR_OTHER)
        x1, y1, x2, y2 = d.box
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        text = f"{d.label} {d.conf:.2f}"
        fs = 0.6 * scale
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = max(y1, th + base + 2)
        cv2.rectangle(out, (x1, ty - th - base - 2), (x1 + tw + 6, ty), color, -1)
        cv2.putText(out, text, (x1 + 3, ty - base - 1), cv2.FONT_HERSHEY_SIMPLEX,
                    fs, (20, 20, 20), 1, cv2.LINE_AA)
    if overlay_counts:
        nf = sum(d.kind == "fire" for d in dets)
        ns = sum(d.kind == "smoke" for d in dets)
        txt = f"Api: {nf}  |  Asap: {ns}"
        fs = 0.7 * scale
        (tw, th), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        cv2.rectangle(out, (0, 0), (tw + 16, th + base + 14), (20, 16, 40), -1)
        cv2.putText(out, txt, (8, th + 7), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return out


@dataclass
class DetectionStats:
    """Akumulasi statistik hasil deteksi (gambar = 1 frame, video = banyak frame)."""
    frames: int = 0
    fire_total: int = 0
    smoke_total: int = 0
    frames_with_fire: int = 0
    frames_with_smoke: int = 0
    max_fire_in_frame: int = 0
    max_smoke_in_frame: int = 0
    other_total: int = 0
    fire_conf: List[float] = field(default_factory=list)
    smoke_conf: List[float] = field(default_factory=list)

    def update(self, dets: List[Detection]) -> None:
        self.frames += 1
        nf = ns = 0
        for d in dets:
            if d.kind == "fire":
                nf += 1
                self.fire_conf.append(d.conf)
            elif d.kind == "smoke":
                ns += 1
                self.smoke_conf.append(d.conf)
            else:
                self.other_total += 1
        self.fire_total += nf
        self.smoke_total += ns
        self.frames_with_fire += int(nf > 0)
        self.frames_with_smoke += int(ns > 0)
        self.max_fire_in_frame = max(self.max_fire_in_frame, nf)
        self.max_smoke_in_frame = max(self.max_smoke_in_frame, ns)

    @staticmethod
    def _mean(xs):
        return float(sum(xs) / len(xs)) if xs else None

    @property
    def fire_conf_max(self) -> Optional[float]:
        return max(self.fire_conf) if self.fire_conf else None

    @property
    def smoke_conf_max(self) -> Optional[float]:
        return max(self.smoke_conf) if self.smoke_conf else None

    @property
    def fire_conf_mean(self) -> Optional[float]:
        return self._mean(self.fire_conf)

    @property
    def smoke_conf_mean(self) -> Optional[float]:
        return self._mean(self.smoke_conf)


def status_text(fire: int, smoke: int):
    """Mengembalikan (teks status, level) dengan level: danger | warn | ok."""
    if fire > 0 and smoke > 0:
        return "Api dan asap terdeteksi", "danger"
    if fire > 0:
        return "Api terdeteksi", "danger"
    if smoke > 0:
        return "Asap terdeteksi", "warn"
    return "Tidak ada api atau asap yang terdeteksi", "ok"
