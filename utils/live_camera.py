"""Kamera langsung (streamlit-webrtc). Kamera berada di perangkat pengguna (HP);
frame dikirim lewat WebRTC ke server Streamlit lalu diproses YOLOv8 di sana."""
from __future__ import annotations

import threading
import time

import av

from .detector import detect, draw_detections


class LiveState:
    """Penampung data bersama antara thread callback video dan UI Streamlit."""

    def __init__(self):
        self.lock = threading.Lock()
        self.model = None
        self.conf = 0.35
        self.iou = 0.45
        self.imgsz = 480
        self.reset()

    def reset(self):
        with self.lock:
            self.fire = 0
            self.smoke = 0
            self.frames = 0
            self.fire_frames = 0
            self.smoke_frames = 0
            self.max_fire_conf = None
            self.max_smoke_conf = None
            self.fps = 0.0
            self.error = None
            self._last = time.time()

    def snapshot(self) -> dict:
        with self.lock:
            return {"fire": self.fire, "smoke": self.smoke, "frames": self.frames,
                    "fire_frames": self.fire_frames, "smoke_frames": self.smoke_frames,
                    "max_fire_conf": self.max_fire_conf, "max_smoke_conf": self.max_smoke_conf,
                    "fps": self.fps, "error": self.error}


def make_callback(state: LiveState):
    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        model = state.model
        if model is None:
            return frame
        try:
            dets = detect(model, img, conf=state.conf, iou=state.iou, imgsz=state.imgsz)
            out = draw_detections(img, dets, overlay_counts=True)
            nf = sum(d.kind == "fire" for d in dets)
            ns = sum(d.kind == "smoke" for d in dets)
            now = time.time()
            with state.lock:
                state.fire, state.smoke = nf, ns          # jumlah pada frame TERAKHIR
                state.frames += 1
                state.fire_frames += int(nf > 0)
                state.smoke_frames += int(ns > 0)
                for d in dets:
                    if d.kind == "fire":
                        state.max_fire_conf = max(state.max_fire_conf or 0, d.conf)
                    elif d.kind == "smoke":
                        state.max_smoke_conf = max(state.max_smoke_conf or 0, d.conf)
                dt = now - state._last
                state._last = now
                if dt > 0:
                    inst = 1.0 / dt
                    state.fps = 0.8 * state.fps + 0.2 * inst if state.fps else inst
                state.error = None
            return av.VideoFrame.from_ndarray(out, format="bgr24")
        except Exception as e:  # jangan hentikan stream jika ada error
            with state.lock:
                state.error = str(e)
            return frame

    return video_frame_callback
