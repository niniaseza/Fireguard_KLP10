"""Pemrosesan video unggahan frame demi frame (offline, BUKAN real-time)."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

import cv2

from .detector import DetectionStats, detect, draw_detections


class VideoError(Exception):
    pass


def probe_video(path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoError("Video tidak dapat dibuka. File mungkin rusak atau formatnya tidak didukung.")
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise VideoError("Tidak ada frame yang dapat dibaca dari video ini.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    h, w = frame.shape[:2]  # ukuran setelah rotasi otomatis (video HP)
    cap.release()
    return {"fps": float(fps), "total_frames": total, "width": w, "height": h,
            "duration": (total / fps) if total > 0 else None}


def _to_h264(src: Path, dst: Path) -> bool:
    """Konversi ke H.264 (yuv420p) agar bisa diputar di browser/Streamlit."""
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [ffmpeg, "-y", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-preset", "veryfast", "-crf", "23", "-movflags", "+faststart", "-an", str(dst)]
        proc = subprocess.run(cmd, capture_output=True, timeout=1800)
        return proc.returncode == 0 and dst.exists() and dst.stat().st_size > 0
    except Exception:
        return False


def process_video(model, in_path, out_path, conf: float, iou: float, imgsz: int,
                  stride: int, max_width: Optional[int],
                  progress_cb: Optional[Callable[[float], None]] = None) -> dict:
    in_path, out_path = Path(in_path), Path(out_path)
    info = probe_video(in_path)
    cap = cv2.VideoCapture(str(in_path))
    stride = max(1, int(stride))
    out_fps = max(1.0, info["fps"] / stride)   # durasi video hasil tetap sama dengan aslinya
    raw_path = out_path.with_name(out_path.stem + "_raw.mp4")

    scale = 1.0
    if max_width and info["width"] > max_width:
        scale = max_width / info["width"]        # rasio aspek dipertahankan
    out_w = max(2, int(round(info["width"] * scale)) // 2 * 2)
    out_h = max(2, int(round(info["height"] * scale)) // 2 * 2)

    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise VideoError("Gagal membuat file video hasil.")

    stats = DetectionStats()
    idx = read = 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        read += 1
        if idx % stride == 0:
            if (frame.shape[1], frame.shape[0]) != (out_w, out_h):
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            dets = detect(model, frame, conf=conf, iou=iou, imgsz=imgsz)
            stats.update(dets)
            writer.write(draw_detections(frame, dets, overlay_counts=True))
        idx += 1
        if progress_cb and info["total_frames"] > 0:
            progress_cb(min(1.0, idx / info["total_frames"]))
    cap.release()
    writer.release()

    if stats.frames == 0:
        raw_path.unlink(missing_ok=True)
        raise VideoError("Tidak ada frame yang berhasil diproses.")

    compatible = _to_h264(raw_path, out_path)
    if compatible:
        raw_path.unlink(missing_ok=True)
    else:
        raw_path.replace(out_path)
    if progress_cb:
        progress_cb(1.0)
    return {"stats": stats, "info": info, "frames_read": read, "stride": stride,
            "out_fps": out_fps, "out_size": (out_w, out_h), "path": out_path,
            "browser_compatible": compatible, "seconds": time.time() - t0}
