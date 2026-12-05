"""FireGuard: Sistem Deteksi Api dan Asap Menggunakan YOLOv8 (Streamlit)."""
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from utils.detector import (MODEL_PATH, DetectionStats, detect, draw_detections,
                            load_model, status_text)
from utils.live_camera import LiveState, make_callback
from utils.video_utils import VideoError, probe_video, process_video

st.set_page_config(page_title="FireGuard", page_icon="🔥", layout="wide")

# ------------------------------------------------------------------ Gaya
st.markdown("""
<style>
.block-container {padding-top: 1.5rem; max-width: 1200px;}
.fg-hero {background: linear-gradient(120deg,#5c0f12 0%,#2b0b0d 100%);
  border-left: 6px solid #FF7A1A; border-radius: 10px; padding: 1.4rem 1.6rem; margin-bottom: 1rem;}
.fg-hero h1 {margin:0; color:#fff; font-size:2rem;}
.fg-hero p {margin:.3rem 0 0 0; color:#d9d0d0;}
.fg-status {border-radius:10px; padding:.9rem 1.2rem; font-weight:600; font-size:1.15rem; margin:.6rem 0;}
.fg-danger {background:#7a1d12; border:1px solid #FF7A1A; color:#fff;}
.fg-warn {background:#4a3a20; border:1px solid #c9a24b; color:#fff;}
.fg-ok {background:#262626; border:1px solid #555; color:#e6e6e6;}
.fg-note {background:#241719; border-left:4px solid #888; padding:.7rem 1rem; border-radius:6px;
  color:#cfcfcf; font-size:.92rem;}
[data-testid="stMetricValue"] {color:#FF7A1A;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="fg-hero">
  <h1>🔥 FireGuard</h1>
  <p>Sistem deteksi api dan asap pada gambar dan video menggunakan YOLOv8 dengan dataset D-Fire.</p>
</div>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ Model
@st.cache_resource(show_spinner=False)
def get_model(weights: str, mtime: float):
    return load_model(weights)


@st.cache_resource
def get_live_state() -> LiveState:
    return LiveState()


def resolve_model():
    """Mengembalikan (model, mode, pesan_error). mode: 'terlatih' | 'demo' | None."""
    if MODEL_PATH.exists():
        try:
            return get_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime), "terlatih", None
        except Exception as e:
            return None, None, f"Gagal memuat models/best.pt: {e}"
    if st.session_state.get("demo_mode"):
        try:
            return get_model("yolov8n.pt", 0.0), "demo", None
        except Exception as e:
            return None, None, ("Gagal memuat model demo yolov8n.pt (perlu internet untuk "
                                f"mengunduh pertama kali): {e}")
    return None, None, None


# ------------------------------------------------------------------ Sidebar
with st.sidebar:
    st.header("Pengaturan")
    page = st.radio("Menu", ["Beranda", "Upload Gambar", "Upload Video", "Kamera Langsung"],
                    label_visibility="collapsed")
    st.divider()
    conf_thr = st.slider("Ambang confidence", 0.05, 0.95, 0.35, 0.05,
                         help="Makin rendah makin sensitif (lebih banyak deteksi, lebih banyak salah deteksi).")
    iou_thr = st.slider("Ambang IoU (NMS)", 0.10, 0.90, 0.45, 0.05)
    st.divider()
    if not MODEL_PATH.exists():
        st.checkbox("Aktifkan mode demo (yolov8n.pt)", key="demo_mode",
                    help="Model COCO umum. TIDAK dilatih untuk api/asap.")

model, mode, model_err = resolve_model()

with st.sidebar:
    st.subheader("Status model")
    if mode == "terlatih":
        st.success("models/best.pt dimuat (model hasil training D-Fire).")
    elif mode == "demo":
        st.warning("Mode demo: yolov8n.pt (COCO). Model ini tidak mengenal kelas api/asap.")
    else:
        st.error("Model belum tersedia.")
    st.caption("Hasil bergantung pada model dan kondisi gambar. Tidak ada jaminan semua api terdeteksi.")


def need_model() -> bool:
    """Menampilkan pesan jika model belum ada. True jika model siap."""
    if model is not None:
        if mode == "demo":
            st.warning("**Mode demo aktif.** Model pretrained COCO tidak punya kelas *fire* atau *smoke*, "
                       "jadi jumlah api/asap akan selalu 0. Mode ini hanya untuk menguji alur aplikasi. "
                       "Latih model dengan notebook, lalu letakkan `best.pt` di folder `models/`.")
        return True
    if model_err:
        st.error(model_err)
    else:
        st.error("**Model belum tersedia.** Letakkan file `best.pt` hasil training di folder "
                 "`models/best.pt` (lihat README), atau aktifkan *mode demo* di sidebar untuk uji alur aplikasi.")
    return False


def fmt(x):
    return f"{x:.2f}" if x is not None else "-"


def render_summary(s: DetectionStats, video: bool = False):
    status, level = status_text(s.fire_total, s.smoke_total)
    st.markdown(f'<div class="fg-status fg-{level}">Status: {status}</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    unit = "deteksi" if video else "objek"
    c1.metric(f"Total {unit} api", s.fire_total)
    c2.metric(f"Total {unit} asap", s.smoke_total)
    c3.metric("Confidence api (maks / rata-rata)", f"{fmt(s.fire_conf_max)} / {fmt(s.fire_conf_mean)}")
    c4.metric("Confidence asap (maks / rata-rata)", f"{fmt(s.smoke_conf_max)} / {fmt(s.smoke_conf_mean)}")

    st.markdown("**Ringkasan hasil deteksi**")
    if video:
        lines = [f"- Frame yang diproses: **{s.frames}**",
                 f"- Frame yang mengandung api: **{s.frames_with_fire}**, asap: **{s.frames_with_smoke}**",
                 f"- Deteksi api terbanyak dalam satu frame: **{s.max_fire_in_frame}**, asap: **{s.max_smoke_in_frame}**"]
    else:
        lines = [f"- Api terdeteksi: **{s.fire_total}** objek, asap terdeteksi: **{s.smoke_total}** objek"]
    st.markdown("\n".join(lines))
    if video:
        st.markdown('<div class="fg-note">Catatan: jumlah deteksi pada video adalah <b>jumlah kemunculan objek '
                    'pada frame yang diproses</b>, bukan jumlah api unik di seluruh video. Satu api yang sama '
                    'dan terlihat selama 100 frame akan dihitung 100 kali.</div>', unsafe_allow_html=True)
    if s.fire_total == 0 and s.smoke_total == 0:
        st.info("Tidak ada objek api atau asap yang terdeteksi pada ambang confidence saat ini. "
                "Ini tidak menjamin tidak ada api: api kecil (misalnya api korek), jauh, atau tertutup bisa terlewat. "
                "Coba turunkan ambang confidence atau dekatkan kamera.")


# ------------------------------------------------------------------ Beranda
if page == "Beranda":
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Tentang aplikasi")
        st.write("FireGuard mendeteksi indikasi **api** dan **asap** pada gambar, video unggahan, "
                 "maupun kamera langsung dari browser HP. Model yang dipakai adalah **YOLOv8** (Ultralytics) "
                 "yang dilatih ulang (*fine-tuning*) menggunakan dataset **D-Fire**.")
        st.subheader("Cara memakai")
        st.markdown("1. Pilih menu di sidebar: **Upload Gambar**, **Upload Video**, atau **Kamera Langsung**.\n"
                    "2. Unggah file atau tekan **START** pada kamera.\n"
                    "3. Lihat kotak deteksi, label, confidence, dan ringkasan hasil.\n"
                    "4. Atur *ambang confidence* di sidebar jika perlu.")
    with c2:
        st.subheader("Fitur")
        st.markdown("- Upload gambar (JPG, JPEG, PNG)\n- Upload video HP (MP4, MOV), diproses frame demi frame\n"
                    "- Kamera langsung (kamera belakang HP jika tersedia)\n- Unduh video hasil deteksi")
    st.subheader("Keterbatasan")
    st.markdown('<div class="fg-note">'
                'Model tidak dijamin mendeteksi semua api, terutama api kecil seperti api korek, api yang jauh, '
                'atau pencahayaan buruk. Model juga dapat salah mendeteksi (misalnya lampu, matahari terbenam, atau kabut '
                'terbaca sebagai api/asap). Aplikasi ini adalah proyek pembelajaran dan <b>bukan pengganti alarm kebakaran '
                'atau sistem keselamatan resmi</b>. Video unggahan diproses setelah diunggah (bukan real-time).'
                '</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ Gambar
elif page == "Upload Gambar":
    st.subheader("Upload Gambar")
    if need_model():
        up = st.file_uploader("Pilih gambar (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])
        if up is not None:
            try:
                pil = Image.open(up)
                pil.load()
                pil = ImageOps.exif_transpose(pil).convert("RGB")
            except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
                st.error("File bukan gambar yang valid atau rusak. Silakan unggah gambar JPG, JPEG, atau PNG lain.")
                st.stop()
            bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            with st.spinner("Mendeteksi..."):
                dets = detect(model, bgr, conf=conf_thr, iou=iou_thr, imgsz=640)
            stats = DetectionStats()
            stats.update(dets)
            annotated = draw_detections(bgr, dets)
            a, b = st.columns(2)
            a.markdown("**Gambar asli**")
            a.image(pil, use_container_width=True)
            b.markdown("**Hasil deteksi**")
            b.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            render_summary(stats)
            if dets:
                df = pd.DataFrame([{"Kelas": d.label, "Confidence": round(d.conf, 3),
                                    "Kotak (x1,y1,x2,y2)": str(d.box)} for d in dets])
                with st.expander("Detail setiap deteksi"):
                    st.dataframe(df, use_container_width=True)
            ok, buf = cv2.imencode(".png", annotated)
            if ok:
                st.download_button("Unduh gambar hasil deteksi", buf.tobytes(),
                                   "fireguard_hasil.png", "image/png")

# ------------------------------------------------------------------ Video
elif page == "Upload Video":
    st.subheader("Upload Video dari HP")
    st.write("Rekam video dengan kamera HP (boleh sambil dipegang dan diarahkan ke objek api), lalu unggah di sini. "
             "Video **diproses setelah diunggah**, frame demi frame. Ini bukan deteksi real-time.")
    if need_model():
        with st.expander("Pengaturan pemrosesan", expanded=True):
            c1, c2, c3 = st.columns(3)
            stride = c1.slider("Proses setiap N frame", 1, 10, 3,
                               help="1 = semua frame (paling akurat, paling lambat).")
            width_opt = c2.selectbox("Lebar maksimum video hasil", ["640", "960", "1280", "Asli"], index=1,
                                     help="Rasio aspek tetap dipertahankan.")
            imgsz = c3.selectbox("Ukuran input model (imgsz)", [416, 512, 640], index=2)
        up = st.file_uploader("Pilih video (MP4 atau MOV)", type=["mp4", "mov"])
        if up is not None:
            suffix = Path(up.name).suffix.lower() or ".mp4"
            tmp_dir = Path(tempfile.mkdtemp(prefix="fireguard_"))
            in_path = tmp_dir / f"input{suffix}"
            in_path.write_bytes(up.getbuffer())
            try:
                info = probe_video(in_path)
            except VideoError as e:
                st.error(f"Video tidak valid: {e}")
                st.stop()
            dur = f"{info['duration']:.1f} detik" if info["duration"] else "tidak diketahui"
            st.caption(f"Resolusi {info['width']}x{info['height']}, {info['fps']:.1f} FPS, "
                       f"{info['total_frames'] or '?'} frame, durasi {dur}.")
            if st.button("Mulai deteksi", type="primary"):
                bar = st.progress(0.0, text="Memproses video...")
                out_path = tmp_dir / "hasil.mp4"
                try:
                    res = process_video(model, in_path, out_path, conf_thr, iou_thr, imgsz, stride,
                                        None if width_opt == "Asli" else int(width_opt),
                                        progress_cb=lambda p: bar.progress(p, text=f"Memproses video... {int(p*100)}%"))
                except VideoError as e:
                    bar.empty()
                    st.error(str(e))
                    st.stop()
                except Exception as e:
                    bar.empty()
                    st.error(f"Terjadi kesalahan saat memproses video: {e}")
                    st.stop()
                bar.empty()
                st.session_state["video_result"] = {
                    "bytes": res["path"].read_bytes(), "stats": res["stats"], "info": info,
                    "frames_read": res["frames_read"], "stride": res["stride"], "out_fps": res["out_fps"],
                    "compat": res["browser_compatible"], "seconds": res["seconds"],
                    "orig": in_path.read_bytes(), "name": up.name}
            r = st.session_state.get("video_result")
            if r and r["name"] == up.name:
                if not r["compat"]:
                    st.warning("Konversi H.264 gagal, video hasil memakai codec mp4v yang mungkin tidak bisa "
                               "diputar di browser. Video tetap dapat diunduh dan diputar di pemutar lain.")
                a, b = st.columns(2)
                a.markdown("**Video asli**")
                a.video(r["orig"])
                b.markdown("**Video hasil deteksi**")
                b.video(r["bytes"], format="video/mp4")
                st.caption(f"Total frame video: {r['frames_read']}. Frame diproses: {r['stats'].frames} "
                           f"(setiap {r['stride']} frame). Waktu pemrosesan: {r['seconds']:.1f} detik.")
                m1, m2 = st.columns(2)
                m1.metric("Total frame dibaca", r["frames_read"])
                m2.metric("Total frame diproses", r["stats"].frames)
                render_summary(r["stats"], video=True)
                st.download_button("Unduh video hasil deteksi", r["bytes"], "fireguard_hasil.mp4", "video/mp4")

# ------------------------------------------------------------------ Kamera langsung
elif page == "Kamera Langsung":
    st.subheader("Kamera Langsung")
    st.write("Buka halaman ini dari browser HP, tekan **START**, lalu izinkan akses kamera. "
             "Kamera belakang dipilih otomatis jika tersedia. Frame dikirim ke server aplikasi, "
             "diproses YOLOv8, lalu ditampilkan lagi dengan kotak deteksi. Kecepatan (FPS) bergantung "
             "pada perangkat server dan koneksi, jadi bisa tersendat.")
    st.markdown('<div class="fg-note">Browser hanya mengizinkan kamera pada alamat <b>HTTPS</b> atau '
                '<b>localhost</b>. Jika dibuka dari HP lewat alamat IP (http://192.168...), kamera akan diblokir. '
                'Lihat README bagian "Kamera HP" untuk solusi (ngrok / Cloudflare Tunnel / deploy).</div>',
                unsafe_allow_html=True)
    if need_model():
        from streamlit_webrtc import WebRtcMode, webrtc_streamer

        state = get_live_state()
        state.model = model
        state.conf, state.iou = conf_thr, iou_thr
        state.imgsz = st.selectbox("Ukuran input model (lebih kecil = lebih cepat)", [320, 416, 480, 640], index=2)

        ctx = webrtc_streamer(
            key="fireguard-live",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            media_stream_constraints={
                "video": {"facingMode": {"ideal": "environment"},
                          "width": {"ideal": 640}, "height": {"ideal": 480}},
                "audio": False},
            video_frame_callback=make_callback(state),
            async_processing=True,
            translations={"start": "START", "stop": "STOP", "select_device": "Pilih kamera",
                          "device_ask_permission": "Klik START lalu izinkan akses kamera",
                          "device_not_available": "Kamera tidak tersedia",
                          "device_access_denied": "Akses kamera ditolak"},
        )
        panel = st.empty()

        def draw_panel(snap):
            status, level = status_text(snap["fire"], snap["smoke"])
            with panel.container():
                st.markdown(f'<div class="fg-status fg-{level}">Frame terakhir: {status}</div>',
                            unsafe_allow_html=True)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Api (frame ini)", snap["fire"])
                c2.metric("Asap (frame ini)", snap["smoke"])
                c3.metric("FPS pemrosesan", f"{snap['fps']:.1f}")
                c4.metric("Frame diproses", snap["frames"])
                st.caption(f"Frame yang memuat api: {snap['fire_frames']}, asap: {snap['smoke_frames']}. "
                           f"Confidence tertinggi api: {fmt(snap['max_fire_conf'])}, "
                           f"asap: {fmt(snap['max_smoke_conf'])}.")
                if snap["error"]:
                    st.error(f"Kesalahan saat memproses frame: {snap['error']}")

        if ctx.state.playing:
            if not st.session_state.get("live_was_playing"):
                state.reset()                      # sesi baru: hitungan dimulai dari nol
                st.session_state["live_was_playing"] = True
            while ctx.state.playing:
                draw_panel(state.snapshot())
                time.sleep(0.5)
        else:
            st.session_state["live_was_playing"] = False
            snap = state.snapshot()
            if snap["frames"] > 0:
                st.info("Kamera dihentikan. Berikut ringkasan sesi terakhir.")
                draw_panel(snap)
            else:
                st.info("Kamera belum aktif. Tekan START untuk memulai, dan STOP untuk menghentikan.")
