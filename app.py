"""FireGuard: Sistem Deteksi Api dan Asap Menggunakan YOLOv8 (Streamlit)."""
import importlib.util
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
from utils.video_utils import VideoError, probe_video, process_video

st.set_page_config(page_title="FireGuard", layout="wide")

# ------------------------------------------------------------------ Gaya
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Oswald:wght@400;500;600&family=Open+Sans:wght@400;600&display=swap');
:root {--bg:#141212; --panel:#1d1919; --line:#3a2c2c; --red:#8E0F1C; --amber:#F2A100;
  --text:#EDEDED; --muted:#A39B9B; --ink:#241100; --shadow:0 10px 28px rgba(0,0,0,.35);}
html, body, [class*="css"], [data-testid="stAppViewContainer"] {font-family:'Open Sans', Arial, sans-serif;}
.stApp, [data-testid="stAppViewContainer"] {background:var(--bg);}
[data-testid="stHeader"] {background:transparent;}
.stApp, .stApp p, .stApp li, .stApp label, [data-testid="stMarkdownContainer"],
[data-testid="stWidgetLabel"] {color:var(--text);}
[data-testid="stCaptionContainer"] {color:var(--muted);}
.block-container {padding-top:1rem; max-width:1100px; animation:fgIn .5s ease both;}
@keyframes fgIn {from {opacity:0; transform:translateY(8px);} to {opacity:1; transform:none;}}
[data-testid="stSidebar"] {background:#0f0d0d; border-right:1px solid var(--line);}
h1, h2, h3 {font-family:'Oswald', 'Arial Narrow', sans-serif; text-transform:uppercase; letter-spacing:.02em; font-weight:500;}

/* Kepala situs */
.fg-top {display:flex; align-items:center; flex-wrap:wrap; gap:.7rem; padding:.5rem 0 .9rem 0;}
.fg-logo {font-family:'Oswald',sans-serif; font-size:1.9rem; font-weight:600; text-transform:uppercase; color:#fff; letter-spacing:.02em;}
.fg-logo b {color:var(--amber); font-weight:600;}
.fg-tag {margin-left:auto; font-family:'Oswald',sans-serif; text-transform:uppercase; font-size:.78rem; color:var(--muted);
  letter-spacing:.08em; border:1px solid var(--line); padding:.3rem .9rem; border-radius:999px;}

/* Bilah navigasi pill */
[data-testid="stRadio"] div[role="radiogroup"] {display:inline-flex; gap:.25rem; flex-wrap:wrap; background:var(--red);
  padding:.35rem; border-radius:999px; box-shadow:var(--shadow);}
[data-testid="stRadio"] label {padding:.55rem 1.3rem; margin:0; cursor:pointer; border-radius:999px; background:transparent;
  transition:all .25s ease;}
[data-testid="stRadio"] label > span:first-child,
[data-testid="stRadio"] label > div:first-child:not(:has(p)) {display:none !important;}
[data-testid="stRadio"] label p {font-family:'Oswald',sans-serif; text-transform:uppercase; font-size:.95rem;
  letter-spacing:.04em; color:#fff; font-weight:400;}
[data-testid="stRadio"] label:hover {background:rgba(0,0,0,.22);}
[data-testid="stRadio"] label:has(input:checked) {background:#161313; box-shadow:0 4px 12px rgba(0,0,0,.35);}
[data-testid="stRadio"] label:has(input:checked) p {color:var(--amber);}

/* Hero */
.fg-hero {position:relative; padding:clamp(2rem,4vw,3.4rem) clamp(1.4rem,4vw,2.4rem); min-height:270px;
  margin-top:1.1rem; border:1px solid var(--line); border-radius:32px; overflow:hidden; box-shadow:var(--shadow);
  background:
   radial-gradient(ellipse at 0% 110%, rgba(255,130,0,.55) 0%, rgba(170,35,10,.35) 28%, transparent 60%),
   radial-gradient(ellipse at 100% -10%, rgba(142,15,28,.55) 0%, transparent 55%),
   linear-gradient(180deg,#1d1616 0%,#0e0c0c 100%);}
.fg-hero .h {font-family:'Oswald',sans-serif; font-size:clamp(2rem,5vw,2.9rem); line-height:1.08; text-transform:uppercase;
  color:#fff; font-weight:600; max-width:640px;}
.fg-hero .s {font-family:'Oswald',sans-serif; font-size:1.25rem; text-transform:uppercase; color:var(--amber);
  margin-top:.6rem; letter-spacing:.05em;}
.fg-hero .d {color:#d3cbcb; max-width:580px; margin-top:1rem; font-size:.97rem; line-height:1.65;}

/* Panel */
.fg-red {background:var(--red); padding:1.3rem 1.2rem 1.1rem; border-radius:26px; box-shadow:var(--shadow);}
.fg-red .t {font-family:'Oswald',sans-serif; font-size:1.4rem; text-transform:uppercase; color:#fff; margin-bottom:.4rem;}
.fg-item {border-bottom:1px solid rgba(255,255,255,.2); padding:.8rem 0;}
.fg-item:last-of-type {border-bottom:none;}
.fg-tab {display:inline-block; background:var(--amber); color:var(--ink); font-family:'Oswald',sans-serif;
  font-size:.82rem; padding:.18rem .8rem; text-transform:uppercase; letter-spacing:.04em; border-radius:999px;}
.fg-item .tx {color:#fff; font-size:.85rem; line-height:1.5; margin-top:.45rem;}
.fg-red .ft {color:rgba(255,255,255,.75); font-size:.75rem; margin-top:.4rem; line-height:1.4;}
.fg-card {background:var(--panel); border:1px solid var(--line); margin-bottom:1rem; border-radius:24px; overflow:hidden;
  transition:transform .25s ease, box-shadow .25s ease;}
.fg-card:hover {transform:translateY(-3px); box-shadow:var(--shadow);}
.fg-card .hd {font-family:'Oswald',sans-serif; text-transform:uppercase; padding:.7rem 1.1rem; color:#fff;
  background:var(--red); font-size:1rem; letter-spacing:.03em;}
.fg-card .hd.amber {background:var(--amber); color:var(--ink);}
.fg-card .bd {padding:1rem 1.1rem; color:#d6cfcf; font-size:.88rem; line-height:1.65;}
.fg-wide {background:linear-gradient(180deg,#2c2626,#1c1818); border:1px solid var(--line); padding:.7rem 1.1rem;
  border-radius:22px 22px 0 0; font-family:'Oswald',sans-serif; text-transform:uppercase; color:#fff; font-size:1.05rem; letter-spacing:.03em;}
.fg-widebd {background:var(--panel); border:1px solid var(--line); border-top:none; border-radius:0 0 22px 22px;
  padding:1rem 1.1rem; color:#d6cfcf; font-size:.9rem; line-height:1.7;}
.fg-steps {display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:1rem; margin:.9rem 0 1.2rem;}
.fg-step {background:var(--panel); border:1px solid var(--line); border-top:3px solid var(--amber); border-radius:22px;
  padding:1rem 1.1rem; transition:transform .25s ease, box-shadow .25s ease;}
.fg-step:hover {transform:translateY(-3px); box-shadow:var(--shadow);}
.fg-step .n {font-family:'Oswald',sans-serif; color:var(--amber); font-size:1.5rem; line-height:1;}
.fg-step .k {font-family:'Oswald',sans-serif; text-transform:uppercase; color:#fff; margin:.3rem 0 .15rem;}
.fg-step .v {color:var(--muted); font-size:.82rem; line-height:1.5;}
.fg-sec {font-family:'Oswald',sans-serif; text-transform:uppercase; font-size:1.15rem; color:#fff; margin:1.5rem 0 .4rem;}
.fg-foot {border-top:1px solid var(--line); margin-top:2.2rem; padding:1.2rem .5rem .4rem; text-align:center;
  font-family:'Oswald',sans-serif; text-transform:uppercase; font-size:.78rem; color:#b9b1b1; letter-spacing:.05em; line-height:1.8;}
.fg-foot span {color:var(--amber);}

/* Header halaman */
.fg-page {margin:1.4rem 0 1rem;}
.fg-page .ph {font-family:'Oswald',sans-serif; text-transform:uppercase; font-size:clamp(1.5rem,3.5vw,1.8rem); color:#fff; font-weight:500;}
.fg-page .ph::after {content:""; display:block; width:56px; height:4px; border-radius:99px; background:var(--amber); margin-top:.35rem;}
.fg-page .pd {color:var(--muted); margin-top:.6rem; font-size:.93rem;}

/* Label hasil */
.fg-label {display:inline-block; background:#3a3333; color:#ddd; font-family:'Oswald',sans-serif; text-transform:uppercase;
  font-size:.8rem; letter-spacing:.04em; padding:.2rem .85rem; margin-bottom:.5rem; border-radius:999px;}
.fg-label.on {background:var(--amber); color:var(--ink);}

/* Status */
.fg-status {display:flex; align-items:center; gap:.7rem; border:1px solid var(--line); padding:.9rem 1.3rem; border-radius:20px;
  margin:1rem 0; font-family:'Oswald',sans-serif; text-transform:uppercase; font-size:1.05rem; letter-spacing:.03em; color:#fff;}
.fg-dot {width:.75rem; height:.75rem; border-radius:50%; flex:none;}
.fg-danger {background:#4d0c13; border-color:#b3122a;} .fg-danger .fg-dot {background:#ff3b30;}
.fg-warn {background:#3a2e10; border-color:var(--amber);} .fg-warn .fg-dot {background:var(--amber);}
.fg-ok {background:#1f1c1c; border-color:#4a4040;} .fg-ok .fg-dot {background:#7a7070;}
.fg-note {background:var(--panel); border:1px solid var(--line); border-left:3px solid var(--amber);
  padding:.9rem 1.1rem; border-radius:18px; color:#d0c8c8; font-size:.88rem; line-height:1.6;}

/* Komponen Streamlit */
[data-testid="stMetric"] {background:var(--panel); border:1px solid var(--line); border-top:3px solid var(--amber);
  border-radius:20px; padding:.9rem 1.1rem;}
[data-testid="stMetricValue"] {font-family:'Oswald',sans-serif; font-weight:500; color:#fff;}
[data-testid="stMetricLabel"] {color:var(--muted);}
.stButton > button, .stDownloadButton > button {border-radius:999px; border:none; background:var(--amber); color:var(--ink);
  font-family:'Oswald',sans-serif; text-transform:uppercase; letter-spacing:.04em; padding:.6rem 1.5rem;
  transition:all .25s ease;}
.stButton > button:hover, .stDownloadButton > button:hover {background:#ffb81c; color:var(--ink); transform:translateY(-2px);
  box-shadow:0 8px 18px rgba(242,161,0,.3);}
.stButton > button[kind="primary"] {background:var(--red); color:#fff;}
.stButton > button[kind="primary"]:hover {background:#a8132a; color:#fff; box-shadow:0 8px 18px rgba(142,15,28,.45);}
.stButton button p, .stDownloadButton button p {color:inherit !important; font-family:inherit; text-transform:inherit;}
[data-testid="stFileUploaderDropzone"] {background:var(--panel); border:2px dashed #6a4545; border-radius:26px; padding:1.8rem;
  transition:all .25s ease;}
[data-testid="stFileUploaderDropzone"]:hover {border-color:var(--amber);}
[data-testid="stFileUploaderDropzone"] button {background:var(--amber) !important; border:none !important;
  border-radius:999px !important; color:var(--ink) !important;}
[data-testid="stFileUploaderDropzone"] button * {color:var(--ink) !important;}
[data-testid="stFileUploaderDropzoneInstructions"] * {color:var(--muted) !important;}
[data-testid="stExpander"] {background:var(--panel); border:1px solid var(--line); border-radius:20px;}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {border-radius:24px;}
[data-testid="stImage"] img, video {border-radius:18px;}
[data-testid="stAlert"] {border-radius:18px;}
</style>
""", unsafe_allow_html=True)

PAGES = ["Beranda", "Upload Gambar", "Upload Video"]
LIVE_OK = bool(importlib.util.find_spec("streamlit_webrtc") and importlib.util.find_spec("av"))
if LIVE_OK:
    PAGES.append("Kamera Langsung")


def html(s: str):
    """Render HTML tanpa indentasi/baris kosong agar tidak dibaca sebagai blok kode markdown."""
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


def page_head(title: str, desc: str):
    html(f'<div class="fg-page"><div class="ph">{title}</div><div class="pd">{desc}</div></div>')


html("""
<div class="fg-top">
<svg width="36" height="36" viewBox="0 0 24 24" aria-hidden="true"><path fill="#F2A100" d="M12 2c1 4 5 6 5 11a5 5 0 0 1-10 0c0-2 1-3 2-4 0 2 1 3 2 3 0-4-1-6 1-10z"/></svg>
<div class="fg-logo">Fire<b>Guard</b></div>
<div class="fg-tag">Deteksi api dan asap &middot; YOLOv8 &middot; D-Fire</div>
</div>
""")
page = st.radio("Menu", PAGES, horizontal=True, label_visibility="collapsed")


# ------------------------------------------------------------------ Model
@st.cache_resource(show_spinner=False)
def get_model(weights: str, mtime: float):
    return load_model(weights)


@st.cache_resource
def get_live_state():
    from utils.live_camera import LiveState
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
    st.header("Pengaturan deteksi")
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
    html(f'<div class="fg-status fg-{level}"><span class="fg-dot"></span>Status: {status}</div>')

    c1, c2, c3, c4 = st.columns(4)
    unit = "deteksi" if video else "objek"
    c1.metric(f"Total {unit} api", s.fire_total)
    c2.metric(f"Total {unit} asap", s.smoke_total)
    c3.metric("Confidence api (maks / rata-rata)", f"{fmt(s.fire_conf_max)} / {fmt(s.fire_conf_mean)}")
    c4.metric("Confidence asap (maks / rata-rata)", f"{fmt(s.smoke_conf_max)} / {fmt(s.smoke_conf_mean)}")

    html('<div class="fg-sec">Ringkasan hasil</div>')
    if video:
        lines = [f"- Frame yang diproses: **{s.frames}**",
                 f"- Frame yang mengandung api: **{s.frames_with_fire}**, asap: **{s.frames_with_smoke}**",
                 f"- Deteksi api terbanyak dalam satu frame: **{s.max_fire_in_frame}**, asap: **{s.max_smoke_in_frame}**"]
    else:
        lines = [f"- Api terdeteksi: **{s.fire_total}** objek, asap terdeteksi: **{s.smoke_total}** objek"]
    st.markdown("\n".join(lines))
    if video:
        html('<div class="fg-note">Catatan: jumlah deteksi pada video adalah <b>jumlah kemunculan objek '
             'pada frame yang diproses</b>, bukan jumlah api unik di seluruh video. Satu api yang sama '
             'dan terlihat selama 100 frame akan dihitung 100 kali.</div>')
    if s.fire_total == 0 and s.smoke_total == 0:
        st.info("Tidak ada objek api atau asap yang terdeteksi pada ambang confidence saat ini. "
                "Ini tidak menjamin tidak ada api: api kecil (misalnya api korek), jauh, atau tertutup bisa terlewat. "
                "Coba turunkan ambang confidence atau dekatkan kamera.")


def footer():
    html("""
<div class="fg-foot">
<span>FireGuard</span> &nbsp;|&nbsp; Proyek computer vision: YOLOv8 + dataset D-Fire<br>
Bukan pengganti sistem peringatan dini atau alarm kebakaran resmi
</div>
""")


# ------------------------------------------------------------------ Beranda
if page == "Beranda":
    html("""
<div class="fg-hero">
<div class="h">Deteksi api dan asap lebih awal</div>
<div class="s">Untuk membantu pemantauan karhutla</div>
<div class="d">FireGuard menandai api dan asap pada gambar, video, atau kamera langsung memakai YOLOv8
yang dilatih dengan dataset D-Fire. Kebakaran hutan dan lahan di Kalimantan dan Papua menjadi konteks proyek ini.</div>
</div>
""")
    st.write("")
    left, right = st.columns([1, 2.4])
    with left:
        html("""
<div class="fg-red">
<div class="t">Karhutla dalam angka</div>
<div class="fg-item"><span class="fg-tab">2023</span><div class="tx">Luas karhutla nasional tercatat sekitar 1,16 juta hektare (SiPongi).</div></div>
<div class="fg-item"><span class="fg-tab">2024</span><div class="tx">Sekitar 376,8 ribu hektare (SiPongi).</div></div>
<div class="fg-item"><span class="fg-tab">2025</span><div class="tx">Sekitar 359,6 ribu hektare (SiPongi).</div></div>
<div class="fg-item"><span class="fg-tab">Jan - Jul 2026</span><div class="tx">Sekitar 202 ribu hektare, naik 69% dibanding periode yang sama pada 2025 (SiPongi).</div></div>
<div class="ft">Sumber lengkap ada di bagian bawah halaman. Angka dapat berubah.</div>
</div>
""")
    with right:
        c1, c2 = st.columns(2)
        with c1:
            html("""
<div class="fg-card"><div class="hd">Kenapa Papua dan Kalimantan?</div>
<div class="bd">Dalam 25 tahun terakhir, kebakaran terkonsentrasi di sedikit provinsi. Data MapBiomas Fire menempatkan
Kalimantan Tengah (lebih dari 1,75 juta ha), Kalimantan Barat (944.645 ha), dan Papua Selatan (726.043 ha)
di antara provinsi dengan area terbakar terluas.<br><br>
Pada Januari - Agustus 2026, Pantau Gambut mencatat sekitar 243 ribu ha lahan gambut terbakar, terbanyak di
Kalimantan Barat (73.207 ha), Kalimantan Tengah (61.101 ha), dan Papua Selatan (48.060 ha).</div></div>
""")
        with c2:
            html("""
<div class="fg-card"><div class="hd amber">Dampak pada 2026</div>
<div class="bd">Greenpeace Indonesia mencatat sekitar 41,1 juta orang terdampak kabut asap pada Agustus hingga awal Oktober 2026.<br><br>
Pada awal November 2026, kebakaran parah dilaporkan di Taman Nasional Wasur, Merauke, Papua Selatan.
Luas terbakar di taman nasional ini tercatat 8.708 ha, tertinggi di antara taman nasional pada tahun ini.</div></div>
""")
        html("""
<div class="fg-wide">Peran FireGuard</div>
<div class="fg-widebd">FireGuard bekerja pada gambar dan video dari lapangan, misalnya foto atau rekaman dari warga,
petugas, atau drone. Pemantauan wilayah luas tetap memakai titik panas satelit seperti SiPongi, jadi FireGuard
paling tepat dipandang sebagai alat bantu verifikasi visual, bukan pengganti.<br><br>
Model dilatih dengan D-Fire yang tidak dirancang khusus untuk kebakaran gambut atau kabut asap. Kinerjanya pada
kondisi karhutla di Kalimantan dan Papua belum diuji, sehingga hasilnya bisa berbeda.</div>
""")

    html('<div class="fg-sec">Cara memakai</div>')
    html("""
<div class="fg-steps">
<div class="fg-step"><div class="n">1</div><div class="k">Pilih menu</div><div class="v">Gambar, video, atau kamera langsung di bilah merah di atas.</div></div>
<div class="fg-step"><div class="n">2</div><div class="k">Unggah file</div><div class="v">JPG/PNG untuk gambar, MP4/MOV untuk video HP.</div></div>
<div class="fg-step"><div class="n">3</div><div class="k">Lihat hasil</div><div class="v">Kotak deteksi, label, confidence, dan ringkasan.</div></div>
<div class="fg-step"><div class="n">4</div><div class="k">Atur sensitivitas</div><div class="v">Ubah ambang confidence di sidebar kiri.</div></div>
</div>
<div class="fg-note"><b>Keterbatasan.</b> Model tidak dijamin mendeteksi semua api, terutama api kecil seperti
api korek, api yang jauh, atau pencahayaan buruk. Model juga bisa salah mendeteksi (lampu, matahari terbenam, kabut).
Video diproses setelah diunggah (bukan real-time).</div>
""")
    with st.expander("Sumber data karhutla"):
        st.markdown(
            "- **SiPongi (Kementerian Kehutanan):** luas karhutla 2023 sampai 2025 (dimuat Metro TV News) dan "
            "Januari sampai Juli 2026 (dimuat Jawa Pos, mengutip Greenpeace dan Koalisi Indonesia Tanpa Polusi).\n"
            "- **MapBiomas Fire Indonesia:** data 25 tahun, dimuat Katadata (16 Desember 2025).\n"
            "- **Pantau Gambut** dan **Greenpeace Indonesia:** dimuat Mongabay Indonesia (9 November 2026).\n\n"
            "Angka antar lembaga bisa berbeda karena metode dan cakupannya berbeda. Data diambil per "
            "27 November 2026 dan dapat berubah.")
    footer()

# ------------------------------------------------------------------ Gambar
elif page == "Upload Gambar":
    page_head("Upload Gambar", "Unggah satu gambar, lalu lihat hasil deteksi api dan asapnya.")
    if need_model():
        up = st.file_uploader("Seret gambar ke sini atau klik untuk memilih (JPG, JPEG, PNG)",
                              type=["jpg", "jpeg", "png"])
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
            with st.container(border=True):
                a, b = st.columns(2)
                a.markdown('<span class="fg-label">Gambar asli</span>', unsafe_allow_html=True)
                a.image(pil, use_container_width=True)
                b.markdown('<span class="fg-label on">Hasil deteksi</span>', unsafe_allow_html=True)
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
    footer()

# ------------------------------------------------------------------ Video
elif page == "Upload Video":
    page_head("Upload Video", "Rekam video dengan HP lalu unggah di sini. Video diproses setelah diunggah, "
                              "frame demi frame (bukan real-time).")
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
                with st.container(border=True):
                    a, b = st.columns(2)
                    a.markdown('<span class="fg-label">Video asli</span>', unsafe_allow_html=True)
                    a.video(r["orig"])
                    b.markdown('<span class="fg-label on">Video hasil deteksi</span>', unsafe_allow_html=True)
                    b.video(r["bytes"], format="video/mp4")
                st.caption(f"Total frame video: {r['frames_read']}. Frame diproses: {r['stats'].frames} "
                           f"(setiap {r['stride']} frame). Waktu pemrosesan: {r['seconds']:.1f} detik.")
                m1, m2 = st.columns(2)
                m1.metric("Total frame dibaca", r["frames_read"])
                m2.metric("Total frame diproses", r["stats"].frames)
                render_summary(r["stats"], video=True)
                st.download_button("Unduh video hasil deteksi", r["bytes"], "fireguard_hasil.mp4", "video/mp4")
    footer()

# ------------------------------------------------------------------ Kamera langsung
elif page == "Kamera Langsung":
    page_head("Kamera Langsung", "Tekan START, izinkan akses kamera, dan deteksi berjalan langsung. "
                                 "Kecepatan (FPS) bergantung pada server dan koneksi.")
    if need_model():
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
        from utils.live_camera import make_callback

        state = get_live_state()
        state.model = model
        state.conf, state.iou = conf_thr, iou_thr
        cam_col, side_col = st.columns([3, 2])
        with side_col:
            state.imgsz = st.selectbox("Ukuran input model (lebih kecil = lebih cepat)", [320, 416, 480, 640], index=2)
            html('<div class="fg-note"><b>Catatan:</b> browser hanya mengizinkan kamera di alamat '
                 '<b>HTTPS</b> atau <b>localhost</b>. Lewat IP (http://192.168...) kamera akan diblokir. '
                 'Lihat README bagian "Kamera HP" (ngrok / Cloudflare Tunnel / deploy).</div>')
        with cam_col:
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
                html(f'<div class="fg-status fg-{level}"><span class="fg-dot"></span>Frame terakhir: {status}</div>')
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
    footer()