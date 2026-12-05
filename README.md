# 🔥 FireGuard: Sistem Deteksi Api dan Asap Menggunakan YOLOv8

**Kelompok 10 (KLP10)**

FireGuard adalah aplikasi *computer vision* untuk mendeteksi **api (fire)** dan **asap (smoke)** pada gambar, video unggahan, dan kamera langsung dari browser HP. Model yang dipakai adalah **YOLOv8s** (Ultralytics) yang di-*fine-tune* dengan dataset **D-Fire**. Antarmukanya dibuat dengan **Streamlit** dan pemrosesan gambar dengan **OpenCV**.

🌐 **Demo online:** _isi dengan alamat Streamlit, contoh `https://namaapp.streamlit.app`_

> **Keterbatasan penting.** Model tidak dijamin mendeteksi semua api, terutama api kecil (misalnya api korek), api yang jauh, atau kondisi gelap dan silau. Model juga bisa salah mendeteksi (lampu, matahari terbenam, kabut). Proyek ini untuk pembelajaran, **bukan** pengganti alarm kebakaran.

---

## Daftar isi

1. [Latar belakang](#1-latar-belakang)
2. [Fitur](#2-fitur)
3. [Dataset](#3-dataset)
4. [Model dan hasil evaluasi](#4-model-dan-hasil-evaluasi)
5. [Struktur folder](#5-struktur-folder)
6. [Instalasi](#6-instalasi)
7. [Melatih model di Google Colab](#7-melatih-model-di-google-colab)
8. [Menjalankan aplikasi](#8-menjalankan-aplikasi)
9. [Deploy ke Streamlit Community Cloud](#9-deploy-ke-streamlit-community-cloud)
10. [Kamera HP](#10-kamera-hp-kamera-langsung)
11. [Pemecahan masalah](#11-pemecahan-masalah)
12. [Lisensi dan catatan](#12-lisensi-dan-catatan)

---

## 1. Latar belakang

Kebakaran sering baru diketahui setelah api membesar, sementara pemantauan manual tidak bisa dilakukan selama 24 jam. Asap biasanya muncul lebih dulu daripada api. FireGuard mendeteksi keduanya secara otomatis dari gambar dan video sehingga tanda kebakaran bisa dikenali lebih awal.

## 2. Fitur

- **Upload Gambar** (JPG, JPEG, PNG): gambar asli dan hasil ditampilkan berdampingan, lengkap dengan kotak, label, confidence, jumlah api dan asap, serta status deteksi.
- **Upload Video** (MP4, MOV dari HP): diproses frame demi frame dengan OpenCV dan YOLOv8. Ada pengaturan *proses setiap N frame* dan lebar maksimum (rasio aspek tetap). Video hasil disimpan dengan codec H.264 agar bisa diputar di browser dan diunduh.
- **Kamera Langsung**: tombol START/STOP, memakai kamera belakang HP jika tersedia, menampilkan jumlah api dan asap pada frame serta FPS pemrosesan.

**Catatan jumlah deteksi pada video:** angka adalah jumlah *kemunculan objek pada frame yang diproses*, bukan jumlah api unik di seluruh video. Satu api yang tampak di 100 frame dihitung 100 kali. Pemrosesan video dilakukan setelah diunggah, jadi **bukan real-time**.

## 3. Dataset

Dataset: **D-Fire**, sekitar 21 ribu gambar berlabel api dan asap (format YOLO), termasuk gambar tanpa objek sebagai contoh negatif.

| Sumber | Keterangan |
|---|---|
| GitHub resmi | `gaia-solutions-on-demand/DFireDataset` |
| Kaggle (dipakai di notebook) | `sayedgamal99/smoke-fire-detection-yolo` |

Dataset tidak dilabel manual oleh tim. Label sudah disediakan oleh D-Fire, lalu diverifikasi secara visual di notebook dan dihitung jumlah objek per kelasnya. Jika dataset tidak punya split `val`, notebook membuatnya dari 15% data `train` (seed 42).

Format label: tiap gambar punya file `.txt` berisi baris `kelas x_center y_center lebar tinggi` (nilai 0 sampai 1).

```
dfire/
  train/images  train/labels
  val/images    val/labels
  test/images   test/labels
```

```yaml
path: /content/datasets/dfire
train: train/images
val: val/images
test: test/images
nc: 2
names:
  0: smoke
  1: fire
```

**Urutan `names` harus cocok dengan nomor kelas di file label.** Pada D-Fire, 0 = smoke dan 1 = fire. Notebook punya sel visualisasi untuk memastikannya. Aplikasi membaca nama kelas langsung dari model, jadi tidak ada urutan yang ditulis manual di aplikasi.

## 4. Model dan hasil evaluasi

**Algoritma:** YOLOv8s, detektor objek satu tahap yang cepat dan menghasilkan lokasi, kelas, dan confidence dalam satu kali proses. Dipilih karena cocok untuk video dan kamera langsung, mudah di-*fine-tune* dari bobot pretrained COCO (transfer learning), dan ukurannya ringan (sekitar 22 MB).

| Parameter training | Nilai |
|---|---|
| Model awal | `yolov8s.pt` (pretrained COCO) |
| Epoch | 20 |
| Ukuran input | 640 × 640 |
| Batch | 16 |
| Optimizer | AdamW |
| Patience (early stopping) | 15 |
| Seed | 42 |

Hasil evaluasi pada **validation set**:

| Metrik | Nilai |
|---|---|
| Precision | 0,736 |
| Recall | 0,687 |
| mAP50 | 0,745 |
| mAP50-95 | 0,432 |

Artinya, sekitar 74% deteksi yang dihasilkan model benar (precision), dan sekitar 69% api atau asap yang sebenarnya ada berhasil ditemukan (recall). Sisanya masih terlewat.

**Alur deteksi pada satu gambar:** gambar diunggah, diluruskan orientasinya dan diubah formatnya, disesuaikan ke 640×640, dilewatkan ke YOLOv8s, difilter dengan ambang confidence (default 0,35), digabung dengan NMS (IoU default 0,45), lalu kotak, label, jumlah, dan status ditampilkan.

**Kelebihan:** cepat, mendeteksi api dan asap sekaligus, mudah dipakai lewat web dan HP, serta hemat data dan waktu training berkat transfer learning.

**Kekurangan:** api kecil, jauh, atau di kondisi gelap sulit terdeteksi. Bisa salah mendeteksi benda yang mirip api. Kualitas model bergantung pada kualitas label D-Fire. Pemrosesan video tidak real-time, dan kamera langsung tergantung spesifikasi komputer dan jaringan.

## 5. Struktur folder

```
fireguard/
├── app.py                     # Aplikasi Streamlit (halaman utama, gambar, video, kamera langsung)
├── requirements.txt           # Daftar library Python
├── packages.txt               # Paket sistem (untuk deploy Linux / Streamlit Cloud)
├── data.yaml                  # Contoh data.yaml (di Colab dibuat otomatis)
├── .streamlit/config.toml     # Tema warna (merah gelap, oranye, putih, abu-abu)
├── models/
│   └── best.pt                # Model hasil training
├── notebooks/
│   └── FireGuard_Training_YOLOv8.ipynb   # Notebook training Google Colab
├── utils/
│   ├── detector.py            # Inferensi, gambar kotak, statistik
│   ├── video_utils.py         # Pemrosesan video frame demi frame + konversi H.264
│   └── live_camera.py         # Callback streamlit-webrtc untuk kamera langsung
└── sample_media/              # (opsional) contoh gambar/video uji
```

## 6. Instalasi

Butuh **Python 3.10 sampai 3.12**.

```bash
cd fireguard
python -m venv .venv

# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Instalasi pertama cukup lama karena mengunduh PyTorch.

## 7. Melatih model di Google Colab

1. Buka `notebooks/FireGuard_Training_YOLOv8.ipynb` di [Google Colab](https://colab.research.google.com) (*File > Upload notebook*).
2. Pilih GPU: *Runtime > Change runtime type > T4 GPU*.
3. Siapkan dataset (pilih **salah satu**):
   - **Kaggle** (disarankan): dataset `sayedgamal99/smoke-fire-detection-yolo`. Buat token API di Kaggle (*Settings > API > Create New Token*), lalu unggah `kaggle.json` saat diminta notebook.
   - **Google Drive**: unduh D-Fire dari GitHub resmi, unggah zip ke Drive, lalu isi `ZIP_PATH` di notebook.
4. Jalankan semua sel secara berurutan. Notebook akan mendeteksi struktur dataset, membuat split `val` jika belum ada, menampilkan jumlah objek per kelas, memverifikasi label secara visual, membuat `data.yaml`, melatih, mengevaluasi di validation dan test set, lalu menyimpan `best.pt`.
5. Sel terakhir mengunduh `best.pt`. Salinannya juga ada di Google Drive: `MyDrive/FireGuard/runs/fireguard_yolov8/weights/best.pt`.
6. Salin `best.pt` ke `models/best.pt`. Status model tampil di sidebar aplikasi.

**Belum punya model?** Aplikasi menampilkan pesan "Model belum tersedia". Centang **Aktifkan mode demo** di sidebar untuk memakai `yolov8n.pt` (pretrained COCO, diunduh otomatis, butuh internet). Model ini tidak punya kelas api atau asap, jadi hasilnya selalu 0. Mode demo hanya untuk menguji bahwa alur upload, pemrosesan, dan tampilan berjalan.

## 8. Menjalankan aplikasi

```bash
streamlit run app.py
```

Buka `http://localhost:8501`.

## 9. Deploy ke Streamlit Community Cloud

1. Pastikan `models/best.pt` ikut ter-upload ke GitHub. Baris `models/*.pt` **tidak boleh** ada di `.gitignore`. Ukuran `best.pt` sekitar 22 MB, jadi tidak perlu Git LFS.
2. Pastikan repositori memuat `app.py`, `requirements.txt`, `packages.txt`, folder `utils`, dan `.streamlit/config.toml`.
3. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub.
4. Klik **Create app**, pilih repositori `Fireguard_KLP10`, branch `main`, dan isi **Main file path** dengan `app.py`.
5. Pilih Python 3.12 (atau 3.11) di *Advanced settings*, lalu klik **Deploy**.
6. Tunggu proses build. Setelah selesai, aplikasi bisa dibuka lewat alamat `https://....streamlit.app`, termasuk dari HP.

Server gratis hanya memakai CPU, jadi video panjang akan lambat. Aplikasi juga bisa "tidur" jika lama tidak dibuka, sehingga sebaiknya dibuka beberapa menit sebelum demo.

## 10. Kamera HP (Kamera Langsung)

Kamera ada di HP, bukan di server, jadi aplikasi memakai `streamlit-webrtc` (bukan `cv2.VideoCapture(0)`).

**a. HTTPS wajib.** Browser HP hanya membolehkan kamera di alamat HTTPS (atau localhost). Jika membuka `http://192.168.x.x:8501` dari HP, kamera akan diblokir.

| Cara | Langkah |
|---|---|
| **Deploy** | Streamlit Community Cloud atau Hugging Face Spaces (sudah HTTPS). |
| **Cloudflare Tunnel** (gratis) | Pasang `cloudflared`, lalu `cloudflared tunnel --url http://localhost:8501`. Buka alamat `https://....trycloudflare.com` di HP. |
| **ngrok** | `ngrok http 8501`, lalu buka alamat `https://...ngrok-free.app` di HP. |

**b. Jaringan.** WebRTC memakai server STUN Google. Pada sebagian jaringan seluler atau kantor, koneksi bisa gagal tanpa server **TURN**. Jika video tidak muncul, coba Wi-Fi yang sama atau tambahkan server TURN pada `rtc_configuration` di `app.py`.

**c. Kecepatan.** Frame diproses di komputer atau server yang menjalankan aplikasi. Tanpa GPU, FPS bisa rendah. Pilih ukuran input model lebih kecil (320 atau 416) agar lebih lancar.

**d. Kamera belakang.** Aplikasi meminta `facingMode: environment`. Jika yang terbuka kamera depan, ganti lewat pilihan perangkat di komponen kamera.

## 11. Pemecahan masalah

| Masalah | Solusi |
|---|---|
| "Model belum tersedia" | Pastikan `models/best.pt` ada, namanya persis `best.pt`, dan ikut ter-upload ke GitHub. |
| Kamera tidak muncul di HP | Pakai HTTPS (bagian 10a) dan izinkan akses kamera di browser. |
| Video hasil tidak bisa diputar | Pastikan `imageio-ffmpeg` terpasang (ada di requirements). Video tetap bisa diunduh. |
| Video MOV asli tidak tampil di pemutar | Beberapa browser tidak memutar MOV. Hasil deteksi tetap dibuat sebagai MP4. |
| Proses video lambat | Naikkan "Proses setiap N frame", turunkan lebar maksimum, atau pakai GPU. |
| `ImportError: libGL.so.1` (Linux) | `sudo apt install libgl1`. Di Streamlit Cloud sudah ditangani oleh `packages.txt`. |
| Api kecil tidak terdeteksi | Wajar, karena D-Fire didominasi api dan asap berukuran lebih besar. Dekatkan kamera atau turunkan ambang confidence (risiko salah deteksi naik). |

## 12. Lisensi dan catatan

Ultralytics YOLOv8 berlisensi AGPL-3.0. Periksa lisensi dataset dan perangkat lunak sebelum dipakai di luar keperluan tugas. Jika memakai D-Fire dalam laporan, rujuk repositori resminya (`gaia-solutions-on-demand/DFireDataset`) dan sitasi penulisnya.
