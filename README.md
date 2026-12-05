# 🔥 FireGuard: Sistem Deteksi Api dan Asap Menggunakan YOLOv8

FireGuard adalah aplikasi *computer vision* untuk mendeteksi **api (fire)** dan **asap (smoke)** pada gambar, video unggahan, dan kamera langsung dari browser HP. Model: **YOLOv8** (Ultralytics) yang di-*fine-tune* dengan dataset **D-Fire**. Antarmuka: **Streamlit**, pemrosesan: **OpenCV**.

> **Keterbatasan penting.** Model tidak dijamin mendeteksi semua api, terutama api kecil (misalnya api korek), api yang jauh, atau kondisi gelap/silau. Model juga bisa salah mendeteksi (lampu, matahari terbenam, kabut). Proyek ini untuk pembelajaran, **bukan** pengganti alarm kebakaran.

## Struktur folder

```
fireguard/
├── app.py                     # Aplikasi Streamlit (halaman utama, gambar, video, kamera langsung)
├── requirements.txt           # Daftar library Python
├── packages.txt               # Paket sistem (hanya untuk deploy Linux/Streamlit Cloud)
├── data.yaml                  # Contoh data.yaml (di Colab dibuat otomatis)
├── .streamlit/config.toml     # Tema warna (merah gelap, oranye, putih, abu-abu)
├── models/
│   └── best.pt                # <- LETAKKAN MODEL HASIL TRAINING DI SINI
├── notebooks/
│   └── FireGuard_Training_YOLOv8.ipynb   # Notebook training Google Colab
├── utils/
│   ├── detector.py            # Inferensi, gambar kotak, statistik
│   ├── video_utils.py         # Pemrosesan video frame demi frame + konversi H.264
│   └── live_camera.py         # Callback streamlit-webrtc untuk kamera langsung
└── sample_media/              # (opsional) contoh gambar/video uji
```

## 1. Instalasi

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

## 2. Melatih model di Google Colab

1. Buka `notebooks/FireGuard_Training_YOLOv8.ipynb` di [Google Colab](https://colab.research.google.com) (*File > Upload notebook*).
2. Pilih GPU: *Runtime > Change runtime type > T4 GPU*.
3. Siapkan dataset (pilih **salah satu**):
   - **Kaggle** (disarankan): dataset `sayedgamal99/smoke-fire-detection-yolo`. Buat token API di Kaggle (*Settings > API > Create New Token*), lalu unggah `kaggle.json` saat diminta notebook.
   - **Google Drive**: unduh D-Fire dari GitHub resmi (`gaia-solutions-on-demand/DFireDataset`), unggah zip ke Drive, isi `ZIP_PATH` di notebook.
4. Jalankan semua sel berurutan. Notebook akan: mendeteksi struktur dataset, membuat split `val` jika belum ada, menampilkan jumlah objek per kelas, memverifikasi label secara visual, membuat `data.yaml`, melatih, mengevaluasi di validation dan test set, lalu menyimpan `best.pt`.
5. Sel terakhir mengunduh `best.pt` ke komputer Anda (salinan juga ada di Google Drive: `MyDrive/FireGuard/runs/fireguard_yolov8/weights/best.pt`).

### Format dataset dan `data.yaml`

Dataset harus berformat YOLO: tiap gambar punya file `.txt` berisi baris `kelas x_center y_center lebar tinggi` (nilai 0 sampai 1).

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

**Urutan `names` harus cocok dengan nomor kelas di file label.** Pada D-Fire resmi, 0 = smoke dan 1 = fire. Notebook memiliki sel visualisasi untuk memastikannya. (Aplikasi membaca nama kelas langsung dari model, jadi tidak ada urutan yang ditulis manual di aplikasi.)

## 3. Meletakkan model di proyek

Salin `best.pt` hasil unduhan ke:

```
fireguard/models/best.pt
```

Aplikasi otomatis memakai file ini. Status model tampil di sidebar.

**Belum punya model?** Aplikasi akan menampilkan pesan "Model belum tersedia". Anda dapat mencentang **Aktifkan mode demo** di sidebar: aplikasi memakai `yolov8n.pt` (pretrained COCO, diunduh otomatis, butuh internet). Model ini **tidak punya kelas api/asap**, jadi hasil api/asap akan selalu 0. Mode demo hanya untuk menguji bahwa alur upload, pemrosesan, dan tampilan berjalan.

## 4. Menjalankan aplikasi

```bash
streamlit run app.py
```

Buka `http://localhost:8501`.

### Fitur

- **Upload Gambar** (JPG/JPEG/PNG): gambar asli dan hasil berdampingan, kotak + label + confidence, jumlah api dan asap, status deteksi.
- **Upload Video** (MP4/MOV dari HP): diproses frame demi frame dengan OpenCV + YOLOv8. Ada pengaturan *proses setiap N frame* dan lebar maksimum (rasio aspek tetap). Video hasil disimpan dengan codec H.264 agar bisa diputar di browser dan dapat diunduh. Video asli dan hasil ditampilkan berdampingan.
- **Kamera Langsung**: START/STOP, kamera belakang HP jika tersedia, jumlah api dan asap pada frame, FPS pemrosesan.

**Catatan jumlah deteksi pada video:** angka adalah jumlah *kemunculan objek pada frame yang diproses*, bukan jumlah api unik di seluruh video. Satu api yang tampak di 100 frame dihitung 100 kali. Pemrosesan video dilakukan setelah diunggah, jadi **bukan real-time**.

## 5. Kamera HP (Kamera Langsung)

Kamera ada di HP Anda, bukan di server, jadi aplikasi memakai `streamlit-webrtc` (bukan `cv2.VideoCapture(0)`). Syarat penting:

**a. Browser HP hanya membolehkan kamera di alamat HTTPS** (atau localhost). Jika Anda membuka `http://192.168.x.x:8501` dari HP, kamera akan diblokir. Solusi:

| Cara                                        | Perintah / langkah                                                                                                                    |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| **Cloudflare Tunnel** (gratis, mudah) | Pasang `cloudflared`, lalu `cloudflared tunnel --url http://localhost:8501`. Buka alamat `https://....trycloudflare.com` di HP. |
| **ngrok**                             | `ngrok http 8501`, buka alamat `https://...ngrok-free.app` di HP.                                                                 |
| **Deploy**                            | Streamlit Community Cloud atau Hugging Face Spaces (sudah HTTPS). Sertakan `best.pt` (pakai Git LFS jika > 100 MB).                 |

**b. Jaringan.** WebRTC memakai server STUN Google. Pada sebagian jaringan seluler/kantor koneksi bisa gagal tanpa server **TURN**. Jika video tidak muncul, coba Wi-Fi yang sama atau tambahkan server TURN pada `rtc_configuration` di `app.py`.

**c. Kecepatan.** Frame diproses di komputer yang menjalankan aplikasi. Tanpa GPU, FPS bisa rendah. Pilih ukuran input model lebih kecil (320/416) dan gunakan model `yolov8n`/`yolov8s`. Ini deteksi langsung per frame yang dikirim, namun tidak ada jaminan lancar tanpa jeda.

**d. Kamera belakang.** Aplikasi meminta `facingMode: environment`. Jika yang terbuka kamera depan, ganti lewat pilihan perangkat di komponen kamera.

## 6. Pemecahan masalah

| Masalah                                | Solusi                                                                                                                                            |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| "Model belum tersedia"                 | Pastikan `models/best.pt` ada dan namanya persis `best.pt`.                                                                                   |
| Kamera tidak muncul di HP              | Pakai HTTPS (bagian 5a) dan izinkan akses kamera di browser.                                                                                      |
| Video hasil tidak bisa diputar         | Pastikan `imageio-ffmpeg` terpasang (ada di requirements). Video tetap bisa diunduh.                                                            |
| Video MOV asli tidak tampil di pemutar | Beberapa browser tidak memutar MOV. Hasil deteksi tetap dibuat sebagai MP4.                                                                       |
| Proses video lambat                    | Naikkan "Proses setiap N frame", turunkan lebar maksimum, atau pakai GPU.                                                                         |
| `ImportError: libGL.so.1` (Linux)    | `sudo apt install libgl1`.                                                                                                                      |
| Api kecil tidak terdeteksi             | Hal ini wajar: D-Fire didominasi api dan asap berukuran lebih besar. Dekatkan kamera atau turunkan ambang confidence (risiko salah deteksi naik). |

## 7. Tentang dataset D-Fire

D-Fire berisi sekitar 21 ribu gambar berlabel api dan asap (format YOLO), termasuk gambar tanpa objek sebagai contoh negatif. Pemisahan train/val/test dan sumber unduhan dijelaskan di notebook. Silakan merujuk repositori resmi D-Fire (gaia-solutions-on-demand/DFireDataset) dan sitasi penulisnya jika dipakai dalam laporan.

## Lisensi / catatan

Ultralytics YOLOv8 berlisensi AGPL-3.0. Pastikan memeriksa lisensi dataset dan perangkat lunak sebelum dipakai di luar keperluan tugas.
#   F i r e g u a r d _ K L P 1 0  
 