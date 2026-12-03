# AffectLab — CREMA-D Multimodal Emotion Recognition Web

**Project full-stack untuk demonstrasi penelitian:** upload video → potong per 3 detik → HuBERT Fine-Tuned (audio, 768D) + ResNet-18 Fine-Tuned (visual, 512D) → Gated Feature Fusion (seed 42, epoch 5) → timeline prediksi 6 emosi.

> **Tidak ada dummy prediction dan tidak ada retraining.** Server hanya berjalan setelah model eksperimen asli lengkap. Ini *research prototype*, bukan alat diagnosis emosi/psikologis. Hasil benchmark CREMA-D tidak menjamin performa pada video lain atau orang lain.

## Isi folder

```text
CREMAD-Emotion-Web/
├── README.md
├── .gitignore
├── backend/
│   ├── main.py                   # REST API (FastAPI)
│   ├── requirements.txt
│   ├── .env.example
│   ├── app/
│   │   ├── config.py
│   │   ├── media.py              # FFprobe, FFmpeg, segment 3 detik
│   │   ├── model.py              # Arsitektur & preprocessing persis Modul 4
│   │   └── pipeline.py           # Prediksi segment + agregasi video
│   └── tests/test_core.py
├── frontend/
│   ├── package.json
│   ├── index.html
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── main.jsx
│       └── styles.css
├── models/
│   ├── hubert_finetune_best.pt    # BELUM DISERTAKAN — salin sendiri (360 MB)
│   ├── resnet18_finetune_best.pt  # SUDAH DISERTAKAN (model dari percakapan)
│   ├── gated_feature_best.pt      # SUDAH DISERTAKAN (model final seed 42)
│   └── README.md
└── scripts/
    ├── restore_hubert.py
    ├── check_models.py
    ├── start_backend.bat
    └── start_frontend.bat
```

## 0. Prasyarat

- **Windows 10/11** dengan Python **3.10–3.12** (saran: 3.11), Node.js 20+, npm.
- **FFmpeg + ffprobe** di Windows PATH, cek di Command Prompt: `ffmpeg -version` dan `ffprobe -version`. Jika belum ada, unduh dari sumber resmi https://ffmpeg.org/download.html atau install via package manager sistem, lalu buka terminal baru.
- Internet diperlukan saat pertama kali menjalankan model HuBERT untuk metadata (`config.json` dan `preprocessor_config.json`) dari `facebook/hubert-base-ls960`. **Bobot pretrained dari Hugging Face tidak menggantikan checkpoint milik kamu.**
- Rekomendasi GPU NVIDIA dengan PyTorch CUDA yang kompatibel. CPU tetap didukung, tetapi inference bisa jauh lebih lambat.

## 1. Tambah checkpoint HuBERT yang belum ada

Checkpoint ResNet-18 dan Gated Fusion sudah ada di paket ZIP ini. Kamu hanya perlu **HuBERT fine-tuned** dari output Kaggle Modul 4:

```text
/kaggle/working/CREMAD-Module4-FinalTest/hubert_finetune_best_recovered.pt
```

Di notebook Kaggle Modul 4, kamu bisa membuat salinan checkpoint ini untuk diunduh (jika belum tersimpan dalam output version):

```python
from pathlib import Path
src = Path('/kaggle/working/CREMAD-Module4-FinalTest/hubert_finetune_best_recovered.pt')
print('Ada:', src.exists(), 'Ukuran MB:', round(src.stat().st_size/1024**2, 1) if src.exists() else None)
# Download melalui panel Output Kaggle atau simpan notebook version dengan Output.
```

Lalu pindahkan ke proyek dan **rename** menjadi:

```text
CREMAD-Emotion-Web/models/hubert_finetune_best.pt
```

Kalau checkpoint yang kamu punya masih berupa ZIP PyTorch, *jangan ekstrak secara manual lebih dulu*. Coba di root proyek:

```powershell
python scripts/restore_hubert.py "C:\Users\NamaKamu\Downloads\hubert_finetune_best.zip"
```

Skrip ini bisa juga menerima **folder hasil ekstraksi ZIP Kaggle** yang berisi `data.pkl`, `version`, dan `data/`. Checkpoint hanya akan disimpan bila bisa dimuat dengan `torch.load(weights_only=True)` serta memiliki key HuBERT yang semestinya. Jalankan skrip menggunakan environment Python yang sudah terpasang PyTorch (Langkah 2).

**Tidak perlu mengunduh CREMA-D ke lokal untuk menggunakan web.** Raw CREMA-D hanya digunakan saat training/test; aplikasi menerima video yang pengguna upload.

## 2. Jalankan backend di Windows

Buka terminal pertama di folder proyek:

```powershell
cd CREMAD-Emotion-Web\backend
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Untuk performa GPU, instal PyTorch + torchvision versi CUDA **yang kompatibel** mengikuti panduan https://pytorch.org/get-started/locally/ (perhatikan driver NVIDIA, CUDA build, dan environment). Periksa:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Bila memakai file `.env`, salin dari `.env.example`. Jalankan:

```powershell
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Backend tersedia di:

- http://127.0.0.1:8000/api/health — cek file model + FFmpeg.
- http://127.0.0.1:8000/api/model-info — info model final.
- http://127.0.0.1:8000/docs — Swagger/OpenAPI untuk mencoba endpoint.

Pada pertama kali prediksi, model HuBERT ±360 MB akan dimuat dari disk lalu metadata HF diunduh/cached. Tidak ada training.

Jika ingin menjalankan tes unit dari folder `backend`:

```powershell
python -m unittest discover -s tests -v
```

## 3. Jalankan frontend di Windows

Buka terminal **kedua**:

```powershell
cd CREMAD-Emotion-Web\frontend
npm install
npm run dev
```

Buka **http://127.0.0.1:5173** di browser. Frontend React/Vite akan otomatis mengirim request `/api/*` melalui proxy Vite ke backend port 8000.

Shortcut Windows setelah setup pertama: jalankan `scripts/start_backend.bat` dan `scripts/start_frontend.bat` pada **dua terminal berbeda**.

## 4. Cara pakai

1. Cek indikator kanan atas: `MODEL TERSEDIA` (lalu `MODEL ONLINE` setelah first inference). Jika `SETUP DIPERLUKAN`, periksa HuBERT/FFmpeg pada `/api/health`.
2. Unggah video **MP4, MOV, MKV, WEBM, AVI, FLV, M4V** yang memiliki audio. Maksimum 120 MB dan 120 detik.
3. Klik **Mulai analisis**. Tunggu respons. Proses dapat cukup lama di CPU; hanya satu request inferensi berjalan pada satu waktu.
4. Hasil: emosi dominan (rata-rata probabilitas antarsegmen), timeline klik-untuk-seek, probabilitas 6 kelas tiap segmen, prediksi audio-only dan visual-only, dan ekspor JSON.
5. Video upload disimpan pada direktori sementara lalu dihapus setelah respons. Tidak ada database, login, atau history yang disimpan server.

**Segmentasi:** setiap 3 detik tanpa overlap. Sisa video terakhir dengan durasi 1,5–3 detik akan dianalisis; sisa <1,5 detik dilewati dan diinformasikan. Potongan video dibuat dengan FFmpeg menggunakan codec MJPEG sebelum diubah menjadi frame 8×224×224 untuk ResNet. Karena distribusi video unggahan bisa berbeda dari CREMA-D, hasil tidak boleh dianggap setara benchmark test asli.

## 5. Cara kerja ML yang benar (sama dengan Modul 4)

- **Audio:** FFmpeg → PCM WAV mono 16kHz → `AutoFeatureExtractor("facebook/hubert-base-ls960")` dengan normalisasi **aktif** → `HubertModel` fine-tuned + temporal mean pooling → embedding 768D dan logits 6 kelas.
- **Visual baseline:** FFmpeg potong segmen → decode seluruh frame OpenCV → 8 sampling merata `np.linspace` → crop pusat sedikit ke atas (maks 280 px, y≈0,49) → resize 224×224 bilinear → normalisasi ImageNet → ResNet-18 fine-tuned + mean pooling antar-frame → embedding 512D dan logits 6 kelas. Ini tetap mode default.
- **Fusion:** `torch.cat([audio_768, visual_512])` → standarisasi menggunakan `feature_mean`, `feature_std` **dari checkpoint train** → Gated Fusion `dim=128`, seed 42 → softmax 6 kelas.
- **Metrik resmi CREMA-D test** (1.140 klip; speaker-independent): Macro F1 HuBERT **0,649068**, ResNet-18 **0,381204**, Gated **0,673239**; accuracy Gated **0,673684**. Angka ini bukan metrik khusus video upload.

Label tetap dalam urutan: `Angry`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`.

## 6. Troubleshooting

| Masalah | Penyebab / tindakan |
|---|---|
| `SETUP DIPERLUKAN` | Pastikan `models/hubert_finetune_best.pt` tersedia dan `ffmpeg` & `ffprobe` bisa dipanggil dari terminal. |
| `FileNotFoundError: HuBERT` | Salin checkpoint 360 MB dari Kaggle, **bukan** embedding `train_features.pt` yang 15 MB. |
| HF `unauthenticated requests` | Peringatan biasanya tidak fatal; metadata HuBERT tetap bisa diunduh. Jika offline, metadata perlu pernah di-cache. |
| `torchvision ... operator does not exist` | Versi / build PyTorch dan torchvision tidak cocok. Instal **pasangan resmi** untuk CPU atau CUDA. |
| `CUDA unavailable` | Gunakan `DEVICE=cpu` atau instal PyTorch CUDA sesuai driver GPU. |
| `FFmpeg gagal` | Periksa bahwa video memiliki audio dan format/codec dapat di-decode. |
| Web tampil tapi request gagal | Pastikan kedua terminal backend dan frontend masih berjalan, port 8000 dan 5173 tidak bentrok. |
| Hasil berbeda dengan test CREMA-D | Video upload merupakan data di luar benchmark; cropping, codec, aksen, pencahayaan, panjang segmen dapat berbeda. |
| Waktu lama sekali | HuBERT besar, CPU bisa berat; gunakan NVIDIA GPU bila tersedia. |

## 7. Batasan & keamanan

- Hanya **prototipe penelitian lokal**; bukan layanan multi-user siap produksi.
- Tidak menyimpulkan kondisi mental, gangguan kesehatan, atau emosi batin secara pasti.
- Tidak ada pengenalan identitas. Baseline memakai crop tetap; mode face-aware hanya memakai heuristik posisi/IoU dan histogram penampilan, sehingga perpindahan subjek atau pergantian shot tetap dapat menurunkan keandalan.
- Saat dipublikasikan ke internet, tambahkan autentikasi, reverse proxy, rate limit, request size enforcement di proxy, antrean pekerjaan, scanning upload, dan TLS. Backend prototipe ini menggunakan semaphore untuk hanya satu inferensi dalam satu waktu dan batas ukuran file dari pembacaan stream.
- File checkpoint disertakan hanya untuk membantu pemilik proyek; periksa hak distribusi ulang sebelum mempublikasikan repository.
- Hindari menyimpan video yang mengandung data pribadi tanpa persetujuan subjek.

## 8. API

`GET /api/health` — kesiapan checkpoint/FFmpeg dan CUDA.

`GET /api/model-info` — arsitektur dan metrik riset.

`POST /api/predict` — multipart/form-data field `file` (video). Respons JSON:

```json
{
  "status": "completed",
  "duration_sec": 9,
  "segments_count": 3,
  "overall": { "label": "Happy", "confidence": 0.42, "probabilities": {"Angry": 0.1} },
  "segments": [
    {
      "index": 1,
      "start_sec": 0,
      "end_sec": 3,
      "fusion": { "label": "Happy", "confidence": 0.65, "probabilities": {} },
      "audio": { "label": "Happy", "confidence": 0.55, "probabilities": {} },
      "visual": { "label": "Neutral", "confidence": 0.48, "probabilities": {} }
    }
  ]
}
```

Respons contoh di atas merupakan **contoh bentuk JSON API, bukan hasil inferensi nyata**.

## 9. Mode preprocessing visual

Mode `original_center_crop` adalah default dan mempertahankan preprocessing penelitian asli. Mode `face_aware` bersifat **eksperimental**: MediaPipe mendeteksi wajah pada masing-masing dari 8 frame, lalu asosiasi frame berikutnya memakai posisi/IoU serta kemiripan histogram penampilan secara konservatif. Perubahan shot yang terdeteksi akan menghentikan asosiasi untuk sisa segmen agar wajah baru tidak otomatis diambil. Ini bukan pelacakan identitas dan tidak menjamin bahwa wajah yang sama selalu terpilih.

Jika target tidak ditemukan, konfigurasi default memakai crop asli untuk frame tersebut dan menandainya secara eksplisit. `VISUAL_FACE_FALLBACK=error` dapat dipilih untuk menggagalkan segmen alih-alih fallback. Coverage deteksi adalah rasio frame yang wajah targetnya cocok, **bukan probabilitas emosi**. Coverage di bawah `VISUAL_MIN_FACE_COVERAGE` ditandai `low_visual_reliability`.

### Instalasi MediaPipe di Windows

Gunakan Python 3.10–3.12 di environment backend yang sama dengan PyTorch. MediaPipe bergantung pada `opencv-contrib-python`, sehingga manifest menggantikan `opencv-python-headless` agar kedua wheel tidak menimpa modul `cv2` yang sama. Untuk environment baru, jalankan dari PowerShell pada folder `backend`:

```powershell
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Jika environment lama sudah memasang `opencv-python-headless`, hapus paket itu sebelum memasang requirements yang diperbarui:

```powershell
python -m pip uninstall opencv-python-headless
python -m pip install -r requirements.txt
```

Tutup proses backend sebelum mengganti paket OpenCV agar file native `cv2` tidak terkunci di Windows. Versi MediaPipe dibatasi ke `<0.10.22` karena rilis lebih baru seperti 0.10.35 tidak menyertakan Face Detection Solutions yang dipakai backend. OpenCV dibatasi ke seri 4.10–4.11 agar cocok dengan versi MediaPipe tersebut.

Bila wheel MediaPipe tidak tersedia untuk interpreter aktif, gunakan Python 3.11/3.12 sesuai prasyarat proyek. Mode baseline tidak memanggil detector.

### Pengaturan dan penggunaan

Atur di `backend/.env` (contoh lengkap ada di `backend/.env.example`):

- `VISUAL_PREPROCESSING_MODE=original_center_crop` atau `face_aware` mengatur default API.
- `VISUAL_FACE_FALLBACK=original_center_crop` atau `error` menentukan tindakan saat wajah target tidak cocok.
- `VISUAL_MIN_FACE_COVERAGE=0.5` menentukan ambang flag keandalan rendah (rentang 0–1).
- `FACE_DETECTOR_MIN_CONFIDENCE=0.5` mengatur ambang detector (rentang 0–1).
- `VISUAL_DEBUG_PREVIEWS=false` mengatur default preview debug.

Frontend menyediakan pilihan preprocessing dan checkbox preview. Endpoint `POST /api/predict` tetap menerima field `file` lama; field multipart opsional `visual_mode` (`original_center_crop`/`face_aware`) dan `debug_visual_frames` (`true`/`false`) menimpa default konfigurasi untuk request tersebut.

Saat debug diaktifkan, 8 frame input per segmen disimpan sementara di folder request dan dikirim sebagai preview JPEG pada JSON. Folder request dibersihkan setelah respons; preview hanya ada di respons/browser dan tidak disimpan permanen oleh backend. Detail frame memuat bounding box, confidence detector, status cocok/fallback, dan crop mode. Tombol **Lihat Frame yang Dianalisis** ada pada detail segmen jika preview disertakan.

Tes backend (tanpa mengunduh checkpoint HuBERT besar untuk API test):

```powershell
cd backend
python -m unittest discover -s tests -v
```

Perubahan berada pada `backend/app/model.py` (deteksi, tracking, crop, metadata), `backend/app/pipeline.py` (parameter mode dan preview temporer), `backend/app/config.py` serta `backend/.env.example` (pengaturan), `backend/main.py` (field multipart), `backend/requirements.txt` (MediaPipe), `backend/tests/test_core.py` (uji crop, fallback, banyak wajah, video vertikal, baseline dan API), `frontend/src/App.jsx` dan `frontend/src/styles.css` (kontrol/preview), serta README ini.

Face-aware mengubah distribusi input visual. Jangan menyebutnya meningkatkan akurasi berdasarkan benchmark final CREMA-D yang sudah ada; evaluasi terpisah pada validation atau dataset uji baru diperlukan sebelum klaim performa.
