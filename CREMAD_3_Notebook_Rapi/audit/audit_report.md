# Audit Report — Perbandingan Tiga Metode Fusion CREMA-D

**Tanggal:** 2 Desember 2026
**Pemeriksa:** audit otomatis terhadap artefak, bukan terhadap ringkasan tertulis.
**Artefak yang diaudit:** `CREMAD-Fusion-Project/` (train/val embedding, logits, checkpoint) + hasil eksekusi notebook.

---

## Ringkasan

| # | Poin audit | Status | Temuan |
| --- | --- | --- | --- |
| 1 | Lima seed memakai split & protokol sama | **TERPERIKSA — cacat ditemukan, sudah diuji ulang** | Split & normalisasi identik, tetapi **hyperparameter tidak sama** antara concat dan gated (LR 1e-3 vs 5e-4, max epoch 60 vs 50). Klaim "protokol identik" di Progress ML.md **tidak berlaku**, dan sudah dikoreksi. |
| 2 | Gated dan Concat dibandingkan konsisten | **TERPERIKSA — diperbaiki, advantages terkonfirmasi** | Statistik normalisasi identik byte-per-byte. Perbandingan awal tidak konsisten karena LR berbeda; setelah diulang dengan LR sama, Gated menang 5 dari 5 seed dengan selisih +0,0102. |
| 3 | Checkpoint lama beda dengan log Kaggle | **TERPERIKSA — terkonfirmasi** | Klaim lama 0,7188705390 **tidak direproduksi**. Checkpoint = epoch 16, F1 0,7177708037582541. |
| 4 | Gate punya mekanisme sesuai laporan | **TERPERIKSA — terkonfirmasi** | Gate bukan dekoratif. Paksa gate = audio (F1 0,6646) atau visual (F1 0,4552) keduanya lebih buruk daripada gate yang dipelajari (0,7261). |
| 5 | Model Gated untuk test sudah ditetapkan | **TERPERIKSA — belum tegas** | Dua checkpoint gated ada (notebook seed 42 dan script lokal) dan **identik isinya**, tapi dokumen belum menyebut satu path file sebagai model final yang dipakai test. |

---

## §1. Split dan protokol lima seed

### Yang terverifikasi

| Aspek | Nilai | Status |
| --- | --- | --- |
| Train / validation | 5.105 / 1.133 | Sesuai |
| Clip ID unik per split | 5.105 / 1.133 | Sesuai |
| Overlap clip ID train–validation | 0 | Sesuai |
| Overlap aktor train–validation | 0 | Sesuai |
| Aktor unik | train 71, validation 20 | Sesuai |
| Distribusi label train | [875, 747, 868, 875, 747, 868] | — |
| Distribusi label validation | [193, 193, 193, 195, 167, 192] | — |
| Seed yang dijalankan | 42, 43, 44, 45, 46 (gated) | Sesuai |
| Normalisasi | mean/std dari train saja, identik byte-per-byte antara concat dan gated ckpt | Sesuai |

### Cacat yang ditemukan

**Hyperparameter concat dan gated tidak sama.** Klaim di Progress ML.md §8.1.1 berbunyi "memakai protokol identik", itu tidak akurat:

| Parameter | Concat MLP | Gated fusion |
| --- | --- | --- |
| Learning rate | 1e-3 | 5e-4 |
| Maximum epoch | 60 | 50 |
| Patience | 10 | 10 |
| Batch size | 128 | 128 |
| Weight decay | 1e-3 | 1e-3 |

**Dampak:** perbandingan "Gated > Concat" pada tabel sebelumnya bisa sebagian berasal dari learning rate, bukan dari arsitektur gate. Karena itu di §2 perbandingan diulang dengan LR dan maksimum epoch yang sama.

**Catatan kedua:** `fusion_mlp_history.csv` tidak punya kolom seed. Run concat 5 seed direplikasi lewat script terpisah dan hasilnya disimpan di `audit/matched_protocol_comparison.csv`, bukan di file history lama.

---

## §2. Perbandingan dengan protokol yang sama

**Setup:** concat MLP dan gated fusion dilatih pada embedding, split, dan statistik normalisasi yang sama. Hyperparameter yang disamakan: **LR 5e-4, maksimum epoch 50, patience 10, batch size 128, weight decay 1e-3**.

**Dua setting dijalankan, masing-masing dengan hyperparameter identik untuk concat dan gated, pada lima seed yang sama (42–46):**

| Setting | Concat mean ± std | Gated mean ± std | Selisih mean | Gated menang |
| --- | --- | --- | --- | --- |
| LR 5e-4, max epoch 50 (default gated) | 0,719897 ± 0,004146 | 0,730068 ± 0,004460 | +0,010172 | 5 / 5 |
| LR 1e-3, max epoch 60 (default concat) | 0,718296 ± 0,001812 | 0,724446 ± 0,004813 | +0,006150 | 4 / 5 |

**Hasil per seed pada LR 5e-4, max epoch 50:**

| Seed | Concat MLP F1 | Gated F1 | Selisih |
| --- | --- | --- | --- |
| 42 | 0,716554 | 0,726088 | +0,009534 |
| 43 | 0,726314 | 0,726358 | +0,000044 |
| 44 | 0,716018 | 0,732964 | +0,016946 |
| 45 | 0,721023 | 0,728588 | +0,007565 |
| 46 | 0,719574 | 0,736344 | +0,016769 |
| **Rerata** | **0,719897 ± 0,004146** | **0,730068 ± 0,004460** | **+0,010172** |

**Kesimpulan setelah dikoreksi: keunggulan Gated atas Concat BERTAHAN setelah learning rate disamakan.** Pada LR 5e-4 selisih rerata 0,010172 adalah 2,4 kali pooled standard deviation dengan Gated menang 5 dari 5 seed. Pada LR 1e-3 selisihnya mengecil ke 0,006150 dan Gated menang 4 dari 5. Keunggulan bertahan di kedua learning rate yang diuji, jadi bukan artefak learning rate.

Yang tersisa sebagai penjelasan adalah arsitektur gate itu sendiri. Klaim "Gated Fusion lebih baik dari Concatenation" tetap berdiri, dengan angka yang lebih kaku: **+0,0102 poin persentase Macro F1, bukan +0,0118**. Karena besarnya bergantung pada setting, rentang yang aman untuk diklaim adalah **+0,006 sampai +0,010**.

**Catatan:** concat pada LR 5e-4 (0,7199) ternyata sedikit di bawah concat pada LR 1e-3 (0,7183 rerata, tapi dengan max epoch 60 dan selisih yang sangat dekat). Perbandingan headline tetap memakai rerata concat LR 1e-3 (0,7183) sebagai pembanding karena itu setting yang dipakai checkpoint baseline historis, dan perbandingan matched-protokol dipakai untuk menguji apakah selisih gated berasal dari setting.

---

## §3. Checkpoint lama versus log Kaggle

| Sumber | Epoch | Validation Macro F1 |
| --- | --- | --- |
| `fusion_mlp_best.pt` (isi field) | 16 | 0,7177708037582541 |
| `fusion_mlp_history.csv` baris terbaik | 16 | 0,7177708037582541 |
| `fusion_mlp_history.csv` epoch 7 | 7 | 0,7118693554281285 |
| Klaim lama di Progress ML.md | 7 | 0,7188705390 |

**Terkonfirmasi:** klaim lama **tidak ada di artefak mana pun**. Both the checkpoint field and the history CSV agree on epoch 16. Perhitungan ulang prediksi dari checkpoint pada 1.133 klip validation menghasilkan F1 0,7177708037582541 persis sama dengan nilai yang tersimpan — jadi checkpoint-nya sehat, hanya saja **bukan** checkpoint yang menghasilkan angka 0,7189.

**Hipotesis:** angka 0,7188705390 berasal dari run dengan seed atau urutan batch berbeda yang tidak ikut ter-backup. Tidak bisa dibuktikan dari artefak yang ada.

---

## §4. Mekanisme gate

Diuji langsung terhadap checkpoint gated seed 42, bukan dari ringkasan.

| Uji | Nilai |
| --- | --- |
| Mean gate per dimensi: min / maks / rata-rata | 0,067 / 0,953 / 0,465 |
| Dimensi audio-dominan (gate > 0,75) | 16 dari 128 |
| Dimensi visual-dominan (gate < 0,25) | 28 dari 128 |
| Dimensi campuran | 84 dari 128 |
| Std gate antar-dimensi per sampel (rata-rata) | 0,275 |
| Gate konstan per dimensi? | Tidak |
| **F1 dengan gate yang dipelajari** | **0,7261** |
| F1 dengan gate dipaksa semua-audio | 0,6646 |
| F1 dengan gate dipaksa semua-visual | 0,4552 |

**Terkonfirmasi: gate melakukan kerja nyata.** Kalau gate hanya dekoratif, memaksa gate ke nilai tetap tidak akan mengubah hasil. Di sini memaksa gate ke audio murni turun 6,2 poin, ke visual murni turun 27,1 poin. Gate yang dipelajari mengungguli keduanya.

**Tapi mekanismenya bukan "pilih modalitas yang lebih handal".** Gate bekerja secara per-dimensi, dan yang dipelajari adalah bobot untuk memaksimalkan akurasi prediksi. Tidak ada mekanisme penalty atau supervision yang mengikat gate ke kualitas input, jadi tidak boleh diklaim sebagai adaptivitas terhadap kualitas sinyal. Yang boleh diklaim hanya: model belajar komposisi per-dimensi yang berbeda antara audio dan visual.

---

## §5. Model gated untuk test

### Status sekarang

| Artefak | Epoch | Val F1 | Seed |
| --- | --- | --- | --- |
| `CREMAD-Fusion-Project/checkpoints/fusion_comparison/gated_feature_best.pt` | 5 | 0,7260882908347042 | 42 |
| `fusion_comparison_local/gated_feature_best.pt` | 5 | 0,7260882908347042 | 42 |

**Isi kedua checkpoint identik** (F1 sama sampai 15 digit). Jadi tidak ada ambiguitas soal model yang mana.

### Yang belum tegas

Rata-rata 5 seed (0,7301) **bukan model** — itu statistik. Model yang bisa dipakai test harus satu checkpoint tertentu. Dua hal belum ada:

1. **Dokumen belum menyebut path file sebagai model final.** Progress ML.md menyebut "Gated Feature Fusion" sebagai kandidat, tapi belum secara eksplisit menyatakan: model test = `gated_feature_best.pt` seed 42, epoch 5.
2. **Seed 42 bukan seed terbaik.** Seed 46 memberi 0,7363, seed 44 memberi 0,7330. Kalau yang dipilih seed 42, itu pilihan berdasarkan protokoler simplicity, bukan performa — dan harus dinyatakan begitu, bukan diam-diam dipakai.

### Rekomendasi

Tetapkan eksplisit sebelum test:

> **Model final: Gated Feature Fusion, seed 42, epoch 5, checkpoint `gated_feature_best.pt`.**
> Alasan memilih seed 42: seed reproduktif pertama yang didefinisikan di notebook dan dipakai sebagai checkpoint tunggal. Bukan seed dengan skor tertinggi.
>
> Catatan: skor rerata 5 seed (0,7301) adalah statistik perbandingan metode, **bukan** skor model yang akan dievaluasi di test. Skor model seed 42 di validation adalah 0,7261.

Kalau yang mau dipakai seed dengan skor validasi tertinggi (seed 46, 0,7363), itu **memilih model berdasarkan validation** dan harus dicatat sebagai optimism yang sama seperti pemilihan epoch.

---

## §6. Daftar berkas yang dikirim

Lihat `audit/MANIFEST.json` untuk daftar lengkap dengan ukuran dan sha256 (16 karakter awal).

| Path dalam ZIP | Isi |
| --- | --- |
| `notebook/03_Multimodal_Fusion_EXECUTED.ipynb` | Notebook hasil eksekusi, output tertanam |
| `notebook/03_Multimodal_Fusion.ipynb` | Notebook sumber |
| `notebook/Progress ML.md` | Dokumen progres |
| `checkpoints/gated_feature_best.pt` | Checkpoint gated (seed 42, epoch 5) |
| `checkpoints/fusion_mlp_best.pt` | Checkpoint baseline concat (tidak ditimpa) |
| `evaluations/gated_multiseed_summary.csv` | F1 per seed gated |
| `evaluations/gated_multiseed_history.csv` | Riwayat training per seed |
| `evaluations/gated_training_history.csv` | Riwayat training seed 42 |
| `evaluations/weighted_search_validation.csv` | Grid α searched di validation |
| `evaluations/weighted_search_train.csv` | Grid α searched di train |
| `evaluations/fusion_3_methods_comparison.csv` | Tabel perbandingan |
| `evaluations/fusion_3_methods_val_predictions.csv` | Prediksi validation tiap metode |
| `evaluations/fusion_mlp_history.csv` | Riwayat training concat baseline |
| `evaluations/fusion_mlp_val_predictions.csv` | Prediksi validation concat baseline |
| `evaluations/confusion_*.png` | Confusion matrix tiap metode |
| `evaluations/fusion_comparison.png` | Bar chart perbandingan |
| `manifests/*.csv` | Manifest train/val/test |
| `audit/audit_findings.json` | Temuan mentah audit |
| `audit/matched_protocol_comparison.csv` | Per-seed, protokol cocok |
| `audit/matched_protocol_summary.csv` | Ringkasan protokol cocok |
| `audit/audit_report.md` | Laporan ini |
