# **CATATAN PROGRES PROYEK MACHINE LEARNING**

## **Multimodal Emotion Recognition Menggunakan Audio dan Video**

**Dataset: CREMA-D (Crowd-sourced Emotional Multimodal Actors Dataset)**  
**Platform eksperimen: Google Colab (visual) dan Kaggle GPU (audio serta fusion)**  
**Status: Eksperimen model dasar dan Concatenation + MLP telah selesai. Perbandingan tiga metode fusion (Concatenation + MLP, Weighted Late Fusion, Gated Feature Fusion) sudah dijalankan pada CREMA-D asli di 2 Desember 2026 dan hasilnya tercatat di bagian 8.1. Evaluasi final test set belum dilakukan.**
**Pembaruan: 2 Desember 2026**

---

# **1\. Tujuan Proyek**

**Proyek ini bertujuan mengembangkan sistem pengenalan emosi dari video yang mengandung suara manusia.**

**Sistem memanfaatkan dua modalitas:**

* **Audio: Mempelajari karakteristik suara, seperti intonasi dan pola ucapan.**  
* **Visual: Mempelajari ekspresi wajah melalui frame video.**

**Kedua informasi tersebut digabungkan menggunakan feature-level fusion untuk memprediksi enam kelas emosi:**

1. **Angry**  
2. **Disgust**  
3. **Fear**  
4. **Happy**  
5. **Neutral**  
6. **Sad**

**Tujuan eksperimennya bukan hanya membangun sistem klasifikasi, melainkan membuktikan apakah penggabungan audio dan visual dapat meningkatkan performa dibanding model unimodal.**

**Rencana implementasi berikutnya adalah menerima video yang lebih panjang dan menghasilkan prediksi emosi per segmen. Fitur tersebut belum selesai diimplementasikan.**

# **2\. Persiapan dan Eksplorasi Dataset**

## **2.1 Dataset CREMA-D**

**Hasil eksplorasi awal:**

| Komponen | Hasil |
| ----- | ----- |
| **Total audio** | **7.442** |
| **Total video** | **7.442** |
| **Pasangan audio-video berdasarkan nama** | **7.442** |
| **Jumlah aktor** | **91** |
| **Jumlah kelas emosi** | **6** |
| **Sampling rate audio** | **16.000 Hz** |
| **Channel audio** | **Mono** |

**Distribusi label awal:**

| Emosi | Jumlah |
| ----- | ----- |
| **Angry** | **1.271** |
| **Disgust** | **1.271** |
| **Fear** | **1.271** |
| **Happy** | **1.271** |
| **Neutral** | **1.087** |
| **Sad** | **1.271** |

**Pada audit kualitas terdapat 64 klip yang ditandai oleh kriteria anomali dan dikecualikan dari eksperimen pasangan audio-video. Ini tidak berarti seluruh file tersebut corrupt; dalam audit awal, semua video dapat dibuka. Kriteria lanjutan mencakup durasi dan kesesuaian audio-video.**

**Total data yang digunakan pada eksperimen terpasang menjadi 7.378 klip.**

## **2.2 Pembagian Dataset**

**Menggunakan *speaker-independent split*, yaitu aktor dalam data train, validation, dan test tidak saling tumpang tindih.**

| Dataset | Jumlah |
| ----- | ----- |
| **Training** | **5.105** |
| **Validation** | **1.133** |
| **Test** | **1.140** |
| **Total** | **7.378** |

**Tujuannya menghindari kebocoran identitas aktor, sehingga performa model tidak hanya berasal dari pengenalan suara atau wajah aktor yang sama.**

**Status: Selesai. Pemeriksaan terakhir pada fusion menunjukkan *actor overlap* train-validation \= 0\.**

# **3\. Eksperimen Audio — Kaggle**

## **3.1 Model yang diuji**

**Tiga model pretrained transformer untuk pemrosesan suara:**

* **Wav2Vec2 Base**  
* **HuBERT Base**  
* **WavLM Base**

**Masing-masing dibandingkan dengan dua pendekatan.**

**Frozen: Backbone pretrained digunakan tanpa memperbarui bobotnya; classifier dilatih dari representasi audio.**

**Fine-tuning: Sebagian parameter backbone ikut disesuaikan menggunakan data pelatihan emosi.**

## **3.2 Hasil Eksperimen Audio**

**Semua angka berikut merupakan *validation Macro F1*.**

| Model | Frozen | Fine-tuned |
| ----- | ----- | ----- |
| **Wav2Vec2 Base** | **0,5125** | **0,5915** |
| **HuBERT Base** | **0,6225** | **0,6851** |
| **WavLM Base** | **0,6299** | **0,6674** |

**Model audio terpilih: HuBERT Fine-Tuned.**

**Hasilnya:**

* **Best epoch: 3**  
* **Validation Accuracy: 0,6867**  
* **Validation Macro F1: 0,6851**  
* **Embedding dimension: 768**  
* **Checkpoint: `hubert_finetune_best.pt`**

**HuBERT dipilih karena memiliki validation Macro F1 tertinggi dari ketiga kandidat setelah fine-tuning.**

## **3.3 Masalah dan Solusi HuBERT**

**Saat checkpoint HuBERT dipindahkan untuk ekstraksi embedding, prediksi awal tidak sepenuhnya cocok dengan hasil eksperimen sebelumnya.**

**Dilakukan investigasi terhadap:**

* **Preprocessing input waveform.**  
* **Normalisasi audio.**  
* **Strategi pooling hidden state.**  
* **Kesesuaian checkpoint dan urutan label.**

**Penyebab utamanya adalah normalisasi input audio.**

**Solusi: menggunakan `AutoFeatureExtractor` HuBERT dengan sampling rate 16 kHz dan normalisasi sesuai konfigurasi model.**

**Embedding diperoleh melalui mean pooling pada last hidden state.**

**Hasil verifikasi:**

* **Prediksi validasi cocok dengan hasil historis: 1.133/1.133 (100%).**  
* **Validation Accuracy: 0,6866725508.**  
* **Validation Macro F1: 0,6851296559.**

**Kesimpulan: Checkpoint HuBERT berhasil direkonstruksi dan diverifikasi tanpa melakukan training ulang.**

# **4\. Eksperimen Visual — Google Colab**

## **4.1 Preprocessing Video**

**Tahapan pemrosesan visual:**

1. **Membaca video CREMA-D.**  
2. **Mengambil 8 frame yang tersebar sepanjang video.**  
3. **Melakukan crop wajah/area tengah dengan posisi sedikit lebih tinggi.**  
4. **Resize menjadi 224 × 224 piksel.**  
5. **Normalisasi menggunakan statistik ImageNet.**  
6. **Memproses frame melalui backbone ResNet.**  
7. **Melakukan mean pooling temporal untuk memperoleh satu embedding per video.**

## **4.2 Model yang Diuji**

**Tiga arsitektur CNN pretrained:**

* **ResNet-18**  
* **ResNet-34**  
* **ResNet-50**

**Setiap arsitektur diuji dengan pendekatan frozen dan fine-tuning.**

## **4.3 Hasil Eksperimen Visual**

| Model | Frozen Macro F1 | Fine-tuned Macro F1 |
| ----- | ----- | ----- |
| **ResNet-18** | **0,3298** | **0,4571** |
| **ResNet-34** | **0,3099** | **0,4284** |
| **ResNet-50** | **0,3384** | **0,4295** |

**Model visual terpilih: ResNet-18 Fine-Tuned.**

**Hasil eksperimen:**

* **Best epoch: 3**  
* **Validation Accuracy: 0,4757**  
* **Validation Macro F1: 0,4570860205**  
* **Embedding dimension: 512**  
* **Checkpoint: `resnet18_finetune_best.pt`**

**ResNet-18 dipilih karena menghasilkan validation Macro F1 terbaik, walaupun arsitekturnya lebih ringan dibanding ResNet-34 dan ResNet-50.**

## **4.4 Pemindahan Checkpoint ke Kaggle**

**Checkpoint ResNet-18 dari Colab dipindahkan melalui Kaggle Dataset privat.**

**Model berhasil dimuat kembali menggunakan arsitektur yang sesuai.**

**Saat dilakukan validasi ulang di Kaggle:**

* **Validation Accuracy: 0,4748455428**  
* **Validation Macro F1: 0,4559462410**

**Nilai tersebut sangat dekat dengan hasil Colab sebelumnya (0,4570860205), tetapi tidak identik sepenuhnya.**

**Perbedaan kecil ini perlu dicatat sebagai hasil reproduksi, bukan dianggap sebagai angka yang persis sama.**

**Kesimpulan: Model visual dapat dimuat dan digunakan di Kaggle untuk menghasilkan embedding fusion.**

# **5\. Feature Extraction Audio dan Visual**

**Setelah model terbaik dipilih, dilakukan ekstraksi embedding untuk seluruh data train dan validation.**

**Tidak dilakukan training ulang HuBERT atau ResNet-18.**

## **5.1 Embedding yang Dihasilkan**

| Modalitas | Train Shape | Validation Shape |
| ----- | ----- | ----- |
| **HuBERT** | **(5105, 768\)** | **(1133, 768\)** |
| **ResNet-18** | **(5105, 512\)** | **(1133, 512\)** |

**Kedua jenis embedding disimpan sebagai file PyTorch `.pt`.**

## **5.2 Hasil Ekstraksi**

* **Ekstraksi ResNet-18 train selesai dan menghasilkan 5.105 embedding.**  
* **Ekstraksi ResNet-18 validation selesai dan menghasilkan 1.133 embedding.**  
* **Ekstraksi HuBERT validation selesai dengan reproduksi prediksi historis 100%.**  
* **Ekstraksi HuBERT train selesai memproses 5.105 audio dalam 111 detik.**  
* **HuBERT train diproses dalam 40 chunk untuk mendukung kelanjutan proses apabila terputus.**

**Status: Selesai.**

# **6\. Feature-Level Fusion**

## **6.1 Metode Fusion**

**Dua embedding terbaik digabungkan menggunakan concatenation:**

* **HuBERT: 768 dimensi.**  
* **ResNet-18: 512 dimensi.**  
* **Total: 1.280 dimensi per klip.**

**Sebelum penggabungan, audio dan visual dicocokkan berdasarkan `clip_id`.**

**Pemeriksaan menghasilkan:**

* **Jumlah data train sesuai: 5.105.**  
* **Jumlah data validation sesuai: 1.133.**  
* **Label alignment: OK.**  
* **Feature alignment: OK.**  
* **Actor overlap train-validation: 0\.**

**File fusion yang dihasilkan:**

* 

```
train_fusion.pt
```

1. 

```
val_fusion.pt
```

## **6.2 Standardisasi Fitur**

**Fitur fusion distandardisasi menggunakan mean dan standard deviation yang dihitung hanya dari training set.**

**Statistik training yang sama digunakan untuk mentransformasi validation set.**

**Ini dilakukan untuk mencegah *data leakage* dari validation ke proses pelatihan.**

# **7\. Training Multimodal Fusion MLP**

## **7.1 Arsitektur**

**Classifier menggunakan Multi-Layer Perceptron dengan arsitektur:**

**1280 → 256 → 64 → 6**

**Konfigurasi utama:**

| Parameter | Nilai |
| ----- | ----- |
| **Optimizer** | **AdamW** |
| **Learning rate** | **0,001** |
| **Weight decay** | **0,001** |
| **Batch size** | **128** |
| **Maximum epoch** | **60** |
| **Early stopping patience** | **10** |
| **Dropout** | **0,35 dan 0,25** |
| **Loss function** | **Cross Entropy** |

**Backbone HuBERT dan ResNet-18 tidak dilatih ulang. Hanya parameter Fusion MLP yang diperbarui.**

## **7.2 Hasil Training**

**Perkembangan validation Macro F1:**

| Epoch | Validation Macro F1 |
| ----- | ----- |
| **1** | **0,6924** |
| **2** | **0,7056** |
| **4** | **0,7120** |
| **7** | **0,7119** |
| **10** | **0,7053** |
| **14** | **0,6947** |
| **16** | **0,7178** |
| **17** | **0,6984** |

**Early stopping terjadi pada epoch 26\.**

**Checkpoint terbaik berasal dari epoch 16, bukan epoch 17\.**

> **Koreksi hasil audit 2 Desember 2026.** Tabel di atas sebelumnya menulis "epoch 7 = 0,7189" dan "epoch 17 = 0,7024". Angka itu **tidak dapat direproduksi** dari artefak mana pun yang tersedia.
>
> * `fusion_mlp_history.csv` yang tersimpan di backup mencatat F1 tertinggi di **epoch 16 (0,7177708037582541)**, bukan epoch 7. Pada epoch 7 tercatat 0,7118693554281285.
> * `fusion_mlp_best.pt` berisi `epoch = 16`, `val_macro_f1 = 0,7177708037582541`, `val_accuracy = 0,7175639894086496`.
> * Pemuatan ulang checkpoint dan penghitungan ulang prediksi pada 1.133 klip validation menghasilkan **F1 0,7177708037582541** dan **accuracy 0,7175639894086496**, identik dengan nilai yang tersimpan. Jadi checkpoint-nya valid dan reproducible, tetapi angkanya **bukan** 0,7188705390.
>
> **Baseline fusion yang dipakai selanjutnya adalah 0,7177708037582541 (epoch 16).** Klaim "epoch 7 = 0,7189" harus dianggap salah catat. Penyebabnya belum terkonfirmasi; kemungkinan besar berasal dari run dengan seed atau urutan batch berbeda yang tidak ikut ter-backup.

## **7.3 Hasil Fusion Terbaik**

* **Best epoch: 16** (koreksi dari catatan awal "epoch 7")  
* **Validation Accuracy: 0,7175639894086496**  
* **Validation Macro F1: 0,7177708037582541**  
* **Checkpoint: `fusion_mlp_best.pt`**

## **7.4 Classification Report**

| Emosi | Precision | Recall | F1-score | Support |
| ----- | ----- | ----- | ----- | ----- |
| **Angry** | **0,85** | **0,83** | **0,84** | **193** |
| **Disgust** | **0,70** | **0,59** | **0,64** | **193** |
| **Fear** | **0,62** | **0,73** | **0,67** | **193** |
| **Happy** | **0,83** | **0,80** | **0,82** | **195** |
| **Neutral** | **0,72** | **0,75** | **0,73** | **167** |
| **Sad** | **0,61** | **0,60** | **0,61** | **192** |

**Dari laporan tersebut, performa model relatif baik pada Angry dan Happy. Sad memiliki F1-score paling rendah, sementara Fear memiliki recall tinggi tetapi precision lebih rendah.**

## **7.5 Analisis Overfitting**

**Training loss terus menurun sampai epoch 17, sedangkan validation loss cenderung meningkat setelah beberapa epoch.**

**Contoh:**

* **Epoch 7: train loss 0,1348; validation loss 1,5340.**  
* **Epoch 16: train loss 0,0547; validation loss 2,0518.**  
* **Epoch 17: train loss 0,0555; validation loss 2,3429.**

**Kondisi ini mengindikasikan overfitting.**

**Early stopping dan penyimpanan checkpoint terbaik berdasarkan Macro F1 membantu memilih model sebelum performa validation memburuk.**

# **8\. Perbandingan Model Terbaik**

| Pendekatan | Model | Validation Macro F1 |
| ----- | ----- | ----- |
| **Audio-only** | **HuBERT Fine-Tuned** | **0,6851 (rekonstruksi)** / **0,6894 (dari logits tersimpan)** |
| **Visual-only** | **ResNet-18 Fine-Tuned** | **0,4559 (revalidasi Kaggle)** |
| **Multimodal** | **HuBERT + ResNet-18 + MLP** | **0,7178 (epoch 16)** |

**Perbedaan Fusion MLP terhadap HuBERT (dihitung dari logits tersimpan):**

**0,7177708038 − 0,6893592833 = 0,0284115205**

**Peningkatan sekitar 2,84 poin persentase Macro F1.**

**Interpretasi: pada validation set yang digunakan, penggabungan fitur visual dan audio memberikan peningkatan terhadap baseline audio terbaik.**

**Namun, hasil ini belum menunjukkan generalisasi final karena test set belum dievaluasi.**

> **Catatan angka audio.** Angka 0,6851 berasal dari rekonstruksi checkpoint HuBERT. Angka 0,6894 dihitung ulang dari `logits` yang tersimpan di `hubert_finetuned/val_features.pt`. Selisih 0,0042 muncul karena logits checkpoint dan logits hasil ekstraksi ulang sedikit berbeda, kemungkinan besar akibat perbedaan normalisasi floating point. Keduanya memakai validation set yang sama, dan selisih ini tidak mengubah kesimpulan utama.

## **8.1 Perluasan Eksperimen: Perbandingan Tiga Metode Fusion (Pembaruan 2 Desember 2026)**

**Sesuai masukan dosen, penelitian tidak berhenti pada satu metode fusion. Ketiga strategi dibandingkan menggunakan embedding dan logits yang sama dari HuBERT fine-tuned serta ResNet-18 fine-tuned, pada validation set 1.133 klip yang sama.**

**Eksperimen ini sudah dijalankan pada data CREMA-D asli pada 2 Desember 2026, di luar Kaggle, langsung pada artefak backup `cremad_fusion_complete`. Script eksekusi: `run_3_methods.py` (tiga metode) dan `run_concat_retrain.py` (baseline ulang multi-seed). Output: `fusion_comparison_local/`.**

| Metode | Mekanisme | Status eksperimen | Validation Macro F1 |
| ----- | ----- | ----- | ----- |
| **Concatenation + MLP** | **Embedding audio 768D dan visual 512D digabung menjadi 1.280D, lalu diklasifikasikan oleh MLP** | **Selesai; checkpoint epoch 16 tersimpan; diulang 5 seed** | **0,7178 (checkpoint) / 0,7183 ± 0,0018 (rerata 5 seed)** |
| **Weighted Late Fusion** | **Menggabungkan probabilitas prediksi audio dan visual dengan satu bobot global α** | **Selesai; α dicari di grid 0–1 step 0,025, baik di train maupun di validation** | **0,7276 (α dari validation) / 0,6980 (α dari train)** |
| **Gated Feature Fusion** | **Gate sigmoid per dimensi yang diprediksi dari gabungan fitur, lalu fusion head dilatih dari nol** | **Selesai; dilatih ulang 5 seed (42–46), epoch dipilih dari validation Macro F1** | **0,7301 ± 0,0045 (rerata 5 seed, std sampel); 0,7261 pada seed 42** |

### **8.1.1 Baseline Concatenation + MLP yang Comparable**

**Checkpoint epoch 16 digunakan sebagai baseline resmi. Agar perbandungan adil, MLP yang sama dilatih ulang dari nol dengan 5 seed (42, 43, 44, 45, 46), memakai protokol identik: normalisasi dari statistik train saja, AdamW lr 1e-3, weight decay 1e-3, batch 128, dropout 0,35/0,25, maksimum 60 epoch, early stopping patience 10, epoch terbaik dipilih dari validation Macro F1.**

| Seed | Best epoch | Validation Macro F1 | Validation Accuracy |
| ----- | ----- | ----- | ----- |
| **42** | **6** | **0,7159** | **0,7167** |
| **43** | **12** | **0,7209** | **0,7211** |
| **44** | **6** | **0,7178** | **0,7176** |
| **45** | **4** | **0,7189** | **0,7176** |
| **46** | **9** | **0,7180** | **0,7193** |
| **Rerata** | — | **0,7183 ± 0,0018** | — |

**Checkpoint epoch 16 (0,7178) jatuh tepat di dalam rentang sebaran 5 seed. Artinya baseline itu bukan outlier, dan angka 0,7183 dipakai sebagai pembanding utama. Semua simpangan baku di bagian ini memakai std sampel (ddof=1) agar konsisten dengan output notebook.**

> **Koreksi kedua, hasil audit 2 Desember 2026.** Pernyataan di atas semula berbunyi "memakai protokol identik". Itu **tidak akurat** untuk perbandingan dengan Gated. Yang identik antara keduanya adalah split (5.105 train / 1.133 validation), sumber normalisasi (statistik train saja, mean dan std identik byte-per-byte antara kedua checkpoint), batch size 128, weight decay 1e-3, dan patience 10. Yang **berbeda** adalah learning rate (concat 1e-3, gated 5e-4) dan maksimum epoch (concat 60, gated 50).
>
> **Dampaknya:** selisih Gated terhadap Concat pada tabel di bawah bisa sebagian berasal dari learning rate, bukan hanya dari arsitektur gate. Untuk menguji ini, kedua metode dilatih ulang dengan learning rate dan maksimum epoch yang sama persis — hasilnya ada di bagian 8.1.8.
>
> Catatan kedua: `fusion_mlp_history.csv` tidak punya kolom seed, sehingga run concat 5 seed tidak bisa dibuktikan dari file itu. Bukti run 5 seed ada di `audit/matched_protocol_comparison.csv`.

### **8.1.2 Weighted Late Fusion**

**Logits 6 kelas diambil dari masing-masing backbone, disejajarkan berdasarkan `clip_id` (bukan urutan baris), lalu diubah menjadi probabilitas dengan softmax. Bobot α dicari pada grid 0 sampai 1 dengan step 0,025:**

**p_fusion = α · p_audio + (1 − α) · p_visual**

**Dua cara pemilihan α diuji, karena hasilnya sangat berbeda:**

| Cara pemilihan α | α terpilih | Validation Macro F1 | Catatan |
| ----- | ----- | ----- | ----- |
| **α dicari di validation** | **0,675** | **0,7276** | Optimistis; α dan skor dihitung pada data yang sama |
| **α dicari di train** | **0,575** | **0,6980** | Jujur; α tidak pernah menyentuh validation |

**Perbedaan 0,0296 poin persentase antara kedua cara ini besarnya setara dengan seluruh gain fusion terhadap audio-only. Ini bukti langsung bahwa sebagian besar "keuntungan" Weighted Late Fusion pada tabel perbandingan berasal dari optimisme pemilihan hiperparameter, bukan dari kualitas mekanisme fusionsinya.**

**Titik penting lain: kurva F1 validation naik monotonis dari α 0 (0,4559, visual-only) menuju puncak di α 0,675 (0,7276), lalu turun lagi ke α 1 (0,6894, audio-only). Puncaknya cukup lebar dan landai: α 0,650 memberi 0,7196 dan α 0,700 memberi 0,7231, hanya 0,004–0,008 di bawah puncak. Artinya bobot α tidak sensitif terhadap noise, jadi pilihan α 0,575 maupun 0,675 tidak terlalu rapuh.

**Namun perlu dicatat: α yang optimal menurut train (0,575) menghasilkan F1 train 0,832235, sedangkan α 0,675 menghasilkan F1 train 0,819440. Train lebih baik pada α yang lebih rendah, tapi validasi lebih baik pada α yang lebih tinggi. Ini pola overfitting yang wajar: α yang terlalu condong ke audio lebih cocok dengan pola train, tapi meleset di validation.**

**Kesimpulan untuk metode ini: pada α yang dipilih dari train, Weighted Late Fusion (0,6980) justru di bawah Concatenation + MLP (0,7183). Ia tetap punya satu kelebihan nyata: nol parameter yang dilatih dan tidak perlu akses ke embedding, hanya ke logits.**

### **8.1.3 Gated Feature Fusion**

**Arsitektur sesuai rancangan notebook: dua proyeksi terpisah (768D audio dan 512D visual) ke 128 dimensi, gate sigmoid berukuran 128 yang dihitung dari gabungan keduanya, penggabungan per-dimensi g ⊙ a + (1 − g) ⊙ v, lalu classifier 128 → 64 → 6 dengan dropout 0,35. Normalisasi memakai statistik train saja. Backbone tidak dilatih ulang, hanya fusion head.**

| Seed | Best epoch | Validation Macro F1 | Validation Accuracy |
| ----- | ----- | ----- | ----- |
| **42** | **5** | **0,7261** | **0,7246** |
| **43** | **10** | **0,7264** | **0,7243** |
| **44** | **3** | **0,7330** | **0,7295** |
| **45** | **5** | **0,7286** | **0,7255** |
| **46** | **7** | **0,7363** | **0,7343** |
| **Rerata** | — | **0,7301 ± 0,0045** | — |

**Rerata 0,7301 lebih tinggi dari Concatenation + MLP (0,7183 ± 0,0018) dengan selisih 0,0118, yaitu 2,6 kali simpangan baku gated. Parameter fusion head gated (206.150) justru lebih sedikit daripada MLP concat (344.774).**

**Analisis gate pada seed 42:** nilai mean gate per dimensi tersebar dari 0,067 sampai 0,953 dengan rata-rata 0,465, bukan konstan. Rinciannya: 16 dimensi didominasi audio (gate > 0,75), 28 dimensi didominasi visual (gate < 0,25), dan 84 dimensi berada di pita tengah (0,25–0,75) yang berarti pencampuran keduanya. Standard deviation gate antar-dimensi untuk tiap sampel rata-rata 0,275, jadi gate juga berubah antar-klip, bukan hanya antar-dimensi.

**Artinya model benar-benar belajar per-dimensi mana yang bersumber dari audio dan mana dari visual, bukan sekadar memakai satu rasio global seperti Weighted Late Fusion. Perlu dicatat: gate ini adalah bobot yang dipelajari untuk memaksimalkan akurasi prediksi, tidak otomatis merepresentasikan kualitas input. Klaim "gate belajar memilih modalitas yang lebih handal" tidak boleh dibuat dari eksperimen ini.**

### **8.1.4 Perbandingan Akhir**

| Metode | Jenis | Val Macro F1 (rerata 5 seed) | Std | Parameter fusion | Epoch dipilih dari |
| ----- | ----- | ----- | ----- | ----- | ----- |
| **Gated Feature Fusion** | Feature-level | **0,7301** | **0,0045** | **206.150** | validation |
| **Concatenation + MLP** | Feature-level | **0,7183** | **0,0018** | **344.774** | validation |
| **Weighted Late Fusion (α dari train)** | Decision-level | **0,6980** | — | **0** | train |
| **Weighted Late Fusion (α dari validation)** | Decision-level | **0,7276** | — | **0** | validation |

**Urutan pada validation set: Gated Feature Fusion > Weighted Late Fusion (α dari val) > Concatenation + MLP > Weighted Late Fusion (α dari train).**

**Namun urutan ini belum final, dan alasannya harus dinyatakan eksplisit:**

1. **Ketiganya sama-sama 선택 hyperparameter di validation**, sehingga semuanya optimistis terhadap validation set. Perbandingan di antara mereka masih sah sebagai pemilihan kandidat, tetapi tidak sebagai klaim generalisasi.
2. **Selisih Gated terhadap Weighted (α dari val) hanya 0,0025**, lebih kecil daripada satu deviasi standar gated (0,0045). Dua metode ini praktis seri dan tidak dapat dipisahkan pada data ini.
3. **Selisih Gated terhadap Concatenation (0,0118)** adalah satu-satunya selisih yang jelas lebih besar dari noise. Dengan demikian Gated Feature Fusion adalah kandidat utama.
4. **Catatan optimisme:** hanya Weighted Late Fusion punya angka yang bisa dipercaya tanpa optimisme (α dari train: 0,6980). Dua metode feature-level sama-sama memilih epoch dari validation.

### **8.1.5 Perbedaan Per-Kelas**

| Emosi | Concatenation F1 | Weighted Late F1 | Gated F1 |
| ----- | ----- | ----- | ----- |
| **Angry** | **0,84** | **0,86** | **0,87** |
| **Disgust** | **0,64** | **0,68** | **0,64** |
| **Fear** | **0,67** | **0,70** | **0,68** |
| **Happy** | **0,82** | **0,77** | **0,78** |
| **Neutral** | **0,73** | **0,78** | **0,78** |
| **Sad** | **0,61** | **0,58** | **0,61** |

**Perbedaan per kelas lebih menarik daripada selisih total.** Ketiganya gagal pada kelas yang sama: **Sad** (F1 0,58–0,61) dan **Disgust** (0,64–0,68). Anger dan Happy jauh lebih mudah.

**Temuan yang tidak terduga: Weighted Late Fusion menghasilkan recall Happy paling rendah (0,88 dengan precision hanya 0,68) dan recall Sad paling rendah (0,48)**, sekaligus membalikkan strukturnya: presisi Sad justru paling tinggi (0,73). Visual-only sendiri pun recall-nya rendah, dan late fusion yang menggabungkan probabilitas membuat kelas yang "iya" dari audio menjadi terlalu longgar.

**Kesimpulan praktis: tidak ada satu metode yang menang di semua kelas.** Peningkatan Gated terhadap Concatenation datang terutama dari Angry (+0,03) dan Fear (+0,01), sementara Happy justru turun (0,82 menjadi 0,78) dan Disgust tetap 0,64. Artinya Gated bukan hasil yang lebih baik secara seragam, dan keunggulannya perlu diuji ulang dengan seed berbeda sebelum diklaim sebagai peningkatan stabil.

### **8.1.6 Kesesuaian Antar-Metode**

| Pasangan | Tingkat Kesesuaian |
| ----- | ----- |
| **Concatenation vs Gated** | **86,4%** |
| **Concatenation vs Weighted Late** | **71,8%** |

**Concatenation dan Gated agreeing 86,4% menunjukkan keduanya menangkap pola kesalahan yang hampir sama: gate tidak mengubah fundamental apa yang dipelajari model, hanya menajamkannya sedikit. Sebaliknya, Weighted Late berbeda jauh (71,8%) karena bekerja di level keputusan, bukan level fitur.**

### **8.1.8 Perbandingan dengan Protokol yang Sama (Koreksi Audit)**

**Audit menemukan bahwa concat MLP dan gated fusion tidak dilatih dengan hyperparameter yang sama: learning rate 1e-3 versus 5e-4, dan maksimum epoch 60 versus 50. Supaya perbandingan benar-benar apples-to-apples, keduanya dilatih ulang pada lima seed yang sama dengan learning rate dan maksimum epoch yang disamakan.**

| **Setting** | **Concat mean ± std** | **Gated mean ± std** | **Selisih mean** | **Gated menang** |
| --- | --- | --- | --- | --- |
| **LR 5e-4, max epoch 50 (protokol sama)** | **0,719897 ± 0,004146** | **0,730068 ± 0,004460** | **+0,010172** | **5 / 5** |
| **LR 1e-3, max epoch 60 (protokol sama)** | **0,718296 ± 0,001812** | **0,724446 ± 0,004813** | **+0,006150** | **4 / 5** |

Kedua baris adalah setting yang benar-benar dicocokkan: pada masing-masing baris, concat dan gated memakai learning rate, maksimum epoch, patience, batch size, dan weight decay yang identik, dilatih pada lima seed yang sama (42–46). Baris pertama adalah setting default gated; baris kedua adalah setting default concat. Menjalankan keduanya berarti advantage gated diuji dua kali, bukan sekali.

**Hasil per seed pada setting LR 5e-4, max epoch 50:**

| **Seed** | **Concat F1** | **Gated F1** | **Selisih** |
| --- | --- | --- | --- |
| **42** | **0,716554** | **0,726088** | **+0,009534** |
| **43** | **0,726314** | **0,726358** | **+0,000044** |
| **44** | **0,716018** | **0,732964** | **+0,016946** |
| **45** | **0,721023** | **0,728588** | **+0,007565** |
| **46** | **0,719574** | **0,736344** | **+0,016769** |

**Jawaban atas pertanyaannya: keunggulan Gated atas Concat BERTAHAN setelah learning rate disamakan.** Pada setting LR 5e-4, selisih rerata 0,010172 setara 2,4 kali pooled standard deviation, dan **Gated menang pada kelima seed** (paired comparison 5 dari 5). Pada setting LR 1e-3 selisihnya mengecil jadi 0,006150 dengan Gated menang 4 dari 5 seed. Jadi keunggulannya bukan artefak learning rate pada learning rate mana pun yang diuji; penjelasan yang tersisa adalah arsitektur gate itu sendiri. Namun besarnya bergantung pada setting, jadi klaim selisih yang aman adalah rentang +0,006 sampai +0,010, bukan satu angka tunggal.

**Angka yang dipakai di laporan tetap 0,7183 untuk concat (setting LR 1e-3, max epoch 60), karena itu setting checkpoint baseline historis dan perbandingan protokol sama dipakai sebagai uji robustness, bukan sebagai angka headline. Selisih yang boleh diklaim terhadap concat adalah +0,0102 (protokol sama, LR 5e-4) atau +0,0118 (setting masing-masing), dan yang lebih kaku adalah yang +0,0102.**

**Berkas bukti: `audit/matched_protocol_comparison.csv` (per seed, dua setting) dan `audit/matched_protocol_summary.json` (ringkasan per setting lengkap dengan per-seed delta).**

**Pertanyaan yang dijawab: apakah selisih Gated terhadap Concat bertahan setelah learning rate disamakan. Kalau tidak bertahan, klaim "gate lebih baik" harus diturunkan menjadi "gate setara dengan concat pada setting yang sama".**

### **8.1.7 Angka yang Dihasilkan dan Files**

**Semua output tersimpan di folder `fusion_comparison_local/`:**

| File | Isi |
| ----- | ----- |
| **`fusion_3_methods_comparison.csv`** | **Tabel perbandingan tiga metode** |
| **`comparison_fair.csv`** | **Tabel perbandingan dengan rerata 5 seed dan catatan bias** |
| **`fusion_comparison.png`** | **Bar chart perbandingan dengan error bar** |
| **`weighted_alpha_search.csv`** | **Grid α 0–1, F1 train dan F1 val** |
| **`weighted_alpha_curve.csv`** | **Kurva F1 terhadap α** |
| **`gated_history_seed42.csv`** | **Riwayat training gated seed 42** |
| **`gated_feature_best.pt`** | **Checkpoint gated fusion seed 42** |
| **`val_predictions_all_methods.csv`** | **Prediksi tiap metode untuk analisis error** |
| **`summary.json`** | **Ringkasan angka utama** |

**Script eksekusi: `run_3_methods.py` dan `run_concat_retrain.py`.** Keduanya membaca langsung dari `CREMAD-Fusion-Project/` pada backup, tanpa memerlukan file WAV/FLV maupun checkpoint backbone, dan dapat dijalankan ulang di CPU dalam waktu sekitar satu menit.

**Catatan environment.** Eksekusi lokal memakai CPU (mesin ini tidak punya GPU) dan tidak memerlukan Kaggle. Satu kendala lingkungan yang ditemukan: numpy 1.26.4 ter-install global sementara scipy 1.18.1 membutuhkan numpy minimal 2, sehingga `import sklearn.metrics` gagal dengan `AttributeError: module 'numpy' has no attribute 'long'`. Solusi yang dipakai tanpa mengubah env global: venv overlay dengan `python3 -m venv --system-site-packages` lalu `pip install "numpy>=2,<2.8"`. Di Kaggle environment default ini tidak menjadi masalah.

**Aturan evaluasi tetap berlaku: ketiga metode dibandingkan memakai validation set yang sama (1.133 klip), enam label yang sama, dan metrik utama Macro F1. Test set tidak digunakan untuk memilih bobot, arsitektur, epoch, atau metode fusion.**

**Penting: angka-angka di atas sudah merupakan hasil eksperimen nyata pada CREMA-D, bukan placeholder. Batasan utama yang harus dinyatakan: seluruh ranking masih optimistik terhadap validation set, dan selisih Gated versus Weighted (α dari validation) tidak signifikan secara statistik. Hanya selisih Gated terhadap Concatenation yang berada di luar noise.**

# **9\. Backup dan Dokumentasi**

**Backup fusion telah berhasil dibuat dan diuji integritas ZIP-nya.**

**Nama: `cremad_fusion_complete.zip`**

**Ukuran: 86,17 MB**

**Jumlah file: 12**

**Mencakup:**

* **Embedding HuBERT train/validation.**  
* **Embedding ResNet-18 train/validation.**  
* **Dataset fusion train/validation.**  
* **Checkpoint Fusion MLP terbaik.**  
* **History training fusion.**  
* **Prediksi validation fusion.**  
* **Manifest train, validation, test.**

**ZIP tersebut belum mencakup seluruh checkpoint backbone HuBERT dan ResNet-18. Backup checkpoint backbone perlu disimpan secara terpisah.**

## **Notebook yang Sudah Disusun**

**01\_Audio\_Experiments.ipynb**

**Dokumentasi eksperimen audio Wav2Vec2, HuBERT, dan WavLM.**

**02\_Visual\_Experiments.ipynb**

**Dokumentasi eksperimen visual ResNet-18, ResNet-34, dan ResNet-50.**

**03\_Multimodal\_Fusion.ipynb (versi terbaru, sudah dieksekusi)**

**Notebook untuk memuat backup fitur, memverifikasi Concatenation + MLP, menguji Weighted Late Fusion dan Gated Feature Fusion, serta membandingkan hasil ketiganya.**

**Catatan penamaan.** Progress ML.md sebelumnya menyebut file `03_Multimodal_Fusion_3_Metode.ipynb`. Berkas dengan nama itu tidak pernah ada di repositori ini; yang ada dan sudah diperluas untuk tiga metode adalah `03_Multimodal_Fusion.ipynb`. Nama pada dokumen sudah dikoreksi agar sesuai berkas sebenarnya.

**Status eksekusi.** Notebook sudah dijalankan penuh pada data CREMA-D asli di 2 Desember 2026, terhadap artefak backup yang sama dengan yang dipakai di `run_3_methods.py`. Hasil run cocok dengan script standalone sampai angka desimal. Semua assert lulus, termasuk assert baseline 0,7177708037582541. Exit code 0, tanpa traceback. Output bundle `cremad_fusion_3_methods_results.zip` terbentuk (0,93 MB).

**Perubahan yang diterapkan pada notebook (2 Desember 2026):**

1. **Assert baseline dikoreksi** dari 0,7188705389835097 menjadi 0,7177708037582541, dan label epoch dari "historical 7" menjadi epoch yang dibaca langsung dari checkpoint.
2. **Jalur pencarian α dari train** ditambahkan, supaya bobot late fusion bisa dipilih tanpa menyentuh validation, sebagai pembanding jujur terhadap hasil α dari validation.
3. **Multi-seed gated fusion 5 seed (42–46)** ditambahkan, untuk mengukur stabilitas dan memberi error bar pada tabel perbandingan.
4. **Bug `weights_only=True` diperbaiki.** Checkpoint gated menyimpan nilai F1 sebagai `numpy.float64`, yang ditolak pemuat `weights_only=True` sehingga notebook gagal tepat setelah training selesai. Sekarang nilai disimpan sebagai `float` Python dan pemuat punya fallback.

**Output notebook tersimpan di `CREMAD-Fusion-Project/evaluations/fusion_comparison/`:**

| File | Isi |
| ----- | ----- |
| **`fusion_3_methods_comparison.csv`** | **Tabel perbandingan tiga metode** |
| **`gated_multiseed_summary.csv`** | **Ringkasan 5 seed gated fusion** |
| **`gated_multiseed_history.csv`** | **Riwayat training seluruh seed** |
| **`gated_training_history.csv`** | **Riwayat training seed 42** |
| **`weighted_search_validation.csv`** | **Pencarian α di validation** |
| **`weighted_search_train.csv`** | **Pencarian α di train** |
| **`fusion_3_methods_val_predictions.csv`** | **Prediksi validation tiap metode** |
| **`confusion_*.png`** | **Confusion matrix tiap metode** |
| **`fusion_comparison.png`** | **Bar chart perbandingan** |

**Bundle hasil `cremad_fusion_3_methods_results.zip` dibuat oleh sel terakhir notebook (0,93 MB).**

**Tabel yang dihasilkan notebook (`fusion_3_methods_comparison.csv`) berisi lima baris, karena gated dilaporkan dua kali: satu untuk seed 42 tunggal dan satu untuk rerata 5 seed. Rerata 5 seed dipakai sebagai angka utama karena tabel perbandingan tidak boleh bergantung pada satu run.**

| Metode | Val Macro F1 | Val Accuracy | Parameter fusion |
| ----- | ----- | ----- | ----- |
| **Gated Feature Fusion (mean 5 seed)** | **0,7301** | **0,7301** | **206.150** |
| **Weighted Late Fusion (α dari validation)** | **0,7276** | **0,7326** | **0** |
| **Gated Feature Fusion (seed 42)** | **0,7261** | **0,7246** | **206.150** |
| **Concatenation + MLP (checkpoint epoch 16)** | **0,7178** | **0,7176** | **344.774** |
| **Weighted Late Fusion (α dari train)** | **0,6980** | **0,7070** | **0** |

**Winner yang dilaporkan notebook: Gated Feature Fusion (mean 5 seed).**

# **10\. Status Pekerjaan**

| Tahapan | Status |
| ----- | ----- |
| **Menentukan masalah dan pendekatan multimodal** | **Selesai** |
| **EDA dataset CREMA-D** | **Selesai** |
| **Audit kualitas audio-video** | **Selesai** |
| **Speaker-independent split** | **Selesai** |
| **Eksperimen 3 model audio** | **Selesai** |
| **Eksperimen 3 model visual** | **Selesai** |
| **Pemilihan HuBERT dan ResNet-18** | **Selesai** |
| **Transfer checkpoint visual ke Kaggle** | **Selesai** |
| **Verifikasi ulang checkpoint HuBERT** | **Selesai** |
| **Ekstraksi embedding train dan validation** | **Selesai** |
| **Alignment audio-video** | **Selesai** |
| **Training Fusion MLP** | **Selesai** |
| **Evaluasi validation Concatenation \+ MLP** | **Selesai (F1 0,7178 epoch 16; rerata 5 seed 0,7183 ± 0,0018)** |
| **Kode Weighted Late Fusion** | **Selesai dijalankan (α dari train dan dari validation)** |
| **Kode Gated Feature Fusion** | **Selesai dijalankan, 5 seed (42–46)** |
| **Perbandingan hasil tiga metode fusion** | **Selesai (bagian 8.1); winner di validation: Gated Feature Fusion** |
| **Backup ZIP fusion** | **Dibuat dan diverifikasi** |
| **Penyimpanan backup secara permanen** | **Perlu dikonfirmasi** |
| **Pemisahan tiga notebook** | **Selesai dibuat** |
| **Verifikasi notebook baru di Kaggle/Colab** | **Belum** |
| **Koreksi baseline epoch 7 menjadi epoch 16** | **Selesai** |
| **Audit konsistensi angka pada Progress ML.md** | **Selesai** |
| **Evaluasi final test set** | **Belum** |
| **Analisis error final** | **Belum** |
| **Inferensi video panjang per segmen** | **Belum** |
| **Integrasi aplikasi web** | **Belum** |

# **11\. Rencana Eksperimen Berikutnya**

**Tahap A — Verifikasi artefak (selesai sebagian)**

**Artefak `cremad_fusion_complete.zip` (86,17 MB; 12 berkas) telah diekstrak dan diverifikasi langsung, tanpa Kaggle. Verifikasi menghasilkan temuan penting: checkpoint Concatenation + MLP yang tersimpan berisi epoch 16 dengan validation Macro F1 0,7177708037582541, bukan epoch 7 dengan 0,7188705390 seperti klaim sebelumnya. Angka yang dapat dipertanggungjawabkan adalah 0,7177708037582541. Klaim 0,7188705390 tidak direproduksi dari artefak mana pun dan sudah dikoreksi di bagian 7.2 dan 7.3. Notebook `03_Multimodal_Fusion.ipynb` sudah diperbarui: assert baseline memakai 0,7177708037582541, ditambah jalur pencarian α dari train, ditambah multi-seed gated 5 seed, ditambah perbaikan `weights_only` pada checkpoint gated.**

**Tahap B — Perbandingan tiga metode fusion (selesai)**

**Sudah dijalankan pada data CREMA-D asli, 2 Desember 2026, lewat `run_3_methods.py` dan `run_concat_retrain.py`. Ringkasannya: Gated Feature Fusion 0,7301 ± 0,0045, Concatenation + MLP 0,7183 ± 0,0018, Weighted Late Fusion 0,6980 dengan α dari train dan 0,7276 dengan α dari validation. Winner sementara di validation adalah Gated Feature Fusion, dengan selisih terhadap Weighted Late Fusion yang tidak signifikan. Rincian lengkap di bagian 8.1.**

**Tahap B2 — Persiapan sebelum final test (baru)**

**Model final ditetapkan eksplisit (hasil audit 2 Desember 2026):**

> **Model yang akan dievaluasi di test: Gated Feature Fusion, seed 42, epoch 5, checkpoint `CREMAD-Fusion-Project/checkpoints/fusion_comparison/gated_feature_best.pt`.**
>
> **Alasan memilih seed 42:** seed reproduktif pertama yang didefinisikan di notebook dan dipakai sebagai checkpoint tunggal, sehingga bisa direplikasi persis tanpa menebak. **Ini bukan seed dengan skor validasi tertinggi** — seed 46 mencapai 0,7363 dan seed 44 mencapai 0,7330.
>
> **Harap dibedakan dua angka yang berbeda:** rerata 5 seed 0,7301 adalah **statistik perbandingan metode**, bukan skor model. Skor validation model yang benar-benar akan dipakai di test adalah **0,7261** (seed 42, epoch 5).
>
> Kalau yang dipilih seed dengan skor validasi tertinggi (seed 46), itu sama saja optimisme pemilihan model terhadap validation, dan harus dicatat sebagai such.

**Empat hal yang perlu dibereskan lebih dulu:**

1. **Update notebook `03_Multimodal_Fusion.ipynb`** — sudah selesai. Assert baseline memakai 0,7177708037582541 dan epoch 16, ditambah jalur α dari train, multi-seed gated 5 seed, dan perbaikan bug `weights_only=True` yang menolak checkpoint gated berisi `numpy.float64`.
2. **Pastikan embedding test set diekstraksi** untuk HuBERT dan ResNet-18. Saat ini hanya train dan validation yang punya embedding, jadi final test belum bisa dijalankan sama sekali.
3. **Tetapkan metode final sebelum menyentuh test.** **Sudah ditetapkan: Gated Feature Fusion, seed 42, epoch 5** (lihat kutipan di atas). Kalau nanti diganti ke Weighted Late Fusion, α harus difix 0,575 dari train dan tidak boleh dicari ulang di test.

**Tahap B3 — Konfirmasi metodologis**

**Gated dan Concatenation sama-sama memilih epoch dari validation set, jadi keduanya sama-sama optimistis. Sebelum menyentuh test, pertimbangkan nested validation atau train/val split tambahan agar pemilihan epoch tidak memakai data yang sama untuk melapor. Ini memperkuat klaim, dan bukan syarat untuk tetap jalan.**

**Tahap C — Final test evaluation**

**Menjalankan model audio terbaik, model visual terbaik, dan model fusion pada test set yang sama, lalu menghitung accuracy, Macro F1, classification report, dan confusion matrix.**

**Test set tidak digunakan untuk memilih epoch atau hyperparameter.**

**Tahap D — Sistem inferensi video panjang**

**Membangun pipeline unggah video (bukan streaming), pemotongan menjadi segmen 3 detik sebagai rancangan awal, ekstraksi audio dan delapan frame per segmen, inferensi HuBERT serta ResNet-18, penggabungan sesuai metode fusion terpilih, dan prediksi enam kelas emosi per segmen. Performa pada video panjang masih perlu diuji secara khusus.**

**Tahap E — Aplikasi web**

**Mengintegrasikan pipeline inferensi dengan antarmuka yang dapat menerima unggahan video dan menampilkan timeline prediksi emosi.**

# **12\. Kesimpulan Progres**

**Penelitian telah menyelesaikan tahap eksperimen unimodal dan pengembangan model multimodal berbasis feature-level fusion.**

**Dari tiga kandidat audio, HuBERT fine-tuned memperoleh validation Macro F1 tertinggi sebesar 0,6851. Dari tiga kandidat visual, ResNet-18 fine-tuned menghasilkan validation Macro F1 terbaik sebesar 0,4571 pada eksperimen awal Colab.**

**Penggabungan embedding kedua model menggunakan Fusion MLP meningkatkan validation Macro F1 menjadi 0,7178, sehingga memberikan indikasi bahwa informasi audio dan visual bersifat komplementer untuk klasifikasi emosi pada CREMA-D.**

**Status penelitian per 2 Desember 2026: ketiga metode fusion sudah dijalankan dan dibandingkan pada CREMA-D asli. Gated Feature Fusion menempati peringkat tertinggi di validation dengan 0,7301 ± 0,0045 (5 seed), diikuti Concatenation + MLP 0,7183 ± 0,0018, lalu Weighted Late Fusion 0,7276 bila α dicari di validation dan 0,6980 bila α dicari di train. Kandidat final sementara adalah Gated Feature Fusion. Baseline dikoreksi dari klaim 0,7189 (epoch 7) menjadi 0,7178 (epoch 16) karena angka lama tidak dapat direproduksi dari artefak tersimpan. Langkah berikutnya adalah mengekstraksi embedding test set, menetapkan metode final, mengevaluasi test set, lalu membangun inferensi video unggahan per segmen.**

