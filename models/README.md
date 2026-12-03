# Checkpoint models (jangan commit publik)

Tiga file yang dibutuhkan oleh backend:

| File | Sumber | Status paket |
|---|---|---|
| `hubert_finetune_best.pt` | Kaggle Modul 4 `hubert_finetune_best_recovered.pt` (360 MB) | **BELUM ADA. Salin sendiri lalu rename** |
| `resnet18_finetune_best.pt` | File `resnet18_finetune_best (1).pt` yang kamu kirim | **SUDAH disertakan** |
| `gated_feature_best.pt` | `cremad_fusion_3_methods_results.zip` | **SUDAH disertakan** |

Kamu boleh menaruh ketiganya di folder lain lalu set `MODEL_DIR` pada `backend/.env`.
Aplikasi TIDAK mengganti checkpoint yang hilang dengan bobot acak atau model publik.

**HuBERT ZIP**: Jika checkpoint asli yang kamu unduh bernama `hubert_finetune_best.zip`
namun sebenarnya file PyTorch (`torch.save`) langsung, kamu bisa coba:
`python scripts/restore_hubert.py "path/to/hubert_finetune_best.zip"`.
Jika yang kamu punya adalah hasil folder ekstraksi Kaggle dengan `data.pkl`, lihat
panduan di README root.

**Jangan commit model atau video pengguna ke repositori publik** tanpa mengecek hak distribusi.
