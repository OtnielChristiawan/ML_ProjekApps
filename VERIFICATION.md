# Hasil pemeriksaan paket (3 Desember 2026)

Diuji di lingkungan pembuat paket:

1. Semua file backend dan scripts lolos `python -m compileall`.
2. Unit tests: 3/3 PASS (`generate_segments`, pilihan label, load bobot Gated).
3. Bobot ResNet-18 original pengguna: berhasil `load_state_dict(strict=True)`.
4. Bobot Gated original eksperimen: berhasil `load_state_dict(strict=True)`.
5. Validasi ulang Gated pada embedding validation dari `cremad_fusion_complete.zip`: **Macro F1 0.7260882908347042**, persis metadata checkpoint.
6. Satu file media sintetis 4 detik (hanya untuk menguji ffmpeg, **bukan untuk melatih/evaluasi model**): ffprobe OK, potong 0–3 detik OK, hasil WAV 16 kHz OK, frame tensor visual `(8,3,224,224)` OK.
7. API FastAPI: `/api/health`, `/api/model-info`, `/docs` → HTTP 200; format non-video → HTTP 415.
8. Frontend JSX (App.jsx dan main.jsx) lolos pemeriksaan sintaks memakai parser TypeScript: tanpa diagnostics.

**Belum diuji:** frontend production build melalui `npm install && npm run build` karena koneksi npm registry tidak tersedia dalam lingkungan pengujian; end-to-end HuBERT inference lokal karena checkpoint HuBERT 360 MB tidak diberikan sebagai file lokal. Pengguna sudah menunjukkan pada Kaggle bahwa checkpoint HuBERT hasil pemulihan bisa dimuat dan inferensi raw-validation cocok, namun itu berbeda dari tes aplikasi lokal.

Tidak ada klaim bahwa upload video baru akan menghasilkan akurasi yang sama dengan test CREMA-D.
