"""FastAPI server: real ML inference; no fake predictions or training."""
from __future__ import annotations

import shutil
import tempfile
import threading
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.media import MediaError
from app.model import get_predictor, is_loaded
from app.pipeline import analyze_video

app = FastAPI(
    title="CREMA-D Multimodal Emotion API",
    version="1.0.0",
    description="Video upload → 3-second segments → HuBERT/ResNet18/Gated Fusion.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://ml-projek-apps-zeta.vercel.app",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".flv", ".m4v"}
_model_guard = threading.Lock()


@app.get('/api/health')
def health() -> dict:
    expected = ["hubert_finetune_best.pt", "resnet18_finetune_best.pt", "gated_feature_best.pt"]
    files = {p: (settings.model_dir / p).is_file() for p in expected}
    ffmpeg = bool(shutil.which('ffmpeg'))
    ffprobe = bool(shutil.which('ffprobe'))
    return {
        'status': 'ready' if all(files.values()) and ffmpeg and ffprobe else 'setup_required',
        'models': files,
        'missing_models': [name for name, found in files.items() if not found],
        'loaded_in_memory': is_loaded(),
        'ffmpeg': ffmpeg,
        'ffprobe': ffprobe,
        'device_available': 'cuda' if torch.cuda.is_available() else 'cpu',
        'max_upload_mb': settings.max_upload_mb,
        'max_duration_sec': settings.max_duration_seconds,
        'visual_preprocessing_default': settings.visual_preprocessing_mode,
        'visual_debug_previews': settings.visual_debug_previews,
    }


@app.post('/api/predict')
def predict(
    file: UploadFile = File(...),
    visual_mode: str | None = Form(default=None),
    debug_visual_frames: bool | None = Form(default=None),
) -> dict:
    filename = Path(file.filename or '').name
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail='Format video tidak didukung. Pilih MP4, MOV, MKV, WEBM, AVI, FLV, atau M4V.',
        )

    if not _model_guard.acquire(blocking=False):
        raise HTTPException(status_code=429, detail='Server sedang memproses video lain. Coba lagi setelah selesai.')
    try:
        max_bytes = settings.max_upload_mb * 1024 * 1024
        with tempfile.TemporaryDirectory(prefix='cremad-web-') as temporary:
            folder = Path(temporary)
            source = folder / ('upload' + extension)
            size = 0
            with source.open('wb') as output:
                while True:
                    chunk = file.file.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > max_bytes:
                        raise HTTPException(status_code=413, detail=f'Maksimum upload {settings.max_upload_mb} MB.')
                    output.write(chunk)
            if size == 0:
                raise HTTPException(status_code=400, detail='File yang diunggah kosong.')

            try:
                selected_mode = visual_mode or settings.visual_preprocessing_mode
                if selected_mode not in {"original_center_crop", "face_aware"}:
                    raise HTTPException(
                        status_code=422,
                        detail="visual_mode harus original_center_crop atau face_aware.",
                    )
                debug_enabled = (
                    settings.visual_debug_previews
                    if debug_visual_frames is None
                    else debug_visual_frames
                )
                predictor = get_predictor(settings.model_dir, settings.device)
                result = analyze_video(
                    source,
                    predictor,
                    folder,
                    max_duration_sec=settings.max_duration_seconds,
                    max_segments=settings.max_segments,
                    visual_mode=selected_mode,
                    face_fallback=settings.visual_face_fallback,
                    minimum_face_coverage=settings.visual_min_face_coverage,
                    face_detector_min_confidence=settings.face_detector_min_confidence,
                    debug_visual_frames=debug_enabled,
                )
                result['filename'] = filename
                return result
            except (MediaError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=f'Model gagal dimuat/dijalankan: {exc}') from exc
    finally:
        file.file.close()
        _model_guard.release()


@app.get('/api/model-info')
def model_info() -> dict:
    return {
        'dataset': 'CREMA-D',
        'test_clips': 1140,
        'test_macro_f1': 0.673239,
        'test_accuracy': 0.673684,
        'test_warning': 'Metrik berasal dari CREMA-D test, bukan jaminan performa pada video di luar dataset.',
        'models': ['HuBERT fine-tuned', 'ResNet-18 fine-tuned', 'Gated Feature Fusion seed 42 epoch 5'],
        'labels': ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad'],
        'segment_sec': 3.0,
        'visual_preprocessing_default': settings.visual_preprocessing_mode,
        'face_aware_note': 'Mode eksperimental; belum dievaluasi sebagai peningkatan performa.',
    }
