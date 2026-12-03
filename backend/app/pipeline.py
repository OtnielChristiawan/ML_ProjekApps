"""Synchronous, CPU/GPU-safe inference for one uploaded video at a time."""
from __future__ import annotations

import base64
from pathlib import Path

from .media import MediaError, cut_segment, generate_segments, probe_media
from .model import LABELS, EmotionPredictor


def _prediction(probs: list[float]) -> dict:
    idx = max(range(len(probs)), key=lambda i: probs[i])
    return {
        "label": LABELS[idx],
        "confidence": round(probs[idx], 6),
        "probabilities": {name: round(float(value), 6) for name, value in zip(LABELS, probs)},
    }


def analyze_video(
    uploaded_video: Path,
    predictor: EmotionPredictor,
    scratch_dir: Path,
    max_duration_sec: float,
    max_segments: int,
    visual_mode: str = "original_center_crop",
    face_fallback: str = "original_center_crop",
    minimum_face_coverage: float = 0.5,
    face_detector_min_confidence: float = 0.5,
    debug_visual_frames: bool = False,
) -> dict:
    info = probe_media(uploaded_video)
    if info.duration_sec > max_duration_sec:
        raise MediaError(f"Video terlalu panjang. Maksimum {max_duration_sec:g} detik.")
    windows = generate_segments(info.duration_sec, seconds=3.0, minimum=1.5)
    if len(windows) > max_segments:
        raise MediaError(f"Terlalu banyak segmen. Maksimum {max_segments} segmen.")

    segments: list[dict] = []
    avg = [0.0] * len(LABELS)
    total_analyzed = 0.0

    for index, (start, end) in enumerate(windows, start=1):
        wav_path = scratch_dir / f"segment_{index:03d}.wav"
        video_path = scratch_dir / f"segment_{index:03d}.avi"
        debug_dir = (
            scratch_dir / "visual_debug" / f"segment_{index:03d}"
            if debug_visual_frames
            else None
        )
        try:
            cut_segment(uploaded_video, wav_path, video_path, start, end)
            result = predictor.predict_clip(
                wav_path,
                video_path,
                visual_mode=visual_mode,
                face_fallback=face_fallback,
                minimum_face_coverage=minimum_face_coverage,
                face_detector_min_confidence=face_detector_min_confidence,
                debug_dir=debug_dir,
            )
            visual_analysis = result.visual_analysis
            if visual_analysis is not None and debug_visual_frames:
                for frame in visual_analysis["frames"]:
                    preview_file = frame.pop("debug_preview_file", None)
                    if preview_file is not None:
                        preview_bytes = Path(preview_file).read_bytes()
                        frame["preview"] = (
                            "data:image/jpeg;base64,"
                            + base64.b64encode(preview_bytes).decode("ascii")
                        )
        except (ValueError, RuntimeError) as exc:
            raise MediaError(f"Segmen {index} ({start:.1f}–{end:.1f}s) gagal: {exc}") from exc
        finally:
            wav_path.unlink(missing_ok=True)
            video_path.unlink(missing_ok=True)

        fusion = _prediction(result.fusion)
        duration = end - start
        total_analyzed += duration
        for j, value in enumerate(result.fusion):
            avg[j] += value * duration
        segment = {
            "index": index,
            "start_sec": start,
            "end_sec": end,
            "duration_sec": round(duration, 3),
            "fusion": fusion,
            "audio": _prediction(result.audio),
            "visual": _prediction(result.visual),
        }
        if visual_analysis is not None:
            segment["visual_analysis"] = visual_analysis
        segments.append(segment)

    average_probs = [x / total_analyzed for x in avg]
    return {
        "status": "completed",
        "model": "HuBERT Fine-Tuned + ResNet-18 Fine-Tuned + Gated Feature Fusion (seed 42)",
        "labels": LABELS,
        "duration_sec": round(info.duration_sec, 3),
        "analyzed_duration_sec": round(total_analyzed, 3),
        "skipped_tail_sec": round(max(0, info.duration_sec - total_analyzed), 3),
        "segment_seconds": 3.0,
        "segments_count": len(segments),
        "visual_preprocessing": {
            "mode": visual_mode,
            "experimental": visual_mode == "face_aware",
            "debug_previews": debug_visual_frames,
        },
        "overall": _prediction(average_probs),
        "segments": segments,
        "research_note": "Probabilitas model pada video upload; bukan pengukuran langsung keadaan emosional seseorang.",
    }
