"""Validate uploaded media and create temporary aligned audio/video segments."""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class MediaError(ValueError):
    pass


def _command(args: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=100, check=False)
    except subprocess.TimeoutExpired as exc:
        raise MediaError("FFmpeg terlalu lama memproses video.") from exc
    except OSError as exc:
        raise MediaError("FFmpeg/ffprobe tidak tersedia di sistem.") from exc
    if result.returncode != 0:
        detail = (result.stderr or "Unknown multimedia error").strip()[-600:]
        raise MediaError(f"FFmpeg gagal membaca video: {detail}")
    return result


@dataclass(frozen=True)
class MediaInfo:
    duration_sec: float
    width: int
    height: int
    has_audio: bool


def probe_media(path: Path) -> MediaInfo:
    if shutil.which("ffprobe") is None:
        raise MediaError("ffprobe belum terpasang atau belum ada di PATH.")
    result = _command([
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)
    ])
    try:
        data = json.loads(result.stdout)
        streams = data.get("streams", [])
        videos = [s for s in streams if s.get("codec_type") == "video"]
        audios = [s for s in streams if s.get("codec_type") == "audio"]
        if not videos:
            raise MediaError("File tidak memiliki stream video.")
        if not audios:
            raise MediaError("Video harus memiliki suara untuk model multimodal.")
        duration = float(data.get("format", {}).get("duration", 0))
        if duration <= 0:
            duration = max(float(s.get("duration", 0)) for s in streams)
        if duration <= 0 or duration > 86400:
            raise MediaError("Durasi video tidak dapat dibaca dengan benar.")
        return MediaInfo(
            duration_sec=duration,
            width=int(videos[0].get("width", 0)),
            height=int(videos[0].get("height", 0)),
            has_audio=True,
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise MediaError("Metadata video tidak valid.") from exc


def generate_segments(duration: float, seconds: float = 3.0, minimum: float = 1.5) -> list[tuple[float, float]]:
    """Non-overlapping windows; drop only the last remainder under `minimum`."""
    if duration < minimum:
        raise MediaError(f"Video minimal {minimum:g} detik.")
    segments: list[tuple[float, float]] = []
    position = 0.0
    while position < duration - 1e-6:
        end = min(position + seconds, duration)
        if end - position < minimum - 1e-6:
            break
        segments.append((round(position, 3), round(end, 3)))
        position = end
    return segments


def cut_segment(source: Path, audio_out: Path, video_out: Path, start: float, end: float) -> None:
    duration = end - start
    if duration <= 0:
        raise MediaError("Rentang segmen video tidak valid.")
    if shutil.which("ffmpeg") is None:
        raise MediaError("FFmpeg belum terpasang atau belum ada di PATH.")
    # Use accurate seeking by transcoding. Temporary files are removed per request.
    _command([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.3f}", "-i", str(source), "-t", f"{duration:.3f}",
        "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", str(audio_out),
    ])
    _command([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.3f}", "-i", str(source), "-t", f"{duration:.3f}",
        "-map", "0:v:0", "-an", "-c:v", "mjpeg", "-q:v", "4", str(video_out),
    ])
    if audio_out.stat().st_size < 1024 or video_out.stat().st_size < 1024:
        raise MediaError("Segmen yang diekstrak tidak berisi media valid.")
