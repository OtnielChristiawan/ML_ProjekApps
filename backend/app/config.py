"""Configuration via backend/.env, with safe local defaults."""
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / 'backend' / '.env', extra='ignore')
    model_dir: Path = BASE_DIR / 'models'
    device: str = 'auto'             # auto | cpu | cuda
    max_upload_mb: int = 120
    max_duration_seconds: int = 120
    max_segments: int = 40
    visual_preprocessing_mode: Literal['original_center_crop', 'face_aware'] = 'original_center_crop'
    visual_face_fallback: Literal['original_center_crop', 'error'] = 'original_center_crop'
    visual_min_face_coverage: float = Field(default=0.5, ge=0, le=1)
    face_detector_min_confidence: float = Field(default=0.5, ge=0, le=1)
    visual_debug_previews: bool = False


settings = Settings()
