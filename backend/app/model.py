"""Inference implementation matched to 04_Final_Test_Evaluation_Rapi.ipynb.

Do not fine-tune or update any weights in this application. All checkpoint files
must come from the original experiment and be trusted by the user.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import resnet18

LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad"]
FEATURE_ORDER = "hubert_768_then_resnet18_512"
HF_MODEL_ID = "facebook/hubert-base-ls960"


class HubertEmotionFineTune(nn.Module):
    """Exact model structure from Module 4; constructed with fine-tuned weights."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        from transformers import HubertModel

        self.backbone = HubertModel(config)
        self.classifier = nn.Linear(config.hidden_size, 6)

    def forward(self, input_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone(input_values=input_values).last_hidden_state.mean(dim=1)
        return hidden, self.classifier(hidden)


class FineTuneResNet18(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Identity()
        self.classifier = nn.Linear(512, 6)

    def forward(self, videos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, time, channels, height, width = videos.shape
        hidden = self.backbone(
            videos.reshape(batch * time, channels, height, width)
        ).reshape(batch, time, 512).mean(dim=1)
        return hidden, self.classifier(hidden)


class GatedFusion(nn.Module):
    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.audio_proj = nn.Sequential(nn.Linear(768, dim), nn.LayerNorm(dim), nn.ReLU())
        self.visual_proj = nn.Sequential(nn.Linear(512, dim), nn.LayerNorm(dim), nn.ReLU())
        self.gate = nn.Linear(dim * 2, dim)
        self.classifier = nn.Sequential(
            nn.Linear(dim, 64), nn.ReLU(), nn.Dropout(0.35), nn.Linear(64, 6)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        audio = self.audio_proj(features[:, :768])
        visual = self.visual_proj(features[:, 768:])
        gate = torch.sigmoid(self.gate(torch.cat([audio, visual], dim=1)))
        return self.classifier(gate * audio + (1 - gate) * visual)


@dataclass(frozen=True)
class ClipPrediction:
    fusion: list[float]
    audio: list[float]
    visual: list[float]
    visual_analysis: dict[str, Any] | None = None


@dataclass(frozen=True)
class FaceDetection:
    bbox: tuple[int, int, int, int]
    confidence: float


@dataclass(frozen=True)
class VisualInput:
    tensor: torch.Tensor
    analysis: dict[str, Any]


def visual_tensor(path: Path) -> torch.Tensor:
    """Identical to the verified raw-validation preprocessing in Module 4.

    Decode all frames, select 8 evenly spaced, crop 280 px centered slightly
    above the vertical midpoint, resize to 224, ImageNet normalization.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Segmen video tidak bisa dibuka oleh OpenCV.")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if len(frames) < 8:
        raise ValueError("Segmen video memiliki kurang dari 8 frame yang valid.")

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    result = []
    for idx in np.linspace(0, len(frames) - 1, 8, dtype=int):
        rgb = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        width, height = image.size
        size = min(280, width, height)
        center_x, center_y = width // 2, int(height * 0.49)
        left = max(0, min(width - size, center_x - size // 2))
        top = max(0, min(height - size, center_y - size // 2))
        image = image.crop((left, top, left + size, top + size)).resize(
            (224, 224), Image.Resampling.BILINEAR
        )
        tensor = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.0
        result.append((tensor - mean) / std)
    return torch.stack(result)


def square_crop_bounds(
    image_width: int,
    image_height: int,
    bbox: tuple[int, int, int, int],
    margin: float = 0.25,
) -> tuple[int, int, int, int]:
    """Return an in-bounds square crop with a proportional margin around a face."""
    if image_width < 1 or image_height < 1 or margin < 0:
        raise ValueError("Dimensi gambar dan margin crop tidak valid.")
    x, y, width, height = bbox
    if width < 1 or height < 1:
        raise ValueError("Bounding box wajah tidak valid.")
    size = min(
        image_width,
        image_height,
        max(1, int(np.ceil(max(width, height) * (1 + 2 * margin)))),
    )
    center_x = x + width / 2
    center_y = y + height / 2
    left = max(0, min(image_width - size, int(round(center_x - size / 2))))
    top = max(0, min(image_height - size, int(round(center_y - size / 2))))
    return left, top, left + size, top + size


def _intersection_over_union(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, right - left) * max(0, bottom - top)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def _face_histogram(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    x, y, width, height = bbox
    face = frame[y:y + height, x:x + width]
    hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(histogram, histogram)
    return histogram


def _scene_histogram(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(histogram, histogram)
    return histogram


def select_initial_face(detections: list[FaceDetection]) -> FaceDetection | None:
    """Lock the first sampled frame's largest face; later frames cannot relock."""
    if not detections:
        return None
    return max(detections, key=lambda face: face.bbox[2] * face.bbox[3])


def select_tracked_face(
    detections: list[FaceDetection],
    previous_bbox: tuple[int, int, int, int],
    frame: np.ndarray,
    previous_histogram: np.ndarray | None = None,
) -> FaceDetection | None:
    """Conservatively associate by location/IoU and face appearance, not face size."""
    frame_height, frame_width = frame.shape[:2]
    px, py, previous_width, previous_height = previous_bbox
    previous_center = (px + previous_width / 2, py + previous_height / 2)
    diagonal = float(np.hypot(frame_width, frame_height))
    max_center_distance = max(diagonal * 0.08, max(previous_width, previous_height) * 1.5)
    candidates: list[tuple[float, FaceDetection]] = []
    for detection in detections:
        x, y, width, height = detection.bbox
        center = (x + width / 2, y + height / 2)
        distance = float(np.hypot(center[0] - previous_center[0], center[1] - previous_center[1]))
        iou = _intersection_over_union(previous_bbox, detection.bbox)
        if iou < 0.05 and distance > max_center_distance:
            continue
        if previous_histogram is not None:
            appearance_distance = cv2.compareHist(
                previous_histogram,
                _face_histogram(frame, detection.bbox),
                cv2.HISTCMP_BHATTACHARYYA,
            )
            if appearance_distance > 0.65:
                continue
        score = iou + 0.2 * (1 - min(distance / max_center_distance, 1))
        candidates.append((score, detection))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def _original_crop_image(frame: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    width, height = image.size
    size = min(280, width, height)
    center_x, center_y = width // 2, int(height * 0.49)
    left = max(0, min(width - size, center_x - size // 2))
    top = max(0, min(height - size, center_y - size // 2))
    return image.crop((left, top, left + size, top + size)).resize(
        (224, 224), Image.Resampling.BILINEAR
    )


def _image_tensor(image: Image.Image) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    tensor = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.0
    return (tensor - mean) / std


def _read_video_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Segmen video tidak bisa dibuka oleh OpenCV.")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if len(frames) < 8:
        raise ValueError("Segmen video memiliki kurang dari 8 frame yang valid.")
    return [frames[index] for index in np.linspace(0, len(frames) - 1, 8, dtype=int)]


def _mediapipe_detections(frame: np.ndarray, detector: Any) -> list[FaceDetection]:
    height, width = frame.shape[:2]
    output = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    detections: list[FaceDetection] = []
    for item in output.detections or []:
        relative = item.location_data.relative_bounding_box
        left = max(0, int(np.floor(relative.xmin * width)))
        top = max(0, int(np.floor(relative.ymin * height)))
        right = min(width, int(np.ceil((relative.xmin + relative.width) * width)))
        bottom = min(height, int(np.ceil((relative.ymin + relative.height) * height)))
        if right > left and bottom > top:
            detections.append(FaceDetection(
                bbox=(left, top, right - left, bottom - top),
                confidence=float(item.score[0]),
            ))
    return detections


def preprocess_face_frames(
    frames: list[np.ndarray],
    detections_by_frame: list[list[FaceDetection]],
    fallback: str = "original_center_crop",
    minimum_coverage: float = 0.5,
    debug_dir: Path | None = None,
) -> VisualInput:
    if len(frames) != 8 or len(detections_by_frame) != 8:
        raise ValueError("Preprocessing face-aware harus menerima tepat 8 frame.")
    tensors: list[torch.Tensor] = []
    frame_details: list[dict[str, Any]] = []
    previous_bbox: tuple[int, int, int, int] | None = None
    previous_histogram: np.ndarray | None = None
    previous_scene_histogram = _scene_histogram(frames[0])
    scene_switch_seen = False
    detected_count = 0
    fallback_count = 0
    for index, (frame, faces) in enumerate(zip(frames, detections_by_frame)):
        current_scene_histogram = _scene_histogram(frame)
        if index > 0 and cv2.compareHist(
            previous_scene_histogram,
            current_scene_histogram,
            cv2.HISTCMP_BHATTACHARYYA,
        ) > 0.7:
            scene_switch_seen = True
        previous_scene_histogram = current_scene_histogram
        if scene_switch_seen:
            selected = None
        elif index == 0:
            selected = select_initial_face(faces)
        elif previous_bbox is not None:
            selected = select_tracked_face(faces, previous_bbox, frame, previous_histogram)
        else:
            selected = None
        face_found = selected is not None
        if face_found:
            assert selected is not None
            crop_box = square_crop_bounds(frame.shape[1], frame.shape[0], selected.bbox)
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).crop(crop_box)
            previous_bbox = selected.bbox
            previous_histogram = _face_histogram(frame, selected.bbox)
            detected_count += 1
            frame_detail: dict[str, Any] = {
                "face_detected": True,
                "bbox": list(selected.bbox),
                "confidence": round(selected.confidence, 6),
                "crop_mode": "face_aware",
            }
        else:
            if fallback != "original_center_crop":
                raise ValueError(
                    f"Wajah target tidak terdeteksi pada frame sampel {index + 1}; "
                    "fallback original_center_crop dinonaktifkan."
                )
            image = _original_crop_image(frame)
            fallback_count += 1
            frame_detail = {
                "face_detected": False,
                "bbox": None,
                "confidence": None,
                "crop_mode": "fallback_original_center_crop",
            }
        if image.size != (224, 224):
            image = image.resize((224, 224), Image.Resampling.BILINEAR)
        tensors.append(_image_tensor(image))
        if debug_dir is not None:
            debug_dir.mkdir(parents=True, exist_ok=True)
            filename = f"frame_{index + 1:02d}.jpg"
            image.save(debug_dir / filename, format="JPEG", quality=82)
            frame_detail["debug_preview_file"] = str(debug_dir / filename)
        frame_details.append(frame_detail)

    coverage = detected_count / len(frames)
    return VisualInput(
        tensor=torch.stack(tensors),
        analysis={
            "mode": "face_aware",
            "experimental": True,
            "face_detected": [frame["face_detected"] for frame in frame_details],
            "detection_coverage": round(coverage, 3),
            "low_visual_reliability": coverage < minimum_coverage,
            "fallback_used": fallback_count > 0,
            "fallback": "original_center_crop" if fallback_count else None,
            "frames": frame_details,
        },
    )


def _face_aware_input(
    path: Path,
    fallback: str,
    minimum_coverage: float,
    detector_min_confidence: float,
    debug_dir: Path | None,
) -> VisualInput:
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "Mode face_aware memerlukan MediaPipe. Instal dengan "
            "`pip install -r requirements.txt` di environment backend."
        ) from exc
    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_detection"):
        raise RuntimeError(
            "Versi MediaPipe tidak kompatibel. Face Detection Solutions memerlukan "
            "mediapipe>=0.10.14,<0.10.22; jalankan `pip install -r requirements.txt`."
        )

    frames = _read_video_frames(path)
    face_detector = mp.solutions.face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=detector_min_confidence,
    )
    try:
        detections = [_mediapipe_detections(frame, face_detector) for frame in frames]
    finally:
        face_detector.close()
    return preprocess_face_frames(
        frames, detections, fallback, minimum_coverage, debug_dir
    )


def prepare_visual_input(
    path: Path,
    mode: str = "original_center_crop",
    fallback: str = "original_center_crop",
    minimum_coverage: float = 0.5,
    detector_min_confidence: float = 0.5,
    debug_dir: Path | None = None,
) -> VisualInput:
    if mode == "face_aware":
        return _face_aware_input(
            path, fallback, minimum_coverage, detector_min_confidence, debug_dir
        )
    if mode != "original_center_crop":
        raise ValueError(f"Mode preprocessing visual tidak dikenal: {mode}")

    tensor = visual_tensor(path)
    frames: list[dict[str, Any]] = []
    if debug_dir is not None:
        sampled_frames = _read_video_frames(path)
        debug_dir.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(sampled_frames):
            image = _original_crop_image(frame)
            filename = f"frame_{index + 1:02d}.jpg"
            image.save(debug_dir / filename, format="JPEG", quality=82)
            frames.append({
                "face_detected": None,
                "bbox": None,
                "confidence": None,
                "crop_mode": "original_center_crop",
                "debug_preview_file": str(debug_dir / filename),
            })
    else:
        frames = [
            {
                "face_detected": None,
                "bbox": None,
                "confidence": None,
                "crop_mode": "original_center_crop",
            }
            for _ in range(8)
        ]
    return VisualInput(
        tensor=tensor,
        analysis={
            "mode": "original_center_crop",
            "experimental": False,
            "face_detected": None,
            "detection_coverage": None,
            "low_visual_reliability": False,
            "fallback_used": False,
            "fallback": None,
            "frames": frames,
        },
    )


def checkpoint_contents(path: Path) -> dict[str, Any]:
    # Using only experiment-created checkpoint files. Never accept checkpoint uploads from API users.
    data = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or "model_state_dict" not in data:
        raise RuntimeError(f"Checkpoint tidak memiliki model_state_dict: {path.name}")
    return data


class EmotionPredictor:
    def __init__(self, model_dir: Path, device_preference: str = "auto") -> None:
        from transformers import AutoFeatureExtractor, HubertConfig

        self.model_dir = model_dir
        self.device = torch.device(
            "cuda" if device_preference == "auto" and torch.cuda.is_available()
            else "cpu" if device_preference == "auto"
            else device_preference
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA diminta, tetapi PyTorch tidak mendeteksi GPU.")

        hubert_file = model_dir / "hubert_finetune_best.pt"
        resnet_file = model_dir / "resnet18_finetune_best.pt"
        fusion_file = model_dir / "gated_feature_best.pt"
        for p in [hubert_file, resnet_file, fusion_file]:
            if not p.is_file():
                raise FileNotFoundError(f"Checkpoint tidak ditemukan: {p}")

        # Only HF config and feature-extractor metadata are downloaded.
        # HubertModel(config) does NOT load / replace user's fine-tuned weights.
        config = HubertConfig.from_pretrained(HF_MODEL_ID)
        self.extractor = AutoFeatureExtractor.from_pretrained(HF_MODEL_ID)
        if not bool(self.extractor.do_normalize):
            raise RuntimeError("Normalisasi HuBERT tidak sama dengan eksperimen asal.")

        self.hubert = HubertEmotionFineTune(config)
        self.hubert.load_state_dict(checkpoint_contents(hubert_file)["model_state_dict"], strict=True)
        self.hubert = self.hubert.to(self.device).eval()

        self.resnet = FineTuneResNet18()
        self.resnet.load_state_dict(checkpoint_contents(resnet_file)["model_state_dict"], strict=True)
        self.resnet = self.resnet.to(self.device).eval()

        checkpoint = checkpoint_contents(fusion_file)
        if checkpoint.get("feature_order") != FEATURE_ORDER:
            raise RuntimeError("Feature order Gated Fusion tidak sesuai eksperimen.")
        if list(checkpoint.get("labels", [])) != LABELS:
            raise RuntimeError("Urutan enam label tidak sesuai checkpoint Gated Fusion.")
        if int(checkpoint.get("seed", -1)) != 42:
            raise RuntimeError("Checkpoint Gated Fusion bukan seed 42 yang dibekukan.")
        self.gated = GatedFusion(dim=int(checkpoint["dim"]))
        self.gated.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.gated = self.gated.to(self.device).eval()
        self.feature_mean = torch.as_tensor(checkpoint["feature_mean"], dtype=torch.float32).to(self.device)
        self.feature_std = torch.as_tensor(checkpoint["feature_std"], dtype=torch.float32).to(self.device)
        if self.feature_mean.shape != (1280,) or self.feature_std.shape != (1280,):
            raise RuntimeError("Statistik Gated Fusion bukan 1.280 dimensi.")
        if not torch.isfinite(self.feature_mean).all() or not (self.feature_std > 0).all():
            raise RuntimeError("Statistik Gated Fusion tidak valid.")

    @torch.inference_mode()
    def predict_clip(
        self,
        wav_path: Path,
        video_path: Path,
        visual_mode: str = "original_center_crop",
        face_fallback: str = "original_center_crop",
        minimum_face_coverage: float = 0.5,
        face_detector_min_confidence: float = 0.5,
        debug_dir: Path | None = None,
    ) -> ClipPrediction:
        wave, sampling_rate = sf.read(str(wav_path), dtype="float32")
        if sampling_rate != 16000 or wave.ndim != 1 or not np.isfinite(wave).all():
            raise ValueError("Audio harus mono, 16 kHz, dan bernilai finite.")
        if len(wave) < 16000:
            raise ValueError("Durasi audio segmen terlalu singkat.")
        values = self.extractor(
            wave,
            sampling_rate=16000,
            return_tensors="pt",
            padding=False,
            return_attention_mask=False,
        )["input_values"].to(self.device)
        audio_embedding, audio_logits = self.hubert(values)
        visual_input = prepare_visual_input(
            video_path,
            mode=visual_mode,
            fallback=face_fallback,
            minimum_coverage=minimum_face_coverage,
            detector_min_confidence=face_detector_min_confidence,
            debug_dir=debug_dir,
        )
        visual_embedding, visual_logits = self.resnet(
            visual_input.tensor.unsqueeze(0).to(self.device)
        )
        features = torch.cat([audio_embedding, visual_embedding], dim=1)
        if features.shape != (1, 1280):
            raise RuntimeError("Dimensi fitur gabungan tidak valid.")
        logits = self.gated((features - self.feature_mean) / self.feature_std)
        return ClipPrediction(
            fusion=torch.softmax(logits, dim=1).squeeze(0).cpu().tolist(),
            audio=torch.softmax(audio_logits, dim=1).squeeze(0).cpu().tolist(),
            visual=torch.softmax(visual_logits, dim=1).squeeze(0).cpu().tolist(),
            visual_analysis=visual_input.analysis,
        )


_predictor: EmotionPredictor | None = None
_predictor_lock = threading.Lock()


def get_predictor(model_dir: Path, device: str) -> EmotionPredictor:
    global _predictor
    with _predictor_lock:
        if _predictor is None:
            _predictor = EmotionPredictor(model_dir, device_preference=device)
        return _predictor


def is_loaded() -> bool:
    return _predictor is not None
