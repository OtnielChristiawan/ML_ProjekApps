import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image

from app.media import MediaError, generate_segments
from app.model import (
    ClipPrediction,
    FaceDetection,
    GatedFusion,
    LABELS,
    checkpoint_contents,
    preprocess_face_frames,
    square_crop_bounds,
    visual_tensor,
)
from app.pipeline import _prediction


class CoreTests(unittest.TestCase):
    def test_segment_boundaries(self):
        self.assertEqual(generate_segments(7.4), [(0.0, 3.0), (3.0, 6.0)])
        self.assertEqual(generate_segments(7.7), [(0.0, 3.0), (3.0, 6.0), (6.0, 7.7)])
        self.assertEqual(generate_segments(3.0), [(0.0, 3.0)])
        with self.assertRaises(MediaError):
            generate_segments(0.6)

    def test_predictions(self):
        output = _prediction([0.05, 0.10, 0.15, 0.5, 0.10, 0.10])
        self.assertEqual(output['label'], 'Happy')
        self.assertEqual(len(output['probabilities']), 6)

    def test_square_crop_stays_inside_image_at_boundaries(self):
        bounds = square_crop_bounds(100, 300, (88, 274, 12, 20))
        left, top, right, bottom = bounds
        self.assertEqual(right - left, bottom - top)
        self.assertGreaterEqual(left, 0)
        self.assertGreaterEqual(top, 0)
        self.assertLessEqual(right, 100)
        self.assertLessEqual(bottom, 300)
        self.assertLessEqual(left, 88)
        self.assertLessEqual(top, 274)

    def test_missing_faces_use_explicit_fallback_and_mark_low_coverage(self):
        frames = [np.full((300, 100, 3), 80, dtype=np.uint8) for _ in range(8)]
        result = preprocess_face_frames(frames, [[] for _ in range(8)])
        self.assertEqual(tuple(result.tensor.shape), (8, 3, 224, 224))
        self.assertEqual(result.analysis['face_detected'], [False] * 8)
        self.assertEqual(result.analysis['detection_coverage'], 0.0)
        self.assertTrue(result.analysis['low_visual_reliability'])
        self.assertTrue(result.analysis['fallback_used'])
        self.assertTrue(all(
            item['crop_mode'] == 'fallback_original_center_crop'
            for item in result.analysis['frames']
        ))
        with self.assertRaises(ValueError):
            preprocess_face_frames(frames, [[] for _ in range(8)], fallback='error')

    def test_tracker_does_not_relock_to_different_face_at_same_position(self):
        frames = []
        detections = []
        for index in range(8):
            frame = np.full((160, 240, 3), 90, dtype=np.uint8)
            frame[50:100, 80:130] = (20, 200, 30) if index == 0 else (200, 20, 200)
            frames.append(frame)
            detections.append([FaceDetection((80, 50, 50, 50), 0.9)])
        result = preprocess_face_frames(frames, detections)
        self.assertEqual(result.analysis['face_detected'], [True] + [False] * 7)
        self.assertTrue(result.analysis['low_visual_reliability'])

    def test_tracker_stays_unmatched_after_scene_change(self):
        frames = []
        detections = []
        for index in range(8):
            background = (180, 20, 20) if index == 0 else (20, 180, 20)
            frame = np.full((160, 240, 3), background, dtype=np.uint8)
            frame[50:100, 80:130] = (20, 20, 220)
            frames.append(frame)
            detections.append([FaceDetection((80, 50, 50, 50), 0.9)])
        result = preprocess_face_frames(frames, detections)
        self.assertEqual(result.analysis['face_detected'], [True] + [False] * 7)

    def test_multiple_faces_track_original_target_not_largest_face(self):
        frames = []
        detections = []
        for _ in range(8):
            frame = np.full((160, 240, 3), 90, dtype=np.uint8)
            frame[35:75, 35:75] = (20, 40, 220)
            frame[45:105, 150:210] = (210, 30, 20)
            frames.append(frame)
            detections.append([
                FaceDetection((35, 35, 40, 40), 0.88),
                FaceDetection((150, 45, 60, 60), 0.95),
            ])
        result = preprocess_face_frames(frames, detections)
        self.assertEqual(result.analysis['frames'][0]['bbox'], [150, 45, 60, 60])
        self.assertTrue(all(
            item['bbox'] == [150, 45, 60, 60]
            for item in result.analysis['frames']
        ))
        self.assertEqual(result.analysis['detection_coverage'], 1.0)

    def test_vertical_frames_still_produce_eight_square_resnet_inputs(self):
        frames = [np.full((360, 90, 3), 100, dtype=np.uint8) for _ in range(8)]
        detections = [[FaceDetection((15, 150, 40, 45), 0.9)] for _ in range(8)]
        result = preprocess_face_frames(frames, detections)
        self.assertEqual(tuple(result.tensor.shape), (8, 3, 224, 224))
        self.assertTrue(all(item['face_detected'] for item in result.analysis['frames']))
        self.assertTrue(all(
            item['bbox'] == [15, 150, 40, 45]
            for item in result.analysis['frames']
        ))

    def test_original_visual_tensor_matches_legacy_preprocessing(self):
        source_frames = [
            np.random.default_rng(index).integers(0, 256, (360, 480, 3), dtype=np.uint8)
            for index in range(10)
        ]

        class FakeCapture:
            def __init__(self):
                self.index = 0

            def isOpened(self):
                return True

            def read(self):
                if self.index == len(source_frames):
                    return False, None
                frame = source_frames[self.index]
                self.index += 1
                return True, frame

            def release(self):
                return None

        expected = []
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        for index in np.linspace(0, len(source_frames) - 1, 8, dtype=int):
            rgb = cv2.cvtColor(source_frames[index], cv2.COLOR_BGR2RGB)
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
            expected.append((tensor - mean) / std)

        with patch('app.model.cv2.VideoCapture', return_value=FakeCapture()):
            actual = visual_tensor(Path('unused.avi'))
        self.assertTrue(torch.equal(actual, torch.stack(expected)))

    def test_api_prediction_does_not_require_checkpoint_download(self):
        from fastapi import UploadFile
        from main import predict

        response = {'status': 'completed', 'segments': []}
        upload = UploadFile(filename='clip.mp4', file=io.BytesIO(b'video'))
        with patch('main.get_predictor', return_value=object()), patch(
            'main.analyze_video', return_value=response
        ) as analyze:
            result = predict(upload, visual_mode=None, debug_visual_frames=None)
        self.assertEqual(result['filename'], 'clip.mp4')
        self.assertIs(result, response)
        self.assertEqual(
            analyze.call_args.kwargs['visual_mode'],
            'original_center_crop',
        )

    def test_api_debug_preview_files_are_cleaned_after_response(self):
        from fastapi import UploadFile
        from PIL import Image
        from app.media import MediaInfo
        from main import predict

        class PreviewPredictor:
            def __init__(self):
                self.preview_paths = []

            def predict_clip(self, wav_path, video_path, debug_dir=None, **kwargs):
                frames = []
                for index in range(8):
                    preview_path = debug_dir / f'frame_{index + 1:02d}.jpg'
                    preview_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.new('RGB', (12, 12), color=(20, 40, 60)).save(preview_path)
                    self.preview_paths.append(preview_path)
                    frames.append({
                        'face_detected': None,
                        'bbox': None,
                        'confidence': None,
                        'crop_mode': 'original_center_crop',
                        'debug_preview_file': str(preview_path),
                    })
                return ClipPrediction(
                    fusion=[1 / 6] * 6,
                    audio=[1 / 6] * 6,
                    visual=[1 / 6] * 6,
                    visual_analysis={
                        'mode': 'original_center_crop',
                        'experimental': False,
                        'face_detected': None,
                        'detection_coverage': None,
                        'low_visual_reliability': False,
                        'fallback_used': False,
                        'fallback': None,
                        'frames': frames,
                    },
                )

        predictor = PreviewPredictor()
        upload = UploadFile(filename='clip.mp4', file=io.BytesIO(b'video'))
        with patch('main.get_predictor', return_value=predictor), patch(
            'app.pipeline.probe_media',
            return_value=MediaInfo(3.0, 240, 160, True),
        ), patch('app.pipeline.cut_segment'):
            response = predict(upload, visual_mode='original_center_crop', debug_visual_frames=True)

        frame_metadata = response['segments'][0]['visual_analysis']['frames']
        self.assertEqual(len(frame_metadata), 8)
        self.assertTrue(frame_metadata[0]['preview'].startswith('data:image/jpeg;base64,'))
        self.assertNotIn('debug_preview_file', frame_metadata[0])
        self.assertTrue(all(not path.exists() for path in predictor.preview_paths))

    def test_gated_checkpoint_load_real(self):
        ckpt = Path(__file__).resolve().parents[2] / 'models' / 'gated_feature_best.pt'
        if not ckpt.exists():
            self.skipTest('Gated checkpoint not installed')
        data = checkpoint_contents(ckpt)
        net = GatedFusion(dim=data['dim']).eval()
        net.load_state_dict(data['model_state_dict'], strict=True)
        with torch.inference_mode():
            output = net(torch.zeros(2, 1280))
        self.assertEqual(tuple(output.shape), (2, 6))
        self.assertEqual(data['labels'], LABELS)
        self.assertEqual(data['seed'], 42)


if __name__ == '__main__':
    unittest.main()
