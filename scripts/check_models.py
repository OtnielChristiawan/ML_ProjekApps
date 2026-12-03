"""Checks the three required original experimental checkpoints without running inference."""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = {
    'HuBERT Fine-Tuned': ROOT / 'models' / 'hubert_finetune_best.pt',
    'ResNet-18 Fine-Tuned': ROOT / 'models' / 'resnet18_finetune_best.pt',
    'Gated Fusion (seed 42)': ROOT / 'models' / 'gated_feature_best.pt',
}

ok = True
for title, path in CHECKPOINTS.items():
    if not path.is_file():
        print(f'[BELUM ADA] {title}: {path.name}')
        ok = False
        continue
    try:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        assert 'model_state_dict' in checkpoint
        if 'Gated Fusion' in title:
            assert checkpoint['seed'] == 42
            assert checkpoint['feature_order'] == 'hubert_768_then_resnet18_512'
            assert tuple(checkpoint['feature_mean'].shape) == (1280,)
        print(f'[OK] {title}: {path.name} ({path.stat().st_size / 1024**2:.1f} MB)')
    except Exception as error:
        print(f'[ERROR] {title}: {error}')
        ok = False
print(f'PyTorch: {torch.__version__} | CUDA tersedia: {torch.cuda.is_available()}')
sys.exit(0 if ok else 1)
