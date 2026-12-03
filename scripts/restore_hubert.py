"""Restore user's own HuBERT PyTorch checkpoint from Kaggle ZIP or extracted folder.

Usage:
  python scripts/restore_hubert.py C:\\Downloads\\hubert_finetune_best.zip
  python scripts/restore_hubert.py C:\\Downloads\\hubert_finetune_best

Never accepts web URLs or downloads unknown model weights.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'models' / 'hubert_finetune_best.pt'


def restore(source: Path, destination: Path = DEST) -> Path:
    if not source.exists():
        raise FileNotFoundError(f'Sumber tidak ditemukan: {source}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        if source.suffix.lower() not in {'.zip', '.pt'}:
            raise ValueError('Input harus .zip, .pt, atau folder checkpoint yang diekstrak Kaggle.')
        if source.resolve() != destination.resolve():
            shutil.copyfile(source, destination)
    else:
        candidates = list(source.rglob('data.pkl'))
        if len(candidates) != 1:
            raise ValueError(f'Harus menemukan tepat satu data.pkl PyTorch di folder, ditemukan {len(candidates)}.')
        archive_dir = candidates[0].parent
        if not (archive_dir / 'version').exists() or not (archive_dir / 'data').is_dir():
            raise ValueError('Folder tidak memiliki data.pkl, version, dan data/ checkpoint PyTorch.')
        with ZipFile(destination, 'w', compression=ZIP_STORED) as archive:
            for item in archive_dir.rglob('*'):
                if item.is_file():
                    archive.write(item, arcname=str(Path(archive_dir.name) / item.relative_to(archive_dir)))
    import torch
    try:
        checkpoint = torch.load(destination, map_location='cpu', weights_only=True)
        if not isinstance(checkpoint, dict) or 'model_state_dict' not in checkpoint:
            raise RuntimeError('Checkpoint tidak memiliki model_state_dict')
        expected = ['backbone.feature_extractor.conv_layers.0.conv.weight', 'classifier.weight']
        missing = [key for key in expected if key not in checkpoint['model_state_dict']]
        if missing:
            raise RuntimeError(f'Checkpoint HuBERT tidak sesuai: {missing}')
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return destination


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print('Usage: python scripts/restore_hubert.py <path-to-hubert-zip-or-pt-or-extracted-folder>')
        sys.exit(2)
    output = restore(Path(sys.argv[1]))
    print(f'OK! Checkpoint HuBERT tersimpan: {output} ({output.stat().st_size / (1024**2):.1f} MB)')
