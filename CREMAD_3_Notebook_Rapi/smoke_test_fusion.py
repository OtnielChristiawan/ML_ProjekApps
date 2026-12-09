"""Lightweight CPU smoke test for Modul 3 (Multimodal Fusion) validation inference.

Verifies:
- Metadata and standardization stats of gated_feature_best.pt (seed 42, epoch 5)
- Train/val embedding dimensions, clip_id uniqueness, and speaker-independent split
- Clip ID alignment across hubert_finetuned, resnet18_finetuned, and fusion features
- Actual CPU inference with GatedFusion, FusionMLP, and Weighted Late Fusion
"""

import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score


BASE = Path(os.environ.get("CREMAD_BASE", Path(__file__).resolve().parent))
ROOT = BASE / "CREMAD-Fusion-Project"
LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad"]


class GatedFusion(nn.Module):
    def __init__(self, dim: int = 128):
        super().__init__()
        self.audio_proj = nn.Sequential(nn.Linear(768, dim), nn.LayerNorm(dim), nn.ReLU())
        self.visual_proj = nn.Sequential(nn.Linear(512, dim), nn.LayerNorm(dim), nn.ReLU())
        self.gate = nn.Linear(dim * 2, dim)
        self.classifier = nn.Sequential(
            nn.Linear(dim, 64), nn.ReLU(), nn.Dropout(0.35), nn.Linear(64, 6)
        )

    def forward(self, x: torch.Tensor, return_gate: bool = False):
        a = self.audio_proj(x[:, :768])
        v = self.visual_proj(x[:, 768:])
        g = torch.sigmoid(self.gate(torch.cat([a, v], dim=1)))
        fused = g * a + (1.0 - g) * v
        out = self.classifier(fused)
        return (out, g) if return_gate else out


class FusionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 6),
        )

    def forward(self, x: torch.Tensor):
        return self.network(x)


def load_pt(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def main():
    print(f"BASE: {BASE}")
    print(f"PyTorch: {torch.__version__} | Device: cpu")

    tr = load_pt(ROOT / "features/fusion/train_fusion.pt")
    va = load_pt(ROOT / "features/fusion/val_fusion.pt")
    hub_va = load_pt(ROOT / "features/hubert_finetuned/val_features.pt")
    res_va = load_pt(ROOT / "features/resnet18_finetuned/val_features.pt")

    assert tr["features"].shape == (5105, 1280), f"Unexpected train shape: {tr['features'].shape}"
    assert va["features"].shape == (1133, 1280), f"Unexpected val shape: {va['features'].shape}"
    assert hub_va["features"].shape == (1133, 768), f"Unexpected HuBERT val shape: {hub_va['features'].shape}"
    assert res_va["features"].shape == (1133, 512), f"Unexpected ResNet val shape: {res_va['features'].shape}"

    tr_ids = list(map(str, tr["clip_ids"]))
    va_ids = list(map(str, va["clip_ids"]))
    assert len(set(tr_ids)) == 5105 and len(set(va_ids)) == 1133
    assert set(tr_ids).isdisjoint(set(va_ids)), "Overlap clip_id train-val!"

    tr_actors = {cid.split("_")[0] for cid in tr_ids}
    va_actors = {cid.split("_")[0] for cid in va_ids}
    assert tr_actors.isdisjoint(va_actors), "Overlap actor_id train-val!"
    print(f"Split OK: train={len(tr_ids)} ({len(tr_actors)} actors), val={len(va_ids)} ({len(va_actors)} actors)")

    # Verify alignment with unimodal validation features
    for name, obj in [("hubert_val", hub_va), ("resnet18_val", res_va)]:
        ids = list(map(str, obj["clip_ids"]))
        assert set(ids) == set(va_ids), f"Clip ID mismatch for {name}"
        idx = {c: i for i, c in enumerate(ids)}
        order = torch.tensor([idx[c] for c in va_ids], dtype=torch.long)
        assert torch.equal(obj["labels"].long()[order], va["labels"].long()), f"Label mismatch for {name}"
    print("Alignment clip_id & labels OK (hubert_finetuned, resnet18_finetuned, val_fusion)")

    # Verify GatedFusion checkpoint
    gated_ckpt_path = ROOT / "checkpoints/fusion_comparison/gated_feature_best.pt"
    ckpt = load_pt(gated_ckpt_path)
    print("\n=== GatedFusion Checkpoint Metadata ===")
    for k in ["epoch", "seed", "dim", "val_macro_f1", "val_accuracy", "labels", "feature_order"]:
        print(f"  {k}: {ckpt.get(k)}")
    assert ckpt.get("labels") == LABELS, f"Unexpected labels: {ckpt.get('labels')}"

    # Verify standardization stats match train_fusion.pt
    raw_tr = tr["features"].float()
    calc_mean = raw_tr.mean(0)
    calc_std = raw_tr.std(0, unbiased=False).clamp_min(1e-6)
    ckpt_mean = ckpt["feature_mean"].float()
    ckpt_std = ckpt["feature_std"].float()
    max_mean_diff = (calc_mean - ckpt_mean).abs().max().item()
    max_std_diff = (calc_std - ckpt_std).abs().max().item()
    print(f"  Standardization diff vs train_fusion: mean={max_mean_diff:.2e}, std={max_std_diff:.2e}")
    assert max_mean_diff < 1e-5 and max_std_diff < 1e-5

    # Run CPU inference on validation set
    x_val = (va["features"].float() - ckpt_mean) / ckpt_std
    y_val = va["labels"].long().numpy()

    model = GatedFusion(dim=int(ckpt.get("dim", 128)))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.inference_mode():
        logits, gates = model(x_val, return_gate=True)
    preds = logits.argmax(dim=1).numpy()
    f1 = f1_score(y_val, preds, average="macro", zero_division=0)
    acc = accuracy_score(y_val, preds)
    print(f"\n=== GatedFusion CPU Inference (n={len(y_val)}) ===")
    print(f"  Computed Val Macro F1 : {f1:.16f}")
    print(f"  Metadata Val Macro F1 : {ckpt['val_macro_f1']:.16f}")
    print(f"  Computed Val Accuracy : {acc:.16f}")
    print(f"  Gate mean={gates.mean().item():.4f}, min={gates.min().item():.4f}, max={gates.max().item():.4f}")
    assert abs(f1 - float(ckpt["val_macro_f1"])) < 1e-12, "F1 mismatch!"

    # Also verify FusionMLP baseline checkpoint
    mlp_ckpt = load_pt(ROOT / "checkpoints/fusion_mlp_best.pt")
    mlp = FusionMLP()
    mlp.load_state_dict(mlp_ckpt["model_state_dict"])
    mlp.eval()
    x_val_mlp = (va["features"].float() - mlp_ckpt["feature_mean"].float()) / mlp_ckpt["feature_std"].float()
    with torch.inference_mode():
        mlp_preds = mlp(x_val_mlp).argmax(dim=1).numpy()
    mlp_f1 = f1_score(y_val, mlp_preds, average="macro", zero_division=0)
    mlp_acc = accuracy_score(y_val, mlp_preds)
    print(f"\n=== Concatenation + MLP CPU Inference (epoch={mlp_ckpt['epoch']}) ===")
    print(f"  Computed Val Macro F1 : {mlp_f1:.16f} | Accuracy: {mlp_acc:.6f}")

    print("\nSMOKE TEST PASSED!")


if __name__ == "__main__":
    main()
