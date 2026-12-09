"""Kumpulkan semua artefak hasil eksperimen tiga metode ke dalam satu ZIP untuk dikirim."""
import hashlib, json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

BASE = Path('/home/thufail/ProjectML/CREMAD_3_Notebook_Rapi')
OUT = BASE/'cremad_fusion_3_methods_results.zip'

items = []

# 1. Notebook yang sudah dieksekusi (output tertanam)
items.append(('notebook/03_Multimodal_Fusion_EXECUTED.ipynb', BASE/'03_Multimodal_Fusion_EXECUTED.ipynb'))
items.append(('notebook/03_Multimodal_Fusion.ipynb', BASE/'03_Multimodal_Fusion.ipynb'))
items.append(('notebook/Progress ML.md', BASE/'Progress ML.md'))
items.append(('scripts/run_3_methods.py', BASE/'run_3_methods.py'))
items.append(('scripts/run_concat_retrain.py', BASE/'run_concat_retrain.py'))
items.append(('scripts/audit_check.py', BASE/'audit_check.py'))
items.append(('scripts/audit_concat_matched.py', BASE/'audit_concat_matched.py'))

# 2. Checkpoint
items.append(('checkpoints/gated_feature_best.pt', BASE/'CREMAD-Fusion-Project/checkpoints/fusion_comparison/gated_feature_best.pt'))
items.append(('checkpoints/fusion_mlp_best.pt (baseline concat, TIDAK ditimpa)', BASE/'CREMAD-Fusion-Project/checkpoints/fusion_mlp_best.pt'))

# 3. Tabel per seed, alpha, history, prediksi
for rel in ['fusion_3_methods_comparison.csv','gated_multiseed_summary.csv','gated_multiseed_history.csv',
            'gated_training_history.csv','weighted_search_validation.csv','weighted_search_train.csv',
            'fusion_3_methods_val_predictions.csv','fusion_comparison.png',
            'confusion_concatenation_mlp.png','confusion_weighted_late.png','confusion_gated_feature.png']:
    items.append((f'evaluations/{rel}', BASE/'CREMAD-Fusion-Project/evaluations/fusion_comparison'/rel))

# 4. Baseline concat history + predictions
items.append(('evaluations/fusion_mlp_history.csv', BASE/'CREMAD-Fusion-Project/evaluations/fusion_mlp_history.csv'))
items.append(('evaluations/fusion_mlp_val_predictions.csv', BASE/'CREMAD-Fusion-Project/evaluations/fusion_mlp_val_predictions.csv'))

# 5. Manifest split
for split in ['train_kaggle.csv','val_kaggle.csv','test_kaggle.csv']:
    items.append((f'manifests/{split}', BASE/'CREMAD-Audio-Project/manifests'/split))

# 6. Audit + perbandingan protokol sama
for rel in ['audit_findings.json','matched_protocol_comparison.csv','matched_protocol_summary.json',
            'matched_protocol_summary.csv','concat_matched_lr5e-4.csv','audit_report.md']:
    items.append((f'audit/{rel}', BASE/'audit'/rel))

# Manifest ditulis DULU tanpa hash dirinya sendiri, lalu dimasukkan ke ZIP.
# Kalau manifest ikut di-hash, isinya selalu basi karena hash tidak bisa menghitung hash dirinya.
manifest = []
for arc, src in items:
    if not src.exists():
        manifest.append({'path': arc, 'status': 'MISSING', 'source': str(src)})
        continue
    data = src.read_bytes()
    manifest.append({'path': arc, 'status': 'ok', 'bytes': len(data),
                     'sha256': hashlib.sha256(data).hexdigest()[:16],
                     'source': str(src.relative_to(BASE))})

manifest_doc = {'created':'2026-12-02',
                'methods':['Concatenation + MLP','Weighted Late Fusion','Gated Feature Fusion'],
                'split':{'train':5105,'val':1133,'test':1140,'type':'speaker-independent'},
                'final_model':'Gated Feature Fusion, seed 42, epoch 5 (checkpoints/gated_feature_best.pt)',
                'note':'sha256 untuk audit/MANIFEST.json tidak dicantumkan karena mustahil menghitung hash dirinya sendiri.',
                'files':manifest}
mp = BASE/'audit'/'MANIFEST.json'
mp.write_text(json.dumps(manifest_doc, indent=2))

with ZipFile(OUT, 'w', ZIP_DEFLATED) as z:
    for arc, src in items:
        if not src.exists():
            continue
        z.write(src, arc)
    z.write(mp, 'audit/MANIFEST.json')

print('ZIP:', OUT, round(OUT.stat().st_size/1024**2, 2), 'MB')
for m in manifest:
    print(' ', m['status'], m['path'], m.get('bytes',''))
