"""Audit lima poin terhadap artefak nyata, bukan kesimpulan tertulis."""
import json, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch

BASE = Path('/home/thufail/ProjectML/CREMAD_3_Notebook_Rapi')
ROOT = BASE/'CREMAD-Fusion-Project'
OUT = BASE/'audit'; OUT.mkdir(exist_ok=True)
def load(p): return torch.load(p, map_location='cpu', weights_only=False)
findings = []
def F(poin, status, bukti):
    findings.append({'poin':poin,'status':status,'bukti':bukti})

tr = load(ROOT/'features/fusion/train_fusion.pt')
va = load(ROOT/'features/fusion/val_fusion.pt')
y_tr, y_va = tr['labels'].long(), va['labels'].long()
tr_ids, va_ids = list(map(str,tr['clip_ids'])), list(map(str,va['clip_ids']))

# ---------- POIN 1: lima seed memakai split & protokol sama ----------
ht = pd.read_csv(ROOT/'evaluations/fusion_mlp_history.csv')
gm = pd.read_csv(ROOT/'evaluations/fusion_comparison/gated_multiseed_history.csv')
res = {'train_n':len(tr_ids),'val_n':len(va_ids),
       'train_unique':len(set(tr_ids)),'val_unique':len(set(va_ids)),
       'split_overlap':len(set(tr_ids)&set(va_ids))}
tr_actors = {c.split('_')[0] for c in tr_ids}
va_actors = {c.split('_')[0] for c in va_ids}
res['actor_overlap'] = len(tr_actors & va_actors)
res['train_actors']=len(tr_actors); res['val_actors']=len(va_actors)
# label distribution identical per split?
res['label_dist_train'] = torch.bincount(y_tr,minlength=6).tolist()
res['label_dist_val'] = torch.bincount(y_va,minlength=6).tolist()
# gate multiseed covers which seeds
res['gated_seeds'] = sorted(gm['seed'].unique().tolist())
res['gated_epochs_per_seed'] = gm.groupby('seed')['epoch'].max().to_dict()
# concat history covers which seeds
res['concat_history_rows'] = len(ht)
res['concat_history_epoch_max'] = int(ht['epoch'].max())
F('1. Lima seed split & protokol sama',
  'PERLU PEMERIKSAAN',
  {'split':res,
   'catatan':'fusion_mlp_history.csv hanya punya kolom tanpa seed; tidak bisa prove seed 42-46 dari file itu',
   'gated_history_cols':list(gm.columns)})

# ---------- POIN 2: gated vs concat dibandingkan konsisten ----------
# check both use same normalization source & same split
ck = load(ROOT/'checkpoints/fusion_mlp_best.pt')
gck = load(OUT/'..'/'CREMAD-Fusion-Project'/'evaluations'/'fusion_comparison'/'gated_multiseed_summary.csv') if False else None
gated_ckpt_path = ROOT/'checkpoints/fusion_comparison/gated_feature_best.pt'
gk = load(gated_ckpt_path) if gated_ckpt_path.exists() else None
cmp2 = {'concat_ckpt_epoch':ck['epoch'],'concat_ckpt_f1':ck['val_macro_f1'],
        'concat_feature_mean_sum':float(ck['feature_mean'].sum()),
        'concat_feature_std_sum':float(ck['feature_std'].sum())}
if gk:
    cmp2['gated_ckpt_epoch']=gk['epoch']; cmp2['gated_ckpt_f1']=gk['val_macro_f1']
    cmp2['gated_seed']=gk.get('seed'); cmp2['gated_dim']=gk.get('dim')
    cmp2['gated_feature_mean_sum']=float(gk['feature_mean'].sum())
    cmp2['gated_feature_std_sum']=float(gk['feature_std'].sum())
    cmp2['mean_identical']=bool(torch.allclose(ck['feature_mean'],gk['feature_mean'],atol=1e-5))
    cmp2['std_identical']=bool(torch.allclose(ck['feature_std'],gk['feature_std'],atol=1e-5))
F('2. Gated vs Concat konsisten',
  'PERLU PEMERIKSAAN', cmp2)

# ---------- POIN 3: checkpoint lama beda dengan log Kaggle ----------
import csv
hist_max = ht.loc[ht['val_macro_f1'].idxmax()]
F('3. Checkpoint lama vs log',
  'TERPERIKSA',
  {'ckpt_epoch':ck['epoch'],'ckpt_val_f1':ck['val_macro_f1'],
   'history_best_epoch':int(hist_max['epoch']),'history_best_f1':float(hist_max['val_macro_f1']),
   'history_max_epoch':int(ht['epoch'].max()),
   'doc_old_claim':0.7188705390,
   'claim_reproducible':bool(abs(float(hist_max['val_macro_f1'])-0.7188705390)<1e-7),
   'epoch7_in_history':float(ht.loc[ht['epoch']==7,'val_macro_f1'].iloc[0]) if 7 in set(ht['epoch']) else None})

# ---------- POIN 4: gate mekanisme sesuai laporan ----------
if gk:
    class GatedFusion(torch.nn.Module):
        def __init__(self,dim=128):
            super().__init__()
            self.audio_proj=torch.nn.Sequential(torch.nn.Linear(768,dim),torch.nn.LayerNorm(dim),torch.nn.ReLU())
            self.visual_proj=torch.nn.Sequential(torch.nn.Linear(512,dim),torch.nn.LayerNorm(dim),torch.nn.ReLU())
            self.gate=torch.nn.Linear(dim*2,dim)
            self.classifier=torch.nn.Sequential(torch.nn.Linear(dim,64),torch.nn.ReLU(),torch.nn.Dropout(0.35),torch.nn.Linear(64,6))
        def forward(self,x,return_gate=False):
            a=self.audio_proj(x[:,:768]); v=self.visual_proj(x[:,768:])
            g=torch.sigmoid(self.gate(torch.cat([a,v],1)))
            out=self.classifier(g*a+(1-g)*v)
            return (out,g) if return_gate else out
    net=GatedFusion(); net.load_state_dict(gk['model_state_dict']); net.eval()
    x=(va['features'].float()-gk['feature_mean'].float())/gk['feature_std'].float()
    with torch.inference_mode(): _,g=net(x,return_gate=True)
    gm_=g.mean(0).numpy()
    info={'gate_min':float(gm_.min()),'gate_max':float(gm_.max()),'gate_mean':float(gm_.mean()),
          'dims_audio_dom_gt075':int((gm_>0.75).sum()),'dims_visual_dom_lt025':int((gm_<0.25).sum()),
          'dims_mid':int(((gm_>=0.25)&(gm_<=0.75)).sum()),
          'per_sample_std_mean':float(g.std(1).mean()),
          'gate_is_constant_per_dim':bool(gm_.std()<1e-9)}
    # is gate actually used? ablation: force gate to all-ones (audio only) and all-zeros (visual only)
    def eval_with_gate(mode):
        net.eval()
        with torch.inference_mode():
            a=net.audio_proj(x[:,:768]); v=net.visual_proj(x[:,768:])
            if mode=='audio': gg=torch.ones_like(a)
            elif mode=='visual': gg=torch.zeros_like(a)
            else:
                gg=torch.sigmoid(net.gate(torch.cat([a,v],1)))
            fused=gg*a+(1-gg)*v
            pr=net.classifier(fused).argmax(1).numpy()
        from sklearn.metrics import f1_score
        return float(f1_score(y_va.numpy(),pr,average='macro',zero_division=0))
    info['f1_with_learned_gate']=eval_with_gate('learned')
    info['f1_gate_forced_audio']=eval_with_gate('audio')
    info['f1_gate_forced_visual']=eval_with_gate('visual')
    info['gate_is_informative']=bool(info['f1_with_learned_gate']>max(info['f1_gate_forced_audio'],info['f1_gate_forced_visual']))
    F('4. Mekanisme gate sesuai laporan','TERPERIKSA',info)

# ---------- POIN 5: model gated untuk test ditetapkan jelas ----------
paths = {
 'gated_feature_best.pt (notebook, seed 42)': ROOT/'checkpoints/fusion_comparison/gated_feature_best.pt',
 'gated_feature_best.pt (script lokal)': BASE/'fusion_comparison_local/gated_feature_best.pt',
}
p5={'candidates':{k:{'exists':v.exists(),'size':v.stat().st_size if v.exists() else None} for k,v in paths.items()}}
if paths['gated_feature_best.pt (notebook, seed 42)'].exists():
    a=load(paths['gated_feature_best.pt (notebook, seed 42)'])
    p5['notebook_ckpt']={'epoch':a['epoch'],'val_macro_f1':a['val_macro_f1'],'seed':a.get('seed'),'dim':a.get('dim'),
                         'has_mean_std':('feature_mean' in a and 'feature_std' in a),
                         'labels':a.get('labels'),'feature_order':a.get('feature_order')}
if paths['gated_feature_best.pt (script lokal)'].exists():
    b=load(paths['gated_feature_best.pt (script lokal)'])
    p5['script_ckpt']={'epoch':b['epoch'],'val_macro_f1':b['val_macro_f1'],'seed':b.get('seed'),'dim':b.get('dim')}
    if 'notebook_ckpt' in p5:
        p5['two_checkpoints_differ']=bool(abs(p5['notebook_ckpt']['val_macro_f1']-b['val_macro_f1'])>1e-9)
# does any doc name the chosen gated model?
doc = (BASE/'Progress ML.md').read_text()
p5['doc_names_seed42_checkpoint'] = 'gated_feature_best.pt' in doc
p5['doc_states_chosen_model'] = 'Gated Feature Fusion' in doc
F('5. Model gated untuk test ditetapkan','PERLU PEMERIKSAAN',p5)

json.dump(findings, open(OUT/'audit_findings.json','w'), indent=2, default=str)
for f in findings:
    print('\n==',f['poin'],'==',f['status'])
    print(json.dumps(f['bukti'], indent=2, default=str))
