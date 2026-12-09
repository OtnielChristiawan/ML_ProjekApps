import json, random, time, copy
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score

ROOT = Path('CREMAD-Fusion-Project')
OUT = Path('fusion_comparison_local')
LABELS = ['Angry','Disgust','Fear','Happy','Neutral','Sad']
def load(p): return torch.load(p, map_location='cpu', weights_only=False)
tr = load(ROOT/'features/fusion/train_fusion.pt'); va = load(ROOT/'features/fusion/val_fusion.pt')
y_tr = tr['labels'].long(); y_va = va['labels'].long()
def set_seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)

class FusionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(1280,256),nn.ReLU(),nn.Dropout(0.35),
            nn.Linear(256,64),nn.ReLU(),nn.Dropout(0.25),nn.Linear(64,6))
    def forward(self,x): return self.network(x)

raw_tr = tr['features'].float()
mean = raw_tr.mean(0); std = raw_tr.std(0, unbiased=False).clamp_min(1e-6)
x_tr = (raw_tr-mean)/std; x_va = (va['features'].float()-mean)/std

# LR 1e-3 / max epoch 60 = setting checkpoint baseline historis (angka headline).
# Bandingkan dengan concat_matched_lr5e-4.csv (LR 5e-4 / max epoch 50 = identik dengan gated).
def run(seed, EPOCHS=60, PATIENCE=10, BS=128, LR=1e-3, WD=1e-3):
    set_seed(seed); net = FusionMLP()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    lossf = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(x_tr,y_tr), batch_size=BS, shuffle=True, generator=g)
    best_f1=-1; best_ep=0; wait=0; hist=[]; best_state=None
    for ep in range(1,EPOCHS+1):
        net.train(); rl=0.0; n=0
        for xb,yb in loader:
            opt.zero_grad(set_to_none=True); out=net(xb); l=lossf(out,yb); l.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step(); rl+=l.item()*len(yb); n+=len(yb)
        net.eval()
        with torch.inference_mode(): pr=net(x_va).argmax(1).numpy()
        f1=f1_score(y_va.numpy(),pr,average='macro',zero_division=0)
        hist.append({'epoch':ep,'train_loss':rl/n,'val_macro_f1':f1})
        if f1>best_f1+1e-6: best_f1=f1; best_ep=ep; wait=0; best_state=copy.deepcopy(net.state_dict())
        else: wait+=1
        if wait>=PATIENCE: break
    net.load_state_dict(best_state); net.eval()
    with torch.inference_mode(): pr=net(x_va).argmax(1).numpy()
    return {'seed':seed,'best_epoch':best_ep,'f1':f1_score(y_va.numpy(),pr,average='macro',zero_division=0),
            'acc':accuracy_score(y_va.numpy(),pr),'pred':pr,'hist':pd.DataFrame(hist)}

t0=time.perf_counter()
runs=[run(s) for s in [42,43,44,45,46]]
print('concat retrain seconds:', round(time.perf_counter()-t0,1))
f1s=[r['f1'] for r in runs]
for r in runs: print(' concat seed',r['seed'],'best_ep',r['best_epoch'],'F1',round(r['f1'],6),'acc',round(r['acc'],6))
print('CONCAT retrain mean F1:', round(float(np.mean(f1s)),6), 'std:', round(float(np.std(f1s,ddof=1)),6))

# also: HuBERT/ResNet single-model F1 from stored logits (recheck vs Progress MD)
def align(split, sub, ref_ids):
    o = load(ROOT/f'features/{sub}/{split}_features.pt'); ids=list(map(str,o['clip_ids']))
    idx={c:i for i,c in enumerate(ids)}
    order=torch.tensor([idx[c] for c in ref_ids])
    return o['logits'].float()[order]
tr_ids=list(map(str,tr['clip_ids'])); va_ids=list(map(str,va['clip_ids']))
for name, sub in [('HuBERT','hubert_finetuned'),('ResNet-18','resnet18_finetuned')]:
    lt = align('train',sub,tr_ids); lv = align('val',sub,va_ids)
    pt = torch.softmax(lt,1).argmax(1).numpy(); pv = torch.softmax(lv,1).argmax(1).numpy()
    print(f'{name}: train F1 {f1_score(y_tr.numpy(),pt,average="macro",zero_division=0):.6f} | val F1 {f1_score(y_va.numpy(),pv,average="macro",zero_division=0):.6f}')

# weighted fusion alpha grid curve detail
pa = torch.softmax(align('val','hubert_finetuned',va_ids),1); pv = torch.softmax(align('val','resnet18_finetuned',va_ids),1)
pat = torch.softmax(align('train','hubert_finetuned',tr_ids),1); pvt = torch.softmax(align('train','resnet18_finetuned',tr_ids),1)
rows=[]
for a in np.linspace(0,1,41):
    rows.append({'alpha':round(float(a),3),
                 'f1_val':f1_score(y_va.numpy(),(a*pa+(1-a)*pv).argmax(1).numpy(),average='macro',zero_division=0),
                 'f1_train':f1_score(y_tr.numpy(),(a*pat+(1-a)*pvt).argmax(1).numpy(),average='macro',zero_division=0)})
df=pd.DataFrame(rows); df.to_csv(OUT/'weighted_alpha_curve.csv',index=False)
print(df.to_string(index=False))
json.dump({'concat_retrain_f1_mean':float(np.mean(f1s)),'concat_retrain_f1_std':float(np.std(f1s,ddof=1)),
           'per_seed':[{'seed':r['seed'],'epoch':r['best_epoch'],'f1':r['f1'],'acc':r['acc']} for r in runs]},
          open(OUT/'concat_retrain_summary.json','w'), indent=2)
