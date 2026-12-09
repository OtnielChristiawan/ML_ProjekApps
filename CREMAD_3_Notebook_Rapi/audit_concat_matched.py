"""Concat MLP pada LR 5e-4 (sama dengan gated), per-seed, resume-able."""
import sys, random, copy, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score

ROOT = Path('CREMAD-Fusion-Project')
OUT = Path('audit'); OUT.mkdir(exist_ok=True)
CSV = OUT/'concat_matched_lr5e-4.csv'
def load(p): return torch.load(p, map_location='cpu', weights_only=False)
tr = load(ROOT/'features/fusion/train_fusion.pt'); va = load(ROOT/'features/fusion/val_fusion.pt')
y_tr, y_va = tr['labels'].long(), va['labels'].long()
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

def run(seed, LR=5e-4, EPOCHS=50, PATIENCE=10, BS=128, WD=1e-3):
    set_seed(seed); net = FusionMLP()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    lossf = nn.CrossEntropyLoss(); g = torch.Generator().manual_seed(seed)
    dl = DataLoader(TensorDataset(x_tr,y_tr), batch_size=BS, shuffle=True, generator=g)
    best_f1=-1; best_ep=0; wait=0; best_state=None
    for ep in range(1, EPOCHS+1):
        net.train()
        for xb,yb in dl:
            opt.zero_grad(set_to_none=True); out=net(xb); l=lossf(out,yb); l.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step()
        net.eval()
        with torch.inference_mode(): pr=net(x_va).argmax(1).numpy()
        f1=f1_score(y_va.numpy(),pr,average='macro',zero_division=0)
        if f1>best_f1+1e-6: best_f1=f1; best_ep=ep; wait=0; best_state=copy.deepcopy(net.state_dict())
        else: wait+=1
        if wait>=PATIENCE: break
    net.load_state_dict(best_state); net.eval()
    with torch.inference_mode(): pr=net(x_va).argmax(1).numpy()
    return {'seed':seed,'lr':LR,'max_epochs':EPOCHS,'best_epoch':best_ep,
            'val_macro_f1':float(f1_score(y_va.numpy(),pr,average='macro',zero_division=0)),
            'val_accuracy':float(accuracy_score(y_va.numpy(),pr))}

done = set()
if CSV.exists():
    done = set(pd.read_csv(CSV)['seed'].tolist())
for seed in [int(a) for a in sys.argv[1:]]:
    if seed in done:
        print('seed',seed,'already done, skip'); continue
    r = run(seed)
    df = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame()
    df = pd.concat([df, pd.DataFrame([r])], ignore_index=True)
    df.to_csv(CSV, index=False)
    print('seed',seed,'epoch',r['best_epoch'],'F1 %.6f'%r['val_macro_f1'],flush=True)
print('done seeds:', sorted(done))
