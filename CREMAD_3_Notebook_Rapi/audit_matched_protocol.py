"""Perbandingan apples-to-apples: concat MLP dan gated fusion dengan LR, epoch, batch, patience identik."""
import json, random, copy
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score

ROOT = Path('CREMAD-Fusion-Project')
OUT = Path('audit'); OUT.mkdir(exist_ok=True)
LABELS = ['Angry','Disgust','Fear','Happy','Neutral','Sad']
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

class GatedFusion(nn.Module):
    def __init__(self,dim=128):
        super().__init__()
        self.audio_proj=nn.Sequential(nn.Linear(768,dim),nn.LayerNorm(dim),nn.ReLU())
        self.visual_proj=nn.Sequential(nn.Linear(512,dim),nn.LayerNorm(dim),nn.ReLU())
        self.gate=nn.Linear(dim*2,dim)
        self.classifier=nn.Sequential(nn.Linear(dim,64),nn.ReLU(),nn.Dropout(0.35),nn.Linear(64,6))
    def forward(self,x,return_gate=False):
        a=self.audio_proj(x[:,:768]); v=self.visual_proj(x[:,768:])
        g=torch.sigmoid(self.gate(torch.cat([a,v],1)))
        out=self.classifier(g*a+(1-g)*v)
        return (out,g) if return_gate else out

raw_tr=tr['features'].float()
mean=raw_tr.mean(0); std=raw_tr.std(0,unbiased=False).clamp_min(1e-6)
x_tr=(raw_tr-mean)/std; x_va=(va['features'].float()-mean)/std

def run(net_fn, seed, LR, EPOCHS, PATIENCE, BS=128, WD=1e-3):
    set_seed(seed); net=net_fn()
    opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=WD)
    lossf=nn.CrossEntropyLoss(); g=torch.Generator().manual_seed(seed)
    dl=DataLoader(TensorDataset(x_tr,y_tr),batch_size=BS,shuffle=True,generator=g)
    best_f1=-1; best_ep=0; wait=0; best_state=None; hist=[]
    for ep in range(1,EPOCHS+1):
        net.train(); rl=0.0; n=0
        for xb,yb in dl:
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
    return {'seed':seed,'best_epoch':best_ep,'f1':float(f1_score(y_va.numpy(),pr,average='macro',zero_division=0)),
            'acc':float(accuracy_score(y_va.numpy(),pr)),'hist':pd.DataFrame(hist)}

SEEDS=[42,43,44,45,46]
settings = {
 'LR 5e-4 (gated default, matched)': dict(LR=5e-4, EPOCHS=50, PATIENCE=10),
 'LR 1e-3 (concat default, matched)': dict(LR=1e-3, EPOCHS=60, PATIENCE=10),
}
rows=[]
for label,cfg in settings.items():
    for s in SEEDS:
        rc=run(lambda: FusionMLP(), s, **cfg)
        rg=run(lambda: GatedFusion(), s, **cfg)
        rows.append({'setting':label,'seed':s,'lr':cfg['LR'],
                     'concat_f1':rc['f1'],'concat_acc':rc['acc'],'concat_epoch':rc['best_epoch'],
                     'gated_f1':rg['f1'],'gated_acc':rg['acc'],'gated_epoch':rg['best_epoch']})
        print(label,'seed',s,'concat %.6f'%rc['f1'],'gated %.6f'%rg['f1'],flush=True)
df=pd.DataFrame(rows); df.to_csv(OUT/'matched_protocol_comparison.csv',index=False)

summary=[]
for label,cfg in settings.items():
    sub=df[df['setting']==label]
    summary.append({'setting':label,'lr':cfg['LR'],'max_epochs':cfg['EPOCHS'],'patience':cfg['PATIENCE'],
        'concat_mean':float(sub['concat_f1'].mean()),'concat_std':float(sub['concat_f1'].std(ddof=1)),
        'gated_mean':float(sub['gated_f1'].mean()),'gated_std':float(sub['gated_f1'].std(ddof=1)),
        'delta_mean':float(sub['gated_f1'].mean()-sub['concat_f1'].mean())})
sm=pd.DataFrame(summary); sm.to_csv(OUT/'matched_protocol_summary.csv',index=False)
print('\n=== MATCHED PROTOCOL ===')
print(sm.to_string(index=False))
json.dump(summary, open(OUT/'matched_protocol_summary.json','w'), indent=2)
