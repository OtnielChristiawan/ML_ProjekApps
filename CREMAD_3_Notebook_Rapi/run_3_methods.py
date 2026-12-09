import json, random, time, copy
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

ROOT = Path('CREMAD-Fusion-Project')
OUT = Path('fusion_comparison_local'); OUT.mkdir(exist_ok=True)
LABELS = ['Angry','Disgust','Fear','Happy','Neutral','Sad']
DEVICE = torch.device('cpu')

def load(p): return torch.load(p, map_location='cpu', weights_only=False)

tr = load(ROOT/'features/fusion/train_fusion.pt')
va = load(ROOT/'features/fusion/val_fusion.pt')
y_tr = tr['labels'].long(); y_va = va['labels'].long()

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

# ---------- Method A: Concatenation + MLP (existing checkpoint, no retrain) ----------
class FusionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(1280,256),nn.ReLU(),nn.Dropout(0.35),
            nn.Linear(256,64),nn.ReLU(),nn.Dropout(0.25),nn.Linear(64,6))
    def forward(self,x): return self.network(x)

ck = load(ROOT/'checkpoints/fusion_mlp_best.pt')
mA = FusionMLP(); mA.load_state_dict(ck['model_state_dict']); mA.eval()
mean, std = ck['feature_mean'].float(), ck['feature_std'].float()
x_va = (va['features'].float()-mean)/std
with torch.inference_mode(): lA = mA(x_va)
pA = lA.argmax(1).numpy()
f1A = f1_score(y_va.numpy(), pA, average='macro', zero_division=0)
accA = accuracy_score(y_va.numpy(), pA)
nA = sum(p.numel() for p in mA.parameters())
print(f'A concat+MLP  epoch={ck["epoch"]}  F1={f1A:.6f} acc={accA:.6f} params={nA}')

# ---------- Method B: Weighted Late Fusion ----------
def aligned_logits(path, reference):
    obj = load(path); ids = list(map(str, obj['clip_ids']))
    ref_ids = list(map(str, reference['clip_ids']))
    assert set(ids) == set(ref_ids)
    index = {c:i for i,c in enumerate(ids)}
    order = torch.tensor([index[c] for c in ref_ids])
    assert torch.equal(obj['labels'].long()[order], reference['labels'].long())
    return obj['logits'].float()[order], [order, ref_ids]

# train-side logits for honest alpha search
def logits_for(split, sub):
    o = load(ROOT/f'features/{sub}/{"train" if split=="train" else "val"}_features.pt')
    return o['logits'].float(), o['labels'].long()

def align_by_clip(split, sub, reference_ids):
    o = load(ROOT/f'features/{sub}/{split}_features.pt')
    ids = list(map(str, o['clip_ids']))
    index = {c:i for i,c in enumerate(ids)}
    order = torch.tensor([index[c] for c in reference_ids])
    assert torch.equal(o['labels'].long()[order], y_tr if split=='train' else y_va)
    return o['logits'].float()[order]

tr_ids = list(map(str, tr['clip_ids'])); va_ids = list(map(str, va['clip_ids']))
LA_tr = align_by_clip('train','hubert_finetuned',tr_ids);  LV_tr = align_by_clip('train','resnet18_finetuned',tr_ids)
LA_va = align_by_clip('val','hubert_finetuned',va_ids);    LV_va = align_by_clip('val','resnet18_finetuned',va_ids)
pa_tr, pv_tr = torch.softmax(LA_tr,1), torch.softmax(LV_tr,1)
pa_va, pv_va = torch.softmax(LA_va,1), torch.softmax(LV_va,1)
print('HuBERT  val F1:', round(f1_score(y_va.numpy(), pa_va.argmax(1).numpy(), average='macro'),6))
print('ResNet val F1:', round(f1_score(y_va.numpy(), pv_va.argmax(1).numpy(), average='macro'),6))

grid = np.linspace(0,1,41)
f1_tr_alpha = [f1_score(y_tr.numpy(), (a*pa_tr+(1-a)*pv_tr).argmax(1).numpy(), average='macro', zero_division=0) for a in grid]
f1_va_alpha = [f1_score(y_va.numpy(), (a*pa_va+(1-a)*pv_va).argmax(1).numpy(), average='macro', zero_division=0) for a in grid]
acc_va_alpha = [accuracy_score(y_va.numpy(), (a*pa_va+(1-a)*pv_va).argmax(1).numpy()) for a in grid]
rows = pd.DataFrame({'audio_weight':grid,'f1_train':f1_tr_alpha,'f1_val':f1_va_alpha,'acc_val':acc_va_alpha})
rows.to_csv(OUT/'weighted_alpha_search.csv', index=False)

def pick(df, f1col):
    return df.sort_values([f1col,'acc_val' if f1col=='f1_val' else 'f1_val'],
                          ascending=[False,False]).iloc[0]
best_tr = pick(rows,'f1_train')
best_va = pick(rows,'f1_val')
alpha_tr = best_tr['audio_weight']; alpha_va = best_va['audio_weight']
predB_tr = (alpha_tr*pa_tr+(1-alpha_tr)*pv_tr).argmax(1).numpy()
predB_va = (alpha_va*pa_va+(1-alpha_va)*pv_va).argmax(1).numpy()
f1B = f1_score(y_va.numpy(), predB_va, average='macro', zero_division=0)
accB = accuracy_score(y_va.numpy(), predB_va)
f1B_tr = f1_score(y_va.numpy(), (alpha_tr*pa_va+(1-alpha_tr)*pv_va).argmax(1).numpy(), average='macro', zero_division=0)
print(f'B weighted  alpha(searched on TRAIN)={alpha_tr:.3f} -> val F1={f1B_tr:.6f}')
print(f'B weighted  alpha(searched on VAL)  ={alpha_va:.3f} -> val F1={f1B:.6f} acc={accB:.6f} params=0')

# ---------- Method C: Gated Feature Fusion ----------
class GatedFusion(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.audio_proj = nn.Sequential(nn.Linear(768,dim),nn.LayerNorm(dim),nn.ReLU())
        self.visual_proj = nn.Sequential(nn.Linear(512,dim),nn.LayerNorm(dim),nn.ReLU())
        self.gate = nn.Linear(dim*2, dim)
        self.classifier = nn.Sequential(nn.Linear(dim,64),nn.ReLU(),nn.Dropout(0.35),nn.Linear(64,6))
    def forward(self, x, return_gate=False):
        a = self.audio_proj(x[:,:768]); v = self.visual_proj(x[:,768:])
        g = torch.sigmoid(self.gate(torch.cat([a,v],1)))
        fused = g*a + (1-g)*v
        out = self.classifier(fused)
        return (out,g) if return_gate else out

raw_tr = tr['features'].float()
mean_g = raw_tr.mean(0); std_g = raw_tr.std(0, unbiased=False).clamp_min(1e-6)
x_tr_g = (raw_tr-mean_g)/std_g; x_va_g = (va['features'].float()-mean_g)/std_g

def train_gated(seed, EPOCHS=60, PATIENCE=10, BS=128, LR=5e-4, WD=1e-3):
    set_seed(seed)
    net = GatedFusion()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    lossf = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(x_tr_g, y_tr), batch_size=BS, shuffle=True, generator=g)
    best_f1=-1; best_ep=0; wait=0; hist=[]; best_state=None
    for ep in range(1, EPOCHS+1):
        net.train(); rl=0.0; n=0
        for xb,yb in loader:
            opt.zero_grad(set_to_none=True)
            out = net(xb); loss = lossf(out,yb); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step()
            rl += loss.item()*len(yb); n += len(yb)
        net.eval()
        with torch.inference_mode():
            pr = net(x_va_g).argmax(1).numpy()
        f1 = f1_score(y_va.numpy(), pr, average='macro', zero_division=0)
        acc = accuracy_score(y_va.numpy(), pr)
        hist.append({'epoch':ep,'train_loss':rl/n,'val_macro_f1':f1,'val_accuracy':acc})
        if f1 > best_f1 + 1e-6:
            best_f1=f1; best_ep=ep; wait=0; best_state=copy.deepcopy(net.state_dict())
        else:
            wait+=1
        if wait>=PATIENCE: break
    net.load_state_dict(best_state); net.eval()
    with torch.inference_mode():
        lg, gvals = net(x_va_g, return_gate=True)
    pr = lg.argmax(1).numpy()
    return {'seed':seed,'best_epoch':best_ep,'f1':f1_score(y_va.numpy(),pr,average='macro',zero_division=0),
            'acc':accuracy_score(y_va.numpy(),pr),'hist':pd.DataFrame(hist),'pred':pr,
            'gate_mean':gvals.mean(0).numpy(),'params':sum(p.numel() for p in net.parameters()),
            'state':best_state}

t0=time.perf_counter()
runs = [train_gated(s) for s in [42, 43, 44, 45, 46]]
print('gated train seconds:', round(time.perf_counter()-t0,1))
f1C_runs = [r['f1'] for r in runs]
print('C gated seeds:', [(r['seed'], r['best_epoch'], round(r['f1'],6)) for r in runs])
print('C gated mean F1:', round(float(np.mean(f1C_runs)),6), 'std:', round(float(np.std(f1C_runs,ddof=1)),6))
r42 = runs[0]
f1C, accC, nC = r42['f1'], r42['acc'], r42['params']
predC = r42['pred']
r42['hist'].to_csv(OUT/'gated_history_seed42.csv', index=False)
torch.save({'model_state_dict':r42['state'],'feature_mean':mean_g,'feature_std':std_g,
            'epoch':r42['best_epoch'],'val_macro_f1':f1C,'val_accuracy':accC,'seed':42,'dim':128,
            'feature_order':'hubert_768_then_resnet18_512','labels':LABELS}, OUT/'gated_feature_best.pt')

# ---------- comparison ----------
comparison = pd.DataFrame([
 {'method':'Concatenation + MLP','fusion_type':'Feature-level','val_macro_f1':f1A,'val_accuracy':accA,'trainable_fusion_params':nA,'best_epoch':f'checkpoint e{ck["epoch"]}','audio_weight':np.nan},
 {'method':'Weighted Late Fusion','fusion_type':'Decision-level','val_macro_f1':f1B,'val_accuracy':accB,'trainable_fusion_params':0,'best_epoch':'weight search (val)','audio_weight':alpha_va},
 {'method':'Gated Feature Fusion','fusion_type':'Feature-level','val_macro_f1':f1C,'val_accuracy':accC,'trainable_fusion_params':nC,'best_epoch':r42['best_epoch'],'audio_weight':np.nan},
]).sort_values(['val_macro_f1','val_accuracy'], ascending=False).reset_index(drop=True)
comparison.to_csv(OUT/'fusion_3_methods_comparison.csv', index=False)
print(comparison.to_string())

full = pd.DataFrame({'clip_id':va_ids,'true':[LABELS[int(x)] for x in y_va],
                      'concat_mlp':[LABELS[int(x)] for x in pA],
                      'weighted_late':[LABELS[int(x)] for x in predB_va],
                      'weighted_late_alpha_from_train':[LABELS[int(x)] for x in (alpha_tr*pa_va+(1-alpha_tr)*pv_va).argmax(1).numpy()],
                      'gated_feature':[LABELS[int(x)] for x in predC]})
full.to_csv(OUT/'val_predictions_all_methods.csv', index=False)
for name, p in [('concat_mlp',pA),('weighted_late',predB_va),('gated_feature',predC)]:
    print('\n===',name,'===')
    print(classification_report(y_va.numpy(), p, labels=list(range(6)), target_names=LABELS, zero_division=0))
    print(confusion_matrix(y_va.numpy(), p, labels=list(range(6))))

# agreement between methods
print('agree concat vs gated:', float((pA==predC).mean()))
print('agree concat vs weighted:', float((pA==predB_va).mean()))
print('gate mean per dim (seed42):', np.round(r42['gate_mean'],3))
json.dump({'alpha_train':float(alpha_tr),'alpha_val':float(alpha_va),
           'f1_weighted_alpha_train':float(f1B_tr),'f1_weighted_alpha_val':float(f1B),
           'f1_concat':float(f1A),'f1_gated_seed42':float(f1C),
           'gated_f1_mean':float(np.mean(f1C_runs)),'gated_f1_std':float(np.std(f1C_runs,ddof=1)),
           'baseline_ckpt_epoch':ck['epoch'],'baseline_ckpt_f1':ck['val_macro_f1']},
          open(OUT/'summary.json','w'), indent=2)
