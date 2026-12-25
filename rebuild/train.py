"""Multi-label chest X-ray training. One script, every option a flag, every run logged to <out>/log.jsonl."""
import os, json, time, math, argparse, cv2, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
from sklearn.metrics import roc_auc_score, roc_curve
p = argparse.ArgumentParser()
p.add_argument('--meta', default='/data/nih_meta.csv'); p.add_argument('--img', default='/data/nih512')
p.add_argument('--out', required=True); p.add_argument('--model', default='efficientnet_b4')
p.add_argument('--size', type=int, default=380); p.add_argument('--bs', type=int, default=48)
p.add_argument('--epochs', type=int, default=10); p.add_argument('--lr', type=float, default=2e-4)
p.add_argument('--wd', type=float, default=1e-2); p.add_argument('--loss', default='bce')
p.add_argument('--clahe', type=int, default=0); p.add_argument('--limit', type=int, default=0)
p.add_argument('--workers', type=int, default=14); p.add_argument('--drop', type=float, default=0.3)
p.add_argument('--ema', type=float, default=0.9997); p.add_argument('--eval', default='val')
p.add_argument('--sampler', default=''); p.add_argument('--sched', default='onecycle')
p.add_argument('--head', default='linear')  # linear | query (class-specific attention head, transformer backbones only)
p.add_argument('--lld', type=float, default=1.0)  # layer-wise learning-rate decay for transformer backbones (1.0 = off)
p.add_argument('--rep', default='')  # oversample sources in training, e.g. tb=20
p.add_argument('--head_lr', type=float, default=20.0)
p.add_argument('--evalonly', type=int, default=0)  # 1: no training, only score the --init model and save predictions
p.add_argument('--init', default='')  # best.pt of an earlier run: load its averaged weights before training
p.add_argument('--exclude', default='source,image,patient,view,age,sex,split,No Finding')
a = p.parse_args()
os.makedirs(a.out, exist_ok=True); torch.backends.cudnn.benchmark = True; torch.manual_seed(42); np.random.seed(42)
M = pd.read_csv(a.meta, low_memory=False); LAB = [c for c in M.columns if c not in a.exclude.split(',')]
dev = 'cuda'
_tr = M[M.split == 'train'][LAB].values; _c = np.maximum((_tr > 0).sum(0), 1).astype(np.float32); CW = len(_tr) / (len(LAB) * _c)
CW = torch.tensor(CW / CW.mean(), dtype=torch.float32, device=dev)  # inverse-frequency class weights, mean 1 (May code)

class DS(torch.utils.data.Dataset):
    def __init__(s, df): s.f = df.image.values; s.y = df[LAB].values.astype(np.float32); s.c = None
    def __len__(s): return len(s.f)
    def __getitem__(s, i):
        im = cv2.imread(os.path.join(a.img, s.f[i]), cv2.IMREAD_GRAYSCALE)
        if im is None: im = np.zeros((a.size, a.size), np.uint8)
        if a.clahe:
            if s.c is None: s.c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            im = s.c.apply(im)
        im = cv2.resize(im, (a.size, a.size), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(im), torch.from_numpy(s.y[i])

def loader(split, train, src=None):
    df = M[M.split == split]
    if src: df = df[df.source == src]
    if train and a.rep:
        for kv in a.rep.split(','): df = pd.concat([df] + [df[df.source == kv.split('=')[0]]] * (int(kv.split('=')[1]) - 1))
    if a.limit: df = df.sample(min(a.limit, len(df)), random_state=0)
    smp = None
    if train and a.sampler == 'may':  # weight of an image = largest class weight among its positive labels
        w = np.where(df[LAB].values > 0, CW.cpu().numpy()[None, :], 0).max(1); w = np.where(w == 0, CW.min().item(), w)
        smp = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(df), replacement=True)
    return torch.utils.data.DataLoader(DS(df), batch_size=a.bs if train else a.bs * 2, shuffle=train and smp is None, sampler=smp, drop_last=train,
                                       num_workers=a.workers, pin_memory=True, persistent_workers=True)

MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
def prep(x, train):
    x = x.to(dev, non_blocking=True).float().div(255).unsqueeze(1)
    if train:  # GPU augmentation: rotation +-7 deg, scale 0.9-1.1, shift +-5 %, brightness/contrast +-10 %. No flip.
        n = x.size(0); r = (torch.rand(n, device=dev) - .5) * 2 * math.radians(7); s = 1 + (torch.rand(n, device=dev) - .5) * .2
        t = (torch.rand(n, 2, device=dev) - .5) * .2
        th = torch.stack([torch.stack([s * r.cos(), -s * r.sin(), t[:, 0]], 1), torch.stack([s * r.sin(), s * r.cos(), t[:, 1]], 1)], 1)
        x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode='zeros', align_corners=False)
        c = 1 + (torch.rand(n, 1, 1, 1, device=dev) - .5) * .2; b = (torch.rand(n, 1, 1, 1, device=dev) - .5) * .2
        x = ((x - .5) * c + .5 + b).clamp(0, 1)
    return ((x.expand(-1, 3, -1, -1) - MEAN) / STD).contiguous(memory_format=torch.channels_last)

def lossf(z, y):
    if a.loss == 'asl':  # asymmetric loss (Ridnik et al. 2021): gamma_neg 4, gamma_pos 0, probability margin 0.05 on negatives
        m = (y >= 0).float(); y = y.clamp(min=0); q = torch.sigmoid(z); qn = (1 - q + 0.05).clamp(max=1)
        l = -(y * torch.log(q.clamp(min=1e-8)) + (1 - y) * torch.log(qn.clamp(min=1e-8))) * (1 - (q * y + qn * (1 - y))).pow(4 * (1 - y))
        return (l * m).sum() / m.sum().clamp(min=1)
    if a.loss == 'may':  # FocalConfidenceBoostLoss from the May code: alpha 0.1, gamma 2, lambda_conf 0.1, inverse-frequency class weights
        m = (y >= 0).float(); y = y.clamp(min=0); q = torch.sigmoid(z).clamp(0, 1); pt = torch.where(y == 1, q, 1 - q)
        l = 0.1 * (1 - pt).pow(2) * F.binary_cross_entropy(q, y, reduction='none') * CW.unsqueeze(0) - 0.1 * torch.log(pt.pow(2) + 1e-8)
        return (l * m).sum() / m.sum().clamp(min=1)
    m = (y >= 0).float(); y = y.clamp(min=0); l = F.binary_cross_entropy_with_logits(z, y, reduction='none')  # label -1 = ignore
    if a.loss != 'bce': q = torch.sigmoid(z); l = l * (1 - (q * y + (1 - q) * (1 - y))) ** 2  # focal, gamma 2
    return (l * m).sum() / m.sum().clamp(min=1)

@torch.no_grad()
def evaluate(net, dl):
    net.eval(); P, Y = [], []
    for x, y in dl:
        with torch.autocast('cuda', dtype=torch.float16): P.append(torch.sigmoid(net(prep(x, False)).float()).cpu())
        Y.append(y)
    P = torch.cat(P).numpy(); Y = torch.cat(Y).numpy(); r = {}
    for i, l in enumerate(LAB):
        ok = Y[:, i] >= 0; y, q = Y[ok, i], P[ok, i]
        if y.sum() < 5 or y.sum() == len(y): continue
        fpr, tpr, th = roc_curve(y, q); k = int(np.argmax(tpr >= 0.90)); e = int(np.argmin(np.abs(tpr - (1 - fpr))))
        r[l] = dict(auc=float(roc_auc_score(y, q)), n_pos=int(y.sum()), spec_at_sens90=float(1 - fpr[k]),
                    thr_sens90=float(th[k]), sens_eq_spec=float((tpr[e] + 1 - fpr[e]) / 2), thr_eq=float(th[e]))
    agg = {k: float(np.mean([v[k] for v in r.values()])) for k in ['auc', 'spec_at_sens90', 'sens_eq_spec']}
    return agg, r, P, Y

class QHead(nn.Module):  # one learned query per class attends over all image tokens; each class gets its own pooled feature and classifier
    def __init__(s, d, n):
        super().__init__(); s.q = nn.Parameter(torch.randn(n, d) * .02); s.att = nn.MultiheadAttention(d, 8, batch_first=True)
        s.norm = nn.LayerNorm(d); s.w = nn.Parameter(torch.randn(n, d) * .02); s.b = nn.Parameter(torch.zeros(n))
    def forward(s, t):
        q = s.q.unsqueeze(0).expand(t.size(0), -1, -1); o, _ = s.att(q, t, t); return (s.norm(o + q) * s.w).sum(-1) + s.b
class HF(nn.Module):  # Hugging Face vision transformer (e.g. hf:microsoft/rad-dino): CLS token + mean patch token -> linear head
    def __init__(s, name, n):
        super().__init__(); from transformers import AutoModel
        s.b = AutoModel.from_pretrained(name); s.d = nn.Dropout(a.drop); s.h = QHead(s.b.config.hidden_size, n) if a.head == 'query' else nn.Linear(s.b.config.hidden_size * 2, n)
    def forward(s, x):
        o = s.b(pixel_values=x).last_hidden_state
        return s.h(s.d(o)) if a.head == 'query' else s.h(s.d(torch.cat([o[:, 0], o[:, 1:].mean(1)], 1)))
if a.model.startswith('hf:'):
    from huggingface_hub import hf_hub_download
    pc = json.load(open(hf_hub_download(a.model[3:], 'preprocessor_config.json')))
    MEAN = torch.tensor(pc['image_mean'], device=dev).view(1, 3, 1, 1); STD = torch.tensor(pc['image_std'], device=dev).view(1, 3, 1, 1)
    net = HF(a.model[3:], len(LAB)).to(dev); groups = [dict(params=net.b.parameters(), lr=a.lr), dict(params=net.h.parameters(), lr=a.lr * a.head_lr)]
    if a.lld < 1:  # top transformer block trains at a.lr, each block below at a.lld times the one above, embeddings lowest
        L = net.b.encoder.layer; ids = {id(q) for l in L for q in l.parameters()}
        groups = [dict(params=[q for q in net.b.parameters() if id(q) not in ids], lr=a.lr * a.lld ** len(L))] + [dict(params=l.parameters(), lr=a.lr * a.lld ** (len(L) - 1 - i)) for i, l in enumerate(L)] + [groups[1]]
elif a.model == 'may_b4':  # May 2026 architecture: torchvision EfficientNet-B4 (ImageNet), SiLU, average pool, two-layer head
    import torchvision
    class MayB4(nn.Module):
        def __init__(s, n):
            super().__init__(); s.features = torchvision.models.efficientnet_b4(weights=torchvision.models.EfficientNet_B4_Weights.IMAGENET1K_V1).features
            s.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(1792, 512), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(512, n))
        def forward(s, x): return s.classifier(torch.flatten(F.adaptive_avg_pool2d(F.silu(s.features(x)), 1), 1))  # logits; sigmoid is applied in the loss and in evaluation
    net = MayB4(len(LAB)).to(dev).to(memory_format=torch.channels_last); groups = [dict(params=net.parameters(), lr=a.lr)]
else:
    net = timm.create_model(a.model, pretrained=True, num_classes=len(LAB), drop_rate=a.drop).to(dev).to(memory_format=torch.channels_last)
    groups = [dict(params=net.parameters(), lr=a.lr)]
if a.init: net.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)['ema']); print('init from', a.init, flush=True)
ema = timm.utils.ModelEmaV2(net, decay=a.ema)
tr = loader('train', True); EV = {x: loader(a.eval, False, x) for x in sorted(M.source.unique())}; PRIM = 'nih' if 'nih' in EV else list(EV)[0]; va = EV[PRIM]
if a.evalonly:
    for x, d in EV.items():
        agg, r, P, Y = evaluate(net, d); np.savez_compressed(os.path.join(a.out, 'preds_%s_%s.npz' % (x, a.eval)), P=P, Y=Y, labels=np.array(LAB))
        json.dump(dict(agg, per_class=r), open(os.path.join(a.out, 'metrics_%s_%s.json' % (x, a.eval)), 'w'), indent=1); print(x, {k: round(v, 4) for k, v in agg.items()}, flush=True)
    os._exit(0)
opt = torch.optim.AdamW(groups, weight_decay=a.wd)
if a.sched == 'may':  # May scheduler: 128 warm-up steps, cosine over a 40,000-step cycle, minimum 1e-6
    def _f(k):
        c = k % 40000; lr = 1e-6 + (a.lr - 1e-6) * (c / 128 if c < 128 else (1 + math.cos(math.pi * (c - 128) / (40000 - 128))) / 2); return lr / a.lr
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _f)
else: sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g['lr'] for g in groups], total_steps=a.epochs * len(tr), pct_start=0.1)
scaler = torch.amp.GradScaler('cuda'); ep0, best = 0, 0.0; last = os.path.join(a.out, 'last.pt')
if os.path.exists(last):
    c = torch.load(last, map_location=dev, weights_only=False)
    net.load_state_dict(c['net']); ema.module.load_state_dict(c['ema']); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched'])
    scaler.load_state_dict(c['scaler']); ep0, best = c['epoch'], c['best']; print('resumed at epoch', ep0, flush=True)
json.dump(dict(vars(a), labels=LAB, n_train=len(tr.dataset), n_eval=len(va.dataset)), open(os.path.join(a.out, 'config.json'), 'w'), indent=1)
for ep in range(ep0, a.epochs):
    net.train(); t0 = time.time(); tl = 0.0
    for i, (x, y) in enumerate(tr):
        y = y.to(dev, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.float16): z = net(prep(x, True))
        l = lossf(z.float(), y); opt.zero_grad(set_to_none=True); scaler.scale(l).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step(); ema.update(net); tl += l.item()
        if i % 200 == 0: print(f'ep {ep} it {i}/{len(tr)} loss {tl / (i + 1):.4f} {(i + 1) * a.bs / (time.time() - t0):.0f} img/s', flush=True)
    res = {x: evaluate(ema.module, d) for x, d in EV.items()}; agg, r, P, Y = res[PRIM]
    rec = dict(epoch=ep + 1, train_loss=tl / len(tr), minutes=(time.time() - t0) / 60, **agg, per_class=r, other={x: dict(v[0], per_class=v[1]) for x, v in res.items() if x != PRIM})
    open(os.path.join(a.out, 'log.jsonl'), 'a').write(json.dumps(rec) + '\n')
    print(f"== epoch {ep + 1} loss {rec['train_loss']:.4f} AUC {agg['auc']:.4f} spec@sens90 {agg['spec_at_sens90']:.4f} sens=spec {agg['sens_eq_spec']:.4f} {rec['minutes']:.1f} min", flush=True)
    for x, v in res.items(): print('   ', x, {k: round(u, 4) for k, u in v[0].items()}, flush=True)
    ck = dict(net=net.state_dict(), ema=ema.module.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=ep + 1, best=max(best, agg['auc']), labels=LAB)
    torch.save(ck, last)
    if agg['auc'] > best: best = agg['auc']; torch.save(dict(ema=ema.module.state_dict(), labels=LAB, args=vars(a), metrics=rec), os.path.join(a.out, 'best.pt')); np.savez_compressed(os.path.join(a.out, 'best_eval_preds.npz'), P=P, Y=Y)
print('DONE best AUC', best, flush=True)
os._exit(0)
