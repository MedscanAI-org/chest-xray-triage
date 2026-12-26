"""Convergence check for Integrated Gradients (8 boxes per finding; 64 and 256 midpoint steps, full precision).
Same model, boxes and pooling as ig_rerun.py.

"""
_UNUSED = """Re-run of Integrated Gradients for the explanation comparison, with checks.
Usage: python ig_rerun.py <best.pt> <BBox_List_2017.csv> <image dir> <out dir> <number of boxes, 0 = all>
Per box: contrib (to confirm the pipeline reproduces the published run), ig16h (the original recipe: 16 steps, half precision),
ig32f (32 midpoint steps, full precision; absolute and positive-only pooling) with the completeness check
(sum of attributions against f(x) - f(baseline)), and where each map's maximum lies."""
import sys, os, json, numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModel
from huggingface_hub import hf_hub_download
ck, bbox_csv, root, out, N = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
os.makedirs(out, exist_ok=True); torch.manual_seed(0)
dev = os.environ.get('DEV') or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'); BS = int(os.environ.get('BS', 8)); STEPS = [int(v) for v in os.environ.get('STEPS', '64,256').split(',')]; ONLY = os.environ.get('ONLY'); print('device', dev, 'batch', BS, 'only', ONLY, flush=True)
c = torch.load(ck, map_location='cpu', weights_only=False); LAB = list(c['labels']); name = c['args']['model'][3:]; S = int(c['args']['size'])
pc = json.load(open(hf_hub_download(name, 'preprocessor_config.json')))
class QHead(nn.Module):
    def __init__(s, d, n):
        super().__init__(); s.q = nn.Parameter(torch.zeros(n, d)); s.att = nn.MultiheadAttention(d, 8, batch_first=True)
        s.norm = nn.LayerNorm(d); s.w = nn.Parameter(torch.zeros(n, d)); s.b = nn.Parameter(torch.zeros(n))
    def forward(s, t):
        q = s.q.unsqueeze(0).expand(t.size(0), -1, -1); o, a = s.att(q, t, t, need_weights=True, average_attn_weights=False)
        return (s.norm(o + q) * s.w).sum(-1) + s.b, a.mean(1), o, a
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.b = AutoModel.from_pretrained(name); s.h = QHead(s.b.config.hidden_size, len(LAB))
        s.register_buffer('mean', torch.tensor(pc['image_mean']).view(1, 3, 1, 1)); s.register_buffer('std', torch.tensor(pc['image_std']).view(1, 3, 1, 1))
    def tokens(s, x): return s.b(pixel_values=(x - s.mean) / s.std).last_hidden_state
    def forward(s, x): return s.h(s.tokens(x))[0]
net = Net().eval().to(dev); r = net.load_state_dict(c['ema'], strict=False); print('missing', r.missing_keys, 'unexpected', r.unexpected_keys, flush=True)
for p in net.parameters(): p.requires_grad_(False)
P = net.b.config.patch_size; g = S // P
B = pd.read_csv(bbox_csv).iloc[:, :6]; B.columns = ['image', 'label', 'x', 'y', 'w', 'h']; B['label'] = B.label.replace({'Infiltrate': 'Infiltration'})
B['f'] = [os.path.join(root, os.path.splitext(f)[0] + '.jpg') for f in B.image]; B = B[np.array([os.path.exists(f) for f in B.f]) & B.label.isin(LAB).values].reset_index(drop=True)
print('boxes usable', len(B), flush=True)
if N and N < len(B): B = B.sample(N, random_state=0).reset_index(drop=True)
def ig(x, k, steps, half, bs):
    al = (torch.arange(steps, device=dev) + (1.0 if half else 0.5)) / steps   # original recipe: right end points; check: mid points
    acc = torch.zeros_like(x)
    for a in al.split(bs):
        xi = (a.view(-1, 1, 1, 1) * x).requires_grad_(True)
        if half:
            with torch.autocast('cuda', dtype=torch.float16): l = net(xi)[:, k].float().sum()
        else: l = net(xi.float())[:, k].sum()
        acc += torch.autograd.grad(l, xi)[0].float().sum(0, keepdim=True)
    return x * acc / steps
B = B.groupby('label').sample(8, random_state=0).reset_index(drop=True)
if ONLY: B = B[B.label == ONLY].reset_index(drop=True); print('subset', len(B), flush=True)
rows = []
for i, b in B.iterrows():
    im = cv2.resize(cv2.imread(b.f, cv2.IMREAD_GRAYSCALE), (S, S), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(im).float().div(255).view(1, 1, S, S).repeat(1, 3, 1, 1).to(dev); k = LAB.index(b.label)
    with torch.no_grad(): f1 = float(net(x)[0, k]); f0 = float(net(torch.zeros_like(x))[0, k])
    sc = g / 1024.0; x0, y0 = int(np.floor(b.x * sc)), int(np.floor(b.y * sc)); x1, y1 = min(g, int(np.ceil((b.x + b.w) * sc))), min(g, int(np.ceil((b.y + b.h) * sc)))
    box = torch.zeros(g, g, dtype=torch.bool, device=dev); box[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)] = True; box = box.flatten()
    row = dict(image=b.image, label=b.label, f1=f1, f0=f0); prev = None
    for st in STEPS:
        a = ig(x, k, st, False, BS); m = F.avg_pool2d(a.abs().sum(1, keepdim=True), P).flatten(); am = int(m.argmax())
        row.update({f'sum{st}': float(a.sum()), f'hit{st}': float(box[am]), f'am{st}': am, f'energy{st}': float(m[box].sum() / (m.sum() + 1e-8))})
        if prev is not None: row['corr'] = float(np.corrcoef(prev.cpu().numpy(), m.cpu().numpy())[0, 1])
        prev = m
    rows.append(row)
    print('box', i + 1, len(B), b.label, 'complete%d %.4f' % (STEPS[-1], abs(row['sum%d' % STEPS[-1]] - (f1 - f0)) / (abs(f1 - f0) + 1e-6)), flush=True); pd.DataFrame(rows).to_csv(os.path.join(out, 'conv.csv'), index=False)
    if (i + 1) % 8 == 0:
        R = pd.DataFrame(rows); d = (R.f1 - R.f0).abs() + 1e-6
        lo, hi = STEPS[0], STEPS[-1]
        print(i + 1, len(B), 'hit%d %.3f hit%d %.3f same-max %.3f map-corr %.3f complete%d %.3f complete%d %.3f' % (lo, R['hit%d' % lo].mean(), hi, R['hit%d' % hi].mean(), (R['am%d' % lo] == R['am%d' % hi]).mean(), R['corr'].mean(), lo, np.median((R['sum%d' % lo] - (R.f1 - R.f0)).abs() / d), hi, np.median((R['sum%d' % hi] - (R.f1 - R.f0)).abs() / d)), flush=True)
        R.to_csv(os.path.join(out, 'conv.csv'), index=False)
print('DONE', flush=True)
