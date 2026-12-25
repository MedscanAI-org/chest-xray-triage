"""Re-run of Integrated Gradients for the explanation comparison, with checks.
Usage: python ig_rerun.py <best.pt> <BBox_List_2017.csv> <image dir> <out dir> <number of boxes, 0 = all>
Per box: contrib (to confirm the pipeline reproduces the published run), ig16h (the original recipe: 16 steps, half precision),
ig32f (32 midpoint steps, full precision; absolute and positive-only pooling) with the completeness check
(sum of attributions against f(x) - f(baseline)), and where each map's maximum lies."""
import sys, os, json, numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModel
from huggingface_hub import hf_hub_download
ck, bbox_csv, root, out, N = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
os.makedirs(out, exist_ok=True); dev = 'cuda'; torch.manual_seed(0)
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
rows = []; keep = {}
for i, b in B.iterrows():
    im = cv2.resize(cv2.imread(b.f, cv2.IMREAD_GRAYSCALE), (S, S), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(im).float().div(255).view(1, 1, S, S).repeat(1, 3, 1, 1).to(dev); k = LAB.index(b.label)
    with torch.autocast('cuda', dtype=torch.float16):
        t = net.tokens(x).detach().requires_grad_(True); lg, a, o, ah = net.h(t); go = torch.autograd.grad(lg[0, k], o)[0]
    p0 = float(torch.sigmoid(lg[0, k].float())); d = t.shape[-1]
    V = F.linear(t[0].float().detach(), net.h.att.in_proj_weight[2 * d:], net.h.att.in_proj_bias[2 * d:]).view(-1, 8, d // 8)
    C = (ah[0, :, k, :].float().detach().t().unsqueeze(-1) * V).reshape(-1, d) @ net.h.att.out_proj.weight.t()
    maps = {'contrib': F.relu(C @ go[0, k].float())[1:]}
    a16 = ig(x, k, 16, True, 4); a32 = ig(x, k, 32, False, 8)
    with torch.no_grad(): f1 = float(net(x)[0, k]); f0 = float(net(torch.zeros_like(x))[0, k])
    pool = lambda m: F.avg_pool2d(m, P).flatten()
    maps['ig16h'] = pool(a16.abs().sum(1, keepdim=True)); maps['ig32f'] = pool(a32.abs().sum(1, keepdim=True)); maps['ig32f_pos'] = pool(F.relu(a32.sum(1, keepdim=True)))
    maps['ig32f_net'] = F.relu(pool(a32.sum(1, keepdim=True)))
    sc = g / 1024.0; x0, y0 = int(np.floor(b.x * sc)), int(np.floor(b.y * sc)); x1, y1 = min(g, int(np.ceil((b.x + b.w) * sc))), min(g, int(np.ceil((b.y + b.h) * sc)))
    box = torch.zeros(g, g, dtype=torch.bool, device=dev); box[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)] = True; box = box.flatten(); nb = int(box.sum())
    row = dict(image=b.image, label=b.label, p=p0, box_share=nb / (g * g), bx0=x0, by0=y0, bx1=x1, by1=y1, f1=f1, f0=f0, sum16=float(a16.sum()), sum32=float(a32.sum()),
               finite16=bool(torch.isfinite(a16).all()), zero16=float((a16 == 0).float().mean()), zero32=float((a32 == 0).float().mean()))
    for n, m in maps.items():
        am = int(m.argmax()); tk = torch.zeros(g * g, dtype=torch.bool, device=dev); tk[m.topk(nb).indices] = True
        row.update({n + '_hit': float(box[am]), n + '_energy': float(m[box].sum() / (m.sum() + 1e-8)), n + '_iou': float((tk & box).sum() / (tk | box).sum()), n + '_ax': am % g, n + '_ay': am // g})
    rows.append(row)
    if i < 40: keep[f'{i}_{b.label}'] = np.stack([maps[n].view(g, g).cpu().numpy() for n in maps]).astype(np.float32)
    if (i + 1) % 25 == 0:
        R = pd.DataFrame(rows); print(i + 1, len(B), {n: round(R[n + '_hit'].mean(), 3) for n in maps}, 'complete32 %.3f' % np.median(np.abs(R.sum32 - (R.f1 - R.f0)) / (np.abs(R.f1 - R.f0) + 1e-6)), flush=True)
        R.to_csv(os.path.join(out, 'per_box_ig.csv'), index=False)
R = pd.DataFrame(rows); R.to_csv(os.path.join(out, 'per_box_ig.csv'), index=False); np.savez_compressed(os.path.join(out, 'maps40.npz'), **keep)
for n in maps: print(n, 'hit %.3f energy %.3f iou %.3f' % (R[n + '_hit'].mean(), R[n + '_energy'].mean(), R[n + '_iou'].mean()))
print(R.groupby('label')[[n + '_hit' for n in maps]].mean().round(3).to_string()); print('DONE', flush=True)
