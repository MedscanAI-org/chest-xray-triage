"""Compare explanation (XAI) methods for a trained attention-head model against radiologist boxes.
Usage: python xai_compare.py <best.pt> <BBox_List_2017.csv> <meta.csv> <image root> <out dir> <number of boxes, 0 = all>
Methods, one map per finding on the model's patch grid:
  attention : the attention the finding's own query in the head puts on each image patch (no extra computation)
  gradcam   : Grad-CAM on the last-layer patch tokens (channel weights = mean gradient over patches)
  hirescam  : HiResCAM on the same tokens (gradient times activation per patch, no averaging)
  intgrad   : Integrated Gradients on the input pixels (black baseline, 16 steps), pooled to the patch grid
  contrib   : each patch's contribution to the finding's score through the head's attention values (forward pass only, plus one closed-form gradient)
  random    : random map, as the floor
Measures per box: hit (the map's maximum lies inside the box), energy (share of the map inside the box), iou (the top patches, as many as
the box covers, against the box), drop (fall in the finding's probability when the top 20% of patches are greyed out)."""
import sys, os, json, numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModel
from huggingface_hub import hf_hub_download
ck, bbox_csv, meta, root, out, N = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
os.makedirs(out, exist_ok=True); dev = 'cuda'; torch.manual_seed(0); rng = np.random.default_rng(0)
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
M = pd.read_csv(meta, low_memory=False); M = M[M.source == 'nih']; path = {os.path.splitext(os.path.basename(f))[0]: f for f in M.image}; split = dict(zip([os.path.splitext(os.path.basename(f))[0] for f in M.image], M.split))
B['stem'] = [os.path.splitext(f)[0] for f in B.image]; B = B[B.stem.isin(path) & B.label.isin(LAB)].reset_index(drop=True)
print('boxes usable', len(B), dict(B.label.value_counts()), 'splits', dict(pd.Series([split[s] for s in B.stem]).value_counts()), flush=True)
if N and N < len(B): B = B.sample(N, random_state=0).reset_index(drop=True)
def norm01(m): m = m - m.min(); return m / (m.max() + 1e-8)
rows, shown, tiles = [], set(), []
for i, b in B.iterrows():
    im = cv2.imread(os.path.join(root, path[b.stem]), cv2.IMREAD_GRAYSCALE); im = cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(im).float().div(255).view(1, 1, S, S).repeat(1, 3, 1, 1).to(dev); k = LAB.index(b.label)
    with torch.autocast('cuda', dtype=torch.float16):
        t = net.tokens(x).detach().requires_grad_(True); lg, a, o, ah = net.h(t); G, go = torch.autograd.grad(lg[0, k], [t, o])
    p0 = float(torch.sigmoid(lg[0, k].float())); A = t[0, 1:].float().detach(); G = G[0, 1:].float()
    maps = {'attention': a[0, k, 1:].float().detach(), 'gradcam': F.relu((A * G.mean(0, keepdim=True)).sum(-1)), 'hirescam': F.relu((A * G).sum(-1))}
    d = A.shape[1]; V = F.linear(t[0].float().detach(), net.h.att.in_proj_weight[2 * d:], net.h.att.in_proj_bias[2 * d:]).view(-1, 8, d // 8)
    C = (ah[0, :, k, :].float().detach().t().unsqueeze(-1) * V).reshape(-1, d) @ net.h.att.out_proj.weight.t()
    maps['contrib'] = F.relu(C @ go[0, k].float())[1:]
    acc = torch.zeros_like(x)
    for al in torch.linspace(1 / 16, 1, 16).view(4, 4):
        xi = (al.view(4, 1, 1, 1).to(dev) * x).requires_grad_(True)
        with torch.autocast('cuda', dtype=torch.float16): l = net(xi)[:, k].float().sum()
        acc += torch.autograd.grad(l, xi)[0].float().sum(0, keepdim=True)
    maps['intgrad'] = F.avg_pool2d((x * acc / 16).abs().sum(1, keepdim=True), P).flatten()
    maps['random'] = torch.rand(g * g, device=dev)
    sc = g / 1024.0; x0, y0 = int(np.floor(b.x * sc)), int(np.floor(b.y * sc)); x1, y1 = min(g, int(np.ceil((b.x + b.w) * sc))), min(g, int(np.ceil((b.y + b.h) * sc)))
    box = torch.zeros(g, g, dtype=torch.bool, device=dev); box[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)] = True; box = box.flatten(); nb = int(box.sum())
    names = list(maps); xm = []
    for n in names:
        top = torch.zeros(g * g, device=dev); top[maps[n].topk(int(0.2 * g * g)).indices] = 1
        mk = F.interpolate(top.view(1, 1, g, g), scale_factor=P, mode='nearest'); xm.append(x * (1 - mk) + net.mean * mk)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16): pm = torch.sigmoid(net(torch.cat(xm))[:, k].float()).tolist()
    for n, pk in zip(names, pm):
        m = maps[n]; tk = torch.zeros(g * g, dtype=torch.bool, device=dev); tk[m.topk(nb).indices] = True
        rows.append(dict(image=b.image, label=b.label, method=n, p=p0, box_share=nb / (g * g), hit=float(box[m.argmax()]), energy=float(m[box].sum() / (m.sum() + 1e-8)),
                         iou=float((tk & box).sum() / (tk | box).sum()), drop=p0 - pk))
    if b.label not in shown and len(shown) < 8 and p0 > 0.15:
        shown.add(b.label); T = 260; base = cv2.cvtColor(cv2.resize(im, (T, T)), cv2.COLOR_GRAY2BGR); q = T / 1024.0
        def boxed(v): cv2.rectangle(v, (int(b.x * q), int(b.y * q)), (int((b.x + b.w) * q), int((b.y + b.h) * q)), (0, 255, 0), 2); return v
        row = [boxed(base.copy())]; cv2.putText(row[0], '%s p=%.2f' % (b.label[:14], p0), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        for n in names[:5]:
            hm = cv2.applyColorMap((cv2.resize(norm01(maps[n]).view(g, g).cpu().numpy(), (T, T), interpolation=cv2.INTER_CUBIC).clip(0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
            v = boxed(cv2.addWeighted(base, 0.55, hm, 0.45, 0)); cv2.putText(v, n, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1); row.append(v)
        tiles.append(np.hstack(row)); cv2.imwrite(os.path.join(out, 'examples.jpg'), np.vstack(tiles))
    if (i + 1) % 25 == 0: print(i + 1, len(B), flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(out, 'per_box.csv'), index=False)
sm = R.groupby('method')[['hit', 'energy', 'iou', 'drop', 'box_share']].mean().round(4); sm['n'] = R.groupby('method').size()
print(sm.to_string(), flush=True); sm.to_csv(os.path.join(out, 'summary.csv'))
print(R.groupby(['label', 'method'])[['hit', 'energy', 'drop']].mean().round(3).unstack().to_string(), flush=True); print('DONE', flush=True)
