"""Export a trained run (attention head) to Core ML for the on-device test.
Usage: python export_coreml.py <best.pt> <out.mlpackage> <input size>
The exported model takes one RGB image of the given size (the app draws the grey X-ray into it) and returns one probability per output.
Normalisation and the sigmoid are inside the model. The position embeddings are fixed for the given size, and the attention head is written
out as plain operations (same maths as nn.MultiheadAttention; checked below) so the converter does not depend on special attention operators."""
import sys, json, math, torch, torch.nn as nn, torch.nn.functional as F, numpy as np
from transformers import AutoModel
from huggingface_hub import hf_hub_download
ck, out, S = sys.argv[1], sys.argv[2], int(sys.argv[3])
c = torch.load(ck, map_location='cpu', weights_only=False); LAB = list(c['labels']); name = c['args']['model'][3:]
pc = json.load(open(hf_hub_download(name, 'preprocessor_config.json')))
class QHead(nn.Module):
    def __init__(s, d, n):
        super().__init__(); s.q = nn.Parameter(torch.zeros(n, d)); s.att = nn.MultiheadAttention(d, 8, batch_first=True)
        s.norm = nn.LayerNorm(d); s.w = nn.Parameter(torch.zeros(n, d)); s.b = nn.Parameter(torch.zeros(n))
    def forward(s, t):
        d = s.q.shape[1]; W, B = s.att.in_proj_weight, s.att.in_proj_bias
        q = F.linear(s.q.unsqueeze(0), W[:d], B[:d]).view(1, -1, 8, d // 8).transpose(1, 2)
        k = F.linear(t, W[d:2 * d], B[d:2 * d]).view(1, -1, 8, d // 8).transpose(1, 2)
        v = F.linear(t, W[2 * d:], B[2 * d:]).view(1, -1, 8, d // 8).transpose(1, 2)
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // 8), -1)
        o = s.att.out_proj((a @ v).transpose(1, 2).reshape(1, -1, d))
        z = o + s.q.unsqueeze(0); sd = torch.sqrt(((z - z.mean(-1, keepdim=True)) ** 2).mean(-1, keepdim=True) + s.norm.eps); zh = (z - z.mean(-1, keepdim=True)) / sd
        u = s.norm.weight * s.w; go = (u - u.mean(-1, keepdim=True) - zh * (u * zh).mean(-1, keepdim=True)) / sd
        g2 = (go[0] @ s.att.out_proj.weight).view(-1, 8, d // 8).permute(1, 2, 0)
        m = torch.relu((a[0] * (v[0] @ g2).transpose(1, 2)).sum(0))
        return (s.norm(z) * s.w).sum(-1) + s.b, m[:, 1:].unsqueeze(0)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.b = AutoModel.from_pretrained(name); s.h = QHead(s.b.config.hidden_size, len(LAB))
        s.register_buffer('mean', torch.tensor(pc['image_mean']).view(1, 3, 1, 1)); s.register_buffer('std', torch.tensor(pc['image_std']).view(1, 3, 1, 1))
    def forward(s, x):
        lg, m = s.h(s.b(pixel_values=(x - s.mean) / s.std).last_hidden_state); return torch.sigmoid(lg), m
net = Net().eval(); r = net.load_state_dict(c['ema'], strict=False); print('missing', r.missing_keys, 'unexpected', r.unexpected_keys, flush=True)
with torch.no_grad():
    t = torch.randn(1, 50, net.h.q.shape[1]); q = net.h.q.unsqueeze(0); ref = (net.h.norm(net.h.att(q, t, t)[0] + q) * net.h.w).sum(-1) + net.h.b
    print('head check, max difference', float((ref - net.h(t)[0]).abs().max()), flush=True)
    x0 = torch.rand(1, 3, S, S); y0 = net(x0)[0]
    try:  # fix the position embeddings for this input size, so no image resampling operator is needed inside the model
        e = net.b.embeddings; n = (S // net.b.config.patch_size) ** 2; pe = e.interpolate_pos_encoding(torch.zeros(1, 1 + n, net.b.config.hidden_size), S, S).detach().clone()
        e.interpolate_pos_encoding = lambda emb, h, w: pe; print('fixed position embeddings', tuple(pe.shape), 'difference', float((net(x0)[0] - y0).abs().max()), flush=True)
    except Exception as ex: print('position embeddings not fixed:', ex, flush=True)
    with torch.enable_grad():
        d = net.h.q.shape[1]; q = net.h.q.unsqueeze(0); o, ah = net.h.att(q, t, t, need_weights=True, average_attn_weights=False); lg = (net.h.norm(o + q) * net.h.w).sum(-1) + net.h.b
        go = torch.autograd.grad(lg[0, 3], o)[0]; V = F.linear(t[0], net.h.att.in_proj_weight[2 * d:], net.h.att.in_proj_bias[2 * d:]).view(-1, 8, d // 8)
        C = (ah[0, :, 3, :].t().unsqueeze(-1) * V).reshape(-1, d) @ net.h.att.out_proj.weight.t(); hr = F.relu(C @ go[0, 3])[1:]
    hm = net.h(t)[1][0, 3]; print('heat check against autograd, max difference', float((hr - hm).abs().max()), 'of max', float(hr.max()), flush=True)
    tr = torch.jit.trace(net, x0, strict=False); print('trace difference', float((tr(x0)[0] - y0).abs().max()), flush=True)
import coremltools as ct
m = ct.convert(tr, inputs=[ct.ImageType(name='image', shape=(1, 3, S, S), scale=1 / 255.0, color_layout=ct.colorlayout.RGB)], outputs=[ct.TensorType(name='probs'), ct.TensorType(name='heat')],
               minimum_deployment_target=ct.target.iOS17, compute_precision=ct.precision.FLOAT16, convert_to='mlprogram')
m.user_defined_metadata['labels'] = ','.join(LAB); m.user_defined_metadata['size'] = str(S); m.short_description = 'MedscanAI chest X-ray research model. Not a medical device.'
m.save(out); json.dump(dict(labels=LAB, size=S), open(out + '.labels.json', 'w')); print('saved', out, flush=True)
