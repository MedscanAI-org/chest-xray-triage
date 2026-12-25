import sys
f = sys.argv[1]; s = open(f).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:50]; s = s.replace(a, b)
rep("p.add_argument('--rep'", "p.add_argument('--head', default='linear')  # linear | query (class-specific attention head, transformer backbones only)\np.add_argument('--rep'")
rep("def lossf(z, y):\n", "def lossf(z, y):\n"
    "    if a.loss == 'asl':  # asymmetric loss (Ridnik et al. 2021): gamma_neg 4, gamma_pos 0, probability margin 0.05 on negatives\n"
    "        m = (y >= 0).float(); y = y.clamp(min=0); q = torch.sigmoid(z); qn = (1 - q + 0.05).clamp(max=1)\n"
    "        l = -(y * torch.log(q.clamp(min=1e-8)) + (1 - y) * torch.log(qn.clamp(min=1e-8))) * (1 - (q * y + qn * (1 - y))).pow(4 * (1 - y))\n"
    "        return (l * m).sum() / m.sum().clamp(min=1)\n")
rep("class HF(nn.Module):", "class QHead(nn.Module):  # one learned query per class attends over all image tokens; each class gets its own pooled feature and classifier\n"
    "    def __init__(s, d, n):\n"
    "        super().__init__(); s.q = nn.Parameter(torch.randn(n, d) * .02); s.att = nn.MultiheadAttention(d, 8, batch_first=True)\n"
    "        s.norm = nn.LayerNorm(d); s.w = nn.Parameter(torch.randn(n, d) * .02); s.b = nn.Parameter(torch.zeros(n))\n"
    "    def forward(s, t):\n"
    "        q = s.q.unsqueeze(0).expand(t.size(0), -1, -1); o, _ = s.att(q, t, t); return (s.norm(o + q) * s.w).sum(-1) + s.b\n"
    "class HF(nn.Module):")
rep("s.h = nn.Linear(s.b.config.hidden_size * 2, n)\n", "s.h = QHead(s.b.config.hidden_size, n) if a.head == 'query' else nn.Linear(s.b.config.hidden_size * 2, n)\n")
rep("        return s.h(s.d(torch.cat([o[:, 0], o[:, 1:].mean(1)], 1)))\n", "        return s.h(s.d(o)) if a.head == 'query' else s.h(s.d(torch.cat([o[:, 0], o[:, 1:].mean(1)], 1)))\n")
open(f, 'w').write(s)
