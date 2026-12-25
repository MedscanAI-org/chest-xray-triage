import sys
f = sys.argv[1]; s = open(f).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:50]; s = s.replace(a, b)
rep("p.add_argument('--rep'", "p.add_argument('--lld', type=float, default=1.0)  # layer-wise learning-rate decay for transformer backbones (1.0 = off)\np.add_argument('--rep'")
rep("net = HF(a.model[3:], len(LAB)).to(dev); groups = [dict(params=net.b.parameters(), lr=a.lr), dict(params=net.h.parameters(), lr=a.lr * a.head_lr)]\n",
    "net = HF(a.model[3:], len(LAB)).to(dev); groups = [dict(params=net.b.parameters(), lr=a.lr), dict(params=net.h.parameters(), lr=a.lr * a.head_lr)]\n"
    "    if a.lld < 1:  # top transformer block trains at a.lr, each block below at a.lld times the one above, embeddings lowest\n"
    "        L = net.b.encoder.layer; ids = {id(q) for l in L for q in l.parameters()}\n"
    "        groups = [dict(params=[q for q in net.b.parameters() if id(q) not in ids], lr=a.lr * a.lld ** len(L))] + [dict(params=l.parameters(), lr=a.lr * a.lld ** (len(L) - 1 - i)) for i, l in enumerate(L)] + [groups[1]]\n")
open(f, 'w').write(s)
