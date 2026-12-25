import sys
f = sys.argv[1]; s = open(f).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:50]; s = s.replace(a, b)
rep("p.add_argument('--head_lr'", "p.add_argument('--rep', default='')  # oversample sources in training, e.g. tb=20\np.add_argument('--head_lr'")
rep("    if a.limit: df = df.sample(", "    if train and a.rep:\n        for kv in a.rep.split(','): df = pd.concat([df] + [df[df.source == kv.split('=')[0]]] * (int(kv.split('=')[1]) - 1))\n    if a.limit: df = df.sample(")
rep("M = pd.read_csv(a.meta);", "M = pd.read_csv(a.meta, low_memory=False);")
open(f, 'w').write(s)
