import sys
f = sys.argv[1]; s = open(f).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:50]; s = s.replace(a, b)
rep("def loader(split, train):\n    df = M[M.split == split]\n", "def loader(split, train, src=None):\n    df = M[M.split == split]\n    if src: df = df[df.source == src]\n")
rep("""    if a.loss == 'bce': return F.binary_cross_entropy_with_logits(z, y)
    q = torch.sigmoid(z); pt = q * y + (1 - q) * (1 - y)  # focal, gamma 2
    return (F.binary_cross_entropy_with_logits(z, y, reduction='none') * (1 - pt) ** 2).mean()
""", """    m = (y >= 0).float(); y = y.clamp(min=0); l = F.binary_cross_entropy_with_logits(z, y, reduction='none')  # label -1 = ignore
    if a.loss != 'bce': q = torch.sigmoid(z); l = l * (1 - (q * y + (1 - q) * (1 - y))) ** 2  # focal, gamma 2
    return (l * m).sum() / m.sum().clamp(min=1)
""")
rep("""        if Y[:, i].sum() < 1 or Y[:, i].sum() == len(Y): continue
        fpr, tpr, th = roc_curve(Y[:, i], P[:, i]);""", """        ok = Y[:, i] >= 0; y, q = Y[ok, i], P[ok, i]
        if y.sum() < 5 or y.sum() == len(y): continue
        fpr, tpr, th = roc_curve(y, q);""")
rep("r[l] = dict(auc=float(roc_auc_score(Y[:, i], P[:, i])), n_pos=int(Y[:, i].sum()),", "r[l] = dict(auc=float(roc_auc_score(y, q)), n_pos=int(y.sum()),")
rep("tr, va = loader('train', True), loader(a.eval, False)\n", "tr = loader('train', True); EV = {x: loader(a.eval, False, x) for x in sorted(M.source.unique())}; PRIM = 'nih' if 'nih' in EV else list(EV)[0]; va = EV[PRIM]\n")
rep("    agg, r, P, Y = evaluate(ema.module, va); rec = dict(epoch=ep + 1, train_loss=tl / len(tr), minutes=(time.time() - t0) / 60, **agg, per_class=r)\n",
    "    res = {x: evaluate(ema.module, d) for x, d in EV.items()}; agg, r, P, Y = res[PRIM]\n"
    "    rec = dict(epoch=ep + 1, train_loss=tl / len(tr), minutes=(time.time() - t0) / 60, **agg, per_class=r, other={x: dict(v[0], per_class=v[1]) for x, v in res.items() if x != PRIM})\n")
rep("    ck = dict(net=net.state_dict()", "    for x, v in res.items(): print('   ', x, {k: round(u, 4) for k, u in v[0].items()}, flush=True)\n    ck = dict(net=net.state_dict()")
open(f, 'w').write(s)
