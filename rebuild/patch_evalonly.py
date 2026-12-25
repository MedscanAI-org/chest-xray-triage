"""Adds --evalonly to train.py: score the --init model on every source's --eval split, save the predictions per source, and exit without training."""
p = '/work/rebuild/train.py' if __import__('os').path.exists('/work/rebuild/train.py') else 'rebuild/train.py'; s = open(p).read()
a = "p.add_argument('--init', default='')"; assert s.count(a) == 1
s = s.replace(a, "p.add_argument('--evalonly', type=int, default=0)  # 1: no training, only score the --init model and save predictions\n" + a)
b = "opt = torch.optim.AdamW(groups, weight_decay=a.wd)\n"; assert s.count(b) == 1
s = s.replace(b, "if a.evalonly:\n    for x, d in EV.items():\n        agg, r, P, Y = evaluate(net, d); np.savez_compressed(os.path.join(a.out, 'preds_%s_%s.npz' % (x, a.eval)), P=P, Y=Y, labels=np.array(LAB))\n        json.dump(dict(agg, per_class=r), open(os.path.join(a.out, 'metrics_%s_%s.json' % (x, a.eval)), 'w'), indent=1); print(x, {k: round(v, 4) for k, v in agg.items()}, flush=True)\n    os._exit(0)\n" + b)
open(p, 'w').write(s); print('patched', p)
