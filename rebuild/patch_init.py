"""Adds --init to train.py: start from the averaged weights of an earlier run's best.pt (for fine-tuning in sequence)."""
p = '/work/rebuild/train.py' if __import__('os').path.exists('/work/rebuild/train.py') else 'rebuild/train.py'; s = open(p).read()
a = "p.add_argument('--head_lr', type=float, default=20.0)\n"; assert s.count(a) == 1
s = s.replace(a, a + "p.add_argument('--init', default='')  # best.pt of an earlier run: load its averaged weights before training\n")
b = "ema = timm.utils.ModelEmaV2(net, decay=a.ema)\n"; assert s.count(b) == 1
s = s.replace(b, "if a.init: net.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)['ema']); print('init from', a.init, flush=True)\n" + b)
open(p, 'w').write(s); print('patched', p)
