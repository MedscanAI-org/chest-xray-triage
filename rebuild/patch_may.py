import sys
f = sys.argv[1]; s = open(f).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:50]; s = s.replace(a, b)
# Options that reproduce the May 2026 recipe (release/v1-efficientnet-b4): --model may_b4 --loss may --sampler may --sched may --ema 0
rep("p.add_argument('--rep'", "p.add_argument('--sampler', default=''); p.add_argument('--sched', default='onecycle')\np.add_argument('--rep'")
rep("    return torch.utils.data.DataLoader(DS(df), batch_size=a.bs if train else a.bs * 2, shuffle=train, drop_last=train,\n",
    "    smp = None\n"
    "    if train and a.sampler == 'may':  # weight of an image = largest class weight among its positive labels\n"
    "        w = np.where(df[LAB].values > 0, CW.cpu().numpy()[None, :], 0).max(1); w = np.where(w == 0, CW.min().item(), w)\n"
    "        smp = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(df), replacement=True)\n"
    "    return torch.utils.data.DataLoader(DS(df), batch_size=a.bs if train else a.bs * 2, shuffle=train and smp is None, sampler=smp, drop_last=train,\n")
rep("def lossf(z, y):\n", "def lossf(z, y):\n"
    "    if a.loss == 'may':  # FocalConfidenceBoostLoss from the May code: alpha 0.1, gamma 2, lambda_conf 0.1, inverse-frequency class weights\n"
    "        m = (y >= 0).float(); y = y.clamp(min=0); q = torch.sigmoid(z).clamp(0, 1); pt = torch.where(y == 1, q, 1 - q)\n"
    "        l = 0.1 * (1 - pt).pow(2) * F.binary_cross_entropy(q, y, reduction='none') * CW.unsqueeze(0) - 0.1 * torch.log(pt.pow(2) + 1e-8)\n"
    "        return (l * m).sum() / m.sum().clamp(min=1)\n")
rep("dev = 'cuda'\n", "dev = 'cuda'\n"
    "_tr = M[M.split == 'train'][LAB].values; _c = np.maximum((_tr > 0).sum(0), 1).astype(np.float32); CW = len(_tr) / (len(LAB) * _c)\n"
    "CW = torch.tensor(CW / CW.mean(), dtype=torch.float32, device=dev)  # inverse-frequency class weights, mean 1 (May code)\n")
rep("else:\n    net = timm.create_model(", "elif a.model == 'may_b4':  # May 2026 architecture: torchvision EfficientNet-B4 (ImageNet), SiLU, average pool, two-layer head\n"
    "    import torchvision\n"
    "    class MayB4(nn.Module):\n"
    "        def __init__(s, n):\n"
    "            super().__init__(); s.features = torchvision.models.efficientnet_b4(weights=torchvision.models.EfficientNet_B4_Weights.IMAGENET1K_V1).features\n"
    "            s.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(1792, 512), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(512, n))\n"
    "        def forward(s, x): return s.classifier(torch.flatten(F.adaptive_avg_pool2d(F.silu(s.features(x)), 1), 1))  # logits; sigmoid is applied in the loss and in evaluation\n"
    "    net = MayB4(len(LAB)).to(dev).to(memory_format=torch.channels_last); groups = [dict(params=net.parameters(), lr=a.lr)]\n"
    "else:\n    net = timm.create_model(")
rep("sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g['lr'] for g in groups], total_steps=a.epochs * len(tr), pct_start=0.1)\n",
    "if a.sched == 'may':  # May scheduler: 128 warm-up steps, cosine over a 40,000-step cycle, minimum 1e-6\n"
    "    def _f(k):\n"
    "        c = k % 40000; lr = 1e-6 + (a.lr - 1e-6) * (c / 128 if c < 128 else (1 + math.cos(math.pi * (c - 128) / (40000 - 128))) / 2); return lr / a.lr\n"
    "    sched = torch.optim.lr_scheduler.LambdaLR(opt, _f)\n"
    "else: sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g['lr'] for g in groups], total_steps=a.epochs * len(tr), pct_start=0.1)\n")
open(f, 'w').write(s)
