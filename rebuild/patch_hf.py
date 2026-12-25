import sys
f = sys.argv[1]; s = open(f).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:50]; s = s.replace(a, b)
rep("p.add_argument('--exclude'", "p.add_argument('--head_lr', type=float, default=20.0)\np.add_argument('--exclude'")
rep("net = timm.create_model(a.model, pretrained=True, num_classes=len(LAB), drop_rate=a.drop).to(dev).to(memory_format=torch.channels_last)\n",
"""class HF(nn.Module):  # Hugging Face vision transformer (e.g. hf:microsoft/rad-dino): CLS token + mean patch token -> linear head
    def __init__(s, name, n):
        super().__init__(); from transformers import AutoModel
        s.b = AutoModel.from_pretrained(name); s.d = nn.Dropout(a.drop); s.h = nn.Linear(s.b.config.hidden_size * 2, n)
    def forward(s, x):
        o = s.b(pixel_values=x).last_hidden_state
        return s.h(s.d(torch.cat([o[:, 0], o[:, 1:].mean(1)], 1)))
if a.model.startswith('hf:'):
    from huggingface_hub import hf_hub_download
    pc = json.load(open(hf_hub_download(a.model[3:], 'preprocessor_config.json')))
    MEAN = torch.tensor(pc['image_mean'], device=dev).view(1, 3, 1, 1); STD = torch.tensor(pc['image_std'], device=dev).view(1, 3, 1, 1)
    net = HF(a.model[3:], len(LAB)).to(dev); groups = [dict(params=net.b.parameters(), lr=a.lr), dict(params=net.h.parameters(), lr=a.lr * a.head_lr)]
else:
    net = timm.create_model(a.model, pretrained=True, num_classes=len(LAB), drop_rate=a.drop).to(dev).to(memory_format=torch.channels_last)
    groups = [dict(params=net.parameters(), lr=a.lr)]
""")
rep("opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)", "opt = torch.optim.AdamW(groups, weight_decay=a.wd)")
rep("max_lr=a.lr, total_steps", "max_lr=[g['lr'] for g in groups], total_steps")
open(f, 'w').write(s)
