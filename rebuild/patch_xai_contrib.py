"""Adds a forward-only method to xai_compare.py: 'contrib' = each patch's exact contribution to the finding's score through the attention values of the head."""
p = '/work/rebuild/xai_compare.py' if __import__('os').path.exists('/work/rebuild/xai_compare.py') else 'xai_compare.py'
s = open(p).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a; s = s.replace(a, b)
rep("o, a = s.att(q, t, t, need_weights=True, average_attn_weights=True)\n        return (s.norm(o + q) * s.w).sum(-1) + s.b, a",
    "o, a = s.att(q, t, t, need_weights=True, average_attn_weights=False)\n        return (s.norm(o + q) * s.w).sum(-1) + s.b, a.mean(1), o, a")
rep("lg, a = net.h(t); G = torch.autograd.grad(lg[0, k], t)[0]",
    "lg, a, o, ah = net.h(t); G, go = torch.autograd.grad(lg[0, k], [t, o])")
rep("    acc = torch.zeros_like(x)\n",
    "    d = A.shape[1]; V = F.linear(t[0].float().detach(), net.h.att.in_proj_weight[2 * d:], net.h.att.in_proj_bias[2 * d:]).view(-1, 8, d // 8)\n"
    "    C = (ah[0, :, k, :].float().detach().t().unsqueeze(-1) * V).reshape(-1, d) @ net.h.att.out_proj.weight.t()\n"
    "    maps['contrib'] = F.relu(C @ go[0, k].float())[1:]\n"
    "    acc = torch.zeros_like(x)\n")
rep("for n in names[:4]:", "for n in names[:5]:")
rep("  random    : random map, as the floor\n", "  contrib   : each patch's contribution to the finding's score through the head's attention values (forward pass only, plus one closed-form gradient)\n  random    : random map, as the floor\n")
open(p, 'w').write(s); print('patched', p)
