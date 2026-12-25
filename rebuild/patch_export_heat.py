"""Writes export_coreml_heat.py from export_coreml.py: the exported model gets a second output 'heat', one map per finding over the image patches
(the forward-only 'contrib' method of xai_compare.py; the gradient through the head's LayerNorm is written out in closed form, so no backward pass is needed).
Usage of the result: python export_coreml_heat.py <best.pt> <out.mlpackage> <input size>. Output heat has shape (1, outputs, patches), row-major, patches = (size // 14) squared."""
import os
p = '/work/rebuild/' if os.path.exists('/work/rebuild/export_coreml.py') else ''
s = open(p + 'export_coreml.py').read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a; s = s.replace(a, b)
rep("        return (s.norm(o + s.q.unsqueeze(0)) * s.w).sum(-1) + s.b\n",
    "        z = o + s.q.unsqueeze(0); sd = torch.sqrt(((z - z.mean(-1, keepdim=True)) ** 2).mean(-1, keepdim=True) + s.norm.eps); zh = (z - z.mean(-1, keepdim=True)) / sd\n"
    "        u = s.norm.weight * s.w; go = (u - u.mean(-1, keepdim=True) - zh * (u * zh).mean(-1, keepdim=True)) / sd\n"
    "        g2 = (go[0] @ s.att.out_proj.weight).view(-1, 8, d // 8).permute(1, 2, 0)\n"
    "        m = torch.relu((a[0] * (v[0] @ g2).transpose(1, 2)).sum(0))\n"
    "        return (s.norm(z) * s.w).sum(-1) + s.b, m[:, 1:].unsqueeze(0)\n")
rep("    def forward(s, x): return torch.sigmoid(s.h(s.b(pixel_values=(x - s.mean) / s.std).last_hidden_state))",
    "    def forward(s, x):\n        lg, m = s.h(s.b(pixel_values=(x - s.mean) / s.std).last_hidden_state); return torch.sigmoid(lg), m")
rep("float((ref - net.h(t)).abs().max())", "float((ref - net.h(t)[0]).abs().max())")
rep("y0 = net(x0)\n", "y0 = net(x0)[0]\n")
rep("float((net(x0) - y0).abs().max())", "float((net(x0)[0] - y0).abs().max())")
rep("float((tr(x0) - y0).abs().max())", "float((tr(x0)[0] - y0).abs().max())")
rep("    tr = torch.jit.trace(",
    "    with torch.enable_grad():\n"
    "        d = net.h.q.shape[1]; q = net.h.q.unsqueeze(0); o, ah = net.h.att(q, t, t, need_weights=True, average_attn_weights=False); lg = (net.h.norm(o + q) * net.h.w).sum(-1) + net.h.b\n"
    "        go = torch.autograd.grad(lg[0, 3], o)[0]; V = F.linear(t[0], net.h.att.in_proj_weight[2 * d:], net.h.att.in_proj_bias[2 * d:]).view(-1, 8, d // 8)\n"
    "        C = (ah[0, :, 3, :].t().unsqueeze(-1) * V).reshape(-1, d) @ net.h.att.out_proj.weight.t(); hr = F.relu(C @ go[0, 3])[1:]\n"
    "    hm = net.h(t)[1][0, 3]; print('heat check against autograd, max difference', float((hr - hm).abs().max()), 'of max', float(hr.max()), flush=True)\n"
    "    tr = torch.jit.trace(")
rep("outputs=[ct.TensorType(name='probs')]", "outputs=[ct.TensorType(name='probs'), ct.TensorType(name='heat')]")
open(p + 'export_coreml_heat.py', 'w').write(s); print('written', p + 'export_coreml_heat.py')
