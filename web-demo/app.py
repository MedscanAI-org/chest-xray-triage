"""MedscanAI web demo (server side). Research prototype, not a medical device.

The model runs on the server, so its weights are never sent to the visitor. The page is behind a password.
Uploaded images are read in memory for one analysis and are not written to disk by this app.

Settings (environment variables, set as secrets on the host):
  DEMO_PASSWORD   password for the page (required; the app refuses to start without it)
  DEMO_USER       user name for the page (default: medscan)
  GH_TOKEN        GitHub token with read access to the private model repository (needed unless MEDSCAN_CKPT is set)
  MEDSCAN_REPO    owner/name of the model repository (default: MedscanAI-org/medscanai-chest-xray)
  MEDSCAN_CKPT    path of a local checkpoint file; if set, nothing is downloaded (used for local tests)
"""
import os, io, json, math, time, hashlib, urllib.request
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
import gradio as gr

SIZE = 728
REPO = os.environ.get('MEDSCAN_REPO', 'MedscanAI-org/medscanai-chest-xray')
PARTS = ['models/checkpoints/exp015_teacher_raddino_728_best.pt.part%02d' % i for i in range(4)]
SHA256 = 'd8b5da0369f6c13fd91b9a72b40412d1f81da76e139f72a8e33452392ff21585'
# Thresholds chosen on the validation sets (point where sensitivity equals specificity), experiment 15.
THRESHOLDS = {'Atelectasis': 0.097, 'Cardiomegaly': 0.107, 'Consolidation': 0.103, 'Edema': 0.196, 'Effusion': 0.049, 'Emphysema': 0.165,
              'Fibrosis': 0.059, 'Infiltration': 0.081, 'Pleural_Thickening': 0.149, 'Pneumonia': 0.148, 'Pneumothorax': 0.194, 'Hernia': 0.072,
              'Tuberculosis': 0.383, 'Nodule_or_Mass': 0.073}
ABNORMAL_THRESHOLD = 0.282
NAMES = {'Effusion': 'Pleural effusion', 'Pleural_Thickening': 'Pleural thickening', 'Nodule_or_Mass': 'Nodule or mass'}
# How often the heat map's peak fell inside the radiologist's box on 984 NIH test boxes (Finding 15). None: not checked.
HEAT_HIT = {'Atelectasis': 0.656, 'Cardiomegaly': 1.0, 'Effusion': 0.588, 'Infiltration': 0.626, 'Pneumonia': 0.358, 'Pneumothorax': 0.776}


def checkpoint_path():
    local = os.environ.get('MEDSCAN_CKPT')
    if local:
        return local
    out = '/tmp/medscan_teacher.pt'
    if not os.path.exists(out):
        token = os.environ['GH_TOKEN']
        with open(out + '.tmp', 'wb') as f:
            for p in PARTS:
                req = urllib.request.Request('https://api.github.com/repos/%s/contents/%s' % (REPO, p),
                                             headers={'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github.raw+json',
                                                      'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'medscan-demo'})
                with urllib.request.urlopen(req, timeout=600) as r:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
        h = hashlib.sha256()
        with open(out + '.tmp', 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''):
                h.update(b)
        if h.hexdigest() != SHA256:
            os.remove(out + '.tmp')
            raise RuntimeError('model file does not match its checksum')
        os.rename(out + '.tmp', out)
    return out


class QHead(nn.Module):
    """Class-specific attention head; also returns each patch's contribution to each output (the 'contrib' heat map, forward only)."""
    def __init__(s, d, n):
        super().__init__(); s.q = nn.Parameter(torch.zeros(n, d)); s.att = nn.MultiheadAttention(d, 8, batch_first=True)
        s.norm = nn.LayerNorm(d); s.w = nn.Parameter(torch.zeros(n, d)); s.b = nn.Parameter(torch.zeros(n))

    def forward(s, t):
        d = s.q.shape[1]; W, B = s.att.in_proj_weight, s.att.in_proj_bias
        q = F.linear(s.q.unsqueeze(0), W[:d], B[:d]).view(1, -1, 8, d // 8).transpose(1, 2)
        k = F.linear(t, W[d:2 * d], B[d:2 * d]).view(1, -1, 8, d // 8).transpose(1, 2)
        v = F.linear(t, W[2 * d:], B[2 * d:]).view(1, -1, 8, d // 8).transpose(1, 2)
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // 8), -1)
        o = s.att.out_proj((a @ v).transpose(1, 2).reshape(1, -1, d))
        z = o + s.q.unsqueeze(0); sd = torch.sqrt(((z - z.mean(-1, keepdim=True)) ** 2).mean(-1, keepdim=True) + s.norm.eps); zh = (z - z.mean(-1, keepdim=True)) / sd
        u = s.norm.weight * s.w; go = (u - u.mean(-1, keepdim=True) - zh * (u * zh).mean(-1, keepdim=True)) / sd
        g2 = (go[0] @ s.att.out_proj.weight).view(-1, 8, d // 8).permute(1, 2, 0)
        m = torch.relu((a[0] * (v[0] @ g2).transpose(1, 2)).sum(0))
        return (s.norm(z) * s.w).sum(-1) + s.b, m[:, 1:]


def backbone(name):
    from transformers import AutoConfig, AutoModel, Dinov2Config
    try:
        from huggingface_hub import hf_hub_download
        cfg = AutoConfig.from_pretrained(name); pc = json.load(open(hf_hub_download(name, 'preprocessor_config.json')))
        mean, std = pc['image_mean'], pc['image_std']
    except Exception as ex:  # no access to the model hub (local test): RAD-DINO is a DINOv2 ViT-B/14
        print('model hub not reachable, using built-in RAD-DINO settings:', type(ex).__name__, flush=True)
        cfg = Dinov2Config(hidden_size=768, num_hidden_layers=12, num_attention_heads=12, image_size=518, patch_size=14)
        mean, std = [0.5307] * 3, [0.2583] * 3
    return AutoModel.from_config(cfg), mean, std


class Net(nn.Module):
    def __init__(s, name, n):
        super().__init__(); s.b, mean, std = backbone(name); s.h = QHead(s.b.config.hidden_size, n)
        s.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1)); s.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

    def forward(s, x):
        lg, m = s.h(s.b(pixel_values=(x - s.mean) / s.std, interpolate_pos_encoding=True).last_hidden_state)
        return torch.sigmoid(lg)[0], m


def load():
    c = torch.load(checkpoint_path(), map_location='cpu', weights_only=False)
    labels = list(c['labels']); net = Net(c['args']['model'][3:], len(labels)).eval()
    r = net.load_state_dict(c['ema'], strict=False)
    missing = [k for k in r.missing_keys if k not in ('mean', 'std')]
    if missing or r.unexpected_keys:
        raise RuntimeError('checkpoint does not fit the model: missing %s, unexpected %s' % (missing[:5], r.unexpected_keys[:5]))
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return net, labels


NET, LABELS = load()


def to_gray(img):
    a = np.asarray(img)
    if a.ndim == 3:
        a = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2GRAY)
    if a.dtype != np.uint8:  # 16-bit exports
        a = a.astype(np.float32); a = ((a - a.min()) / max(1e-6, a.max() - a.min()) * 255).astype(np.uint8)
    return a


@torch.no_grad()
def run(gray):
    im = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(im).float().div(255).view(1, 1, SIZE, SIZE).repeat(1, 3, 1, 1)
    t0 = time.time(); probs, heat = NET(x); dt = time.time() - t0
    g = SIZE // 14
    return probs.numpy(), heat.view(len(LABELS), g, g).numpy(), dt


def overlay(gray, heat):
    h, w = gray.shape; base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    m = heat / max(1e-9, float(heat.max())); m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    col = cv2.cvtColor(cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    alpha = (m ** 0.7 * 0.6)[..., None]
    return (base * (1 - alpha) + col * alpha).astype(np.uint8)


def analyse(img):
    if img is None:
        return 'Choose an X-ray first.', None, gr.update(choices=[], value=None), None, None
    gray = to_gray(img); probs, heat, dt = run(gray); p = dict(zip(LABELS, probs.tolist()))
    rows = sorted(((NAMES.get(k, k), p[k], thr, p[k] / thr, k) for k, thr in THRESHOLDS.items()), key=lambda r: -r[3])
    above = [r for r in rows if r[3] >= 1]
    if p['Abnormal'] >= ABNORMAL_THRESHOLD:
        verdict = '## Not normal: refer to a hospital\nScore %.2f (threshold %.2f).' % (p['Abnormal'], ABNORMAL_THRESHOLD)
    else:
        verdict = '## Normal\nScore %.2f (threshold %.2f).' % (p['Abnormal'], ABNORMAL_THRESHOLD)
    verdict += '\n\nRead on the server in %.1f seconds. Research prototype, not a medical device. Thresholds are provisional.' % dt
    table = [[r[0], '%.0f%%' % (100 * r[1]), '%.0f%%' % (100 * r[2]), 'above' if r[3] >= 1 else 'below'] for r in rows]
    choices = [r[0] for r in rows]; first = (above[0] if above else rows[0])[0]
    state = dict(gray=gray, heat=heat, keys={r[0]: r[4] for r in rows})
    return verdict, table, gr.update(choices=choices, value=first), show(first, state)[0], state


def show(name, state):
    if not state or not name:
        return None, ''
    k = state['keys'][name]; im = overlay(state['gray'], state['heat'][LABELS.index(k)])
    hit = HEAT_HIT.get(k)
    if k in ('Nodule_or_Mass', 'Mass', 'Nodule'):
        note = 'Heat map for %s. In our check against radiologist boxes this map was unreliable for nodules and masses.' % name
    elif hit is not None:
        note = 'Heat map for %s. In our check its peak fell inside the radiologist\'s box in %.0f%% of cases.' % (name, 100 * hit)
    else:
        note = 'Heat map for %s. Not checked against radiologist boxes for this finding.' % name
    return im, note


with gr.Blocks(title='MedscanAI chest X-ray demo', analytics_enabled=False) as demo:
    gr.Markdown('# MedscanAI chest X-ray demo\n'
                '**Research prototype, not a medical device. Do not use it for patient care.**\n\n'
                'Upload a frontal chest X-ray as JPEG or PNG. **Use only images without names, dates of birth or other identifying details.** '
                'The image is sent to a server, read once and not saved by this app.')
    state = gr.State()
    with gr.Row():
        with gr.Column():
            inp = gr.Image(label='Chest X-ray', type='numpy', image_mode='L', sources=['upload'])
            btn = gr.Button('Analyse', variant='primary')
        with gr.Column():
            verdict = gr.Markdown()
            table = gr.Dataframe(headers=['Finding', 'Score', 'Threshold', ''], interactive=False, wrap=True)
    with gr.Row():
        with gr.Column(scale=1):
            pick = gr.Dropdown(label='Show what the model looked at for', choices=[])
            note = gr.Markdown()
        with gr.Column(scale=2):
            out = gr.Image(label='Heat map', interactive=False)
    btn.click(analyse, inp, [verdict, table, pick, out, state])
    pick.change(show, [pick, state], [out, note])

if __name__ == '__main__':
    pw = os.environ.get('DEMO_PASSWORD')
    if not pw:
        raise SystemExit('DEMO_PASSWORD is not set; refusing to start without a password')
    demo.launch(server_name='0.0.0.0', server_port=int(os.environ.get('PORT', 7860)), auth=(os.environ.get('DEMO_USER', 'medscan'), pw))
