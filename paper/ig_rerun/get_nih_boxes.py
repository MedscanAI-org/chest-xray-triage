"""Fetch the NIH box list and only the images that have boxes; store them at longest side 768 px (JPEG 95), as in prep_nih768.py."""
import os, zipfile, cv2, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import list_repo_files, hf_hub_download
R = 'alkzar90/NIH-Chest-X-ray-dataset'; OUT = '/data/nihbox'; os.makedirs(OUT, exist_ok=True)
fs = list_repo_files(R, repo_type='dataset'); zs = sorted(f for f in fs if f.endswith('.zip') and 'images_' in f); bb = [f for f in fs if 'BBox' in f][0]
print(len(zs), 'zips', bb, flush=True)
bp = hf_hub_download(R, bb, repo_type='dataset', local_dir='/data/nih'); B = pd.read_csv(bp); want = set(B.iloc[:, 0]); print('box images', len(want), flush=True)
def one(z):
    p = hf_hub_download(R, z, repo_type='dataset', local_dir='/data/nih'); n = 0
    with zipfile.ZipFile(p) as f:
        for name in f.namelist():
            b = os.path.basename(name)
            if b not in want: continue
            img = cv2.imdecode(np.frombuffer(f.read(name), np.uint8), cv2.IMREAD_GRAYSCALE); h, w = img.shape; s = 768 / max(h, w)
            if s < 1: img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(OUT, b[:-4] + '.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95]); n += 1
    os.remove(p); print(z, n, flush=True); return n
with ThreadPoolExecutor(6) as ex: print('TOTAL', sum(ex.map(one, zs)), 'bbox csv', bp, flush=True)
