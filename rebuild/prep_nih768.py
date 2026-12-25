"""NIH images again at longest side 768 px (JPEG 95) into /data/nih768, for the higher-resolution run. Same decoding as prep_nih.py; labels and split are unchanged."""
import os, glob, zipfile, cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor
OUT, S = '/data/nih768', 768
def do_zip(z):
    n = 0
    with zipfile.ZipFile(z) as f:
        for name in f.namelist():
            if not name.lower().endswith('.png'): continue
            dst = os.path.join(OUT, os.path.basename(name)[:-4] + '.jpg')
            if os.path.exists(dst): n += 1; continue
            try: img = cv2.imdecode(np.frombuffer(f.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
            except Exception as e: print('BAD', name, e, flush=True); continue
            if img is None: continue
            h, w = img.shape; s = S / max(h, w)
            if s < 1: img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(dst + '.tmp.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95]); os.replace(dst + '.tmp.jpg', dst); n += 1
    return z, n
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(5) as ex:
        for z, n in ex.map(do_zip, sorted(glob.glob('/data/nih/images_*.zip'))): print(os.path.basename(z), n, flush=True)
    print('TOTAL', len(glob.glob(OUT + '/*.jpg')), flush=True)
