"""Tuberculosis sets (Shenzhen + Montgomery): 512 px JPEG, split 70/15/15 stratified by site and label, merged with NIH + CheXpert.
Tuberculosis label comes from the file name suffix (_1 = tuberculosis, _0 = normal). Each image is treated as one patient.
In the merged file: Tuberculosis is -1 (ignored) for NIH and CheXpert, which do not label it. For tuberculosis-set images the
other findings are 0 on normal images and -1 (unknown) on tuberculosis images."""
import os, zipfile, cv2, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sklearn.model_selection import train_test_split
OUT, S = '/data/tb512', 512
ZIPS = {'shenzhen': '/data/tb_hf/ChinaSet_AllFiles.zip', 'montgomery': '/data/tb_hf/MontgomerySet.zip'}

def do(args):
    site, z, name = args
    base = os.path.basename(name)[:-4]; dst = os.path.join(OUT, base + '.jpg')
    if not os.path.exists(dst):
        img = cv2.imdecode(np.frombuffer(zipfile.ZipFile(z).read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None: return None
        h, w = img.shape; s = S / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(dst + '.tmp.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95]); os.replace(dst + '.tmp.jpg', dst)
    return dict(image='tb512/' + base + '.jpg', patient='tb_' + base, view='PA', age=-1, sex='', source='tb', site=site, Tuberculosis=int(base.split('_')[-1]))

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    jobs = [(k, z, n) for k, z in ZIPS.items() for n in zipfile.ZipFile(z).namelist() if '/CXR_png/' in n and n.lower().endswith('.png')]
    with ProcessPoolExecutor(12) as ex: t = pd.DataFrame([r for r in ex.map(do, jobs, chunksize=8) if r])
    key = t.site + t.Tuberculosis.astype(str)
    tr, rest = train_test_split(t.index, test_size=0.30, random_state=42, stratify=key)
    va, te = train_test_split(rest, test_size=0.50, random_state=42, stratify=key[rest])
    t['split'] = 'train'; t.loc[va, 'split'] = 'val'; t.loc[te, 'split'] = 'test'
    m = pd.read_csv('/data/all_meta.csv', low_memory=False); m['Tuberculosis'] = -1
    for c in m.columns:
        if c not in t.columns: t[c] = np.where(t.Tuberculosis == 1, -1, 0)
    t['No Finding'] = 1 - t.Tuberculosis
    print(t.groupby(['site', 'split', 'Tuberculosis']).size().to_dict())
    a = pd.concat([m, t[m.columns]], ignore_index=True); a.to_csv('/data/all_meta_tb.csv', index=False)
    print(a.groupby(['source', 'split']).size().to_dict(), list(a.columns))
