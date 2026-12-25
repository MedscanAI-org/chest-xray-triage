"""NIH ChestX-ray14: unzip + resize to SIZE px JPEG, build patient-level split metadata.
Split: official NIH test list is kept as the untouched test set; the official train_val
list is split 90/10 by Patient ID (GroupShuffleSplit, seed 42). No patient is in two splits."""
import os, glob, zipfile, cv2, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sklearn.model_selection import GroupShuffleSplit
SRC, OUT, S = '/data/nih', '/data/nih512', int(os.environ.get('SIZE', 512))
LABELS = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Effusion', 'Emphysema', 'Fibrosis',
          'Infiltration', 'Mass', 'Nodule', 'Pleural_Thickening', 'Pneumonia', 'Pneumothorax', 'Hernia']

def do_zip(z):
    n = 0
    with zipfile.ZipFile(z) as f:
        for name in f.namelist():
            if not name.lower().endswith('.png'):
                continue
            dst = os.path.join(OUT, os.path.basename(name)[:-4] + '.jpg')
            if os.path.exists(dst):
                n += 1
                continue
            try: img = cv2.imdecode(np.frombuffer(f.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
            except Exception as e: print("BAD", name, e, flush=True); continue
            if img is None:
                continue
            h, w = img.shape
            s = S / max(h, w)
            if s < 1:
                img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n += 1
    return z, n

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    zips = sorted(glob.glob(f'{SRC}/images_*.zip'))
    with ProcessPoolExecutor(12) as ex:
        for z, n in ex.map(do_zip, zips):
            print(os.path.basename(z), n, flush=True)
    d = pd.read_csv(f'{SRC}/Data_Entry_2017_v2020.csv')
    d.columns = [c.strip() for c in d.columns]
    m = pd.DataFrame({'image': d['Image Index'].str.replace('.png', '.jpg', regex=False), 'patient': d['Patient ID'],
                      'view': d['View Position'], 'age': d['Patient Age'], 'sex': d['Patient Gender'], 'source': 'nih'})
    for l in LABELS:
        m[l] = d['Finding Labels'].str.split('|').apply(lambda x, l=l: int(l in x))
    m['No Finding'] = (d['Finding Labels'] == 'No Finding').astype(int)
    test = set(open(f'{SRC}/test_list.txt').read().split())
    m['split'] = np.where(d['Image Index'].isin(test), 'test', 'train')
    tv = m.index[m.split == 'train']
    _, vi = next(GroupShuffleSplit(1, test_size=0.10, random_state=42).split(tv, groups=m.loc[tv, 'patient']))
    m.loc[tv[vi], 'split'] = 'val'
    have = set(os.listdir(OUT))
    m = m[m.image.isin(have)].reset_index(drop=True)
    ps = {s: set(m.patient[m.split == s]) for s in ['train', 'val', 'test']}
    assert not (ps['train'] & ps['val']) and not (ps['train'] & ps['test']) and not (ps['val'] & ps['test']), 'patient leak'
    m.to_csv('/data/nih_meta.csv', index=False)
    print(m.split.value_counts().to_dict(), {s: len(p) for s, p in ps.items()})
    print(m.groupby('split')[LABELS].sum().T)
