"""CheXpert (public parquet copy): frontal images -> 512 px JPEG, patient-level split, merged metadata with NIH.
Label coding in the merged file: 1 present, 0 absent, -1 ignored in the loss and in evaluation.
CheXpert: present -> 1, absent or unlabeled -> 0, uncertain -> -1. Classes a source does not label -> -1.
Split: CheXpert's radiologist-labelled validation set is kept as untouched test; the rest is split 95/5 by patient."""
import os, glob, cv2, numpy as np, pandas as pd, pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
from sklearn.model_selection import GroupShuffleSplit
SRC, OUT, S = '/data/chexpert_hf/data', '/data/cx512', 512
MAP = {'Atelectasis': 'Atelectasis', 'Cardiomegaly': 'Cardiomegaly', 'Consolidation': 'Consolidation', 'Edema': 'Edema',
       'Pleural Effusion': 'Effusion', 'Pneumonia': 'Pneumonia', 'Pneumothorax': 'Pneumothorax'}

def do(f):
    rows = []; official = 'validation' in os.path.basename(f)
    for b in pq.ParquetFile(f).iter_batches(batch_size=128):
        for r in b.to_pylist():
            if r['Frontal/Lateral'] != 0: continue
            p = r['Path'].split('/'); name = 'cx_' + '_'.join(p[-3:])
            dst = os.path.join(OUT, name)
            if not os.path.exists(dst):
                img = cv2.imdecode(np.frombuffer(r['image']['bytes'], np.uint8), cv2.IMREAD_GRAYSCALE)
                if img is None: continue
                h, w = img.shape; s = S / max(h, w)
                if s < 1: img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(dst + '.tmp.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95]); os.replace(dst + '.tmp.jpg', dst)
            d = dict(image='cx512/' + name, patient='cx_' + p[-3], view=['AP', 'PA', ''][r['AP/PA']], age=r['Age'], sex=['M', 'F'][r['Sex']],
                     source='chexpert', split='test' if official else 'train')
            for c, t in MAP.items(): d[t] = {0: 0, 1: -1, 2: 0, 3: 1}[r[c]]
            d['No Finding'] = int(r['No Finding'] == 3); rows.append(d)
    return rows

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); rows = []
    with ProcessPoolExecutor(6) as ex:
        for i, r in enumerate(ex.map(do, sorted(glob.glob(f'{SRC}/*.parquet')))):
            rows += r; print(i, len(rows), flush=True)
    c = pd.DataFrame(rows); tv = c.index[c.split == 'train']
    _, vi = next(GroupShuffleSplit(1, test_size=0.05, random_state=42).split(tv, groups=c.loc[tv, 'patient']))
    c.loc[tv[vi], 'split'] = 'val'
    n = pd.read_csv('/data/nih_meta.csv'); n['image'] = 'nih512/' + n['image']
    for col in n.columns:
        if col not in c.columns: c[col] = -1
    m = pd.concat([n, c[n.columns]], ignore_index=True)
    for s in ['nih', 'chexpert']:
        ps = {k: set(m.patient[(m.split == k) & (m.source == s)]) for k in ['train', 'val', 'test']}
        assert not (ps['train'] & ps['val']) and not (ps['train'] & ps['test']) and not (ps['val'] & ps['test']), 'patient leak ' + s
    m.to_csv('/data/all_meta.csv', index=False)
    print(m.groupby(['source', 'split']).size().to_dict())
    lab = [x for x in n.columns if x not in ['image', 'patient', 'view', 'age', 'sex', 'source', 'split']]
    print((c[lab] == 1).sum().to_dict()); print((c[lab] == -1).sum().to_dict())
