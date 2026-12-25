"""VinDr-CXR -> JPEGs (longest side 768) and rows in the merged label file /data/all_meta_vd.csv.
Training images: two public PNG copies on Hugging Face (Benxelua/vindr-png-yolo-rescale and -demo), which together hold 13,780 of the 15,000
training images, normal and abnormal in the same proportion. The zip on the user's Drive holds only the 4,394 abnormal images, so it is not used:
mixing a second image conversion in for abnormal images only would let the model tell normal from abnormal by the file's origin.
Labels: train.csv (three radiologists per image).
Test images: the official 3,000-image test set with radiologist-consensus labels (kept as split 'test', never used for training or tuning).
Train label per class: 1 if at least two of the three radiologists marked it, -1 (ignored in the loss) if exactly one did, 0 if none did.
Adds the column Nodule_or_Mass, because VinDr labels nodule and mass as one finding."""
import os, sys, glob, cv2, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
SRC, TR, TE, OUT, S = ['/data/vindr_hf/bx_rescale', '/data/vindr_hf/bx_demo'], '/data/vindr_drive/train.csv', '/data/vindr_hf/testset', '/data/vindr768', 768
MAP = {'Atelectasis': 'Atelectasis', 'Cardiomegaly': 'Cardiomegaly', 'Consolidation': 'Consolidation', 'Infiltration': 'Infiltration',
       'Pleural effusion': 'Effusion', 'Pleural thickening': 'Pleural_Thickening', 'Pneumothorax': 'Pneumothorax',
       'Pulmonary fibrosis': 'Fibrosis', 'Nodule/Mass': 'Nodule_or_Mass'}
TEST_ONLY = {'Edema': 'Edema', 'Emphysema': 'Emphysema'}  # annotated in the test set only
os.makedirs(OUT, exist_ok=True)

def save(buf, iid):
    o = os.path.join(OUT, iid + '.jpg')
    if os.path.exists(o): return iid, True
    im = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None: return iid, False
    if im.ndim == 3: im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if im.dtype != np.uint8: im = cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    h, w = im.shape; k = S / max(h, w)
    if k < 1: im = cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    return iid, bool(cv2.imwrite(o, im, [cv2.IMWRITE_JPEG_QUALITY, 95]))
def from_file(t):
    try: return save(open(t[1], 'rb').read(), t[0])
    except Exception as e: print('BAD', t[1], e, flush=True); return t[0], False

if __name__ == '__main__':
    M = pd.read_csv('/data/all_meta_tb.csv', low_memory=False)
    LAB = [c for c in M.columns if c not in 'image,patient,view,age,sex,source,split,No Finding'.split(',')]
    tr = pd.read_csv(TR); te = pd.read_csv(os.path.join(TE, 'test.csv'))
    assert not set(tr.image_id) & set(te.image_id), 'train and test image ids overlap'
    names = {}
    for d in SRC[::-1]:  # the first folder in SRC wins when an image is in both
        names.update({os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob(os.path.join(d, 'images', '*', '*.png'))})
    ids = sorted(set(tr.image_id)); miss = [i for i in ids if i not in names]  # augmented copies (names ending _aug) are not image ids and are skipped
    print('train ids', len(ids), 'found', len(ids) - len(miss), 'missing', len(miss), 'from first source', sum(names[i].startswith(SRC[0]) for i in ids if i in names), flush=True)
    tef = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob(os.path.join(TE, '*.png'))}
    with ProcessPoolExecutor(15) as ex:
        ok = dict(ex.map(from_file, [(i, names[i]) for i in ids if i in names], chunksize=16))
        ok.update(ex.map(from_file, sorted(tef.items()), chunksize=16))
    print('written', sum(ok.values()), 'failed', sum(not v for v in ok.values()), flush=True)

    def rows(df, ids, split, consensus):
        v = df[df.class_name != 'No finding'].groupby(['image_id', 'class_name']).rad_id.nunique().unstack(fill_value=0) if not consensus \
            else df[df.class_name != 'No finding'].assign(n=1).groupby(['image_id', 'class_name']).n.max().unstack(fill_value=0)
        v = v.reindex(ids, fill_value=0); normal = (v.sum(1) == 0).values
        R = pd.DataFrame({'image': ['vindr768/%s.jpg' % i for i in ids], 'patient': ['vd_' + i for i in ids], 'view': 'PA', 'source': 'vindr', 'split': split})
        m = dict(MAP, **(TEST_ONLY if consensus else {}))
        for c in LAB + ['Nodule_or_Mass']: R[c] = np.where(normal, 0.0, -1.0)  # findings VinDr does not label: 0 on images read as normal, ignored otherwise
        for src, dst in m.items():
            n = v[src].values if src in v else np.zeros(len(ids))
            R[dst] = np.where(n >= 1, 1.0, 0.0) if consensus else np.where(n >= 2, 1.0, np.where(n == 1, -1.0, 0.0))
        nm = R['Nodule_or_Mass'].values
        for c in ['Nodule', 'Mass']: R[c] = np.where(nm == 0, 0.0, -1.0)  # which of the two it is cannot be told from the combined label
        R['No Finding'] = normal.astype(float); return R
    rng = np.random.RandomState(42); A = rows(tr, ids, 'train', False)
    for g in [A.index[A['No Finding'] == 1].values, A.index[A['No Finding'] == 0].values]:  # 10 % validation, stratified by normal / abnormal
        A.loc[rng.choice(g, len(g) // 10, replace=False), 'split'] = 'val'
    B = rows(te, sorted(set(te.image_id)), 'test', True)
    V = pd.concat([A, B]); V = V[V.image.map(lambda p: ok.get(os.path.basename(p)[:-4], False))]
    M['Nodule_or_Mass'] = np.where(M.source == 'nih', M[['Nodule', 'Mass']].max(1), np.where(M.source == 'chexpert', -1.0, M.get('Nodule', 0)))
    out = pd.concat([M, V], ignore_index=True); out.to_csv('/data/all_meta_vd.csv', index=False)
    print(out.groupby(['source', 'split']).size().to_dict())
    for s in ['train', 'val', 'test']:
        d = V[V.split == s]; print(s, len(d), 'normal', int(d['No Finding'].sum()), {c: (int((d[c] == 1).sum()), int((d[c] == -1).sum())) for c in list(MAP.values()) + list(TEST_ONLY.values())})
