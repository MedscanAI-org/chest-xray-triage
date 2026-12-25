"""Adds the trained normal-or-not-normal target (column Abnormal) to the merged label file -> /data/all_meta_final.csv.
VinDr training images: 0 if all three radiologists read the image as normal, 1 if at least two agree on any finding (also findings outside our list), ignored otherwise.
VinDr test images: 1 if the consensus has any finding, else 0. Tuberculosis sets: tuberculosis 1, normal 0.
NIH: 1 if any of its 14 labels is set, 0 for "No Finding" (text-mined, so noisier). Both classes are kept so the output cannot learn "NIH image = abnormal".
CheXpert: ignored, because a normal image cannot be told from its labels."""
import pandas as pd, numpy as np
F = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Effusion', 'Emphysema', 'Fibrosis', 'Infiltration', 'Mass', 'Nodule', 'Pleural_Thickening', 'Pneumonia', 'Pneumothorax', 'Hernia']
m = pd.read_csv('/data/all_meta_vd768.csv', low_memory=False)
tr = pd.read_csv('/data/vindr_drive/train.csv'); te = pd.read_csv('/data/vindr_hf/testset/test.csv')
v = tr[tr.class_name != 'No finding'].groupby(['image_id', 'class_name']).rad_id.nunique().groupby('image_id').max()  # most radiologists agreeing on one finding
iid = m.image.str.extract(r'vindr768/(.*)\.jpg')[0]; ab = np.full(len(m), -1.0)
nih = (m.source == 'nih').values; ab[nih] = (m.loc[nih, F] == 1).any(axis=1).astype(float)
tb = (m.source == 'tb').values; ab[tb] = (m.loc[tb, 'Tuberculosis'] == 1).astype(float)
vd = ((m.source == 'vindr') & (m.split != 'test')).values; n = iid[vd].map(v).fillna(0).values; ab[vd] = np.where(n >= 2, 1.0, np.where(n == 1, -1.0, 0.0))
vt = ((m.source == 'vindr') & (m.split == 'test')).values; ab[vt] = iid[vt].isin(set(te[te.class_name != 'No finding'].image_id)).astype(float)
m['Abnormal'] = ab; m.to_csv('/data/all_meta_final.csv', index=False)
print(m.groupby(['source', 'split']).Abnormal.value_counts().unstack(fill_value=0).to_string())
