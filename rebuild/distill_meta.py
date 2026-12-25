"""Soft targets for a student model: teacher probabilities on the training split, mixed with the labels where a label exists.
Usage: python distill_meta.py <meta.csv> <dir with preds_<source>_train.npz> <out.csv> <weight of the label, e.g. 0.5>"""
import sys, numpy as np, pandas as pd
meta, pred_dir, out, w = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
EX = 'source,image,patient,view,age,sex,split,No Finding'.split(',')
M = pd.read_csv(meta, low_memory=False); LAB = [c for c in M.columns if c not in EX]
M[LAB] = M[LAB].astype('float32')
for src in sorted(M.source.unique()):
    z = np.load('%s/preds_%s_train.npz' % (pred_dir, src), allow_pickle=True)
    assert list(z['labels']) == LAB, 'label order differs'
    idx = M.index[(M.split == 'train') & (M.source == src)]
    Y = M.loc[idx, LAB].values; P = z['P']
    assert P.shape == Y.shape and np.array_equal(z['Y'], Y), 'rows differ for ' + src
    T = np.where(Y >= 0, w * Y + (1 - w) * P, P)  # labelled: mix of label and teacher; ignored (-1): teacher only
    M.loc[idx, LAB] = T.astype('float32')
    print(src, len(idx), 'labelled share %.3f' % (Y >= 0).mean(), 'mean target %.4f' % T.mean(), flush=True)
M.to_csv(out, index=False); print('wrote', out, len(M), flush=True)
