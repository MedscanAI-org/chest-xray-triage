"""Normal-or-not-normal from an existing model, without retraining: the abnormality score of an image is its highest finding probability.
Truth from the labels: normal = every finding 0; abnormal = at least one finding 1; images with only ignored labels are left out.
CheXpert is skipped: it does not label seven of the findings, so a normal image cannot be told from its labels."""
import sys, glob, json, numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
for f in sorted(glob.glob(sys.argv[1] + '/preds_*.npz')):
    d = np.load(f, allow_pickle=True); P, Y, L = d['P'], d['Y'], list(d['labels'])
    use = [i for i, l in enumerate(L) if l != 'Tuberculosis' or 'preds_tb' in f]  # the tuberculosis output is only meaningful on the tuberculosis sets
    pos = (Y == 1).any(1); neg = (Y[:, use] == 0).all(1) & ~pos; ok = pos | neg; y = pos[ok].astype(int); out = {}  # NIH does not label tuberculosis, so that column is skipped there
    if neg.sum() < 5 or pos.sum() < 5: print(f.split('/')[-1], 'skipped: normal images cannot be told from the labels'); continue
    for name, s in [('max', P[:, use].max(1)), ('noisy_or', 1 - np.prod(1 - P[:, use], 1))]:
        s = s[ok]; fpr, tpr, th = roc_curve(y, s); e = int(np.argmin(np.abs(tpr - (1 - fpr))))
        out[name] = dict(auc=round(float(roc_auc_score(y, s)), 4), balanced=round(float((tpr[e] + 1 - fpr[e]) / 2), 4),
                         spec_at_sens90=round(float(1 - fpr[int(np.argmax(tpr >= 0.90))]), 4), spec_at_sens95=round(float(1 - fpr[int(np.argmax(tpr >= 0.95))]), 4))
    print(f.split('/')[-1], 'normal', int(neg.sum()), 'abnormal', int(pos.sum()), 'left out', int((~ok).sum()), json.dumps(out), flush=True)
