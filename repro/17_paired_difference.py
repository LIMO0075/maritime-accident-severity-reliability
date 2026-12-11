"""Paired bootstrap of the AUROC difference (local minus transferred) on the identical destination records."""
from common import *
import pickle
P = pickle.load(open(os.path.join(DATA, 'transfer_matched_preds.pkl'), 'rb')); rows = []; rng = np.random.default_rng(11)
for (ver, kind, sn, exp) in P:
    if not exp.startswith('local'): continue
    y, pl = P[(ver, kind, sn, exp)]; _, pe = P[(ver, kind, sn, 'external (source model unchanged)')]
    d = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i): d.append(roc_auc_score(y[i], pl[i]) - roc_auc_score(y[i], pe[i]))
    rows.append(dict(version=ver[:45], model=kind, direction=f'{sn} -> {"UK" if sn == "Canada" else "Canada"}', AUROC_local=round(roc_auc_score(y, pl), 3), AUROC_transferred=round(roc_auc_score(y, pe), 3),
                     difference=round(roc_auc_score(y, pl) - roc_auc_score(y, pe), 3), diff_lo=round(np.percentile(d, 2.5), 3), diff_hi=round(np.percentile(d, 97.5), 3)))
t = pd.DataFrame(rows); save(t, 'transfer_paired_difference.csv'); pd.set_option('display.width', 250); print(t.to_string(index=False))
