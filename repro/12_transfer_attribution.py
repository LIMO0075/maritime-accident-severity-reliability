"""Which audit correction moved the B0 transfer results? Toggle one correction at a time."""
from common import *
from harmonise import *
from sklearn.ensemble import HistGradientBoostingClassifier
ca = pd.read_pickle(os.path.join(DATA, 'canada.pkl')); ca = ca[ca.yr >= 2014]; uk = pd.read_pickle(os.path.join(DATA, 'uk.pkl')); uk = uk[uk.commercial]
def frames(flag_missing_foreign, zero_len_missing_ca):
    c = ca.copy()
    if flag_missing_foreign: c['foreign'] = c.foreign.fillna(1.0)
    if zero_len_missing_ca: pass
    else: c['log_len'] = np.log1p(c.Length_Meters.clip(lower=0)); c['log_gt'] = np.log1p(c.GrossTonnage.clip(lower=0))
    u = uk.copy()
    if flag_missing_foreign: u['foreign'] = u.foreign.fillna(1.0)
    return canada_shared(c), uk_shared(u)
rows = []
for name, fm, zl, l2 in [('final', False, True, 1.0), ('missing flag counted as foreign', True, True, 1.0), ('Canada zero length/tonnage kept as 0', False, False, 1.0), ('GB without l2 regularisation', False, True, 0.0), ('all three as in draft', True, False, 0.0)]:
    C, U = frames(fm, zl); F = CAT0 + NUM0
    for kind in ['LR', 'GB']:
        for sn, S, T in [('Canada -> UK', C, U), ('UK -> Canada', U, C)]:
            m = make(pre_ca(CAT0, NUM0), kind)
            if kind == 'GB': m.set_params(m__l2_regularization=l2)
            p = m.fit(S[F], S.y_own).predict_proba(T[F])[:, 1]; rows.append(dict(variant=name, model=kind, direction=sn, AUROC=round(roc_auc_score(T.y_own, p), 3)))
t = pd.DataFrame(rows).pivot_table(index=['variant'], columns=['model', 'direction'], values='AUROC'); save(t.reset_index(), 'transfer_attribution_B0.csv'); print(t.to_string())
