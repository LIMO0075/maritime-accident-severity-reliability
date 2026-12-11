"""Decision curves and class-conditional split-conformal sets for facts-only LR."""
from common import *
import pickle
ca = pd.read_pickle(os.path.join(DATA, 'canada.pkl')); ca = ca[ca.yr >= 2014]
uk = pd.read_pickle(os.path.join(DATA, 'uk.pkl')); uk = uk[uk.commercial]
def go(df, c, n, lab, yr, a, b, pre):
    tr = df[yr <= a]; cal = df[(yr > a) & (yr <= b)]; te = df[yr > b]
    m = make(pre(c, n), 'LR').fit(tr[c + n], tr[lab]); P = lambda x: m.predict_proba(x[c + n])[:, 1]
    return P(cal), cal[lab].values, P(te), te[lab].values, (len(tr), len(cal), len(te)), tr[lab].mean()
res = {'Canada': go(ca, CA_S2_CAT, CA_S2_NUM, 'y_main', ca.yr, 2019, 2021, pre_ca), 'UK': go(uk, UK_S2_CAT, UK_S2_NUM, 'y_vs', uk.Year_Reported, 2021, 2023, pre_uk)}
alpha = 0.1; rows = []; dca = []
for k, (pc, yc, pt, yt, sz, prev_tr) in res.items():
    q = {}
    for cl in (0, 1):
        s = np.sort((1 - pc) if cl == 1 else pc)[yc == cl] if False else np.sort(((1 - pc) if cl == 1 else pc)[yc == cl])
        nn = len(s); r = int(np.ceil((nn + 1) * (1 - alpha))); q[cl] = s[r - 1] if r <= nn else np.inf
    inc1 = (1 - pt) <= q[1]; inc0 = pt <= q[0]
    sets = np.where(inc1 & inc0, 'both', np.where(inc1, 'severe only', np.where(inc0, 'not-severe only', 'empty')))
    vc = pd.Series(sets).value_counts(normalize=True); sv = pd.Series(sets)[yt == 1].value_counts(normalize=True)
    rows.append(dict(dataset=k, n_train=sz[0], n_cal=sz[1], cal_severe=int(yc.sum()), n_test=sz[2], test_severe=int(yt.sum()), test_AUROC=round(roc_auc_score(yt, pt), 3),
                     coverage_severe=round(inc1[yt == 1].mean(), 3), coverage_not_severe=round(inc0[yt == 0].mean(), 3),
                     **{'share_' + a.replace(' ', '_'): round(float(vc.get(a, 0)), 3) for a in ['not-severe only', 'both', 'severe only', 'empty']},
                     severe_get_severe_only=round(float(sv.get('severe only', 0)), 3), severe_get_both=round(float(sv.get('both', 0)), 3), severe_get_not_severe_only=round(float(sv.get('not-severe only', 0)), 3)))
    n = len(yt); prev = yt.mean()
    for t in np.round(np.linspace(0.005, 0.15, 59), 4):
        nb = (((pt >= t) & (yt == 1)).sum() - ((pt >= t) & (yt == 0)).sum() * t / (1 - t)) / n
        dca.append(dict(dataset=k, threshold=t, net_benefit_model=round(nb, 5), net_benefit_treat_all=round(prev - (1 - prev) * t / (1 - t), 5)))
save(pd.DataFrame(rows), 'conformal.csv'); d = pd.DataFrame(dca); save(d, 'decision_curve.csv')
print(pd.DataFrame(rows).T.to_string())
for k in res:
    x = d[d.dataset == k]; ok = x[(x.net_benefit_model > x.net_benefit_treat_all) & (x.net_benefit_model > 0)]
    print(k, 'model beats both defaults from', ok.threshold.min(), 'to', ok.threshold.max(), '| at 5%:', x.iloc[(x.threshold - .05).abs().argsort().iloc[0]][['net_benefit_model', 'net_benefit_treat_all']].to_dict())
pickle.dump(res, open(os.path.join(DATA, 'conformal_preds.pkl'), 'wb'))
