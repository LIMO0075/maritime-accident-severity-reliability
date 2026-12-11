"""Extension step 2: ONE-TIME test evaluation of the locked selections (protocol: extension/PROTOCOL.md).
Selected model and Version 2 baseline are the primary comparison; family winners are descriptive only."""
from ext_common import *
import pickle
from scipy.stats import spearmanr
rows, diffs, imp = [], [], []
for country in ['Canada', 'UK']:
    spec = json.load(open(os.path.join(EXT, f'SELECTION_{country}.json'))); pk = os.path.join(EXT, f'locked_{country}.pkl')
    assert sha(pk) == spec['locked_file_sha256'], 'locked file changed'
    L = pickle.load(open(pk, 'rb'))
    if country == 'Canada':
        d = pd.read_pickle(os.path.join(DATA, 'canada.pkl')); d = d[d.yr >= 2014].reset_index(drop=True); d['year'] = d.yr; ylab = 'y_main'; cut = 2021
    else:
        d = pd.read_pickle(os.path.join(DATA, 'uk.pkl')); d = d[d.commercial].reset_index(drop=True); d['year'] = d.Year_Reported; ylab = 'y_vs'; cut = 2023
    tr = d[d.year <= cut].reset_index(drop=True); te = d[d.year > cut].reset_index(drop=True); y = te[ylab].values; ybar = spec['train_base_rate']
    fin, cal = L['selected']; P = {'V2 baseline (LR)': L['baseline'].predict(te), f"Selected: {spec['selected_family']}": cal(fin.predict(te))}
    for f, (m, c) in L['family_winners'].items(): P[f'[descriptive] {f} family winner'] = c(m.predict(te))
    for k, p in P.items():
        r = dict(country=country, model=k); r.update(full_metrics(y, p, ybar)); rows.append(r)
    rng = np.random.default_rng(11); pb = P['V2 baseline (LR)']
    for k, p in P.items():
        if k.startswith('V2'): continue
        da, db = [], []
        for _ in range(2000):
            i = rng.integers(0, len(y), len(y))
            if 0 < y[i].sum() < len(i):
                da.append(roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], pb[i])); db.append(brier_score_loss(y[i], p[i]) - brier_score_loss(y[i], pb[i]))
        diffs.append(dict(country=country, model=k, dAUROC=round(roc_auc_score(y, p) - roc_auc_score(y, pb), 3), dAUROC_lo=round(np.percentile(da, 2.5), 3), dAUROC_hi=round(np.percentile(da, 97.5), 3),
                          dBrier=round(brier_score_loss(y, p) - brier_score_loss(y, pb), 5), dBrier_lo=round(np.percentile(db, 2.5), 5), dBrier_hi=round(np.percentile(db, 97.5), 5)))
    # explanations: grouped permutation importance on TRAINING data (increase in log loss), 5 repeats
    F = (CA_S2_CAT + CA_S2_NUM) if country == 'Canada' else (UK_S2_CAT + UK_S2_NUM)
    models = {'V2 baseline (LR)': (L['baseline'], Cal('none'))}; models.update({f: v for f, v in L['family_winners'].items()})
    ytr = tr[ylab].values; g = np.random.default_rng(0)
    for k, (m, c) in models.items():
        base_ll = recs_loss(ytr, c(m.predict(tr))).mean()
        for v in F:
            inc = []
            for _ in range(5):
                X = tr.copy(); X[v] = X[v].values[g.permutation(len(X))]; inc.append(recs_loss(ytr, c(m.predict(X))).mean() - base_ll)
            imp.append(dict(country=country, model=k, variable=v, importance=np.mean(inc)))
R = pd.DataFrame(rows); D = pd.DataFrame(diffs); I = pd.DataFrame(imp)
R.to_csv(os.path.join(EXT, 'test_results.csv'), index=False); D.to_csv(os.path.join(EXT, 'test_paired_vs_baseline.csv'), index=False); I.to_csv(os.path.join(EXT, 'importance.csv'), index=False)
agree = []
for (c, m), s in I.groupby(['country', 'model']):
    b = I[(I.country == c) & (I.model == 'V2 baseline (LR)')].set_index('variable').importance; s = s.set_index('variable').importance
    agree.append(dict(country=c, model=m, spearman_vs_LR=round(spearmanr(s, b.loc[s.index]).correlation, 2), top3=', '.join(s.sort_values(ascending=False).index[:3])))
pd.DataFrame(agree).to_csv(os.path.join(EXT, 'importance_agreement.csv'), index=False)
pd.set_option('display.width', 300, 'display.max_columns', 40)
print(R[['country', 'model', 'n_severe', 'AUROC', 'AUROC_lo', 'AUROC_hi', 'AUPRC', 'Brier', 'Brier_constant', 'Brier_skill', 'cal_slope', 'citl', 'OE', 'top10pct_capture', 'log_loss']].to_string(index=False))
print(D.to_string(index=False)); print(pd.DataFrame(agree).to_string(index=False))
