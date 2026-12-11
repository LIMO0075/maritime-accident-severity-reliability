"""Extension step 1: model selection on TRAINING-PERIOD data only (protocol: extension/PROTOCOL.md).
Test-period records are dropped immediately after loading and never touched here."""
from ext_common import *
import pickle, sys, time
country = sys.argv[1]
if country == 'Canada':
    d = pd.read_pickle(os.path.join(DATA, 'canada.pkl')); d = d[(d.yr >= 2014) & (d.yr <= 2021)].reset_index(drop=True)
    d['year'] = d.yr; ylab = 'y_main'; cat, num, minf = CA_S2_CAT, CA_S2_NUM, 20; VAL = [2018, 2019, 2020, 2021]
else:
    d = pd.read_pickle(os.path.join(DATA, 'uk.pkl')); d = d[d.commercial & (d.Year_Reported <= 2023)].reset_index(drop=True)
    d['year'] = d.Year_Reported; ylab = 'y_vs'; cat, num, minf = UK_S2_CAT, UK_S2_NUM, 10; VAL = [2022, 2023]
assert d.year.max() <= (2021 if country == 'Canada' else 2023)   # no test-period record
y = d[ylab].values
configs = [('LR baseline', dict(C=0.3), 'none')] + [(f, p, w) for f, g in GRIDS.items() for p in g for w in ['none', 'balanced']]
vmask = d.year.isin(VAL).values; yv = y[vmask]; vyear = d.year.values[vmask]
oof = {}; t0 = time.time()
for i, (fam, p, w) in enumerate(configs):
    pr = np.full(len(d), np.nan)
    for t in VAL:
        tr = (d.year < t).values; va = (d.year == t).values
        pr[va] = Fitted(fam, p, w, cat, num, minf).fit(d[tr], y[tr]).predict(d[va])
    oof[i] = pr[vmask]
    print(i, fam, p, w, round(time.time() - t0), 's', flush=True)
rows = []
for i, (fam, p, w) in enumerate(configs):
    for ck in (['none'] if fam == 'LR baseline' else ['none', 'platt', 'isotonic']):
        q = np.zeros(len(yv))
        for t in VAL:
            o = vyear != t; k = vyear == t
            q[k] = Cal(ck).fit(oof[i][o], yv[o])(oof[i][k]) if ck != 'none' else clip(oof[i][k])
        rows.append(dict(cfg=i, family=fam, params=json.dumps(p), weight=w, calibration=ck, log_loss=recs_loss(yv, q).mean(),
                         AUROC=roc_auc_score(yv, q), AUPRC=average_precision_score(yv, q), Brier=brier_score_loss(yv, q), _q=q))
R = pd.DataFrame(rows)
best = R.loc[R.groupby('family').log_loss.idxmin()].set_index('family')
mn = best.log_loss.idxmin(); qmin = best.loc[mn, '_q']
rng = np.random.default_rng(3); B = [rng.integers(0, len(yv), len(yv)) for _ in range(1000)]
lm = recs_loss(yv, qmin)
for f in best.index:
    lf = recs_loss(yv, best.loc[f, '_q']); diffs = [lf[b].mean() - lm[b].mean() for b in B]
    best.loc[f, 'diff_vs_min'] = lf.mean() - lm.mean(); best.loc[f, 'se_diff'] = np.std(diffs)
best['within_1se'] = best.diff_vs_min <= best.se_diff.replace(0, np.nan).fillna(0) + 1e-12
sel = next(f for f in ORDER if f in best.index and best.loc[f, 'within_1se'])
s = best.loc[sel]
# final fit on the full training period; calibrator from pooled OOF predictions of the selected configuration
fam, p, w, ck = sel, json.loads(s.params), s.weight, s.calibration
final = Fitted(fam, p, w, cat, num, minf).fit(d, y)
cal = Cal(ck).fit(oof[int(s.cfg)], yv) if ck != 'none' else Cal('none')
base = Fitted('LR baseline', dict(C=0.3), 'none', cat, num, minf).fit(d, y)
out = dict(country=country, selected_family=fam, params=p, weight=w, calibration=ck, train_base_rate=float(y.mean()),
           n_train=len(d), severe_train=int(y.sum()), n_validation=int(len(yv)), severe_validation=int(yv.sum()), validation_years=VAL)
R.drop(columns='_q').to_csv(os.path.join(EXT, f'selection_all_{country}.csv'), index=False)
best.drop(columns='_q').reset_index().to_csv(os.path.join(EXT, f'selection_family_best_{country}.csv'), index=False)
# family winners are refitted too, for DESCRIPTIVE test reporting only (never used to change the selection)
fw = {}
for f in best.index:
    b = best.loc[f]; ff = Fitted(f, json.loads(b.params), b.weight, cat, num, minf).fit(d, y)
    fw[f] = (ff, Cal(b.calibration).fit(oof[int(b.cfg)], yv) if b.calibration != 'none' else Cal('none'))
pk = os.path.join(EXT, f'locked_{country}.pkl'); pickle.dump(dict(selected=(final, cal), baseline=base, family_winners=fw, spec=out), open(pk, 'wb'))
out['locked_file_sha256'] = sha(pk); out['locked_at_utc'] = pd.Timestamp.utcnow().isoformat()
json.dump(out, open(os.path.join(EXT, f'SELECTION_{country}.json'), 'w'), indent=1)
pd.set_option('display.width', 250); print(best.drop(columns='_q').to_string()); print(json.dumps(out, indent=1))
