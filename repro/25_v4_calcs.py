"""Version 4 calculations B1-B7 (criteria fixed beforehand in v4_calcs/MATERIAL_CHANGE_CRITERIA.md).
No model is selected or modified here; locked Version 3 models/predictions are reused. B1 and B7 use previously examined test periods (exploratory)."""
from ext_common import *
import pickle, re
from scipy.stats import spearmanr
from scipy.optimize import brentq
OUT = os.path.join(ROOT, 'v4_calcs'); os.makedirs(OUT, exist_ok=True)
ca = pd.read_pickle(os.path.join(DATA, 'canada.pkl')); ca14 = ca[ca.yr >= 2014].reset_index(drop=True)
uk = pd.read_pickle(os.path.join(DATA, 'uk.pkl')); ukc = uk[uk.commercial].reset_index(drop=True)
rng = np.random.default_rng(2026)
summary = {}
# ---------------- B1: intervals for Brier skill (primary F2 LR) and net benefit (decision-curve models)
b1 = []
for c, d, yr, lab, cat, num, cut, pre in [('Canada', ca14, ca14.yr, 'y_main', CA_S2_CAT, CA_S2_NUM, 2021, pre_ca), ('UK', ukc, ukc.Year_Reported, 'y_vs', UK_S2_CAT, UK_S2_NUM, 2023, pre_uk)]:
    tr = d[yr <= cut]; te = d[yr > cut]; y = te[lab].values; ybar = tr[lab].mean()
    p = make(pre(cat, num), 'LR').fit(tr[cat + num], tr[lab]).predict_proba(te[cat + num])[:, 1]
    bs = lambda yy, pp: 1 - brier_score_loss(yy, pp) / brier_score_loss(yy, np.full(len(yy), ybar))
    v = [bs(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(2000))]
    b1.append(dict(country=c, measure='Brier skill (primary F2 LR, test period)', AUROC_check=round(roc_auc_score(y, p), 3), estimate=round(bs(y, p), 4), lo=round(np.percentile(v, 2.5), 4), hi=round(np.percentile(v, 97.5), 4)))
R = pickle.load(open(os.path.join(DATA, 'conformal_preds.pkl'), 'rb'))
for c, t in [('Canada', 0.02), ('Canada', 0.05), ('UK', 0.02), ('UK', 0.05)]:
    _, _, pt, yt, _, _ = R[c]
    def nb(yy, pp):
        n = len(yy); m = (((pp >= t) & (yy == 1)).sum() - ((pp >= t) & (yy == 0)).sum() * t / (1 - t)) / n
        prev = yy.mean(); all_ = prev - (1 - prev) * t / (1 - t); return m, m - max(0, all_)
    est = nb(yt, pt); v = np.array([nb(yt[i], pt[i]) for i in (rng.integers(0, len(yt), len(yt)) for _ in range(2000))])
    b1.append(dict(country=c, measure=f'net benefit at {t:.0%} (decision-curve model)', estimate=round(est[0], 5), lo=round(np.percentile(v[:, 0], 2.5), 5), hi=round(np.percentile(v[:, 0], 97.5), 5)))
    b1.append(dict(country=c, measure=f'net benefit advantage over best default at {t:.0%}', estimate=round(est[1], 5), lo=round(np.percentile(v[:, 1], 2.5), 5), hi=round(np.percentile(v[:, 1], 97.5), 5)))
B1 = pd.DataFrame(b1); B1.to_csv(os.path.join(OUT, 'B1_intervals.csv'), index=False)
bsk = B1[B1.measure.str.startswith('Brier')]; nbm = B1[B1.measure.isin(['net benefit at 2% (decision-curve model)', 'net benefit at 5% (decision-curve model)'])]
crit_nb = nbm[((nbm.country == 'Canada') & nbm.measure.str.contains('2%')) | ((nbm.country == 'UK') & nbm.measure.str.contains('5%'))]
summary['B1_material'] = bool((bsk.hi <= 0).all() or (crit_nb.hi <= 0).any())
# ---------------- B2: development-period out-of-fold permutation importance
b2 = []
for c in ['Canada', 'UK']:
    if c == 'Canada': d = ca[(ca.yr >= 2014) & (ca.yr <= 2021)].reset_index(drop=True); d['year'] = d.yr; lab = 'y_main'; cat, num, minf, VAL = CA_S2_CAT, CA_S2_NUM, 20, [2018, 2019, 2020, 2021]
    else: d = uk[uk.commercial & (uk.Year_Reported <= 2023)].reset_index(drop=True); d['year'] = d.Year_Reported; lab = 'y_vs'; cat, num, minf, VAL = UK_S2_CAT, UK_S2_NUM, 10, [2022, 2023]
    fb = pd.read_csv(os.path.join(EXT, f'selection_family_best_{c}.csv')).set_index('family'); F = cat + num
    for fam in ['LR baseline', 'LR', 'EBM', 'LightGBM', 'CatBoost']:
        prm = json.loads(fb.loc[fam, 'params']); w = fb.loc[fam, 'weight']
        imp = {v: [] for v in F}
        for t in VAL:
            trn = d[d.year < t]; val = d[d.year == t].reset_index(drop=True); yv = val[lab].values
            m = Fitted(fam, prm, w, cat, num, minf).fit(trn, trn[lab]); base = recs_loss(yv, clip(m.predict(val))).mean()
            g = np.random.default_rng(t)
            for v in F:
                for _ in range(5):
                    X = val.copy(); X[v] = X[v].values[g.permutation(len(X))]; imp[v].append(recs_loss(yv, clip(m.predict(X))).mean() - base)
        for v in F: b2.append(dict(country=c, model=fam, variable=v, importance=float(np.mean(imp[v])), sd=float(np.std(imp[v]))))
        print('B2', c, fam, flush=True)
B2 = pd.DataFrame(b2); B2.to_csv(os.path.join(OUT, 'B2_importance_development_oof.csv'), index=False)
ag = []
for c in ['Canada', 'UK']:
    s = B2[B2.country == c].pivot(index='variable', columns='model', values='importance')
    for fam in ['LR', 'EBM', 'LightGBM', 'CatBoost']:
        a = spearmanr(s[fam], s['LR baseline']).correlation; pos = (s[fam] > 0) & (s['LR baseline'] > 0)
        b = spearmanr(s.loc[pos, fam], s.loc[pos, 'LR baseline']).correlation if pos.sum() >= 3 else np.nan
        top3 = list(s[fam].sort_values(ascending=False).index[:3])
        ag.append(dict(country=c, model=fam, spearman_all=round(a, 2), spearman_positive_only=round(b, 2), n_positive=int(pos.sum()), top3=', '.join(top3)))
    ag.append(dict(country=c, model='LR baseline', spearman_all=1.0, spearman_positive_only=1.0, n_positive=int((s['LR baseline'] > 0).sum()), top3=', '.join(s['LR baseline'].sort_values(ascending=False).index[:3])))
AG = pd.DataFrame(ag); AG.to_csv(os.path.join(OUT, 'B2_agreement.csv'), index=False)
size = {'Canada': {'log_len', 'log_gt'}, 'UK': {'llen', 'lgt'}}
flex = AG[AG.model.isin(['EBM', 'LightGBM', 'CatBoost'])]
size_ok = all(bool(set(r.top3.split(', ')) & size[r.country]) for r in AG.itertuples())
summary['B2_material'] = bool((flex.spearman_all >= 0.80).all() or not size_ok)
uk_rank = B2[B2.country == 'UK'].pivot(index='variable', columns='model', values='importance').rank(ascending=False)
summary['B2_uk_age_rank_LR_vs_CatBoost'] = (int(uk_rank.loc['age', 'LR baseline']), int(uk_rank.loc['age', 'CatBoost']))
# ---------------- B3: missingness check on training years only (same rule as Table S1)
src = open(os.path.join(ROOT, '13_availability.py')).read()
src = src.replace(".query('yr >= 2014')", ".query('yr >= 2014 and yr <= 2021')").replace(".query('commercial')", ".query('commercial and Year_Reported <= 2023')")
src = src.replace("save(t, 'table_s1_predictor_availability.csv')", "t.to_csv(os.path.join(ROOT, 'v4_calcs', 'B3_table_s1_training_years.csv'), index=False)")
assert src.count('yr <= 2021') == 1 and src.count('Year_Reported <= 2023') == 1
exec(compile(src, 'b3', 'exec'), {'__name__': 'b3', '__file__': os.path.join(ROOT, '13_availability.py')})
v3 = pd.read_csv(os.path.join(RES, 'table_s1_predictor_availability.csv')); v4 = pd.read_csv(os.path.join(OUT, 'B3_table_s1_training_years.csv'))
B3 = v3[['dataset', 'variable', 'group', 'AUROC_missing_alone', 'flag']].merge(v4[['dataset', 'variable', 'AUROC_missing_alone', 'flag', 'missing_share']], on=['dataset', 'variable'], suffixes=('_v3_all_years', '_training_only'))
B3.to_csv(os.path.join(OUT, 'B3_comparison.csv'), index=False)
f = lambda s: s.fillna('').astype(str).str.len() > 0
lost = B3[f(B3.flag_v3_all_years) & ~f(B3.flag_training_only)]
rev = B3[f(B3.flag_v3_all_years) & (np.sign(B3.AUROC_missing_alone_v3_all_years - 0.5) != np.sign(B3.AUROC_missing_alone_training_only - 0.5))]
F2vars = set(CA_S2_CAT + CA_S2_NUM) | set(UK_S2_CAT + UK_S2_NUM)
newF2 = B3[~f(B3.flag_v3_all_years) & f(B3.flag_training_only) & B3.variable.isin(F2vars)]
summary['B3_lost_flags'] = lost[['dataset', 'variable']].values.tolist(); summary['B3_reversed'] = rev[['dataset', 'variable']].values.tolist(); summary['B3_new_F2_flags'] = newF2[['dataset', 'variable']].values.tolist()
summary['B3_material'] = bool(len(lost) or len(rev) or len(newF2))
# ---------------- B4: Table S6 regenerated from the current pipeline (+ withdrawn crew rule as its own row)
src = open(os.path.join(ROOT, '11_cleaning_ablation.py')).read()
src = src.replace("rows.append(dict(variant='no cleaning (stage 2)', **run(x)))", "rows.append(dict(variant='no cleaning (stage 2)', **run(x)))\nxc = d.copy(); raw_crew = d.OccID.map(vp.NumberOfCrew); xc['NumberOfCrew'] = raw_crew.where(raw_crew != 0).values; rows.append(dict(variant='apply withdrawn rule: crew = 0 as missing', **run(xc)))")
src = src.replace("save(t, 'canada_cleaning_ablation.csv')", "t.to_csv(os.path.join(ROOT, 'v4_calcs', 'B4_table_s6_regenerated.csv'), index=False)")
exec(compile(src, 'b4', 'exec'), {'__name__': 'b4', '__file__': os.path.join(ROOT, '11_cleaning_ablation.py')})
B4 = pd.read_csv(os.path.join(OUT, 'B4_table_s6_regenerated.csv')); base = B4.iloc[0]
oth = B4[~B4.variant.str.contains('crew') & ~B4.variant.str.startswith('all cleaning')]
summary['B4_material'] = bool(((oth.AUROC - base.AUROC).abs() > 0.01).any() or ((oth.cal_slope - base.cal_slope).abs() > 0.05).any())
# ---------------- B5: matched P3 rows
T5 = pd.read_csv(os.path.join(RES, 'table5_transfer_matched.csv')); PD = pd.read_csv(os.path.join(RES, 'transfer_paired_difference.csv'))
B5 = T5[T5.version.str.startswith('P3')][['version', 'model', 'direction', 'experiment', 'n_test', 'n_severe', 'AUROC', 'AUROC_lo', 'AUROC_hi', 'obs_over_exp', 'cal_slope']]
B5.to_csv(os.path.join(OUT, 'B5_P3_matched.csv'), index=False); PD[PD.version.str.startswith('P3')].to_csv(os.path.join(OUT, 'B5_P3_paired.csv'), index=False)
lr = B5[B5.model == 'LR']; g = lambda dr, ex: round(lr[(lr.direction == dr) & lr.experiment.str.startswith(ex)].AUROC.iloc[0], 2)
summary['B5_values'] = dict(c2u=(g('Canada -> UK', 'external ('), g('Canada -> UK', 'local')), u2c=(g('UK -> Canada', 'external ('), g('UK -> Canada', 'local')))
summary['B5_material'] = summary['B5_values'] != dict(c2u=(0.61, 0.81), u2c=(0.67, 0.70))
# ---------------- B6: coefficients of the primary F2 logistic regressions and record flow
coef = []
for c, d, yr, lab, cat, num, cut, pre in [('Canada', ca14, ca14.yr, 'y_main', CA_S2_CAT, CA_S2_NUM, 2021, pre_ca), ('UK', ukc, ukc.Year_Reported, 'y_vs', UK_S2_CAT, UK_S2_NUM, 2023, pre_uk)]:
    tr = d[yr <= cut]; m = make(pre(cat, num), 'LR').fit(tr[cat + num], tr[lab])
    names = m.named_steps['p'].get_feature_names_out(); b = m.named_steps['m'].coef_[0]
    coef.append(dict(country=c, term='(intercept)', coefficient=round(float(m.named_steps['m'].intercept_[0]), 4)))
    coef += [dict(country=c, term=n, coefficient=round(float(v), 4)) for n, v in zip(names, b)]
pd.DataFrame(coef).to_csv(os.path.join(OUT, 'B6_lr_coefficients.csv'), index=False)
cc = pd.read_csv(os.path.join(RES, 'counts_canada.csv')).set_index('item').value; cu = pd.read_csv(os.path.join(RES, 'counts_uk.csv')).set_index('item').value
flow = [('Canada', 'occurrence rows in raw file', cc.get('occurrence_rows')), ('Canada', 'unique occurrences, all years (1975–2026)', cc.get('unique_occurrences')),
        ('Canada', 'occurrences 1995–2013 (sensitivity windows)', int(((ca.yr >= 1995) & (ca.yr <= 2013)).sum())), ('Canada', 'occurrences 2014 onward (main sample)', cc.get('occ_2014plus')),
        ('Canada', '  of which severe (main label)', cc.get('severe_main')), ('Canada', '  training 2014–2021 / test 2022+', f"{(ca14.yr <= 2021).sum()} / {(ca14.yr > 2021).sum()}"),
        ('UK', 'occurrences in raw file', cu.get('occurrences_all')), ('UK', 'recreational craft excluded', cu.get('recreational')), ('UK', 'commercial-vessel occurrences (main sample)', cu.get('commercial')),
        ('UK', '  of which severe (Very Serious)', cu.get('severe_commercial')), ('UK', '  training ≤2023 / test 2024+', f"{cu.get('train_n')} / {cu.get('test_n')}")]
FL = pd.DataFrame(flow, columns=['country', 'step', 'records']); FL.to_csv(os.path.join(OUT, 'B6_record_flow.csv'), index=False)
summary['B6_material'] = not (int(cc.get('occ_2014plus')) == 13829 and int(cu.get('commercial')) == 7638)
# ---------------- B7: base-rate check of the Canadian under-prediction (locked model unchanged)
spec = json.load(open(os.path.join(EXT, 'SELECTION_Canada.json'))); pk = os.path.join(EXT, 'locked_Canada.pkl'); assert sha(pk) == spec['locked_file_sha256']
L = pickle.load(open(pk, 'rb')); fin, cal = L['selected']
tr = ca14[ca14.yr <= 2021]; te = ca14[ca14.yr > 2021]; ytr = tr.y_main.values; yte = te.y_main.values
ptr = cal(fin.predict(tr)); pte = cal(fin.predict(te))
delta = brentq(lambda s: (1 / (1 + np.exp(-(lgt(ptr) + s)))).mean() - ytr.mean(), -5, 5)
padj = 1 / (1 + np.exp(-(lgt(pte) + delta)))
b7 = dict(train_rate=round(ytr.mean(), 4), mean_pred_train_before=round(ptr.mean(), 4), shift_logodds=round(delta, 3), test_rate=round(yte.mean(), 4),
          OE_before=round(yte.mean() / pte.mean(), 2), OE_after=round(yte.mean() / padj.mean(), 2), AUROC_unchanged=round(roc_auc_score(yte, padj), 3),
          brier_before=round(brier_score_loss(yte, pte), 5), brier_after=round(brier_score_loss(yte, padj), 5))
oe_v = []
for _ in range(2000):
    i = rng.integers(0, len(yte), len(yte)); oe_v.append(yte[i].mean() / padj[i].mean())
b7['OE_after_lo'], b7['OE_after_hi'] = round(np.percentile(oe_v, 2.5), 2), round(np.percentile(oe_v, 97.5), 2)
pd.DataFrame([b7]).to_csv(os.path.join(OUT, 'B7_base_rate_check.csv'), index=False)
summary['B7'] = b7; summary['B7_material'] = bool(b7['OE_after'] >= 1.20); summary['B7_status'] = 'supported' if 0.85 <= b7['OE_after'] <= 1.15 else ('partial' if b7['OE_after'] < 1.20 else 'MATERIAL')
summary['ANY_MATERIAL'] = any(v for k, v in summary.items() if k.endswith('_material'))
json.dump(summary, open(os.path.join(OUT, 'SUMMARY.json'), 'w'), indent=1, default=str)
pd.set_option('display.width', 250, 'display.max_colwidth', 60)
print(B1.to_string(index=False)); print(AG.to_string(index=False)); print(B3[f(B3.flag_v3_all_years) | f(B3.flag_training_only)].to_string(index=False))
print(B4.to_string(index=False)); print(B5.to_string(index=False)); print(FL.to_string(index=False)); print(json.dumps(summary, indent=1, default=str))
