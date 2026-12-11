"""Compare every numerical claim in the manuscript draft (rev 68) with the corrected (stage 2) and final (cleaned) reruns."""
from common import *
import sys
S2 = os.path.join(ROOT, 'results_stage2_corrected_before_cleaning'); FN = RES
def R(folder, f): return pd.read_csv(os.path.join(folder, f))
def cnt(folder, which, item):
    t = R(folder, f'counts_{which}.csv'); return float(t[t.item == item].value.iloc[0])
def lad(folder, ds, lab, rung, model, col):
    t = R(folder, 'table2_ladder_all.csv'); x = t[(t.dataset == ds) & (t.label == lab) & (t.rung.str.startswith(rung)) & (t.model == model)]; return float(x[col].iloc[0])
def tab(folder, f, filt, col):
    t = R(folder, f)
    for k, v in filt.items(): t = t[t[k] == v]
    return float(t[col].iloc[0])
def kork(folder, rung, scheme, col, model='Bag'):
    t = R(folder, 'table_korkmaz.csv'); x = t[(t.rung.str.startswith(rung)) & (t.scheme == scheme) & (t.model == model)]; return float(x[col].iloc[0])
P3 = 'P3 (primary) P2 + wind, visibility, weather'; B0 = 'B0 own labels, 10 shared variables'; P1 = 'P1 common label'; P2 = 'P2 common label + same vessel groups'
C = []  # (section, claim, draft value, extractor)
def add(sec, claim, draft, fn): C.append((sec, claim, draft, fn))
for it, v in [('occ_2014plus', 13829), ('severe_main', 325), ('imo_vs', 248), ('test_n', 4882), ('test_severe', 113)]: add('Data', f'Canada {it}', v, lambda f, it=it: cnt(f, 'canada', it))
for it, v in [('commercial', 7638), ('severe_commercial', 115), ('severe_recreational', 197), ('severe_all', 312), ('test_n', 3069), ('test_severe', 44), ('zero_length_share_commercial', 0.41), ('zero_gt_share_commercial', 0.02)]: add('Data', f'UK {it}', v, lambda f, it=it: cnt(f, 'uk', it))
for rung, a, p, b, s in [('1', .77, .12, .022, .74), ('2', .93, .47, .016, 1.11), ('4', .95, .62, .013, 1.04)]:
    for col, v in [('AUROC', a), ('AUPRC', p), ('Brier', b), ('cal_slope', s)]: add('Table 2 Canada LR', f'rung {rung} {col}', v, lambda f, rung=rung, col=col: lad(f, 'Canada', 'y_main', rung, 'LR', col))
add('Table 2 Canada LR', 'rung 1 AUROC lower', .71, lambda f: lad(f, 'Canada', 'y_main', '1', 'LR', 'AUROC_lo')); add('Table 2 Canada LR', 'rung 1 AUROC upper', .81, lambda f: lad(f, 'Canada', 'y_main', '1', 'LR', 'AUROC_hi'))
for rung, a, p, b, s in [('1', .81, .08, .014, 1.11), ('2', .84, .14, .013, 1.07), ('3', .95, .68, .007, 1.12), ('4', 1.00, .92, .003, 1.01)]:
    for col, v in [('AUROC', a), ('AUPRC', p), ('Brier', b), ('cal_slope', s)]: add('Table 2 UK LR', f'rung {rung} {col}', v, lambda f, rung=rung, col=col: lad(f, 'UK commercial', 'y_vs', rung, 'LR', col))
add('Table 2 UK LR', 'rung 1 AUROC lower', .72, lambda f: lad(f, 'UK commercial', 'y_vs', '1', 'LR', 'AUROC_lo')); add('Table 2 UK LR', 'rung 1 AUROC upper', .87, lambda f: lad(f, 'UK commercial', 'y_vs', '1', 'LR', 'AUROC_hi'))
add('Text 2.2', 'UK all vessels facts-only AUROC', .85, lambda f: lad(f, 'UK all vessels (incl. recreational)', 'y_vs', '1', 'LR', 'AUROC'))
for ds, lab, r1, r4, rr in [('Canada', 'y_main', .76, .97, '4'), ('UK commercial', 'y_vs', .79, 1.00, '4')]:
    add('Text 4.1 GB', f'{ds} GB rung 1', r1, lambda f, ds=ds, lab=lab: lad(f, ds, lab, '1', 'GB', 'AUROC')); add('Text 4.1 GB', f'{ds} GB top rung', r4, lambda f, ds=ds, lab=lab, rr=rr: lad(f, ds, lab, rr, 'GB', 'AUROC'))
for rung, au, ac in [('1', .67, .685), ('2', .70, .694), ('3', .71, .693), ('4', .84, .763)]:
    add('Table 2 223-case', f'rung {rung} AUROC', au, lambda f, rung=rung: kork(f, rung, '10x10 CV', 'AUROC')); add('Table 2 223-case', f'rung {rung} accuracy', ac, lambda f, rung=rung: kork(f, rung, '10x10 CV', 'accuracy'))
for rung, m, lo, hi in [('4', .775, .64, .87), ('1', .705, .59, .82)]:
    add('Text 4.2 small test', f'rung {rung} 22-case mean acc', m, lambda f, rung=rung: kork(f, rung, '22-case test x100', 'accuracy'))
    add('Text 4.2 small test', f'rung {rung} 22-case p5', lo, lambda f, rung=rung: kork(f, rung, '22-case test x100', 'acc_p5')); add('Text 4.2 small test', f'rung {rung} 22-case p95', hi, lambda f, rung=rung: kork(f, rung, '22-case test x100', 'acc_p95'))
for ds, a, b, c in [('Canada, facts only', 1.0, .81, .79), ('UK commercial, facts only', 1.0, .75, .78), ('223-case table, facts only', .89, .63, .66), ('223-case table, all inputs', .95, .83, .84)]:
    for col, v in [('leaky_CV_AUROC', a), ('inside_folds_CV_AUROC', b), ('heldout_AUROC', c)]: add('Table 3', f'{ds} {col}', v, lambda f, ds=ds, col=col: tab(f, 'table3_oversampling.csv', {'dataset': ds}, col))
for ds, lab, a, b, c in [('Canada', 'y_main', .105, .070, .44), ('UK commercial', 'y_vs', .040, .049, .48)]:
    for col, v in [('top5th_pred', a), ('top5th_obs', b), ('top10pct_capture', c)]: add('Text 4.3', f'{ds} {col}', v, lambda f, ds=ds, lab=lab, col=col: lad(f, ds, lab, '1', 'LR', col))
for ver, mod, d1, d2 in [(B0, 'LR', .68, .64), (P1, 'LR', .67, .64), (P1, 'GB', .73, .63), (P2, 'LR', .65, .65), (P2, 'GB', .67, .62), (P3, 'LR', .64, .65), (P3, 'GB', .66, .63), (B0, 'GB', .64, .63)]:
    add('Table 5', f'{ver[:2]} {mod} Canada->UK', d1, lambda f, ver=ver, mod=mod: tab(f, 'table5_transfer_external.csv', {'version': ver, 'model': mod, 'direction': 'Canada -> UK'}, 'AUROC'))
    add('Table 5', f'{ver[:2]} {mod} UK->Canada', d2, lambda f, ver=ver, mod=mod: tab(f, 'table5_transfer_external.csv', {'version': ver, 'model': mod, 'direction': 'UK -> Canada'}, 'AUROC'))
add('Text 4.4', 'P3 LR local Canada', .70, lambda f: tab(f, 'transfer_local_baselines.csv', {'version': P3, 'model': 'LR', 'setting': 'Canada local, train <= 2021'}, 'AUROC'))
add('Text 4.4', 'P3 LR local UK', .81, lambda f: tab(f, 'transfer_local_baselines.csv', {'version': P3, 'model': 'LR', 'setting': 'UK local, train <= 2023'}, 'AUROC'))
add('Text 4.4', 'B0 LR Canada->UK recalibrated AUROC', .68, lambda f: tab(f, 'transfer_recalibration.csv', {'version': B0, 'model': 'LR', 'direction': 'Canada -> UK'}, 'AUROC_recalibrated'))
add('Text 4.4', 'B0 LR Canada->UK Brier after recalibration', .015, lambda f: tab(f, 'transfer_recalibration.csv', {'version': B0, 'model': 'LR', 'direction': 'Canada -> UK'}, 'Brier_after'))
for mod, dirn, a, b in [('LR', 'Canada -> UK', .75, .74), ('LR', 'UK -> Canada', .69, .69), ('GB', 'Canada -> UK', .76, .67)]:
    add('Text 4.4 adaptation', f'P3 {mod} {dirn} source+20%', a, lambda f, mod=mod, dirn=dirn: tab(f, 'transfer_adaptation.csv', {'version': P3, 'model': mod, 'direction': dirn}, 'AUROC_source_plus_20pct_target'))
    add('Text 4.4 adaptation', f'P3 {mod} {dirn} 20% only', b, lambda f, mod=mod, dirn=dirn: tab(f, 'transfer_adaptation.csv', {'version': P3, 'model': mod, 'direction': dirn}, 'AUROC_target_20pct_only'))
for setting, a, s in [('Main: train 2014-2021, test 2022+', .77, .74), ('Same windows, label without IMO class', .76, .71), ('Train 1995-2013, test 2014+, label without IMO class', .76, 1.00), ('Train 1995-2021, test 2022+, label without IMO class', .77, .85)]:
    add('Table 4', f'{setting[:30]} AUROC', a, lambda f, setting=setting: tab(f, 'table4_canada_sensitivity.csv', {'setting': setting}, 'AUROC'))
    add('Table 4', f'{setting[:30]} slope', s, lambda f, setting=setting: tab(f, 'table4_canada_sensitivity.csv', {'setting': setting}, 'cal_slope'))
add('Text 4.5', 'hidden-leak flag AUROC', .49, lambda f: tab(f, 'hidden_leak_check.csv', {}, 'AUROC_flag_alone'))
for ds, both, ns, sv, sevonly, covs, covn in [('Canada', .59, .25, .16, .55, .93, .85), ('UK', .77, .13, .10, .48, .96, .91)]:
    for col, v in [('share_both', both), ('share_not-severe_only', ns), ('share_severe_only', sv), ('severe_get_severe_only', sevonly), ('coverage_severe', covs), ('coverage_not_severe', covn)]:
        add('Text 4.6 conformal', f'{ds} {col}', v, lambda f, ds=ds, col=col: tab(f, 'conformal.csv', {'dataset': ds}, col))
def dca(f, ds, col, t=0.05):
    d = R(f, 'decision_curve.csv'); d = d[d.dataset == ds]; return float(d.iloc[(d.threshold - t).abs().argsort().iloc[0]][col])
for ds, a, b in [('Canada', .005, -.027), ('UK', .003, -.037)]:
    add('Text 4.6 DCA', f'{ds} NB model at 5%', a, lambda f, ds=ds: dca(f, ds, 'net_benefit_model')); add('Text 4.6 DCA', f'{ds} NB treat-all at 5%', b, lambda f, ds=ds: dca(f, ds, 'net_benefit_treat_all'))
rows = []
for sec, claim, draft, fn in C:
    def g(folder):
        try: return fn(folder)
        except Exception as e: return np.nan
    s2, fi = g(S2), g(FN)
    tol = 0.005 if abs(draft) < 0.05 else 0.015
    flag = 'match' if abs(fi - draft) <= tol else ('small change' if abs(fi - draft) <= 0.03 else 'MATERIAL CHANGE')
    if sec == 'Data' and draft > 1:
        flag = 'match' if fi == draft else 'MATERIAL CHANGE'
    rows.append(dict(section=sec, claim=claim, draft=draft, stage2_corrected=round(s2, 4), final=round(fi, 4), status=flag))
t = pd.DataFrame(rows); t.to_csv(os.path.join(ROOT, 'verification_table.csv'), index=False)
pd.set_option('display.width', 250, 'display.max_rows', 500); print(t.to_string(index=False)); print(t.status.value_counts().to_string())
