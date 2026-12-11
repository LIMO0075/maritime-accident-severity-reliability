"""Final numerical consistency check: every key number in Manuscript Version 3 must equal the value in results/ (rounded as printed)."""
from common import *
import pickle, re
T = open(os.path.join(ROOT, '..', 'v4', 'manuscript_v4.md')).read().replace('−', '-')
R = lambda f: pd.read_csv(os.path.join(RES, f))
f2 = lambda x: f'{x:.2f}'; ci = lambda a, lo, hi: f'{a:.2f} ({lo:.2f}–{hi:.2f})'; pct = lambda x: f'{round(x*100):.0f}%'
checks = []
def need(label, s): checks.append((label, s, s.replace('−', '-') in T))
L = R('table2_ladder_all.csv'); g = lambda ds, lab, rung, m='LR': L[(L.dataset == ds) & (L.label == lab) & L.rung.str.startswith(rung) & (L.model == m)].iloc[0]
c1, u1 = g('Canada', 'y_main', '1'), g('UK commercial', 'y_vs', '1')
need('Canada S2 AUROC CI', ci(c1.AUROC, c1.AUROC_lo, c1.AUROC_hi)); need('UK S2 AUROC CI', ci(u1.AUROC, u1.AUROC_lo, u1.AUROC_hi))
for r, s in [('2', 'Canada'), ('4', 'Canada')]:
    x = g('Canada', 'y_main', r); need(f'Canada rung {r}', ci(x.AUROC, x.AUROC_lo, x.AUROC_hi)); need(f'Canada rung {r} AUPRC', f'{x.AUPRC:.2f} ({x.AUPRC_lo:.2f}–{x.AUPRC_hi:.2f})'); need(f'Canada rung {r} Brier', f'{x.Brier:.4f}')
for r in ['2', '3', '4']:
    x = g('UK commercial', 'y_vs', r); need(f'UK rung {r}', ci(x.AUROC, x.AUROC_lo, x.AUROC_hi)); need(f'UK rung {r} AUPRC', f'{x.AUPRC:.2f} ({x.AUPRC_lo:.2f}–{x.AUPRC_hi:.2f})'); need(f'UK rung {r} Brier', f'{x.Brier:.4f}')
need('Canada S2 AUPRC', f'{c1.AUPRC:.3f} ({c1.AUPRC_lo:.2f}–{c1.AUPRC_hi:.2f})'); need('UK S2 AUPRC', f'{u1.AUPRC:.3f} ({u1.AUPRC_lo:.2f}–{u1.AUPRC_hi:.2f})')
need('Canada Brier/const', f'{c1.Brier:.4f} ({c1.Brier_constant:.4f})'); need('UK Brier/const', f'{u1.Brier:.4f} ({u1.Brier_constant:.4f})')
need('Canada top10', pct(c1.top10pct_capture)); need('UK top10', pct(u1.top10pct_capture))
need('GB Canada rung1', f2(g('Canada', 'y_main', '1', 'GB').AUROC) + ' to ' + f2(g('Canada', 'y_main', '4', 'GB').AUROC)); need('GB UK', f2(g('UK commercial', 'y_vs', '1', 'GB').AUROC) + ' to ' + f2(g('UK commercial', 'y_vs', '4', 'GB').AUROC))
for ds, lab, txt in [('Canada', 'y_official', 'official'), ('Canada, person-injury/overboard types removed', 'y_main', 'person'), ('UK all vessels (incl. recreational)', 'y_vs', 'all vessels'), ('UK commercial, casualties only', 'y_vs', 'casualties')]:
    x = g(ds, lab, '1'); need(f'variant {txt}', ci(x.AUROC, x.AUROC_lo, x.AUROC_hi))
S = R('table_s2_strict_models.csv'); s = lambda ds, st: S[(S.dataset == ds) & (S.set.str.startswith(st)) & (S.model == 'LR')].iloc[0]
for ds in ['Canada', 'UK commercial']:
    for st in ['S1', 'S2 +', 'S3 +', 'S4', 'S3 without']:
        x = s(ds, st); need(f'{ds} {st}', ci(x.AUROC, x.AUROC_lo, x.AUROC_hi))
K = R('table_korkmaz.csv'); k = lambda r, sch, m='Bag': K[K.rung.str.startswith(r) & (K.scheme == sch) & (K.model == m)].iloc[0]
for r in ['1 ', '2', '3', '4']:
    x = k(r, '10x10 CV'); need(f'223 rung {r} AUROC; acc', f'{x.AUROC:.2f}; accuracy {x.accuracy*100:.1f}%')
x = k('4', '22-case test x100'); need('22-case all', f'{x.accuracy*100:.1f}%'); need('22 p5-p95 all', f'between {round(x.acc_p5*100)}% and {round(x.acc_p95*100)}%')
x = k('1 ', '22-case test x100'); need('22-case S2', f'{x.accuracy*100:.1f}% ({round(x.acc_p5*100)}% to {round(x.acc_p95*100)}%)')
O = R('table3_oversampling.csv').set_index('dataset')
for ds, lab in [('Canada, facts only', 'Canada, S2'), ('UK commercial, facts only', 'UK commercial, S2'), ('223-case table, facts only', '223-case table, S2-equivalent'), ('223-case table, all inputs', '223-case table, all inputs')]:
    r = O.loc[ds]; need(f'oversampling {lab}', f'| {lab.replace("S2", "F2").replace("223-case table", "Published-study dataset (223 cases)")} | {r.leaky_CV_AUROC:.2f} | {r.inside_folds_CV_AUROC:.2f} | {r.heldout_AUROC:.2f} |')
C = R('table_calibration.csv'); cc = lambda ds, st: C[(C.dataset == ds) & (C.set.str.startswith(st)) & (C.model == 'LR')].iloc[0]
for ds, st in [('Canada', 'S2'), ('UK commercial', 'S2'), ('Canada', 'S4')]:
    x = cc(ds, st); need(f'cal slope {ds} {st}', f'{x.cal_slope:.2f} ({x.slope_lo:.2f} to {x.slope_hi:.2f})'); need(f'citl {ds} {st}', f'{abs(x.citl) if abs(x.citl)<0.005 else x.citl:.2f} ({x.citl_lo:.2f} to {x.citl_hi:.2f})'); need(f'skill {ds} {st}', f'{x.Brier_skill*100:.1f}%')
M = R('table5_transfer_matched.csv'); v = 'T-S2 (primary) common label, same vessel groups, vessel + basic occurrence'
mm = lambda d, e, ver=v, m='LR': M[(M.version == ver) & (M.model == m) & (M.direction == d) & M.experiment.str.startswith(e)].iloc[0]
for d in ['Canada -> UK', 'UK -> Canada']:
    for e in ['local', 'external (']:
        x = mm(d, e); need(f'{d} {e}', ci(x.AUROC, x.AUROC_lo, x.AUROC_hi))
    need(f'{d} O/E', f'{mm(d, "external (").obs_over_exp:.2f}')
P = R('transfer_paired_difference.csv'); pp = lambda ver, d, m='LR': P[P.version.str.startswith(ver) & (P.model == m) & (P.direction == d)].iloc[0]
for ver in ['T-S2 (primary)', 'T-S2 without ship length']:
    for d in ['Canada -> UK', 'UK -> Canada']:
        x = pp(ver, d); need(f'diff {ver} {d}', f'{x.difference:.2f} ({x.diff_lo:.2f} to {x.diff_hi:.2f})')
H = R('transfer_chronological.csv'); hh = lambda ver, d, des, m='LR': H[H.version.str.startswith(ver) & (H.model == m) & (H.direction == d) & H.design.str.startswith(des)].iloc[0]
x = hh('T-S2 (primary)', 'Canada -> UK', 'chrono'); need('chrono C->UK', ci(x.AUROC_transferred, x.AUROC_lo, x.AUROC_hi)); need('chrono C->UK diff', f'{x.diff_local_minus_transferred:.2f} ({x.diff_lo:.2f} to {x.diff_hi:.2f})')
x = hh('T-S2 (primary)', 'UK -> Canada', 'chrono'); need('chrono UK->C', ci(x.AUROC_transferred, x.AUROC_lo, x.AUROC_hi)); need('chrono UK->C slope', f'{x.slope:.2f}'); need('chrono GB', f2(hh('T-S2 (primary)', 'UK -> Canada', 'chrono', 'GB').AUROC_transferred))
A = R('transfer_adaptation_matched.csv'); aa = lambda d: A[A.version.str.startswith('T-S2 (primary)') & (A.model == 'LR') & (A.direction == d)].iloc[0]
need('adapt C->UK', f'{aa("Canada -> UK").AUROC_source_plus_20pct:.2f} against {aa("Canada -> UK").AUROC_20pct_only:.2f}'); need('adapt UK->C', f'{aa("UK -> Canada").AUROC_source_plus_20pct:.2f} against {aa("UK -> Canada").AUROC_20pct_only:.2f}')
W = R('table4_canada_sensitivity.csv')
for i in [1, 2, 3]:
    x = W.iloc[i]; need(f'window {i}', ci(x.AUROC, x.AUROC_lo, x.AUROC_hi))
CF = R('conformal.csv').set_index('dataset')
for ds in ['Canada', 'UK']:
    x = CF.loc[ds]; need(f'conformal {ds} both', pct(x.share_both)); need(f'conformal {ds} cov', pct(x.coverage_severe)); need(f'cal severe {ds}', f'{int(x.cal_severe)}')
D = R('decision_curve.csv'); dd = lambda ds, t: D[(D.dataset == ds)].iloc[(D[D.dataset == ds].threshold - t).abs().argsort().iloc[0]]
need('DCA Canada 2%', f'{dd("Canada", .02).net_benefit_model:.4f} (exploratory'); need('DCA Canada 2% treat all', f'against {dd("Canada", .02).net_benefit_treat_all:.4f} for treating'); need('DCA UK 5%', f'{dd("UK", .05).net_benefit_model:.4f} at 5%')

# ---- Version 2 additions (feasibility and mapping check)
TS = open(os.path.join(ROOT, '..', 'v4', 'supp_v4.md')).read().replace('−', '-')
def needs(label, s, where='main'): checks.append((label, s, s.replace('−', '-') in (T if where == 'main' else TS)))
FE = os.path.join(ROOT, 'feasibility'); SB = pd.read_csv(os.path.join(FE, 'counts_subsets.csv'))
sb = lambda c, sub, per: SB[(SB.country == c) & SB.subset.str.startswith(sub) & (SB.period == per)].iloc[0]
needs('feas cargo+pass test', f"{sb('Canada','A ','test').severe_common} severe test cases in Canada and {sb('UK','A ','test').severe_common} in the UK")
needs('feas merchant test', f"gave {sb('Canada','B ','test').severe_common} and {sb('UK','B ','test').severe_common}")
for c in ['Canada', 'UK']:
    for sub in ['A ', 'B ', 'B2']:
        for per in ['train', 'test']:
            x = sb(c, sub, per); needs(f'S8b {c} {sub} {per}', f"{x.severe_common} / {x.n:,}", 'supp')
G = pd.read_csv(os.path.join(FE, 'counts_by_group.csv'))
for _, x in G.iterrows(): needs(f'S8a {x.country} {x.subset[:12]} {x.period}', f"{x.severe_common} / {x.n:,}", 'supp')
MS = pd.read_csv(os.path.join(FE, 'mapping_sensitivity_results.csv')); ms = lambda mp, d, k='LR', v='T-S2 (p': MS[(MS.mapping == mp) & MS.direction.eq(d) & (MS.model == k) & MS.version.str.startswith(v)].iloc[0]
x = ms('revised', 'Canada -> UK'); needs('map loss main', f"the Canada-to-UK loss became {x['diff']:.2f} ({x.diff_lo:.2f} to {x.diff_hi:.2f})")
for mp in ['original', 'revised']:
    a = ms(mp, 'Canada -> UK'); b = ms(mp, 'UK -> Canada')
    needs(f'S9 {mp} local', f"{a.AUROC_local:.2f} ({a.local_lo:.2f}–{a.local_hi:.2f})", 'supp'); needs(f'S9 {mp} c2u', f"{a.AUROC_transfer:.2f} ({a.transfer_lo:.2f}–{a.transfer_hi:.2f})", 'supp')
    needs(f'S9 {mp} c2u diff', f"{a['diff']:.2f} ({a.diff_lo:.2f} to {a.diff_hi:.2f})", 'supp'); needs(f'S9 {mp} u2c', f"{b.AUROC_transfer:.2f} ({b.transfer_lo:.2f}–{b.transfer_hi:.2f})", 'supp')
    needs(f'S9 {mp} u2c diff', f"{b['diff']:.2f} ({b.diff_lo:.2f} to {b.diff_hi:.2f})", 'supp'); needs(f'S9 {mp} OE', f"{a.OE_transfer:.2f}; {b.OE_transfer:.2f}", 'supp')
    g1, g2 = ms(mp, 'Canada -> UK', 'GB'), ms(mp, 'UK -> Canada', 'GB'); needs(f'S9 {mp} GB', f"{g1.AUROC_local:.2f}; {g1.AUROC_transfer:.2f}; {g2.AUROC_transfer:.2f}", 'supp')
    n = ms(mp, 'Canada -> UK', 'LR', 'T-S2 without'); needs(f'S9 {mp} nolen', f"{n.AUROC_transfer:.2f} ({n['diff']:.2f})", 'supp')

# ---- Version 3 additions (model-development extension)
EX = os.path.join(ROOT, 'extension'); TR = pd.read_csv(os.path.join(EX, 'test_results.csv')).set_index(['country', 'model']); TD = pd.read_csv(os.path.join(EX, 'test_paired_vs_baseline.csv')).set_index(['country', 'model'])
mm = lambda x: f'{x:.3f}'
for c in ['Canada', 'UK']:
    for k in ['V2 baseline (LR)', 'Selected: EBM']:
        x = TR.loc[(c, k)]; needs(f'T7 {c} {k} AUROC', ci(x.AUROC, x.AUROC_lo, x.AUROC_hi)); needs(f'T7 {c} {k} Brier skill', f'{x.Brier_skill*100:.1f}%'); needs(f'T7 {c} {k} OE', f'{x.OE:.2f}'); needs(f'T7 {c} {k} top10', pct(x.top10pct_capture))
    d = TD.loc[(c, 'Selected: EBM')]; needs(f'4.8 {c} diff', f'{mm(d.dAUROC)}; {mm(d.dAUROC_lo)} to {mm(d.dAUROC_hi)}')
fam = TD[~TD.index.get_level_values(1).str.contains('LR baseline')]
checks.append(('all family |dAUROC| <= 0.02', 'within 0.02', bool((fam.dAUROC.abs() <= 0.02).all())))
checks.append(('no family interval excludes zero', 'no interval excluded zero', bool(((fam.dAUROC_lo <= 0) & (fam.dAUROC_hi >= 0)).all())))
can_oe = TR.loc['Canada'].loc[[i for i in TR.loc['Canada'].index if 'family winner' in i and 'baseline' not in i]].OE
needs('Canada recal OE range', f'{can_oe.min():.2f}–{can_oe.max():.2f}')
AG = pd.read_csv(os.path.join(EX, 'importance_agreement.csv')).set_index(['country', 'model'])
# ---- Version 4: development-period explanation agreement (B2) replaces training-data agreement in the main text
from decimal import Decimal, ROUND_HALF_UP
hu = lambda x, q: str(Decimal(repr(float(x))).quantize(Decimal(q), rounding=ROUND_HALF_UP))  # half-up on stored values (exact values verified: 2.252%, 3.053%, shift 0.2955)
V4 = os.path.join(ROOT, 'v4_calcs'); A2 = pd.read_csv(os.path.join(V4, 'B2_agreement.csv')).set_index(['country', 'model'])
a = lambda c, m: f"{A2.loc[(c, m), 'spearman_all']:.2f}"
needs('B2 EBM', f"was {a('Canada','EBM')} (Canada) and {a('UK','EBM')} (UK) for the EBM, {a('Canada','LightGBM')} and {a('UK','LightGBM')} for LightGBM, and {a('Canada','CatBoost')} and {a('UK','CatBoost')} for CatBoost")
gb3 = AG[~AG.index.get_level_values(1).isin(['LR baseline', 'V2 baseline (LR)', 'LR'])].spearman_vs_LR; needs('training-data agreement range', f'(agreement {gb3.min():.2f}–{gb3.max():.2f} for the EBM, LightGBM and CatBoost)')
B2i = pd.read_csv(os.path.join(V4, 'B2_importance_development_oof.csv')); uk2 = B2i[B2i.country == 'UK'].pivot(index='variable', columns='model', values='importance').rank(ascending=False, method='min')
checks.append(('UK age rank LR 10, CatBoost 3 (dev OOF)', 'ranked 10th of 12 ... 3rd in CatBoost', int(uk2.loc['age', 'LR baseline']) == 10 and int(uk2.loc['age', 'CatBoost']) == 3 and 'ranked 10th of 12 in the UK logistic regression but 3rd in CatBoost' in T))
top = lambda c, m: list(B2i[(B2i.country == c) & (B2i.model == m)].sort_values('importance', ascending=False).variable[:3])
checks.append(('UK top-3 LR/EBM/CatBoost as stated', 'lgt,llen,type / type,state,location / state,category,age', top('UK','LR baseline') == ['lgt','llen','Ship_Craft_Type_L1'] and top('UK','EBM') == ['Ship_Craft_Type_L1','State_Reporting','Occurrence_Location'] and top('UK','CatBoost') == ['State_Reporting','Vessel_Category_L1','age']))
checks.append(('Canada: every model has length or tonnage in top 3', 'size in top 3', all(set(top('Canada', m)) & {'log_len','log_gt'} for m in ['LR baseline','LR','EBM','LightGBM','CatBoost'])))
B1 = pd.read_csv(os.path.join(V4, 'B1_intervals.csv'))
b = lambda c, k: B1[(B1.country == c) & B1.measure.str.startswith(k)].iloc[0]
for c, w in [('Canada', 'Canada'), ('UK', 'UK')]:
    x = b(c, 'Brier'); e = hu(x.estimate * 100, "0.1"); needs(f'B1 Brier skill {c}', f"{e}% ({x.lo*100:.1f}% to {x.hi*100:.1f}%)", 'supp'); needs(f'B1 Brier skill {c} main', f"{e}% (", 'main')
x = b('Canada', 'net benefit at 2%'); needs('B1 NB Canada 2%', f"{x.estimate:.4f} (exploratory 95% interval {x.lo:.4f} to {x.hi:.4f})")
x = b('Canada', 'net benefit at 5%'); needs('B1 NB Canada 5%', f"({x.estimate:.4f} at 5%, interval {x.lo:.4f} to {x.hi:.4f})".replace('-', '−'))
x = b('UK', 'net benefit at 2%'); needs('B1 NB UK 2%', f"{x.estimate:.4f} at 2% ({x.lo:.4f} to {x.hi:.4f})")
x = b('UK', 'net benefit at 5%'); needs('B1 NB UK 5%', f"{x.estimate:.4f} at 5% ({x.lo:.4f} to {x.hi:.4f})".replace('-', '−'))
B3 = pd.read_csv(os.path.join(V4, 'B3_comparison.csv')).set_index(['dataset', 'variable']).AUROC_missing_alone_training_only
needs('B3 text', f"cargo {B3[('Canada','CargoCategoryDisplayEng')]:.2f}, crew {B3[('Canada','NumberOfCrew')]:.2f}, UK ship length {B3[('UK commercial','llen')]:.2f}")
P5 = pd.read_csv(os.path.join(V4, 'B5_P3_matched.csv')); p = lambda d, e: P5[(P5.model == 'LR') & (P5.direction == d) & P5.experiment.str.startswith(e)].AUROC.iloc[0]
needs('B5 text', f"Canada to UK {p('Canada -> UK','external ('):.3f} against {p('Canada -> UK','local'):.3f}; UK to Canada {p('UK -> Canada','external ('):.3f} against {p('UK -> Canada','local'):.3f}")
B7 = pd.read_csv(os.path.join(V4, 'B7_base_rate_check.csv')).iloc[0]
needs('B7 text', f"a log-odds shift of {hu(B7.shift_logodds, '0.01')}, set without test outcomes) moved the test observed-to-expected ratio to {B7.OE_after:.2f} (exploratory 95% interval {B7.OE_after_lo:.2f} to {B7.OE_after_hi:.2f})")
S2t = pd.read_csv(os.path.join(RES, 'table_s2_strict_models.csv')); u = S2t[(S2t.dataset == 'UK commercial') & S2t.set.str.startswith('S2 without') & (S2t.model == 'LR')].iloc[0]
needs('UK length sensitivity', f"lowers its AUROC from 0.80 to {u.AUROC:.2f}")
FL = pd.read_csv(os.path.join(V4, 'B6_record_flow.csv')); ca_all = pd.read_pickle(os.path.join(DATA, 'canada.pkl'))
needs('record flow text', f"{len(ca_all):,} occurrences from 1975 onward: {(ca_all.yr < 1995).sum():,} before 1995, {((ca_all.yr >= 1995) & (ca_all.yr <= 2013)).sum():,} in 1995–2013 and {(ca_all.yr >= 2014).sum():,} from 2014")
CO = pd.read_csv(os.path.join(V4, 'B6_lr_coefficients.csv')); n = CO.groupby('country').size() - 1
needs('coefficient counts', f"estimate {n['Canada']} (Canada) and {n['UK']} (UK) coefficients from 212 and 71 severe training cases")
TT = pd.read_csv(os.path.join(EX, 'transfer_results.csv')); tt = lambda d, k: TT[(TT.direction == d) & TT.window.str.startswith('retro') & (TT.model == k) & (TT.use == 'external')].iloc[0].AUROC
needs('transfer text', f"{tt('Canada -> UK','Selected: EBM'):.2f} against {tt('Canada -> UK','V2 LR (C=0.3)'):.2f} from Canada to the UK, and {tt('UK -> Canada','Selected: EBM'):.2f} against {tt('UK -> Canada','V2 LR (C=0.3)'):.2f}")
t = pd.DataFrame(checks, columns=['check', 'expected text', 'found']); t.to_csv(os.path.join(ROOT, 'manuscript_v4_number_check.csv'), index=False)
print(t[~t.found].to_string(index=False)); print('found', int(t.found.sum()), 'of', len(t))
