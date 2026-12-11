"""POST-HOC sensitivity check: UK inland-waterway vessel mapping (plan: feasibility/MAPPING_SENSITIVITY_PLAN.md).
Identical procedure to 06b/17; only the UK vessel-group mapping differs."""
from common import *
from harmonise import *
OUT = os.path.join(ROOT, 'feasibility')
ca = pd.read_pickle(os.path.join(DATA, 'canada.pkl')); ca = ca[ca.yr >= 2014]
uk = pd.read_pickle(os.path.join(DATA, 'uk.pkl')); uk = uk[uk.commercial].copy()
v = pd.read_csv(RAW['uk_ves'], sep=';'); v['GT_Gross_Tonnage'] = pd.to_numeric(v.GT_Gross_Tonnage.astype(str).str.replace(',', '.'), errors='coerce')
v['r'] = v.Vessel_Severity.map({'Very Serious': 3, 'Serious': 2, 'Less Serious': 1, 'Marine Incident': 0})
pv = v.sort_values(['Occurrence_Id', 'r', 'GT_Gross_Tonnage'], ascending=[True, False, False]).groupby('Occurrence_Id').first()
uk = uk.join(pv[['Ship_Craft_Type_L2']], on='Occurrence_Id')
C = canada_shared(ca); U0 = uk_shared(uk)
REV = {'Passenger': 'passenger', 'Tug': 'service', 'Barge': 'cargo', 'Tanquer': 'cargo'}
inland = (uk.Ship_Craft_Type_L1 == 'Inland waterway vessel').values
U1 = U0.copy(); l2 = uk.Ship_Craft_Type_L2.values
U1['vt'] = [REV.get(b, a) if i else a for a, b, i in zip(U0.vt, l2, inland)]
print('records reassigned:', int((U0.vt != U1.vt).sum()), pd.crosstab(U0.vt[U0.vt != U1.vt], U1.vt[U0.vt != U1.vt]))
pre = lambda c, n: pre_ca(c, n, 20)
rows, cnt = [], []
for mp, U in [('original', U0), ('revised', U1)]:
    Uu = U[U.vt.isin(GROUPS)].reset_index(drop=True); Cc = C[C.vt.isin(GROUPS)].reset_index(drop=True)
    for per, s in [('full', Uu), ('train <=2023', Uu[Uu.yr <= 2023]), ('test 2024+', Uu[Uu.yr > 2023])]:
        cnt.append(dict(mapping=mp, period=per, n=len(s), severe=int(s.y_common.sum()), **{f'n_{g}': int((s.vt == g).sum()) for g in GROUPS}, **{f'sev_{g}': int(s.y_common[s.vt == g].sum()) for g in GROUPS}))
    for ver in ['T-S2 (primary) common label, same vessel groups, vessel + basic occurrence', 'T-S2 without ship length (check)']:
        lab, cat, num, _ = VERSIONS[ver]; F = cat + num
        for kind in ['LR', 'GB']:
            for sn, S, tn, T, cut in [('Canada', Cc, 'UK', Uu, 2023), ('UK', Uu, 'Canada', Cc, 2021)]:
                early = T[T.yr <= cut].reset_index(drop=True); late = T[T.yr > cut].reset_index(drop=True); y = late[lab].values
                p_loc = make(pre(cat, num), kind).fit(early[F], early[lab]).predict_proba(late[F])[:, 1]
                m = make(pre(cat, num), kind).fit(S[F], S[lab]); p_ext = m.predict_proba(late[F])[:, 1]
                rng = np.random.default_rng(11); d = []
                for _ in range(2000):
                    i = rng.integers(0, len(y), len(y))
                    if 0 < y[i].sum() < len(i): d.append(roc_auc_score(y[i], p_loc[i]) - roc_auc_score(y[i], p_ext[i]))
                rl = metrics(y, p_loc, early[lab].mean()); re_ = metrics(y, p_ext, S[lab].mean())
                rows.append(dict(mapping=mp, version=ver[:30], model=kind, direction=f'{sn} -> {tn}', n_train_source=len(S), sev_train_source=int(S[lab].sum()),
                                 n_test=len(y), sev_test=int(y.sum()), AUROC_local=rl['AUROC'], local_lo=rl['AUROC_lo'], local_hi=rl['AUROC_hi'],
                                 AUROC_transfer=re_['AUROC'], transfer_lo=re_['AUROC_lo'], transfer_hi=re_['AUROC_hi'], AUPRC_transfer=re_['AUPRC'],
                                 OE_transfer=round(y.mean() / p_ext.mean(), 2), slope_transfer=re_['cal_slope'],
                                 diff=round(roc_auc_score(y, p_loc) - roc_auc_score(y, p_ext), 3), diff_lo=round(np.percentile(d, 2.5), 3), diff_hi=round(np.percentile(d, 97.5), 3)))
c = pd.DataFrame(cnt); r = pd.DataFrame(rows)
c.to_csv(os.path.join(OUT, 'mapping_sensitivity_counts.csv'), index=False); r.to_csv(os.path.join(OUT, 'mapping_sensitivity_results.csv'), index=False)
pd.set_option('display.width', 300); print(c.to_string(index=False)); print(r.to_string(index=False))
# self-check against V1 results
v1 = pd.read_csv(os.path.join(RES, 'table5_transfer_matched.csv')); v1 = v1[v1.version.str.startswith('T-S2') & v1.experiment.str.startswith('external')]
print('V1 external AUROC:', v1[['version', 'model', 'direction', 'AUROC']].to_string(index=False))
