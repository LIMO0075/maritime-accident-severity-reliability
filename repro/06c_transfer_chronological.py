"""Chronological transfer sensitivity: source training records restricted to years before the destination test period.
Canada -> UK: Canadian records 2014-2023, UK test 2024+.  UK -> Canada: UK records <= 2021, Canadian test 2022+.
Same destination records, outcome, vessel groups and predictors as the matched analysis (06b), which is kept as
'retrospective geographical transfer' (source trained on all its years)."""
from common import *
from harmonise import *
ca = pd.read_pickle(os.path.join(DATA, 'canada.pkl')); ca = ca[ca.yr >= 2014]
uk = pd.read_pickle(os.path.join(DATA, 'uk.pkl')); uk = uk[uk.commercial]
C = canada_shared(ca); U = uk_shared(uk)
pre = lambda c, n: pre_ca(c, n, 20)
use = {k: v for k, v in VERSIONS.items() if k.startswith('T-S2')}
rows = []; rng = np.random.default_rng(11)
for ver, (lab, cat, num, grp) in use.items():
    Cc = C[C.vt.isin(grp)].reset_index(drop=True); Uu = U[U.vt.isin(grp)].reset_index(drop=True); F = cat + num
    for kind in ['LR', 'GB']:
        for sn, S, tn, T, cut in [('Canada', Cc, 'UK', Uu, 2023), ('UK', Uu, 'Canada', Cc, 2021)]:
            early = T[T.yr <= cut].reset_index(drop=True); late = T[T.yr > cut].reset_index(drop=True); y = late[lab].values
            p_loc = make(pre(cat, num), kind).fit(early[F], early[lab]).predict_proba(late[F])[:, 1]
            for design, Ssub in [('retrospective (all source years)', S), ('chronological (source years before test)', S[S.yr <= (2023 if tn == 'UK' else 2021)])]:
                m = make(pre(cat, num), kind).fit(Ssub[F], Ssub[lab]); p_ext = m.predict_proba(late[F])[:, 1]
                q = m.predict_proba(early[F])[:, 1]; cal = LogisticRegression(C=1e6, max_iter=2000).fit(logit(q).reshape(-1, 1), early[lab]); p_rec = cal.predict_proba(logit(p_ext).reshape(-1, 1))[:, 1]
                d = []
                for _ in range(2000):
                    i = rng.integers(0, len(y), len(y))
                    if 0 < y[i].sum() < len(i): d.append(roc_auc_score(y[i], p_loc[i]) - roc_auc_score(y[i], p_ext[i]))
                g = np.random.default_rng(5); ad = []
                for _ in range(20):
                    sub = early.iloc[g.permutation(len(early))[:len(early) // 5]]
                    if sub[lab].sum() < 2: continue
                    comb = pd.concat([Ssub, sub]); ad.append(roc_auc_score(y, make(pre(cat, num), kind).fit(comb[F], comb[lab]).predict_proba(late[F])[:, 1]))
                (alo, ahi), _ = boot(y, p_ext)
                rows.append(dict(version=ver[:40], model=kind, direction=f'{sn} -> {tn}', design=design,
                                 source_years=f'{int(Ssub.yr.min())}-{int(Ssub.yr.max())}', source_n=len(Ssub), source_severe=int(Ssub[lab].sum()),
                                 test=f'{tn} {"2024+" if tn == "UK" else "2022+"}', test_n=len(y), test_severe=int(y.sum()),
                                 AUROC_local=round(roc_auc_score(y, p_loc), 3), AUROC_transferred=round(roc_auc_score(y, p_ext), 3), AUROC_lo=round(alo, 3), AUROC_hi=round(ahi, 3),
                                 diff_local_minus_transferred=round(roc_auc_score(y, p_loc) - roc_auc_score(y, p_ext), 3), diff_lo=round(np.percentile(d, 2.5), 3), diff_hi=round(np.percentile(d, 97.5), 3),
                                 obs_over_exp=round(y.mean() / p_ext.mean(), 2), slope=round(cal_slope(y, p_ext), 2),
                                 obs_over_exp_recal=round(y.mean() / p_rec.mean(), 2), AUROC_source_plus_20pct=round(np.mean(ad), 3)))
t = pd.DataFrame(rows); save(t, 'transfer_chronological.csv'); pd.set_option('display.width', 300, 'display.max_colwidth', 42); print(t.to_string(index=False))
