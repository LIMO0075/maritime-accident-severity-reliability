"""Transfer with MATCHED destination test sets.
Every evaluation in a direction uses the same destination records: the destination's later years
(UK: Year_Reported >= 2024; Canada: 2022 onward), with the same label, vessel groups and predictors.
Experiments (kept separate):
  local      - destination model trained on destination earlier years
  external   - source model (trained on all source records) applied unchanged
  recal      - external model recalibrated (logistic) on destination earlier years
  adapt_20   - source records + random 20% of destination earlier years (20 repeats)
  local_20   - random 20% of destination earlier years only (20 repeats)
"""
from common import *
from harmonise import *
import pickle
ca = pd.read_pickle(os.path.join(DATA, 'canada.pkl')); ca = ca[ca.yr >= 2014]
uk = pd.read_pickle(os.path.join(DATA, 'uk.pkl')); uk = uk[uk.commercial]
C = canada_shared(ca); U = uk_shared(uk)
pre = lambda c, n: pre_ca(c, n, 20)
rows = []; rep = []; preds = {}
for ver, (lab, cat, num, grp) in VERSIONS.items():
    Cc = C if grp is None else C[C.vt.isin(grp)].reset_index(drop=True); Uu = U if grp is None else U[U.vt.isin(grp)].reset_index(drop=True)
    F = cat + num
    for kind in ['LR', 'GB']:
        for sn, S, tn, T, cut in [('Canada', Cc, 'UK', Uu, 2023), ('UK', Uu, 'Canada', Cc, 2021)]:
            early = T[T.yr <= cut].reset_index(drop=True); late = T[T.yr > cut].reset_index(drop=True); y = late[lab].values
            p_loc = make(pre(cat, num), kind).fit(early[F], early[lab]).predict_proba(late[F])[:, 1]
            m_ext = make(pre(cat, num), kind).fit(S[F], S[lab]); p_ext = m_ext.predict_proba(late[F])[:, 1]
            q = m_ext.predict_proba(early[F])[:, 1]
            cal = LogisticRegression(C=1e6, max_iter=2000).fit(logit(q).reshape(-1, 1), early[lab]); p_rec = cal.predict_proba(logit(p_ext).reshape(-1, 1))[:, 1]
            for exp, p, ytr in [('local (destination earlier years)', p_loc, early[lab].mean()), ('external (source model unchanged)', p_ext, S[lab].mean()), ('external + recalibration on destination earlier years', p_rec, early[lab].mean())]:
                r = dict(version=ver, model=kind, direction=f'{sn} -> {tn}', experiment=exp, test_years=f'{tn} {"2024+" if tn == "UK" else "2022+"}')
                r.update(metrics(y, p, ytr)); r['obs_over_exp'] = round(y.mean() / p.mean(), 2); r['citl'] = round(citl(y, p), 2); rows.append(r)
                preds[(ver, kind, sn, exp)] = (y, p)
            g = np.random.default_rng(5); a = []; b = []
            for _ in range(20):
                k20 = g.permutation(len(early))[:len(early) // 5]; sub = early.iloc[k20]
                if sub[lab].sum() < 2: continue
                comb = pd.concat([S, sub]); a.append(roc_auc_score(y, make(pre(cat, num), kind).fit(comb[F], comb[lab]).predict_proba(late[F])[:, 1]))
                b.append(roc_auc_score(y, make(pre(cat, num), kind).fit(sub[F], sub[lab]).predict_proba(late[F])[:, 1]))
            rep.append(dict(version=ver, model=kind, direction=f'{sn} -> {tn}', repeats=len(a), n_test=len(y), n_severe=int(y.sum()),
                            AUROC_external=round(roc_auc_score(y, p_ext), 3), AUROC_source_plus_20pct=round(np.mean(a), 3), AUROC_20pct_only=round(np.mean(b), 3),
                            AUROC_local_full=round(roc_auc_score(y, p_loc), 3)))
t = pd.DataFrame(rows); save(t, 'table5_transfer_matched.csv'); a = pd.DataFrame(rep); save(a, 'transfer_adaptation_matched.csv')
pickle.dump(preds, open(os.path.join(DATA, 'transfer_matched_preds.pkl'), 'wb'))
pd.set_option('display.width', 250, 'display.max_colwidth', 45)
print(t[['version', 'model', 'direction', 'experiment', 'n_test', 'n_severe', 'AUROC', 'AUROC_lo', 'AUROC_hi', 'AUPRC', 'Brier', 'Brier_constant', 'obs_over_exp', 'citl', 'cal_slope']].to_string(index=False))
print(a.to_string(index=False))
