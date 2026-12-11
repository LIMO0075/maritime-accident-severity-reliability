"""Transfer between Canada (2014+) and UK commercial. Three separate experiments:
(a) external validation - train in one country, test unchanged in the other;
(b) recalibration - logistic recalibration on random 20% of target, evaluate on the other 80%;
(c) adaptation - train on source + random 20% of target, evaluate on the other 80%, vs target-20%-only."""
from common import *
from harmonise import *
ca = pd.read_pickle(os.path.join(DATA, 'canada.pkl')); ca = ca[ca.yr >= 2014]
uk = pd.read_pickle(os.path.join(DATA, 'uk.pkl')); uk = uk[uk.commercial]
C = canada_shared(ca); U = uk_shared(uk)
pre = lambda c, n: pre_ca(c, n, 20)
ext = []; loc = []; rec = []; ada = []
for ver, (lab, cat, num, grp) in VERSIONS.items():
    Cc = C if grp is None else C[C.vt.isin(grp)].reset_index(drop=True); Uu = U if grp is None else U[U.vt.isin(grp)].reset_index(drop=True)
    F = cat + num
    for kind in ['LR', 'GB']:
        for sn, S, tn, T, cut_s, cut_t in [('Canada', Cc, 'UK', Uu, 2021, 2023), ('UK', Uu, 'Canada', Cc, 2023, 2021)]:
            p = make(pre(cat, num), kind).fit(S[F], S[lab]).predict_proba(T[F])[:, 1]
            r = dict(version=ver, model=kind, direction=f'{sn} -> {tn}', n_train=len(S)); r.update(metrics(T[lab].values, p, S[lab].mean())); ext.append(r)
            # local temporal baseline in the target country, same variables/label/groups
            tr = T.yr <= cut_t; pl = make(pre(cat, num), kind).fit(T.loc[tr, F], T.loc[tr, lab]).predict_proba(T.loc[~tr, F])[:, 1]
            r = dict(version=ver, model=kind, setting=f'{tn} local, train <= {cut_t}'); r.update(metrics(T.loc[~tr, lab].values, pl, T.loc[tr, lab].mean())); loc.append(r)
            # recalibration and adaptation, 20 repeats
            g = np.random.default_rng(5); a_src = []; a_rec = []; b0 = []; b1 = []; ad = []; t20 = []
            yT = T[lab].values
            for _ in range(20):
                idx = g.permutation(len(T)); k20 = idx[:len(T) // 5]; rest = idx[len(T) // 5:]
                if yT[k20].sum() < 2 or yT[rest].sum() < 2: continue
                cal = LogisticRegression(C=1e6, max_iter=2000).fit(logit(p[k20]).reshape(-1, 1), yT[k20]); q = cal.predict_proba(logit(p[rest]).reshape(-1, 1))[:, 1]
                a_src.append(roc_auc_score(yT[rest], p[rest])); a_rec.append(roc_auc_score(yT[rest], q)); b0.append(brier_score_loss(yT[rest], p[rest])); b1.append(brier_score_loss(yT[rest], q))
                comb = pd.concat([S, T.iloc[k20]]); ad.append(roc_auc_score(yT[rest], make(pre(cat, num), kind).fit(comb[F], comb[lab]).predict_proba(T.iloc[rest][F])[:, 1]))
                t20.append(roc_auc_score(yT[rest], make(pre(cat, num), kind).fit(T.iloc[k20][F], yT[k20]).predict_proba(T.iloc[rest][F])[:, 1]))
            rec.append(dict(version=ver, model=kind, direction=f'{sn} -> {tn}', repeats=len(a_src), AUROC_source_on_80=round(np.mean(a_src), 3), AUROC_recalibrated=round(np.mean(a_rec), 3),
                            Brier_before=round(np.mean(b0), 4), Brier_after=round(np.mean(b1), 4)))
            ada.append(dict(version=ver, model=kind, direction=f'{sn} -> {tn}', repeats=len(ad), AUROC_source_only=round(np.mean(a_src), 3), AUROC_source_plus_20pct_target=round(np.mean(ad), 3), AUROC_target_20pct_only=round(np.mean(t20), 3)))
pd.set_option('display.width', 250)
for nm, rows in [('table5_transfer_external.csv', ext), ('transfer_local_baselines.csv', loc), ('transfer_recalibration.csv', rec), ('transfer_adaptation.csv', ada)]:
    t = pd.DataFrame(rows).drop_duplicates(); save(t, nm)
    show = [c for c in t.columns if c in ['version', 'model', 'direction', 'setting', 'n_test', 'n_severe', 'base_rate', 'AUROC', 'AUROC_lo', 'AUROC_hi', 'AUPRC', 'repeats', 'AUROC_source_on_80', 'AUROC_recalibrated', 'Brier_before', 'Brier_after', 'AUROC_source_only', 'AUROC_source_plus_20pct_target', 'AUROC_target_20pct_only']]
    print(nm); print(t[show].to_string(index=False))
