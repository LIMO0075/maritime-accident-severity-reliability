"""Extension step 3: transfer with the locked model families (T-S2, matched destination records, as in Version 2).
Family and hyperparameters come from the SOURCE country's selection (no re-selection). Family winners are descriptive."""
from ext_common import *
from harmonise import canada_shared, uk_shared, GROUPS, CAT_S2, NUM_S2
ca = pd.read_pickle(os.path.join(DATA, 'canada.pkl')); ca = ca[ca.yr >= 2014]
uk = pd.read_pickle(os.path.join(DATA, 'uk.pkl')); uk = uk[uk.commercial]
C = canada_shared(ca); U = uk_shared(uk)
C = C[C.vt.isin(GROUPS)].reset_index(drop=True); U = U[U.vt.isin(GROUPS)].reset_index(drop=True)
lab = 'y_common'; rows = []; rng = np.random.default_rng(11)
for sn, S, tn, T, cut in [('Canada', C, 'UK', U, 2023), ('UK', U, 'Canada', C, 2021)]:
    spec = json.load(open(os.path.join(EXT, f'SELECTION_{sn}.json')))
    fb = pd.read_csv(os.path.join(EXT, f'selection_family_best_{sn}.csv')).set_index('family')
    cands = {'V2 LR (C=0.3)': ('LR baseline', dict(C=0.3), 'none'), f"Selected: {spec['selected_family']}": (spec['selected_family'], spec['params'], spec['weight'])}
    for f in fb.index:
        if f != 'LR baseline': cands[f'[descriptive] {f} family winner'] = (f, json.loads(fb.loc[f, 'params']), fb.loc[f, 'weight'])
    early = T[T.yr <= cut].reset_index(drop=True); late = T[T.yr > cut].reset_index(drop=True); y = late[lab].values
    loc = Fitted('LR baseline', dict(C=0.3), 'none', CAT_S2, NUM_S2, 20).fit(early, early[lab]).predict(late)
    windows = [('retrospective (all source years)', S)] + ([('chronological (source <= 2023)', S[S.yr <= 2023])] if sn == 'Canada' else [])
    for wn, Sw in windows:
        for k, (fam, p, w) in cands.items():
            m = Fitted(fam, p, w, CAT_S2, NUM_S2, 20).fit(Sw, Sw[lab]); pe = clip(m.predict(late))
            rc = Cal('platt').fit(m.predict(early), early[lab].values); pr = rc(m.predict(late))
            d = []
            for _ in range(1000):
                i = rng.integers(0, len(y), len(y))
                if 0 < y[i].sum() < len(i): d.append(roc_auc_score(y[i], loc[i]) - roc_auc_score(y[i], pe[i]))
            for kind, q, yb in [('external', pe, Sw[lab].mean()), ('recalibrated on destination earlier years', pr, early[lab].mean())]:
                r = dict(direction=f'{sn} -> {tn}', window=wn, model=k, use=kind); r.update(full_metrics(y, q, yb))
                r['local_LR_AUROC'] = round(roc_auc_score(y, loc), 3); r['loss_vs_local'] = round(roc_auc_score(y, loc) - roc_auc_score(y, pe), 3)
                r['loss_lo'] = round(np.percentile(d, 2.5), 3); r['loss_hi'] = round(np.percentile(d, 97.5), 3); rows.append(r)
            print(sn, wn, k, flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(EXT, 'transfer_results.csv'), index=False)
pd.set_option('display.width', 300, 'display.max_columns', 40)
print(R[['direction', 'window', 'model', 'use', 'n_severe', 'AUROC', 'AUROC_lo', 'AUROC_hi', 'AUPRC', 'Brier_skill', 'cal_slope', 'OE', 'top10pct_capture', 'local_LR_AUROC', 'loss_vs_local', 'loss_lo', 'loss_hi']].to_string(index=False))
