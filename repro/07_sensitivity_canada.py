"""Canada: training window and label sensitivity; vague accident-type ('hidden leak') check."""
from common import *
d = pd.read_pickle(os.path.join(DATA, 'canada.pkl')); y = d.yr; rows = []
def run(name, tr, te, lab):
    m = make(pre_ca(CA_S2_CAT, CA_S2_NUM), 'LR').fit(d.loc[tr, CA_S2_CAT + CA_S2_NUM], d.loc[tr, lab]); p = m.predict_proba(d.loc[te, CA_S2_CAT + CA_S2_NUM])[:, 1]
    r = dict(setting=name, label=lab, n_train=int(tr.sum()), severe_train=int(d.loc[tr, lab].sum())); r.update(metrics(d.loc[te, lab].values, p, d.loc[tr, lab].mean())); rows.append(r)
run('Main: train 2014-2021, test 2022+', (y >= 2014) & (y <= 2021), y >= 2022, 'y_main')
run('Same windows, label without IMO class', (y >= 2014) & (y <= 2021), y >= 2022, 'y_noimo')
run('Train 1995-2013, test 2014+, label without IMO class', (y >= 1995) & (y <= 2013), y >= 2014, 'y_noimo')
run('Train 1995-2021, test 2022+, label without IMO class', (y >= 1995) & (y <= 2021), y >= 2022, 'y_noimo')
t = pd.DataFrame(rows); save(t, 'table4_canada_sensitivity.csv'); print(t[['setting', 'n_train', 'severe_train', 'n_test', 'n_severe', 'AUROC', 'AUROC_lo', 'AUROC_hi', 'AUPRC', 'cal_slope']].to_string(index=False))
fill = d[(y >= 1995) & (y <= 2026)].groupby('yr').ImoClasslevelDisplayEng.apply(lambda s: round(s.notna().mean(), 2)); cnt = d[(y >= 1995) & (y <= 2026)].groupby('yr').size()
save(pd.DataFrame({'year': fill.index, 'imo_class_filled_share': fill.values, 'occurrences': cnt.values}), 'canada_imo_fill_by_year.csv')
m = d[y >= 2014]; s = m.AccIncTypeDisplayEng.fillna('MISSING').str.upper(); flag = s.str.contains('UNSPEC|OTHER|UNKNOWN|MISSING|NOT SPEC|N/A')
leak = dict(share_flagged=round(flag.mean(), 3), severe_rate_flagged=round(m.y_main[flag].mean(), 3), severe_rate_other=round(m.y_main[~flag].mean(), 3), AUROC_flag_alone=round(roc_auc_score(m.y_main, flag.astype(int)), 3))
uk = pd.read_pickle(os.path.join(DATA, 'uk.pkl')); c = uk[uk.commercial]; su = c.Main_Event_L1.fillna('MISSING').astype(str).str.upper(); fu = su.str.contains('UNSPEC|OTHER|UNKNOWN|MISSING|NOT SPEC')
leak.update(uk_share_flagged=round(fu.mean(), 4), uk_categories='; '.join(sorted(su.unique())))
save(pd.DataFrame([leak]), 'hidden_leak_check.csv'); print(leak)
