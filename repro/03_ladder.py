"""Information ladder: Canada (2014-2021 train, 2022+ test) and UK (<=2023 train, 2024+ test). LR and GB."""
from common import *
import pickle
ca = pd.read_pickle(os.path.join(DATA, 'canada.pkl')); ca = ca[ca.yr >= 2014]
uk = pd.read_pickle(os.path.join(DATA, 'uk.pkl'))
rows = []; preds = {}
def run(dataset, df, label, tr, ladder, pre, only_first=False):
    for rung, (c, n) in ladder.items():
        for kind in ['LR', 'GB']:
            m = make(pre(c, n), kind).fit(df.loc[tr, c + n], df.loc[tr, label])
            p = m.predict_proba(df.loc[~tr, c + n])[:, 1]; y = df.loc[~tr, label].values
            r = dict(dataset=dataset, label=label, rung=rung, model=kind, n_train=int(tr.sum()), severe_train=int(df.loc[tr, label].sum()))
            r.update(metrics(y, p, df.loc[tr, label].mean())); rows.append(r)
            preds[(dataset, label, rung, kind)] = (y, p)
        if only_first: break
run('Canada', ca, 'y_main', ca.yr <= 2021, CA_LADDER, pre_ca)
run('Canada, S4 base (draft rung 1)', ca, 'y_main', ca.yr <= 2021, CA_LADDER_S4, pre_ca)
run('Canada', ca, 'y_official', ca.yr <= 2021, CA_LADDER, pre_ca)
cn = ca[~ca.person_type]; run('Canada, person-injury/overboard types removed', cn, 'y_main', cn.yr <= 2021, CA_LADDER, pre_ca)
c = uk[uk.commercial]; run('UK commercial', c, 'y_vs', c.Year_Reported <= 2023, UK_LADDER, pre_uk)
run('UK commercial, S4 base (draft rung 1)', c, 'y_vs', c.Year_Reported <= 2023, UK_LADDER_S4, pre_uk)
run('UK all vessels (incl. recreational)', uk, 'y_vs', uk.Year_Reported <= 2023, UK_LADDER, pre_uk)
cc = c[c.Occurrence_Severity != 'Marine Incident']; run('UK commercial, casualties only', cc, 'y_vs', cc.Year_Reported <= 2023, UK_LADDER, pre_uk)
t = pd.DataFrame(rows); save(t, 'table2_ladder_all.csv')
pickle.dump(preds, open(os.path.join(DATA, 'ladder_preds.pkl'), 'wb'))
pd.set_option('display.width', 250)
print(t[['dataset', 'label', 'rung', 'model', 'n_test', 'n_severe', 'AUROC', 'AUROC_lo', 'AUROC_hi', 'AUPRC', 'Brier', 'Brier_constant', 'cal_slope', 'top10pct_capture']].to_string(index=False))
