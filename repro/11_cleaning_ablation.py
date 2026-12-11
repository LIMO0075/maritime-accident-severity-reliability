"""Which Canadian cleaning rule moves the facts-only results? Start from the cleaned data and undo one rule at a time."""
from common import *
d = pd.read_pickle(os.path.join(DATA, 'canada.pkl')); d = d[d.yr >= 2014].copy()
raw = {k: pd.to_numeric(d[k.replace('raw_', '')], errors='coerce') for k in []}
import importlib
o = pd.read_csv(RAW['ca_occ'], encoding='utf-8-sig', low_memory=False, usecols=lambda c: c.lstrip('﻿') in ['OccID', 'VisibilityDistance_Nm', 'WindSpeed_Knots', 'AirTemp_Celsius'])
o.columns = [c.lstrip('﻿') for c in o.columns]; o = o.sort_values('OccID').drop_duplicates('OccID').set_index('OccID')
v = pd.read_csv(RAW['ca_ves'], encoding='utf-8-sig', low_memory=False); v.columns = [c.lstrip('﻿') for c in v.columns]
v['prim'] = (v.OccurrencePrimaryAccIncIND == 1).astype(int); vp = v.sort_values(['OccID', 'prim'], ascending=[True, False]).drop_duplicates('OccID').set_index('OccID')
R = {'length > 500 m': ('log_len', np.log1p(d.OccID.map(vp.Length_Meters).where(lambda s: s > 0))),
     'visibility > 50 nm': ('VisibilityDistance_Nm', d.OccID.map(o.VisibilityDistance_Nm)),
     'wind > 150 kn': ('WindSpeed_Knots', d.OccID.map(o.WindSpeed_Knots)),
     'air temperature range': ('AirTemp_Celsius', d.OccID.map(o.AirTemp_Celsius)),
     'crew = 0 as missing': ('NumberOfCrew', d.OccID.map(vp.NumberOfCrew)),
     'midnight as missing': ('hour', pd.to_numeric(d.OccTime.astype(str).str[:2], errors='coerce'))}
tr = d.yr <= 2021
def run(df):
    p = make(pre_ca(CA_CAT, CA_NUM), 'LR').fit(df.loc[tr, CA_CAT + CA_NUM], df.loc[tr, 'y_main']).predict_proba(df.loc[~tr, CA_CAT + CA_NUM])[:, 1]; y = df.loc[~tr, 'y_main'].values
    return dict(AUROC=round(roc_auc_score(y, p), 3), cal_slope=round(cal_slope(y, p), 2), **top_stats(y, p))
rows = [dict(variant='all cleaning rules (final)', **run(d))]
for name, (col, rawv) in R.items():
    x = d.copy(); x[col] = rawv.values; rows.append(dict(variant=f'undo: {name}', **run(x)))
x = d.copy()
for name, (col, rawv) in R.items(): x[col] = rawv.values
rows.append(dict(variant='no cleaning (stage 2)', **run(x)))
t = pd.DataFrame(rows); save(t, 'canada_cleaning_ablation.csv'); print(t.to_string(index=False))
print('crew==0 share among 2014+ primary vessels:', round((d.OccID.map(vp.NumberOfCrew) == 0).mean(), 3), '| severe rate crew==0:', round(d.y_main[d.OccID.map(vp.NumberOfCrew) == 0].mean(), 4), 'vs crew>0:', round(d.y_main[d.OccID.map(vp.NumberOfCrew) > 0].mean(), 4))
