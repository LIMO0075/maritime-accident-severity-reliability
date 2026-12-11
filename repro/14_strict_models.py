"""Step 2b: facts-only models built up by predictor group (see table_s1_predictor_availability.csv)."""
from common import *
G = {'Canada': dict(V=(['VesselTypeDisplayEng', 'PropulsionTypeDisplayEng', 'HullMaterialDisplayEng'], ['foreign', 'log_len', 'log_gt', 'age']),
                    O=(['ProvinceDisplayEng', 'AreaTypeDisplayEng', 'RoutingDisplayEng'], ['month', 'hour']),
                    E=(['LightConditionDisplayEng', 'WeatherConditionDisplayEng', 'SeaStateDisplayEng'], ['VisibilityDistance_Nm', 'WindSpeed_Knots', 'AirTemp_Celsius']),
                    U=(['CargoCategoryDisplayEng'], ['NumberOfCrew', 'NumberOfPass'])),
     'UK commercial': dict(V=(['Vessel_Category_L1', 'Ship_Craft_Type_L1', 'Hull_Material'], ['foreign', 'age', 'lgt', 'llen']),
                           O=(['State_Reporting', 'Occurrence_Location'], ['month', 'Latitude', 'Longitude']),
                           E=(['Natural_Light', 'Sea_State', 'Visibility', 'Weather', 'Wind_Force'], []),
                           U=([], ['nves']))}
def comb(g, keys):
    c = []; n = []
    for k in keys: c += g[k][0]; n += g[k][1]
    return c, n
def pre_noind(cat, num):
    return ColumnTransformer([('c', Pipeline([('i', SimpleImputer(strategy='most_frequent')), ('o', OneHotEncoder(handle_unknown='ignore', min_frequency=20, sparse_output=False))]), cat),
                              ('n', Pipeline([('i', SimpleImputer(strategy='median')), ('s', StandardScaler())]), num)])
def blank_unknowns(df, cat, num):
    x = df.copy()
    for c in cat:
        u = x[c].astype(str).str.upper(); x[c] = x[c].where(~(x[c].isna() | u.str.contains('UNKNOWN') | u.isin(['NAN', 'NOT KNOWN', ''])), np.nan).astype(object)
    if 'NumberOfCrew' in num: x['NumberOfCrew'] = x.NumberOfCrew.where(x.NumberOfCrew > 0)
    return x
data = {'Canada': (pd.read_pickle(os.path.join(DATA, 'canada.pkl')).query('yr >= 2014'), 'y_main', 'yr', 2021, 20),
        'UK commercial': (pd.read_pickle(os.path.join(DATA, 'uk.pkl')).query('commercial'), 'y_vs', 'Year_Reported', 2023, 10)}
SETS = [('S1 vessel characteristics', 'VO'[:1], False), ('S2 + basic occurrence information', 'VO', False), ('S3 + environmental observations (strict set)', 'VOE', False),
        ('S4 + uncertain fields (= full rung 1)', 'VOEU', False), ('S3 without any missing-value information', 'VOE', True), ('S2 without any missing-value information', 'VO', True)]
rows = []
for ds, (df, lab, yc, cut, mf) in data.items():
    tr = df[yc] <= cut
    for name, keys, noind in SETS:
        cat, num = comb(G[ds], keys)
        X = blank_unknowns(df, cat, num) if noind else df
        for kind in ['LR', 'GB']:
            pre = pre_noind(cat, num) if noind else ColumnTransformer([('c', Pipeline([('i', SimpleImputer(strategy='constant', fill_value='MISSING')), ('o', OneHotEncoder(handle_unknown='ignore', min_frequency=mf, sparse_output=False))]), cat),
                                                                         ('n', Pipeline([('i', SimpleImputer(strategy='median', add_indicator=True)), ('s', StandardScaler())]), num)])
            m = make(pre, kind).fit(X.loc[tr, cat + num], X.loc[tr, lab]); p = m.predict_proba(X.loc[~tr, cat + num])[:, 1]
            r = dict(dataset=ds, set=name, model=kind, n_variables=len(cat + num)); r.update(metrics(X.loc[~tr, lab].values, p, X.loc[tr, lab].mean())); rows.append(r)
t = pd.DataFrame(rows); save(t, 'table_s2_strict_models.csv')
pd.set_option('display.width', 250)
print(t[['dataset', 'set', 'model', 'n_variables', 'AUROC', 'AUROC_lo', 'AUROC_hi', 'AUPRC', 'Brier', 'Brier_constant', 'cal_slope', 'top10pct_capture']].to_string(index=False))
