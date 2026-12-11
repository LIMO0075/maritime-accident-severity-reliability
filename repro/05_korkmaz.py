"""223-case table: ladder under repeated 10-fold CV, and spread of accuracy over 22-case test sets."""
from common import *
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import accuracy_score
d = pd.read_excel(RAW['kork'], sheet_name='data_v3_matlab'); d['Length overall'] = pd.to_numeric(d['Length overall'], errors='coerce')
y = d['Occurrence severity'].values
catc = ['Occurrence with ship(s)', 'Ship / craft type', 'Flag State', 'Sea area of occurrence', 'Natural light', 'Weather conditions']
cons = ['Livest lost - Total', 'People injured - Total', 'Pollution']; find = ['Education', 'Inappropriate behavior', 'Equipment']
s2 = ['Date of occurrence', 'Ship / craft type', 'Age On Casualty', 'Length overall', 'Flag State', 'Sea area of occurrence']   # S2-equivalent (primary)
strict = s2 + ['Wind force', 'Sea state', 'Natural light', 'Visibility', 'Weather conditions', 'bad weather']                    # original rung 1 (sensitivity)
L = {'1 facts at report time': s2, '2 + accident type': s2 + ['Occurrence with ship(s)'], '3 + investigation findings': s2 + ['Occurrence with ship(s)'] + find,
     '4 + lives lost, injuries, pollution': s2 + ['Occurrence with ship(s)'] + find + cons, '1s original rung 1 (sensitivity)': strict}
def pipe(cols, kind):
    c = [x for x in cols if x in catc]; n = [x for x in cols if x not in catc]
    pre = ColumnTransformer([('c', OneHotEncoder(handle_unknown='ignore', sparse_output=False), c), ('n', Pipeline([('i', SimpleImputer(strategy='median')), ('s', StandardScaler())]), n)])
    m = BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=0) if kind == 'Bag' else LogisticRegression(C=0.5, max_iter=3000)
    return Pipeline([('p', pre), ('m', m)])
rows = []; cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=10, random_state=1)
for name, cols in L.items():
    for kind in ['Bag', 'LR']:
        au = []; ac = []
        for tr, te in cv.split(d, y):
            pr = pipe(cols, kind).fit(d.iloc[tr][cols], y[tr]).predict_proba(d.iloc[te][cols])[:, 1]
            au.append(roc_auc_score(y[te], pr)); ac.append(accuracy_score(y[te], pr > .5))
        rows.append(dict(rung=name, model=kind, scheme='10x10 CV', accuracy=round(np.mean(ac), 3), AUROC=round(np.mean(au), 3), AUROC_sd=round(np.std(au), 3)))
    ac = []
    for s in range(100):
        tr, te = next(StratifiedShuffleSplit(1, test_size=22, random_state=s).split(d, y))
        pr = pipe(cols, 'Bag').fit(d.iloc[tr][cols], y[tr]).predict_proba(d.iloc[te][cols])[:, 1]; ac.append(accuracy_score(y[te], pr > .5))
    rows.append(dict(rung=name, model='Bag', scheme='22-case test x100', accuracy=round(np.mean(ac), 3), acc_p5=round(np.percentile(ac, 5), 3), acc_p95=round(np.percentile(ac, 95), 3)))
t = pd.DataFrame(rows); save(t, 'table_korkmaz.csv'); print(t.to_string(index=False)); print('rows', len(d), 'very serious', int(y.sum()), 'majority accuracy', round(1 - y.mean(), 3))
