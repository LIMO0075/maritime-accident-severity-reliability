"""Oversampling order (leaky vs inside folds vs held-out) on facts-only inputs; random forest. Plus 223-case table."""
from common import *
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as IP
def demo(X, y, reps, test_size, trees):
    w = []; r = []; h = []
    for s in range(reps):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=s)
        Xo, yo = RandomOverSampler(random_state=0).fit_resample(Xtr, ytr); kf = StratifiedKFold(5, shuffle=True, random_state=0)
        w.append(cross_val_score(RF(trees, random_state=0, n_jobs=-1), Xo, yo, cv=kf, scoring='roc_auc').mean())
        r.append(cross_val_score(IP([('o', RandomOverSampler(random_state=0)), ('m', RF(trees, random_state=0, n_jobs=-1))]), Xtr, ytr, cv=kf, scoring='roc_auc').mean())
        h.append(roc_auc_score(yte, RF(trees, random_state=0, n_jobs=-1).fit(Xo, yo).predict_proba(Xte)[:, 1]))
    return round(np.mean(w), 3), round(np.mean(r), 3), round(np.mean(h), 3)
rows = []
# NOTE: as in the original demonstration, the encoder is fitted on the whole dataset before splitting (affects all three schemes alike).
ca = pd.read_pickle(os.path.join(DATA, 'canada.pkl')); ca = ca[ca.yr >= 2014]
X = pre_ca(CA_S2_CAT, CA_S2_NUM).fit_transform(ca[CA_S2_CAT + CA_S2_NUM]); rows.append(('Canada, facts only',) + demo(X, ca.y_main.values, 5, .25, 150))
X = pre_ca(CA_CAT, CA_NUM).fit_transform(ca[CA_CAT + CA_NUM]); rows.append(('Canada, S4 facts (sensitivity)',) + demo(X, ca.y_main.values, 5, .25, 150))
uk = pd.read_pickle(os.path.join(DATA, 'uk.pkl')); c = uk[uk.commercial]
X = pre_uk(UK_S2_CAT, UK_S2_NUM).fit_transform(c[UK_S2_CAT + UK_S2_NUM]); rows.append(('UK commercial, facts only',) + demo(X, c.y_vs.values, 5, .25, 150))
X = pre_uk(UK_CAT, UK_NUM).fit_transform(c[UK_CAT + UK_NUM]); rows.append(('UK commercial, S4 facts (sensitivity)',) + demo(X, c.y_vs.values, 5, .25, 150))
k = pd.read_excel(RAW['kork'], sheet_name='data_v3_matlab'); k['Length overall'] = pd.to_numeric(k['Length overall'], errors='coerce')
yk = k['Occurrence severity'].values
drop_post = ['Livest lost - Total', 'People injured - Total', 'Pollution', 'Education', 'Inappropriate behavior', 'Equipment', 'Occurrence with ship(s)']
env = ['Wind force', 'Sea state', 'Natural light', 'Visibility', 'Weather conditions', 'bad weather']
Xa = k.drop(columns=['Occurrence severity', 'IMO number']); X4 = Xa.drop(columns=drop_post); Xs = X4.drop(columns=env)
from sklearn.impute import SimpleImputer as SI
for name, XX in [('223-case table, facts only', Xs), ('223-case table, original rung 1 (sensitivity)', X4), ('223-case table, all inputs', Xa)]:
    XX = SI(strategy='median').fit_transform(XX.astype(float))   # CHANGE vs draft: median imputation of length (draft filled missing length with 100)
    rows.append((name,) + demo(XX, yk, 20, .2, 200))
t = pd.DataFrame(rows, columns=['dataset', 'leaky_CV_AUROC', 'inside_folds_CV_AUROC', 'heldout_AUROC']); save(t, 'table3_oversampling.csv'); print(t.to_string(index=False))
