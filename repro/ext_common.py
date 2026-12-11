"""Shared code for the model-development extension (see extension/PROTOCOL.md)."""
from common import *
import itertools, json, hashlib, warnings
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
warnings.filterwarnings('ignore')
EXT = os.path.join(ROOT, 'extension'); os.makedirs(EXT, exist_ok=True)
EPS = 1e-4
clip = lambda p: np.clip(p, EPS, 1 - EPS)
lgt = lambda p: np.log(clip(p) / (1 - clip(p)))

GRIDS = {
    'LR': [dict(C=c) for c in [0.03, 0.1, 0.3, 1]],
    'EBM': [dict(interactions=i, learning_rate=l) for i in [0, 5] for l in [0.005, 0.02]],
    'LightGBM': [dict(num_leaves=nl, n_estimators=ne, min_child_samples=mc) for nl in [4, 15] for ne in [200, 600] for mc in [20, 50]],
    'CatBoost': [dict(depth=d, learning_rate=l, l2_leaf_reg=r) for d in [4, 6] for l in [0.03, 0.1] for r in [3, 10]],
}
ORDER = ['LR baseline', 'LR', 'EBM', 'LightGBM', 'CatBoost']   # simplest first

def weights(y, w):
    if w == 'none': return None
    y = np.asarray(y); p = y.mean(); return np.where(y == 1, 0.5 / p, 0.5 / (1 - p))

def _cats(X, cat, ref=None):
    X = X.copy()
    for c in cat: X[c] = X[c].astype(object).where(X[c].notna(), 'MISSING').astype(str)
    return X

class Fitted:
    def __init__(self, fam, params, w, cat, num, minf):
        self.fam, self.params, self.w, self.cat, self.num, self.minf = fam, params, w, cat, num, minf
    def fit(self, X, y):
        y = np.asarray(y); sw = weights(y, self.w); F = self.cat + self.num
        if self.fam in ('LR', 'LR baseline'):
            pre = pre_ca(self.cat, self.num, self.minf)
            self.m = Pipeline([('p', pre), ('m', LogisticRegression(C=self.params['C'], max_iter=5000))])
            self.m.fit(X[F], y, m__sample_weight=sw)
        elif self.fam == 'EBM':
            from interpret.glassbox import ExplainableBoostingClassifier
            Xc = _cats(X[F], self.cat)
            self.m = ExplainableBoostingClassifier(interactions=self.params['interactions'], learning_rate=self.params['learning_rate'],
                                                   feature_types=['nominal' if c in self.cat else 'continuous' for c in F], n_jobs=2, random_state=0)
            self.m.fit(Xc, y, sample_weight=sw)
        elif self.fam == 'LightGBM':
            import lightgbm as lgb
            Xc = _cats(X[F], self.cat); self.levels = {}
            for c in self.cat:
                vc = Xc[c].value_counts(); keep = list(vc[vc >= self.minf].index); self.levels[c] = keep
                Xc[c] = pd.Categorical(Xc[c].where(Xc[c].isin(keep), 'RARE'), categories=keep + ['RARE'])
            self.m = lgb.LGBMClassifier(learning_rate=0.03, verbose=-1, random_state=0, n_jobs=2, **self.params)
            self.m.fit(Xc, y, sample_weight=sw, categorical_feature=self.cat)
        elif self.fam == 'CatBoost':
            from catboost import CatBoostClassifier
            Xc = _cats(X[F], self.cat)
            self.m = CatBoostClassifier(iterations=500, verbose=0, random_seed=0, thread_count=2, **self.params)
            self.m.fit(Xc, y, cat_features=self.cat, sample_weight=sw)
        return self
    def X_(self, X):
        F = self.cat + self.num
        if self.fam in ('LR', 'LR baseline'): return X[F]
        Xc = _cats(X[F], self.cat)
        if self.fam == 'LightGBM':
            for c in self.cat:
                keep = self.levels[c]; Xc[c] = pd.Categorical(Xc[c].where(Xc[c].isin(keep), 'RARE'), categories=keep + ['RARE'])
        return Xc
    def predict(self, X): return self.m.predict_proba(self.X_(X))[:, 1]

class Cal:
    def __init__(self, kind): self.kind = kind
    def fit(self, p, y):
        if self.kind == 'platt': self.c = LogisticRegression(C=1e6, max_iter=5000).fit(lgt(p).reshape(-1, 1), y)
        elif self.kind == 'isotonic': self.c = IsotonicRegression(out_of_bounds='clip', y_min=EPS, y_max=1 - EPS).fit(p, y)
        return self
    def __call__(self, p):
        if self.kind == 'none': return clip(p)
        if self.kind == 'platt': return self.c.predict_proba(lgt(p).reshape(-1, 1))[:, 1]
        return clip(self.c.predict(p))

def recs_loss(y, p): p = clip(p); return -(y * np.log(p) + (1 - y) * np.log(1 - p))

def full_metrics(y, p, ytrain_mean):
    r = metrics(y, p, ytrain_mean)
    r['Brier_skill'] = round(1 - brier_score_loss(y, p) / brier_score_loss(y, np.full(len(y), ytrain_mean)), 3)
    r['citl'] = round(citl(y, p), 2); r['OE'] = round(np.mean(y) / np.mean(p), 2); r['log_loss'] = round(float(recs_loss(y, p).mean()), 4)
    return r

def sha(path): return hashlib.sha256(open(path, 'rb').read()).hexdigest()
