"""Shared settings and helpers for the Paper 1 reproducible pipeline."""
import os, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, 'data'); RES = os.path.join(ROOT, 'results'); FIG = os.path.join(ROOT, 'figures')
UP = '/mnt/user-data/uploads/'
AT = '/mnt/user-data/attachments/39f9ec8d-9df8-51af-a74f-46759340bf0a/'
RAW = dict(
    ca_occ=UP + 'MARSISdb_MDOTW_VW_OCCURRENCE_PUBLIC.csv',
    ca_ves=UP + 'MARSISdb_MDOTW_VW_OCCURRENCE_VESSEL_PUBLIC.csv',
    uk_occ=AT + 'c46d4314-occurrences_1.csv',
    uk_ves=AT + 'f37ecfdf-vessels_1.csv',
    kork=AT + '8230f68b-Data_Used_HuseyinKorkmaz.xlsx')
N_BOOT = 500
LR_C = 0.3

# Canada facts-only predictors (rung 1)
CA_CAT = ['ProvinceDisplayEng', 'AreaTypeDisplayEng', 'RoutingDisplayEng', 'LightConditionDisplayEng', 'WeatherConditionDisplayEng',
          'SeaStateDisplayEng', 'VesselTypeDisplayEng', 'PropulsionTypeDisplayEng', 'HullMaterialDisplayEng', 'CargoCategoryDisplayEng']
CA_NUM = ['VisibilityDistance_Nm', 'WindSpeed_Knots', 'AirTemp_Celsius', 'month', 'hour', 'foreign', 'log_len', 'log_gt', 'age', 'NumberOfCrew', 'NumberOfPass']
CA_TYPE = ['AccIncTypeDisplayEng']
CA_POST_CAT = ['OccClassDisplayEng', 'InjuriesIND_DisplayEng', 'DamageIND_DisplayEng', 'PollutionIND_DisplayEng', 'SearchAndRescueIND_DisplayEng']
CA_POST_NUM = ['TotalSeriousInjuries', 'TotalMinorInjuries', 'TotalMissingIndividuals', 'TotalPeopleInTheWater']
# S2 (primary facts-only set, chosen post hoc for availability): vessel characteristics + basic occurrence information
CA_S2_CAT = ['VesselTypeDisplayEng', 'PropulsionTypeDisplayEng', 'HullMaterialDisplayEng', 'ProvinceDisplayEng', 'AreaTypeDisplayEng', 'RoutingDisplayEng']
CA_S2_NUM = ['foreign', 'log_len', 'log_gt', 'age', 'month', 'hour']
CA_LADDER = {'1 facts at report time': (CA_S2_CAT, CA_S2_NUM),
             '2 + accident type': (CA_S2_CAT + CA_TYPE, CA_S2_NUM),
             '4 + all consequence fields': (CA_S2_CAT + CA_TYPE + CA_POST_CAT, CA_S2_NUM + CA_POST_NUM)}
# S4 = rung 1 of the earlier draft (adds environmental and uncertain-timing fields); kept as sensitivity
CA_LADDER_S4 = {'1 facts at report time': (CA_CAT, CA_NUM),
                '2 + accident type': (CA_CAT + CA_TYPE, CA_NUM),
                '4 + all consequence fields': (CA_CAT + CA_TYPE + CA_POST_CAT, CA_NUM + CA_POST_NUM)}
# UK predictors
UK_CAT = ['State_Reporting', 'Occurrence_Location', 'Natural_Light', 'Sea_State', 'Visibility', 'Weather', 'Wind_Force', 'Vessel_Category_L1', 'Ship_Craft_Type_L1', 'Hull_Material']
UK_NUM = ['month', 'foreign', 'age', 'lgt', 'llen', 'nves', 'Latitude', 'Longitude']
UK_S2_CAT = ['Vessel_Category_L1', 'Ship_Craft_Type_L1', 'Hull_Material', 'State_Reporting', 'Occurrence_Location']
UK_S2_NUM = ['foreign', 'age', 'lgt', 'llen', 'month', 'Latitude', 'Longitude']
def _uk_ladder(c, n):
    return {'1 facts at report time': (c, n),
            '2 + accident type': (c + ['Main_Event_L1'], n),
            '3 + damage, sank, abandoned': (c + ['Main_Event_L1', 'dmg'], n + ['sank', 'aband']),
            '4 + deaths, injuries': (c + ['Main_Event_L1', 'dmg'], n + ['sank', 'aband', 'deaths', 'inj'])}
UK_LADDER = _uk_ladder(UK_S2_CAT, UK_S2_NUM)
UK_LADDER_S4 = _uk_ladder(UK_CAT, UK_NUM)

def pre_ca(cat, num, minf=20):
    return ColumnTransformer([
        ('c', Pipeline([('i', SimpleImputer(strategy='constant', fill_value='MISSING')),
                        ('o', OneHotEncoder(handle_unknown='ignore', min_frequency=minf, sparse_output=False))]), cat),
        ('n', Pipeline([('i', SimpleImputer(strategy='median', add_indicator=True)), ('s', StandardScaler())]), num)])

def pre_uk(cat, num, minf=10):
    return ColumnTransformer([
        ('c', Pipeline([('i', SimpleImputer(strategy='constant', fill_value='MISSING')),
                        ('o', OneHotEncoder(handle_unknown='ignore', min_frequency=minf, sparse_output=False))]), cat),
        ('n', Pipeline([('i', SimpleImputer(strategy='median', add_indicator=True)), ('s', StandardScaler())]), num)])

def model(kind):
    if kind == 'LR':
        return LogisticRegression(C=LR_C, max_iter=3000)
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250, l2_regularization=1.0, random_state=0)

def make(pre, kind):
    return Pipeline([('p', pre), ('m', model(kind))])

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def cal_slope(y, p):
    return float(LogisticRegression(C=1e6, max_iter=2000).fit(logit(p).reshape(-1, 1), y).coef_[0][0])

def citl(y, p):
    """Calibration-in-the-large: intercept of a logistic model with logit(p) as offset (0 = average risk correct)."""
    import statsmodels.api as sm
    return float(sm.GLM(np.asarray(y), np.ones((len(y), 1)), family=sm.families.Binomial(), offset=logit(np.asarray(p))).fit().params[0])

def boot(y, p, seed=0, n=N_BOOT):
    r = np.random.default_rng(seed); a = []; b = []
    y = np.asarray(y); p = np.asarray(p)
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            a.append(roc_auc_score(y[i], p[i])); b.append(average_precision_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5]), np.percentile(b, [2.5, 97.5])

def metrics(y, p, ytrain_mean=None, seed=0):
    y = np.asarray(y); p = np.asarray(p)
    (alo, ahi), (blo, bhi) = boot(y, p, seed)
    o = top_stats(y, p)
    out = dict(n_test=len(y), n_severe=int(y.sum()), base_rate=round(y.mean(), 4),
               AUROC=round(roc_auc_score(y, p), 3), AUROC_lo=round(alo, 3), AUROC_hi=round(ahi, 3),
               AUPRC=round(average_precision_score(y, p), 3), AUPRC_lo=round(blo, 3), AUPRC_hi=round(bhi, 3),
               Brier=round(brier_score_loss(y, p), 4), cal_slope=round(cal_slope(y, p), 2), **o)
    if ytrain_mean is not None:
        out['Brier_constant'] = round(brier_score_loss(y, np.full(len(y), ytrain_mean)), 4)
    return out

def top_stats(y, p):
    y = np.asarray(y); p = np.asarray(p); o = np.argsort(p)
    t5 = np.array_split(o, 5)[-1]; k = int(len(y) * 0.1)
    return dict(top5th_pred=round(float(p[t5].mean()), 3), top5th_obs=round(float(y[t5].mean()), 3),
                top10pct_capture=round(float(y[o[-k:]].sum() / max(y.sum(), 1)), 3))

def save(df, name):
    df.to_csv(os.path.join(RES, name), index=False); print('saved', name)
