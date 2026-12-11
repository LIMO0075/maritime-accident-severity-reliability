"""POST-HOC vessel-category feasibility assessment (28 Oct 2026). Not part of Version 1; not in run_all.sh.
Counts only. Models are run only if every relevant test set has >= 30 severe cases (pre-stated screening rule)."""
from common import *
from harmonise import vt_ca, vt_uk
OUT = os.path.join(ROOT, 'feasibility'); os.makedirs(OUT, exist_ok=True)
def sv(df, name): df.to_csv(os.path.join(OUT, name), index=False)

# ---------- Canada (2014+) ----------
ca = pd.read_pickle(os.path.join(DATA, 'canada.pkl')); ca = ca[ca.yr >= 2014].copy()
ca['grp'] = ca.VesselTypeDisplayEng.map(vt_ca)
ca['period'] = np.where(ca.yr >= 2022, 'test', 'train')
ca['gt'] = ca.GrossTonnage.where(ca.GrossTonnage > 0)
ca['gt_status'] = np.select([ca.GrossTonnage.isna(), ca.GrossTonnage == 0, ca.GrossTonnage < 100], ['missing', 'zero', '<100'], '>=100')
ca['y_own'] = ca.y_main
# ---------- UK commercial ----------
uk = pd.read_pickle(os.path.join(DATA, 'uk.pkl')); uk = uk[uk.commercial].copy()
v = pd.read_csv(RAW['uk_ves'], sep=';')
v['GT_Gross_Tonnage'] = pd.to_numeric(v.GT_Gross_Tonnage.astype(str).str.replace(',', '.'), errors='coerce')
v['r'] = v.Vessel_Severity.map({'Very Serious': 3, 'Serious': 2, 'Less Serious': 1, 'Marine Incident': 0})
pv = v.sort_values(['Occurrence_Id', 'r', 'GT_Gross_Tonnage'], ascending=[True, False, False]).groupby('Occurrence_Id').first()
uk = uk.join(pv[['Ship_Craft_Type_L2']], on='Occurrence_Id')
uk['grp'] = [vt_uk(a, b) for a, b in zip(uk.Vessel_Category_L1, uk.Ship_Craft_Type_L1)]
uk['period'] = np.where(uk.Year_Reported >= 2024, 'test', 'train')
uk['gt_status'] = np.select([uk.GT_Gross_Tonnage.isna(), uk.GT_Gross_Tonnage == 0, uk.GT_Gross_Tonnage < 100], ['missing', 'zero', '<100'], '>=100')
uk['y_own'] = uk.y_vs

def counts(d, label):
    rows = []
    for per in ['full', 'train', 'test']:
        s = d if per == 'full' else d[d.period == per]
        rows.append(dict(subset=label, period=per, n=len(s), severe_common=int(s.y_common.sum()), severe_own=int(s.y_own.sum()),
                         rate_common=round(s.y_common.mean(), 4) if len(s) else np.nan))
    return rows

# 1. Mapping tables (raw category -> harmonised group), with counts
mca = ca.groupby(['VesselTypeDisplayEng', 'VesselSubTypeDisplayEng', 'grp'], dropna=False).agg(n=('y_common', 'size'), severe_common=('y_common', 'sum')).reset_index()
muk = uk.groupby(['Vessel_Category_L1', 'Ship_Craft_Type_L1', 'Ship_Craft_Type_L2', 'grp'], dropna=False).agg(n=('y_common', 'size'), severe_common=('y_common', 'sum')).reset_index()
sv(mca, 'mapping_canada.csv'); sv(muk, 'mapping_uk.csv')

# 2. Counts by harmonised group
rows = []
for cty, d in [('Canada', ca), ('UK', uk)]:
    for g in ['fishing', 'cargo', 'passenger', 'service', 'other']:
        rows += [dict(country=cty, **r) for r in counts(d[d.grp == g], g)]
    rows += [dict(country=cty, **r) for r in counts(d[d.grp.isin(['fishing', 'cargo', 'passenger', 'service'])], 'four groups (V1 transfer population)')]
    rows += [dict(country=cty, **r) for r in counts(d, 'all')]
sv(pd.DataFrame(rows), 'counts_by_group.csv')

# 3. Candidate subsets
CA_MERCH_TYPES = ['CARGO - SOLID', 'CARGO - LIQUID', 'PASSENGER', 'FERRY']   # self-propelled merchant types
sub = {
 'A cargo + passenger (harmonised groups)': (ca.grp.isin(['cargo', 'passenger']), uk.grp.isin(['cargo', 'passenger'])),
 'B merchant >=100 GT: Canada cargo/tanker/passenger/ferry types with GT>=100; UK category "Merchant Vessel >= 100gt" and cargo/passenger type with recorded GT>=100':
   (ca.VesselTypeDisplayEng.isin(CA_MERCH_TYPES) & (ca.GrossTonnage >= 100),
    (uk.Vessel_Category_L1 == 'Merchant Vessel >= 100gt') & uk.Ship_Craft_Type_L1.isin(['Cargo ship', 'Passenger ship']) & (uk.GT_Gross_Tonnage >= 100)),
 'B2 merchant >=100 GT incl. service ships and tugs (broad)':
   (ca.VesselTypeDisplayEng.isin(CA_MERCH_TYPES + ['SERVICE SHIP', 'TUG', 'SURVEY/RESEARCH']) & (ca.GrossTonnage >= 100),
    (uk.Vessel_Category_L1 == 'Merchant Vessel >= 100gt') & uk.Ship_Craft_Type_L1.isin(['Cargo ship', 'Passenger ship', 'Service ship']) & (uk.GT_Gross_Tonnage >= 100)),
}
rows = []
for k, (mc, mu) in sub.items():
    rows += [dict(country='Canada', **r) for r in counts(ca[mc], k)] + [dict(country='UK', **r) for r in counts(uk[mu], k)]
sv(pd.DataFrame(rows), 'counts_subsets.csv')

# 4. Tonnage examination
tg = []
for cty, d, cat in [('Canada', ca[ca.VesselTypeDisplayEng.isin(CA_MERCH_TYPES)], 'VesselTypeDisplayEng'),
                    ('UK', uk[uk.Ship_Craft_Type_L1.isin(['Cargo ship', 'Passenger ship'])], 'Vessel_Category_L1')]:
    t = d.groupby([cat, 'gt_status']).agg(n=('y_common', 'size'), severe_common=('y_common', 'sum')).reset_index().rename(columns={cat: 'category'})
    t.insert(0, 'country', cty); tg.append(t)
sv(pd.concat(tg), 'tonnage_status.csv')
# severity-related missingness of GT within cargo + passenger
mg = []
for cty, d in [('Canada', ca[ca.grp.isin(['cargo', 'passenger'])]), ('UK', uk[uk.grp.isin(['cargo', 'passenger'])])]:
    miss = d.gt_status.isin(['missing', 'zero'])
    mg.append(dict(country=cty, n=len(d), gt_missing_or_zero=int(miss.sum()), share=round(miss.mean(), 3),
                   severe_rate_if_gt_missing=round(d.y_common[miss].mean(), 4) if miss.any() else np.nan, severe_rate_if_gt_recorded=round(d.y_common[~miss].mean(), 4)))
sv(pd.DataFrame(mg), 'tonnage_missing_by_severity.csv')
# UK category label vs recorded tonnage consistency
uk_cons = uk[uk.Ship_Craft_Type_L1.isin(['Cargo ship', 'Passenger ship'])].groupby(['Vessel_Category_L1', 'gt_status']).size().unstack(fill_value=0).reset_index()
sv(uk_cons, 'uk_category_vs_tonnage.csv')

# 5. Coastal / inland / international indicators (within cargo + passenger)
def inland_ca(s): return 'inland' if s in ('RIVER', 'LAKE', 'CANAL', 'LOCK') else ('port' if s in ('HARBOUR AREA', 'DRY DOCK') else ('coastal/sea' if pd.notna(s) else 'missing'))
def inland_uk(s):
    s = str(s)
    return 'inland' if s.startswith('Inland') else 'port' if 'Port area' in s else 'internal waters' if s.startswith('Internal') else 'coastal <=12 nm' if s.startswith('Coastal') else 'open sea' if s.startswith('Open sea') else 'missing'
cp_ca = ca[ca.grp.isin(['cargo', 'passenger'])].copy(); cp_uk = uk[uk.grp.isin(['cargo', 'passenger'])].copy()
cp_ca['water'] = cp_ca.AreaTypeDisplayEng.map(inland_ca); cp_uk['water'] = cp_uk.Occurrence_Location.map(inland_uk)
cp_ca['voyage'] = np.select([cp_ca.DepartureCountryDisplayEng.isna(), (cp_ca.DepartureCountryDisplayEng != 'CANADA') | (cp_ca.DestinationCountryDisplayEng != 'CANADA')], ['missing', 'international'], 'domestic')
cp_uk['voyage'] = 'not recorded'
for d in (cp_ca, cp_uk): d['flag'] = d.foreign.map({0.0: 'national', 1.0: 'foreign'}).fillna('missing')
rows = []
for cty, d in [('Canada', cp_ca), ('UK', cp_uk)]:
    for f in ['water', 'voyage', 'flag']:
        t = d.groupby(f).agg(n=('y_common', 'size'), severe_common=('y_common', 'sum'), test_n=('period', lambda s: (s == 'test').sum())).reset_index().rename(columns={f: 'level'})
        t.insert(0, 'indicator', f); t.insert(0, 'country', cty); rows.append(t)
sv(pd.concat(rows), 'coastal_inland_international.csv')

# 6. Screening rule
ss = pd.DataFrame([r for r in pd.read_csv(os.path.join(OUT, 'counts_subsets.csv')).to_dict('records') if r['period'] == 'test'])
ss['passes_30_common'] = ss.severe_common >= 30; ss['passes_30_own'] = ss.severe_own >= 30
sv(ss, 'screening_rule.csv'); print(ss.to_string())
print('Any subset passes in both countries (common label):', ss.groupby('subset').passes_30_common.all().to_dict())
