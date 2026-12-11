"""Build UK MAIB occurrence-level table from raw files. Zero length/tonnage treated as missing (correction)."""
from common import *
o = pd.read_csv(RAW['uk_occ'], sep=';'); v = pd.read_csv(RAW['uk_ves'], sep=';')
for c in ['Year_Built', 'GT_Gross_Tonnage', 'Registered_Length_In_Metres', 'Deaths_Total', 'Injuries_Total']:
    v[c] = pd.to_numeric(v[c].astype(str).str.replace(',', '.'), errors='coerce')
for c in ['Latitude', 'Longitude']:
    o[c] = pd.to_numeric(o[c].astype(str).str.replace(',', '.'), errors='coerce')
rk = {'Very Serious': 3, 'Serious': 2, 'Less Serious': 1, 'Marine Incident': 0}
v['r'] = v.Vessel_Severity.map(rk)
v = v.sort_values(['Occurrence_Id', 'r', 'GT_Gross_Tonnage'], ascending=[True, False, False])
pv = v.groupby('Occurrence_Id').first()
agg = v.groupby('Occurrence_Id').agg(deaths=('Deaths_Total', 'sum'), inj=('Injuries_Total', 'sum'),
                                      sank=('Did_The_Vessel_Sink', lambda s: (s == 'Yes').any()), aband=('Vessel_Abandoned', lambda s: (s == 'Yes').any()),
                                      lost=('Loss_Of_Vessel_Damage', lambda s: s.astype(str).str.startswith('Loss').any()), nves=('Vessel_Profile_Id', 'count'))
cols = ['Flag_State', 'Vessel_Category_L1', 'Ship_Craft_Type_L1', 'Registered_Length_In_Metres', 'GT_Gross_Tonnage', 'Hull_Material', 'Year_Built', 'Loss_Of_Vessel_Damage']
d = o.set_index('Occurrence_Id').join(pv[cols]).join(agg).reset_index()
d['y_vs'] = (d.Occurrence_Severity == 'Very Serious').astype(int)
d['y_common'] = ((d.deaths > 0) | d.lost.fillna(False)).astype(int)
d['month'] = pd.to_datetime(d.Local_Date_Main_Event, errors='coerce').dt.month
d['foreign'] = np.where(d.Flag_State.isna(), np.nan, (d.Flag_State != 'UNITED KINGDOM').astype(float))
d['age'] = d.Year_Reported - d.Year_Built.where(d.Year_Built > 1800); d['age'] = d.age.where(d.age >= 0)
d['zero_len'] = d.Registered_Length_In_Metres == 0; d['zero_gt'] = d.GT_Gross_Tonnage == 0
d['lgt'] = np.log1p(d.GT_Gross_Tonnage.where(d.GT_Gross_Tonnage > 0))
d['llen'] = np.log1p(d.Registered_Length_In_Metres.where(d.Registered_Length_In_Metres > 0))
d['dmg'] = d.Loss_Of_Vessel_Damage.astype(str)
d['commercial'] = ~d.Vessel_Category_L1.fillna('').str.contains('Recreational')
for k in ['sank', 'aband']: d[k] = d[k].astype(float)
d.to_pickle(os.path.join(DATA, 'uk.pkl'))
c = d[d.commercial]; te = c.Year_Reported >= 2024
log = dict(occurrences_all=len(d), severe_all=int(d.y_vs.sum()), recreational=int((~d.commercial).sum()), severe_recreational=int(d.y_vs[~d.commercial].sum()),
           commercial=len(c), severe_commercial=int(c.y_vs.sum()), common_label_commercial=int(c.y_common.sum()), label_agreement=round(float((c.y_common == c.y_vs).mean()), 4),
           train_n=int((~te).sum()), train_severe=int(c.y_vs[~te].sum()), test_n=int(te.sum()), test_severe=int(c.y_vs[te].sum()),
           zero_length_share_commercial=round(float(c.zero_len.mean()), 3), zero_gt_share_commercial=round(float(c.zero_gt.mean()), 3),
           missing_flag=int(c.Flag_State.isna().sum()), no_vessel_row=int(c.Vessel_Category_L1.isna().sum()))
save(pd.DataFrame([log]).T.reset_index().rename(columns={'index': 'item', 0: 'value'}), 'counts_uk.csv'); print(log)
