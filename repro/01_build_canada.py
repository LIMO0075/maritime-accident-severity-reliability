"""Build Canadian occurrence-level table from raw TSB files (all years; main analysis filters to 2014+)."""
from common import *
def rd(p):
    d = pd.read_csv(p, encoding='utf-8-sig', low_memory=False); d.columns = [c.lstrip('﻿') for c in d.columns]; return d
occ = rd(RAW['ca_occ']); ves = rd(RAW['ca_ves'])
n_rows = len(occ)
occ['d'] = pd.to_datetime(occ.OccDate); occ['yr'] = occ.d.dt.year
o = occ.sort_values('OccID').drop_duplicates('OccID')
v = ves[ves.OccID.isin(o.OccID)].copy(); v['prim'] = (v.OccurrencePrimaryAccIncIND == 1).astype(int)
vp = v.sort_values(['OccID', 'prim'], ascending=[True, False]).drop_duplicates('OccID')
tl = set(v[v.VesselDamageDegreeDisplayEng.isin(['TOTAL LOSS', 'CONSTRUCTIVE TOTAL LOSS'])].OccID)
d = o.merge(vp, on='OccID', how='left', suffixes=('', '_v'))
d['imo_vs'] = (d.ImoClasslevelDisplayEng == 'VERY SERIOUS MARINE CASUALTY')
d['death'] = d.TotalDeaths > 0
d['missing_person'] = d.TotalMissingIndividuals > 0
d['total_loss'] = d.OccID.isin(tl)
d['y_main'] = (d.imo_vs | d.death | d.total_loss).astype(int)          # main label (2014+)
d['y_official'] = d.imo_vs.astype(int)
d['y_noimo'] = (d.death | d.missing_person | d.total_loss).astype(int)  # all-years label without IMO class
d['y_common'] = (d.death | d.total_loss).astype(int)                     # label shared with UK for transfer
d['person_type'] = d.AccIncTypeDisplayEng.fillna('').str.upper().str.contains('PERSON SERIOUSLY INJURED|PERSON OVERBOARD')
d['month'] = d.d.dt.month
d['hour'] = pd.to_numeric(d.OccTime.astype(str).str[:2], errors='coerce')   # OccTime is HH:MM:SS
d['age'] = d.yr - d.YearBuilt.where(d.YearBuilt > 1800)
d['age'] = d.age.where(d.age >= 0)
flag = d.VesselFlagDisplayEng
d['foreign'] = np.where(flag.isna(), np.nan, (flag != 'CANADA').astype(float))   # CHANGE vs draft: missing flag -> missing (was counted foreign)
d['log_len'] = np.log1p(d.Length_Meters.where(d.Length_Meters > 0))
d['log_gt'] = np.log1p(d.GrossTonnage.where(d.GrossTonnage > 0))
for k in CA_NUM + CA_POST_NUM: d[k] = pd.to_numeric(d[k], errors='coerce')
# Plausibility cleaning (added in the reproducibility audit, after the independent check flagged impossible values)
d['log_len'] = np.log1p(d.Length_Meters.where((d.Length_Meters > 0) & (d.Length_Meters <= 500)))
d['VisibilityDistance_Nm'] = d.VisibilityDistance_Nm.where(d.VisibilityDistance_Nm <= 50)
d['WindSpeed_Knots'] = d.WindSpeed_Knots.where(d.WindSpeed_Knots <= 150)
d['AirTemp_Celsius'] = d.AirTemp_Celsius.where(d.AirTemp_Celsius.between(-60, 45))
# Crew = 0 is kept as recorded (61% of records; severe rate 1.4% vs 3.8%). Treating it as missing changed calibration
# (see canada_cleaning_ablation.csv), so it is left unchanged and flagged for the predictor-availability review.
d['hour'] = d.hour.where(d.OccTime.astype(str) != '00:00:00')        # midnight exactly read as placeholder
d.to_pickle(os.path.join(DATA, 'canada.pkl'))
m = d[d.yr >= 2014]
log = dict(occurrence_rows=n_rows, unique_occurrences=len(o), occ_2014plus=len(m), severe_main=int(m.y_main.sum()), imo_vs=int(m.imo_vs.sum()),
           deaths=int(m.death.sum()), total_loss=int(m.total_loss.sum()), common_label=int(m.y_common.sum()),
           train_n=int((m.yr <= 2021).sum()), train_severe=int(m.y_main[m.yr <= 2021].sum()), test_n=int((m.yr >= 2022).sum()), test_severe=int(m.y_main[m.yr >= 2022].sum()),
           missing_flag=int(m.VesselFlagDisplayEng.isna().sum()), zero_length=int((m.Length_Meters == 0).sum()), zero_gt=int((m.GrossTonnage == 0).sum()),
           no_vessel_row=int(m.VesselTypeDisplayEng.isna().sum()), cleaned_length=int(((m.Length_Meters > 500)).sum()), cleaned_visibility=int((pd.to_numeric(m.VisibilityDistance_Nm,errors='coerce').isna()).sum()), cleaned_midnight=int((m.OccTime.astype(str) == '00:00:00').sum()), crew_zero=int((m.NumberOfCrew == 0).sum()))
save(pd.DataFrame([log]).T.reset_index().rename(columns={'index': 'item', 0: 'value'}), 'counts_canada.csv'); print(log)
