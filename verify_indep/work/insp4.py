import sys; sys.path.insert(0,"/tmp/claude-0/-home-claude/39f9ec8d-9df8-51af-a74f-46759340bf0a/scratchpad/verify_indep/work")
from load import *
import pandas as pd
v=ves()
g=v.groupby(['OccID','VesselID'])[['VesselDamageDegreeDisplayEng','VesselFlagDisplayEng','Length_Meters','GrossTonnage','NumberOfCrew','VesselTypeDisplayEng','CargoCategoryDisplayEng']].nunique(dropna=False); print((g>1).sum())
o=uko(); w=ukv()
print('UK vessel-file occ sev varies within occ', (w.groupby('Occurrence_Id').Occurrence_Severity.nunique()>1).sum())
print('vessel sev == occ sev rows', (w.Occurrence_Severity==w.Vessel_Severity).mean())
ws=w.merge(o[['Occurrence_Id','Occurrence_Severity']],on='Occurrence_Id',suffixes=('_v','_o'))
print('vesselfile occsev vs occfile', (ws.Occurrence_Severity_v!=ws.Occurrence_Severity_o).sum())
print(pd.crosstab(ws.Occurrence_Severity_o, ws.Vessel_Severity))
for c in o.columns:
    s=o[c].dropna()
    if s.str.match(r'^-?\d+,\d+$').any(): print('decimal comma in occ',c,s[s.str.match(r'^-?\d+,\d+$')].head(3).tolist())
for c in w.columns:
    s=w[c].dropna()
    if s.str.match(r'^-?\d+,\d+$').any(): print('decimal comma in ves',c,s[s.str.match(r'^-?\d+,\d+$')].head(3).tolist())
yr=pd.to_datetime(o.Local_Date_Main_Event,errors='coerce').dt.year
print('local date year != Year_Reported', (yr!=o.Year_Reported.astype(int)).sum(), 'date NA', yr.isna().sum())
print(o.Date_Main_Event_Unconfirmed.value_counts(dropna=False))
print(pd.to_datetime(o.Local_Date_Main_Event).dt.day.value_counts().head())
print(w.Flag_State.value_counts().head(5))
