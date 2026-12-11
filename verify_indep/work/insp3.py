import sys; sys.path.insert(0,"/tmp/claude-0/-home-claude/39f9ec8d-9df8-51af-a74f-46759340bf0a/scratchpad/verify_indep/work")
from load import *
import pandas as pd
v=ves()
d=v[v.duplicated(['OccID','VesselID'],keep=False)]
g=d.groupby(['OccID','VesselID']).nunique(dropna=False); print((g>1).sum()[lambda s:s>0].sort_values().tail(20))
o=uko(); w=ukv()
print(o.shape,w.shape,'dup occ',o.Occurrence_Id.duplicated().sum(),'dup vessel rows',w.duplicated().sum(),'dup occ-vp',w.duplicated(['Occurrence_Id','Vessel_Profile_Id']).sum())
print('occ not in vessels',(~o.Occurrence_Id.isin(w.Occurrence_Id)).sum(),'vessel occ not in occ',(~w.Occurrence_Id.drop_duplicates().isin(o.Occurrence_Id)).sum(), 'vessel null VPid', w.Vessel_Profile_Id.isna().sum())
for c in ['Occurrence_Severity','Year_Reported']: print(o[c].value_counts(dropna=False).sort_index())
for c in ['Vessel_Severity','Vessel_Category_L1','Loss_Of_Vessel_Damage','Deaths_Total','Occurrence_Severity']: print(w[c].value_counts(dropna=False))
for c in ['Registered_Length_In_Metres','LOA_Length_Overall_in_Metres','GT_Gross_Tonnage']:
    s=w[c]; print(c, s.dropna().sample(10,random_state=0).tolist(), 'has comma',s.str.contains(',',na=False).sum(),'na',s.isna().sum())
print(o.Local_Date_Main_Event.head().tolist())
# occ severity consistent between files?
m=w.drop_duplicates('Occurrence_Id')[['Occurrence_Id','Occurrence_Severity','Year_Reported']].merge(o[['Occurrence_Id','Occurrence_Severity','Year_Reported']],on='Occurrence_Id')
print('sev mismatch',(m.Occurrence_Severity_x!=m.Occurrence_Severity_y).sum(),'year mismatch',(m.Year_Reported_x!=m.Year_Reported_y).sum())
