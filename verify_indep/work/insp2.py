import sys; sys.path.insert(0,"/tmp/claude-0/-home-claude/39f9ec8d-9df8-51af-a74f-46759340bf0a/scratchpad/verify_indep/work")
from load import *
import pandas as pd
o=occ(); v=ves()
print(o.OccTime.str.len().value_counts(dropna=False)); print(o.OccTime[~o.OccTime.fillna('').str.match(r'^\d\d:\d\d:\d\d$')].value_counts(dropna=False).head())
print(o.OccDate.str.len().value_counts()); print(pd.to_datetime(o.OccDate.str[:10]).dt.year.value_counts().sort_index().tail(15))
print('vessel dup rows full', v.duplicated().sum(), 'dup (OccID,VesselID)', v.duplicated(['OccID','VesselID']).sum())
print(v.OccurrencePrimaryAccIncIND.value_counts(dropna=False))
p=v[v.OccurrencePrimaryAccIncIND=='1'].drop_duplicates(['OccID','VesselID']).groupby('OccID').size(); print('occ with >1 distinct primary',(p>1).sum())
print('occ in occ file with no vessel', (~o.OccID.drop_duplicates().isin(v.OccID)).sum(), 'vessels without occ', (~v.OccID.isin(o.OccID)).sum())
for c in ['VesselDamageDegreeDisplayEng','VesselFlagDisplayEng','VesselTypeDisplayEng','PropulsionTypeDisplayEng','HullMaterialDisplayEng','CargoCategoryDisplayEng']:
    print('--',c); print(v[c].value_counts(dropna=False).head(15))
for c in ['Length_Meters','GrossTonnage','YearBuilt','NumberOfCrew','NumberOfPass']:
    x=pd.to_numeric(v[c],errors='coerce'); print('--',c, v[c].head(3).tolist(),'nonnum',(x.isna()&v[c].notna()).sum(),'na',x.isna().sum(),'zeros',(x==0).sum()); print(x.describe())
print(pd.to_numeric(v.YearBuilt,errors='coerce').value_counts().sort_index().head(10))
