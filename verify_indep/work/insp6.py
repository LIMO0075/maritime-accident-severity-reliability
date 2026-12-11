import sys; sys.path.insert(0,"/tmp/claude-0/-home-claude/39f9ec8d-9df8-51af-a74f-46759340bf0a/scratchpad/verify_indep/work")
from load import *
import pandas as pd
o=occ().drop_duplicates('OccID'); o=o[o.OccDate.str[:4].astype(int)>=2014]
print('exact 00:00:00',(o.OccTime=='00:00:00').sum(), 'seconds nonzero',(o.OccTime.str[-2:]!='00').sum())
print(o.OccTime.str[:2].value_counts().sort_index().to_dict())
print('TotalDeaths NA',o.TotalDeaths.isna().sum(),'IMO NA',o.ImoClasslevelDisplayEng.isna().sum())
print(o.ImoClasslevelDisplayEng.value_counts(dropna=False))
v=ves(); v=v[v.OccID.isin(o.OccID)]
print('vessels per occ', v.drop_duplicates(['OccID','VesselID']).groupby('OccID').size().value_counts().sort_index().head(6).to_dict())
yb=pd.to_numeric(v.YearBuilt); print(v.loc[yb>2026,['OccID','YearBuilt']].drop_duplicates())
