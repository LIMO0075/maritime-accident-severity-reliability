import sys; sys.path.insert(0,"/tmp/claude-0/-home-claude/39f9ec8d-9df8-51af-a74f-46759340bf0a/scratchpad/verify_indep/work")
from load import *
o=occ(); v=ves()
print(o.shape,v.shape); print(o.columns[:3].tolist(), v.columns[:3].tolist())
print('dup OccID rows', o.OccID.duplicated().sum(), 'unique',o.OccID.nunique())
d=o[o.OccID.duplicated(keep=False)].sort_values('OccID')
print('dup rows fully identical?', d.drop_duplicates().OccID.duplicated().sum())
if len(d): 
    g=d.groupby('OccID').nunique(); print((g>1).sum()[lambda s:s>0])
print(o.OccDate.head(10).tolist()); print(o.OccTime.sample(30,random_state=1).tolist())
for c in ['ImoClasslevelDisplayEng','TotalDeaths','ProvinceDisplayEng','AreaTypeDisplayEng','RoutingDisplayEng','LightConditionDisplayEng','WeatherConditionDisplayEng','SeaStateDisplayEng']:
    print('--',c); print(o[c].value_counts(dropna=False).head(25))
for c in ['VisibilityDistance_Nm','WindSpeed_Knots','AirTemp_Celsius']:
    print('--',c); print(o[c].value_counts(dropna=False).head(8)); print(pd.to_numeric(o[c],errors='coerce').describe())
