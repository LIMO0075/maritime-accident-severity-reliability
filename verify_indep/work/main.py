import sys; sys.path.insert(0,"/tmp/claude-0/-home-claude/39f9ec8d-9df8-51af-a74f-46759340bf0a/scratchpad/verify_indep/work")
from load import *
import pandas as pd, numpy as np, json, sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
R={}
def num(s): return pd.to_numeric(s.astype(str).str.replace(',', '.', regex=False).where(s.notna()), errors='coerce')
# ---------------- A. Canada
o=occ(); v=ves()
R['ca_raw_rows']=len(o); o=o.drop_duplicates('OccID',keep='first'); R['ca_unique_occ']=len(o)
o['year']=o.OccDate.str[:4].astype(int); o['month']=o.OccDate.str[5:7].astype(int)
o['hour']=pd.to_numeric(o.OccTime.str[:2],errors='coerce')
o=o[o.year>=2014].copy()
deaths=num(o.TotalDeaths).fillna(0)
o['imo_vs']=(o.ImoClasslevelDisplayEng=='VERY SERIOUS MARINE CASUALTY').astype(int)
o['dead']=(deaths>0).astype(int)
tl=v[v.VesselDamageDegreeDisplayEng.isin(['TOTAL LOSS','CONSTRUCTIVE TOTAL LOSS'])].OccID.unique()
o['totloss']=o.OccID.isin(tl).astype(int)
o['severe']=o[['imo_vs','dead','totloss']].max(1); o['common']=o[['dead','totloss']].max(1)
v['_p']=(v.OccurrencePrimaryAccIncIND=='1').astype(int); v['_ord']=np.arange(len(v))
pv=v.sort_values(['_p','_ord'],ascending=[False,True]).drop_duplicates('OccID')
R['ca_occ_with_primary_flag']=int(o.OccID.isin(v[v._p==1].OccID).sum()); R['ca_occ_no_vessel']=int((~o.OccID.isin(v.OccID)).sum())
d=o.merge(pv,on='OccID',how='left',suffixes=('','_v'))
assert len(d)==len(o)
R.update(ca_n=len(d),ca_severe=int(d.severe.sum()),ca_imo_vs=int(d.imo_vs.sum()),ca_deaths=int(d.dead.sum()),ca_totloss=int(d.totloss.sum()),ca_common=int(d.common.sum()))
R['ca_severe_only_imo']=int(((d.imo_vs==1)&(d.common==0)).sum())
tr=d[d.year<=2021]; te=d[d.year>=2022]
R.update(ca_train_n=len(tr),ca_train_severe=int(tr.severe.sum()),ca_test_n=len(te),ca_test_severe=int(te.severe.sum()))
R['ca_test_years']=te.year.value_counts().sort_index().to_dict()
cat=['ProvinceDisplayEng','AreaTypeDisplayEng','RoutingDisplayEng','LightConditionDisplayEng','WeatherConditionDisplayEng','SeaStateDisplayEng','VesselTypeDisplayEng','PropulsionTypeDisplayEng','HullMaterialDisplayEng','CargoCategoryDisplayEng']
def feats(d, flag_missing_as=np.nan):
    X=d[cat].copy()
    X['vis']=num(d.VisibilityDistance_Nm); X['wind']=num(d.WindSpeed_Knots); X['airt']=num(d.AirTemp_Celsius)
    X['month']=d.month; X['hour']=d.hour
    X['foreign']=np.where(d.VesselFlagDisplayEng.isna(),flag_missing_as,(d.VesselFlagDisplayEng!='CANADA').astype(float))
    X['loglen']=np.log1p(num(d.Length_Meters)); X['loggt']=np.log1p(num(d.GrossTonnage))
    yb=num(d.YearBuilt); yb=yb.where(yb>1800); X['age']=d.year-yb
    X['crew']=num(d.NumberOfCrew); X['pass']=num(d.NumberOfPass)
    return X
numc=['vis','wind','airt','month','hour','foreign','loglen','loggt','age','crew','pass']
def fit(tr,te,y='severe',unk='ignore',flagna=np.nan,seed=42,B=500):
    Xtr,Xte=feats(tr,flagna),feats(te,flagna)
    pre=ColumnTransformer([('c',Pipeline([('i',SimpleImputer(strategy='constant',fill_value='MISSING')),('o',OneHotEncoder(handle_unknown=unk,min_frequency=20))]),cat),
                           ('n',Pipeline([('i',SimpleImputer(strategy='median',add_indicator=True)),('s',StandardScaler())]),numc)])
    m=Pipeline([('p',pre),('lr',LogisticRegression(C=0.3,max_iter=3000))]).fit(Xtr,tr[y])
    p=m.predict_proba(Xte)[:,1]; yt=te[y].values; auc=roc_auc_score(yt,p)
    rng=np.random.default_rng(seed); bs=[]
    while len(bs)<B:
        i=rng.integers(0,len(yt),len(yt))
        if yt[i].min()==yt[i].max(): continue
        bs.append(roc_auc_score(yt[i],p[i]))
    return auc,np.percentile(bs,2.5),np.percentile(bs,97.5)
R['model_main']=fit(tr,te)
R['sens_unknown_infrequent']=fit(tr,te,unk='infrequent_if_exist')
R['sens_flag_missing_foreign']=fit(tr,te,flagna=1.0)
R['sens_common_label']=fit(tr,te,y='common')
R['sens_seed_0']=fit(tr,te,seed=0)
# data quality
R['ca_dup_occ_rows_removed']=R['ca_raw_rows']-R['ca_unique_occ']
R['ca_kept_occtime_missing']=int(d.OccTime.isna().sum())
R['ca_kept_hour00']=int((d.hour==0).sum()); R['ca_kept_time_on_hour']=int(d.OccTime.fillna('').str.endswith(':00:00').sum())
R['ca_kept_flag_missing']=int(d.VesselFlagDisplayEng.isna().sum())
L=num(d.Length_Meters); G=num(d.GrossTonnage); yb=num(d.YearBuilt)
R['ca_kept_len0']=int((L==0).sum()); R['ca_kept_gt0']=int((G==0).sum()); R['ca_kept_len_gt500']=int((L>500).sum())
R['ca_kept_yb_le1800']=int((yb<=1800).sum()); R['ca_kept_yb_after_occ']=int((yb>d.year).sum())
R['ca_kept_vis_gt100']=int((num(d.VisibilityDistance_Nm)>100).sum()); R['ca_kept_wind_gt150']=int((num(d.WindSpeed_Knots)>150).sum()); R['ca_kept_airt_gt45']=int((num(d.AirTemp_Celsius)>45).sum())
R['ca_kept_crew0']=int((num(d.NumberOfCrew)==0).sum())
R['ca_kept_year2026']=int((d.year==2026).sum())
# ---------------- B. UK
uo=uko(); uw=ukv()
rank={'Very Serious':4,'Serious':3,'Less Serious':2,'Marine Incident':1}
uw['_r']=uw.Vessel_Severity.map(rank); uw['_gt']=num(uw.GT_Gross_Tonnage); uw['_len']=num(uw.Registered_Length_In_Metres); uw['_ord']=np.arange(len(uw))
R['uk_vessel_sev_unmapped']=int(uw._r.isna().sum())
pw=uw.sort_values(['_r','_gt','_ord'],ascending=[False,False,True],na_position='last').drop_duplicates('Occurrence_Id')
dead=uw.assign(dt=num(uw.Deaths_Total).fillna(0)).groupby('Occurrence_Id').dt.sum()
loss=uw.assign(l=uw.Loss_Of_Vessel_Damage.fillna('').str.startswith('Loss')).groupby('Occurrence_Id').l.any()
u=uo.merge(pw[['Occurrence_Id','Vessel_Category_L1','_gt','_len','LOA_Length_Overall_in_Metres']],on='Occurrence_Id',how='left')
u['severe']=(u.Occurrence_Severity=='Very Serious').astype(int)
u['common']=((u.Occurrence_Id.map(dead).fillna(0)>0)|u.Occurrence_Id.map(loss).fillna(False)).astype(int)
u['yr']=u.Year_Reported.astype(int)
R.update(uk_n_before=len(u),uk_severe_before=int(u.severe.sum()),uk_common_before=int(u.common.sum()))
k=u[~u.Vessel_Category_L1.fillna('').str.startswith('Recreational')]
R.update(uk_n_after=len(k),uk_severe_after=int(k.severe.sum()),uk_common_after=int(k.common.sum()),
 uk_train_n_after=int((k.yr<=2023).sum()),uk_train_severe_after=int(k[k.yr<=2023].severe.sum()),
 uk_test_n_after=int((k.yr>=2024).sum()),uk_test_severe_after=int(k[k.yr>=2024].severe.sum()),
 uk_zero_len_share=float((k._len==0).mean()),uk_zero_len_n=int((k._len==0).sum()),uk_zero_gt_share=float((k._gt==0).mean()),uk_zero_gt_n=int((k._gt==0).sum()),
 uk_zero_loa_n=int((num(k.LOA_Length_Overall_in_Metres)==0).sum()))
# tie stats
mx=uw.groupby('Occurrence_Id')._r.transform('max'); top=uw[uw._r==mx]; c=top.groupby('Occurrence_Id').size()
R['uk_occ_multi_vessel']=int((uw.groupby('Occurrence_Id').size()>1).sum()); R['uk_occ_severity_tie']=int((c>1).sum())
tg=top[top.Occurrence_Id.isin(c[c>1].index)]; R['uk_occ_tie_also_gt_tie']=int(tg.groupby('Occurrence_Id')._gt.apply(lambda s:(s==s.max()).sum()>1).sum())
# recreational mixed occurrences
rec=uw.Vessel_Category_L1.str.startswith('Recreational'); g=uw.assign(rec=rec).groupby('Occurrence_Id').rec.agg(['any','all'])
R['uk_occ_mixed_rec_nonrec']=int((g['any']&~g['all']).sum())
R['uk_vs_after_common0']=int(((k.severe==1)&(k.common==0)).sum())
# ---------------- C
x=pd.read_excel('/mnt/user-data/attachments/39f9ec8d-9df8-51af-a74f-46759340bf0a/8230f68b-Data_Used_HuseyinKorkmaz.xlsx',sheet_name='data_v3_matlab')
R.update(t223_rows=len(x),t223_vs=int((x['Occurrence severity']==1).sum()),t223_serious=int((x['Occurrence severity']==0).sum()),
 t223_dup_rows=int(x.duplicated().sum()),t223_dup_imo=int(x['IMO number'].duplicated().sum()),
 t223_deaths_but_0=int(((x['Livest lost - Total']>0)&(x['Occurrence severity']==0)).sum()),t223_len0=int((x['Length overall']==0).sum()),t223_nas=int(x.isna().sum().sum()))
R['sklearn']=sklearn.__version__
json.dump(R,open('results.json','w'),indent=1,default=lambda z: float(z) if hasattr(z,'__float__') else str(z))
for k_,v_ in R.items(): print(k_,v_)
