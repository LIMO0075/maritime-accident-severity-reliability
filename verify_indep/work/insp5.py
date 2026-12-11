import pandas as pd
x=pd.read_excel('/mnt/user-data/attachments/39f9ec8d-9df8-51af-a74f-46759340bf0a/8230f68b-Data_Used_HuseyinKorkmaz.xlsx',sheet_name=None)
for k,d in x.items(): print(k,d.shape)
d=x['data_v3_matlab']; print(d.columns.tolist()); print(d.head(3).T.head(40))
c=[c for c in d.columns if 'everity' in str(c)]; print(c); 
for cc in c: print(d[cc].value_counts(dropna=False))
print('fully dup rows',d.duplicated().sum(),'all-NA rows',d.isna().all(1).sum())
