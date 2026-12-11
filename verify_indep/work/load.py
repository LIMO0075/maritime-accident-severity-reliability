import pandas as pd
U='/mnt/user-data/uploads/'; A='/mnt/user-data/attachments/39f9ec8d-9df8-51af-a74f-46759340bf0a/'
def ca(f):
    d=pd.read_csv(U+f,dtype=str,encoding='utf-8-sig',keep_default_na=False,na_values=[''])
    d.columns=[c.lstrip('﻿') for c in d.columns]
    return d
def occ(): return ca('MARSISdb_MDOTW_VW_OCCURRENCE_PUBLIC.csv')
def ves(): return ca('MARSISdb_MDOTW_VW_OCCURRENCE_VESSEL_PUBLIC.csv')
def uk(f): return pd.read_csv(A+f,sep=';',dtype=str,keep_default_na=False,na_values=[''])
def uko(): return uk('c46d4314-occurrences_1.csv')
def ukv(): return uk('f37ecfdf-vessels_1.csv')
