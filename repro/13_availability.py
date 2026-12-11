"""Step 2a: predictor-availability table with an empirical missingness-by-severity check."""
from common import *
DICT = pd.read_pickle(os.path.join(ROOT, '..', 'papers', 'dict.pkl')).drop_duplicates('Column name').set_index('Column name')['Description English']
G = {'V': 'Stable vessel characteristics', 'O': 'Basic occurrence information', 'E': 'Environmental observations', 'U': 'Uncertain timing (voyage or event detail)'}
# (variable used in model, source column, group, likely-known judgement, confidence, rationale)
CA = [
 ('VesselTypeDisplayEng', 'VesselTypeDisplayEng', 'V', 'Known before the event', 'High', 'Registry attribute of the vessel'),
 ('PropulsionTypeDisplayEng', 'PropulsionTypeDisplayEng', 'V', 'Known before the event', 'High', 'Registry attribute'),
 ('HullMaterialDisplayEng', 'HullMaterialDisplayEng', 'V', 'Known before the event', 'High', 'Registry attribute'),
 ('foreign', 'VesselFlagDisplayEng', 'V', 'Known before the event', 'High', 'Registry attribute (flag state)'),
 ('log_len', 'Length_Meters', 'V', 'Known before the event', 'High', 'Registry attribute; may be completed later from the registry'),
 ('log_gt', 'GrossTonnage', 'V', 'Known before the event', 'High', 'Registry attribute; may be completed later from the registry'),
 ('age', 'YearBuilt', 'V', 'Known before the event', 'High', 'Registry attribute; may be completed later from the registry'),
 ('ProvinceDisplayEng', 'ProvinceDisplayEng', 'O', 'Known at first report', 'High', 'Location is part of any initial notification'),
 ('AreaTypeDisplayEng', 'AreaTypeDisplayEng', 'O', 'Known at first report', 'Medium', 'Derived from location; coding may be refined later'),
 ('RoutingDisplayEng', 'RoutingDisplayEng', 'O', 'Known at first report', 'Medium', 'Derived from location; coding may be refined later'),
 ('month', 'OccDate', 'O', 'Known at first report', 'High', 'Date of occurrence'),
 ('hour', 'OccTime', 'O', 'Known at first report', 'High', 'Time of occurrence; exact midnight may be a placeholder'),
 ('LightConditionDisplayEng', 'LightConditionDisplayEng', 'E', 'Observable at the time; recording time not stated', 'Medium', 'Follows from date, time and place'),
 ('WeatherConditionDisplayEng', 'WeatherConditionDisplayEng', 'E', 'Observable at the time; recording time not stated', 'Low', 'May be entered or revised during follow-up'),
 ('SeaStateDisplayEng', 'SeaStateDisplayEng', 'E', 'Observable at the time; recording time not stated', 'Low', 'May be entered or revised during follow-up'),
 ('VisibilityDistance_Nm', 'VisibilityDistance_Nm', 'E', 'Observable at the time; recording time not stated', 'Low', 'May be entered or revised during follow-up'),
 ('WindSpeed_Knots', 'WindSpeed_Knots', 'E', 'Observable at the time; recording time not stated', 'Low', 'May be entered or revised during follow-up'),
 ('AirTemp_Celsius', 'AirTemp_Celsius', 'E', 'Observable at the time; recording time not stated', 'Low', 'May be entered or revised during follow-up'),
 ('CargoCategoryDisplayEng', 'CargoCategoryDisplayEng', 'U', 'Known for the voyage; recording time not stated', 'Medium', 'Voyage detail; vessel file repeats rows with differing cargo'),
 ('NumberOfCrew', 'NumberOfCrew', 'U', 'Known for the voyage; often not recorded (0 on 61% of records)', 'Low', 'Zero is likely "not recorded"; completeness may depend on follow-up'),
 ('NumberOfPass', 'NumberOfPass', 'U', 'Known for the voyage; recording time not stated', 'Low', 'Completeness may depend on follow-up')]
UK = [
 ('Vessel_Category_L1', 'Vessel_Category_L1', 'V', 'Known before the event', 'High', 'Registry attribute'),
 ('Ship_Craft_Type_L1', 'Ship_Craft_Type_L1', 'V', 'Known before the event', 'High', 'Registry attribute'),
 ('Hull_Material', 'Hull_Material', 'V', 'Known before the event', 'High', 'Registry attribute'),
 ('foreign', 'Flag_State', 'V', 'Known before the event', 'High', 'Registry attribute (flag state)'),
 ('age', 'Year_Built', 'V', 'Known before the event', 'High', 'Registry attribute'),
 ('lgt', 'GT_Gross_Tonnage', 'V', 'Known before the event', 'High', 'Registry attribute'),
 ('llen', 'Registered_Length_In_Metres', 'V', 'Known before the event', 'Medium', 'Registry attribute; recorded as 0 for 41% (treated as missing)'),
 ('State_Reporting', 'State_Reporting', 'O', 'Known at first report', 'High', 'Reporting administration'),
 ('Occurrence_Location', 'Occurrence_Location', 'O', 'Known at first report', 'High', 'Location type'),
 ('month', 'Local_Date_Main_Event', 'O', 'Known at first report', 'High', 'Month of occurrence (dates are month-level)'),
 ('Latitude', 'Latitude', 'O', 'Known at first report', 'High', 'Position'),
 ('Longitude', 'Longitude', 'O', 'Known at first report', 'High', 'Position'),
 ('Natural_Light', 'Natural_Light', 'E', 'Observable at the time; recording time not stated', 'Medium', 'Follows from date, time and place'),
 ('Sea_State', 'Sea_State', 'E', 'Observable at the time; recording time not stated', 'Low', 'May be entered or revised during follow-up'),
 ('Visibility', 'Visibility', 'E', 'Observable at the time; recording time not stated', 'Low', 'May be entered or revised during follow-up'),
 ('Weather', 'Weather', 'E', 'Observable at the time; recording time not stated', 'Low', 'May be entered or revised during follow-up'),
 ('Wind_Force', 'Wind_Force', 'E', 'Observable at the time; recording time not stated', 'Low', 'May be entered or revised during follow-up'),
 ('nves', 'Vessel_Profile_Id (count)', 'U', 'Known at first report, but describes the event', 'Medium', 'More than one vessel implies collision or contact, close to accident type')]
def missing_mask(s, col):
    if s.dtype == object or str(s.dtype).startswith('str'):
        u = s.astype(str).str.strip().str.upper()
        return s.isna() | u.str.contains('UNKNOWN') | u.isin(['NAN', 'NOT KNOWN', 'NONE', '', 'MISSING'])
    m = s.isna()
    if col in ('NumberOfCrew',): m = m | (s == 0)
    return m
rows = []
for ds, df, y, spec in [('Canada', pd.read_pickle(os.path.join(DATA, 'canada.pkl')).query('yr >= 2014'), 'y_main', CA),
                        ('UK commercial', pd.read_pickle(os.path.join(DATA, 'uk.pkl')).query('commercial'), 'y_vs', UK)]:
    yy = df[y].astype(int).values
    for var, src, g, when, conf, why in spec:
        m = missing_mask(df[var], var).values.astype(int)
        rows.append(dict(dataset=ds, variable=var, source_field=src, group=G[g], definition=DICT.get(src, '') if ds == 'Canada' else '', likely_known=when, confidence=conf, rationale=why,
                         missing_share=round(m.mean(), 3), missing_if_severe=round(m[yy == 1].mean(), 3), missing_if_not_severe=round(m[yy == 0].mean(), 3),
                         AUROC_missing_alone=round(roc_auc_score(yy, 1 - m), 3)))
t = pd.DataFrame(rows); t['flag'] = np.where((t.AUROC_missing_alone >= 0.6) | (t.AUROC_missing_alone <= 0.4), 'recording depends on severity', '')
save(t, 'table_s1_predictor_availability.csv')
pd.set_option('display.width', 250, 'display.max_colwidth', 40); print(t[['dataset', 'variable', 'group', 'confidence', 'missing_share', 'missing_if_severe', 'missing_if_not_severe', 'AUROC_missing_alone', 'flag']].to_string(index=False))
