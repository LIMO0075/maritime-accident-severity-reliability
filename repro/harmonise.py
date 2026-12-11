"""Map Canadian and UK records to shared variables by rule (used by the transfer analysis)."""
from common import *
import re
def ss_ca(s):
    s = str(s).upper()
    for k, v in [('GLASSY', 0), ('RIPPLED', 1), ('WAVELETS', 2), ('SMOOTH', 2), ('SLIGHT', 3), ('MODERATE', 4), ('VERY ROUGH', 6), ('ROUGH', 5), ('HIGH', 7)]:
        if k in s: return v
    return np.nan
def ss_uk(s):
    m = re.match(r'\s*(\d)', str(s)); return float(m.group(1)) if m else np.nan
def vt_ca(s):
    s = str(s).upper()
    if 'FISH' in s: return 'fishing'
    if 'PASSENGER' in s or 'FERRY' in s: return 'passenger'
    if 'CARGO' in s or 'BARGE' in s: return 'cargo'
    if 'TUG' in s or 'SERVICE' in s or 'SURVEY' in s: return 'service'
    return 'other'
def vt_uk(cat, typ):
    s = str(cat); t = str(typ).lower()
    if 'Fishing' in s: return 'fishing'
    if 'passenger' in t or 'ferry' in t: return 'passenger'
    if 'cargo' in t or 'tanker' in t or 'bulk' in t or 'container' in t: return 'cargo'
    if 'tug' in t or 'service' in t or 'offshore' in t: return 'service'
    return 'other'
def hull(s):
    s = str(s).upper()
    if 'STEEL' in s or 'IRON' in s: return 'steel'
    if 'ALUM' in s: return 'alu'
    if 'WOOD' in s: return 'wood'
    if any(k in s for k in ['PLASTIC', 'GRP', 'FIBER', 'FIBRE', 'COMPOSITE', 'FABRIC']): return 'frp'
    return 'other'
def area_ca(s):
    s = str(s).upper()
    if any(k in s for k in ['HARBOUR', 'LOCK', 'DRY', 'CANAL']): return 'port'
    if 'RIVER' in s or 'LAKE' in s: return 'inland'
    return 'sea'
def area_uk(s):
    s = str(s)
    if 'Port' in s: return 'port'
    if 'Inland' in s or 'river' in s.lower(): return 'inland'
    return 'sea'
def light(s, uk=False):
    s = str(s).lower()
    if uk: s = s.replace('daylight', 'day')
    return s if s in ('day', 'night', 'twilight') else 'unknown'
def bf_ca(k):
    if pd.isna(k): return np.nan
    for i, t in enumerate([1, 4, 7, 11, 17, 22, 28, 34, 41, 48, 56, 64]):
        if k < t: return i
    return 12
def bf_uk(s):
    m = re.match(r'\s*(\d+)', str(s)); return float(m.group(1)) if m else np.nan
def vis_ca(x):
    if pd.isna(x): return 'unk'
    return 'vp' if x < .5 else 'p' if x < 2 else 'm' if x < 5 else 'g' if x < 25 else 'vg'
def vis_uk(s):
    s = str(s)
    for k, v in [('Very poor', 'vp'), ('Poor', 'p'), ('Moderate', 'm'), ('Very good', 'vg'), ('Good', 'g')]:
        if s.startswith(k): return v
    return 'unk'
def wx(s):
    s = str(s).upper()
    for k, v in [('FOG', 'fog'), ('MIST', 'fog'), ('RAIN', 'rain'), ('SHOWER', 'rain'), ('SNOW', 'snow'), ('OVERCAST', 'overcast'), ('CLOUD', 'overcast'), ('CLEAR', 'clear'), ('FAIR', 'clear')]:
        if k in s: return v
    return 'unk'
def canada_shared(c):
    return pd.DataFrame({'light': c.LightConditionDisplayEng.map(light), 'sea': c.SeaStateDisplayEng.map(ss_ca), 'vt': c.VesselTypeDisplayEng.map(vt_ca),
        'hull': c.HullMaterialDisplayEng.map(hull), 'area': c.AreaTypeDisplayEng.map(area_ca), 'month': c.month, 'foreign': c.foreign, 'lgt': c.log_gt, 'llen': c.log_len, 'age': c.age,
        'wind': c.WindSpeed_Knots.map(bf_ca), 'vis': c.VisibilityDistance_Nm.map(vis_ca), 'wx': c.WeatherConditionDisplayEng.map(wx),
        'y_own': c.y_main, 'y_common': c.y_common, 'yr': c.yr}).reset_index(drop=True)
def uk_shared(u):
    return pd.DataFrame({'light': u.Natural_Light.map(lambda s: light(s, True)), 'sea': u.Sea_State.map(ss_uk), 'vt': [vt_uk(a, b) for a, b in zip(u.Vessel_Category_L1, u.Ship_Craft_Type_L1)],
        'hull': u.Hull_Material.map(hull), 'area': u.Occurrence_Location.map(area_uk), 'month': u.month, 'foreign': u.foreign, 'lgt': u.lgt, 'llen': u.llen, 'age': u.age,
        'wind': u.Wind_Force.map(bf_uk), 'vis': u.Visibility.map(vis_uk), 'wx': u.Weather.map(wx),
        'y_own': u.y_vs, 'y_common': u.y_common, 'yr': u.Year_Reported}).reset_index(drop=True)
CAT0 = ['light', 'vt', 'hull', 'area']; NUM0 = ['sea', 'month', 'foreign', 'lgt', 'llen', 'age']
CAT1 = CAT0 + ['wx', 'vis']; NUM1 = NUM0 + ['wind']
GROUPS = ['fishing', 'cargo', 'passenger', 'service']
CAT_S2 = ['vt', 'hull', 'area']; NUM_S2 = ['month', 'foreign', 'lgt', 'llen', 'age']
VERSIONS = {'T-S2 (primary) common label, same vessel groups, vessel + basic occurrence': ('y_common', CAT_S2, NUM_S2, GROUPS),
            'T-S2 without ship length (check)': ('y_common', CAT_S2, ['month', 'foreign', 'lgt', 'age'], GROUPS),'B0 own labels, 10 shared variables': ('y_own', CAT0, NUM0, None),
            'P1 common label': ('y_common', CAT0, NUM0, None),
            'P2 common label + same vessel groups': ('y_common', CAT0, NUM0, GROUPS),
            'P3 (sensitivity) P2 + wind, visibility, weather': ('y_common', CAT1, NUM1, GROUPS)}
