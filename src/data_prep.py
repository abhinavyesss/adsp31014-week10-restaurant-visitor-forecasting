'''
Load raw files and build the store-day modelling table.

Main entry point: ``build_dataset(cutoff)``
    * ``train``  – every observed store-day strictly before ``cutoff``
    * ``target`` – rows to predict (validation days, or the submission grid)

Every store-level aggregate and every reservation feature is computed using
information available *before* ``cutoff`` only, so validation mimics the real
forecasting situation exactly.
'''

from functools import lru_cache

import numpy as np
import pandas as pd

from config import DATA, GOLDEN_WEEK, TRAIN_START, VALID_END, VALID_START, WEATHER, WEATHER_COVERAGE_MIN, WEATHER_DAILY

WEATHER_VARS = ['avg_temperature', 'precipitation', 'hours_sunlight']
RARE_GENRE_MIN_STORES = 10

# Raw loading (cached so every script can call it cheaply).
@lru_cache(maxsize = None)
def load_raw() -> dict:

    print('Loading raw CSVs ...')
    raw = {
        'visits': pd.read_csv(DATA / 'air_visit_data.csv', parse_dates=['visit_date']),
        'stores': pd.read_csv(DATA / 'air_store_info.csv'),
        'dates': pd.read_csv(DATA / 'date_info.csv', parse_dates=['calendar_date']),
        'air_res': pd.read_csv(DATA / 'air_reserve.csv', parse_dates=['visit_datetime', 'reserve_datetime']),
        'hpg_res': pd.read_csv(DATA / 'hpg_reserve.csv', parse_dates=['visit_datetime', 'reserve_datetime']),
        'relation': pd.read_csv(DATA / 'store_id_relation.csv'),
        'submission': pd.read_csv(DATA / 'sample_submission.csv'),
    }

    # Keep only hpg reservations we can link to an air store (saves memory).
    hpg = raw['hpg_res'].merge(raw['relation'], on='hpg_store_id', how='inner')
    raw['hpg_res'] = hpg.drop(columns='hpg_store_id')

    return raw

def submission_grid() -> pd.DataFrame:

    sub = load_raw()['submission'].copy()
    sub['air_store_id'] = sub['id'].str[:20]
    sub['visit_date'] = pd.to_datetime(sub['id'].str[21:])

    return sub[['id', 'air_store_id', 'visit_date']]

# Calendar.
def calendar_table() -> pd.DataFrame:

    d = load_raw()['dates'].rename(columns={'calendar_date': 'visit_date'}).copy()
    d['dow'] = d['visit_date'].dt.day_name().str[:3]
    d['is_weekend'] = d['dow'].isin(['Sat', 'Sun']).astype(int)
    d['day_off'] = ((d['holiday_flg'] == 1) | (d['is_weekend'] == 1)).astype(int)

    # Day before a day off (e.g. Friday night / eve of a holiday) tends to be busy.
    d['next_day_off'] = d['day_off'].shift(-1).fillna(0).astype(int)

    # Eve of a public holiday (Fri/Sat 'eve of weekend' is already in the DOW dummies).
    d['holiday_eve'] = d['holiday_flg'].shift(-1).fillna(0).astype(int)

    # Holiday falling on a weekday behaves like a Saturday.
    d['weekday_holiday'] = ((d['holiday_flg'] == 1) & (d['is_weekend'] == 0)).astype(int)
    d['golden_week'] = 0

    for a, b in GOLDEN_WEEK:
        d.loc[d['visit_date'].between(a, b), 'golden_week'] = 1
    d['month'] = d['visit_date'].dt.month
    d['trend'] = (d['visit_date'] - pd.Timestamp(TRAIN_START)).dt.days / 365.25

    return d.drop(columns='day_of_week')

# Reservations (air + linked hpg).
def reservation_table(cutoff: str) -> pd.DataFrame:

    '''
    Daily reservation totals per store.

    For visit dates on/after ``cutoff`` only reservations *made* before the
    cutoff are counted – that is all a forecaster would know.
    '''

    raw = load_raw()
    res = pd.concat([raw['air_res'], raw['hpg_res']], ignore_index=True)
    res['visit_date'] = res['visit_datetime'].dt.normalize()
    cut = pd.Timestamp(cutoff)
    known = (res['visit_date'] < cut) | (res['reserve_datetime'] < cut)
    res = res.loc[known]
    res['lead_days'] = (res['visit_datetime'] - res['reserve_datetime']).dt.total_seconds() / 86400
    agg = (res.groupby(['air_store_id', 'visit_date'])
              .agg(res_visitors=('reserve_visitors', 'sum'),
                   res_count=('reserve_visitors', 'size'),
                   res_lead_days=('lead_days', 'mean'))
              .reset_index())

    return agg

# Weather – nearest station that actually records each variable.
@lru_cache(maxsize=None)
def weather_table() -> pd.DataFrame:

    print('Building weather features ...')
    stores = load_raw()['stores']
    dist = pd.read_csv(WEATHER / 'air_station_distances.csv')
    manifest = pd.read_csv(WEATHER / 'feature_manifest.csv').set_index('id')
    available = {p.stem for p in WEATHER_DAILY.glob('*.csv')}
    dist = dist[dist['station_id'].isin(available)].set_index('station_id')

    stores = stores.copy()
    stores['coord'] = ('(' + stores['latitude'].astype(str) + ', '
                       + stores['longitude'].astype(str) + ')')

    # For every coordinate and variable, pick the closest well-covered station.
    choice = {}
    for coord in stores['coord'].unique():
        order = dist[coord].sort_values().index
        for var in WEATHER_VARS:
            ok = manifest.reindex(order)[var] >= WEATHER_COVERAGE_MIN
            choice[(coord, var)] = ok[ok].index[0]

    needed = sorted(set(choice.values()))
    station_data = {
        s: pd.read_csv(WEATHER_DAILY / '{}.csv'.format(s), parse_dates=['calendar_date'])
              .set_index('calendar_date')[WEATHER_VARS]
        for s in needed
    }

    frames = []
    for coord, grp in stores.groupby('coord'):
        cols = {var: station_data[choice[(coord, var)]][var] for var in WEATHER_VARS}
        w = pd.DataFrame(cols)
        w['station_km'] = dist.loc[choice[(coord, 'avg_temperature')], coord]
        for sid in grp['air_store_id']:
            frames.append(w.assign(air_store_id=sid))
    w = (pd.concat(frames).rename_axis('visit_date').reset_index())

    # Fill remaining gaps: same-day prefecture median, then same-day overall median.
    w = w.merge(stores[['air_store_id']].assign(
        pref=stores['air_area_name'].str.split(' ').str[0]), on='air_store_id')
    for var in WEATHER_VARS:
        w[var] = w[var].fillna(w.groupby(['pref', 'visit_date'])[var].transform('median'))
        w[var] = w[var].fillna(w.groupby('visit_date')[var].transform('median'))

    return w.drop(columns='pref')

# Store attributes + history-based store effects.
def store_table() -> pd.DataFrame:

    s = load_raw()['stores'].copy()
    s['prefecture'] = s['air_area_name'].str.split(' ').str[0]
    s['city'] = s['air_area_name'].str.split(' ').str[:2].str.join(' ')
    counts = s['air_genre_name'].value_counts()
    rare = counts[counts < RARE_GENRE_MIN_STORES].index
    s['genre'] = s['air_genre_name'].where(~s['air_genre_name'].isin(rare), 'Other')

    return s[['air_store_id', 'genre', 'air_genre_name', 'prefecture', 'city', 'latitude', 'longitude']]

def store_history_features(hist: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:

    '''
    Store mean and store-specific weekly pattern, on the log1p scale.

    store_dow_dev = (store's own day-of-week deviation) - (all-store DOW deviation),
    i.e. how much this store's weekly shape differs from the typical one. The
    typical weekly shape is left to the DOW dummies, keeping both interpretable.
    '''

    h = hist.assign(log_v=np.log1p(hist['visitors']))
    s = (h.groupby('air_store_id')
          .agg(store_mean_log=('log_v', 'mean'),
               store_sd_log=('log_v', 'std'),
               store_n_days=('log_v', 'size'))
          .reset_index())
    h = h.merge(s[['air_store_id', 'store_mean_log']], on='air_store_id')
    h['dev'] = h['log_v'] - h['store_mean_log']
    global_dow = h.groupby('dow')['dev'].mean().rename('global_dev')
    sd = h.groupby(['air_store_id', 'dow'])['dev'].mean().rename('own_dev').reset_index()
    sd = sd.join(global_dow, on='dow')
    sd['store_dow_dev'] = sd['own_dev'] - sd['global_dev']

    return s, sd[['air_store_id', 'dow', 'store_dow_dev']]

# Assemble.
def _attach(df: pd.DataFrame, cutoff: str, hist: pd.DataFrame) -> pd.DataFrame:

    cal = calendar_table()
    res = reservation_table(cutoff)
    wx = weather_table()
    stores = store_table()
    s_feat, sd_feat = store_history_features(hist.merge(cal[['visit_date', 'dow']], on='visit_date'))

    out = (df.merge(cal, on='visit_date', how='left')
             .merge(stores, on='air_store_id', how='left')
             .merge(res, on=['air_store_id', 'visit_date'], how='left')
             .merge(wx, on=['air_store_id', 'visit_date'], how='left')
             .merge(s_feat, on='air_store_id', how='left')
             .merge(sd_feat, on=['air_store_id', 'dow'], how='left'))

    # Reservations: absent = zero reservations.
    out['res_visitors'] = out['res_visitors'].fillna(0)
    out['res_count'] = out['res_count'].fillna(0)
    out['has_res'] = (out['res_visitors'] > 0).astype(int)
    out['log_res'] = np.log1p(out['res_visitors'])
    out['res_lead_days'] = out['res_lead_days'].fillna(0)

    # Stores with no history before cutoff (rare): fall back to genre averages.
    genre_mean = out.groupby('genre')['store_mean_log'].transform('mean')
    out['store_mean_log'] = out['store_mean_log'].fillna(genre_mean)
    out['store_dow_dev'] = out['store_dow_dev'].fillna(0)
    out['store_sd_log'] = out['store_sd_log'].fillna(out['store_sd_log'].median())
    out['store_n_days'] = out['store_n_days'].fillna(0)

    return out

def build_dataset(cutoff: str = VALID_START, target: str = 'valid'):

    '''
    Return (train, target) feature tables.

    target='valid': predict observed visits in [VALID_START, VALID_END]
    target='test' : predict the sample_submission grid (no true values)
    '''

    visits = load_raw()['visits']
    hist = visits[visits['visit_date'] < pd.Timestamp(cutoff)]
    train = _attach(hist.copy(), cutoff, hist)

    if target == 'valid':
        tgt = visits[visits['visit_date'].between(VALID_START, VALID_END)].copy()
    elif target == 'test':
        tgt = submission_grid()
    else:
        raise ValueError(target)
    tgt = _attach(tgt, cutoff, hist)

    return train, tgt

if __name__ == '__main__':

    tr, va = build_dataset(VALID_START, 'valid')
    print(tr.shape, va.shape)
    print(tr.isna().sum()[tr.isna().sum() > 0])
    print(va.describe().T.round(2))
