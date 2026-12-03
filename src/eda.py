'''
Exploratory data analysis -> figures/01_eda  (Data Description slides).
'''

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import OUTPUTS, savefig, TEST_END, TEST_START, VALID_START, WEATHER
from data_prep import build_dataset, load_raw, WEATHER_VARS

DOW_ORDER = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

def descriptive_table(df):

    cols = ['visitors', 'res_visitors', 'precipitation', 'avg_temperature', 'hours_sunlight', 'store_mean_log', 'store_n_days']
    t = df[cols].describe(percentiles=[.05, .25, .5, .75, .95]).T.round(2)
    t.to_csv(OUTPUTS / 'table_descriptive_stats.csv')

    print(t)

def fig_target_distribution(df):

    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    sns.histplot(df['visitors'].clip(upper=150), bins=75, ax=ax[0], color='C0')
    ax[0].set(title='Daily visitors (raw, clipped at 150)', xlabel='visitors', ylabel='store-days')
    sns.histplot(np.log1p(df['visitors']), bins=60, ax=ax[1], color='C1')
    ax[1].set(title='log(1 + visitors)', xlabel='log(1 + visitors)', ylabel='')
    fig.suptitle('Target is right-skewed – log scale is far more symmetric', y=1.02)

    savefig(fig, 'eda', '01_target_distribution')

def fig_mean_variance(df):

    s = df.groupby('air_store_id')['visitors'].agg(['mean', 'var']).dropna()

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(s['mean'], s['var'], s=12, alpha=.5, label='stores')
    x = np.linspace(1, s['mean'].max(), 200)
    ax.plot(x, x, 'k--', lw=2, label='Poisson: Var = mean')
    a = np.median((s['var'] - s['mean']) / s['mean'] ** 2)
    ax.plot(x, x + a * x ** 2, 'r-', lw=2, label='NegBin: Var = μ + {:.2f}μ²'.format(a))
    ax.set(xscale='log', yscale='log', xlabel='store mean visitors', ylabel='store variance', title='Overdispersion: variance grows faster than the mean')
    ax.legend()

    savefig(fig, 'eda', '02_mean_variance_overdispersion')

def fig_time_series(df):

    daily = df.groupby('visit_date').agg(total=('visitors', 'sum'), stores=('air_store_id', 'nunique'))
    daily['per_store'] = daily['total'] / daily['stores']

    fig, ax = plt.subplots(3, 1, figsize=(15, 12), sharex=True)
    ax[0].plot(daily.index, daily['total'], lw=1)
    ax[0].set(title='Total visitors per day', ylabel='visitors')
    ax[1].plot(daily.index, daily['stores'], lw=1, color='C2')
    ax[1].set(title='Number of stores reporting', ylabel='stores')
    ax[2].plot(daily.index, daily['per_store'], lw=1, color='C3')
    ax[2].plot(daily['per_store'].rolling(7, center=True).mean(), color='k', lw=2, label='7-day avg')
    ax[2].set(title='Average visitors per reporting store', ylabel='visitors / store')
    for a in ax:
        a.axvspan(pd.Timestamp(VALID_START), df['visit_date'].max(), color='orange', alpha=.15)
        a.axvspan(pd.Timestamp(TEST_START), pd.Timestamp(TEST_END), color='red', alpha=.12)
    ax[2].legend(loc='upper left')
    ax[0].text(pd.Timestamp(VALID_START), ax[0].get_ylim()[1] * .9, ' holdout', color='darkorange')
    ax[0].text(pd.Timestamp(TEST_START), ax[0].get_ylim()[1] * .9, ' forecast', color='red')
    fig.suptitle('Jump in July 2016 is new stores joining – not demand; per-store average is stable', y=1.0)

    savefig(fig, 'eda', '03_time_series')

def fig_dow(df):

    fig, ax = plt.subplots(figsize=(12, 6.5))

    sns.boxplot(data=df, x='dow', y='visitors', order=DOW_ORDER, showfliers=False, ax=ax)
    m = df.groupby('dow')['visitors'].mean().reindex(DOW_ORDER)

    ax.plot(range(7), m.values, 'ko-', label='mean')
    ax.set(title='Visitors by day of week', xlabel='', ylabel='visitors')
    ax.legend()

    savefig(fig, 'eda', '04_day_of_week')

def fig_holiday(df):

    d = df.assign(kind=np.select([df['golden_week'] == 1, df['holiday_flg'] == 1], ['Golden Week', 'Holiday'], 'Normal day'))
    g = d.groupby(['dow', 'kind'])['visitors'].mean().reset_index()

    fig, ax = plt.subplots(figsize=(13, 6.5))
    sns.barplot(data=g, x='dow', y='visitors', hue='kind', order=DOW_ORDER, hue_order=['Normal day', 'Holiday', 'Golden Week'], ax=ax)
    ax.set(title='Holidays lift weekdays to weekend levels', xlabel='', ylabel='mean visitors')

    savefig(fig, 'eda', '05_holiday_effect')

def fig_next_day_off(df):

    wk = df[df['day_off'] == 0]
    g = wk.groupby(['dow', 'next_day_off'])['visitors'].mean().unstack()
    g = g.reindex([d for d in DOW_ORDER if d in g.index])

    fig, ax = plt.subplots(figsize=(12, 6.5))
    g.plot.bar(ax=ax, rot=0)
    ax.set(title='Working days: busier when the next day is a day off', xlabel='', ylabel='mean visitors')
    ax.legend(['next day is a working day', 'next day is a day off'])

    savefig(fig, 'eda', '06_eve_of_day_off')

def fig_genre(df, stores):

    g = df.groupby('air_genre_name')['visitors'].agg(['mean', 'median']).join(stores['air_genre_name'].value_counts().rename('stores')).sort_values('mean')

    fig, ax = plt.subplots(1, 2, figsize=(17, 7), sharey=True)
    ax[0].barh(g.index, g['mean'], color='C0', label='mean')
    ax[0].barh(g.index, g['median'], color='C1', alpha=.7, label='median')
    ax[0].set(title='Visitors per day by genre', xlabel='visitors')
    ax[0].legend()
    ax[1].barh(g.index, g['stores'], color='C2')
    ax[1].set(title='Number of stores', xlabel='stores')

    for i, v in enumerate(g['stores']):
        ax[1].text(v + 2, i, str(v), va='center', fontsize=11)
    fig.suptitle('Genre matters – rare genres (<10 stores) are merged into \'Other\'', y=1.02)

    savefig(fig, 'eda', '07_genre')

def fig_genre_dayoff(df):

    g = df.groupby(['air_genre_name', 'day_off'])['visitors'].mean().unstack()
    g['lift_%'] = (g[1] / g[0] - 1) * 100
    g = g.sort_values('lift_%')

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = ['C3' if v < 0 else 'C0' for v in g['lift_%']]
    ax.barh(g.index, g['lift_%'], color=colors)
    ax.axvline(0, color='k')
    ax.set(title='Day-off lift differs by genre (motivates genre × day-off terms)', xlabel='% change in mean visitors on weekends/holidays vs working days')

    savefig(fig, 'eda', '08_genre_dayoff_lift')

def fig_prefecture_map(df, stores):

    s = df.groupby('air_store_id')['visitors'].mean().rename('mean_v')
    st = stores.join(s, on='air_store_id')
    st['prefecture'] = st['air_area_name'].str.split(' ').str[0]

    fig, ax = plt.subplots(1, 2, figsize=(18, 8), gridspec_kw={'width_ratios': [1, 1.2]})
    p = df.groupby('prefecture')['visitors'].mean().sort_values()
    ax[0].barh(p.index, p.values, color='C4')
    ax[0].set(title='Mean visitors by prefecture', xlabel='visitors')
    sc = ax[1].scatter(st['longitude'], st['latitude'], c=st['mean_v'], cmap='viridis', s=40, alpha=.8, vmax=st['mean_v'].quantile(.95))
    plt.colorbar(sc, ax=ax[1], label='store mean visitors')
    ax[1].set(title='Store locations (829 stores, 108 unique coordinates)', xlabel='longitude', ylabel='latitude')

    savefig(fig, 'eda', '09_prefecture_and_map')

def fig_store_history(df):

    n = df.groupby('air_store_id')['visit_date'].agg(['min', 'size'])

    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    sns.histplot(n['size'], bins=40, ax=ax[0])
    ax[0].set(title='Days of history per store', xlabel='observed days', ylabel='stores')
    sns.histplot(n['min'], bins=40, ax=ax[1], color='C2')
    ax[1].set(title='First observed date per store', xlabel='', ylabel='stores')
    ax[1].tick_params(axis='x', rotation=30)

    savefig(fig, 'eda', '10_store_history_length')

def fig_reservations(df):

    r = df[df['has_res'] == 1]

    fig, ax = plt.subplots(1, 2, figsize=(16, 7))
    ax[0].hexbin(np.log1p(r['res_visitors']), np.log1p(r['visitors']), gridsize=45, cmap='Blues', mincnt=1, bins='log')
    ax[0].plot([0, 5], [0, 5], 'r--', label='visitors = reserved')
    ax[0].set(title='Reserved vs actual visitors', xlabel='log(1 + reserved visitors)', ylabel='log(1 + actual visitors)')
    ax[0].legend()

    share = df.groupby(df['visit_date'].dt.to_period('M'))['has_res'].mean() * 100
    share.index = share.index.to_timestamp()
    ax[1].plot(share.index, share.values, 'o-')
    ax[1].set(title='Share of store-days with any reservation', ylabel='%', xlabel='')
    ax[1].tick_params(axis='x', rotation=30)
    fig.suptitle('Reservations are informative but sparse ({:.0%} of store-days)'.format(df['has_res'].mean()), y=1.02)

    savefig(fig, 'eda', '11_reservations')

def fig_reservation_cutoff():

    '''
    Why we only use reservations made before the forecast date.
    '''

    raw = load_raw()
    res = pd.concat([raw['air_res'], raw['hpg_res']])
    res['lead'] = (res['visit_datetime'] - res['reserve_datetime']).dt.total_seconds() / 86400

    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    sns.histplot(res['lead'].clip(upper=60), bins=60, ax=ax[0])
    ax[0].set(title='Reservation lead time', xlabel='days between booking and visit (clipped 60)')
    lead = np.sort(res['lead'].to_numpy())
    h = np.arange(0, 40)
    known = [np.mean(lead >= x) * 100 for x in h]

    ax[1].plot(h, known, 'o-', color='C3')
    ax[1].set(title='Share of bookings already made, by forecast horizon', xlabel='days ahead being forecast', ylabel='% of eventual bookings known')
    fig.suptitle('Far-ahead days have few known bookings – reservation signal fades with horizon', y=1.02)

    savefig(fig, 'eda', '12_reservation_lead_time')

def fig_weather(df):

    fig, ax = plt.subplots(1, 3, figsize=(20, 6), sharey=True)

    bins = {'precipitation': [-.1, 0, 1, 5, 10, 20, 40, 300],
            'avg_temperature': list(range(-10, 36, 5)),
            'hours_sunlight': [-.1, 1, 3, 5, 7, 9, 11, 15]}

    for a, var in zip(ax, WEATHER_VARS):
        b = pd.cut(df[var], bins[var])
        g = df.groupby(b, observed=True)['visitors'].agg(['mean', 'size'])
        a.bar(range(len(g)), g['mean'], color='C0')
        a.set_xticks(range(len(g)), [str(i) for i in g.index], rotation=40, fontsize=11)
        a.set(title=var.replace('_', ' '), xlabel='')

    ax[0].set_ylabel('mean visitors')
    fig.suptitle('Weather: heavy rain lowers visits slightly; temperature effect is weak', y=1.03)

    savefig(fig, 'eda', '13_weather_vs_visitors')

def fig_weather_coverage():

    m = pd.read_csv(WEATHER / 'feature_manifest.csv').set_index('id')
    cov = (m >= .95).mean().sort_values() * 100

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(cov.index, cov.values, color='C5')
    ax.set(title='Weather stations with ≥95% coverage, by variable', xlabel='% of 1,663 stations')

    savefig(fig, 'eda', '14_weather_coverage')

def fig_correlation(df):

    cols = ['visitors', 'store_mean_log', 'store_dow_dev', 'log_res', 'has_res', 'precipitation', 'avg_temperature', 'hours_sunlight', 'day_off', 'next_day_off', 'golden_week', 'trend']
    c = df[cols].assign(visitors=np.log1p(df['visitors'])).rename(columns={'visitors': 'log_visitors'}).corr()

    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(c, annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax, annot_kws={'size': 10}, cbar_kws={'shrink': .7})
    ax.set_title('Correlation matrix (numeric features)')

    savefig(fig, 'eda', '15_correlation_matrix')

def fig_golden_week(df):

    gw = df[df['visit_date'].between('2016-04-15', '2016-05-20')]
    d = gw.groupby('visit_date').agg(v=('visitors', 'mean'), off=('day_off', 'max'), gwk=('golden_week', 'max'))

    fig, ax = plt.subplots(figsize=(15, 6))
    colors = np.where(d['gwk'] == 1, 'C3', np.where(d['off'] == 1, 'C1', 'C0'))
    ax.bar(d.index, d['v'], color=colors)
    ax.set(title='Golden Week 2016 (red) vs normal days off (orange) – test window contains GW 2017', ylabel='mean visitors per store')
    ax.tick_params(axis='x', rotation=30)

    savefig(fig, 'eda', '16_golden_week_2016')

def main():

    print('== EDA ==')
    train, _ = build_dataset(TEST_START, 'test')   # Full history up to 2017-04-22.
    stores = load_raw()['stores']
    descriptive_table(train)
    fig_target_distribution(train)
    fig_mean_variance(train)
    fig_time_series(train)
    fig_dow(train)
    fig_holiday(train)
    fig_next_day_off(train)
    fig_genre(train, stores)
    fig_genre_dayoff(train)
    fig_prefecture_map(train, stores)
    fig_store_history(train)
    fig_reservations(train)
    fig_reservation_cutoff()
    fig_weather(train)
    fig_weather_coverage()
    fig_correlation(train)
    fig_golden_week(train)

if __name__ == '__main__':

    main()
