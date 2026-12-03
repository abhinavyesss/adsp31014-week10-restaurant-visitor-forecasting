'''
Sensitivity analysis -> figures/06_sensitivity.

Predictions are made for a *reference store-day* (median store, ordinary
Wednesday, no reservations, dry, median temperature) and one input is varied
at a time.  Average marginal effects (AME) are also reported.
'''

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUTPUTS, savefig, TEST_START
from models import get_context

DOW_ORDER = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

def reference_row(tr) -> pd.DataFrame:

    trend_test = (pd.Timestamp(TEST_START) - pd.Timestamp('2016-01-01')).days / 365.25

    return pd.DataFrame([{
        'dow': 'Wed', 'weekday_holiday': 0, 'holiday_eve': 0, 'next_day_off': 0, 'golden_week': 0,
        'trend': trend_test, 'store_mean_log': tr['store_mean_log'].median(),
        'store_dow_dev': 0.0, 'log_res': 0.0, 'has_res': 0, 'res_visitors': 0,
        'precipitation': 0.0, 'avg_temperature': tr['avg_temperature'].median(),
        'is_weekend': 0, 'day_off': 0,
    }])

def sweep(model, base, col, values, extra=None):

    d = pd.concat([base] * len(values), ignore_index=True)
    d[col] = values
    if extra:
        d = extra(d)

    return model.predict(d)

def with_res(d):

    d['log_res'] = np.log1p(d['res_visitors'])
    d['has_res'] = (d['res_visitors'] > 0).astype(int)

    return d

def ci_band(ctx, d):

    '''
    95% CI of the mean prediction from the coefficient covariance.
    '''

    pr = ctx['final'].res.get_prediction(d).summary_frame(alpha=.05)

    return pr['mean'].to_numpy(), pr['mean_ci_lower'].to_numpy(), pr['mean_ci_upper'].to_numpy()

def fig_calendar(ctx, base):

    m = ctx['final']
    rows = []
    for dow in DOW_ORDER:
        for kind in ['normal', 'holiday eve', 'weekday holiday', 'Golden Week']:
            d = base.copy()
            d['dow'] = dow
            wk = dow in ['Sat', 'Sun']
            if kind == 'holiday eve':
                d['holiday_eve'] = 1
            if kind == 'weekday holiday':
                if wk:
                    continue
                d['weekday_holiday'] = 1
            if kind == 'Golden Week':
                d['golden_week'] = 1
                d['weekday_holiday'] = int(not wk)
                d['holiday_eve'] = 1
            rows.append({'dow': dow, 'scenario': kind, 'pred': m.predict(d)[0]})
    df = pd.DataFrame(rows).pivot(index='dow', columns='scenario', values='pred').reindex(DOW_ORDER)
    df = df[['normal', 'holiday eve', 'weekday holiday', 'Golden Week']]
    fig, ax = plt.subplots(figsize=(15, 7))
    df.plot.bar(ax=ax, rot=0, width=.8)
    ax.set(title='Predicted visitors for the reference store: calendar scenarios',
           ylabel='predicted visitors', xlabel='')
    ax.legend(title='', fontsize=12, ncol=4, loc='upper left')
    savefig(fig, 'sensitivity', '01_calendar_scenarios')
    df.round(2).to_csv(OUTPUTS / 'table_sensitivity_calendar.csv')

def fig_continuous(ctx, base, tr):

    specs = [
        ('precipitation', np.linspace(0, 80, 41), 'precipitation (mm/day)', None),
        ('avg_temperature', np.linspace(-5, 32, 38), 'average temperature (°C)', None),
        ('res_visitors', np.arange(0, 41), 'reserved visitors (known in advance)', with_res),
        ('store_dow_dev', np.linspace(-.6, .6, 41), 'store\'s own weekday deviation (log)', None),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(19, 13), gridspec_kw={'hspace': .38})
    for a, (col, vals, xl, extra) in zip(axes.ravel(), specs):
        d = pd.concat([base] * len(vals), ignore_index=True)
        d[col] = vals
        if extra:
            d = extra(d)
        mean, lo, hi = ci_band(ctx, d)
        a.plot(vals, mean, 'C0-', lw=3)
        a.fill_between(vals, lo, hi, color='C0', alpha=.25, label='95% CI of mean')
        a.set(xlabel=xl, ylabel='predicted visitors')
        q = tr[col].quantile([.05, .95]) if col in tr else None
        if q is not None:
            a.axvspan(q.iloc[0], q.iloc[1], color='gray', alpha=.08, label='5–95% of data')
        a.legend(fontsize=11)
    axes[0, 0].set_title('Rain')
    axes[0, 1].set_title('Temperature')
    axes[1, 0].set_title('Reservations made before the forecast date')
    axes[1, 1].set_title('Store weekly pattern')
    fig.suptitle('One-at-a-time sensitivity (reference store, ordinary Wednesday)', y=1.01)
    savefig(fig, 'sensitivity', '02_continuous_sweeps')

def fig_store_size(ctx, base, tr):

    m = ctx['final']
    s = np.linspace(tr['store_mean_log'].quantile(.02), tr['store_mean_log'].quantile(.98), 9)
    grid = np.zeros((len(s), 7))
    for i, v in enumerate(s):
        for j, dow in enumerate(DOW_ORDER):
            d = base.copy()
            d['store_mean_log'], d['dow'] = v, dow
            grid[i, j] = m.predict(d)[0]
    fig, ax = plt.subplots(figsize=(13, 8))
    im = ax.imshow(grid, cmap='YlOrRd', aspect='auto', origin='lower')
    ax.set_xticks(range(7), DOW_ORDER)
    ax.set_yticks(range(len(s)), ['{:.0f}'.format(np.expm1(v)) for v in s])
    for i in range(len(s)):
        for j in range(7):
            ax.text(j, i, '{:.0f}'.format(grid[i, j]), ha='center', va='center', fontsize=12,
                    color='white' if grid[i, j] > grid.max() * .65 else 'black')
    plt.colorbar(im, ax=ax, label='predicted visitors')
    ax.grid(False)
    ax.set(ylabel='store typical size (geometric-mean visitors)',
           title='Predicted visitors by store size × day of week')
    savefig(fig, 'sensitivity', '03_store_size_by_dow_heatmap')

def fig_tornado(ctx, base, tr):

    m = ctx['final']
    p0 = m.predict(base)[0]
    items = []
    for col, lab in [('store_mean_log', 'Store size (P10→P90)'),
                     ('store_dow_dev', 'Store weekday pattern (P10→P90)'),
                     ('precipitation', 'Rain (0 → P95 mm)'),
                     ('avg_temperature', 'Temperature (P10→P90)')]:
        lo_v, hi_v = (0, tr[col].quantile(.95)) if col == 'precipitation' else tr[col].quantile([.1, .9])
        lo = sweep(m, base, col, [lo_v])[0]
        hi = sweep(m, base, col, [hi_v])[0]
        items.append((lab, lo - p0, hi - p0))
    r50 = tr.loc[tr['res_visitors'] > 0, 'res_visitors'].median()
    items.append(('Reservations (0 → {:.0f} visitors, median when >0)'.format(r50), 0,
                  sweep(m, base, 'res_visitors', [r50], with_res)[0] - p0))
    for col, lab in [('holiday_eve', 'Eve of a public holiday'), ('weekday_holiday', 'Weekday holiday'),
                     ('golden_week', 'Golden Week')]:
        items.append((lab, 0, sweep(m, base, col, [1])[0] - p0))
    items.append(('Saturday instead of Wednesday', 0, sweep(m, base, 'dow', ['Sat'])[0] - p0))
    items.sort(key=lambda t: abs(t[2] - t[1]))
    fig, ax = plt.subplots(figsize=(15, 8))
    for i, (lab, lo, hi) in enumerate(items):
        ax.barh(i, hi - lo, left=lo, color='C0' if hi >= lo else 'C3')
        ax.text(max(lo, hi) + .3, i, '{:+.1f} / {:+.1f}'.format(lo, hi), va='center', fontsize=11)
    ax.set_yticks(range(len(items)), [t[0] for t in items])
    ax.axvline(0, color='k')
    ax.set(xlabel='change in predicted visitors vs reference ({:.1f})'.format(p0),
           title='Tornado chart: which inputs move the forecast most?')
    savefig(fig, 'sensitivity', '04_tornado')

def average_marginal_effects(ctx):

    '''
    AME for continuous x under log link: mean(beta * mu) over holdout rows.
    '''

    m, va = ctx['final'], ctx['valid']
    mu = m.predict(va)
    rows = []
    for col, unit in [('precipitation', 10), ('avg_temperature', 5), ('log_res', 1),
                      ('store_mean_log', .1), ('store_dow_dev', .1), ('trend', 1)]:
        b = m.res.params[col]
        rows.append({'variable': col, 'unit': unit, 'AME (visitors per unit)': np.mean(b * mu) * unit,
                     '% change per unit': (np.exp(b * unit) - 1) * 100})
    for col in ['holiday_eve', 'weekday_holiday', 'golden_week']:
        d1, d0 = va.assign(**{col: 1}), va.assign(**{col: 0})
        rows.append({'variable': col, 'unit': '0→1',
                     'AME (visitors per unit)': np.mean(m.predict(d1) - m.predict(d0)),
                     '% change per unit': (np.exp(m.res.params[col]) - 1) * 100})
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUTS / 'table_average_marginal_effects.csv', index=False)
    print(df.round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(14, 7))
    d = df.sort_values('AME (visitors per unit)')
    ax.barh(['{}  (Δ={})'.format(v, u) for v, u in zip(d['variable'], d['unit'])], d['AME (visitors per unit)'],
            color=['C3' if v < 0 else 'C0' for v in d['AME (visitors per unit)']])
    ax.axvline(0, color='k')
    ax.set(xlabel='average change in visitors per store-day',
           title='Average marginal effects over the holdout period')
    savefig(fig, 'sensitivity', '05_average_marginal_effects')

def main():

    print('== Sensitivity ==')
    ctx = get_context()
    tr = ctx['train']
    base = reference_row(tr)
    print('  reference prediction: {:.2f} visitors'.format(ctx['final'].predict(base)[0]))
    fig_calendar(ctx, base)
    fig_continuous(ctx, base, tr)
    fig_store_size(ctx, base, tr)
    fig_tornado(ctx, base, tr)
    average_marginal_effects(ctx)

if __name__ == '__main__':
    main()
