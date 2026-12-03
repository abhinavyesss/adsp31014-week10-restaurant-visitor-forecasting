'''
Out-of-sample evaluation + final forecast -> figures/05_prediction, outputs/submission.csv.
'''

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns

from config import OUTPUTS, savefig, SEED, TEST_START, VALID_START
from models import baseline_predict, get_context, get_final_context, metrics, rmsle

def collect_predictions(ctx):

    tr, va = ctx['train'], ctx['valid']
    pred_tr = {'Baseline (store×DOW median)': baseline_predict(tr, tr)}
    pred_va = {'Baseline (store×DOW median)': baseline_predict(tr, va)}
    for name, m in ctx['models'].items():
        pred_tr[name] = m.fitted()
        pred_va[name] = m.predict(va)

    return pred_tr, pred_va

def metrics_table(ctx, pred_tr, pred_va):

    rows = []
    for name in pred_va:
        for split, y, p in [('in-sample', ctx['train']['visitors'], pred_tr[name]),
                            ('out-of-sample', ctx['valid']['visitors'], pred_va[name])]:
            rows.append({'model': name, 'split': split, **metrics(y, p)})
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUTS / 'table_in_vs_out_of_sample.csv', index=False)
    print(df.round(4).to_string(index=False))

    return df

def fig_metrics(df):

    fig, ax = plt.subplots(1, 2, figsize=(20, 7))
    for a, met in zip(ax, ['RMSLE', 'MAE']):
        sns.barplot(data=df, x='model', y=met, hue='split', ax=a, palette=['C7', 'C0'])
        for c in a.containers:
            a.bar_label(c, fmt='%.3f' if met == 'RMSLE' else '%.2f', fontsize=11)
        a.set(xlabel='', title='{}: in-sample vs out-of-sample (39-day holdout)'.format(met))
        a.tick_params(axis='x', rotation=15, labelsize=12)
        a.legend(title='')
    fig.suptitle('Count GLMs give the lowest holdout RMSLE; train→holdout gap shows the cost of forecasting ahead', y=1.02)
    savefig(fig, 'prediction', '01_in_vs_out_of_sample_metrics')

def fig_metric_table(df):

    t = df.pivot(index='model', columns='split', values=['RMSLE', 'MAE'])
    t.columns = ['{} {}'.format(a, b) for a, b in t.columns]
    t = t.sort_values('RMSLE out-of-sample', ascending=False)
    fig, ax = plt.subplots(figsize=(15, 3.5))
    ax.axis('off')
    tb = ax.table(cellText=t.round(4).values, rowLabels=t.index, colLabels=t.columns,
                  loc='center', cellLoc='center')
    tb.auto_set_font_size(False)
    tb.set_fontsize(13)
    tb.scale(1, 2)
    ax.set_title('Prediction accuracy summary')
    savefig(fig, 'prediction', '02_metric_table')

def fig_actual_vs_pred(va, p):

    fig, ax = plt.subplots(1, 2, figsize=(18, 8))
    ax[0].hexbin(np.log1p(va['visitors']), np.log1p(p), gridsize=60, cmap='Blues', bins='log', mincnt=1)
    lim = [0, 6]
    ax[0].plot(lim, lim, 'r--')
    ax[0].set(xlabel='log(1 + actual)', ylabel='log(1 + predicted)',
              title='Holdout: actual vs predicted (r = {:.3f})'.format(np.corrcoef(np.log1p(va['visitors']), np.log1p(p))[0,1]))
    e = np.log1p(p) - np.log1p(va['visitors'])
    sns.histplot(e, bins=100, ax=ax[1], color='C0')
    ax[1].axvline(0, color='r', ls='--')
    ax[1].set(xlabel='log(1+pred) − log(1+actual)', title='Holdout log-error distribution')
    savefig(fig, 'prediction', '03_actual_vs_predicted')

def fig_daily_total(va, pred_va):

    d = va[['visit_date', 'visitors']].copy()
    for k, v in pred_va.items():
        d[k] = v
    g = d.groupby('visit_date').sum(numeric_only=True)
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.plot(g.index, g['visitors'], 'k-', lw=3, label='actual')
    for k, st in zip(pred_va, [':', '--', '-.', '-']):
        ax.plot(g.index, g[k], st, lw=2, label=k)
    ax.set(title='Holdout period: total daily visitors across all stores', ylabel='visitors')
    ax.legend(fontsize=12)
    ax.tick_params(axis='x', rotation=30)
    savefig(fig, 'prediction', '04_holdout_daily_total')

def fig_store_examples(va, p, alpha):

    va = va.assign(pred=p)
    big = va.groupby('air_store_id')['visitors'].agg(['mean', 'size'])
    big = big[big['size'] >= 35].sort_values('mean')
    ids = big.index[np.linspace(0, len(big) - 1, 6).astype(int)]
    fig, axes = plt.subplots(2, 3, figsize=(21, 10), sharex=True)
    n = 1 / alpha
    for a, sid in zip(axes.ravel(), ids):
        g = va[va['air_store_id'] == sid].sort_values('visit_date')
        lo = stats.nbinom.ppf(.1, n, n / (n + g['pred']))
        hi = stats.nbinom.ppf(.9, n, n / (n + g['pred']))
        a.fill_between(g['visit_date'], lo, hi, color='C0', alpha=.2, label='80% prediction interval')
        a.plot(g['visit_date'], g['visitors'], 'ko-', ms=4, label='actual')
        a.plot(g['visit_date'], g['pred'], 'C0-', lw=2, label='NB prediction')
        a.set_title('{}  ({})'.format(sid[-8:], g['genre'].iloc[0]), fontsize=14)
        a.tick_params(axis='x', rotation=40, labelsize=10)
    axes[0, 0].legend(fontsize=10)
    fig.suptitle('Six stores, small to large: holdout actual vs predicted with NB 80% intervals', y=1.01)
    savefig(fig, 'prediction', '05_store_examples')

def fig_by_horizon(va, pred_va):

    h = (va['visit_date'] - pd.Timestamp(VALID_START)).dt.days + 1
    fig, ax = plt.subplots(figsize=(15, 6.5))
    for k in pred_va:
        e = (np.log1p(pred_va[k]) - np.log1p(va['visitors'])) ** 2
        r = np.sqrt(e.groupby(h).mean())
        ax.plot(r.index, r.values, 'o-', ms=4, lw=2, label=k)
    ax.set(xlabel='days ahead of forecast origin', ylabel='RMSLE',
           title='Error by forecast horizon')
    ax.legend(fontsize=12)
    savefig(fig, 'prediction', '06_error_by_horizon')

def fig_by_segment(va, p):

    d = va.assign(e2=(np.log1p(p) - np.log1p(va['visitors'])) ** 2)
    fig, ax = plt.subplots(1, 3, figsize=(22, 7))
    g = np.sqrt(d.groupby('genre')['e2'].mean()).sort_values()
    ax[0].barh(g.index, g.values, color='C0')
    ax[0].set(title='RMSLE by genre', xlabel='RMSLE')
    g = np.sqrt(d.groupby('dow')['e2'].mean()).reindex(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
    ax[1].bar(g.index, g.values, color='C1')
    ax[1].set(title='RMSLE by day of week', ylabel='RMSLE')
    b = pd.qcut(d['store_mean_log'], 5, labels=['smallest', 'small', 'medium', 'large', 'largest'])
    g = np.sqrt(d.groupby(b, observed=True)['e2'].mean())
    ax[2].bar(g.index.astype(str), g.values, color='C2')
    ax[2].set(title='RMSLE by store size quintile', ylabel='RMSLE')
    fig.suptitle('Where is the model weakest? Small, low-volume stores are hardest (relative error)', y=1.02)
    savefig(fig, 'prediction', '07_error_by_segment')

def fig_coverage(va, p, alpha):

    n = 1 / alpha
    levels = [.5, .8, .9, .95]
    cov = []
    for L in levels:
        lo = stats.nbinom.ppf((1 - L) / 2, n, n / (n + p))
        hi = stats.nbinom.ppf(1 - (1 - L) / 2, n, n / (n + p))
        cov.append(np.mean((va['visitors'] >= lo) & (va['visitors'] <= hi)))
    fig, ax = plt.subplots(figsize=(11, 6.5))
    x = np.arange(len(levels))
    ax.bar(x - .2, np.array(levels) * 100, .4, color='C7', label='nominal')
    ax.bar(x + .2, np.array(cov) * 100, .4, color='C0', label='actual coverage (holdout)')
    ax.set_xticks(x, ['{}%'.format(int(L*100)) for L in levels])
    for i, c in enumerate(cov):
        ax.text(i + .2, c * 100 + 1, '{:.1%}'.format(c), ha='center', fontsize=12)
    ax.set(title='NB prediction-interval calibration', ylabel='% of holdout days inside interval')
    ax.legend()
    savefig(fig, 'prediction', '08_interval_calibration')

def final_forecast():

    fctx = get_final_context()
    m, tr, te = fctx['model'], fctx['train'], fctx['test']
    te = te.assign(visitors=m.predict(te))
    sub = te[['id', 'visitors']]
    sub.to_csv(OUTPUTS / 'submission.csv', index=False)
    print('  wrote outputs/submission.csv ({:,} rows)'.format(len(sub)))

    hist = tr[tr['visit_date'] >= '2017-01-01'].groupby('visit_date')['visitors'].sum()
    fc = te.groupby('visit_date')['visitors'].sum()
    var = te.assign(v=te['visitors'] + m.alpha * te['visitors'] ** 2).groupby('visit_date')['v'].sum()
    sd = np.sqrt(var)
    fig, ax = plt.subplots(figsize=(17, 7))
    ax.plot(hist.index, hist.values, 'k-', lw=1.5, label='observed')
    ax.plot(fc.index, fc.values, 'C3-', lw=2.5, label='forecast (NB mean)')
    ax.fill_between(fc.index, fc - 1.96 * sd, fc + 1.96 * sd, color='C3', alpha=.2,
                    label='95% interval (independence assumed)')
    ax.axvspan(pd.Timestamp('2017-04-29'), pd.Timestamp('2017-05-05'), color='gold', alpha=.25,
               label='Golden Week')
    ax.axvline(pd.Timestamp(TEST_START), color='gray', ls='--')
    ax.set(title='Final forecast: total visitors, 821 stores, 23 Apr – 31 May 2017', ylabel='visitors')
    ax.legend(loc='upper left', fontsize=12)
    savefig(fig, 'prediction', '09_final_forecast_total')

    # Distribution of store-level forecasts.
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.histplot(te['visitors'], bins=80, ax=ax, color='C3', stat='density', label='forecast (test)')
    sns.histplot(tr.loc[tr['visit_date'] >= '2017-01-01', 'visitors'].clip(upper=te['visitors'].max()),
                 bins=80, ax=ax, color='C7', stat='density', alpha=.4, label='observed 2017')
    ax.set(xlabel='visitors per store-day', title='Forecast vs recent observed distribution')
    ax.legend()
    savefig(fig, 'prediction', '10_forecast_distribution')

def main():

    print('== Prediction ==')
    ctx = get_context()
    pred_tr, pred_va = collect_predictions(ctx)
    df = metrics_table(ctx, pred_tr, pred_va)
    va, p, alpha = ctx['valid'], pred_va['NegBin GLM'], ctx['final'].alpha
    fig_metrics(df)
    fig_metric_table(df)
    fig_actual_vs_pred(va, p)
    fig_daily_total(va, pred_va)
    fig_store_examples(va, p, alpha)
    fig_by_horizon(va, pred_va)
    fig_by_segment(va, p)
    fig_coverage(va, p, alpha)
    final_forecast()

if __name__ == '__main__':
    main()
