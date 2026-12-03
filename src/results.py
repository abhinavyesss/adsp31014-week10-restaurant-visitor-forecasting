'''
Final model results -> figures/03_results  (Results & Interpretation slides).
'''

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUTPUTS, savefig
from models import get_context

LABELS = {
    'Intercept': 'Intercept',
    'weekday_holiday': 'Holiday on a weekday',
    'holiday_eve': 'Eve of a public holiday',
    'golden_week': 'Golden Week',
    'trend': 'Time trend (per year)',
    'store_mean_log': 'Store mean log(1+visitors) (+1)',
    'store_dow_dev': 'Store weekday deviation (+1)',
    'log_res': 'log(1 + reserved visitors) (+1)',
    'precipitation': 'Precipitation (per 10 mm)',
    'avg_temperature': 'Avg temperature (per 5 °C)',
}
SCALE = {'precipitation': 10, 'avg_temperature': 5}   # Report per meaningful unit.

def label(term: str) -> str:

    if term.startswith('C(dow'):

        return term.split('[T.')[1].rstrip(']') + ' vs Mon'

    return LABELS.get(term, term)

def coef_table(model) -> pd.DataFrame:

    r = model.res
    ci = r.conf_int()
    t = pd.DataFrame({'coef': r.params, 'se': r.bse, 'z': r.tvalues, 'p': r.pvalues,
                      'lo': ci[0], 'hi': ci[1]})
    s = pd.Series({k: SCALE.get(k, 1) for k in t.index})
    for c in ['coef', 'lo', 'hi']:
        t[c + '_scaled'] = t[c] * s
    t['rate_ratio'] = np.exp(t['coef_scaled'])
    t['pct_change'] = (t['rate_ratio'] - 1) * 100
    t['pct_lo'] = (np.exp(t['lo_scaled']) - 1) * 100
    t['pct_hi'] = (np.exp(t['hi_scaled']) - 1) * 100
    t['label'] = [label(i) for i in t.index]

    return t

def fig_forest(t):

    d = t.drop(index='Intercept').sort_values('pct_change')
    # The store_mean_log term is elasticity-like (~+170%) – plot it separately.
    big = d.index.isin(['store_mean_log', 'store_dow_dev'])
    fig, ax = plt.subplots(1, 2, figsize=(22, 8.5), gridspec_kw={'width_ratios': [2.4, 1], 'wspace': .75})
    for a, dd, col in [(ax[0], d[~big], 'C0'), (ax[1], d[big], 'C2')]:
        y = np.arange(len(dd))
        a.errorbar(dd['pct_change'], y, xerr=[dd['pct_change'] - dd['pct_lo'], dd['pct_hi'] - dd['pct_change']],
                   fmt='o', color=col, ecolor='gray', capsize=4, ms=9)
        a.axvline(0, color='k', lw=1)
        a.set_yticks(y, dd['label'])
        a.set_xlabel('% change in expected visitors (95% CI)')
    ax[0].set_title('Calendar, reservation & weather effects')
    ax[1].set_title('Store-level effects')
    fig.suptitle('Negative Binomial GLM: multiplicative effects exp(β) − 1', y=1.02)
    savefig(fig, 'results', '01_coefficient_forest_plot')

def fig_dow(t):

    dows = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    vals = [0.0] + [t.loc['C(dow, Treatment(\'Mon\'))[T.{}]'.format(d), 'pct_change'] for d in dows[1:]]
    lo = [0.0] + [t.loc['C(dow, Treatment(\'Mon\'))[T.{}]'.format(d), 'pct_lo'] for d in dows[1:]]
    hi = [0.0] + [t.loc['C(dow, Treatment(\'Mon\'))[T.{}]'.format(d), 'pct_hi'] for d in dows[1:]]
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.bar(dows, vals, yerr=[np.subtract(vals, lo), np.subtract(hi, vals)], capsize=5,
           color=['C7'] + ['C0'] * 4 + ['C1'] * 2)
    for i, v in enumerate(vals):
        ax.text(i, v + (1 if v >= 0 else -3), '{:+.1f}%'.format(v), ha='center', fontsize=13)
    ax.axhline(0, color='k', lw=1)
    ax.set(title='Day-of-week effect (vs Monday), holding store & other factors fixed',
           ylabel='% change in expected visitors')
    savefig(fig, 'results', '02_day_of_week_effects')

def fig_coef_table(t):

    d = t.copy()
    d = d.assign(**{'β': d['coef'].map('{:.4f}'.format), 'SE': d['se'].map('{:.4f}'.format),
                    'z': d['z'].map('{:.1f}'.format),
                    'p': d['p'].map(lambda v: '<0.001' if v < .001 else '{:.3f}'.format(v)),
                    '% effect': d['pct_change'].map('{:+.1f}%'.format)})
    d.loc['Intercept', '% effect'] = '—'
    fig, ax = plt.subplots(figsize=(15, 0.48 * len(d) + 1.5))
    ax.axis('off')
    tb = ax.table(cellText=d[['label', 'β', 'SE', 'z', 'p', '% effect']].values,
                  colLabels=['Term', 'β', 'SE', 'z', 'p-value', '% effect (scaled unit)'],
                  loc='center', cellLoc='center', colWidths=[.36, .12, .12, .1, .1, .2])
    tb.auto_set_font_size(False)
    tb.set_fontsize(12)
    tb.scale(1, 1.6)
    ax.set_title('Final model coefficients – Negative Binomial GLM (log link)')
    savefig(fig, 'results', '03_coefficient_table')

def fig_model_fit(ctx):

    rows = []
    for name, m in ctx['models'].items():
        r = m.res
        if m.kind == 'ols':
            rows.append({'model': name, 'AIC': np.nan, 'fit': r.rsquared_adj, 'fit_name': 'adj. R²'})
        else:
            dev_expl = 1 - r.deviance / r.null_deviance
            rows.append({'model': name, 'AIC': r.aic, 'fit': dev_expl, 'fit_name': 'deviance explained'})
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUTS / 'table_model_fit.csv', index=False)
    glm = df.dropna(subset=['AIC'])
    fig, ax = plt.subplots(1, 2, figsize=(17, 6))
    ax[0].bar(glm['model'], glm['AIC'] / 1e6, color=['C1', 'C0'])
    for i, v in enumerate(glm['AIC']):
        ax[0].text(i, v / 1e6, '{:,.0f}'.format(v), ha='center', va='bottom', fontsize=13)
    ax[0].set(title='AIC (millions) – NegBin far better than Poisson', ylabel='AIC / 1e6')
    ax[1].bar(df['model'], df['fit'], color=['C2', 'C1', 'C0'])
    for i, (v, n) in enumerate(zip(df['fit'], df['fit_name'])):
        ax[1].text(i, v, '{:.3f}\n{}'.format(v, n), ha='center', va='bottom', fontsize=12)
    ax[1].set(title='In-sample fit (metric differs by family – not directly comparable)', ylim=(0, 1))
    savefig(fig, 'results', '04_model_fit_comparison')

def fig_dispersion(ctx):

    pois, nb = ctx['models']['Poisson GLM'].res, ctx['models']['NegBin GLM']
    fig, ax = plt.subplots(figsize=(11, 6))
    phi_p = pois.pearson_chi2 / pois.df_resid
    phi_nb = nb.res.pearson_chi2 / nb.res.df_resid
    ax.bar(['Poisson', 'Negative Binomial'], [phi_p, phi_nb], color=['C1', 'C0'])
    ax.axhline(1, ls='--', color='k', label='ideal = 1')
    for i, v in enumerate([phi_p, phi_nb]):
        ax.text(i, v, '{:.2f}'.format(v), ha='center', va='bottom', fontsize=15)
    ax.set(title='Dispersion (Pearson χ² / df).  NB α = {:.3f}'.format(nb.alpha), ylabel='dispersion')
    ax.legend()
    savefig(fig, 'results', '05_dispersion_poisson_vs_nb')

def main():

    print('== Results ==')
    ctx = get_context()
    final = ctx['final']
    with open(OUTPUTS / 'final_model_summary.txt', 'w', encoding='utf-8') as fh:
        fh.write('NB2 dispersion alpha = {:.5f}\n\n'.format(final.alpha))
        fh.write(str(final.res.summary()))
    t = coef_table(final)
    t.to_csv(OUTPUTS / 'table_final_coefficients.csv')
    print(t[['label', 'coef', 'p', 'pct_change']].round(4))
    fig_forest(t)
    fig_dow(t)
    fig_coef_table(t)
    fig_model_fit(ctx)
    fig_dispersion(ctx)

if __name__ == '__main__':
    main()
