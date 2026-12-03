'''
Variable selection -> figures/02_variable_selection.

1. Forward block build-up: add one feature block at a time (AIC, BIC, holdout RMSLE)
2. Drop-one-block from the full model (how much each block is worth)
3. Likelihood-ratio tests for each added block
4. Multicollinearity check (VIF)
'''

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

from config import OUTPUTS, savefig
from models import BLOCKS, fit_nb, FULL, get_context, rhs, rmsle

def forward_blocks(ctx):

    tr, va, genres = ctx['train'], ctx['valid'], ctx['genres']
    rows = []
    for k in range(1, len(FULL) + 1):
        blocks = FULL[:k]
        f = rhs(blocks, genres)
        nb = fit_nb(tr, f)
        ols = smf.ols('y_log ~ {}'.format(f), tr).fit()
        rows.append({
            'step': blocks[-1], 'n_params': int(nb.res.df_model + 1),
            'NB AIC': nb.res.aic, 'NB BIC': nb.res.bic_llf, 'NB loglik': nb.res.llf,
            'NB train RMSLE': rmsle(tr['visitors'], nb.fitted()),
            'NB holdout RMSLE': rmsle(va['visitors'], nb.predict(va)),
            'OLS holdout RMSLE': rmsle(va['visitors'], np.expm1(ols.predict(va))),
            'OLS adj R2': ols.rsquared_adj,
        })
        print('  + {:<24} holdout RMSLE NB={:.4f}'.format(blocks[-1], rows[-1]['NB holdout RMSLE']))
    df = pd.DataFrame(rows)
    # Likelihood-ratio test of each block vs the previous model.
    df['LR stat'] = 2 * df['NB loglik'].diff()
    df['LR df'] = df['n_params'].diff()
    df['LR p-value'] = stats.chi2.sf(df['LR stat'], df['LR df'])
    df.to_csv(OUTPUTS / 'table_forward_selection.csv', index=False)

    return df

def drop_one(ctx):

    tr, va, genres = ctx['train'], ctx['valid'], ctx['genres']
    full = fit_nb(tr, rhs(FULL, genres))      # Model with every candidate block.
    base_rmsle = rmsle(va['visitors'], full.predict(va))
    rows = []
    for b in FULL:
        f = rhs([x for x in FULL if x != b], genres)
        m = fit_nb(tr, f, alpha=full.alpha)
        rows.append({'block dropped': b,
                     'ΔAIC': m.res.aic - full.res.aic,
                     'ΔRMSLE holdout': rmsle(va['visitors'], m.predict(va)) - base_rmsle})
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUTS / 'table_drop_one_block.csv', index=False)

    return df

def fig_forward(df):

    fig, ax1 = plt.subplots(figsize=(15, 7))
    x = np.arange(len(df))
    ax1.plot(x, df['NB holdout RMSLE'], 'o-', lw=3, label='NegBin – holdout')
    ax1.plot(x, df['NB train RMSLE'], 's--', lw=2, label='NegBin – train')
    ax1.plot(x, df['OLS holdout RMSLE'], '^-', lw=2, label='OLS log – holdout')
    ax1.set_xticks(x, ['+ ' + s.split(' ', 1)[1] for s in df['step']], rotation=25, ha='right')
    ax1.set(ylabel='RMSLE (lower is better)',
            title='Forward block selection: each block\'s contribution to accuracy')
    ax1.legend(loc='upper right')
    for xi, v in zip(x, df['NB holdout RMSLE']):
        ax1.annotate('{:.3f}'.format(v), (xi, v), textcoords='offset points', xytext=(0, 10),
                     ha='center', fontsize=11)
    savefig(fig, 'selection', '01_forward_selection_rmsle')

    fig, ax = plt.subplots(figsize=(15, 6.5))
    d = df.iloc[1:]
    gain = (-df['NB AIC'].diff()).iloc[1:]
    ax.bar(range(len(d)), gain, color=['C2' if g > 0 else 'C3' for g in gain])
    for i, (g, p) in enumerate(zip(gain, d['LR p-value'])):
        ax.text(i, max(g, 1) * 1.15, 'p<0.001' if p < .001 else 'p={:.3f}'.format(p), ha='center', fontsize=11)
    ax.set_xticks(range(len(d)), ['+ ' + s.split(' ', 1)[1] for s in d['step']], rotation=25, ha='right')
    ax.set(yscale='symlog', ylabel='AIC reduction (symlog)',
           title='AIC improvement from each added block (with LR-test p-values)')
    savefig(fig, 'selection', '02_forward_selection_aic')

def fig_drop_one(df):

    fig, ax = plt.subplots(1, 2, figsize=(18, 6.5), sharey=True)
    names = [s.split(' ', 1)[1] for s in df['block dropped']]
    ax[0].barh(names, df['ΔAIC'], color='C3')
    ax[0].set(xscale='symlog', title='AIC increase when block removed', xlabel='ΔAIC (symlog)')
    ax[1].barh(names, df['ΔRMSLE holdout'] * 1000, color='C0')
    ax[1].axvline(0, color='k')
    ax[1].set(title='Holdout RMSLE change when removed', xlabel='ΔRMSLE × 1000 (positive = worse)')
    fig.suptitle('Drop-one-block test from the full Negative Binomial model\n'
                 'Genre/prefecture blocks: lower AIC but no holdout gain → excluded from final model',
                 y=1.06)
    savefig(fig, 'selection', '03_drop_one_block')

def fig_vif(ctx):

    num = ['store_mean_log', 'store_dow_dev', 'weekday_holiday', 'holiday_eve',
           'golden_week', 'trend', 'log_res', 'precipitation',
           'avg_temperature', 'is_weekend']
    X = ctx['train'][num].astype(float).sample(50_000, random_state=0)
    X = X.assign(const=1.0)
    vif = pd.Series([variance_inflation_factor(X.values, i) for i in range(len(num))],
                    index=num).sort_values()
    vif.to_csv(OUTPUTS / 'table_vif.csv')
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = ['C3' if v > 5 else 'C0' for v in vif]
    ax.barh(vif.index, vif.values, color=colors)
    ax.axvline(5, ls='--', color='k', label='VIF = 5 rule of thumb')
    ax.set(title='Variance inflation factors (numeric predictors)', xlabel='VIF')
    ax.legend()
    savefig(fig, 'selection', '04_vif')

def fig_lr_table(df):

    t = df[['step', 'n_params', 'NB AIC', 'LR stat', 'LR df', 'LR p-value', 'NB holdout RMSLE']].copy()
    t['step'] = t['step'].str.split(' ', n=1).str[1]
    t['NB AIC'] = t['NB AIC'].map('{:,.0f}'.format)
    t['LR stat'] = t['LR stat'].map(lambda v: '' if np.isnan(v) else '{:,.0f}'.format(v))
    t['LR df'] = t['LR df'].map(lambda v: '' if np.isnan(v) else '{:.0f}'.format(v))
    t['LR p-value'] = t['LR p-value'].map(lambda v: '' if np.isnan(v) else ('<0.001' if v < .001 else '{:.3f}'.format(v)))
    t['NB holdout RMSLE'] = t['NB holdout RMSLE'].map('{:.4f}'.format)
    fig, ax = plt.subplots(figsize=(15, 4.5))
    ax.axis('off')
    tb = ax.table(cellText=t.values, colLabels=['Block added', '# params', 'AIC', 'LR χ²', 'df',
                                                'p-value', 'Holdout RMSLE'],
                  loc='center', cellLoc='center')
    tb.auto_set_font_size(False)
    tb.set_fontsize(13)
    tb.scale(1, 2)
    ax.set_title('Nested likelihood-ratio tests (Negative Binomial)')
    savefig(fig, 'selection', '05_lr_test_table')

def fig_final_vs_full(ctx):

    tr, va, genres = ctx['train'], ctx['valid'], ctx['genres']
    full, final = fit_nb(tr, rhs(FULL, genres)), ctx['final']
    rows = pd.DataFrame({
        'model': ['All 7 blocks', 'Final (5 blocks)'],
        'parameters': [full.res.df_model + 1, final.res.df_model + 1],
        'BIC': [full.res.bic_llf, final.res.bic_llf],
        'holdout RMSLE': [rmsle(va['visitors'], full.predict(va)),
                          rmsle(va['visitors'], final.predict(va))],
    })
    rows.to_csv(OUTPUTS / 'table_final_vs_full.csv', index=False)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
    for a, col, fmt in zip(ax, ['parameters', 'BIC', 'holdout RMSLE'], ['{:.0f}', '{:,.0f}', '{:.4f}']):
        a.bar(rows['model'], rows[col], color=['C7', 'C0'])
        lo, hi = rows[col].min(), rows[col].max()
        if col != 'parameters':
            a.set_ylim(lo - (hi - lo) * 3 - 1e-4, hi + (hi - lo) * 1.5 + 1e-4)
        for i, v in enumerate(rows[col]):
            a.text(i, v, fmt.format(v), ha='center', va='bottom', fontsize=13)
        a.set_title(col)
        a.tick_params(axis='x', labelsize=13)
    n_less = int(rows['parameters'].iloc[0] - rows['parameters'].iloc[1])
    fig.suptitle('Final model: {} fewer parameters, practically identical holdout accuracy'.format(n_less), y=1.03)
    savefig(fig, 'selection', '06_final_vs_full_model')

def main():

    print('== Variable selection ==')
    ctx = get_context()
    fig_final_vs_full(ctx)
    fwd = forward_blocks(ctx)
    fig_forward(fwd)
    fig_lr_table(fwd)
    fig_drop_one(drop_one(ctx))
    fig_vif(ctx)

if __name__ == '__main__':
    main()
