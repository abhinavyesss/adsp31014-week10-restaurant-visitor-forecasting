'''
Model diagnostics -> figures/04_diagnostics  (Model Limitations slides).
'''

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns

from config import OUTPUTS, savefig, SEED
from models import get_context

DOW_ORDER = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

def residual_frame(ctx):

    m, tr = ctx['final'], ctx['train']
    r = m.res

    return tr.assign(mu=r.fittedvalues.to_numpy(),
                     pearson=r.resid_pearson.to_numpy(),
                     deviance=r.resid_deviance.to_numpy())

def fig_resid_vs_fitted(d):

    fig, ax = plt.subplots(1, 2, figsize=(18, 7))
    for a, col in zip(ax, ['pearson', 'deviance']):
        a.hexbin(np.log(d['mu']), d[col].clip(-6, 10), gridsize=70, cmap='viridis',
                 bins='log', mincnt=1)
        b = pd.cut(np.log(d['mu']), 30)
        g = d.groupby(b, observed=True)[col].mean()
        a.plot([i.mid for i in g.index], g.values, 'r-', lw=3, label='binned mean')
        a.axhline(0, color='w', ls='--')
        a.set(xlabel='log(fitted mean)', ylabel='{} residual'.format(col),
              title='{} residuals vs fitted'.format(col.title()))
        a.legend()
    fig.suptitle('Residuals centred near 0; long upper tail = unusually busy days', y=1.02)
    savefig(fig, 'diagnostics', '01_residuals_vs_fitted')

def fig_qq(d):

    s = d['deviance'].sample(20_000, random_state=SEED)
    fig, ax = plt.subplots(1, 2, figsize=(17, 7))
    stats.probplot(s, dist='norm', plot=ax[0])
    ax[0].get_lines()[0].set(markersize=3, alpha=.4)
    ax[0].set_title('Normal Q-Q of deviance residuals')
    sns.histplot(d['deviance'].clip(-6, 6), bins=100, stat='density', ax=ax[1])
    x = np.linspace(-6, 6, 300)
    ax[1].plot(x, stats.norm.pdf(x, d['deviance'].mean(), d['deviance'].std()), 'r', lw=2,
               label='normal reference')
    ax[1].set(title='Deviance residual distribution', xlabel='deviance residual')
    ax[1].legend()
    fig.suptitle('Upper tail heavier than normal – unusually busy days (events, parties)', y=1.02)
    savefig(fig, 'diagnostics', '02_qq_and_histogram')

def fig_mean_variance_fit(ctx, d):

    alpha = ctx['final'].alpha
    d = d.assign(e2=(d['visitors'] - d['mu']) ** 2)
    b = pd.qcut(d['mu'], 40, duplicates='drop')
    g = d.groupby(b, observed=True).agg(mu=('mu', 'mean'), var=('e2', 'mean'))
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.scatter(g['mu'], g['var'], s=60, label='observed (binned by fitted μ)', zorder=3)
    x = np.linspace(g['mu'].min(), g['mu'].max(), 200)
    ax.plot(x, x, 'k--', lw=2, label='Poisson: Var = μ')
    ax.plot(x, x + alpha * x ** 2, 'r-', lw=2.5, label='NegBin: Var = μ + {:.3f}μ²'.format(alpha))
    ax.set(xscale='log', yscale='log', xlabel='fitted mean μ', ylabel='residual variance',
           title='Mean–variance: NB2 is far closer than Poisson;\nsmall stores still over-dispersed → GAMLSS extension')
    ax.legend()
    savefig(fig, 'diagnostics', '03_mean_variance_check')

def fig_rootogram(ctx):

    '''
    Observed vs expected count frequencies (Poisson vs NB).
    '''

    tr = ctx['train']
    y = tr['visitors'].to_numpy()
    ks = np.arange(1, 81)
    obs = np.array([(y == k).sum() for k in ks])
    exp = {}
    for name in ['Poisson GLM', 'NegBin GLM']:
        m = ctx['models'][name]
        mu = m.res.fittedvalues.to_numpy()
        if name == 'Poisson GLM':
            pmf = lambda k: stats.poisson.pmf(k, mu)
        else:
            n = 1 / m.alpha
            p = n / (n + mu)
            pmf = lambda k, n=n, p=p: stats.nbinom.pmf(k, n, p)
        exp[name] = np.array([pmf(k).sum() for k in ks])
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.bar(ks, np.sqrt(obs), color='lightgray', label='observed')
    ax.plot(ks, np.sqrt(exp['Poisson GLM']), 'o-', color='C1', ms=4, label='Poisson expected')
    ax.plot(ks, np.sqrt(exp['NegBin GLM']), 'o-', color='C0', ms=4, label='NegBin expected')
    ax.set(xlabel='visitors', ylabel='√ frequency',
           title='Rootogram: NB tracks the low and high counts better than Poisson')
    ax.legend()
    savefig(fig, 'diagnostics', '04_rootogram')

def fig_influence(ctx):

    '''
    Cook's distance + leverage on a random subsample (full n is too large to plot).
    '''

    import statsmodels.formula.api as smf
    import statsmodels.api as sm
    tr = ctx['train'].sample(30_000, random_state=SEED)
    m = smf.glm('visitors ~ {}'.format(ctx['formula']), tr,
                family=sm.families.NegativeBinomial(alpha=ctx['final'].alpha)).fit()
    inf = m.get_influence()
    cook = inf.cooks_distance[0]
    lev = inf.hat_matrix_diag
    thr = 4 / len(tr)
    fig, ax = plt.subplots(1, 2, figsize=(18, 7))
    ax[0].scatter(np.arange(len(cook)), cook, s=4, alpha=.5)
    ax[0].axhline(thr, color='r', ls='--', label='4/n = {:.1e}'.format(thr))
    ax[0].set(title='Cook\'s distance (30k random store-days)', xlabel='observation', ylabel='Cook\'s D')
    ax[0].legend()
    sc = ax[1].scatter(lev, inf.resid_studentized, c=np.log10(cook + 1e-12), s=5, cmap='magma_r')
    plt.colorbar(sc, ax=ax[1], label='log10 Cook\'s D')
    ax[1].set(xlabel='leverage', ylabel='studentized residual', title='Influence plot')
    share = (cook > thr).mean()
    n_big = int((cook > .5).sum())
    fig.suptitle('{:.1%} of points exceed 4/n; {} extreme day(s) with Cook\'s D > 0.5 '
                 '(max {:.2f}) – see outputs/table_top_influential_points.csv'.format(share, n_big, cook.max()), y=1.02)
    savefig(fig, 'diagnostics', '05_cooks_distance_influence')
    top = tr.assign(cook=cook).nlargest(15, 'cook')[
        ['air_store_id', 'visit_date', 'visitors', 'store_mean_log', 'res_visitors', 'cook']]
    top.to_csv(OUTPUTS / 'table_top_influential_points.csv', index=False)

def fig_residual_acf(d):

    '''
    Average autocorrelation of residuals within store (independence assumption).
    '''

    lags = range(1, 15)
    acf = {L: [] for L in lags}
    for _, g in d.sort_values('visit_date').groupby('air_store_id'):
        r = g['pearson'].to_numpy()
        if len(r) < 60:
            continue
        for L in lags:
            acf[L].append(np.corrcoef(r[:-L], r[L:])[0, 1])
    mean = [np.nanmean(acf[L]) for L in lags]
    q1 = [np.nanpercentile(acf[L], 25) for L in lags]
    q3 = [np.nanpercentile(acf[L], 75) for L in lags]
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.bar(lags, mean, color='C0', label='mean across stores')
    ax.vlines(lags, q1, q3, color='k', lw=2, label='IQR across stores')
    ax.axhline(0, color='k')
    ax.set(xlabel='lag (observed days)', ylabel='autocorrelation',
           title='Residuals are positively autocorrelated within a store → SEs too small')
    ax.legend()
    savefig(fig, 'diagnostics', '06_residual_autocorrelation')

def fig_residual_groups(d):

    fig, ax = plt.subplots(1, 3, figsize=(21, 6.5))
    sns.boxplot(data=d, x='dow', y='pearson', order=DOW_ORDER, showfliers=False, ax=ax[0])
    ax[0].set(title='by day of week', xlabel='', ylabel='Pearson residual')
    d = d.assign(month=d['visit_date'].dt.to_period('M').astype(str))
    sns.boxplot(data=d, x='month', y='pearson', showfliers=False, ax=ax[1], color='C1')
    ax[1].tick_params(axis='x', rotation=90, labelsize=10)
    ax[1].set(title='by month', xlabel='', ylabel='')
    sns.boxplot(data=d, x='genre', y='pearson', showfliers=False, ax=ax[2], color='C2')
    ax[2].tick_params(axis='x', rotation=90, labelsize=10)
    ax[2].set(title='by genre (not in model)', xlabel='', ylabel='')
    for a in ax:
        a.axhline(0, color='r', ls='--')
    fig.suptitle('Residuals by weekday, month and genre (genre is not in the final model)', y=1.02)
    savefig(fig, 'diagnostics', '07_residuals_by_group')

def fig_residual_vs_predictors(d):

    cols = ['store_mean_log', 'store_dow_dev', 'log_res', 'precipitation', 'avg_temperature', 'trend']
    fig, axes = plt.subplots(2, 3, figsize=(20, 11))
    for a, c in zip(axes.ravel(), cols):
        b = pd.qcut(d[c].rank(method='first'), 25)
        g = d.groupby(b, observed=True).agg(x=(c, 'mean'), r=('pearson', 'mean'),
                                            se=('pearson', lambda s: s.std() / np.sqrt(len(s))))
        a.errorbar(g['x'], g['r'], yerr=1.96 * g['se'], fmt='o-')
        a.axhline(0, color='r', ls='--')
        a.set(title=c, ylabel='mean Pearson residual')
    fig.suptitle('Binned residuals vs each predictor – checks the log-linear functional form\n'
                 '(curvature in log_res and trend → candidates for splines / GAM terms)', y=1.03)
    savefig(fig, 'diagnostics', '08_residuals_vs_predictors')

def main():

    print('== Diagnostics ==')
    ctx = get_context()
    d = residual_frame(ctx)
    fig_resid_vs_fitted(d)
    fig_qq(d)
    fig_mean_variance_fit(ctx, d)
    fig_rootogram(ctx)
    fig_influence(ctx)
    fig_residual_acf(d)
    fig_residual_groups(d)
    fig_residual_vs_predictors(d)

if __name__ == '__main__':
    main()
