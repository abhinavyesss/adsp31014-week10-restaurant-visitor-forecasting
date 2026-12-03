'''
Model formulas, fitting helpers and metrics.

Three model families are compared (all within the course scope):
    1. OLS on log1p(visitors)            – linear regression
    2. Poisson GLM, log link             – count model, assumes Var = mu
    3. Negative Binomial (NB2) GLM, log  – count model, Var = mu + alpha * mu^2   <- final

``get_context()`` builds the data and fits every model once per process, so
all downstream scripts share identical results.
'''

from functools import lru_cache

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from config import TEST_START, VALID_START
from data_prep import build_dataset

REF_GENRE = 'Izakaya'   # Most common genre = reference level.

# Feature blocks (added cumulatively during variable selection).
BLOCKS = {
    '1 Calendar': 'C(dow, Treatment(\'Mon\')) + weekday_holiday + holiday_eve + golden_week + trend',
    '2 Store level': 'store_mean_log',
    '3 Store weekly pattern': 'store_dow_dev',
    '4 Genre & prefecture': 'C(genre, Treatment(\'{}\')) + C(prefecture, Treatment(\'Tōkyō-to\'))'.format(REF_GENRE),
    '5 Genre x day-off': 'GENRE_OFF',          # Expanded at runtime (see interaction_terms).
    # The has_res variable was also tried: VIF ≈ 7.6 with log_res, a counter-intuitive negative
    # sign, and slightly worse holdout RMSLE -> excluded.
    '6 Reservations': 'log_res',
    '7 Weather': 'precipitation + avg_temperature',
}

def _slug(s: str) -> str:

    return ''.join(ch if ch.isalnum() else '_' for ch in s).strip('_').lower()

def add_interactions(df: pd.DataFrame, genres) -> pd.DataFrame:

    '''
    Genre-specific day-off effects (relative to the reference genre).

    Built by hand instead of with patsy so the design matrix stays full rank
    (day_off is already a linear combination of weekend dummies + holidays).
    '''

    df = df.copy()
    for g in genres:
        if g == REF_GENRE:
            continue
        df['off_{}'.format(_slug(g))] = df['day_off'] * (df['genre'] == g)

    return df

def interaction_terms(genres) -> str:

    return ' + '.join('off_{}'.format(_slug(g)) for g in genres if g != REF_GENRE)

def rhs(blocks, genres) -> str:

    parts = []
    for b in blocks:
        term = BLOCKS[b]
        parts.append(interaction_terms(genres) if term == 'GENRE_OFF' else term)

    return ' + '.join(parts)

FULL = list(BLOCKS)          # Every candidate block (tested in selection.py).

# Final specification. Genre/prefecture main effects and genre x day-off terms
# are statistically significant (n = 224k makes almost anything significant)
# but do not improve holdout RMSLE once store-level effects are in the model,
# so they are dropped for parsimony. See figures/02_variable_selection.
FINAL_BLOCKS = ['1 Calendar', '2 Store level', '3 Store weekly pattern',
                '6 Reservations', '7 Weather']

# Metrics.
def rmsle(y, p) -> float:

    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, None)

    return float(np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2)))

def mae(y, p) -> float:

    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))

def metrics(y, p) -> dict:

    return {'RMSLE': rmsle(y, p), 'MAE': mae(y, p),
            'Bias (mean pred - actual)': float(np.mean(p) - np.mean(y))}

# Fitting.
class Fitted:

    '''
    Thin wrapper so every model predicts on the visitor (count) scale.
    '''

    def __init__(self, name, res, kind, alpha=None):

        self.name, self.res, self.kind, self.alpha = name, res, kind, alpha

    def predict(self, df) -> np.ndarray:

        p = np.asarray(self.res.predict(df))

        return np.expm1(p) if self.kind == 'ols' else p

    def fitted(self) -> np.ndarray:

        p = np.asarray(self.res.fittedvalues)

        return np.expm1(p) if self.kind == 'ols' else p

def estimate_nb_alpha(train, formula_rhs) -> tuple[float, object]:

    '''
    Cameron–Trivedi auxiliary regression for NB2 dispersion.

    Fit Poisson, then regress ((y - mu)^2 - y) / mu on mu without intercept;
    the slope estimates alpha in Var(y) = mu + alpha * mu^2.
    '''

    pois = smf.glm('visitors ~ {}'.format(formula_rhs), train, family=sm.families.Poisson()).fit()
    mu, y = pois.fittedvalues, train['visitors']
    aux = sm.OLS(((y - mu) ** 2 - y) / mu, mu).fit()

    return float(aux.params.iloc[0]), pois

def fit_all(train, formula_rhs) -> dict:

    ols = smf.ols('y_log ~ {}'.format(formula_rhs), train).fit()
    alpha, pois = estimate_nb_alpha(train, formula_rhs)
    nb = smf.glm('visitors ~ {}'.format(formula_rhs), train,
                 family=sm.families.NegativeBinomial(alpha=alpha)).fit()

    return {
        'OLS log(1+y)': Fitted('OLS log(1+y)', ols, 'ols'),
        'Poisson GLM': Fitted('Poisson GLM', pois, 'glm'),
        'NegBin GLM': Fitted('NegBin GLM', nb, 'glm', alpha),
    }

def fit_nb(train, formula_rhs, alpha=None) -> Fitted:

    if alpha is None:
        alpha, _ = estimate_nb_alpha(train, formula_rhs)
    res = smf.glm('visitors ~ {}'.format(formula_rhs), train,
                  family=sm.families.NegativeBinomial(alpha=alpha)).fit()

    return Fitted('NegBin GLM', res, 'glm', alpha)

def baseline_predict(train, target) -> np.ndarray:

    '''
    Naive benchmark: store x day-of-week median (fallback: store median).
    '''

    sd = train.groupby(['air_store_id', 'dow'])['visitors'].median().rename('b1')
    s = train.groupby('air_store_id')['visitors'].median().rename('b2')
    t = target.join(sd, on=['air_store_id', 'dow']).join(s, on='air_store_id')

    return t['b1'].fillna(t['b2']).fillna(train['visitors'].median()).to_numpy()

FINAL_MODEL = 'NegBin GLM'

# Shared context.
def _prepare(df, genres):

    df = add_interactions(df, genres)
    if 'visitors' in df:
        df['y_log'] = np.log1p(df['visitors'])

    return df

@lru_cache(maxsize=None)
def get_context() -> dict:

    '''
    Holdout split + all fitted models (cached for the whole run).
    '''

    print('Fitting holdout models ...')
    train, valid = build_dataset(VALID_START, 'valid')
    genres = sorted(train['genre'].unique())
    train, valid = _prepare(train, genres), _prepare(valid, genres)
    f = rhs(FINAL_BLOCKS, genres)
    models = fit_all(train, f)

    return {'train': train, 'valid': valid, 'genres': genres,
            'formula': f, 'models': models, 'final': models[FINAL_MODEL]}

@lru_cache(maxsize=None)
def get_final_context() -> dict:

    '''
    Refit the final model on all data up to 2017-04-22 for the submission.
    '''

    print('Refitting final model on full history ...')
    train, test = build_dataset(TEST_START, 'test')
    genres = sorted(train['genre'].unique())
    train, test = _prepare(train, genres), _prepare(test, genres)
    f = rhs(FINAL_BLOCKS, genres)
    model = fit_nb(train, f)

    return {'train': train, 'test': test, 'formula': f, 'model': model}
