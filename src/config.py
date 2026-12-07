'''
Project-wide settings: paths, dates, plot style.
'''

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
WEATHER = DATA / 'weather_data'
WEATHER_DAILY = WEATHER / '1-1-16_5-31-17_Weather'
OUTPUTS = ROOT / 'outputs'
FIGURES = ROOT / 'figures'

FIG_DIRS = {
    'eda': FIGURES / '01_eda',
    'selection': FIGURES / '02_variable_selection',
    'results': FIGURES / '03_results',
    'diagnostics': FIGURES / '04_diagnostics',
    'prediction': FIGURES / '05_prediction',
    'sensitivity': FIGURES / '06_sensitivity',
}
for p in [OUTPUTS, *FIG_DIRS.values()]:
    p.mkdir(parents=True, exist_ok=True)

# Relevant dates.
TRAIN_START = '2016-01-01'
TRAIN_END = '2017-04-22' # Last date with observed visitors.
TEST_START = '2017-04-23' # Start of the forecast window.
TEST_END = '2017-05-31'
HORIZON_DAYS = 39 # Length of the test window.
VALID_START = '2017-03-15' # 39-day holdout that mimics the test window.
VALID_END = TRAIN_END

# Golden Week (Japanese holiday cluster) – both years.
GOLDEN_WEEK = [('2016-04-29', '2016-05-05'), ('2017-04-29', '2017-05-05')]

SEED = 42
WEATHER_COVERAGE_MIN = 0.95 # Station must have >=95% non-missing for a feature.

# Plotting parameters.
sns.set_theme(style='whitegrid', context='talk', palette='deep')
plt.rcParams.update({
    'figure.figsize': (12, 6.5),
    'figure.dpi': 110,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
    'axes.titleweight': 'bold',
    'axes.titlesize': 18,
})

def savefig(fig, section: str, name: str) -> Path:

    '''
    Save a figure into its rubric folder and close it.
    '''

    path = FIG_DIRS[section] / '{}.png'.format(name)
    fig.savefig(path)
    plt.close(fig)
    print('  saved {}'.format(path.relative_to(ROOT)))

    return path
