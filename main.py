'''
Run the full pipeline: EDA -> selection -> results -> diagnostics -> prediction -> sensitivity.

Usage:
    python main.py            # Everything.
    python main.py eda        # One or more steps by name.
'''

from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

import diagnostics
import eda
import prediction
import results
import selection
import sensitivity

STEPS = {
    'eda': eda.main,
    'selection': selection.main,
    'results': results.main,
    'diagnostics': diagnostics.main,
    'prediction': prediction.main,
    'sensitivity': sensitivity.main,
}

if __name__ == '__main__':

    chosen = sys.argv[1:] or list(STEPS)
    t0 = time.time()

    for name in chosen:
        t = time.time()
        STEPS[name]()
        print('[{}] done in {:.0f}s\n'.format(name, time.time() - t))

    print('All done in {:.0f}s. Figures in figures/, tables in outputs/.'.format(time.time() - t0))
