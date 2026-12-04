# ML Workflow — Restaurant Visitor Forecasting

Summary of the modelling pipeline: data split, features, models, evaluation, feature selection, diagnostics and sensitivity. All numbers come from the current run of `python main.py`. Figures are in `figures/` and tables in `outputs/`.

---

## 1. Problem setup

- **Target:** daily visitors per store (count, ≥ 1, right-skewed: median 17, mean 21, max 877).
- **Unit of analysis:** one store on one day. 252,108 rows of history across 829 stores.
- **Forecast task:** 821 stores × 39 days (23 Apr – 31 May 2017) = 32,019 predictions (`sample_submission.csv`).
- **Course rule:** only linear regression, GLM or GAMLSS models. No tree models or neural nets.

## 2. Train / test split (time-based, never random)

- **Validation split (used to choose the model):**
  - Train: 1 Jan 2016 – 14 Mar 2017 (224,077 rows).
  - Holdout: 15 Mar – 22 Apr 2017 (28,031 rows). Same 39-day length as the real forecast window.
- **Final refit:** the chosen model is refitted on all data up to 22 Apr 2017, then predicts the submission dates.
- **No leakage:**
  - Store averages are calculated only from data before the cutoff date.
  - Reservations count only if they were made before the cutoff, which matches what Kaggle provides for the test period.
- **Limitation:** weather is treated as known in advance. In real use only a forecast would be available.

## 3. Features (`src/data_prep.py`)

- **Calendar:** day of week, weekday holiday, holiday eve, Golden Week, time trend.
- **Store history:**
  - `store_mean_log`: the store's average log(1 + visitors).
  - `store_dow_dev`: how the store's weekly pattern differs from the typical one.
- **Reservations:** `log_res` = log(1 + reserved visitors), combining both booking systems (AirREGI + Hot Pepper Gourmet).
- **Weather:** precipitation and average temperature, from the nearest weather station that records each variable at least 95% of the time.
- **Store attributes (tested, then dropped):** genre, prefecture, genre × day-off.

## 4. Models compared (`src/models.py`)

| Model | Description |
|---|---|
| Baseline | Store × weekday median (benchmark) |
| OLS | Linear regression on log(1 + visitors) |
| Poisson GLM | Log link, assumes variance = mean |
| **Negative Binomial GLM (final)** | Log link, variance = μ + αμ², α ≈ 0.17 |

- **Estimating α:** Cameron–Trivedi auxiliary regression. Fit Poisson first, then regress ((y − μ)² − y) / μ on μ.
- **Estimation:** maximum likelihood (IRLS) via `statsmodels`.
- **Why NB won:**
  - Poisson dispersion (Pearson χ²/df) is 5.47, where 1 is ideal. NB brings it to 1.40.
  - AIC: NB 1.58M vs Poisson 2.03M.

Final model:

```
visitors ~ NegBin(μ, α),  log μ = β0 + DOW + weekday_holiday + holiday_eve + golden_week + trend
                                + store_mean_log + store_dow_dev + log_res + precipitation + avg_temperature
```

## 5. Evaluation metrics

- **RMSLE (main metric, Kaggle's official one):** error on the log(1 + y) scale, so it measures relative error.
- **MAE:** average miss in visitors. Easier for an audience to follow.
- **Bias:** mean prediction minus mean actual.
- **Fit statistics:** AIC, BIC, log-likelihood, deviance explained (GLMs), adjusted R² (OLS).
- **Prediction-interval calibration:** NB intervals at 50 / 80 / 90 / 95% covered 54% / 80% / 89% / 93% of holdout days.

## 6. Results: in-sample vs out-of-sample

| Model | Train RMSLE | Holdout RMSLE | Holdout MAE |
|---|---|---|---|
| Baseline | 0.526 | 0.554 | 7.67 |
| OLS log | 0.509 | 0.551 | 8.05 |
| Poisson | 0.528 | 0.548 | 7.70 |
| **NegBin (final)** | 0.526 | **0.546** | 7.70 |

- **Small train → holdout gap (about 0.02):** little overfitting.
- **Noise limit:** if the model were exactly right, simulated error would still be about 0.50 RMSLE / 7.3 visitors because of day-to-day randomness. Most of the remaining error is noise, not model failure.
- **Per-row predictions:** `outputs/holdout_predictions.csv` (id, predicted, actual).

## 7. Feature selection (`src/selection.py`)

**Forward selection by block:** one block added at a time, recording AIC, BIC, a likelihood-ratio test and holdout RMSLE.

| Block added | Holdout RMSLE |
|---|---|
| Calendar | 0.841 |
| + Store level | 0.605 |
| + Store weekly pattern | 0.552 |
| + Genre & prefecture | 0.553 (no gain) |
| + Genre × day-off | 0.553 (no gain) |
| + Reservations | 0.547 |
| + Weather | 0.546 |

- **Likelihood-ratio tests:** every block significant at p < 0.001. With 224k rows almost anything is significant, so p-values alone couldn't decide.
- **Drop-one-block test:** removing genre/prefecture or genre × day-off doesn't change holdout RMSLE.
- **Rule used:** a block stays only if it improves holdout accuracy, not just AIC.
- **Final model vs all 7 blocks:**

| | All 7 blocks | Final (5 blocks) |
|---|---|---|
| Parameters | 44 | 16 |
| Holdout RMSLE | 0.5462 | 0.5458 |
| BIC | 1,578,579 | 1,578,748 |

  BIC is slightly higher for the final model. We chose predictive accuracy and fewer parameters over BIC, and say so openly.
- **Variables dropped individually:** `has_res` (VIF ≈ 7.6 with `log_res`, wrong sign, worse holdout score).
- **Multicollinearity:** all VIFs in the final model are below 1.3.

## 8. Final model: main effects (% change in expected visitors)

- Sat +58%, Fri +37%, Sun +36%, vs Monday.
- Weekday holiday +28%, holiday eve +15%, Golden Week +10% on top.
- Reservations +8% per unit of log reserved visitors.
- Rain −2% per 10 mm.
- Temperature: no effect (p = 0.13).
- Trend −8.5% per year.

Full table: `outputs/table_final_coefficients.csv`. Model summary: `outputs/final_model_summary.txt`.

## 9. Diagnostics and limitations (`src/diagnostics.py`)

- **Leftover overdispersion:** Pearson χ²/df ≈ 1.4, worst in small stores. A GAMLSS model with its own dispersion term is the natural extension.
- **Errors correlated within each store:** about 0.12 correlation from one day to the next, so standard errors are too small.
- **Under-prediction of the holdout:** about 2.5 visitors per store per day, because store averages lag behind recent changes in level.
- **Functional-form misfit:** binned residuals show curvature for reservations and trend. Splines or GAM terms could fix this.
- **Influential points:** 6.4% of points exceed Cook's D 4/n. One day stands out with D ≈ 1.3 (`outputs/table_top_influential_points.csv`).

## 10. Sensitivity analysis (`src/sensitivity.py`)

- **Reference case:** median-sized store, ordinary Wednesday → 15.0 predicted visitors.
- **What moves the prediction most:** store size, then the store's weekly pattern, then Saturday vs Wednesday, then weekday holiday and reservations. Rain and temperature barely matter.
- **Average marginal effects (visitors per store-day):**
  - Weekday holiday +5.5.
  - Holiday eve +3.0.
  - Golden Week +1.9.
  - +1 unit of log reserved visitors: +1.6.
  - +10 mm rain: −0.4.

## 11. Workflow, end to end

1. Load and merge data, build features with no information from after the cutoff (`data_prep.py`).
2. EDA, 16 figures (`eda.py` → `figures/01_eda`).
3. Variable selection (`selection.py` → `figures/02_variable_selection`).
4. Fit the final model and report results (`results.py` → `figures/03_results`).
5. Diagnostics (`diagnostics.py` → `figures/04_diagnostics`).
6. Holdout evaluation, then refit on all data and write `outputs/submission.csv` (`prediction.py` → `figures/05_prediction`).
7. Sensitivity analysis (`sensitivity.py` → `figures/06_sensitivity`).

```bash
pip install -r requirements.txt
python main.py                  # Full pipeline, about 2 minutes.
python main.py selection        # Or individual steps.
```

## 12. Possible improvements (within course scope)

- Use recent history (last 8–12 weeks) for store averages, to reduce the under-prediction.
- Add a recent store × weekday median as a predictor.
- Fit a GAMLSS model with its own dispersion term so the spread can vary by store size.
- Add spline terms for reservations and trend.
