# Restaurant Visitor Forecasting — ADSP 31014 Final Project

Predict the number of **visitors** at a given **restaurant (air_store_id)** on a given **date**, using a model from the **multiple linear regression / GLM / GAMLSS** family (a course requirement — no tree ensembles or neural nets as the final model).

Data: [Kaggle — Recruit Restaurant Visitor Forecasting](https://www.kaggle.com/c/recruit-restaurant-visitor-forecasting) + [Recruit Restaurant Weather Data](https://www.kaggle.com/datasets/huntermcgushion/rrv-weather-data).

---

## 1. Deliverables (from the guidance PDF)

| Deliverable | Requirement | Penalty if missing |
|---|---|---|
| Slides | PowerPoint / Google Slides / Beamer. **Not** a notebook. Every slide titled with its rubric category. | –10 |
| Jupyter Notebook | The final report. Runs top-to-bottom and reproduces **every** number/plot on the slides exactly. EDA, estimation method, results, prediction, testing — with technical commentary. | –10 |
| Data | Included, or detailed download instructions (see §3). | (part of reproducibility) |
| Time | 15 minutes max, balanced speaking time across all members. | –5 |
| GenAI | Allowed with proper reference. Every team member must be able to explain every line of code and result. | — |

### Presentation rubric (100 pts)

| Section | Pts | What must be on the slides |
|---|---|---|
| Introduction | 10 | Research question, business context, why this model/data |
| Data Description | 10 | Source, key variables, descriptive stats, transformations, data issues fixed |
| Model Specification | 15 | Model, components, estimation method, key equations (no derivations) |
| Variable Selection | 15 | Why each variable is in/out — statistical, domain, predictive grounds |
| Results & Interpretation | 15 | Coefficients, significance, fit — tables/visuals for the **final** model |
| Model Limitations | 15 | Assumption violations, outliers, multicollinearity, and their effect on inference/prediction |
| Prediction (Out-of-Sample) | 5 | Holdout metrics; in-sample vs out-of-sample comparison |
| Sensitivity Analysis | 5 | How predictions move with key predictors (marginal effects) |
| Conclusions | 10 | Takeaways, practical relevance, extensions |

Each section is scored at Level 1 (Developing) / 2 (Meets) / 3 (Exceeds). Level 3 = speak without notes, clean cohesive slides, explain *why* results occur, handle Q&A beyond prepared material.

---

## 2. Research question

> *Given a restaurant's history, its characteristics, the calendar, reservations, and local weather, how many visitors will it receive on a specific day?*

- **Unit of observation:** one store × one day.
- **Target:** `visitors` (count, ≥ 1, right-skewed: median 17, mean 21, max 877).
- **Forecast task:** 821 stores × 39 days (**2017-04-23 → 2017-05-31**) = 32,019 predictions, defined by `sample_submission.csv`.
- **Business angle:** staffing, ordering, and food-waste planning for small restaurants.

---

## 3. Data

### 3.1 Getting the data

The raw CSVs are stored in `data/` via Git LFS (see §9). To re-download from scratch instead:

1. Download the competition files from Kaggle (requires a Kaggle account and accepting the competition rules):
   ```bash
   kaggle competitions download -c recruit-restaurant-visitor-forecasting
   kaggle datasets download -d huntermcgushion/rrv-weather-data
   ```
2. Unzip into this layout (paths the notebook expects):
   ```
   data/
   ├── air_reserve.csv
   ├── air_store_info.csv
   ├── air_visit_data.csv
   ├── date_info.csv
   ├── hpg_reserve.csv
   ├── hpg_store_info.csv
   ├── sample_submission.csv
   ├── store_id_relation.csv
   └── weather_data/
       ├── 1-1-16_5-31-17_Weather/   # 1,653 per-station daily CSVs
       ├── air_store_info_with_nearest_active_station.csv
       ├── feature_manifest.csv
       └── ...
   ```

### 3.2 Files

| File | Rows | Key columns | Use |
|---|---|---|---|
| `air_visit_data.csv` | 252,108 | `air_store_id, visit_date, visitors` | **Training target.** 829 stores, 2016-01-01 → 2017-04-22 |
| `sample_submission.csv` | 32,019 | `id = <air_store_id>_<YYYY-MM-DD>`, `visitors` (all 0) | **Prediction grid.** Split `id` into store + date. No true values — not usable for scoring by itself |
| `air_store_info.csv` | 829 | genre, area, lat/long | Store-level predictors |
| `date_info.csv` | 517 | `calendar_date, day_of_week, holiday_flg` | Calendar predictors (covers train + test) |
| `air_reserve.csv` | 92,378 | `visit_datetime, reserve_datetime, reserve_visitors` | Reservations via AirREGI |
| `hpg_reserve.csv` | 2,000,320 | same as above, hpg IDs | Reservations via Hot Pepper Gourmet (126 MB) |
| `store_id_relation.csv` | 150 | `air_store_id ↔ hpg_store_id` | Links hpg reservations to air stores (only 150 stores) |
| `hpg_store_info.csv` | 4,690 | genre, area, lat/long | Mostly not needed (hpg stores ≠ target stores) |
| `weather_data/…nearest_active_station.csv` | 829 | `air_store_id → station_id`, distance | Maps each store to a weather station |
| `weather_data/1-1-16_5-31-17_Weather/*.csv` | per station | temperature, precipitation, sunlight, snow, wind, humidity… | Daily weather |
| `weather_data/feature_manifest.csv` | per station | share of non-missing values per feature | Pick stations/features with good coverage |

Facts already checked:
- All 821 submission stores appear in `air_visit_data` → no cold-start stores.
- Test window contains **Golden Week** (Apr 29 – May 5) — holidays matter a lot.
- Closed days are **missing rows**, not zeros (visitors ≥ 1 in training).

### 3.3 Known data issues to address (and show on the Data Description slide)

- **Skew / heavy tail** in `visitors` → model `log1p(visitors)` or use a count distribution.
- **Outliers** (e.g., 877 visitors) → inspect; consider capping per-store at a high quantile and justify.
- **Gaps / closures** → missing dates are closures; don't impute zeros into training.
- **Stores open recently** → short histories make store-level averages noisy.
- **Weather missingness** → many stations only record precipitation; use `feature_manifest.csv` to choose the nearest station *with* temperature, or fall back to a prefecture average.
- **Reservations are sparse** → most store-days have none; create `has_reservation` flag + `log1p(reserve_visitors)`.
- **Reservation look-ahead** → for the test period, only use reservations with `reserve_datetime < 2017-04-23` so train and test features are built the same way (no leakage).

---

## 4. Modeling approach

### 4.1 Candidate models (all within course scope)

| # | Model | Target / link | Why |
|---|---|---|---|
| 0 | Baseline: store × day-of-week median | — | Benchmark every model must beat |
| 1 | OLS on `log1p(visitors)` | identity on log scale | Simple, interpretable, directly optimizes the Kaggle metric (RMSLE) |
| 2 | Poisson GLM | log link | Count target; check for overdispersion |
| 3 | **Negative Binomial GLM** | log link | Handles overdispersion (variance ≫ mean) — likely the strongest GLM |
| 4 | GAMLSS (e.g., `NBI` or `LOGNO`) | log link for μ **and** σ | Lets dispersion vary by genre/day/holiday; smooth terms for weather/trend |

Pick a **final** model based on holdout RMSLE + diagnostics, and present the others only as comparison.

### 4.2 Example specification (NB GLM)

$$
\text{visitors}_{it} \sim \text{NegBin}(\mu_{it}, \theta), \qquad
\log \mu_{it} = \beta_0 + \alpha_{\text{store}_i} + \sum_d \gamma_d\,\text{DOW}_{dt} + \delta\,\text{holiday}_t + \lambda\,\text{golden\_week}_t + \mathbf{x}_{it}^\top\boldsymbol\beta
$$

$\text{Var}(\text{visitors}) = \mu + \mu^2/\theta$. Estimated by maximum likelihood (IRLS). For GAMLSS, add $\log \sigma_{it} = \mathbf{z}_{it}^\top \boldsymbol\eta$ and fit with the RS / CG algorithm.

> Store effects: 821 dummies are fine for prediction but awkward to interpret. Alternative: replace with a **store-level historical mean (log)** computed on training data only, plus genre and area dummies.

### 4.3 Feature list

| Group | Features |
|---|---|
| Calendar | day of week, `holiday_flg`, day-before/after holiday, Golden Week flag, month, week of year, linear time trend, weekend × holiday interaction |
| Store | genre (14 levels; merge rare ones into "Other"), prefecture/city from `air_area_name`, lat/long, store historical mean/median of log visitors, store × DOW mean |
| Reservations | sum of `reserve_visitors` (air + hpg) per store-day, count of reservations, has-reservation flag, average lead time |
| Weather | precipitation, avg/high temperature, (maybe) snowfall, sunlight hours |
| Lags (optional) | Only lags ≥ 39 days are usable for the full test horizon, or use store-level rolling stats frozen at cutoff |

---

## 5. Validation design (Prediction section)

- **Never** use random splits — this is a time series.
- Mimic the real task: a **39-day holdout** right before the test window.
  - Train: 2016-01-01 → 2017-03-14
  - Validate: 2017-03-15 → 2017-04-22
- All store-level aggregates and reservation features must be computed **only from data before the validation start** for the validation run, then recomputed through 2017-04-22 for the final refit.
- **Primary metric:** RMSLE (Kaggle's metric)
  $$\text{RMSLE} = \sqrt{\tfrac{1}{n}\sum (\log(1+\hat y) - \log(1+y))^2}$$
- Also report MAE (in visitors — easier for the audience) and in-sample vs out-of-sample side by side.
- Optional: submit `submission.csv` as a Kaggle *late submission* to get a true test score.

---

## 6. Workflow / notebook outline

The notebook `final_report.ipynb` should follow the rubric order so slides map 1:1:

1. **Setup** — imports, fixed random seed, data paths, package versions.
2. **Introduction** — question and context (markdown).
3. **Data loading & cleaning** — merge visits + store info + calendar + reservations + weather.
4. **EDA** — target distribution (raw vs log), DOW and holiday effects, genre/area effects, time trend, weather vs visitors, reservations vs visitors, missingness table.
5. **Feature engineering** — functions, not copy-pasted cells; same function builds train, validation, and test features.
6. **Model specification** — equations + why this family.
7. **Variable selection** — start full → drop via AIC/BIC, likelihood-ratio tests, VIF, and holdout RMSLE change. Show a table of what was dropped and why.
8. **Final model results** — coefficient table (exponentiate for NB/Poisson: % change in visitors), significance, deviance / pseudo-R², AIC.
9. **Diagnostics / limitations** — residual vs fitted, QQ / worm plots (GAMLSS), overdispersion test, VIF, influential points (Cook's distance), residual autocorrelation.
10. **Out-of-sample prediction** — holdout metrics, actual vs predicted plots for a few stores, comparison table vs baseline.
11. **Sensitivity analysis** — vary one predictor (holiday on/off, DOW, rain mm, temperature, reservations) holding others at typical values; plot predicted visitors.
12. **Final refit & submission** — refit on all data through 2017-04-22, predict the 32,019 rows, write `outputs/submission.csv` in `id,visitors` format.
13. **Conclusions** — takeaways, practical use, extensions.
14. **References & GenAI disclosure.**

---

## 7. Repo structure & how to run

```
ADSP31014_Week10/
├── main.py                   # runs the whole pipeline
├── requirements.txt
├── data/                     # raw Kaggle + weather CSVs (Git LFS)
├── src/
│   ├── config.py             # paths, dates, plot style
│   ├── data_prep.py          # load + merge + features (leak-free by cutoff date)
│   ├── models.py             # formulas, OLS / Poisson / NegBin fitting, metrics
│   ├── eda.py                # → figures/01_eda
│   ├── selection.py          # → figures/02_variable_selection
│   ├── results.py            # → figures/03_results
│   ├── diagnostics.py        # → figures/04_diagnostics
│   ├── prediction.py         # → figures/05_prediction + outputs/submission.csv
│   └── sensitivity.py        # → figures/06_sensitivity
├── figures/                  # one folder per rubric section (50 PNGs)
└── outputs/                  # tables (.csv), model summary, submission.csv
```

```bash
pip install -r requirements.txt
python main.py                      # everything (~2 min)
python main.py eda prediction       # or individual steps
```

All figure folders map to slide sections: `01_eda` → Data Description, `02_variable_selection` → Variable Selection, `03_results` → Results & Interpretation, `04_diagnostics` → Model Limitations, `05_prediction` → Prediction, `06_sensitivity` → Sensitivity Analysis.

The graded notebook (`final_report.ipynb`, still to create) should import from `src/` and call the same functions so every number matches the slides.

### Current results (39-day holdout, 15 Mar – 22 Apr 2017)

| Model | In-sample RMSLE | Holdout RMSLE | Holdout MAE |
|---|---|---|---|
| Baseline (store × DOW median) | 0.526 | 0.554 | 7.67 |
| OLS on log(1+y) | 0.509 | 0.551 | 8.05 |
| Poisson GLM | 0.528 | 0.548 | 7.70 |
| **Negative Binomial GLM (final)** | 0.526 | **0.546** | 7.70 |

Final model = NB2 GLM, log link, 16 parameters, α ≈ 0.17:
`visitors ~ DOW + weekday_holiday + holiday_eve + golden_week + trend + store_mean_log + store_dow_dev + log_res + precipitation + avg_temperature`

Key findings:

- Store's own history (`store_mean_log`, `store_dow_dev`) carries most of the signal (holdout RMSLE 0.84 → 0.55).
- Sat +58%, Fri +37%, Sun +36% vs Monday; weekday holiday +28%; holiday eve +15%; Golden Week +10% on top.
- Reservations help (+8% per unit of log reserved visitors); rain −2% per 10 mm; temperature ≈ no effect.
- Genre, prefecture and genre × day-off pass LR tests (huge n) but add nothing out-of-sample → dropped. `has_res` dropped (VIF ≈ 7.6, wrong sign).

Known limitations (see `04_diagnostics`):

- Residual overdispersion remains (Pearson χ²/df ≈ 1.4), worst in small stores, so a GAMLSS with its own σ model is a natural extension.
- Residuals are autocorrelated within each store, so standard errors are too small.
- The model under-predicts the holdout level (bias ≈ −2.5 visitors per day).
- Weather is treated as known in advance; in real use you would only have a forecast.
- One extreme day (Cook's D ≈ 1.3) has noticeable influence on the fit.

---

## 8. Team task split (suggested)

| Area | Owner | Rubric sections |
|---|---|---|
| Data loading, cleaning, weather join | _TBD_ | Data Description |
| EDA & feature engineering | _TBD_ | Data Description, Variable Selection |
| Modeling & diagnostics | _TBD_ | Model Spec, Results, Limitations |
| Validation, sensitivity, submission | _TBD_ | Prediction, Sensitivity |
| Slides & narrative | _TBD_ | Introduction, Conclusions |

Everyone presents roughly equal time (~3–4 min each for 4 people) and must be able to answer questions on any section.

### Conventions
- Branch per task (`feature/weather-join`, `model/nb-glm`); merge via pull request with one reviewer.
- Clear notebook outputs before committing, except the final run.
- Every number on a slide must come from a notebook cell — no manual edits.
- Set seeds and pin package versions in `requirements.txt`.

---

## 9. Data storage (Git LFS)

- All `*.csv` files are tracked with **Git LFS** (`.gitattributes`), because `hpg_reserve.csv` is larger than GitHub's 100 MB limit.
- Install Git LFS before cloning (`git lfs install`). If the CSVs show up as small text "pointer" files instead of data, run `git lfs pull`.
- Every clone or pull counts against the repo owner's LFS bandwidth quota.

---

## 10. Final checklist

- [ ] Notebook runs clean from a fresh kernel ("Restart & Run All") with no errors
- [ ] All slide numbers/plots match notebook output exactly
- [ ] Every slide is titled with its rubric category
- [ ] Holdout RMSLE beats the store × DOW baseline
- [ ] In-sample vs out-of-sample comparison table included
- [ ] Sensitivity plots for at least 2–3 key variables
- [ ] Limitations slide covers assumptions, outliers, multicollinearity
- [ ] Data download instructions verified by a teammate on a different machine
- [ ] GenAI use referenced
- [ ] Rehearsed under 15 minutes with balanced speaking time
