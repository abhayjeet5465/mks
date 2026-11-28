# Celeris Demand Control Tower

Clean ERP data → unconstrained demand → 19-month P10/P50/P90 forecast → planner dashboard.

Celeris Automobili Industrial sells about 600 SKUs in 7 families across 6 regions. This repo cleans the raw
ERP extract (2019-01 → 2026-10), separates data errors from real events, forecasts **unconstrained demand**
for every row of `test.csv` (2026-11 → 2028-05) and serves a Streamlit dashboard that reads only `outputs/`.

![Executive overview](docs/screenshots/overview.png)

**Deck:** [docs/deck.pdf](docs/deck.pdf) (10 slides, generated from `outputs/` by `notebooks/make_deck.py`).
**Video:** to be added. **Live app:** to be added after Streamlit Community Cloud deploy.

## Results (rolling-origin backtest, 19-month horizon)

Origins 2024-03, 2024-10 and 2025-03 (the last one truncated at 2026-10). Each origin retrains on data
before it. Actuals are unconstrained demand. WAPE = Σ|forecast − actual| / Σ actual.

| Model | WAPE | Bias |
|---|---|---|
| **Final: LightGBM blend (0.3 × P50 + 0.7 × Tweedie mean)** | **27.6%** | **−2.9%** |
| LightGBM P50 (L1) | 28.0% | −4.4% |
| Cycle-aware naive (order size × phase of the ordering cycle) | 31.4% | −2.0% |
| Seasonal naive | 35.6% | −2.2% |
| TSB | 49.6% | −5.3% |
| Croston-SBA | 49.6% | −9.6% |
| MA12 | 49.8% | −1.9% |

| Horizon | Final | Best baseline |
|---|---|---|
| 1–6 months | 26.1% | 30.7% |
| 7–12 months | 27.9% | 32.2% |
| 13–19 months | 28.8% | 31.3% |

| Origin | Final WAPE | Best baseline WAPE | Final bias | P10–P90 coverage |
|---|---|---|---|---|
| A 2024-03 (experiments + calibration fitted here) | 27.1% | 31.9% | −9.1% | 81.2% |
| B 2024-10 (experiments selected here) | 27.0% | 30.5% | −2.4% | 81.3% |
| **C 2025-03 (untouched hold-out, truncated at 2026-10)** | **28.8%** | **31.8%** | **+3.0%** | **80.7%** |

- The final model beats the best baseline in every horizon bucket **within every origin** (tested in
  `test_model_beats_baselines_in_every_origin_and_bucket`). At single horizons it loses 7 of 57 times, all at
  13–19 months ahead from origins B and C (worst: origin C, month 14, 30.2% vs 27.5% for the cycle-aware naive).
  Long horizons are where a planner should lean on the P10–P90 band.
- Origin C is the honest hold-out: no experiment choice or calibration used it.
- Bias swings from −9.1% (the 2024 growth year, seen from 2024-03) to +3.0%; pooled it is −2.9%.
- Ablations in `outputs/experiments.csv`: dropping macro features costs 1.0 point of WAPE and dropping the ordering-cycle features costs 0.2 points.
- Why the next 12 months are flat (−1.5% units): the forecast reverts to the trailing 12-month level, and
  the New Vehicle Orders index, which leads demand by 1–2 months, averages 4.8% lower over the next 12
  months than the last 12. EOL, lost accounts and the Orion shutdown also remove volume.

## What is in it

| Workstream | What was built |
|---|---|
| Cleaning | 51 issue types logged with counts, action and an example (`outputs/dq_report.csv/.json`). Two-witness unit reconciliation (recorded units vs revenue ÷ clean price, closer to the series level wins), with the stockout file as a third witness. Gaps are never zeros. |
| Anomalies | 19 types, 20k flagged points, each `error` (fixed), `event` (kept and modelled) or `master-data`. Spikes, COVID, chip shortage, strike, early buying, holidays, structural breaks, listed and unlisted stockouts, ordering-cycle changes, customer switches, lost accounts. |
| Drivers | New Vehicle Orders leads every family by 1–2 months (r 0.79–0.95). The lag is not stable: it holds in 2020-22 and weakens in 2023-26. EV share grew from 0% to 10% of units. |
| Forecast | Global LightGBM, direct multi-horizon, features built at each origin (leakage-tested). Rules for EOL, launches (ramp learned from 30 past launch series), predecessor phase-out, Orion shutdown (× the measured Nexon-strike ratio 0.25), lost accounts. Bottom-up, so P50 adds up at every level. |
| Dashboard | 13 views: executive overview, data health, demand explorer, anomaly monitor, forecast & accuracy, insights, forecast explainer, macro lead/lag with PMI what-if, procurement plan (P90), planner exceptions, lifecycle & EV shift, stockouts & lost sales, data download. Shared sidebar filters. |

## Run it

```
git clone https://github.com/abhayjeet5465/mks.git && cd mks
pip install -r requirements.txt
streamlit run app/Home.py                 # dashboard (precomputed outputs included)

# full rebuild: copy the competition CSVs into ./data, then
python -m ctower.pipeline                 # about 25 min on 8 cores -> outputs/ incl. submission.csv
pytest -q
python -m ctower.backtest --experiments   # optional: the experiments log
```

Stages can be resumed from cached outputs, for example `python -m ctower.pipeline backtest forecast insights`.

## Architecture

```
ctower/
  config.py, io.py, dq.py         paths and label maps; raw files read as str; every fix goes through DQLog
  clean/                          dates, labels, numeric reconciliation, train, macro, events, stockouts, demand
  anomalies.py                    register + model target (y_model, weight) + cycle detector
  drivers.py                      lead/lag by family and period, EV mix
  features.py                     origin-based feature builder (series x month numpy matrix)
  models/baselines.py, gbm.py     seasonal naive, MA12, TSB, Croston-SBA, cycle naive; LightGBM P50/mean/P10/P90
  backtest.py                     rolling origins, metrics, experiments, conformal-style calibration
  rules.py                        EOL, launches, phase-out, Orion, lost accounts, quantile order, rounding
  insights.py                     8 computed insight cards
  pipeline.py                     python -m ctower.pipeline
app/Home.py, app/views/*.py       Streamlit (reads outputs/ only)
tests/                            rules, cleaning, anomalies, leakage, contract, every view (AppTest)
```

## Business rules and their tests

| Rule | Code | Test |
|---|---|---|
| 1 Date is authoritative | `clean/train.py::fix_dates` | `test_rule1_date_is_authoritative` |
| 2 Latest Load_Timestamp wins | `clean/train.py::dedupe` | `test_rule2_latest_load_timestamp_wins` |
| 3 Missing row is not zero | `clean/demand.py::build_panel` | `test_rule3_gap_is_not_zero` |
| 4 One price per SKU-year | `clean/numeric.py::reconcile` | `test_rule4_one_price_per_sku_month` |
| 5 No sales after EOL / before launch | `rules.py::apply` | `test_rule5_no_sales_after_eol_or_before_launch` |
| 6 Ordering cycles | `anomalies.py::detect_cycle` | `test_rule6_cycle_detector` |
| 7 Forecast unconstrained demand | `clean/demand.py::add_demand` | `test_rule7_demand_is_unconstrained` |

Leakage: `test_no_leakage_features_ignore_the_future` perturbs every value after the origin and checks that
no feature changes.

## Limitations

- Bias is −2.9% overall but −9.1% from the 2024-03 origin: a sharp growth year is hard to see 19 months ahead.
- Quantiles are not additive. Only P50 sums across the hierarchy; the dashboard sums P10/P90 as an indication.
- The anomaly target uses centred windows over the full history. Evaluation uses raw unconstrained demand,
  but a strict version would rebuild the target at every origin.
- Launches have only 30 historical ramp series, so their P10/P90 are rule-of-thumb (0.5× and 1.6× P50).
- The full pipeline takes about 25 minutes on 8 cores, above the 10-minute goal; the quantile models are the slow part.

## Verification

- `pytest -q`: 66 tests covering the 7 rules, cleaning fixtures, anomaly fixes, leakage, the submission
  contract, hierarchy, per-origin backtest wins, insight cards, and every dashboard view with and without filters.
- Fresh clone → install → `python -m ctower.pipeline` → `pytest -q` reproduces `outputs/submission.csv`.
- `docs/spot_checks.md`: 10 random anomaly rows and 10 random forecast rows traced back to the raw data.
- No metric is typed into the app; every number is read from `outputs/`.

See `AI_USAGE.md` for how AI tools were used and `docs/QA.md` for design questions.
