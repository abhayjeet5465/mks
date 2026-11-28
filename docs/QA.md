# Jury Q&A

**Why WAPE?** Planners buy and build in units. WAPE weights each series by its volume, so a 50% miss on a
2-unit SKU does not swamp a 10% miss on a 2,000-unit one, and it stays defined when actuals are zero
(about 15% of months are true zeros because of ordering cycles). MAPE would explode on those months.

**Why P50?** A median forecast minimises absolute error, which is what WAPE scores. We blend it with a
Tweedie mean model (weight 0.7 chosen in the experiments log) because the pure median sits low on skewed,
intermittent demand: the blend cut bias from −7.7% to −5.8% on origins A and B and also lowered WAPE.

**How do you avoid leakage?** Features are built at each origin from history up to that month only, plus
inputs known in advance (calendar, events calendar, sku_master dates, the provided macro path).
`test_no_leakage_features_ignore_the_future` perturbs every value after the origin and asserts the
features do not move. Backtests retrain at every origin.

**How do you tell errors from events?** An error breaks an accounting identity or a master-data rule:
units × price ≠ revenue by a power of ten, a price 100× the SKU-year reference, a date of 2062. Those are
fixed. An event is a consistent business pattern backed by the calendar or by neighbours: COVID dips
in the listed windows, the Nov–Dec 2022 pull-forward, the Nexon strike, an isolated order with normal
neighbours. Those are kept, flagged and modelled (down-weighted, capped or used as features).

**Why a global model?** 3,000 short series (94 months) with shared patterns: seasonality by
family-region, ordering cycles, macro sensitivity. One model learns those across series. Scaling the
target by each series' 12-month mean lets small and large series share trees.

**How do you forecast SKUs with no history?** Three planned launches have a `Replaces_SKU`. We learned the
ramp from 30 historical launch series (month 1 ≈ 10% of plateau, month 6 ≈ 86%) and the plateau
(≈ 1.06× the predecessor's recent level in that region; 0.73× the family-region median where the
predecessor never sold). The predecessor fades along the learned curve and is exactly 0 after its EOL.

**Why the Orion dip?** The events calendar lists an Orion Driveline North America retooling shutdown for
Jul–Aug 2027. The only comparable event in history is the 2023 Nexon Europe strike, where ordering fell
to 25% of the cycle-aware expected value across 50 series. We apply that measured ratio.

**How stable are the lags?** New Vehicle Orders leads every family by 1–2 months over 2020–2026
(r 0.79–0.95). Split by period, the lag holds in 2020–22 (r > 0.9) but drifts and weakens in 2023–26
(median r 0.66), stable for only 1 of 7 families. So the model gets macro changes at fixed short lags and
the dashboard tells planners to re-estimate the lead quarterly.

**What would you do with one more week?** Rebuild the anomaly-corrected target at each backtest origin;
add a hierarchical reconciliation for quantiles; model order size and order timing separately for
cyclic customers; speed up the quantile models; tune the launch P10/P90 from past launches.

**Which parts were AI-assisted, and what did you verify?** See `AI_USAGE.md`. Every issue count was
re-measured from the raw files, and several first-draft fixes were changed because the data contradicted
them (India 2021 units ÷10, EUR prices, region inference, lost accounts as zero runs).
