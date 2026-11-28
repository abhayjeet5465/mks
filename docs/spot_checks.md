# Data-truth spot checks (Phase I3)

Random rows traced back to `data/train.csv`. Seed 7.

## Anomaly register

### Units /10 (data error): CSS-012 | Middle East & Africa | 2022-08

- Reason: Units disagree with revenue / price by a power of ten. Action: Fixed in cleaning: revenue/price candidate closer to series level.
- Raw lines: units=2 price=584.11 revenue=11682.2 region_raw='Middle East & Africa'
- Clean: shipped=20.0, demand=20.0, level=6.0, y_model=20.0, weight=1.0, flags=div10 / -
- Demand, previous 6 months and this month (-1 = gap): [1, 1, 3, 5, 4, 20]

### Sale before Launch_Date: BSS-018 | North America | 2025-05

- Reason: Transaction precedes sku_master launch month (rule 5). Action: Kept in history as demand; Launch_Date treated as approximate (master data issue).
- Raw lines: units=39 price=285.65 revenue=11140.35 region_raw='North America'
- Clean: shipped=39.0, demand=39.0, level=34.5, y_model=39.0, weight=1.0, flags=- / -
- Demand, previous 6 months and this month (-1 = gap): [16, 20, 17, 39]

### Units x100 (data error): CSS-085 | North America | 2024-09

- Reason: Units disagree with revenue / price by a power of ten. Action: Fixed in cleaning: revenue/price candidate closer to series level.
- Raw lines: units=3,000 price=419.76 revenue=12592.8 region_raw='north america'
- Clean: shipped=30.0, demand=30.0, level=27.0, y_model=30.0, weight=1.0, flags=x100 / -
- Demand, previous 6 months and this month (-1 = gap): [33, 32, 27, 29, 22, 22, 30]

### Lost account: HYD-061 | Europe | 2025-10

- Reason: Customer stopped ordering: recorded zeros for >= cycle + 3 months up to 2026-10, SKU still active. Action: Forecast 0 (recorded zeros = no orders), flagged for planner review.
- Raw lines: units=76 price=449.43 revenue=34156.68 region_raw='Europe'
- Clean: shipped=76.0, demand=76.0, level=61.0, y_model=76.0, weight=1.0, flags=- / -
- Demand, previous 6 months and this month (-1 = gap): [61, 67, 61, 60, 40, 98, 76]

### Early buying before price rise: HYD-046 | Middle East & Africa | 2022-12

- Reason: Nov-Dec order > 130% of level ahead of a >= 5% January list-price rise. Action: Kept; modelled with the upcoming price-rise feature.
- Raw lines: units=20 price=1458.23 revenue=29164.6 region_raw='Middle East & Africa'
- Clean: shipped=20.0, demand=20.0, level=10.0, y_model=20.0, weight=1.0, flags=- / -
- Demand, previous 6 months and this month (-1 = gap): [2, 8, 14, 19, 12, 28, 20]

### Chip-shortage allocation: ELA-075 | Europe | 2022-05

- Reason: Electrical Assemblies demand below 70% of level during the 2021-03..2022-09 semiconductor shortage. Action: Kept; unconstrained demand from stockout file where listed.
- Raw lines: units=88 price=860.43 revenue=75717.84 region_raw='Europe'
- Clean: shipped=88.0, demand=144.0, level=238.0, y_model=144.0, weight=1.0, flags=- / -
- Demand, previous 6 months and this month (-1 = gap): [302, 0, 0, 121, 0, 0, 144]

### COVID disruption: CSS-003 | North America | 2020-04

- Reason: Demand below 70% of local level inside a COVID lockdown window. Action: Kept; 2020 rows weight 0.3 in training.
- Raw lines: units=8 price=553.38 revenue=4427.04 region_raw='North America'
- Clean: shipped=8.0, demand=8.0, level=32.5, y_model=8.0, weight=0.3, flags=- / -
- Demand, previous 6 months and this month (-1 = gap): [36, 27, 34, 46, 43, 25, 8]

### Back-order catch-up: ELA-027 | Europe | 2021-04

- Reason: Order inflated by back-orders from an unlisted stockout. Action: Model target set to local level.
- Raw lines: units= price=1768.31 revenue=24756.34 region_raw='Europe'
- Clean: shipped=14.0, demand=15.0, level=11.0, y_model=11.0, weight=1.0, flags=from_revenue / -
- Demand, previous 6 months and this month (-1 = gap): [1, 2, 8, 10, 12, 6, 15]

### One-off order (spike): HYD-071 | India | 2021-03

- Reason: Isolated order > 3.5x the 13-month level with normal neighbours. Action: Kept in history; capped at 2x level in the model target.
- Raw lines: units=281 price=477.44 revenue=134160.64 region_raw='India'
- Clean: shipped=281.0, demand=281.0, level=36.0, y_model=72.0, weight=1.0, flags=- / -
- Demand, previous 6 months and this month (-1 = gap): [32, 36, 32, 39, 38, 27, 281]

### Unlisted stockout: ELA-018 | India | 2022-03

- Reason: Order < 60% of level inside a supply-constraint window, followed by a > 130% catch-up; not in stockout file. Action: Demand estimated at local level; catch-up treated as back-orders.
- Raw lines: units=10 price=1005.86 revenue=10058.6 region_raw='India'
- Clean: shipped=10.0, demand=10.0, level=18.0, y_model=18.0, weight=1.0, flags=- / -
- Demand, previous 6 months and this month (-1 = gap): [17, 17, 9, 18, 20, 24, 10]


## Forecast rows

### BSS-023 | Latin America | 2027-02: forecast 118 (P10 83, P90 207)

- Method: LightGBM global (P50/mean blend). Customer Quantum Drive Systems, Export.
- Same calendar month in the last 3 years: [120.0, 224.0, 80.0]. Last 12 months mean 148.7, zero months 0/12.
- Top drivers (units): seas_lag12 +15.9, log_scale -15.3, month -8.7

### PMP-069 | Latin America | 2027-04: forecast 82 (P10 51, P90 116)

- Method: LightGBM global (P50/mean blend). Customer Meridian Assembly, Direct OEM.
- Same calendar month in the last 3 years: [86.0, 65.0, 66.0]. Last 12 months mean 73.4, zero months 1/12.
- Top drivers (units): powertrain +9.0, seas_lag12 +8.9, log_scale -4.8

### THM-036 | Asia Pacific | 2027-03: forecast 94 (P10 60, P90 125)

- Method: LightGBM global (P50/mean blend). Customer Orion Driveline, Aftermarket.
- Same calendar month in the last 3 years: [149.0, 137.0, 59.0]. Last 12 months mean 84.5, zero months 0/12.
- Top drivers (units): seas_lag12 +9.9, powertrain -7.3, log_scale -6.8

### ELA-071 | India | 2027-10: forecast 42 (P10 27, P90 60)

- Method: LightGBM global (P50/mean blend). Customer Solaris Automotive, Tier-1 Distributor.
- Same calendar month in the last 3 years: [75.0, 47.0, 45.0]. Last 12 months mean 38.3, zero months 0/12.
- Top drivers (units): powertrain +6.2, seas_lag12 +4.7, mx_EV_Adoption_Index -3.9

### BSS-057 | India | 2027-01: forecast 0 (P10 0, P90 0)

- Method: LightGBM global (P50/mean blend). Customer Solaris Automotive, Direct OEM.
- Same calendar month in the last 3 years: [0.0, 0.0, 0.0]. Last 12 months mean 68.8, zero months 1/12.
- Top drivers (units): seas_lag12 -48.0, seas_idx -19.3, seas_lag24 -2.4

### CSS-086 | Europe | 2028-05: forecast 54 (P10 35, P90 71)

- Method: LightGBM global (P50/mean blend). Customer Nexon Motor Group, Aftermarket.
- Same calendar month in the last 3 years: [61.0, 58.0, 83.0]. Last 12 months mean 51.7, zero months 0/12.
- Top drivers (units): seas_lag12 +6.1, cycle_exp -2.6, age -2.4

### BSS-082 | Middle East & Africa | 2027-10: forecast 103 (P10 63, P90 146)

- Method: LightGBM global (P50/mean blend). Customer Atlas Mideast Components, Tier-1 Distributor.
- Same calendar month in the last 3 years: [206.0, nan, 105.0]. Last 12 months mean 37.5, zero months 7/12.
- Top drivers (units): cycle_exp +28.5, seas_idx +19.9, seas_lag12 +7.2

### THM-045 | India | 2026-11: forecast 54 (P10 34, P90 80)

- Method: LightGBM global (P50/mean blend). Customer Vantara Auto, Tier-1 Distributor.
- Same calendar month in the last 3 years: [38.0, 46.0, 64.0]. Last 12 months mean 55.0, zero months 0/12.
- Top drivers (units): seas_lag12 +6.1, powertrain -4.3, cycle_exp -2.5

### PTC-052 | Europe | 2027-07: forecast 23 (P10 16, P90 35)

- Method: LightGBM global (P50/mean blend). Customer Vantara Auto, Export.
- Same calendar month in the last 3 years: [30.0, 27.0, 15.0]. Last 12 months mean 22.2, zero months 1/12.
- Top drivers (units): seas_lag12 +2.6, age -1.4, yoy_level +1.1

### BSS-061 | North America | 2028-01: forecast 37 (P10 24, P90 52)

- Method: LightGBM global (P50/mean blend). Customer Solaris Automotive, Aftermarket.
- Same calendar month in the last 3 years: [36.0, 35.0, 39.0]. Last 12 months mean 40.7, zero months 0/12.
- Top drivers (units): seas_lag12 +4.4, month -2.4, age -2.0
