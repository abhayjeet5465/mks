# AI usage statement

This project used an AI coding assistant (Anthropic Claude, through Claude Code) as a pair programmer.
This file states what it produced and what the author checked, changed and decided.

## What the assistant produced
- First drafts of the cleaning modules, the anomaly register, the feature builder, the backtest harness,
  the business-rule layer, the insight cards and the Streamlit views.
- First drafts of the tests, this README and the jury Q&A notes.

## What was verified against the raw data (not taken on trust)
Every "known issue" in the brief was re-counted in `outputs/profile.md` before any fix was written.
Several fixes changed because the data contradicted the first idea:

| First idea | What the data showed | Final rule |
|---|---|---|
| Use revenue ÷ *recorded* price as the second unit witness | India 2021 rows have price ×10 **and** units ÷10; revenue is in true USD. `inventory_stockouts.Shipped_Units` confirmed the true units | Revenue ÷ *clean* price, plus the stockout file as a third witness |
| One "price deviates" bucket | Europe Jan–Mar 2022 prices are exactly 0.89× (recorded in EUR) | Separate EUR issue type |
| Infer missing Region from (SKU, customer, channel) | Left 66 rows ambiguous | Pick the (SKU, customer) region whose month is still empty: 736 of 737 resolved |
| LatAm ERP migration = missing rows | Rows exist but units and revenue are blank | Flag as ERP gap (unknown, not zero) |
| Lost accounts = series that stop | Series continue with recorded zeros for 10–15 months | Detect long zero runs vs the ordering cycle; forecast 0 |
| A fixed 6-month linear launch ramp | 30 historical launch series show a measurable curve | Ramp and predecessor fade are learned from history |
| Structural break = 40% change in 12-month mean | Fired on almost every series (COVID, noise) | Add a significance test and exclude disruption windows |

## What the author decided
- To treat a recorded zero as "no order" and a missing row as unknown (rule 3), everywhere.
- To evaluate the backtest against unconstrained demand, not shipments (rule 7).
- To keep real events (COVID, chip shortage, strike, early buying, one-off orders) in the history and
  model them, while fixing data errors. The register marks each point `error`, `event` or `master-data`.
- Which experiments to keep: only changes that lower mean WAPE over two backtest origins
  (`outputs/experiments.csv`).
- To report the remaining bias honestly instead of tuning it away on the test origins.

## How to check the work
`python -m ctower.pipeline` rebuilds every number from the raw files and `pytest -q` checks the rules,
the leakage guard and the submission contract. The dashboard reads only `outputs/`.
