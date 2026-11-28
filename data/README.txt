Put the competition CSVs here (they are git-ignored):
train.csv, test.csv, macro_indicators.csv, sku_master.csv, events_calendar.csv,
inventory_stockouts.csv, sample_submission.csv
Then run: python -m ctower.pipeline
The dashboard reads only outputs/, so it runs without this folder.
