"""Paths, constants, label maps and the event/price tables used across the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"

HIST_START, HIST_END = "2019-01", "2026-10"
FC_START, FC_END = "2026-11", "2028-05"
HORIZON = 19

REGIONS = ["North America", "Europe", "Asia Pacific", "India", "Latin America", "Middle East & Africa"]
CHANNELS = ["Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"]

# keys are lower-case, whitespace-collapsed
REGION_MAP = {
    "north america": "North America", "n. america": "North America", "na": "North America",
    "europe": "Europe", "eu": "Europe",
    "asia pacific": "Asia Pacific", "asia-pacific": "Asia Pacific", "apac": "Asia Pacific",
    "india": "India",
    "latin america": "Latin America", "latin-america": "Latin America", "latam": "Latin America",
    "middle east & africa": "Middle East & Africa", "middle east and africa": "Middle East & Africa",
    "me&a": "Middle East & Africa", "mea": "Middle East & Africa",
}
CHANNEL_MAP = {
    "direct oem": "Direct OEM", "direct-oem": "Direct OEM", "oem direct": "Direct OEM",
    "tier-1 distributor": "Tier-1 Distributor", "tier 1 distributor": "Tier-1 Distributor",
    "t1 distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket", "after-market": "Aftermarket",
    "export": "Export",
}

SURCHARGE = {"start": "2022-07", "end": "2022-12", "factor": 1.06}
INDIA_FX_ERROR_YEAR = "2021"  # India prices recorded x10 in 2021 (verified in profiling)

import os
LGB_THREADS = min(8, os.cpu_count() or 2)  # plan assumed 2 cores; use what the machine has
SEED = 42
