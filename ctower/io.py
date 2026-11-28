"""Raw loaders: everything is read as str so no value is coerced silently."""
import pandas as pd

from .config import DATA


def read_raw(name):
    return pd.read_csv(DATA / f"{name}.csv", dtype=str, keep_default_na=False)
