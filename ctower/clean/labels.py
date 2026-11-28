"""Label standardisation: regions, channels, SKU IDs and fuzzy customer names."""
import difflib
import re

import pandas as pd

from ..config import CHANNEL_MAP, REGION_MAP


def _key(s):
    return s.astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)


def map_region(s):
    return _key(s).map(REGION_MAP)


def map_channel(s):
    return _key(s).map(CHANNEL_MAP)


_SKU = re.compile(r"^([A-Z]{3})[^A-Z0-9]*(\d{1,3})$")


def norm_sku(s):
    """'pmp_023', 'CSS31', 'css-031' -> 'PMP-023', 'CSS-031', 'CSS-031'. Unparseable -> NaN."""
    def one(x):
        m = _SKU.match(str(x).strip().upper())
        return f"{m[1]}-{int(m[2]):03d}" if m else None
    return s.map(one)


def cust_key(name):
    """Normalised key: lower case, no 'inc' suffix, no punctuation, no spaces (fixes 'HeliosAuto Parts')."""
    k = str(name).lower().strip()
    k = re.sub(r"\binc\b\.?$", "", k)
    return re.sub(r"[^a-z0-9]", "", k)


def canon_customers(names, min_rows=1000, cutoff=0.8):
    """Map every raw customer name to a canonical one (names with >= min_rows rows).
    Returns dict raw -> canonical (None when no match)."""
    vc = names.value_counts()
    canon = list(vc[vc >= min_rows].index)
    keys = {cust_key(c): c for c in canon}
    out = {}
    for raw in vc.index:
        k = cust_key(raw)
        if k in keys:
            out[raw] = keys[k]
            continue
        hit = difflib.get_close_matches(k, list(keys), n=1, cutoff=cutoff)
        out[raw] = keys[hit[0]] if hit else None
    return out
