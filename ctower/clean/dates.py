"""Month parsing for every date format seen in the raw files."""
import re

import numpy as np
import pandas as pd

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}

_PATTERNS = [
    (re.compile(r"^(\d{4})[-/](\d{1,2})(?:[-/]\d{1,2})?$"), lambda m: (m[1], m[2])),   # 2024-03, 2024/03, 2024-03-01
    (re.compile(r"^(\d{1,2})[-/](\d{4})$"), lambda m: (m[2], m[1])),                   # 03-2024, 03/2024
    (re.compile(r"^([A-Za-z]{3})[a-z]*[ -](\d{4})$"), lambda m: (m[2], MONTHS.get(m[1].lower()))),  # Mar 2024, Mar-2024
]


def parse_month(s):
    """Return 'YYYY-MM' or None. Does not range-check the year."""
    s = str(s).strip()
    for pat, f in _PATTERNS:
        m = pat.match(s)
        if m:
            y, mo = f(m)
            if mo is None:
                return None
            mo = int(mo)
            return f"{int(y):04d}-{mo:02d}" if 1 <= mo <= 12 else None
    return None


def month_index(ym):
    """'YYYY-MM' -> integer months since year 0 (vectorised for Series)."""
    if isinstance(ym, pd.Series):
        return ym.str[:4].astype(int) * 12 + ym.str[5:7].astype(int) - 1
    return int(ym[:4]) * 12 + int(ym[5:7]) - 1


def index_month(i):
    i = np.asarray(i)
    return [f"{a // 12:04d}-{a % 12 + 1:02d}" for a in i.ravel()] if i.ndim else f"{i // 12:04d}-{i % 12 + 1:02d}"


def month_range(a, b):
    return index_month(np.arange(month_index(a), month_index(b) + 1))
