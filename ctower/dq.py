"""Data-quality log: every fix in the pipeline is recorded here, then written as CSV + JSON."""
import json

import pandas as pd


class DQLog:
    def __init__(self):
        self.rows = []

    def log(self, file, issue, rows_affected, action, example="", category="error"):
        n = int(rows_affected)
        if n:
            self.rows.append(dict(file=file, issue=issue, rows_affected=n, action=action,
                                  example=str(example)[:200], category=category))
        return n

    def frame(self):
        return pd.DataFrame(self.rows, columns=["file", "issue", "rows_affected", "action", "example", "category"])

    def write(self, out_dir):
        df = self.frame()
        df.to_csv(out_dir / "dq_report.csv", index=False)
        (out_dir / "dq_report.json").write_text(json.dumps(df.to_dict("records"), indent=1))
        return df


def example(df, mask, cols=None, n=1):
    """First matching row as a compact 'k=v' string for the DQ report."""
    sub = df.loc[mask, cols] if cols else df.loc[mask]
    if sub.empty:
        return ""
    return "; ".join(f"{k}={v}" for k, v in sub.iloc[0].items())
