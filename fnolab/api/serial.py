"""One place that turns pandas/numpy values into JSON-safe ones.

NaN, inf and NaT become null. Timestamps become naive ISO strings (the data is IST
wall-clock time; the browser must not shift it), dates lose their 00:00:00.
"""
from __future__ import annotations

import math
from datetime import date, datetime

import numpy as np
import pandas as pd


def clean(x):
    if x is None or isinstance(x, (str, bool)):
        return x
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else None
    if x is pd.NaT:
        return None
    if isinstance(x, (pd.Timestamp, datetime)):
        if pd.isna(x):
            return None
        s = pd.Timestamp(x).strftime("%Y-%m-%dT%H:%M:%S")
        return s[:10] if s.endswith("T00:00:00") else s
    if isinstance(x, date):
        return x.isoformat()
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return [clean(v) for v in x.tolist()]
    if isinstance(x, pd.DataFrame):
        return records(x)
    if isinstance(x, pd.Series):
        return [clean(v) for v in x.tolist()]
    try:
        if pd.isna(x):
            return None
    except (TypeError, ValueError):
        pass
    return str(x)


def records(df: pd.DataFrame) -> list[dict]:
    cols = [str(c) for c in df.columns]
    return [dict(zip(cols, (clean(v) for v in row))) for row in df.itertuples(index=False, name=None)]


def findings(items) -> list[dict]:
    """Accept (level, headline, rule) tuples or dicts."""
    return [i if isinstance(i, dict) else {"level": i[0], "headline": i[1], "rule": i[2]} for i in items]
