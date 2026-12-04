"""Number formatting used in server-generated sentences."""
from __future__ import annotations

import math


def inr(x, decimals: int = 0) -> str:
    """Rupees with Indian digit grouping: ₹12,34,567."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    neg, x = x < 0, abs(float(x))
    s = f"{x:.{decimals}f}"
    whole, frac = (s.split(".") + [""])[:2]
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        whole = ",".join(parts + [tail])
    return ("−" if neg else "") + "₹" + whole + (("." + frac) if frac else "")


def num(x, d: int = 2, suffix: str = "") -> str:
    return "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:,.{d}f}{suffix}"
