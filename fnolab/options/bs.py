"""Black-76 pricing, implied volatility and Greeks (vectorised over strikes)."""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

SQRT2PI = np.sqrt(2 * np.pi)


def price(F, K, T, sigma, is_call):
    """Undiscounted Black-76 price on forward F. Discounting is ignored: at index-option
    tenors of days to weeks it moves the price by well under the bid-ask spread."""
    F, K, sigma = np.asarray(F, float), np.asarray(K, float), np.asarray(sigma, float)
    T = np.maximum(T, 1e-9)
    sd = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = np.log(F / K) / sd + sd / 2
    d2 = d1 - sd
    call = F * ndtr(d1) - K * ndtr(d2)
    return np.where(is_call, call, call - (F - K))


def implied_vol(px, F, K, T, is_call, lo=0.005, hi=5.0, iters=60):
    """Bisection IV. Returns NaN where the price is below intrinsic or missing."""
    px, K = np.asarray(px, float), np.asarray(K, float)
    is_call = np.broadcast_to(np.asarray(is_call, bool), K.shape)
    intrinsic = np.where(is_call, np.maximum(F - K, 0), np.maximum(K - F, 0))
    bad = ~np.isfinite(px) | (px <= intrinsic + 1e-9) | (px <= 0)
    a = np.full(K.shape, lo)
    b = np.full(K.shape, hi)
    for _ in range(iters):
        m = (a + b) / 2
        too_low = price(F, K, T, m, is_call) < px
        a = np.where(too_low, m, a)
        b = np.where(too_low, b, m)
    iv = (a + b) / 2
    iv[bad | (iv > hi - 1e-3)] = np.nan
    return iv


def greeks(F, K, T, sigma, is_call):
    """delta, gamma, theta (per calendar day), vega (per 1 vol point)."""
    F, K, sigma = np.asarray(F, float), np.asarray(K, float), np.asarray(sigma, float)
    T = np.maximum(T, 1e-9)
    sd = sigma * np.sqrt(T)
    d1 = np.log(F / K) / sd + sd / 2
    pdf = np.exp(-d1 * d1 / 2) / SQRT2PI
    delta = np.where(is_call, ndtr(d1), ndtr(d1) - 1)
    gamma = pdf / (F * sd)
    vega = F * pdf * np.sqrt(T) / 100
    theta = -(F * pdf * sigma) / (2 * np.sqrt(T)) / 365
    return delta, gamma, theta, vega


def forward_from_parity(strikes, call_px, put_px, spot):
    """Forward implied by put-call parity at the strike nearest spot that has both prices."""
    strikes = np.asarray(strikes, float)
    ok = np.isfinite(call_px) & np.isfinite(put_px)
    if not ok.any():
        return float(spot)
    idx = np.where(ok)[0]
    j = idx[np.argmin(np.abs(strikes[idx] - spot))]
    return float(strikes[j] + call_px[j] - put_px[j])
