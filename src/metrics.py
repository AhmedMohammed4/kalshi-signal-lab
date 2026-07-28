"""
Pure metric functions. No side effects, no I/O.
All functions are typed and operate on numpy arrays or scalars.
"""

from __future__ import annotations

import math

import numpy as np


def brier_score(p: np.ndarray, y: np.ndarray) -> float:
    """
    Mean squared error between predicted probabilities and binary outcomes.

    Parameters
    ----------
    p : array of floats in [0, 1]
    y : array of 0/1 outcomes

    Returns
    -------
    float
        Brier score (lower is better; perfect = 0, naive = 0.25).
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.mean((p - y) ** 2))


def log_loss(p: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> float:
    """
    Binary cross-entropy loss.

    Parameters
    ----------
    p : array of floats in [0, 1]
    y : array of 0/1 outcomes
    eps : clipping epsilon to avoid log(0)

    Returns
    -------
    float
        Log loss (lower is better; perfect = 0).
    """
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_curve(
    p: np.ndarray, y: np.ndarray, n_bins: int = 10
) -> list[dict]:
    """
    Bin predictions into equal-width bins and compute calibration stats.

    Returns
    -------
    list of dicts with keys: bin_lower, bin_upper, count, mean_pred, mean_outcome, bias
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    result = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        count = int(mask.sum())
        if count == 0:
            result.append(
                {
                    "bin_lower": lo,
                    "bin_upper": hi,
                    "count": 0,
                    "mean_pred": float("nan"),
                    "mean_outcome": float("nan"),
                    "bias": float("nan"),
                }
            )
        else:
            mp = float(np.mean(p[mask]))
            mo = float(np.mean(y[mask]))
            result.append(
                {
                    "bin_lower": lo,
                    "bin_upper": hi,
                    "count": count,
                    "mean_pred": mp,
                    "mean_outcome": mo,
                    "bias": mo - mp,  # positive = market underpriced YES
                }
            )
    return result


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """
    Expected Calibration Error: weighted average absolute bias across bins.
    """
    curve = reliability_curve(p, y, n_bins)
    n = len(p)
    total = 0.0
    for b in curve:
        if b["count"] > 0 and not math.isnan(b["bias"]):
            total += (b["count"] / n) * abs(b["bias"])
    return total


def mce(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """
    Max Calibration Error: worst-bin absolute bias.
    """
    curve = reliability_curve(p, y, n_bins)
    biases = [abs(b["bias"]) for b in curve if b["count"] > 0 and not math.isnan(b["bias"])]
    return max(biases) if biases else float("nan")


def ev_yes(q: float, p: float) -> float:
    """
    Expected value of buying YES at price p given model probability q.

    EV = q - p
    """
    return q - p


def ev_no(q: float, p: float) -> float:
    """
    Expected value of buying NO at price (1-p) given model probability q.

    EV = p - q
    """
    return p - q


def kelly_yes(q: float, p: float) -> float:
    """
    Kelly fraction of bankroll for a YES bet.

    f* = (q - p) / (1 - p)
    Returns 0 if q <= p (no edge).
    """
    if q <= p or p >= 1.0:
        return 0.0
    return (q - p) / (1.0 - p)


def kelly_no(q: float, p: float) -> float:
    """
    Kelly fraction of bankroll for a NO bet.

    f* = (p - q) / p
    Returns 0 if q >= p (no edge).
    """
    if q >= p or p <= 0.0:
        return 0.0
    return (p - q) / p


def kalshi_fee(contracts: int, price: float, fee_coef: float = 0.07) -> float:
    """
    Kalshi entry fee, rounded up to the nearest cent.

    fee = ceil_to_cent( fee_coef * C * P * (1 - P) )

    Parameters
    ----------
    contracts : int
        Number of contracts purchased.
    price : float
        Per-contract price (0-1). YES bets use p; NO bets use 1-p.
    fee_coef : float
        Fee coefficient (default 0.07 = 7%).

    Returns
    -------
    float
        Fee in dollars, rounded up to nearest $0.01.
    """
    raw = fee_coef * contracts * price * (1.0 - price)
    return math.ceil(raw * 100) / 100.0


def sharpe(returns: np.ndarray) -> float:
    """
    Per-bet Sharpe ratio: mean / std * sqrt(N).

    Returns nan if fewer than 2 observations or zero std.
    """
    returns = np.asarray(returns, dtype=float)
    n = len(returns)
    if n < 2:
        return float("nan")
    std = float(np.std(returns, ddof=1))
    if std <= 0.0 or np.isclose(std, 0.0, atol=1e-12):
        return float("nan")
    return float(np.mean(returns) / std * math.sqrt(n))


def max_drawdown(bankroll_curve: np.ndarray) -> float:
    """
    Maximum peak-to-trough drawdown over a bankroll time series.

    max_t( (running_max - bankroll_t) / running_max )

    Returns 0 if curve is monotonically non-decreasing.
    """
    curve = np.asarray(bankroll_curve, dtype=float)
    if len(curve) == 0:
        return 0.0
    running_max = np.maximum.accumulate(curve)
    drawdowns = np.where(running_max > 0, (running_max - curve) / running_max, 0.0)
    return float(np.max(drawdowns))
