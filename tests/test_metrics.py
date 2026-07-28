"""Unit tests for src/metrics.py pure functions."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import (
    brier_score,
    ev_no,
    ev_yes,
    kalshi_fee,
    kelly_no,
    kelly_yes,
    log_loss,
    max_drawdown,
    sharpe,
    ece,
    mce,
    reliability_curve,
)


# ------------------------------------------------------------------
# Brier score
# ------------------------------------------------------------------

def test_brier_constant_p_vs_all_yes():
    p = np.array([0.5] * 4)
    y = np.array([1, 1, 1, 1])
    assert math.isclose(brier_score(p, y), 0.25, abs_tol=1e-9)


def test_brier_balanced():
    p = np.array([0.5] * 4)
    y = np.array([1, 0, 1, 0])
    assert math.isclose(brier_score(p, y), 0.25, abs_tol=1e-9)


def test_brier_perfect():
    p = np.array([1.0, 0.0, 1.0])
    y = np.array([1, 0, 1])
    assert math.isclose(brier_score(p, y), 0.0, abs_tol=1e-9)


def test_brier_worst():
    p = np.array([0.0, 1.0])
    y = np.array([1, 0])
    assert math.isclose(brier_score(p, y), 1.0, abs_tol=1e-9)


# ------------------------------------------------------------------
# Kelly fractions
# ------------------------------------------------------------------

def test_kelly_yes_known():
    # (0.6 - 0.5) / (1 - 0.5) = 0.2
    result = kelly_yes(q=0.6, p=0.5)
    assert math.isclose(result, 0.2, abs_tol=1e-9)


def test_kelly_no_known():
    # (0.5 - 0.4) / 0.5 = 0.2
    result = kelly_no(q=0.4, p=0.5)
    assert math.isclose(result, 0.2, abs_tol=1e-9)


def test_kelly_yes_no_edge():
    assert kelly_yes(q=0.5, p=0.5) == 0.0
    assert kelly_yes(q=0.3, p=0.5) == 0.0


def test_kelly_no_no_edge():
    assert kelly_no(q=0.5, p=0.5) == 0.0
    assert kelly_no(q=0.7, p=0.5) == 0.0


# ------------------------------------------------------------------
# EV
# ------------------------------------------------------------------

def test_ev_yes():
    assert math.isclose(ev_yes(0.7, 0.5), 0.2, abs_tol=1e-9)
    assert math.isclose(ev_yes(0.5, 0.5), 0.0, abs_tol=1e-9)
    assert math.isclose(ev_yes(0.3, 0.5), -0.2, abs_tol=1e-9)


def test_ev_no():
    assert math.isclose(ev_no(0.3, 0.5), 0.2, abs_tol=1e-9)
    assert math.isclose(ev_no(0.5, 0.5), 0.0, abs_tol=1e-9)
    assert math.isclose(ev_no(0.7, 0.5), -0.2, abs_tol=1e-9)


# ------------------------------------------------------------------
# Kalshi fee
# ------------------------------------------------------------------

def test_kalshi_fee_known():
    # fee_coef * C * P * (1-P) = 0.07 * 1 * 0.5 * 0.5 = 0.0175 -> ceil to 0.02
    result = kalshi_fee(contracts=1, price=0.5, fee_coef=0.07)
    assert math.isclose(result, 0.02, abs_tol=1e-9)


def test_kalshi_fee_zero_contracts():
    assert kalshi_fee(contracts=0, price=0.5, fee_coef=0.07) == 0.0


def test_kalshi_fee_exact_cent():
    # 0.07 * 2 * 0.5 * 0.5 = 0.035 -> ceil to 0.04
    result = kalshi_fee(contracts=2, price=0.5, fee_coef=0.07)
    assert math.isclose(result, 0.04, abs_tol=1e-9)


def test_kalshi_fee_larger():
    # 0.07 * 10 * 0.3 * 0.7 = 0.147 -> ceil to 0.15
    result = kalshi_fee(contracts=10, price=0.3, fee_coef=0.07)
    assert math.isclose(result, 0.15, abs_tol=1e-9)


# ------------------------------------------------------------------
# Max drawdown
# ------------------------------------------------------------------

def test_max_drawdown_known():
    # 100 -> 90 -> 80 -> 95: peak=100, trough=80, dd=0.20
    curve = np.array([100.0, 90.0, 80.0, 95.0])
    result = max_drawdown(curve)
    assert math.isclose(result, 0.20, abs_tol=1e-9)


def test_max_drawdown_monotone_up():
    curve = np.array([100.0, 110.0, 120.0])
    assert max_drawdown(curve) == 0.0


def test_max_drawdown_empty():
    assert max_drawdown(np.array([])) == 0.0


def test_max_drawdown_single():
    assert max_drawdown(np.array([100.0])) == 0.0


# ------------------------------------------------------------------
# Sharpe
# ------------------------------------------------------------------

def test_sharpe_known():
    returns = np.array([0.1, 0.2, -0.1, 0.3])
    mean = np.mean(returns)
    std = np.std(returns, ddof=1)
    expected = mean / std * math.sqrt(4)
    result = sharpe(returns)
    assert math.isclose(result, expected, abs_tol=1e-9)


def test_sharpe_single_obs():
    assert math.isnan(sharpe(np.array([0.1])))


def test_sharpe_zero_std():
    assert math.isnan(sharpe(np.array([0.1, 0.1, 0.1])))


# ------------------------------------------------------------------
# Reliability curve
# ------------------------------------------------------------------

def test_reliability_curve_length():
    p = np.linspace(0.0, 1.0, 100)
    y = (p > 0.5).astype(float)
    curve = reliability_curve(p, y, n_bins=10)
    assert len(curve) == 10


def test_ece_range():
    p = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    y = np.array([0, 0, 1, 1, 1])
    val = ece(p, y, n_bins=5)
    assert 0.0 <= val <= 1.0


def test_mce_range():
    p = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    y = np.array([0, 0, 1, 1, 1])
    val = mce(p, y, n_bins=5)
    assert 0.0 <= val <= 1.0
