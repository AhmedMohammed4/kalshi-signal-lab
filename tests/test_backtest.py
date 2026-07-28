"""Unit tests for backtest logic."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest import _decide_bet, _gross_pnl, _run_strategy
from src.metrics import kalshi_fee


def _make_test_df(p_vals, q_vals, outcomes, q_col="q_isotonic"):
    """Build a minimal test DataFrame."""
    n = len(p_vals)
    return pd.DataFrame(
        {
            "ticker": [f"T{i}" for i in range(n)],
            "close_time": pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC"),
            "market_prob": p_vals,
            q_col: q_vals,
            "outcome": outcomes,
            "series_ticker": ["TEST"] * n,
        }
    )


# ------------------------------------------------------------------
# _decide_bet
# ------------------------------------------------------------------

def test_decide_bet_yes():
    assert _decide_bet(p=0.4, q=0.6, tau=0.05) == "yes"


def test_decide_bet_no():
    assert _decide_bet(p=0.6, q=0.4, tau=0.05) == "no"


def test_decide_bet_none_below_tau():
    assert _decide_bet(p=0.5, q=0.52, tau=0.05) is None


def test_decide_bet_exact_tau():
    # ev_yes = 0.05 which is NOT > 0.05
    assert _decide_bet(p=0.45, q=0.50, tau=0.05) is None


# ------------------------------------------------------------------
# _gross_pnl
# ------------------------------------------------------------------

def test_gross_pnl_yes_win():
    assert math.isclose(_gross_pnl("yes", 0.4, 1), 0.6, abs_tol=1e-9)


def test_gross_pnl_yes_lose():
    assert math.isclose(_gross_pnl("yes", 0.4, 0), -0.4, abs_tol=1e-9)


def test_gross_pnl_no_win():
    # NO at price 1-p=0.6, outcome=0 (NO wins) -> return p=0.4
    assert math.isclose(_gross_pnl("no", 0.6, 0), 0.4, abs_tol=1e-9)


def test_gross_pnl_no_lose():
    # NO at price 0.6, outcome=1 (YES wins) -> lose the price paid = 0.6
    assert math.isclose(_gross_pnl("no", 0.6, 1), -0.6, abs_tol=1e-9)


# ------------------------------------------------------------------
# _run_strategy: perfect signal -> positive P&L
# ------------------------------------------------------------------

def test_perfect_signal_positive_pnl():
    """If q perfectly predicts y (q=1 when y=1, q=0 when y=0), P&L should be strongly positive."""
    n = 20
    p = [0.5] * n
    y = [1 if i % 2 == 0 else 0 for i in range(n)]
    q = [1.0 if yi == 1 else 0.0 for yi in y]

    df = _make_test_df(p, q, y)
    rng = np.random.default_rng(42)
    results = _run_strategy(
        df, "q_isotonic", tau=0.01, kelly_frac=0.25, fee_coef=0.07,
        bankroll_start=1000.0, flat_stake=10.0, rng=rng, mode="signal",
    )
    assert results["kelly_net_total_pnl"] > 0, "Perfect signal should yield positive net P&L"
    assert results["flat_net_total_pnl"] > 0, "Perfect signal flat sizing should yield positive net P&L"


# ------------------------------------------------------------------
# _run_strategy: q == p -> no bets (edge = 0 < tau)
# ------------------------------------------------------------------

def test_no_edge_no_bets():
    """When q == p, EV = 0 everywhere, so no bet should exceed tau = 0.03."""
    n = 10
    p = [0.5] * n
    q = [0.5] * n
    y = [1, 0] * 5

    df = _make_test_df(p, q, y)
    rng = np.random.default_rng(42)
    results = _run_strategy(
        df, "q_isotonic", tau=0.03, kelly_frac=0.25, fee_coef=0.07,
        bankroll_start=1000.0, flat_stake=10.0, rng=rng, mode="signal",
    )
    assert results["kelly_net_n_bets"] == 0
    assert results["kelly_net_total_pnl"] == 0.0


# ------------------------------------------------------------------
# Bankroll never goes negative
# ------------------------------------------------------------------

def test_bankroll_never_negative():
    """Bankroll should never go below 0 regardless of losses."""
    n = 50
    rng_np = np.random.default_rng(0)
    p = rng_np.uniform(0.2, 0.8, n).tolist()
    # Adversarial: q always wrong
    q = [(pi + 0.4) % 1.0 for pi in p]
    y = rng_np.integers(0, 2, n).tolist()

    df = _make_test_df(p, q, y)
    rng = np.random.default_rng(42)
    results = _run_strategy(
        df, "q_isotonic", tau=0.0, kelly_frac=0.5, fee_coef=0.07,
        bankroll_start=100.0, flat_stake=5.0, rng=rng, mode="signal",
    )
    assert all(b >= 0.0 for b in results["kelly_curve"]), "Bankroll dipped below 0"


# ------------------------------------------------------------------
# Bankroll updates are order-dependent
# ------------------------------------------------------------------

def test_bankroll_order_dependent():
    """Reversing the order of bets should give a different bankroll path."""
    p = [0.4, 0.6, 0.3, 0.7]
    q = [0.9, 0.1, 0.9, 0.1]
    y = [1, 0, 1, 0]

    df_fwd = _make_test_df(p, q, y)
    df_rev = _make_test_df(p[::-1], q[::-1], y[::-1])

    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)

    res_fwd = _run_strategy(df_fwd, "q_isotonic", tau=0.0, kelly_frac=0.25, fee_coef=0.07,
                             bankroll_start=1000.0, flat_stake=10.0, rng=rng1, mode="signal")
    res_rev = _run_strategy(df_rev, "q_isotonic", tau=0.0, kelly_frac=0.25, fee_coef=0.07,
                             bankroll_start=1000.0, flat_stake=10.0, rng=rng2, mode="signal")

    # The final bankrolls will match due to same bets/outcomes but intermediate curves differ
    assert res_fwd["kelly_curve"] != res_rev["kelly_curve"], \
        "Order-reversed bet sequence should produce different bankroll path"
