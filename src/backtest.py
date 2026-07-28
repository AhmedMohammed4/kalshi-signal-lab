"""
Backtest: EV-based bet selection, Kalshi fee model, flat and Kelly sizing,
baselines, and performance metrics.

All results reported gross and net of fees.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import (
    ev_no,
    ev_yes,
    kalshi_fee,
    kelly_no,
    kelly_yes,
    max_drawdown,
    sharpe,
)

log = logging.getLogger(__name__)


def _load_config() -> dict:
    import yaml
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------
# Core bet-level logic
# ------------------------------------------------------------------

def _decide_bet(p: float, q: float, tau: float) -> str | None:
    """Return 'yes', 'no', or None based on edge threshold tau."""
    if ev_yes(q, p) > tau:
        return "yes"
    if ev_no(q, p) > tau:
        return "no"
    return None


def _gross_pnl(side: str, price: float, outcome: int) -> float:
    """
    Realized gross P&L for 1 contract.

    Parameters
    ----------
    price : float
        Price paid per contract (YES price = p, NO price = 1-p).
    outcome : int
        1 if YES settled, 0 if NO settled.

    For both sides, the contract pays $1 if the betted side wins, $0 otherwise.
    Gross P&L = (1 - price) if win, else -price.
    """
    win = (side == "yes" and outcome == 1) or (side == "no" and outcome == 0)
    return (1.0 - price) if win else -price


def _run_strategy(
    test_df: pd.DataFrame,
    q_col: str,
    tau: float,
    kelly_frac: float,
    fee_coef: float,
    bankroll_start: float,
    flat_stake: float,
    rng: np.random.Generator,
    mode: str = "signal",  # "signal" | "bet_all" | "random" | "favorite"
) -> dict:
    """
    Run one backtest pass on test_df (sorted by close_time).

    Returns dict of performance metrics + per-bet ledger as list.
    """
    bankroll = bankroll_start
    flat_bankroll = bankroll_start

    kelly_curve = [bankroll_start]
    flat_curve = [flat_stake]

    ledger: list[dict] = []

    for _, row in test_df.iterrows():
        p = float(row["market_prob"])
        y = int(row["outcome"])
        q = float(row[q_col]) if q_col in test_df.columns else p

        # Determine side
        if mode == "signal":
            side = _decide_bet(p, q, tau)
        elif mode == "bet_all":
            side = "yes"  # always bet yes at market price (EV=0 gross)
        elif mode == "random":
            side = rng.choice(["yes", "no"])
        elif mode == "favorite":
            side = "yes" if p >= 0.5 else "no"
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if side is None:
            continue

        price = p if side == "yes" else (1.0 - p)

        # --- Kelly sizing ---
        if mode == "signal":
            f_star = kelly_yes(q, p) if side == "yes" else kelly_no(q, p)
        else:
            # For baselines use a fixed small fraction (equivalent to flat)
            f_star = flat_stake / bankroll_start

        stake_frac = kelly_frac * max(f_star, 0.0)
        k_stake = stake_frac * bankroll
        k_contracts = int(k_stake / price) if price > 0 else 0
        if k_contracts < 1:
            k_contracts = 0

        # --- Flat sizing ---
        f_stake = min(flat_stake, flat_bankroll)
        f_contracts = int(f_stake / price) if price > 0 else 0
        if f_contracts < 1:
            f_contracts = 0

        # Kelly P&L
        if k_contracts > 0:
            gross_k = _gross_pnl(side, price, y) * k_contracts
            fee_k = kalshi_fee(k_contracts, price, fee_coef)
            net_k = gross_k - fee_k
        else:
            gross_k = fee_k = net_k = 0.0

        # Flat P&L
        if f_contracts > 0:
            gross_f = _gross_pnl(side, price, y) * f_contracts
            fee_f = kalshi_fee(f_contracts, price, fee_coef)
            net_f = gross_f - fee_f
        else:
            gross_f = fee_f = net_f = 0.0

        bankroll = max(bankroll + net_k, 0.0)
        flat_bankroll = max(flat_bankroll + net_f, 0.0)

        kelly_curve.append(bankroll)
        flat_curve.append(flat_bankroll)

        if k_contracts > 0 or f_contracts > 0:
            ledger.append(
                {
                    "ticker": row["ticker"],
                    "close_time": row["close_time"],
                    "side": side,
                    "p": p,
                    "q": q,
                    "edge": abs(q - p),
                    "price": price,
                    "outcome": y,
                    "kelly_contracts": k_contracts,
                    "kelly_gross": gross_k,
                    "kelly_fee": fee_k,
                    "kelly_net": net_k,
                    "flat_contracts": f_contracts,
                    "flat_gross": gross_f,
                    "flat_fee": fee_f,
                    "flat_net": net_f,
                }
            )

    # Compute metrics
    def _metrics(pnls: list[float], staked: list[float], curve: list[float], label: str) -> dict:
        if not pnls:
            return {
                f"{label}_n_bets": 0,
                f"{label}_total_pnl": 0.0,
                f"{label}_total_staked": 0.0,
                f"{label}_roi": float("nan"),
                f"{label}_hit_rate": float("nan"),
                f"{label}_sharpe": float("nan"),
                f"{label}_max_drawdown": 0.0,
                f"{label}_final_bankroll_multiple": 1.0,
            }
        arr = np.array(pnls)
        stk = np.array(staked)
        wins = (arr > 0).sum()
        total_pnl = float(arr.sum())
        total_staked = float(stk.sum())
        return {
            f"{label}_n_bets": len(pnls),
            f"{label}_total_pnl": total_pnl,
            f"{label}_total_staked": total_staked,
            f"{label}_roi": total_pnl / total_staked if total_staked > 0 else float("nan"),
            f"{label}_hit_rate": float(wins / len(pnls)),
            f"{label}_sharpe": sharpe(arr / stk) if total_staked > 0 else float("nan"),
            f"{label}_max_drawdown": max_drawdown(np.array(curve)),
            f"{label}_final_bankroll_multiple": curve[-1] / bankroll_start if curve else 1.0,
        }

    k_pnls = [r["kelly_net"] for r in ledger if r["kelly_contracts"] > 0]
    k_staked = [r["price"] * r["kelly_contracts"] for r in ledger if r["kelly_contracts"] > 0]
    f_pnls = [r["flat_net"] for r in ledger if r["flat_contracts"] > 0]
    f_staked = [r["price"] * r["flat_contracts"] for r in ledger if r["flat_contracts"] > 0]

    k_gross_pnls = [r["kelly_gross"] for r in ledger if r["kelly_contracts"] > 0]
    f_gross_pnls = [r["flat_gross"] for r in ledger if r["flat_contracts"] > 0]

    metrics = {}
    metrics.update(_metrics(k_pnls, k_staked, kelly_curve, "kelly_net"))
    metrics.update(_metrics(k_gross_pnls, k_staked, kelly_curve, "kelly_gross"))
    metrics.update(_metrics(f_pnls, f_staked, flat_curve, "flat_net"))
    metrics.update(_metrics(f_gross_pnls, f_staked, flat_curve, "flat_gross"))
    metrics["kelly_curve"] = kelly_curve
    metrics["flat_curve"] = flat_curve
    metrics["ledger"] = ledger

    return metrics


# ------------------------------------------------------------------
# Main backtest entry point
# ------------------------------------------------------------------

def run_backtest(cfg: dict | None = None) -> dict:
    if cfg is None:
        cfg = _load_config()

    import yaml
    seed = cfg["run"]["seed"]
    rng = np.random.default_rng(seed)

    signal_method = cfg["signal"]["method"]
    q_col = f"q_{signal_method}"

    tau = cfg["backtest"]["edge_threshold"]
    kelly_frac = cfg["backtest"]["kelly_fraction"]
    fee_coef = cfg["backtest"]["fee_coef"]
    bankroll_start = cfg["backtest"]["bankroll_start"]
    flat_stake = cfg["backtest"]["flat_stake"]

    sig_path = ROOT / "data" / "processed" / "dataset_with_signal.parquet"
    df = pd.read_parquet(sig_path)
    test_df = df[df["split"] == "test"].sort_values("close_time").reset_index(drop=True)

    log.info("Backtesting on %d test markets with q_col=%s tau=%.3f", len(test_df), q_col, tau)

    # Main signal strategy
    signal_results = _run_strategy(
        test_df, q_col, tau, kelly_frac, fee_coef, bankroll_start, flat_stake,
        rng=np.random.default_rng(seed), mode="signal",
    )

    # Baseline 1: bet every market at market price (no signal)
    bet_all_results = _run_strategy(
        test_df, q_col, tau=0.0, kelly_frac=kelly_frac, fee_coef=fee_coef,
        bankroll_start=bankroll_start, flat_stake=flat_stake,
        rng=np.random.default_rng(seed), mode="bet_all",
    )

    # Baseline 2: random betting
    random_results = _run_strategy(
        test_df, q_col, tau=0.0, kelly_frac=kelly_frac, fee_coef=fee_coef,
        bankroll_start=bankroll_start, flat_stake=flat_stake,
        rng=np.random.default_rng(seed), mode="random",
    )

    # Baseline 3: always favorite
    favorite_results = _run_strategy(
        test_df, q_col, tau=0.0, kelly_frac=kelly_frac, fee_coef=fee_coef,
        bankroll_start=bankroll_start, flat_stake=flat_stake,
        rng=np.random.default_rng(seed), mode="favorite",
    )

    all_results = {
        "signal": signal_results,
        "bet_all": bet_all_results,
        "random": random_results,
        "favorite": favorite_results,
    }

    _log_summary(all_results)
    _save_results(all_results, cfg, test_df, q_col)

    return all_results


def _log_summary(results: dict) -> None:
    header = f"{'Strategy':<12} {'N_bets':>7} {'ROI(net)':>10} {'Sharpe(net)':>12} {'HitRate':>9} {'MaxDD':>8}"
    log.info(header)
    log.info("-" * len(header))
    for name, r in results.items():
        n = r.get("kelly_net_n_bets", 0)
        roi = r.get("kelly_net_roi", float("nan"))
        sh = r.get("kelly_net_sharpe", float("nan"))
        hr = r.get("kelly_net_hit_rate", float("nan"))
        dd = r.get("kelly_net_max_drawdown", float("nan"))
        log.info(
            f"{name:<12} {n:>7d} {roi:>10.4f} {sh:>12.4f} {hr:>9.4f} {dd:>8.4f}"
        )


def _save_results(results: dict, cfg: dict, test_df: pd.DataFrame, q_col: str) -> None:
    out_dir = ROOT / cfg["run"]["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # Per-bet ledger CSV (signal strategy)
    ledger = results["signal"]["ledger"]
    if ledger:
        ledger_df = pd.DataFrame(ledger)
        ledger_df.to_csv(out_dir / "ledger.csv", index=False)
        log.info("Wrote ledger.csv (%d bets)", len(ledger_df))

    # Results comparison table CSV
    rows = []
    for name, r in results.items():
        rows.append(
            {
                "strategy": name,
                "n_bets": r.get("kelly_net_n_bets", 0),
                "total_pnl_gross": r.get("kelly_gross_total_pnl", float("nan")),
                "total_pnl_net": r.get("kelly_net_total_pnl", float("nan")),
                "total_staked": r.get("kelly_net_total_staked", float("nan")),
                "roi_gross": r.get("kelly_gross_roi", float("nan")),
                "roi_net": r.get("kelly_net_roi", float("nan")),
                "hit_rate": r.get("kelly_net_hit_rate", float("nan")),
                "sharpe_net": r.get("kelly_net_sharpe", float("nan")),
                "max_drawdown": r.get("kelly_net_max_drawdown", float("nan")),
                "final_bankroll_multiple": r.get("kelly_net_final_bankroll_multiple", 1.0),
                "flat_roi_gross": r.get("flat_gross_roi", float("nan")),
                "flat_roi_net": r.get("flat_net_roi", float("nan")),
            }
        )
    results_df = pd.DataFrame(rows)
    results_df.to_csv(out_dir / "results.csv", index=False)
    log.info("Wrote results.csv")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_backtest()
