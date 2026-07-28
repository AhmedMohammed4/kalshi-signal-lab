"""
CLI pipeline runner.

Usage:
    python scripts/run_pipeline.py collect
    python scripts/run_pipeline.py build
    python scripts/run_pipeline.py analyze
    python scripts/run_pipeline.py backtest
    python scripts/run_pipeline.py all
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("pipeline")


def _load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def _seed(cfg: dict) -> None:
    import numpy as np
    np.random.seed(cfg["run"]["seed"])


def cmd_collect(cfg: dict) -> None:
    log.info("=== COLLECT ===")
    from src.collect import collect
    collect(cfg)


def cmd_build(cfg: dict) -> None:
    log.info("=== BUILD DATASET ===")
    from src.build_dataset import build
    build(cfg)


def cmd_analyze(cfg: dict) -> dict:
    log.info("=== CALIBRATION ANALYSIS ===")
    from src.calibration import analyze
    cal_results = analyze(cfg)

    log.info("=== SIGNAL FIT ===")
    from src.signal import fit_and_predict
    fit_and_predict(cfg)

    return cal_results


def cmd_backtest(cfg: dict, cal_results: dict | None = None) -> dict:
    log.info("=== BACKTEST ===")
    from src.backtest import run_backtest
    bt_results = run_backtest(cfg)

    log.info("=== PLOTS ===")
    from src.plots import generate_all

    if cal_results is None:
        from src.calibration import analyze
        cal_results = analyze(cfg)

    generate_all(cal_results, bt_results, cfg)

    _write_summary(cfg, cal_results, bt_results)

    return bt_results


def _write_summary(cfg: dict, cal_results: dict, bt_results: dict) -> None:
    out_dir = ROOT / cfg["run"]["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    dataset_path = ROOT / "data" / "processed" / "dataset.parquet"
    df = pd.read_parquet(dataset_path)

    n_total = len(df)
    n_train = (df["split"] == "train").sum()
    n_test = (df["split"] == "test").sum()
    date_min = str(df["close_time"].min())[:10]
    date_max = str(df["close_time"].max())[:10]
    base_rate = float(df["outcome"].mean())

    train_cal = cal_results.get("train", {})
    test_cal = cal_results.get("test", {})

    sig = bt_results.get("signal", {})
    bal = bt_results.get("bet_all", {})
    rnd = bt_results.get("random", {})
    fav = bt_results.get("favorite", {})

    def _fmt(v, fmt=".4f"):
        try:
            return format(float(v), fmt)
        except (TypeError, ValueError):
            return "N/A"

    summary = textwrap.dedent(f"""
    # Kalshi Signal Lab - Results Summary

    ## Dataset
    - Series: {cfg["data"]["series_tickers"]}
    - Total markets: {n_total} (train: {n_train}, test: {n_test})
    - Date range: {date_min} to {date_max}
    - Base rate YES: {_fmt(base_rate)}
    - Lead time: {cfg["data"]["lead_time_hours"]} hours

    ## Calibration (market_prob vs outcome)
    ### Train split
    - Brier: {_fmt(train_cal.get("brier"))}
    - Log loss: {_fmt(train_cal.get("log_loss"))}
    - ECE: {_fmt(train_cal.get("ece"))}
    - MCE: {_fmt(train_cal.get("mce"))}

    ### Test split
    - Brier: {_fmt(test_cal.get("brier"))}
    - Log loss: {_fmt(test_cal.get("log_loss"))}
    - ECE: {_fmt(test_cal.get("ece"))}
    - MCE: {_fmt(test_cal.get("mce"))}

    ## Backtest (Kelly sizing, test split)
    Signal method: {cfg["signal"]["method"]} | tau: {cfg["backtest"]["edge_threshold"]} | kelly_frac: {cfg["backtest"]["kelly_fraction"]}

    | Strategy  | N bets | ROI gross | ROI net | Hit rate | Sharpe (net) | Max DD |
    |-----------|--------|-----------|---------|----------|--------------|--------|
    | signal    | {sig.get("kelly_net_n_bets", 0)} | {_fmt(sig.get("kelly_gross_roi"))} | {_fmt(sig.get("kelly_net_roi"))} | {_fmt(sig.get("kelly_net_hit_rate"))} | {_fmt(sig.get("kelly_net_sharpe"))} | {_fmt(sig.get("kelly_net_max_drawdown"))} |
    | bet_all   | {bal.get("kelly_net_n_bets", 0)} | {_fmt(bal.get("kelly_gross_roi"))} | {_fmt(bal.get("kelly_net_roi"))} | {_fmt(bal.get("kelly_net_hit_rate"))} | {_fmt(bal.get("kelly_net_sharpe"))} | {_fmt(bal.get("kelly_net_max_drawdown"))} |
    | random    | {rnd.get("kelly_net_n_bets", 0)} | {_fmt(rnd.get("kelly_gross_roi"))} | {_fmt(rnd.get("kelly_net_roi"))} | {_fmt(rnd.get("kelly_net_hit_rate"))} | {_fmt(rnd.get("kelly_net_sharpe"))} | {_fmt(rnd.get("kelly_net_max_drawdown"))} |
    | favorite  | {fav.get("kelly_net_n_bets", 0)} | {_fmt(fav.get("kelly_gross_roi"))} | {_fmt(fav.get("kelly_net_roi"))} | {_fmt(fav.get("kelly_net_hit_rate"))} | {_fmt(fav.get("kelly_net_sharpe"))} | {_fmt(fav.get("kelly_net_max_drawdown"))} |

    Final bankroll multiple (signal Kelly): {_fmt(sig.get("kelly_net_final_bankroll_multiple"))}x

    ## Config snapshot
    - fee_coef: {cfg["backtest"]["fee_coef"]}
    - flat_stake: {cfg["backtest"]["flat_stake"]}
    - bankroll_start: {cfg["backtest"]["bankroll_start"]}
    - seed: {cfg["run"]["seed"]}
    """).strip()

    out_path = out_dir / "summary.md"
    with open(out_path, "w") as f:
        f.write(summary)
    log.info("Wrote %s", out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kalshi signal pipeline")
    parser.add_argument(
        "command",
        choices=["collect", "build", "analyze", "backtest", "all"],
        help="Pipeline stage to run",
    )
    args = parser.parse_args()
    cfg = _load_config()
    _seed(cfg)

    if args.command == "collect":
        cmd_collect(cfg)
    elif args.command == "build":
        cmd_build(cfg)
    elif args.command == "analyze":
        cmd_analyze(cfg)
    elif args.command == "backtest":
        cmd_backtest(cfg)
    elif args.command == "all":
        cmd_collect(cfg)
        cmd_build(cfg)
        cal_results = cmd_analyze(cfg)
        cmd_backtest(cfg, cal_results)

    log.info("Done.")


if __name__ == "__main__":
    main()
