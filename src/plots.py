"""
Generate all five required figures and save to figures/ directory.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import brier_score, ece, reliability_curve

log = logging.getLogger(__name__)

DPI = 150


def _load_config() -> dict:
    import yaml
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def generate_all(calibration_results: dict, backtest_results: dict, cfg: dict | None = None) -> None:
    if cfg is None:
        cfg = _load_config()
    fig_dir = ROOT / cfg["run"]["fig_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = ROOT / "data" / "processed" / "dataset_with_signal.parquet"
    df = pd.read_parquet(dataset_path)
    test_df = df[df["split"] == "test"]
    train_df = df[df["split"] == "train"]

    signal_method = cfg["signal"]["method"]
    q_col = f"q_{signal_method}"
    n_bins = cfg["signal"]["n_bins"]

    _plot_reliability_curve(test_df, calibration_results, n_bins, fig_dir)
    _plot_longshot_bias(calibration_results, fig_dir)
    _plot_equity_curves(backtest_results, cfg, fig_dir)
    _plot_edge_distribution(test_df, q_col, cfg, fig_dir)
    _plot_edge_vs_return(backtest_results, fig_dir)


def _plot_reliability_curve(test_df: pd.DataFrame, cal_results: dict, n_bins: int, fig_dir: Path) -> None:
    p = test_df["market_prob"].to_numpy(dtype=float)
    y = test_df["outcome"].to_numpy(dtype=float)

    curve = reliability_curve(p, y, n_bins)
    mean_preds = [b["mean_pred"] for b in curve if b["count"] > 0]
    mean_outcomes = [b["mean_outcome"] for b in curve if b["count"] > 0]
    counts = [b["count"] for b in curve if b["count"] > 0]

    brier = brier_score(p, y)
    ece_val = ece(p, y, n_bins)

    fig, ax = plt.subplots(figsize=(7, 7), dpi=DPI)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    sc = ax.scatter(mean_preds, mean_outcomes, c=counts, cmap="Blues", s=80, zorder=5,
                    edgecolors="gray", linewidths=0.5)
    ax.plot(mean_preds, mean_outcomes, "b-o", linewidth=1.5, alpha=0.7)
    plt.colorbar(sc, ax=ax, label="Count per bin")
    ax.set_xlabel("Mean predicted probability", fontsize=12)
    ax.set_ylabel("Mean outcome (fraction YES)", fontsize=12)
    ax.set_title("Reliability (Calibration) Curve - Test Split", fontsize=13)
    ax.annotate(
        f"Brier = {brier:.4f}\nECE = {ece_val:.4f}",
        xy=(0.05, 0.88), xycoords="axes fraction",
        fontsize=11, bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.6),
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=10)
    fig.tight_layout()
    out = fig_dir / "1_reliability_curve.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    log.info("Saved %s", out)


def _plot_longshot_bias(cal_results: dict, fig_dir: Path) -> None:
    # Use test split longshot table
    rows = cal_results.get("test", {}).get("longshot_table", [])
    if not rows:
        log.warning("No longshot table data for test split; skipping figure 2.")
        return

    labels = [f"[{r['bin_lower']:.1f},{r['bin_upper']:.1f}]" for r in rows]
    biases = [r["bias"] for r in rows]
    counts = [r["count"] for r in rows]

    colors = ["steelblue" if b >= 0 else "tomato" for b in biases]

    fig, ax = plt.subplots(figsize=(10, 5), dpi=DPI)
    bars = ax.bar(labels, biases, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=1)

    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (0.003 if bar.get_height() >= 0 else -0.008),
            f"n={count}", ha="center", va="bottom", fontsize=8,
        )

    ax.set_xlabel("Market probability bin", fontsize=12)
    ax.set_ylabel("Bias = mean outcome - mean prediction", fontsize=12)
    ax.set_title("Favorite-Longshot Bias by Probability Bin - Test Split", fontsize=13)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    out = fig_dir / "2_longshot_bias.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    log.info("Saved %s", out)


def _plot_equity_curves(backtest_results: dict, cfg: dict, fig_dir: Path) -> None:
    bankroll_start = cfg["backtest"]["bankroll_start"]

    fig, ax = plt.subplots(figsize=(10, 5), dpi=DPI)

    styles = {
        "signal": ("Signal (Kelly)", "steelblue", "-", 2.0),
        "bet_all": ("Bet-all baseline (flat)", "gray", "--", 1.2),
        "random": ("Random (flat)", "orange", ":", 1.2),
        "favorite": ("Favorite (flat)", "green", "-.", 1.2),
    }

    for name, (label, color, ls, lw) in styles.items():
        r = backtest_results.get(name, {})
        if name == "signal":
            curve = r.get("kelly_curve", [bankroll_start])
        else:
            curve = r.get("flat_curve", [bankroll_start])
        ax.plot(curve, label=label, color=color, linestyle=ls, linewidth=lw)

    ax.axhline(bankroll_start, color="black", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Bets (chronological)", fontsize=12)
    ax.set_ylabel("Bankroll ($)", fontsize=12)
    ax.set_title("Equity Curves - Test Split (net of fees)", fontsize=13)
    ax.legend(fontsize=10)
    fig.tight_layout()
    out = fig_dir / "3_equity_curves.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    log.info("Saved %s", out)


def _plot_edge_distribution(test_df: pd.DataFrame, q_col: str, cfg: dict, fig_dir: Path) -> None:
    if q_col not in test_df.columns:
        log.warning("q_col %s not in dataframe; skipping figure 4.", q_col)
        return

    edges = test_df[q_col] - test_df["market_prob"]
    tau = cfg["backtest"]["edge_threshold"]

    fig, ax = plt.subplots(figsize=(8, 5), dpi=DPI)
    ax.hist(edges.dropna(), bins=30, color="steelblue", edgecolor="white", linewidth=0.4)
    ax.axvline(tau, color="red", linestyle="--", linewidth=1.5, label=f"tau = {tau:.2f}")
    ax.axvline(-tau, color="orange", linestyle="--", linewidth=1.5, label=f"-tau = {-tau:.2f}")
    ax.axvline(0, color="black", linewidth=1, linestyle=":")
    ax.set_xlabel("q - p (recalibrated - market probability)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Edge Distribution - Test Split", fontsize=13)
    ax.legend(fontsize=10)
    fig.tight_layout()
    out = fig_dir / "4_edge_distribution.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    log.info("Saved %s", out)


def _plot_edge_vs_return(backtest_results: dict, fig_dir: Path) -> None:
    ledger = backtest_results.get("signal", {}).get("ledger", [])
    if not ledger:
        log.warning("No ledger entries; skipping figure 5.")
        return

    edges = [r["edge"] for r in ledger]
    # Use per-contract flat return
    returns = []
    for r in ledger:
        if r["flat_contracts"] > 0:
            ret = r["flat_net"] / (r["price"] * r["flat_contracts"])
        elif r["kelly_contracts"] > 0:
            ret = r["kelly_net"] / (r["price"] * r["kelly_contracts"])
        else:
            ret = 0.0
        returns.append(ret)

    fig, ax = plt.subplots(figsize=(7, 5), dpi=DPI)
    ax.scatter(edges, returns, alpha=0.5, s=20, color="steelblue", edgecolors="none")
    # Trend line
    if len(edges) > 2:
        z = np.polyfit(edges, returns, 1)
        xline = np.linspace(min(edges), max(edges), 100)
        ax.plot(xline, np.polyval(z, xline), "r--", linewidth=1.5, label="Linear fit")
    ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
    ax.set_xlabel("|q - p| (modeled edge)", fontsize=12)
    ax.set_ylabel("Realized per-contract return (net of fees)", fontsize=12)
    ax.set_title("Modeled Edge vs Realized Return - Test Split", fontsize=13)
    ax.legend(fontsize=10)
    fig.tight_layout()
    out = fig_dir / "5_edge_vs_return.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    log.info("Saved %s", out)
