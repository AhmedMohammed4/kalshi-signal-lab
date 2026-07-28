"""
Calibration analysis: reliability curve, ECE, MCE, Brier, log loss, longshot table.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import brier_score, ece, log_loss, mce, reliability_curve

log = logging.getLogger(__name__)


def _load_config() -> dict:
    import yaml
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def analyze(cfg: dict | None = None) -> dict:
    """
    Compute calibration metrics on the TRAIN split (market_prob vs outcome).

    Returns a dict with keys: brier, log_loss, ece, mce, curve, longshot_table.
    """
    if cfg is None:
        cfg = _load_config()

    dataset_path = ROOT / "data" / "processed" / "dataset.parquet"
    df = pd.read_parquet(dataset_path)
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]

    n_bins = cfg["signal"]["n_bins"]

    results = {}
    for split_name, split_df in [("train", train), ("test", test)]:
        p = split_df["market_prob"].to_numpy(dtype=float)
        y = split_df["outcome"].to_numpy(dtype=float)

        curve = reliability_curve(p, y, n_bins=n_bins)

        results[split_name] = {
            "brier": brier_score(p, y),
            "log_loss": log_loss(p, y),
            "ece": ece(p, y, n_bins),
            "mce": mce(p, y, n_bins),
            "curve": curve,
            "longshot_table": _longshot_table(curve),
            "n": len(p),
            "base_rate": float(np.mean(y)),
        }

        log.info(
            "[%s] N=%d | Brier=%.4f | LogLoss=%.4f | ECE=%.4f | MCE=%.4f | BaseRate=%.4f",
            split_name,
            len(p),
            results[split_name]["brier"],
            results[split_name]["log_loss"],
            results[split_name]["ece"],
            results[split_name]["mce"],
            results[split_name]["base_rate"],
        )
        log.info("Longshot table [%s]:", split_name)
        for row in results[split_name]["longshot_table"]:
            log.info(
                "  p in [%.2f,%.2f]: n=%d mean_pred=%.3f mean_outcome=%.3f bias=%.3f",
                row["bin_lower"], row["bin_upper"],
                row["count"], row["mean_pred"], row["mean_outcome"], row["bias"],
            )

    return results


def _longshot_table(curve: list[dict]) -> list[dict]:
    """
    Favorite-longshot bias table.

    bias = mean_outcome - mean_pred
    Positive bias -> market underpriced YES in that bin (longshot bias).
    """
    rows = []
    for b in curve:
        if b["count"] > 0:
            rows.append(
                {
                    "bin_lower": b["bin_lower"],
                    "bin_upper": b["bin_upper"],
                    "count": b["count"],
                    "mean_pred": b["mean_pred"],
                    "mean_outcome": b["mean_outcome"],
                    "bias": b["bias"],
                }
            )
    return rows


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    analyze()
