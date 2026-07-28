"""
Build the labeled dataset from collected raw data.

- Filters for valid market_prob in (0,1) and outcome in {0,1}.
- Applies optional min_volume filter.
- Time-based train/test split by close_time (no shuffling).
- Outputs data/processed/dataset.parquet.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

log = logging.getLogger(__name__)


def _load_config() -> dict:
    import yaml
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def build(cfg: dict | None = None) -> pd.DataFrame:
    if cfg is None:
        cfg = _load_config()

    raw_path = ROOT / "data" / "raw" / "markets.parquet"
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data not found at {raw_path}. Run collect first.")

    df = pd.read_parquet(raw_path)
    n_raw = len(df)
    log.info("Loaded %d rows from %s", n_raw, raw_path)

    # Filter: valid market_prob and outcome
    df = df[df["market_prob"].notna() & df["outcome"].notna()].copy()
    df["market_prob"] = df["market_prob"].astype(float)
    df["outcome"] = df["outcome"].astype(int)
    df = df[(df["market_prob"] > 0.0) & (df["market_prob"] < 1.0)]
    df = df[df["outcome"].isin([0, 1])]
    log.info("After validity filter: %d rows", len(df))

    # Optional volume filter
    min_volume = cfg["data"].get("min_volume", 0)
    unfiltered_df = df.copy()
    if min_volume and min_volume > 0:
        df = df[df["volume"].fillna(0) >= min_volume]
        log.info(
            "After min_volume=%s filter: %d rows (dropped %d)",
            min_volume, len(df), len(unfiltered_df) - len(df),
        )

    if len(df) == 0:
        raise ValueError("No valid rows remain after filtering.")

    # Sort by close_time for time-based split
    df = df.sort_values("close_time").reset_index(drop=True)

    # Assign split
    split_cfg = cfg["split"]
    method = split_cfg.get("method", "fraction")

    if method == "date":
        split_date = pd.Timestamp(split_cfg["split_date"], tz="UTC")
        df["split"] = df["close_time"].apply(
            lambda t: "train" if t <= split_date else "test"
        )
    else:
        train_frac = split_cfg.get("train_fraction", 0.70)
        cutoff_idx = int(len(df) * train_frac)
        df["split"] = ["train"] * cutoff_idx + ["test"] * (len(df) - cutoff_idx)

    n_train = (df["split"] == "train").sum()
    n_test = (df["split"] == "test").sum()

    # Summary
    base_rate_all = float(df["outcome"].mean())
    log.info("Dataset summary:")
    log.info("  Total: %d | Train: %d | Test: %d", len(df), n_train, n_test)
    log.info(
        "  Date range: %s to %s",
        df["close_time"].min(), df["close_time"].max(),
    )
    log.info("  Base rate YES (all): %.4f", base_rate_all)

    for series in df["series_ticker"].unique():
        sub = df[df["series_ticker"] == series]
        log.info(
            "  Series %s: N=%d, base_rate=%.4f",
            series, len(sub), float(sub["outcome"].mean()),
        )

    # Select output columns
    out_cols = [
        "ticker", "series_ticker", "close_time",
        "market_prob", "outcome", "volume", "split",
    ]
    out_df = df[out_cols].copy()

    out_path = ROOT / "data" / "processed" / "dataset.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)
    log.info("Wrote %s", out_path)

    # Also save unfiltered version for robustness comparison
    if min_volume and min_volume > 0:
        unfiltered_out = ROOT / "data" / "processed" / "dataset_unfiltered.parquet"
        unfiltered_df["split"] = "train"  # will be re-split if needed
        unfiltered_df[out_cols].to_parquet(unfiltered_out, index=False)
        log.info("Wrote unfiltered version to %s", unfiltered_out)

    return out_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build()
