"""
Recalibration signal: fit isotonic regression (and Platt/logistic) on TRAIN,
produce recalibrated probabilities q on TEST.

Reports TRAIN vs TEST Brier for both methods. A non-generalizing signal is
reported honestly, not hidden.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import brier_score

log = logging.getLogger(__name__)


def _load_config() -> dict:
    import yaml
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def fit_and_predict(cfg: dict | None = None) -> pd.DataFrame:
    """
    Fit isotonic and Platt recalibration on TRAIN; predict on full dataset.

    Returns dataset DataFrame with added columns:
        q_isotonic, q_platt
    """
    if cfg is None:
        cfg = _load_config()

    dataset_path = ROOT / "data" / "processed" / "dataset.parquet"
    df = pd.read_parquet(dataset_path)

    train = df[df["split"] == "train"].copy()
    test = df[df["split"] == "test"].copy()

    p_train = train["market_prob"].to_numpy(dtype=float)
    y_train = train["outcome"].to_numpy(dtype=float)
    p_test = test["market_prob"].to_numpy(dtype=float)
    y_test = test["outcome"].to_numpy(dtype=float)

    # --- Isotonic regression ---
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
    iso.fit(p_train, y_train)

    q_iso_train = iso.predict(p_train)
    q_iso_test = iso.predict(p_test)

    brier_iso_train = brier_score(q_iso_train, y_train)
    brier_iso_test = brier_score(q_iso_test, y_test)
    brier_raw_train = brier_score(p_train, y_train)
    brier_raw_test = brier_score(p_test, y_test)

    log.info("Brier (raw market_prob): train=%.4f | test=%.4f", brier_raw_train, brier_raw_test)
    log.info("Brier (isotonic recal): train=%.4f | test=%.4f", brier_iso_train, brier_iso_test)

    if brier_iso_test > brier_raw_test:
        log.warning(
            "Isotonic recalibration DOES NOT generalize to test (%.4f > %.4f). "
            "No exploitable edge from recalibration alone.",
            brier_iso_test, brier_raw_test,
        )

    # --- Platt (logistic) recalibration ---
    platt = LogisticRegression(solver="lbfgs")
    platt.fit(p_train.reshape(-1, 1), y_train)

    q_platt_train = platt.predict_proba(p_train.reshape(-1, 1))[:, 1]
    q_platt_test = platt.predict_proba(p_test.reshape(-1, 1))[:, 1]

    brier_platt_train = brier_score(q_platt_train, y_train)
    brier_platt_test = brier_score(q_platt_test, y_test)

    log.info("Brier (Platt recal): train=%.4f | test=%.4f", brier_platt_train, brier_platt_test)

    # Attach predictions to the dataframe
    df = df.copy()
    df["q_isotonic"] = np.nan
    df["q_platt"] = np.nan

    train_idx = df[df["split"] == "train"].index
    test_idx = df[df["split"] == "test"].index

    df.loc[train_idx, "q_isotonic"] = q_iso_train
    df.loc[test_idx, "q_isotonic"] = q_iso_test
    df.loc[train_idx, "q_platt"] = q_platt_train
    df.loc[test_idx, "q_platt"] = q_platt_test

    out_path = ROOT / "data" / "processed" / "dataset_with_signal.parquet"
    df.to_parquet(out_path, index=False)
    log.info("Wrote %s", out_path)

    # Return summary metrics for downstream use
    df.attrs["signal_metrics"] = {
        "brier_raw_train": brier_raw_train,
        "brier_raw_test": brier_raw_test,
        "brier_isotonic_train": brier_iso_train,
        "brier_isotonic_test": brier_iso_test,
        "brier_platt_train": brier_platt_train,
        "brier_platt_test": brier_platt_test,
    }

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    fit_and_predict()
