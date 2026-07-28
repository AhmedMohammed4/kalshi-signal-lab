# Kalshi Signal Lab

A Python research pipeline evaluating pricing efficiency of resolved Kalshi prediction markets. The pipeline extracts market-implied probabilities from candlestick history at a fixed lead time before settlement, measures calibration (Brier score, ECE, favorite-longshot bias), fits an isotonic recalibration signal on older markets, and validates it out-of-sample on newer markets with strict time-based train/test splits, Kelly sizing, and Kalshi exchange fees. Results are reported gross and net of fees against naive baselines. This is a signal-validation study - not a trading system.

---

## Research Question

Are Kalshi binary market prices well-calibrated, and does a systematic isotonic recalibration signal produce positive expected value out-of-sample after fees?

This mirrors the process of validating an alpha signal before allocating capital: measure the raw signal (market price), check if it is biased, fit a correction model on historical data, and test whether the correction generalizes and survives transaction costs.

---

## Data

- **Source:** Kalshi REST API v2 (unauthenticated public endpoints)
- **Series:** `KXHIGHNY` - NYC daily high temperature markets (multiple strike prices per day)
- **N markets:** 408 | **Date range:** 2026-05-22 to 2026-07-28 (~67 days) | **Base rate YES:** 16.7%
- **Market-implied probability extraction:** For each settled market, 1-hour candlesticks are fetched over the market's lifetime. The YES mid-price from the candle whose timestamp is closest to `close_time - lead_time_hours` (default 24 hours) is used as the market-implied probability `p`. No candles after the lead cutoff are used - this is a strict no-lookahead constraint. Markets with no valid candle at or before the cutoff are dropped.
- **Candlestick data availability:** Kalshi retains candlestick history only for recently settled markets (within the past ~60-90 days). Older historical markets (pre-May 2026) return 404 on the candlestick endpoint. The pipeline uses only the 408 live-settled markets that confirmed candlestick availability.

---

## Methodology

1. **Calibration measurement:** Brier score, log loss, ECE, MCE, and a reliability curve (mean predicted vs. mean outcome per equal-width probability bin). Favorite-longshot bias is measured as `mean_outcome - mean_pred` per bin.

2. **Time-based train/test split:** Markets are sorted by `close_time`. The oldest 70% form the train set; the newest 30% form the test set. No shuffling. The recalibration model is fit exclusively on train markets and evaluated on test markets it never saw.

3. **Recalibration (signal.py):**
   - Isotonic regression (`sklearn.isotonic.IsotonicRegression`, increasing, out-of-bounds clipped) maps `market_prob -> recalibrated_prob` on train.
   - Platt/logistic recalibration (`LogisticRegression` on `p -> y`) is computed as a comparison.
   - Both TRAIN and TEST Brier are reported. If recalibration does not generalize, this is stated plainly.

4. **Bet selection:** For each test market, compute `EV_yes = q - p` and `EV_no = p - q`. Place a YES bet if `EV_yes > tau`, NO bet if `EV_no > tau` (tau = 0.03 default). No bet otherwise.

5. **Position sizing:**
   - **Kelly:** `f* = (q-p)/(1-p)` for YES, `f* = (p-q)/p` for NO. Apply fractional Kelly (0.25x). Contracts = floor(stake / price). Skip if contracts < 1.
   - **Flat:** Fixed dollar amount risked per bet.
   - Bankroll updated sequentially in chronological order.

6. **Fee model:** `fee = ceil_to_cent(fee_coef * C * P * (1-P))`, `fee_coef = 0.07`. Subtracted from gross P&L to get net P&L.

7. **Performance metrics:** Total P&L, total staked, ROI, hit rate, per-bet Sharpe (`mean/std * sqrt(N)`), max drawdown, final bankroll multiple. Reported gross and net.

8. **Baselines:** Bet-every-market at market price (should be ~0 gross, negative net), random betting (seeded), always-favorite.

---

## Results

**Calibration (market_prob vs outcome, test split):**
- Brier: 0.1079 | Log loss: 0.3335 | ECE: 0.0376 | MCE: 0.3950

**Recalibration (isotonic regression, test split):**
- Isotonic recalibration does NOT generalize out-of-sample (test Brier 0.1108 vs raw 0.1079). No exploitable recalibration edge.

**Backtest (Kelly sizing, test split, 123 markets, 57 bets placed):**

| Strategy | N bets | ROI gross | ROI net | Hit rate | Sharpe (net) | Max DD |
|----------|--------|-----------|---------|----------|--------------|--------|
| Signal (isotonic) | 57 | -1.2% | -3.3% | 54.4% | -0.61 | 42.8% |
| Bet-all baseline | 123 | -28.4% | -34.4% | 17.1% | -1.40 | 11.0% |
| Random | 123 | -5.0% | -8.5% | 55.3% | -0.39 | 3.7% |
| Always-favorite | 123 | +0.1% | -1.4% | 83.7% | -0.23 | 1.6% |

Final bankroll multiple (signal Kelly): 0.866x. **The recalibration signal does not survive fees on this dataset.** The bet-all baseline confirms fees are punishing; even the always-favorite strategy ends negative after fees.

Figures in `figures/`:
- `1_reliability_curve.png` - calibration diagram
- `2_longshot_bias.png` - per-bin bias bar chart
- `3_equity_curves.png` - chronological bankroll
- `4_edge_distribution.png` - histogram of q-p on test
- `5_edge_vs_return.png` - edge vs realized return scatter

---

## Limitations

- **Candlestick availability and date range:** Kalshi retains candlestick data only for recently settled markets (~60-90 day window). This hard-limits the dataset to 408 markets and two months of data. The small N makes calibration estimates noisy and the signal more likely to be noise. Markets without data at the lead cutoff are dropped, selecting toward more active contracts.
- **Lead-time sensitivity:** The 24-hour lead is arbitrary. Results may differ materially at 1-hour or 6-hour leads.
- **Single platform:** Results apply only to Kalshi; other prediction markets may show different calibration.
- **Fee coefficient assumption:** The 7% fee coefficient may not apply uniformly across all markets. Some markets use ~3.5%.
- **No slippage modeled:** Fills are assumed at the recorded mid-price. Real fills may be worse, especially in thin markets.
- **Modest N:** Calibration and signal estimates are noisy at small N.
- **Regime generalization:** Isotonic recalibration fit on one period of markets may not generalize if market dynamics shift.
- **No live trading:** This is a research study only. Past in-sample or out-of-sample results do not guarantee future profitability.

---

## How to Run

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py all
```

Individual stages:
```bash
python scripts/run_pipeline.py collect   # fetch markets + candlesticks
python scripts/run_pipeline.py build     # build dataset.parquet
python scripts/run_pipeline.py analyze   # calibration + signal fitting
python scripts/run_pipeline.py backtest  # run backtest + generate figures
```

Edit `config.yaml` to change series, lead time, Kelly fraction, fee coefficient, etc.

Run tests:
```bash
pytest tests/ -v
```

---

## Resume Line

> Built a Python research pipeline evaluating pricing efficiency of 408 resolved Kalshi prediction markets - extracting market-implied probabilities from candlestick history, measuring calibration (Brier 0.108, ECE 0.038) and favorite-longshot bias, then validating an isotonic-recalibration trading signal out-of-sample with strict time-based train/test splits, Kelly sizing, and exchange fees; the signal did not survive fees (-3.3% net ROI), consistent with an efficient market, reported honestly against naive baselines.
