# Kalshi Signal Lab

Prediction markets are often described as the most efficient information aggregators available: crowds with real money on the line, pricing the probability of real-world events. But efficient doesn't mean perfect. This project asks a simple question: **are Kalshi's binary market prices actually well-calibrated, and if they're not, can you exploit the gap?**

The answer, at least on this dataset, is no. But getting to that answer rigorously, with proper train/test discipline, real exchange fees, and honest baselines, is the point.

---

## What This Is

A research pipeline that pulls resolved Kalshi prediction markets, extracts market-implied probabilities from historical candlestick data, measures how well-calibrated those prices are, trains a recalibration model on older markets, and tests whether trading the residual edge is profitable on newer markets, after fees.

This is a signal-validation study, not a trading system. A clean null result with sound methodology is the goal, not a manufactured positive return.

---

## Research Question

Are Kalshi binary market prices well-calibrated, and does a systematic isotonic recalibration signal produce positive expected value out-of-sample after fees?

This is the same process used to validate any alpha signal before allocating capital: measure the raw signal, test for bias, fit a correction, and see if the correction survives out-of-sample and survives transaction costs. Most don't.

---

## Data

- **Source:** Kalshi REST API v2 (public, unauthenticated)
- **Series:** `KXHIGHNY`: NYC daily high temperature markets, with multiple strike prices per day (above/below specific temperature thresholds)
- **Markets:** 408 | **Date range:** May 22 - July 28, 2026 | **Base rate YES:** 16.7%
- **How probabilities are extracted:** For each settled market, 1-hour candlesticks are pulled over the market's full lifetime. The YES mid-price from the candle closest to `close_time - 24 hours` is used as the market-implied probability `p`. No candles after that cutoff are used. Strict no-lookahead. Markets with no candle at or before the cutoff are dropped.
- **Data availability note:** Kalshi only retains candlestick history for recently settled markets (~60-90 day window). Older markets exist in the API but return 404 on the candlestick endpoint, limiting this study to the 408 markets with confirmed data.

---

## Methodology

**1. Calibration measurement**

For each market, compare the market-implied probability `p` to the actual binary outcome `y`. Compute Brier score, log loss, ECE, MCE, and a reliability curve (mean predicted vs. mean outcome per probability bin). Measure favorite-longshot bias as `mean_outcome - mean_pred` per bin: positive means the market underpriced that region.

**2. Train/test split**

Markets are sorted by `close_time`. The oldest 70% are train; the newest 30% are test. No shuffling. The signal model is fit exclusively on train markets and never touches test markets during fitting.

**3. Recalibration signal**

Two models are fit on train only:
- Isotonic regression (`sklearn`, monotone increasing) mapping `p -> recalibrated_q`
- Platt scaling (logistic regression on `p -> y`) as a comparison

Both train and test Brier scores are reported for each. If recalibration degrades on test, it says so.

**4. Bet selection**

For each test market, compute `EV_yes = q - p` and `EV_no = p - q`. Place a YES bet if `EV_yes > tau` (default 0.03), a NO bet if `EV_no > tau`, otherwise no bet.

**5. Position sizing**

- **Kelly:** `f* = (q-p)/(1-p)` for YES bets, `f* = (p-q)/p` for NO bets. Quarter-Kelly applied. Bankroll updated sequentially in close-time order.
- **Flat:** Fixed dollar stake per bet, for comparison.

**6. Fee model**

`fee = ceil_to_cent(0.07 * contracts * price * (1 - price))`. Applied at entry only. Net P&L = gross P&L - fee.

**7. Baselines**

Three baselines run alongside the signal strategy:
- Bet every market at market price (should be ~0 gross, negative net: proves fees matter)
- Random betting (seeded)
- Always bet the favorite (side with p > 0.5)

---

## Results

Results are from data collected in July 2026.

**Calibration: test split (N=123)**

| Metric | Value |
|--------|-------|
| Brier score | 0.1079 |
| Log loss | 0.3335 |
| ECE | 0.0376 |
| MCE | 0.3950 |

The markets are reasonably calibrated in aggregate. ECE of 3.8% means the average bin-level gap between predicted and realized probability is small. The high MCE (39.5%) reflects a few sparse high-probability bins with noisy estimates due to low counts.

![Reliability Curve](figures/1_reliability_curve.png)

**Recalibration**

Isotonic regression fits train well (Brier 0.0881 vs raw 0.0968) but does not generalize. Test Brier increases from 0.1079 to 0.1108. No exploitable recalibration edge exists in this dataset.

**Favorite-longshot bias**

![Longshot Bias](figures/2_longshot_bias.png)

**Backtest: Kelly sizing, test split**

| Strategy | Bets | ROI (gross) | ROI (net) | Hit rate | Sharpe | Max DD |
|----------|------|-------------|-----------|----------|--------|--------|
| Signal (isotonic) | 57 | -1.2% | -3.3% | 54.4% | -0.61 | 42.8% |
| Bet-all baseline | 123 | -28.4% | -34.4% | 17.1% | -1.40 | 11.0% |
| Random | 123 | -5.0% | -8.5% | 55.3% | -0.39 | 3.7% |
| Always-favorite | 123 | +0.1% | -1.4% | 83.7% | -0.23 | 1.6% |

Final bankroll multiple (signal Kelly): **0.866x**.

The signal strategy loses 3.3% net. Every strategy ends negative after fees. The bet-all baseline losing 34.4% demonstrates that Kalshi's 7% fee coefficient is aggressive enough to wipe out any strategy that doesn't have a genuine edge, which is exactly why the signal needs to clear that bar. It doesn't, at least here.

![Equity Curves](figures/3_equity_curves.png)

**Edge distribution and signal quality**

![Edge Distribution](figures/4_edge_distribution.png)

![Edge vs Return](figures/5_edge_vs_return.png)

---

## Limitations

- **Small N and short window:** 408 markets over two months is enough to measure calibration but not enough to confidently distinguish a real signal from noise. The isotonic overfit on train is likely a symptom of this.
- **Candlestick retention:** Kalshi only keeps tick data for recently settled markets. This study cannot be extended backward without Kalshi providing historical data access.
- **24-hour lead time:** Arbitrary choice. A 1-hour or 6-hour lead would test a different information set and may produce different results.
- **Single series:** KXHIGHNY is one category. Temperature markets may behave differently from financial or political markets.
- **No slippage:** All fills assumed at mid-price. Real execution would be worse, especially in thin markets at extreme probabilities.
- **Fee coefficient:** 7% assumed uniformly. Kalshi uses ~3.5% on some markets.
- **No live trading:** Research only. Historical out-of-sample results do not predict future performance.

---

## How to Run

```bash
git clone https://github.com/AhmedMohammed4/kalshi-signal-lab
cd kalshi-signal-lab
pip install -r requirements.txt
python scripts/run_pipeline.py all
```

Individual stages:
```bash
python scripts/run_pipeline.py collect    # fetch markets + candlesticks from Kalshi API
python scripts/run_pipeline.py build      # clean and split the dataset
python scripts/run_pipeline.py analyze    # calibration metrics + fit signal
python scripts/run_pipeline.py backtest   # run backtest, generate figures and results
```

Edit `config.yaml` to change the series, lead time, Kelly fraction, edge threshold, fee coefficient, or train/test split date.

Run the test suite:
```bash
pytest tests/ -v
```

Outputs:
- `results/summary.md`: headline numbers
- `results/results.csv`: strategy comparison table
- `results/ledger.csv`: per-bet detail
- `figures/`: five charts (reliability curve, longshot bias, equity curves, edge distribution, edge vs return)
