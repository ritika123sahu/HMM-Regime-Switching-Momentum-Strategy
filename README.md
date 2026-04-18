# HMM Regime-Switching Momentum Strategy

Systematic long-only equity strategy for the Indian market (NSE 500) combining a 5-state Gaussian Hidden Markov Model for macro regime detection with cross-sectional momentum stock selection.

Built as part of **KRITI 2026 — LevUp · Quant Beyond IRR**.

---

## Performance (In-Sample 2010–2020)

| Metric            | Strategy | Nifty 500 |
| ----------------- | -------- | --------- |
| CAGR              | 29.05%   | 10.60%    |
| Sharpe Ratio      | 1.10     | 0.70      |
| Max Drawdown      | -30.36%  | -42.42%   |
| Information Ratio | 0.72     | —         |
| Final NAV         | ₹6.40 Cr | ₹1.37 Cr  |

---

## Strategy Overview

**Regime Filter:** A 5-state GaussianHMM is re-fitted each month on expanding historical data. The Viterbi algorithm decodes the current market regime and maps it to an exposure multiplier between 0.25× (bear) and 1.0× (bull).

**Stock Selection:** Top-N NSE 500 stocks ranked by 12-minus-1 month momentum, filtered to those trading above their 200-day SMA. N ranges from 4 to 12 depending on the active regime.

**Volatility Targeting:** Gross exposure is scaled to target 20% annualised portfolio volatility, providing a continuous risk budget.

For full details see [`reports/strategy_documentation.pdf`](reports/strategy_documentation.pdf) and [`reports/performance_report.pdf`](reports/performance_report.pdf).

---

## Setup

```bash
pip install -r requirements.txt
```

Place `nse_prices_complete.parquet` in the `data/` folder, then:

```bash
python strategy/hmm_momentum_strategy.py
```

---

## Stack

`Python` · `hmmlearn` · `pandas` · `numpy` · `scikit-learn` · `matplotlib`

---
