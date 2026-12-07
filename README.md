# Minimum-CVaR portfolios with Monte Carlo scenarios

I build stock portfolios that minimize Conditional Value-at-Risk (CVaR), the average loss in the worst 5% of outcomes, using simulated scenarios. I then test them on 26 years of data.

![Backtest](results/backtest.png)

## How to run

```bash
pip install -r requirements.txt
python run.py      # downloads the data and writes results/ (about 7 minutes)
pytest             # 6 tests
```

The data is daily returns of the 10 value-weighted US industry portfolios from the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), 1990–2026. `run.py` downloads it.

## What it does

**Scenarios.** Simulate one-month log-normal returns for the 10 industries. Drift is estimated from the last 10 years, and volatility and correlation from the last year. Three sampling methods: plain Monte Carlo, antithetic variates and Latin hypercube sampling.

**Optimization.** Find the long-only portfolio with the lowest 95% CVaR over the scenarios. This is a linear program (Rockafellar–Uryasev), solved with `scipy.optimize.linprog`:

minimize ζ + 1/((1−α)·S) · Σ y_s, subject to y_s ≥ loss_s(w) − ζ, y_s ≥ 0, Σ w = 1, w ≥ 0

**Part 1: Monte Carlo error.** Solve the problem 200 times for each method and number of scenarios, and measure how much the optimal CVaR moves between runs.

**Part 2: Backtest.** Every month from 2000 to 2026, re-estimate, simulate 1000 scenarios and rebalance. Pay 0.1% transaction cost on traded value. Compare with a minimum-variance portfolio and with equal weights.

## Conclusions

**Min-CVaR lowers tail risk compared with equal weights, at a small cost in return.**

| | Min CVaR | Min variance | Equal weight |
|---|---|---|---|
| Annual return | 8.6% | 8.9% | 9.3% |
| Annual volatility | 14.6% | 14.6% | 18.2% |
| Monthly CVaR 95% | 7.5% | 7.7% | 9.5% |
| Max drawdown | 38.5% | 37.1% | 52.8% |
| Average monthly turnover | 32.6% | 14.1% | 2.7% |

**Min-CVaR and min-variance give almost the same portfolio.** On average both hold about 48% Consumer Non-Durables, 20% Utilities and 13% Health. This is expected: with log-normal scenarios the returns are close to normal, and then the lowest CVaR and the lowest variance are almost the same thing. To see a real difference, the scenarios would need fat tails, for example from historical data.

**Min-CVaR trades too much.** Its turnover is more than twice that of min-variance (32.6% vs 14.1% per month). The extra trading comes from sampling noise in the scenarios, not from new information.

![Variance reduction](results/variance_reduction.png)

**Few scenarios make the risk look too low (left).** With 100 scenarios the average optimal CVaR is 2.95%. With 4000 it is 3.66%. The optimizer picks weights that look good on the sampled scenarios, so the in-sample CVaR is biased low.

**Latin hypercube sampling helps, antithetic variates do not (right).** Latin hypercube sampling lowers the variance of the optimal CVaR by a factor of about 1.4–1.5. Antithetic variates give 1.0–1.3. CVaR depends only on the worst 5% of scenarios, and the mirror image of a bad scenario is a good one, so the pairs do not cancel errors in the tail.

All numbers, including the weights per industry, are in [results/results.md](results/results.md).

## Background

This started from computer exercises in TPPE61 Financial Optimization at Linköping University, where I wrote CVaR optimization in AMPL and Monte Carlo scenario generation in MATLAB. This repository is my own extension in Python, with open data, a study of the Monte Carlo error and an out-of-sample backtest.
