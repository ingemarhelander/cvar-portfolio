Data: 10 value-weighted US industry portfolios, Kenneth French Data Library, 1990-01-02 to 2026-09-30.

## Part 1: Monte Carlo error in the optimal one-month CVaR 95% (estimates at 2026-09-30, 200 runs per cell)

| Scenarios | Plain MC: mean / std | Antithetic: mean / std | Latin hypercube: mean / std |
|---|---|---|---|
| 100 | 0.0295 / 0.00512 | 0.0300 / 0.00523 | 0.0305 / 0.00415 |
| 250 | 0.0341 / 0.00368 | 0.0336 / 0.00359 | 0.0343 / 0.00296 |
| 1000 | 0.0358 / 0.00181 | 0.0361 / 0.00177 | 0.0362 / 0.00155 |
| 4000 | 0.0366 / 0.00091 | 0.0365 / 0.00079 | 0.0366 / 0.00076 |

Variance reduction factor, var(plain MC) / var(method):

- Antithetic: 1.0 (N=100), 1.1 (N=250), 1.0 (N=1000), 1.3 (N=4000)
- Latin hypercube: 1.5 (N=100), 1.5 (N=250), 1.4 (N=1000), 1.4 (N=4000)

## Part 2: Backtest 2000-02-01 to 2026-09-30, monthly rebalancing, 0.1% transaction cost

| | Min CVaR | Min variance | Equal weight |
|---|---|---|---|
| Annual return | 8.6% | 8.9% | 9.3% |
| Annual volatility | 14.6% | 14.6% | 18.2% |
| Monthly CVaR 95% | 7.5% | 7.7% | 9.5% |
| Worst month | 12.1% | 12.2% | 17.5% |
| Max drawdown | 38.5% | 37.1% | 52.8% |
| Average monthly turnover | 32.6% | 14.1% | 2.7% |

Average weights:

| Industry | Min CVaR | Min variance | Equal weight |
|---|---|---|---|
| NoDur | 48.0% | 47.4% | 10.0% |
| Durbl | 0.6% | 0.7% | 10.0% |
| Manuf | 0.8% | 0.4% | 10.0% |
| Enrgy | 3.0% | 2.7% | 10.0% |
| HiTec | 2.1% | 1.6% | 10.0% |
| Telcm | 4.9% | 6.7% | 10.0% |
| Shops | 6.9% | 6.2% | 10.0% |
| Hlth | 13.0% | 13.2% | 10.0% |
| Utils | 19.7% | 20.0% | 10.0% |
| Other | 1.0% | 1.2% | 10.0% |
