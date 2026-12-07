"""Parameter estimates and Monte Carlo scenarios for log-normal asset prices.

Log returns over a period t are normal: log(S_t / S_0) = nu*t + sigma*sqrt(t)*xi,
where xi has correlation matrix corr. nu and sigma are on a yearly basis.
"""

import numpy as np
from scipy.stats import norm


def estimate(log_returns, dt):
    """Yearly drift nu, volatility sigma and correlation matrix from daily log returns."""
    nu = log_returns.mean(axis=0) / dt
    sigma = log_returns.std(axis=0, ddof=1) / np.sqrt(dt)
    corr = np.corrcoef(log_returns, rowvar=False)
    return nu, sigma, corr


def _to_prices(xi, nu, sigma, t):
    return np.exp(nu * t + sigma * np.sqrt(t) * xi)


def scenarios_regular(nu, sigma, corr, t, n, rng):
    """Plain Monte Carlo. Returns an (n x assets) matrix of gross returns S_t / S_0."""
    L = np.linalg.cholesky(corr)
    xi = rng.standard_normal((n, len(nu))) @ L.T
    return _to_prices(xi, nu, sigma, t)


def scenarios_antithetic(nu, sigma, corr, t, n, rng):
    """Antithetic variates: every draw xi is used together with -xi."""
    if n % 2:
        raise ValueError("n must be even")
    L = np.linalg.cholesky(corr)
    xi = rng.standard_normal((n // 2, len(nu))) @ L.T
    return _to_prices(np.vstack([xi, -xi]), nu, sigma, t)


def scenarios_latin(nu, sigma, corr, t, n, rng):
    """Latin hypercube sampling, like MATLAB's lhsnorm.

    Draw correlated normals, then move each value into its own stratum based on
    its rank in the column. Each of the n equal-probability strata gets one sample
    per asset, and the rank correlation is kept.
    """
    L = np.linalg.cholesky(corr)
    z = rng.standard_normal((n, len(nu))) @ L.T
    ranks = z.argsort(axis=0).argsort(axis=0) + 1           # 1..n in each column
    u = (ranks - rng.uniform(size=z.shape)) / n             # one uniform per stratum
    return _to_prices(norm.ppf(u), nu, sigma, t)


GENERATORS = {
    "Plain MC": scenarios_regular,
    "Antithetic": scenarios_antithetic,
    "Latin hypercube": scenarios_latin,
}
