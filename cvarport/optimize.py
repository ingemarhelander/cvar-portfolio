"""Portfolio optimization: minimum CVaR (as a linear program) and minimum variance.

Long-only and fully invested: w >= 0, sum(w) = 1.
"""

import numpy as np
from scipy.optimize import linprog, minimize


def min_cvar(gross, alpha=0.95, target=None):
    """Minimize CVaR of the loss L_s = -(gross_s - 1) @ w over the scenarios (Rockafellar-Uryasev).

    Variables: w (assets), zeta (VaR), y (one per scenario).
        min  zeta + 1 / ((1 - alpha) * S) * sum(y)
        s.t. y_s >= L_s - zeta,  y_s >= 0
             sum(w) = 1,  w >= 0
             mean return >= target   (optional)
    Returns (w, VaR, CVaR).
    """
    S, n = gross.shape
    R = gross - 1
    c = np.concatenate([np.zeros(n), [1.0], np.full(S, 1 / ((1 - alpha) * S))])

    # -R_s @ w - zeta - y_s <= 0
    A_ub = np.hstack([-R, -np.ones((S, 1)), -np.eye(S)])
    b_ub = np.zeros(S)
    if target is not None:
        A_ub = np.vstack([A_ub, np.concatenate([-R.mean(axis=0), [0.0], np.zeros(S)])])
        b_ub = np.append(b_ub, -target)

    A_eq = np.concatenate([np.ones(n), [0.0], np.zeros(S)])[None, :]
    bounds = [(0, None)] * n + [(None, None)] + [(0, None)] * S

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    return res.x[:n], res.x[n], res.fun


def empirical_cvar(losses, alpha=0.95):
    """Mean of the worst (1 - alpha) share of the losses."""
    k = int(round((1 - alpha) * len(losses)))
    return np.sort(losses)[-k:].mean()


def min_variance(cov):
    """Long-only minimum variance portfolio."""
    n = len(cov)
    res = minimize(lambda w: w @ cov @ w, np.full(n, 1 / n), method="SLSQP",
                   bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"ftol": 1e-12, "maxiter": 500})
    if not res.success:
        raise RuntimeError(f"Min variance failed: {res.message}")
    return res.x
