import numpy as np
import pytest

from cvarport.optimize import empirical_cvar, min_cvar, min_variance
from cvarport.scenarios import scenarios_antithetic, scenarios_latin, scenarios_regular

NU = np.array([0.08, 0.05, 0.10])
SIGMA = np.array([0.20, 0.10, 0.30])
CORR = np.array([[1.0, 0.3, 0.5], [0.3, 1.0, 0.2], [0.5, 0.2, 1.0]])


def test_lp_cvar_equals_empirical_cvar():
    """The LP optimum equals the empirical CVaR of the optimal portfolio's losses."""
    gross = scenarios_regular(NU, SIGMA, CORR, 1 / 12, 1000, np.random.default_rng(0))
    w, var, cvar = min_cvar(gross, alpha=0.95)
    losses = -(gross - 1) @ w
    assert np.isclose(w.sum(), 1) and np.all(w >= -1e-9)
    assert np.isclose(cvar, empirical_cvar(losses, 0.95), atol=1e-8)
    # The optimal zeta (VaR) lies between the 51st and the 50th largest loss.
    worst = np.sort(losses)[::-1]
    assert worst[50] - 1e-8 <= var <= worst[49] + 1e-8


def test_lp_beats_every_single_asset():
    gross = scenarios_regular(NU, SIGMA, CORR, 1 / 12, 1000, np.random.default_rng(1))
    _, _, cvar = min_cvar(gross)
    for i in range(3):
        assert cvar <= empirical_cvar(-(gross[:, i] - 1)) + 1e-9


def test_return_target_is_met():
    gross = scenarios_regular(NU, SIGMA, CORR, 1 / 12, 1000, np.random.default_rng(2))
    target = (gross - 1).mean(axis=0).max() * 0.9
    w, _, _ = min_cvar(gross, target=target)
    assert (gross - 1).mean(axis=0) @ w >= target - 1e-9


def test_latin_hypercube_has_one_sample_per_stratum():
    n = 200
    gross = scenarios_latin(NU, SIGMA, CORR, 1.0, n, np.random.default_rng(3))
    from scipy.stats import norm
    u = norm.cdf((np.log(gross) - NU) / SIGMA)
    for col in u.T:
        assert sorted(np.floor(col * n).astype(int)) == list(range(n))


def test_antithetic_pairs_are_mirrored():
    gross = scenarios_antithetic(NU, SIGMA, CORR, 1.0, 100, np.random.default_rng(4))
    xi = (np.log(gross) - NU) / SIGMA
    assert np.allclose(xi[:50], -xi[50:])
    with pytest.raises(ValueError):
        scenarios_antithetic(NU, SIGMA, CORR, 1.0, 99, np.random.default_rng(4))


def test_min_variance_two_assets_closed_form():
    s1, s2, rho = 0.2, 0.1, 0.3
    cov = np.array([[s1**2, rho*s1*s2], [rho*s1*s2, s2**2]])
    w1 = (s2**2 - rho*s1*s2) / (s1**2 + s2**2 - 2*rho*s1*s2)
    assert np.allclose(min_variance(cov), [w1, 1 - w1], atol=1e-5)
