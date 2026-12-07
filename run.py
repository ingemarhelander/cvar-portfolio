"""Minimum-CVaR portfolios on 10 US industry portfolios.

Part 1: How much do antithetic variates and Latin hypercube sampling reduce the
        Monte Carlo error in the optimal CVaR?
Part 2: Monthly rebalanced backtest of min-CVaR, min-variance and equal weights.

Usage: python run.py
Writes results/results.md, results/variance_reduction.png and results/backtest.png.
"""

from pathlib import Path

import numpy as np

from cvarport import plotstyle
from cvarport.data import load_industry_returns
from cvarport.optimize import empirical_cvar, min_cvar, min_variance
from cvarport.scenarios import GENERATORS, estimate, scenarios_latin

plotstyle.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

DT = 1 / 252
END = "2026-09-30"         # fixed end date, so the results do not change when new data is published
HORIZON = 1 / 12           # one month
ALPHA = 0.95
EST_DAYS_MU = 10 * 252     # 10 years for the drift, as in the course code
EST_DAYS_VOL = 252         # 1 year for volatility and correlation
N_SCENARIOS = 1000
TRANS_COST = 0.001         # 0.1% of traded value
BACKTEST_START = np.datetime64("2000-01-01")
OUT = Path(__file__).resolve().parent / "results"


def estimate_at(lr, k):
    """Estimates using data up to and including day k."""
    nu, _, _ = estimate(lr[k + 1 - EST_DAYS_MU:k + 1], DT)
    _, sigma, corr = estimate(lr[k + 1 - EST_DAYS_VOL:k + 1], DT)
    return nu, sigma, corr


REPEATS = 200             # runs per cell in part 1


def variance_reduction(lr, k, sizes=(100, 250, 1000, 4000), repeats=REPEATS):
    """Solve the min-CVaR problem many times and measure the spread of the optimal CVaR."""
    nu, sigma, corr = estimate_at(lr, k)
    rng = np.random.default_rng(1)
    result = {}
    for name, gen in GENERATORS.items():
        result[name] = []
        for n in sizes:
            values = [min_cvar(gen(nu, sigma, corr, HORIZON, n, rng), ALPHA)[2] for _ in range(repeats)]
            result[name].append((np.mean(values), np.std(values, ddof=1)))
    return sizes, result


def backtest(dates, lr):
    """Rebalance on the last trading day of each month. Returns daily returns and weights."""
    month = dates.astype("datetime64[M]")
    month_end = np.flatnonzero(month[:-1] != month[1:])
    rebal = [k for k in month_end if dates[k] >= BACKTEST_START]
    simple = np.expm1(lr)
    n = lr.shape[1]
    rng = np.random.default_rng(2)

    strategies = ["Min CVaR", "Min variance", "Equal weight"]
    daily = {s: [] for s in strategies}
    weights = {s: [] for s in strategies}
    turnover = {s: [] for s in strategies}
    held = {s: np.zeros(n) for s in strategies}           # start in cash

    for j, k in enumerate(rebal):
        end = rebal[j + 1] if j + 1 < len(rebal) else len(dates) - 1
        nu, sigma, corr = estimate_at(lr, k)
        target = {
            "Min CVaR": min_cvar(scenarios_latin(nu, sigma, corr, HORIZON, N_SCENARIOS, rng), ALPHA)[0],
            "Min variance": min_variance(np.outer(sigma, sigma) * corr),
            "Equal weight": np.full(n, 1 / n),
        }
        for s in strategies:
            w = target[s]
            traded = np.abs(w - held[s]).sum()
            turnover[s].append(traded)
            weights[s].append(w)
            # Hold the assets from day k+1 to `end`; weights drift with prices.
            growth = np.cumprod(1 + simple[k + 1:end + 1], axis=0) @ w
            value = (1 - TRANS_COST * traded) * growth
            prev = np.concatenate([[1.0], value[:-1]])
            daily[s].append(value / prev - 1)
            last = w * np.prod(1 + simple[k + 1:end + 1], axis=0)
            held[s] = last / last.sum()
    days = dates[rebal[0] + 1:]
    return days, {s: np.concatenate(daily[s]) for s in strategies}, weights, turnover


def summary(days, ret):
    wealth = np.cumprod(1 + ret)
    years = len(ret) / 252
    month = days.astype("datetime64[M]")
    ends = np.flatnonzero(np.append(month[:-1] != month[1:], True))
    monthly = wealth[ends] / np.concatenate([[1.0], wealth[ends[:-1]]]) - 1
    drawdown = 1 - wealth / np.maximum.accumulate(wealth)
    return {
        "Annual return": wealth[-1] ** (1 / years) - 1,
        "Annual volatility": ret.std(ddof=1) * np.sqrt(252),
        "Monthly CVaR 95%": empirical_cvar(-monthly, ALPHA),
        "Worst month": -monthly.min(),
        "Max drawdown": drawdown.max(),
    }, wealth


def main():
    OUT.mkdir(exist_ok=True)
    dates, names, lr = load_industry_returns(start="1990-01-01", end=END)
    lines = [f"Data: 10 value-weighted US industry portfolios, Kenneth French Data Library, "
             f"{dates[0]} to {dates[-1]}.", ""]

    # Part 1
    k = len(dates) - 1
    sizes, vr = variance_reduction(lr, k)
    lines += [f"## Part 1: Monte Carlo error in the optimal one-month CVaR {ALPHA:.0%} "
              f"(estimates at {dates[k]}, {REPEATS} runs per cell)", "",
              "| Scenarios | " + " | ".join(f"{m}: mean / std" for m in vr) + " |",
              "|---|" + "---|" * len(vr)]
    for i, n in enumerate(sizes):
        cells = [f"{vr[m][i][0]:.4f} / {vr[m][i][1]:.5f}" for m in vr]
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    base = np.array([s for _, s in vr["Plain MC"]])
    lines += ["", "Variance reduction factor, var(plain MC) / var(method):", ""]
    for m in list(vr)[1:]:
        ratio = (base / np.array([s for _, s in vr[m]])) ** 2
        lines.append(f"- {m}: " + ", ".join(f"{r:.1f} (N={n})" for r, n in zip(ratio, sizes)))
    lines.append("")
    plot_variance_reduction(sizes, vr)

    # Part 2
    days, daily, weights, turnover = backtest(dates, lr)
    lines += [f"## Part 2: Backtest {days[0]} to {days[-1]}, monthly rebalancing, "
              f"{TRANS_COST:.1%} transaction cost", "",
              "| | " + " | ".join(daily) + " |", "|---|" + "---|" * len(daily)]
    stats, wealth = {}, {}
    for s, ret in daily.items():
        stats[s], wealth[s] = summary(days, ret)
    for key in next(iter(stats.values())):
        lines.append(f"| {key} | " + " | ".join(f"{stats[s][key]:.1%}" for s in stats) + " |")
    lines.append("| Average monthly turnover | "
                 + " | ".join(f"{np.mean(turnover[s][1:]):.1%}" for s in stats) + " |")
    lines += ["", "Average weights:", "", "| Industry | " + " | ".join(daily) + " |",
              "|---|" + "---|" * len(daily)]
    for i, name in enumerate(names):
        lines.append(f"| {name} | " + " | ".join(f"{np.mean(weights[s], axis=0)[i]:.1%}" for s in daily) + " |")
    plot_backtest(days, wealth)

    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def plot_variance_reduction(sizes, vr):
    fig, (ax_mean, ax_std) = plt.subplots(1, 2, figsize=(10, 4))
    for (name, values), color in zip(vr.items(), plotstyle.COLORS):
        mean = [m for m, _ in values]
        std = [s for _, s in values]
        ax_mean.plot(sizes, mean, "o-", color=color, label=name)
        ax_std.plot(sizes, std, "o-", color=color, label=name)
    ax_mean.set_title("Mean of optimal CVaR")
    ax_mean.set_ylabel("One-month CVaR 95%")
    ax_std.set_title(f"Std of optimal CVaR over {REPEATS} runs")
    ax_std.set_yscale("log")
    ax_std.set_yticks([0.001, 0.002, 0.003, 0.005])
    ax_std.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_std.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    for ax in (ax_mean, ax_std):
        ax.set_xscale("log")
        ax.set_xlabel("Number of scenarios")
    ax_std.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "variance_reduction.png", dpi=150)


def plot_backtest(days, wealth):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (name, w), color in zip(wealth.items(), plotstyle.COLORS):
        ax.plot(days, w, color=color, lw=1.2, label=name)
    ax.set_yscale("log")
    ax.set_ylabel("Wealth (start = 1, log scale)")
    ax.set_title("Monthly rebalanced backtest, after transaction costs")
    ax.set_xlim(days[0], days[-1])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "backtest.png", dpi=150)


if __name__ == "__main__":
    main()
