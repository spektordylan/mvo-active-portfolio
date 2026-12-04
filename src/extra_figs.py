"""
Generate sensitivity (gamma) and drawdown figures for the report.

Run from the repo root:  python src/extra_figs.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import COLORS, MODELS, run_rolling, summarize
from estimation import estimate_inputs
from optimize import solve_portfolio

PROC = Path("data/processed")
OUT = Path("outputs")


def rolling_for_gamma(returns, gamma, window=36, rebal_freq=3):
    """Run quarterly rolling backtest for a specific risk-aversion gamma."""
    oos = returns.iloc[window:]
    port_rets = pd.DataFrame(index=oos.index, columns=MODELS, dtype=float)
    port_rets["SPX"] = oos["SPX"]

    for start in range(window, len(returns), rebal_freq):
        train = returns.iloc[start - window : start]
        test = returns.iloc[start : start + rebal_freq].drop(columns="SPX")
        alphas, betas, V = estimate_inputs(train)
        for m in MODELS:
            w = solve_portfolio(alphas, betas, V, model=m, gamma=gamma)
            port_rets.loc[test.index, m] = test @ w
    return port_rets


def plot_gamma_sensitivity(returns, n_train, gammas=(1, 2, 5, 10, 20, 50)):
    """Plot out-of-sample Sharpe Ratio and Tracking Error across gamma values."""
    sharpes = {m: [] for m in MODELS}
    tes = {m: [] for m in MODELS}

    for g in gammas:
        stats = summarize(rolling_for_gamma(returns, gamma=g, window=n_train))
        for m in MODELS:
            sharpes[m].append(stats.loc[m, "Sharpe"])
            tes[m].append(stats.loc[m, "Tracking Error"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for m in MODELS:
        ax1.plot(gammas, sharpes[m], marker="o", label=m, color=COLORS[m])
        ax2.plot(gammas, tes[m], marker="o", label=m, color=COLORS[m])

    ax1.set(title="Sharpe Ratio vs. Risk Aversion (γ)", xlabel="γ", ylabel="Ann. Sharpe")
    ax2.set(title="Tracking Error vs. Risk Aversion (γ)", xlabel="γ", ylabel="Ann. Tracking Error")
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(OUT / "gamma_sensitivity.png", dpi=150)
    plt.close()


def plot_drawdowns(port_rets, title, path):
    """Plot peak-to-trough percentage drawdowns over time."""
    wealth = (1 + port_rets).cumprod()
    drawdown = (wealth / wealth.cummax() - 1) * 100

    ax = drawdown.plot(
        figsize=(10, 4.5),
        linewidth=2,
        color=[COLORS[c] for c in drawdown.columns],
    )
    ax.set(title=title, ylabel="Drawdown (%)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    returns = pd.read_csv(PROC / "returns.csv", index_col=0, parse_dates=True)
    n_train = int(len(returns) * 0.6)

    print("Running gamma sensitivity sweep...")
    plot_gamma_sensitivity(returns, n_train)

    rolling_rets = run_rolling(returns, window=n_train, rebal_freq=3)
    plot_drawdowns(rolling_rets, "Quarterly Rolling Out-of-Sample Drawdowns", OUT / "rolling_drawdowns.png")
    print(f"Saved gamma_sensitivity.png and rolling_drawdowns.png to {OUT}/")


if __name__ == "__main__":
    main()