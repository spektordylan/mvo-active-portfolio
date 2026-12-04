"""
Run static (60/40) and quarterly rolling-window out-of-sample backtests.

Run from the repo root:  python src/backtest.py
Saves cumulative value plots to outputs/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from estimation import estimate_inputs
from optimize import solve_portfolio

PROC = Path("data/processed")
OUT = Path("outputs")
MODELS = ["long_only", "130_30", "long_short"]
COLORS = {
    "SPX": "tab:red",
    "long_only": "tab:blue",
    "130_30": "tab:orange",
    "long_short": "tab:green",
}


def run_static(returns, n_train):
    """Optimize once on the first n_train months, test on the remainder."""
    in_sample = returns.iloc[:n_train]
    oos = returns.iloc[n_train:]
    oos_stocks = oos.drop(columns="SPX")

    alphas, betas, V = estimate_inputs(in_sample)
    port_rets = {"SPX": oos["SPX"]}

    for m in MODELS:
        w = solve_portfolio(alphas, betas, V, model=m)
        port_rets[m] = oos_stocks @ w

    return pd.DataFrame(port_rets)


def run_rolling(returns, window=36, rebal_freq=3):
    """Re-estimate on a fixed rolling window and rebalance every rebal_freq months."""
    oos = returns.iloc[window:]
    port_rets = pd.DataFrame(index=oos.index, columns=MODELS, dtype=float)
    port_rets["SPX"] = oos["SPX"]

    for start in range(window, len(returns), rebal_freq):
        train_slice = returns.iloc[start - window : start]
        test_slice = returns.iloc[start : start + rebal_freq].drop(columns="SPX")

        alphas, betas, V = estimate_inputs(train_slice)
        for m in MODELS:
            w = solve_portfolio(alphas, betas, V, model=m)
            port_rets.loc[test_slice.index, m] = test_slice @ w

    return port_rets


def summarize(port_rets):
    """Compute annualized performance and benchmark-relative metrics (r_f = 0)."""
    bench = port_rets["SPX"]
    rows = []
    for col in port_rets.columns:
        r = port_rets[col]
        ann_ret = r.mean() * 12
        ann_vol = r.std(ddof=1) * np.sqrt(12)
        sharpe = ann_ret / ann_vol

        if col == "SPX":
            te, ir = np.nan, np.nan
        else:
            active = r - bench
            te = active.std(ddof=1) * np.sqrt(12)
            ir = (active.mean() * 12) / te

        rows.append(
            {
                "Model": col,
                "Ann Return": ann_ret,
                "Ann Vol": ann_vol,
                "Sharpe": sharpe,
                "Tracking Error": te,
                "Info Ratio": ir,
            }
        )
    return pd.DataFrame(rows).set_index("Model")


def plot_wealth(port_rets, title, path):
    """Plot cumulative value of $1 invested across the out-of-sample period."""
    wealth = (1 + port_rets).cumprod()
    ax = wealth.plot(
        figsize=(10, 5),
        linewidth=2,
        color=[COLORS[c] for c in wealth.columns],
    )
    ax.set_title(title)
    ax.set_ylabel("Portfolio Value ($1 Initial)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    returns = pd.read_csv(PROC / "returns.csv", index_col=0, parse_dates=True)
    n_train = int(len(returns) * 0.6)

    static_rets = run_static(returns, n_train)
    rolling_rets = run_rolling(returns, window=n_train, rebal_freq=3)

    print("=== STATIC 60/40 OUT-OF-SAMPLE ===")
    print(summarize(static_rets).round(4))
    plot_wealth(static_rets, "Static 60/40 Out-of-Sample ($1 Invested)", OUT / "static_wealth.png")

    print("\n=== QUARTERLY ROLLING OUT-OF-SAMPLE ===")
    print(summarize(rolling_rets).round(4))
    plot_wealth(rolling_rets, "Quarterly Rolling Out-of-Sample ($1 Invested)", OUT / "rolling_wealth.png")


if __name__ == "__main__":
    main()