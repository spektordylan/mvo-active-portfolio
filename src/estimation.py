"""
Estimate betas, Single-Factor covariance matrix, and momentum alphas
from any historical window of monthly returns.

Run standalone to test on the 60% in-sample window (first 36 months):
    python src/estimation.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path("data/processed")
BENCHMARK = "SPX"


def estimate_single_factor(returns_window, benchmark=BENCHMARK):
    """Estimate betas and the Single-Factor covariance matrix V = sigma_M^2 * b*b' + D."""
    stocks = returns_window.drop(columns=benchmark)
    mkt = returns_window[benchmark]

    mkt_var = mkt.var(ddof=1)
    betas = stocks.apply(lambda s: s.cov(mkt)) / mkt_var
    intercepts = stocks.mean() - betas * mkt.mean()

    # Residuals: e_i = r_i - a_i - beta_i * r_M
    predicted = np.outer(mkt.values, betas.values) + intercepts.values
    residuals = stocks - predicted
    resid_var = residuals.var(ddof=1)

    V_arr = mkt_var * np.outer(betas.values, betas.values) + np.diag(resid_var.values)
    assert np.linalg.eigvalsh(V_arr).min() > 0, "Covariance matrix is not positive definite!"

    V = pd.DataFrame(V_arr, index=stocks.columns, columns=stocks.columns)
    return betas, V


def estimate_momentum_alpha(returns_window, benchmark=BENCHMARK, lookback=12, skip=1, scale=0.005):
    """12-1 month momentum rank, centered at 0 and scaled to a monthly alpha."""
    stocks = returns_window.drop(columns=benchmark)
    end = -skip if skip > 0 else None
    cum_ret = (1 + stocks.iloc[-lookback:end]).prod() - 1

    # Rank from -1 (worst) to +1 (best), then scale
    rank_score = 2 * cum_ret.rank(pct=True) - 1
    return rank_score * scale


def estimate_inputs(returns_window, benchmark=BENCHMARK):
    """Return (alphas, betas, cov_matrix) for a given returns slice."""
    betas, V = estimate_single_factor(returns_window, benchmark=benchmark)
    alphas = estimate_momentum_alpha(returns_window, benchmark=benchmark)
    return alphas, betas, V


def main():
    returns = pd.read_csv(PROC / "returns.csv", index_col=0, parse_dates=True)
    n_train = int(len(returns) * 0.6)
    in_sample = returns.iloc[:n_train]

    alphas, betas, V = estimate_inputs(in_sample)
    min_eig = np.linalg.eigvalsh(V.values).min()

    print(f"In-sample window: {in_sample.index[0].date()} -> {in_sample.index[-1].date()} ({n_train} months)")
    print(f"Cov matrix shape: {V.shape} | Min eigenvalue: {min_eig:.6e}")
    print("\nTop 5 momentum alphas (monthly):\n", alphas.nlargest(5).round(4))
    print("\nTop 5 betas:\n", betas.nlargest(5).round(3))


if __name__ == "__main__":
    main()