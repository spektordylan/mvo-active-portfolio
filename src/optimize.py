"""
Mean-variance portfolio optimizer for long-only, 130/30, and long-short models.

Run standalone to test on the 60% in-sample window:
    python src/optimize.py
"""

from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd

from estimation import estimate_inputs

PROC = Path("data/processed")


def solve_portfolio(
    alphas,
    betas,
    V,
    model="long_only",
    gamma=5.0,
    max_pos=0.10,
    max_gross=2.0,
):
    """Solve max alpha'x - 0.5 * gamma * x'Vx subject to beta=1 and model rules."""
    n = len(alphas)
    x = cp.Variable(n)

    # cp.psd_wrap ensures CVXPY recognizes V as positive semi-definite
    risk = cp.quad_form(x, cp.psd_wrap(V.values))
    objective = cp.Maximize(alphas.values @ x - 0.5 * gamma * risk)

    # base constraints: fully invested and beta = 1
    constraints = [
        cp.sum(x) == 1,
        betas.values @ x == 1,
    ]

    if model == "long_only":
        constraints += [x >= 0, x <= max_pos]
    elif model == "130_30":
        y = cp.Variable(n, nonneg=True)
        constraints += [
            x >= -y,
            cp.sum(y) <= 0.30,
            x >= -max_pos,
            x <= max_pos,
        ]
    elif model == "long_short":
        constraints += [
            cp.norm1(x) <= max_gross,
            x >= -max_pos,
            x <= max_pos,
        ]
    else:
        raise ValueError(f"Unknown model: {model}")

    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.OSQP)

    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"{model} solver failed with status: {prob.status}")

    return pd.Series(x.value, index=alphas.index)


def main():
    returns = pd.read_csv(PROC / "returns.csv", index_col=0, parse_dates=True)
    in_sample = returns.iloc[: int(len(returns) * 0.6)]
    alphas, betas, V = estimate_inputs(in_sample)

    for m in ["long_only", "130_30", "long_short"]:
        w = solve_portfolio(alphas, betas, V, model=m)
        gross = w.abs().sum()
        short_exp = -w[w < 0].sum()
        port_beta = w @ betas
        print(f"{m:10s} | beta={port_beta:.3f} | gross={gross:.2f} | short={short_exp:.2f}")


if __name__ == "__main__":
    main()