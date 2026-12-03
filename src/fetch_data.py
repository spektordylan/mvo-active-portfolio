"""
Download monthly prices, fundamentals, and the S&P 500 via yfinance.

Run once from the repo root:  python src/fetch_data.py
Outputs go to data/raw/ so the rest of the project works from saved files.
"""

from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

RAW = Path("data/raw")
PROC = Path("data/processed")
BENCHMARK = "^GSPC"
N_MONTHS = 60


def month_window(n_months=N_MONTHS):
    """Start/end dates for monthly bars.

    End is the first day of the current month (exclusive), which drops the
    partial current-month bar. Start is n_months + 1 months earlier.
    """
    end = pd.Timestamp(date.today()).replace(day=1)
    start = end - pd.DateOffset(months=n_months + 1)
    return start, end


def fetch_prices(tickers, start, end):
    """Dividend-adjusted monthly closes for tickers + the benchmark."""
    px = yf.download(
        list(tickers) + [BENCHMARK],
        start=start,
        end=end,
        interval="1mo",
        auto_adjust=True,
        progress=False,
    )["Close"]
    return px


def fetch_fundamentals(tickers):
    """Market cap, average volume, price, analyst target, sector (snapshot)."""
    rows = []
    for t in tickers:
        try:
            info = yf.Ticker(t).info
        except Exception:
            info = {}
        rows.append(
            {
                "ticker": t,
                "market_cap": info.get("marketCap"),
                "avg_volume": info.get("averageVolume"),
                "price": info.get("currentPrice") or info.get("regularMarketPrice"),
                "target_mean_price": info.get("targetMeanPrice"),
                "sector": info.get("sector"),
            }
        )
    out = pd.DataFrame(rows)
    out["retrieved"] = date.today().isoformat()
    return out

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    tickers = pd.read_csv(PROC / "universe.csv")["ticker"].tolist()
    start, end = month_window()
    print(f"Downloading monthly prices {start.date()} -> {end.date()} for {len(tickers)} stocks")

    prices = fetch_prices(tickers, start, end)
    prices.to_csv(RAW / "prices_monthly.csv")

    returns = prices.pct_change().dropna()
    returns = returns.rename(columns={BENCHMARK: "SPX"})
    returns.to_csv(PROC / "returns.csv")
    print(f"Saved returns with shape {returns.shape} to {PROC / 'returns.csv'}")


if __name__ == "__main__":
    main()