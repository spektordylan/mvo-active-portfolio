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
BENCHMARK = "^SP500TR"
FALLBACK_BENCHMARK = "SPY"
N_MONTHS = 60


def month_window(n_months=N_MONTHS):
    """Start/end dates for monthly bars.

    End is pinned to 2026-12-01 (exclusive) for reproducibility.
    Start is n_months + 1 months earlier.
    """
    end = pd.Timestamp("2026-12-01")
    start = end - pd.DateOffset(months=n_months + 1)
    return start, end


def fetch_prices(tickers, start, end):
    """Dividend-adjusted monthly closes for tickers + total-return benchmark."""
    bench = BENCHMARK
    px = yf.download(
        list(tickers) + [bench],
        start=start,
        end=end,
        interval="1mo",
        auto_adjust=True,
        progress=False,
    )["Close"]

    if bench not in px.columns or px[bench].dropna().shape[0] < N_MONTHS + 1:
        print(f"Benchmark {bench} returned insufficient monthly history; falling back to {FALLBACK_BENCHMARK}")
        px = px.drop(columns=[bench], errors="ignore")
        bench = FALLBACK_BENCHMARK
        spy = yf.download(
            bench,
            start=start,
            end=end,
            interval="1mo",
            auto_adjust=True,
            progress=False,
        )["Close"]
        px[bench] = spy.squeeze()

    print(f"Using benchmark: {bench} ({px[bench].dropna().shape[0]} monthly bars)")
    return px, bench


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

    prices, used_bench = fetch_prices(tickers, start, end)
    prices.to_csv(RAW / "prices_monthly.csv")

    returns = prices.pct_change().dropna()
    returns = returns.rename(columns={used_bench: "SPX"})
    returns.to_csv(PROC / "returns.csv")
    print(f"Saved returns with shape {returns.shape} to {PROC / 'returns.csv'}")


if __name__ == "__main__":
    main()