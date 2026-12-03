"""
Build a stratified random sample of 50 S&P 500 stocks present before Nov 2021.
Run once from the repo root:  python src/universe_stratified.py
"""

from pathlib import Path
import pandas as pd

PROC = Path("data/processed")
URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
CUTOFF = "2021-11-01"
N_STOCKS = 50
SEED = 42


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    # User-Agent avoids wikipedia blocking default pandas requests
    tables = pd.read_html(URL, storage_options={"User-Agent": "Mozilla/5.0"})
    sp500 = tables[0].copy()

    # keep stocks already in the index before our start date
    sp500["Date added"] = pd.to_datetime(sp500["Date added"], errors="coerce")
    eligible = sp500[sp500["Date added"] < CUTOFF].copy()
    eligible["ticker"] = eligible["Symbol"].str.replace(".", "-", regex=False)

    # stratified sample proportional to sector counts
    frac = N_STOCKS / len(eligible)
    parts = [
        g.sample(max(1, round(len(g) * frac)), random_state=SEED)
        for _, g in eligible.groupby("GICS Sector")
    ]
    sample = pd.concat(parts)

    # trim or top up to hit exactly N_STOCKS
    if len(sample) > N_STOCKS:
        sample = sample.sample(N_STOCKS, random_state=SEED)
    elif len(sample) < N_STOCKS:
        remaining = eligible.drop(sample.index)
        extra = remaining.sample(N_STOCKS - len(sample), random_state=SEED)
        sample = pd.concat([sample, extra])

    out = sample[["ticker", "GICS Sector", "Date added"]].rename(columns={"GICS Sector": "sector"})
    out.to_csv(PROC / "universe.csv", index=False)
    print(f"Saved {len(out)} stratified stocks to {PROC / 'universe.csv'}")
    print(out["sector"].value_counts())


if __name__ == "__main__":
    main()