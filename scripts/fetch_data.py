"""Download daily adjusted close prices from Yahoo Finance (via yfinance) and cache them to data/prices.csv."""
import sys
from pathlib import Path

import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from statarb.universe import END, START, all_tickers  # noqa: E402

if __name__ == "__main__":
    tickers = all_tickers()
    px = yf.download(tickers, start=START, end=END, auto_adjust=True, progress=False)["Close"]
    px = px.dropna(axis=1, thresh=int(0.5 * len(px)))
    out = ROOT / "data" / "prices.csv"
    out.parent.mkdir(exist_ok=True)
    px.to_csv(out, float_format="%.6f")
    print(f"saved {px.shape[1]} tickers x {px.shape[0]} days to {out}")
    missing = sorted(set(tickers) - set(px.columns))
    if missing:
        print("dropped (insufficient history):", missing)
