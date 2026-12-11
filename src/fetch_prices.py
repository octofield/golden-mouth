"""工作包二：下載詞典中所有公司與大盤指數的日收盤價（還原權息）。"""
import time

import pandas as pd
import yfinance as yf

from config import MARKET_INDEX, PRICE_END, PRICE_START, RAW, ROBUST_INDEX, ROOT


def main():
    comp = pd.read_csv(ROOT / "data" / "company_dict.csv")
    tickers = sorted(set(comp.ticker) | set(MARKET_INDEX.values()) | set(ROBUST_INDEX.values()))
    frames = []
    for i in range(0, len(tickers), 15):
        batch = tickers[i:i + 15]
        for attempt in range(3):
            try:
                d = yf.download(batch, start=PRICE_START, end=PRICE_END, auto_adjust=True,
                                progress=False, threads=False)["Close"]
                frames.append(d)
                break
            except Exception as e:  # noqa: BLE001
                print("retry", batch, repr(e)[:120])
                time.sleep(10)
        time.sleep(2)
    px = pd.concat(frames, axis=1)
    px = px.loc[:, ~px.columns.duplicated()]
    px.index = pd.to_datetime(px.index).tz_localize(None)
    out = RAW / "prices" / "close.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    px.to_csv(out)
    missing = [t for t in tickers if t not in px.columns or px[t].notna().sum() < 200]
    print("saved", out, px.shape, "missing/short:", missing)


if __name__ == "__main__":
    main()
