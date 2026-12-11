"""工作包二：抓每家公司 2022–2026 的財報公布時間（Yahoo Finance），供排除清單使用。"""
import time

import pandas as pd
import yfinance as yf

from config import RAW, ROOT


def main():
    comp = pd.read_csv(ROOT / "data" / "company_dict.csv")
    rows = []
    for t in comp.ticker:
        for attempt in range(3):
            try:
                e = yf.Ticker(t).get_earnings_dates(limit=24)
                if e is not None:
                    for ts in e.index:
                        rows.append({"ticker": t, "earnings_ts": ts.tz_convert("UTC").strftime("%Y-%m-%d %H:%M")})
                break
            except Exception as ex:  # noqa: BLE001
                print(t, "retry", repr(ex)[:100])
                time.sleep(5)
        time.sleep(1)
    df = pd.DataFrame(rows)
    df.to_csv(RAW / "earnings_dates.csv", index=False)
    print(df.groupby("ticker").size().describe())
    print("no data:", sorted(set(comp.ticker) - set(df.ticker)))


if __name__ == "__main__":
    main()
