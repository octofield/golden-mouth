"""工作包三：把馬斯克的貼文整理成事件。

一筆事件 = 同一個交易日 × 同一家被點名公司。美股收盤（美東 16:00）後的貼文算到下一個
交易日；同一交易日提到同一家公司的多則貼文合併成一筆。轉推（RT）不算。
"""
import re
import sys

import pandas as pd

from common import effective_day, find_companies, load_company_dict, ticker_market
from config import END, PROC, RAW, SPEAKERS, START

TEXT_COLS = ["text", "fullText", "full_text", "content", "tweet", "Tweets", "Text"]
TIME_COLS = ["createdAt", "created_at", "date", "Date", "timestamp", "datetime"]


def load_tweets(path):
    df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")  # 容許 Excel 存檔帶 BOM 的 CSV
    tcol = next(c for c in TEXT_COLS if c in df.columns)
    dcol = next(c for c in TIME_COLS if c in df.columns)
    out = pd.DataFrame({"text": df[tcol].fillna("").astype(str), "ts": pd.to_datetime(df[dcol], utc=True, errors="coerce")})
    for c in ["isRetweet", "is_retweet"]:
        if c in df.columns:
            out = out[~df[c].astype(str).str.lower().isin(["true", "1"])]
    out = out.dropna(subset=["ts"])
    out = out[~out.text.str.startswith("RT @") & ~out.text.str.startswith("RT:") & (out.text.str.strip() != "")]
    out = out[(out.ts >= pd.Timestamp(START, tz="UTC")) & (out.ts <= pd.Timestamp(END, tz="UTC") + pd.Timedelta(days=1))]
    # 去掉開頭的回覆對象 @帳號，避免「回覆 @Tesla」被當成點名
    out["text"] = out.text.str.replace(r"^(?:@\w+\s+)+", "", regex=True)
    out["text"] = out.text.str.replace(r"https?://\S+", "", regex=True).str.strip()
    return out.drop_duplicates(subset=["text", "ts"]).sort_values("ts").reset_index(drop=True)


def build(path):
    tw = load_tweets(path)
    print("tweets in range:", len(tw), tw.ts.min(), tw.ts.max())
    comp = load_company_dict().set_index("ticker")
    own = SPEAKERS["馬斯克"]["own"]
    recs = []
    for _, t in tw.iterrows():
        for ticker in find_companies(t.text):
            day = effective_day(t.ts, ticker_market(ticker))
            if pd.isna(day):
                continue
            recs.append({"ticker": ticker, "day": day, "ts": t.ts, "text": t.text})
    m = pd.DataFrame(recs)
    rows = []
    for (ticker, day), g in m.groupby(["ticker", "day"]):
        g = g.sort_values("ts")
        ts = g.ts.iloc[0]
        rows.append({
            "source_id": f"TW-{day:%Y%m%d}",
            "發言者": "馬斯克",
            "發言形式": "貼文",
            "發言時間": ts.tz_convert("Asia/Taipei").strftime("%Y-%m-%d %H:%M"),
            "發言時間_utc": ts.tz_convert("UTC").strftime("%Y-%m-%d %H:%M"),
            "段落文字": " ||| ".join(g.text),
            "被點名公司": comp.loc[ticker, "name_zh"],
            "股票代號": ticker,
            "點名類型": "自家" if ticker == own else "他家",
            "提及次數": len(g),
            "活動": "X",
        })
    ev = pd.DataFrame(rows)
    ev.to_csv(PROC / "events_tweets.csv", index=False)
    print(ev.groupby(["點名類型"]).size())
    print(ev.股票代號.value_counts().head(15))
    return ev


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else RAW / "tweets" / "musk_posts.csv")
