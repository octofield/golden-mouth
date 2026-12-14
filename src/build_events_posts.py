"""社群貼文 → 事件（馬斯克 X、川普 Truth Social、其他巨頭 X）。

一筆事件 = 同一位發言者 × 同一個交易日 × 同一家被點名公司；美股收盤後的貼文算到下一個交易日。
用法：python3 build_events_posts.py   （讀 data/raw/tweets/ 底下的設定檔清單）
"""
import pandas as pd

from build_events_tweets import load_tweets
from common import effective_day, find_companies, load_company_dict, ticker_market
from config import ALL_SPEAKERS, PROC, RAW

SOURCES = [  # (發言者, 檔名, 平台)；由 scripts/convert_posts.py 產生，全部發言者都只用原創貼文＋引用（不含回覆）
    ("馬斯克", "musk_x_original.csv", "X"),
    ("川普", "trump_posts_2023_2025.csv", "Truth Social"),  # 另含少數 X 貼文（同日同公司合併成一筆）
    ("納德拉", "x_satyanadella.csv", "X"),
    ("蘇姿丰", "x_LisaSu.csv", "X"),
    ("皮查伊", "x_sundarpichai.csv", "X"),
    ("奧特曼", "x_sama.csv", "X"),
]


def build():
    comp = load_company_dict().set_index("ticker")
    rows = []
    for spk, fn, platform in SOURCES:
        path = RAW / "tweets" / fn
        if not path.exists():
            print("skip (no file)", spk, fn)
            continue
        tw = load_tweets(path)
        own = ALL_SPEAKERS[spk]["own"]
        recs = []
        for _, t in tw.iterrows():
            for ticker in find_companies(t.text):
                day = effective_day(t.ts, ticker_market(ticker))
                if pd.notna(day):
                    recs.append({"ticker": ticker, "day": day, "ts": t.ts, "text": t.text})
        if not recs:
            continue
        m = pd.DataFrame(recs)
        for (ticker, day), g in m.groupby(["ticker", "day"]):
            g = g.sort_values("ts")
            ts = g.ts.iloc[0]
            rows.append({
                "source_id": f"P-{spk}-{day:%Y%m%d}",
                "發言者": spk, "發言形式": "貼文", "平台": platform,
                "發言時間": ts.tz_convert("Asia/Taipei").strftime("%Y-%m-%d %H:%M"),
                "發言時間_utc": ts.tz_convert("UTC").strftime("%Y-%m-%d %H:%M"),
                "段落文字": " ||| ".join(g.text.str.slice(0, 2000)),
                "被點名公司": comp.loc[ticker, "name_zh"], "股票代號": ticker,
                "點名類型": "自家" if ticker == own else "他家",
                "提及次數": len(g), "活動": platform,
            })
        print(spk, "posts:", len(tw), "| events:", sum(r["發言者"] == spk for r in rows))
    ev = pd.DataFrame(rows)
    ev.to_csv(PROC / "events_posts.csv", index=False)
    return ev


if __name__ == "__main__":
    build()
