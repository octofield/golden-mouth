"""把根目錄取得的原始貼文檔轉成 build_events_posts.py 讀得懂的 CSV。

來源（data/raw/tweets/source/，不進 git）：
- elonmusk-ALL-2025-12-10.json：馬斯克原創貼文＋引用（沒有回覆），到 2025-12-10
- djt_posts_dec2025.csv：川普 Truth Social＋Twitter/X，到 2025-12-31
- data/raw/tweets/musk_posts_all.csv（HF fdaudens/musk-tweets）：只取原創（X Update）補 ALL 檔的空洞
（elonmusk_tweets_2025-11-02...json 幾乎是 ALL 檔的子集、沒有 2023 年、內文截斷，不使用）

輸出：
- data/raw/tweets/musk_x_original.csv       created_at,type,text,url
- data/raw/tweets/trump_posts_2023_2025.csv created_at,platform,text,url,deleted_flag
用法：python scripts/convert_posts.py
"""
import html
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "tweets" / "source"
OUT = ROOT / "data" / "raw" / "tweets"
START = pd.Timestamp("2023-01-01", tz="UTC")
END = pd.Timestamp("2026-01-01", tz="UTC")


def clean(s):
    return s.fillna("").astype(str).map(html.unescape).str.strip()


def musk():
    d = pd.json_normalize(json.loads((SRC / "elonmusk-ALL-2025-12-10.json").read_text(encoding="utf-8")))
    d = d[d["author.screen_name"].str.lower() == "elonmusk"]
    ts = pd.to_datetime(d.created_at, format="%a %b %d %H:%M:%S %z %Y", utc=True)
    new = pd.DataFrame({"created_at": ts, "type": "X Original", "text": clean(d.text), "url": d.url})
    # ALL 檔在 2023-11-29 至 2023-12-24 有約 4 週空洞，另缺約 3% 原創：用 HF 資料集（到 2025-05-08）的
    # 原創貼文（X Update，不含回覆）補上同一秒沒出現在 ALL 檔的貼文
    hf = pd.read_csv(OUT / "musk_posts_all.csv", low_memory=False)
    hf = hf[hf.type == "X Update"]
    hf = pd.DataFrame({"created_at": pd.to_datetime(hf.created_at, utc=True, format="mixed"),
                       "type": "X Original (HF)", "text": clean(hf.text), "url": ""})
    hf = hf[~hf.created_at.dt.floor("s").isin(set(new.created_at.dt.floor("s")))]
    parts = [new, hf]
    dec = SRC / "musk_dec2025.csv"  # 選用：若之後取得 2025-12-11 到 12-31 的貼文（created_at,text,url），放這裡會一併併入
    if dec.exists():
        d2 = pd.read_csv(dec, encoding="utf-8-sig")
        parts.append(pd.DataFrame({"created_at": pd.to_datetime(d2.created_at, utc=True), "type": "X Original (API)",
                                   "text": clean(d2.text), "url": d2.url}))
    out = pd.concat(parts)
    out = out[(out.created_at >= START) & (out.created_at < END) & (out.text != "")]
    out = out.drop_duplicates(subset=["created_at", "text"]).sort_values("created_at")
    out.to_csv(OUT / "musk_x_original.csv", index=False)
    print("musk:", len(out), "(其中由 HF 補上", (out.type == "X Original (HF)").sum(), "則)",
          out.created_at.min(), out.created_at.max())


def trump():
    d = pd.read_csv(SRC / "djt_posts_dec2025.csv", low_memory=False)
    ts = pd.to_datetime(d.date, utc=True, format="mixed", errors="coerce")
    repost = d.repost_flag.astype(str).str.lower() == "true"
    out = pd.DataFrame({"created_at": ts, "platform": d.platform, "text": clean(d.text),
                        "url": d.post_url, "deleted_flag": d.deleted_flag})
    out = out[~repost & (out.created_at >= START) & (out.created_at < END) & (out.text != "")]
    out = out.drop_duplicates(subset=["created_at", "text"]).sort_values("created_at")
    out.to_csv(OUT / "trump_posts_2023_2025.csv", index=False)
    print("trump:", len(out), out.created_at.min(), out.created_at.max(), out.platform.value_counts().to_dict())


if __name__ == "__main__":
    musk()
    trump()
