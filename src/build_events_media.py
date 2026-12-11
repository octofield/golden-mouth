"""擴充樣本：黃仁勳在台灣媒體（中央社）的談話 → 事件表。

做法：
  1. 讀 data/raw/media/cna_jensen.csv（id, title, pub, text）。
  2. 只保留「黃仁勳本人說的話」：段落要出現「黃仁勳」或以「他」開頭，且含引述動詞
     （表示／說／指出／強調／提到／透露／稱／讚…）或引號「」。
  3. 在這些段落中比對公司字典，事件單位 = 文章 × 公司，段落文字 = 該公司所在句子合併。
  4. 跳過台股盤勢文章（標題含「台股」「概念股」「股價」「漲停」）。
  5. 與既有黃仁勳演講事件 (股票代號, 對應交易日) 重複者剔除，避免同一天重複計算。

輸出：data/processed/events_media.csv
"""
import re

import pandas as pd

from common import effective_day, find_companies, load_company_dict, ticker_market
from config import PROC, RAW, SPEAKERS

SPEAKER = "黃仁勳"
OWN = SPEAKERS[SPEAKER]["own"]
# 「輝達執行長黃仁勳」只是頭銜，不算點名自家公司
TITLE = re.compile(r"輝達(?:（NVIDIA）|\(NVIDIA\))?(?:公司)?(?:執行長|創辦人|共同創辦人)?(?:暨執行長)?\s*(?=黃仁勳)")
SKIP_TITLE = re.compile(r"台股|概念股|股價|漲停|跌停|股王")
QUOTE_VERB = re.compile(r"表示|說|指出|強調|提到|透露|坦言|直言|讚|稱|認為|預期|感謝|宣布|「")
SENT_SPLIT = re.compile(r"(?<=[。！？；])")
START, END = pd.Timestamp("2023-01-01"), pd.Timestamp("2025-12-31 23:59")


def jensen_paragraphs(text):
    out = []
    for p in str(text).split("\n"):
        p = TITLE.sub("", p.strip())
        if not p or p.startswith("（中央社") and SPEAKER not in p:
            continue
        if (SPEAKER in p or p.startswith("他")) and QUOTE_VERB.search(p):
            out.append(p)
    return out


def main():
    cd = load_company_dict().set_index("ticker")
    df = pd.read_csv(RAW / "media" / "cna_jensen.csv", dtype=str).fillna("")
    rows = []
    for _, a in df.iterrows():
        ts_local = pd.Timestamp(a.pub)
        if not (START.tz_localize(ts_local.tz) <= ts_local <= END.tz_localize(ts_local.tz)):
            continue
        if SKIP_TITLE.search(a.title):
            continue
        sents = {}
        for p in jensen_paragraphs(a.text):
            for s in SENT_SPLIT.split(p):
                if not s.strip():
                    continue
                for tk, spans in find_companies(s).items():
                    sents.setdefault(tk, []).append((s.strip(), len(spans)))
        ts_utc = ts_local.tz_convert("UTC")
        for tk, lst in sents.items():
            uniq = list(dict.fromkeys(s for s, _ in lst))
            rows.append({
                "source_id": f"M{a.id}",
                "發言者": SPEAKER,
                "發言形式": "媒體談話",
                "平台": "中央社",
                "發言時間": ts_local.tz_convert("Asia/Taipei").strftime("%Y-%m-%d %H:%M"),
                "發言時間_utc": ts_utc.strftime("%Y-%m-%d %H:%M"),
                "段落文字": a.title + "。" + "".join(uniq),
                "被點名公司": cd.loc[tk, "name_zh"] if tk in cd.index else tk,
                "股票代號": tk,
                "點名類型": "自家" if tk == OWN else "他家",
                "提及次數": sum(n for _, n in lst),
                "活動": a.title,
            })
    ev = pd.DataFrame(rows)
    # 同一公司同一交易日只留一篇（取最早），並剔除與演講事件重複的 (ticker, day0)
    ev["_day0"] = [effective_day(pd.Timestamp(t).tz_localize("UTC"), ticker_market(k))
                   for t, k in zip(ev.發言時間_utc, ev.股票代號)]
    n0 = len(ev)
    ev = ev.sort_values("發言時間_utc").drop_duplicates(["股票代號", "_day0"], keep="first")
    n1 = len(ev)
    sp = pd.read_csv(PROC / "events_speech.csv")
    sp = sp[sp.發言者 == SPEAKER]
    sp_keys = {(k, effective_day(pd.Timestamp(t).tz_localize("UTC"), ticker_market(k)))
               for t, k in zip(sp.發言時間_utc, sp.股票代號)}
    ev = ev[[(k, d) not in sp_keys for k, d in zip(ev.股票代號, ev._day0)]]
    print(f"媒體事件：原始 {n0} → 同日去重 {n1} → 去除與演講重複 {len(ev)}")
    ev = ev.drop(columns="_day0").reset_index(drop=True)
    ev.to_csv(PROC / "events_media.csv", index=False)
    print(ev.groupby(["點名類型"]).size())
    print(ev.股票代號.value_counts().head(25))
    print("台股事件數：", ev.股票代號.str.contains(r"\.TW").sum())


if __name__ == "__main__":
    main()
