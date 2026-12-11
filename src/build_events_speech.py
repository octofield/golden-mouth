"""工作包一：把演講與專訪逐字稿切成事件（data/speeches.csv ＋ data/interviews.csv）。

一筆事件 = 一場演講 × 一家被點名公司。同一場演講多次提到同一家公司時，把每次提到前後
WINDOW 個字的段落合併成一筆，避免同一天、同一檔股票的多筆事件共用同一個標籤而灌水。
"""
import json
import re

import pandas as pd

from common import find_companies, load_company_dict
from config import ALL_SPEAKERS as SPEAKERS, PROC, RAW, ROOT

WINDOW = 40  # 提到公司前後各取幾個英文字


def load_snippets(speech_id):
    data = json.loads((RAW / "transcripts" / f"{speech_id}.json").read_text(encoding="utf-8"))
    # 字幕時間若出現超過 15 分鐘的跳躍（解析錯誤），之後的片段捨棄
    for i in range(1, len(data)):
        if data[i]["start"] - data[i - 1]["start"] > 900:
            data = data[:i]
            break
    text_parts, offsets = [], []
    pos = 0
    for s in data:
        t = re.sub(r"\[(music|applause|laughter|cheering)\]", " ", s["text"], flags=re.I)
        t = re.sub(r"\s+", " ", t).strip()
        if not t:
            continue
        offsets.append((pos, s["start"]))
        text_parts.append(t)
        pos += len(t) + 1
    return " ".join(text_parts), offsets


def time_at(offsets, char_pos):
    """字元位置 → 影片中的秒數（取該字所在字幕片段的開始時間）。"""
    lo, hi = 0, len(offsets) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if offsets[mid][0] <= char_pos:
            lo = mid
        else:
            hi = mid - 1
    return offsets[lo][1]


def word_spans(text):
    return [m.span() for m in re.finditer(r"\S+", text)]


def build():
    speeches = pd.read_csv(ROOT / "data" / "speeches.csv").assign(form="演講")
    # 階段 4：專訪與 Bonus 大會（Google I/O、OpenAI DevDay），form 欄位為「專訪」或「演講」
    extra = ROOT / "data" / "interviews.csv"
    if extra.exists():
        speeches = pd.concat([speeches, pd.read_csv(extra)], ignore_index=True)
    comp = load_company_dict().set_index("ticker")
    rows = []
    for _, sp in speeches.iterrows():
        path = RAW / "transcripts" / f"{sp.speech_id}.json"
        if not path.exists():
            print("skip (no transcript)", sp.speech_id, sp.event)
            continue
        text, offsets = load_snippets(sp.speech_id)
        words = word_spans(text)
        starts = [w[0] for w in words]
        start_ts = pd.Timestamp(sp.start_local).tz_localize(sp.tz)
        own = SPEAKERS[sp.speaker]["own"]
        for ticker, spans in find_companies(text).items():
            # 每次提到 → [字索引範圍]，再合併重疊的範圍
            ranges = []
            for a, _ in spans:
                wi = max(0, pd.Index(starts).searchsorted(a, side="right") - 1)
                ranges.append([max(0, wi - WINDOW), min(len(words) - 1, wi + WINDOW)])
            ranges.sort()
            merged = [ranges[0]]
            for r in ranges[1:]:
                if r[0] <= merged[-1][1] + 1:
                    merged[-1][1] = max(merged[-1][1], r[1])
                else:
                    merged.append(r)
            passages = [text[words[a][0]:words[b][1]] for a, b in merged]
            first_sec = time_at(offsets, spans[0][0])
            ts = start_ts + pd.Timedelta(seconds=float(first_sec))
            rows.append({
                "source_id": sp.speech_id,
                "發言者": sp.speaker,
                "發言形式": sp.form,
                "發言時間": ts.tz_convert("Asia/Taipei").strftime("%Y-%m-%d %H:%M"),
                "發言時間_utc": ts.tz_convert("UTC").strftime("%Y-%m-%d %H:%M"),
                "段落文字": " … ".join(passages),
                "被點名公司": comp.loc[ticker, "name_zh"],
                "股票代號": ticker,
                "點名類型": "自家" if (own is not None and ticker == own) else "他家",
                "提及次數": len(spans),
                "活動": sp.event,
            })
    ev = pd.DataFrame(rows)
    PROC.mkdir(parents=True, exist_ok=True)
    ev.to_csv(PROC / "events_speech.csv", index=False)
    print(ev.groupby(["發言者", "點名類型"]).size())
    return ev


if __name__ == "__main__":
    build()
