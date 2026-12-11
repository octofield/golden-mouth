"""工作包二：合併事件表、計算 CAR、貼標籤、標記排除事件。

輸出：
  data/processed/events.csv   事件表（共用欄位）
  data/processed/labels.csv   標籤表（共用欄位）
"""
import ftfy
import numpy as np
import pandas as pd

from common import car_detail, effective_day, ticker_market, trading_days
from config import AR_MODEL, EXCLUDE_MODE, K_SIGMA, PROC, RAW, ROOT, VARIANT, VPROC

SHARED_EVENT_COLS = ["事件編號", "發言者", "發言形式", "發言時間", "段落文字", "被點名公司", "股票代號", "點名類型"]


def merge_events():
    # 階段 4：貼文改由 build_events_posts.py 產生（馬斯克 X ＋ 川普 Truth Social），另加中央社媒體談話
    parts = [pd.read_csv(p) for p in [PROC / "events_speech.csv", PROC / "events_posts.csv", PROC / "events_media.csv"] if p.exists()]
    ev = pd.concat(parts, ignore_index=True)
    # 部分逐字稿與貼文有 UTF-8 被當成 Latin-1 解碼的亂碼（如 â€™），用 ftfy 修回
    ev["段落文字"] = ev.段落文字.astype(str).map(ftfy.fix_text)
    ev = ev.sort_values(["發言時間_utc", "股票代號"]).reset_index(drop=True)
    ev.insert(0, "事件編號", [f"E{i + 1:04d}" for i in range(len(ev))])
    return ev


def exclusion_days():
    """回傳 {(market or ticker): set(交易日)}：財報日與總經公布日影響到的交易日。"""
    macro = pd.read_csv(ROOT / "data" / "macro_dates.csv")
    # CPI 美東 08:30 公布、FOMC 美東 14:00 公布 → 換成各市場受影響的交易日
    hhmm = {"CPI": "08:30", "FOMC": "14:00"}
    macro_days = {"US": set(), "TW": set()}
    for _, r in (macro.iterrows() if "macro" in EXCLUDE_MODE else []):
        ts = pd.Timestamp(f"{r.date} {hhmm[r.type]}").tz_localize("America/New_York")
        for mk in macro_days:
            macro_days[mk].add(effective_day(ts, mk))
    earn = {}
    p = RAW / "earnings_dates.csv"
    if p.exists() and EXCLUDE_MODE != "none":
        e = pd.read_csv(p)
        for _, r in e.iterrows():
            try:
                mk = ticker_market(r.ticker)
            except KeyError:
                continue
            d = effective_day(pd.Timestamp(r.earnings_ts).tz_localize("UTC"), mk)
            earn.setdefault(r.ticker, set()).add(d)
    return macro_days, earn


def label_events(ev):
    macro_days, earn = exclusion_days()
    out = []
    for _, r in ev.iterrows():
        mk = ticker_market(r.股票代號)
        day0 = effective_day(pd.Timestamp(r.發言時間_utc).tz_localize("UTC"), mk)
        days = trading_days(mk)
        k = days.get_loc(day0) if day0 in days else None
        day1 = days[k + 1] if k is not None and k + 1 < len(days) else pd.NaT
        d = car_detail(r.股票代號, day0)
        c, sd, n_est = d["car"], d["sd"], d["n_est"]
        thr = K_SIGMA * sd * np.sqrt(2) if pd.notna(sd) else np.nan
        if pd.isna(c) or pd.isna(thr):
            lab = np.nan
        elif c > thr:
            lab = "漲"
        elif c < -thr:
            lab = "跌"
        else:
            lab = "沒反應"
        window = {day0, day1}
        reasons = []
        if window & macro_days[mk]:
            reasons.append("總經(FOMC/CPI)")
        if window & earn.get(r.股票代號, set()):
            reasons.append("財報")
        out.append({
            "事件編號": r.事件編號,
            "對應交易日": day0.strftime("%Y-%m-%d") if pd.notna(day0) else "",
            "累積異常報酬": c,
            "門檻": thr,
            "標籤": lab,
            "是否排除": "是" if reasons else "否",
            "排除原因": "、".join(reasons),
            "估計期天數": n_est,
            "beta": d["beta"],
        })
    return pd.DataFrame(out)


def main():
    ev = merge_events()
    lab = label_events(ev)
    # 事件表與分析版本無關：內容沒變就不重寫（避免其他版本執行時改到正在被讀的檔案）
    full = PROC / "events_full.csv"
    if not (full.exists() and pd.read_csv(full).equals(pd.read_csv(__import__("io").StringIO(ev.to_csv(index=False))))):
        ev.to_csv(full, index=False)
        ev[SHARED_EVENT_COLS].to_csv(PROC / "events.csv", index=False)
        print("events_full.csv 已更新")
    lab.to_csv(VPROC / "labels.csv", index=False)
    m = ev.merge(lab, on="事件編號")
    print("variant:", VARIANT, "| AR:", AR_MODEL, "| exclude:", EXCLUDE_MODE)
    print("events:", len(m), "| labelled:", m.標籤.notna().sum(), "| excluded:", (m.是否排除 == "是").sum())
    use = m[(m.是否排除 == "否") & m.標籤.notna()]
    print(pd.crosstab(use.發言者, use.標籤, margins=True))


if __name__ == "__main__":
    main()
