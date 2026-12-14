"""工作包二（後期）：統計分析。

1. 標籤描述統計
2. 誰的嘴最靈：各發言者平均 |CAR| 與平均 CAR，bootstrap 95% 信賴區間
3. 講自家 vs 講別家、演講 vs 貼文：差異的 bootstrap 信賴區間
4. 外溢效應：演講／專訪／媒體談話中被點名的台股 vs 同一交易日沒被點名的台股
"""
import json

import numpy as np
import pandas as pd

from common import car, effective_day, load_company_dict
from config import SPEAKERS, MIN_EVENTS_FOR_RANKING, PROC, VPROC, RANDOM_STATE, RESULTS, ROOT
from evaluate import load_dataset

rng = np.random.default_rng(RANDOM_STATE)
B = 5000
CORE = list(SPEAKERS)  # 核心四人


def boot_mean(x, n=B):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(axis=1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def boot_diff(a, b, n=B):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ia = rng.integers(0, len(a), (n, len(a)))
    ib = rng.integers(0, len(b), (n, len(b)))
    d = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    return a.mean() - b.mean(), *np.percentile(d, [2.5, 97.5]), (d <= 0).mean()


def main():
    df = load_dataset()
    df["absCAR"] = df.累積異常報酬.abs()
    df["CAR_pct"] = df.累積異常報酬 * 100
    df["absCAR_pct"] = df.absCAR * 100
    # 標準化：|CAR| ÷ 該股兩日 CAR 的平常波動（= 門檻），消除「股票本身波動大」的影響
    df["absSCAR"] = df.absCAR / df.門檻
    out = {}

    # 1. 描述統計（含排除前）
    allev = pd.read_csv(PROC / "events_full.csv").merge(pd.read_csv(VPROC / "labels.csv"), on="事件編號")
    desc = allev.groupby(["發言者", "發言形式"]).agg(
        事件數=("事件編號", "size"),
        排除數=("是否排除", lambda x: (x == "是").sum()),
    ).reset_index()
    use_counts = pd.crosstab([df.發言者, df.發言形式], df.標籤)
    desc = desc.merge(use_counts.reset_index(), on=["發言者", "發言形式"], how="left")
    desc["可用事件"] = desc[["跌", "沒反應", "漲"]].sum(axis=1)
    desc.to_csv(RESULTS / "desc_events.csv", index=False)
    print(desc.to_string())

    # 2. 誰的嘴最靈
    rows = []
    for spk, g in df.groupby("發言者"):
        m, lo, hi = boot_mean(g.absCAR_pct)
        mc, lc, hc = boot_mean(g.CAR_pct)
        ms, ls, hs = boot_mean(g.absSCAR)
        rows.append({"發言者": spk, "事件數": len(g), "平均|SCAR|": ms, "|SCAR|_CI下界": ls, "|SCAR|_CI上界": hs, "平均|CAR|(%)": m, "|CAR|_CI下界": lo, "|CAR|_CI上界": hi,
                     "平均CAR(%)": mc, "CAR_CI下界": lc, "CAR_CI上界": hc,
                     "有反應比例": (g.標籤 != "沒反應").mean(), "納入排名": len(g) >= MIN_EVENTS_FOR_RANKING})
    rank = pd.DataFrame(rows).sort_values("平均|SCAR|", ascending=False)
    rank.to_csv(RESULTS / "speaker_ranking.csv", index=False)
    print(rank.round(3).to_string())

    # 兩兩比較（|CAR| 差異）
    pair = []
    spk = rank[rank.納入排名].發言者.tolist()
    for i in range(len(spk)):
        for j in range(i + 1, len(spk)):
            a = df[df.發言者 == spk[i]]
            b = df[df.發言者 == spk[j]]
            d, lo, hi, p = boot_diff(a.absSCAR, b.absSCAR)
            d2, lo2, hi2, _ = boot_diff(a.absCAR_pct, b.absCAR_pct)
            pair.append({"比較": f"{spk[i]} − {spk[j]}", "|SCAR|差異": d, "CI下界": lo, "CI上界": hi,
                         "|CAR|差異(百分點)": d2, "|CAR|_CI下界": lo2, "|CAR|_CI上界": hi2})
    pd.DataFrame(pair).to_csv(RESULTS / "speaker_pairwise.csv", index=False)
    print(pd.DataFrame(pair).round(3).to_string())

    # 3. 自家 vs 他家；演講 vs 貼文
    comp = []
    for name, mask_a, mask_b, sub in [
        ("講自家 − 講他家（全部）", df.點名類型 == "自家", df.點名類型 == "他家", df.index == df.index),
        ("講自家 − 講他家（馬斯克）", df.點名類型 == "自家", df.點名類型 == "他家", df.發言者 == "馬斯克"),
        ("講自家 − 講他家（演講）", df.點名類型 == "自家", df.點名類型 == "他家", df.發言形式 == "演講"),
        ("演講 − 貼文（他家）", df.發言形式 == "演講", df.發言形式 == "貼文", df.點名類型 == "他家"),
        ("講自家 − 講他家（專訪）", df.點名類型 == "自家", df.點名類型 == "他家", df.發言形式 == "專訪"),
        ("講自家 − 講他家（口頭：演講＋專訪）", df.點名類型 == "自家", df.點名類型 == "他家", df.發言形式.isin(["演講", "專訪"])),
        ("口頭 − 貼文（他家）", df.發言形式.isin(["演講", "專訪"]), df.發言形式 == "貼文", df.點名類型 == "他家"),
        ("核心四人 − Bonus 四人", df.發言者.isin(CORE), ~df.發言者.isin(CORE), df.index == df.index),
    ]:
        A, Bd = df[mask_a & sub], df[mask_b & sub]
        d, lo, hi, p = boot_diff(A.absSCAR, Bd.absSCAR)
        d2, lo2, hi2, _ = boot_diff(A.absCAR_pct, Bd.absCAR_pct)
        comp.append({"比較": name, "n_a": len(A), "n_b": len(Bd), "平均|SCAR|_a": A.absSCAR.mean(), "平均|SCAR|_b": Bd.absSCAR.mean(),
                     "|SCAR|差異": d, "CI下界": lo, "CI上界": hi, "有反應比例_a": (A.標籤 != "沒反應").mean(),
                     "有反應比例_b": (Bd.標籤 != "沒反應").mean(), "|CAR|差異(百分點)": d2, "|CAR|_CI下界": lo2, "|CAR|_CI上界": hi2})
    comp = pd.DataFrame(comp)
    comp.to_csv(RESULTS / "group_comparisons.csv", index=False)
    print(comp.round(3).to_string())

    # 4. 外溢效應（演講／專訪／媒體談話 × 台股；貼文不納入）
    cd = load_company_dict()
    tw_supply = cd[(cd.market == "TW")].ticker.tolist()
    ev = pd.read_csv(PROC / "events_full.csv").merge(pd.read_csv(VPROC / "labels.csv"), on="事件編號")
    sp = ev[(ev.發言形式 != "貼文") & (ev.是否排除 == "否")]
    # 演講與專訪用排定的開始時間；媒體談話用報導發布時間（該來源最早一筆事件的時間）
    sched = pd.concat([pd.read_csv(ROOT / "data" / "speeches.csv"), pd.read_csv(ROOT / "data" / "interviews.csv")],
                      ignore_index=True).set_index("speech_id")
    spill = []
    for sid, g in sp.groupby("source_id"):
        named = set(g.股票代號) & set(tw_supply)
        if not named:
            continue
        if sid in sched.index:
            st = pd.Timestamp(sched.loc[sid, "start_local"]).tz_localize(sched.loc[sid, "tz"]).tz_convert("UTC")
        else:
            st = pd.to_datetime(g.發言時間_utc).min().tz_localize("UTC")
        day0 = effective_day(st, "TW")
        for t in tw_supply:
            c, sd, n = car(t, day0)
            if pd.isna(c):
                continue
            spill.append({"source_id": sid, "活動": g.活動.iloc[0], "發言者": g.發言者.iloc[0], "發言形式": g.發言形式.iloc[0],
                          "股票代號": t, "被點名": t in named, "CAR(%)": c * 100})
    spill = pd.DataFrame(spill)
    spill.to_csv(RESULTS / "spillover_detail.csv", index=False)
    by = spill.groupby(["source_id", "活動", "發言者", "發言形式", "被點名"])["CAR(%)"].mean().unstack()
    by.columns = ["沒被點名平均CAR(%)", "被點名平均CAR(%)"]
    by = by.dropna()
    by["差異"] = by["被點名平均CAR(%)"] - by["沒被點名平均CAR(%)"]
    by.to_csv(RESULTS / "spillover_by_speech.csv")
    for form, gb in by.groupby(level="發言形式"):
        out[f"spillover_{form}"] = {"差異(來源bootstrap)": boot_mean(gb["差異"].values), "來源數": int(len(gb))}
    print(by.round(3).to_string())
    a, b = spill[spill.被點名]["CAR(%)"], spill[~spill.被點名]["CAR(%)"]
    m_named = boot_mean(a); m_un = boot_mean(b)
    # 以「場次」為單位 bootstrap 被點名−沒被點名差異（同一場的公司報酬相關，不能當獨立樣本）
    diffs = by["差異"].values
    d_mean, d_lo, d_hi = boot_mean(diffs)
    out["spillover"] = {"被點名": m_named, "沒被點名": m_un, "差異(來源bootstrap)": (d_mean, d_lo, d_hi),
                        "來源數": int(len(by)), "被點名公司次數": int(len(a)), "沒被點名公司次數": int(len(b))}
    print(out["spillover"])
    (RESULTS / "stats_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()


def placebo():
    """安慰劑檢定：同一檔股票的非事件日 |SCAR| 與「有反應比例」，作為『沒有發言時』的基準。

    用該股期間內「所有」合格的非事件日取平均（不抽樣）。原本每筆事件隨機抽 30 天，|SCAR| 分布厚尾，
    抽樣誤差可讓 E1 等檢定的估計值差到 ±0.04，且事件重新編號就會改變結果；改用全部候選日後沒有抽樣誤差、結果固定。
    """
    from common import ticker_market, trading_days
    df = load_dataset()
    df["absSCAR"] = df.累積異常報酬.abs() / df.門檻
    df["有反應"] = df.標籤 != "沒反應"
    from make_labels import exclusion_days
    macro_days, earn = exclusion_days()
    cache = {}  # (股票, 日期) → |SCAR|，同一檔股票的候選日在不同事件間大量重複

    def scar(ticker, day):
        if (ticker, day) not in cache:
            c, sd, n = car(ticker, day)
            cache[(ticker, day)] = abs(c) / (sd * np.sqrt(2)) if pd.notna(c) and pd.notna(sd) else np.nan
        return cache[(ticker, day)]

    rows = []
    for _, r in df.iterrows():
        mk = ticker_market(r.股票代號)
        days = trading_days(mk)
        days = days[(days >= "2023-01-01") & (days <= "2025-12-15")]
        # 安慰劑日套用和事件相同的排除規則：[0,+1] 碰到總經或該股財報日就不用
        bad = macro_days[mk] | earn.get(r.股票代號, set())
        nxt = pd.Series(days[1:].tolist() + [pd.NaT], index=days)
        ok = [d for d in days if d != pd.Timestamp(r.對應交易日) and d not in bad and nxt[d] not in bad]
        vals = np.array([scar(r.股票代號, d) for d in ok])
        vals = vals[~np.isnan(vals)]
        rows.append({"事件編號": r.事件編號, "發言者": r.發言者, "點名類型": r.點名類型, "發言形式": r.發言形式,
                     "事件|SCAR|": r.absSCAR, "安慰劑|SCAR|": vals.mean(), "事件有反應": r.有反應,
                     "安慰劑有反應比例": (vals > 1).mean()})
    p = pd.DataFrame(rows)
    p.to_csv(RESULTS / "placebo_detail.csv", index=False)
    summ = []
    # 情境 = 發言形式 × 點名類型（演講／專訪／貼文／媒體談話 × 自家／他家）
    contexts = [(f"{f}・{t}", p[(p.發言形式 == f) & (p.點名類型 == t)])
                for f in ["演講", "專訪", "貼文", "媒體談話"] for t in ["自家", "他家"]]
    contexts = [(n, g) for n, g in contexts if len(g) > 0]
    for name, g in [("全部", p)] + list(p.groupby("發言者")) + contexts:
        d = (g["事件|SCAR|"] - g["安慰劑|SCAR|"]).values
        m, lo, hi = boot_mean(d)
        dr = (g["事件有反應"].astype(float) - g["安慰劑有反應比例"]).values
        m2, lo2, hi2 = boot_mean(dr)
        summ.append({"組別": name, "事件數": len(g), "事件平均|SCAR|": g["事件|SCAR|"].mean(), "安慰劑平均|SCAR|": g["安慰劑|SCAR|"].mean(),
                     "差異": m, "CI下界": lo, "CI上界": hi, "事件有反應比例": g["事件有反應"].mean(),
                     "安慰劑有反應比例": g["安慰劑有反應比例"].mean(), "比例差異": m2, "比例CI下界": lo2, "比例CI上界": hi2})
    s = pd.DataFrame(summ)
    s.to_csv(RESULTS / "placebo_summary.csv", index=False)
    print(s.round(3).to_string())


if __name__ == "__main__" and True:
    placebo()
