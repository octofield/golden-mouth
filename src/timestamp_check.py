"""階段三：演講時間戳不確定性的影響評估。

speeches.csv 多數場次的開講時間來自「活動排程」，與實際開講時間可能差幾十分鐘到數小時。
只有事件時間靠近收盤（前後數小時）時，誤差才會讓事件被分到不同的交易日。
本腳本做兩件事：
1. 把每場演講的時間整體平移 ±0.5、±1、±2、±3 小時，統計有多少事件會換交易日。
2. 平移後重算 CAR / |SCAR|，檢查主結論（H7：演講自家 − 他家）是否穩定；
   另做「剔除距離收盤 1.5 小時內」的版本。
3. 專訪時間：E2／E3／E6 改用「只用 podcast 專訪」「專訪全部提前一個交易日」重算（timestamp_interviews.csv）。

輸出：results/<版本>/timestamp_*.csv
"""
import numpy as np
import pandas as pd

from common import car_detail, effective_day, ticker_market, trading_days
from config import MARKET_CLOSE, MARKET_TZ, RESULTS, VARIANT
from evaluate import load_dataset
from robustness import _own_vs_other, _vs_placebo, cluster_boot_diff

SHIFTS = [-2, -1, -0.5, 0, 0.5, 1, 2]


def hours_to_close(ts_utc, market):
    loc = ts_utc.tz_convert(MARKET_TZ[market])
    hh, mm = map(int, MARKET_CLOSE[market].split(":"))
    return (loc - loc.replace(hour=hh, minute=mm, second=0, microsecond=0)).total_seconds() / 3600


def main():
    print("variant:", VARIANT)
    df = load_dataset()
    sch = pd.concat([pd.read_csv("../data/speeches.csv"), pd.read_csv("../data/interviews.csv")],
                    ignore_index=True).set_index("speech_id")
    sp = df[df.發言形式 == "演講"].copy()
    sp["time_source"] = sp.source_id.map(sch.time_source)
    sp["mk"] = sp.股票代號.map(ticker_market)
    sp["ts"] = pd.to_datetime(sp.發言時間_utc).dt.tz_localize("UTC")
    sp["dist_close_h"] = [hours_to_close(t, m) for t, m in zip(sp.ts, sp.mk)]
    sp["cluster"] = sp.source_id
    own = (sp.點名類型 == "自家").astype(int).values

    # 1. 換交易日的事件數
    base_day = [effective_day(t, m) for t, m in zip(sp.ts, sp.mk)]
    rows = []
    for h in [0.5, 1, 2, 3]:
        chg = np.zeros(len(sp), bool)
        for s in (-h, h):
            chg |= np.array([effective_day(t + pd.Timedelta(hours=s), m) != b for t, m, b in zip(sp.ts, sp.mk, base_day)])
        rows.append({"整體平移(±小時)": h, "會換交易日的事件": int(chg.sum()), "比例": chg.mean(),
                     "其中自家事件": int((chg & (own == 1)).sum()),
                     "event schedule 場次的事件": int((chg & (sp.time_source == "event schedule")).sum())})
    imp = pd.DataFrame(rows)
    imp.to_csv(RESULTS / "timestamp_impact.csv", index=False)
    print(imp.round(3).to_string())

    # 2. 平移後重算主結論
    out = []
    for s in SHIFTS:
        scar = []
        for _, r in sp.iterrows():
            day0 = effective_day(r.ts + pd.Timedelta(hours=s), r.mk)
            d = car_detail(r.股票代號, day0)
            scar.append(abs(d["car"]) / (d["sd"] * np.sqrt(2)) if pd.notna(d["car"]) and pd.notna(d["sd"]) else np.nan)
        x = sp.assign(S=scar)
        ok = x.S.notna().values
        est, se, lo, hi, p, k = cluster_boot_diff(x.S.values[ok], own[ok], x.cluster.values[ok])
        out.append({"設定": f"整體平移 {s:+g} 小時", "事件數": int(ok.sum()), "自家事件": int(own[ok].sum()),
                    "自家−他家": est, "CI下界": lo, "CI上界": hi, "p值": p})
    # 剔除距離收盤 1.5 小時內
    for w in (1.5, 3):
        keep = (sp.dist_close_h.abs() >= w).values
        x = sp[keep]
        est, se, lo, hi, p, k = cluster_boot_diff(x.absSCAR.values if "absSCAR" in x else (x.累積異常報酬.abs() / x.門檻).values,
                                                  own[keep], x.cluster.values)
        out.append({"設定": f"剔除距離收盤 <{w} 小時", "事件數": int(keep.sum()), "自家事件": int(own[keep].sum()),
                    "自家−他家": est, "CI下界": lo, "CI上界": hi, "p值": p})
    res = pd.DataFrame(out)
    res.to_csv(RESULTS / "timestamp_sensitivity.csv", index=False)
    print(res.round(3).to_string())

    interview_check(df, sch)


def interview_check(df, sch):
    """3. 專訪以 YouTube 上架時間為發言時間；電視與現場活動可能早於上架。
    E2／E3／E6 改成「只用 podcast 專訪」與「專訪全部提前一個交易日」各算一次。"""
    pl = pd.read_csv(RESULTS / "placebo_detail.csv")[["事件編號", "安慰劑|SCAR|"]]
    d = df.merge(pl, on="事件編號", how="left")
    d["absSCAR"] = d.累積異常報酬.abs() / d.門檻
    d["cluster"] = d.source_id  # 與 robustness.load() 相同
    d["時間類型"] = d.source_id.map(sch["時間類型"]) if "時間類型" in sch else np.nan
    iv = d.發言形式 == "專訪"

    def shifted_scar(r):
        mk = ticker_market(r.股票代號)
        day0 = effective_day(pd.Timestamp(r.發言時間_utc).tz_localize("UTC"), mk)
        days = trading_days(mk)
        pos = days.searchsorted(day0)
        if pd.isna(day0) or pos == 0:
            return np.nan
        c = car_detail(r.股票代號, days[pos - 1])
        return abs(c["car"]) / (c["sd"] * np.sqrt(2)) if pd.notna(c["car"]) and pd.notna(c["sd"]) else np.nan

    shifted = d.absSCAR.copy()
    shifted[iv] = [shifted_scar(r) for _, r in d[iv].iterrows()]
    settings = {
        "基準（上架時間）": (d, d.absSCAR),
        "只用 podcast 專訪": (d[~iv | (d.時間類型 == "podcast")], d.absSCAR),
        "專訪全部提前一個交易日": (d, shifted),
    }
    rows = []
    for name, (g, s) in settings.items():
        g = g.assign(absSCAR=s.loc[g.index]).dropna(subset=["absSCAR", "安慰劑|SCAR|"])
        n0 = len(rows)
        _vs_placebo(rows, "E2 專訪・自家 vs 安慰劑", g[(g.發言形式 == "專訪") & (g.點名類型 == "自家")])
        _vs_placebo(rows, "E3 專訪・他家 vs 安慰劑", g[(g.發言形式 == "專訪") & (g.點名類型 == "他家")])
        _own_vs_other(rows, "E6 口頭（演講＋專訪）：自家 − 他家", g[g.發言形式.isin(["演講", "專訪"])])
        for r in rows[n0:]:
            r["設定"] = name
    res = pd.DataFrame(rows)[["設定", "假設", "事件數", "cluster數", "估計(|SCAR|差)", "CI下界", "CI上界", "p值"]]
    res.to_csv(RESULTS / "timestamp_interviews.csv", index=False)
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
