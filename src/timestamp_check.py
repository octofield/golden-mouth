"""階段三：演講時間戳不確定性的影響評估。

speeches.csv 多數場次的開講時間來自「活動排程」，與實際開講時間可能差幾十分鐘到數小時。
只有事件時間靠近收盤（前後數小時）時，誤差才會讓事件被分到不同的交易日。
本腳本做兩件事：
1. 把每場演講的時間整體平移 ±0.5、±1、±2、±3 小時，統計有多少事件會換交易日。
2. 平移後重算 CAR / |SCAR|，檢查主結論（H7：演講自家 − 他家）是否穩定；
   另做「剔除距離收盤 1.5 小時內」的版本。

輸出：results/<版本>/timestamp_*.csv
"""
import numpy as np
import pandas as pd

from common import car_detail, effective_day, ticker_market
from config import MARKET_CLOSE, MARKET_TZ, RESULTS, VARIANT
from evaluate import load_dataset
from robustness import cluster_boot_diff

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


if __name__ == "__main__":
    main()
