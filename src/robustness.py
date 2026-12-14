"""階段二：統計推論品質。

1. 以「場次（演講）或日期（貼文）」為單位的 cluster bootstrap：同一場演講、同一天的事件視為一組一起重抽，
   修正逐筆重抽造成的信賴區間過窄。
2. 預先設定的 7 個驗證性假設，用 cluster bootstrap 算雙尾 p 值，再用 Holm 校正多重比較。
3. 標準誤與最小可偵測效果（MDE，80% 檢定力、α = 0.05）：回答「沒顯著」是證據不足還是真的沒效果。
   （階段 4 擴充後定義不變：H6／H7 的「演講」也包含 Google I/O、OpenAI DevDay）
2b. 探索性假設 E1–E6（新資料：川普、專訪、媒體談話、貼文自家、口頭自家 vs 他家），另成一族做 Holm 校正；
    另列「H6／H7 只含核心四人」作為與擴充前比較的敏感度。
4. 自家演講事件的來源場次與留一場次（leave-one-speech-out）檢查。
5. 敏感度：事件窗（[0,+1]、[0,+3]、[-1,+1]）與「有反應」門檻倍數 K。

輸出：results/<版本>/robustness_*.csv
"""
import numpy as np
import pandas as pd

from common import car_detail
from config import ORIGINAL_CORE_SPEECH_IDS, ORIGINAL_SPEECH_IDS, PROC, RANDOM_STATE, RESULTS, SPEAKERS, VARIANT
from evaluate import load_dataset

B = 5000
rng = np.random.default_rng(RANDOM_STATE)
CORE = list(SPEAKERS)


# ---------- cluster bootstrap 工具 ----------
def _cluster_sums(values, groups, clusters):
    """回傳每個 cluster 在各 group 的 (總和, 個數) 矩陣。groups 為 0/1/-1（-1 不納入）。"""
    cl_codes, cl_names = pd.factorize(clusters)
    k = len(cl_names)
    S = np.zeros((k, 2))
    N = np.zeros((k, 2))
    for g in (0, 1):
        m = groups == g
        np.add.at(S[:, g], cl_codes[m], values[m])
        np.add.at(N[:, g], cl_codes[m], 1)
    return S, N


def cluster_boot_diff(values, groups, clusters, n=B):
    """兩組平均差（組 1 − 組 0）的 cluster bootstrap。回傳 (估計值, 標準誤, CI下界, CI上界, 雙尾p, cluster數)。"""
    values = np.asarray(values, float)
    groups = np.asarray(groups)
    S, N = _cluster_sums(values, groups, np.asarray(clusters))
    k = len(S)
    idx = rng.integers(0, k, (n, k))
    s = S[idx].sum(axis=1)
    c = N[idx].sum(axis=1)
    ok = (c > 0).all(axis=1)
    d = s[ok, 1] / c[ok, 1] - s[ok, 0] / c[ok, 0]
    est = S[:, 1].sum() / N[:, 1].sum() - S[:, 0].sum() / N[:, 0].sum()
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    lo, hi = np.percentile(d, [2.5, 97.5])
    return est, d.std(ddof=1), lo, hi, min(p, 1.0), int((N.sum(axis=1) > 0).sum())


def cluster_boot_mean(values, clusters, n=B):
    """單組平均的 cluster bootstrap，回傳 (平均, 標準誤, CI下界, CI上界, cluster數)。"""
    v = np.asarray(values, float)
    cl, names = pd.factorize(np.asarray(clusters))
    k = len(names)
    S = np.bincount(cl, weights=v, minlength=k)
    N = np.bincount(cl, minlength=k).astype(float)
    idx = rng.integers(0, k, (n, k))
    m = S[idx].sum(axis=1) / N[idx].sum(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return v.mean(), m.std(ddof=1), lo, hi, k


def holm(pvals):
    """Holm-Bonferroni 校正後的 p 值。"""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ---------- 資料 ----------
def load():
    df = load_dataset()
    df["absSCAR"] = df.累積異常報酬.abs() / df.門檻
    df["cluster"] = df["source_id"]  # 演講／專訪 = 場次；貼文 = 發言者×日期；媒體談話 = 報導
    pl = pd.read_csv(RESULTS / "placebo_detail.csv")[["事件編號", "安慰劑|SCAR|"]]
    df = df.merge(pl, on="事件編號", how="left")
    return df


# ---------- 1 + 2 + 3：驗證性假設 ----------
def _vs_placebo(rows, name, g):
    """配對差：事件 |SCAR| − 該事件對應的安慰劑 |SCAR|，cluster bootstrap 檢驗是否異於 0。"""
    d = (g.absSCAR - g["安慰劑|SCAR|"]).values
    est, se, lo, hi, k = cluster_boot_mean(d, g.cluster.values)
    cl, names = pd.factorize(g.cluster.values)
    S = np.bincount(cl, weights=d, minlength=len(names))
    N = np.bincount(cl, minlength=len(names)).astype(float)
    idx = rng.integers(0, len(names), (B, len(names)))
    m = S[idx].sum(axis=1) / N[idx].sum(axis=1)
    p = min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean()))
    rows.append({"假設": name, "事件數": len(g), "cluster數": k, "估計(|SCAR|差)": est, "標準誤": se,
                 "CI下界": lo, "CI上界": hi, "p值": p, "MDE(80%檢定力)": 2.8 * se})


def _own_vs_other(rows, name, g):
    grp = (g.點名類型 == "自家").astype(int).values
    est, se, lo, hi, p, k = cluster_boot_diff(g.absSCAR.values, grp, g.cluster.values)
    rows.append({"假設": name, "事件數": len(g), "cluster數": k, "估計(|SCAR|差)": est, "標準誤": se,
                 "CI下界": lo, "CI上界": hi, "p值": p, "MDE(80%檢定力)": 2.8 * se})


def exploratory(df):
    """新資料的探索性檢定（另一族 Holm 校正，不與 H1–H7 合併），以及只含核心四人的 H6／H7。"""
    rows = []
    _vs_placebo(rows, "E1 川普 vs 安慰劑", df[df.發言者 == "川普"])
    _vs_placebo(rows, "E2 專訪・自家 vs 安慰劑", df[(df.發言形式 == "專訪") & (df.點名類型 == "自家")])
    _vs_placebo(rows, "E3 專訪・他家 vs 安慰劑", df[(df.發言形式 == "專訪") & (df.點名類型 == "他家")])
    _vs_placebo(rows, "E4 媒體談話 vs 安慰劑", df[df.發言形式 == "媒體談話"])
    _vs_placebo(rows, "E5 貼文・自家 vs 安慰劑", df[(df.發言形式 == "貼文") & (df.點名類型 == "自家")])
    _own_vs_other(rows, "E6 口頭（演講＋專訪）：自家 − 他家", df[df.發言形式.isin(["演講", "專訪"])])
    out = pd.DataFrame(rows)
    out["Holm校正p"] = holm(out["p值"].values)
    out["校正後顯著(α=0.05)"] = out["Holm校正p"] < 0.05
    out["未校正顯著"] = out["p值"] < 0.05
    core = df[df.發言者.isin(CORE)]
    extra = []
    _vs_placebo(extra, "H6' 演講・自家 vs 安慰劑（只含核心四人）", core[(core.發言形式 == "演講") & (core.點名類型 == "自家")])
    _own_vs_other(extra, "H7' 演講：自家 − 他家（只含核心四人）", core[core.發言形式 == "演講"])
    # 階段 5 新增演講（馬斯克 Tesla 活動、AMD 分析師日）前的場次，和擴充前比較
    for tag, ids in [("原場次", ORIGINAL_SPEECH_IDS), ("原 22 場", ORIGINAL_CORE_SPEECH_IDS)]:
        sp = df[(df.發言形式 == "演講") & df.source_id.isin(ids)]
        _vs_placebo(extra, f"H6'' 演講・自家 vs 安慰劑（只含{tag}）", sp[sp.點名類型 == "自家"])
        _own_vs_other(extra, f"H7'' 演講：自家 − 他家（只含{tag}）", sp)
    out = pd.concat([out, pd.DataFrame(extra).assign(未校正顯著=lambda x: x["p值"] < 0.05)], ignore_index=True)
    out.to_csv(RESULTS / "robustness_exploratory.csv", index=False)
    print(out.round(3).to_string())
    return out


def confirmatory(df):
    rows = []

    def vs_placebo(name, g):
        # 配對差：事件 |SCAR| − 該事件對應的安慰劑 |SCAR|，檢驗是否異於 0
        d = (g.absSCAR - g["安慰劑|SCAR|"]).values
        est, se, lo, hi, k = cluster_boot_mean(d, g.cluster.values)
        # 雙尾 p：以 bootstrap 分布相對 0
        cl, names = pd.factorize(g.cluster.values)
        S = np.bincount(cl, weights=d, minlength=len(names))
        N = np.bincount(cl, minlength=len(names)).astype(float)
        idx = rng.integers(0, len(names), (B, len(names)))
        m = S[idx].sum(axis=1) / N[idx].sum(axis=1)
        p = min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean()))
        rows.append({"假設": name, "事件數": len(g), "cluster數": k, "估計(|SCAR|差)": est, "標準誤": se,
                     "CI下界": lo, "CI上界": hi, "p值": p, "MDE(80%檢定力)": 2.8 * se})

    vs_placebo("H1 全部事件 vs 安慰劑", df)
    for i, spk in enumerate(["馬斯克", "黃仁勳", "蘇姿丰", "納德拉"], start=2):
        vs_placebo(f"H{i} {spk} vs 安慰劑", df[df.發言者 == spk])
    own = df[(df.發言形式 == "演講") & (df.點名類型 == "自家")]
    vs_placebo("H6 演講・自家 vs 安慰劑", own)
    sp = df[df.發言形式 == "演講"]
    g = (sp.點名類型 == "自家").astype(int).values
    est, se, lo, hi, p, k = cluster_boot_diff(sp.absSCAR.values, g, sp.cluster.values)
    rows.append({"假設": "H7 演講：自家 − 他家", "事件數": len(sp), "cluster數": k, "估計(|SCAR|差)": est, "標準誤": se,
                 "CI下界": lo, "CI上界": hi, "p值": p, "MDE(80%檢定力)": 2.8 * se})
    out = pd.DataFrame(rows)
    out["Holm校正p"] = holm(out["p值"].values)
    out["校正後顯著(α=0.05)"] = out["Holm校正p"] < 0.05
    out["未校正顯著"] = out["p值"] < 0.05
    out.to_csv(RESULTS / "robustness_confirmatory.csv", index=False)
    print(out.round(3).to_string())
    return out


# ---------- 4：自家演講的來源與留一檢查 ----------
def own_speech_detail(df):
    own = df[(df.發言形式 == "演講") & (df.點名類型 == "自家")]
    oth = df[(df.發言形式 == "演講") & (df.點名類型 == "他家")]
    by = own.groupby(["cluster", "發言者"]).agg(事件數=("事件編號", "size"), 平均absSCAR=("absSCAR", "mean"),
                                              有反應=("標籤", lambda x: (x != "沒反應").sum())).reset_index()
    by.to_csv(RESULTS / "robustness_own_by_speech.csv", index=False)
    print(by.round(2).to_string())
    rows = []
    base = own.absSCAR.mean() - oth.absSCAR.mean()
    for s in own.cluster.unique():
        o2 = own[own.cluster != s]
        # 留一場次：同時從自家、他家移除該場次
        t2 = oth[oth.cluster != s]
        rows.append({"移除場次": s, "自家事件數": len(o2), "自家−他家": o2.absSCAR.mean() - t2.absSCAR.mean(), "全樣本": base})
    loo = pd.DataFrame(rows)
    loo.to_csv(RESULTS / "robustness_leave_one_speech_out.csv", index=False)
    print(loo.round(3).to_string())


# ---------- 5：敏感度（事件窗與門檻 K）----------
WINDOWS = {"[0,+1]": (0, 1), "[0,+3]": (0, 3), "[-1,+1]": (-1, 1)}
KS = [0.75, 1.0, 1.5, 2.0]


def sensitivity(df):
    rows = []
    for wname, w in WINDOWS.items():
        L = w[1] - w[0] + 1
        scar = []
        for _, r in df.iterrows():
            d = car_detail(r.股票代號, pd.Timestamp(r.對應交易日), window=w)
            scar.append(abs(d["car"]) / (d["sd"] * np.sqrt(L)) if pd.notna(d["car"]) and pd.notna(d["sd"]) else np.nan)
        x = df.assign(S=scar).dropna(subset=["S"])
        sp = x[x.發言形式 == "演講"]
        g = (sp.點名類型 == "自家").astype(int).values
        est, se, lo, hi, p, k = cluster_boot_diff(sp.S.values, g, sp.cluster.values)
        base = {"事件窗": wname, "演講自家−他家": est, "CI下界": lo, "CI上界": hi, "p值": p, "自家事件數": int(g.sum())}
        for K in KS:
            for lab, m in [("全部", x), ("演講自家", sp[sp.點名類型 == "自家"]), ("演講他家", sp[sp.點名類型 == "他家"]), ("馬斯克", x[x.發言者 == "馬斯克"])]:
                base[f"{lab}有反應比例(K={K})"] = (m.S > K).mean()
        rows.append(base)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "robustness_sensitivity.csv", index=False)
    print(out.round(3).T.to_string())


def main():
    print("variant:", VARIANT)
    df = load()
    confirmatory(df)
    exploratory(df)
    own_speech_detail(df)
    sensitivity(df)


if __name__ == "__main__":
    main()
