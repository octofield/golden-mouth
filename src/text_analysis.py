"""階段五（A–E）：文字特徵當解釋變數 + 改善後的預測任務。

1. 迴歸（cluster-robust 標準誤，以場次／日期分群）：
   a. |SCAR| ~ 自家 + 資訊量（具體數字、新穎度）+ 情緒強度 + 情境標籤 + 講者固定效果
   b. 自家 × 情境／情緒 的交互作用（演講樣本）
   c. 帶方向的 SCAR ~ 情緒分數（情緒方向是否對應報酬方向）
2. 預測「有沒有反應」（二元，AUC；時間切分）：非文字基準 vs TF-IDF vs 文字特徵 vs 組合，並列出最能區分的詞。
3. 事件偵測人工驗證樣本（data/validation_sample.csv，需人工填寫；已有人工填寫內容時不覆蓋）。

只用英文事件：中文的中央社媒體談話沒有情緒與情境特徵（見 text_features.py）。

輸出：results/<版本>/text_*.csv
"""
import re

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from clustering import mask_companies
from config import PROC, RANDOM_STATE, RESULTS, ROOT, VARIANT
from evaluate import load_dataset, time_split

CTX = ["情境_產品發布", "情境_合作夥伴", "情境_財務需求", "情境_競爭比較", "情境_寒暄稱讚"]


def load():
    df = load_dataset()
    df = df.merge(pd.read_csv(PROC / "text_features.csv"), on="事件編號", how="left")
    n0 = len(df)
    df = df[df.語言 == "英文"].reset_index(drop=True)
    print(f"文字特徵分析只用英文事件：{len(df)} / {n0}")
    df["absSCAR"] = df.累積異常報酬.abs() / df.門檻
    df["SCAR"] = df.累積異常報酬 / df.門檻
    df["自家"] = (df.點名類型 == "自家").astype(int)
    df["演講"] = (df.發言形式 == "演講").astype(int)
    df["情緒強度"] = df.情緒分數.abs()
    df["log字數"] = np.log(df.字數)
    df["cluster"] = df.source_id
    df["有反應"] = (df.標籤 != "沒反應").astype(int)
    df = df.rename(columns={c: c.replace("情境_", "ctx_") for c in CTX})
    return df


def ols(formula, d, name, rows):
    m = smf.ols(formula, d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.cluster)[0]})
    ci = m.conf_int()
    for k in m.params.index:
        if k.startswith("C(") or k == "Intercept":
            continue
        rows.append({"模型": name, "變數": k, "係數": m.params[k], "標準誤": m.bse[k], "CI下界": ci.loc[k, 0], "CI上界": ci.loc[k, 1],
                     "p值": m.pvalues[k], "n": int(m.nobs), "R2": m.rsquared})
    return m


def regressions(df):
    rows = []
    ctx = " + ".join(c.replace("情境_", "ctx_") for c in CTX)
    base = f"自家 + 含具體數字 + 新穎度 + 情緒強度 + log字數 + {ctx} + C(發言者)"
    ols(f"absSCAR ~ {base}", df, "A1 全樣本：|SCAR| 的解釋", rows)
    sp = df[df.演講 == 1]
    ols(f"absSCAR ~ {base}", sp, "A2 只看演講：|SCAR| 的解釋", rows)
    # 注意：演講中「自家」事件是整場演講合併成一筆（平均約 4,500 字、90 次提及），所有情境關鍵詞都會命中，
    # 因此「自家 × 情境」的交互項無法識別（已移除）；改用提及次數控制與「只比較高提及他家」來檢查尺度差異。
    sp = sp.assign(log提及=np.log(sp.提及次數))
    ols("absSCAR ~ 自家 * 情緒強度 + 新穎度 + 含具體數字 + C(發言者)", sp, "B2 演講：自家 × 情緒強度", rows)
    ols("absSCAR ~ 自家", sp, "D0 演講：自家（無控制）", rows)
    ols("absSCAR ~ 自家 + log提及", sp, "D1 演講：自家，控制 log 提及次數", rows)
    ols("absSCAR ~ 自家 + log提及 + C(發言者)", sp, "D2 演講：自家，控制 log 提及次數與講者", rows)
    hi = sp[(sp.自家 == 1) | (sp.提及次數 >= 10)]
    ols("absSCAR ~ 自家", hi, "D3 演講：自家 vs 提及≥10 次的他家", rows)
    ols("SCAR ~ 情緒分數 + 自家 + C(發言者)", df, "C1 全樣本：情緒方向 → 報酬方向", rows)
    ols("SCAR ~ 情緒分數 * 自家 + C(發言者)", sp, "C2 演講：情緒方向 × 自家", rows)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "text_regressions.csv", index=False)
    show = out[~out.變數.isin(["log字數"])]
    print(show.round(3).to_string())
    # 情境標籤的描述
    d = df.groupby("自家")[["absSCAR"]].mean()
    t = pd.DataFrame({c.replace("情境_", ""): df[df[c.replace("情境_", "ctx_")] == 1].absSCAR.agg(["mean", "size"]) for c in CTX}).T
    t.columns = ["平均|SCAR|", "事件數"]
    t.to_csv(RESULTS / "text_context_descriptive.csv")
    print(t.round(3))


def auc_ci(y, s, n=1000):
    rng = np.random.default_rng(RANDOM_STATE)
    a = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            a.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), *np.percentile(a, [2.5, 97.5])


def predict_reaction(df):
    tr, te = time_split(df)
    ytr, yte = tr.有反應.values, te.有反應.values
    feats_text = ["含具體數字", "新穎度", "情緒強度", "log字數"] + [c.replace("情境_", "ctx_") for c in CTX]
    meta = lambda d: pd.get_dummies(d[["發言者", "發言形式", "點名類型"]]).astype(float)
    Mtr, Mte = meta(tr), meta(te).reindex(columns=meta(tr).columns, fill_value=0)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.5, sublinear_tf=True, stop_words="english",
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    Ttr = vec.fit_transform(tr.段落文字.map(mask_companies)); Tte = vec.transform(te.段落文字.map(mask_companies))
    from scipy.sparse import csr_matrix, hstack
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(tr[feats_text])
    Ftr, Fte = sc.transform(tr[feats_text]), sc.transform(te[feats_text])
    sets = {
        "非文字基準（講者／形式／自家）": (Mtr.values, Mte.values),
        "文字特徵（數字／新穎度／情緒強度／情境）": (Ftr, Fte),
        "TF-IDF 詞袋": (Ttr, Tte),
        "非文字 + 文字特徵": (np.hstack([Mtr.values, Ftr]), np.hstack([Mte.values, Fte])),
        "非文字 + 文字特徵 + TF-IDF": (hstack([csr_matrix(np.hstack([Mtr.values, Ftr])), Ttr]).tocsr(),
                                    hstack([csr_matrix(np.hstack([Mte.values, Fte])), Tte]).tocsr()),
    }
    rows = []
    for name, (A, Bm) in sets.items():
        best = None
        for C in [0.01, 0.1, 1.0]:
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(A, ytr)
            # 以訓練集內最後 25%（時間上較晚）選 C，避免看測試集
            k = int(len(ytr) * 0.75)
            clf2 = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(A[:k], ytr[:k])
            s = roc_auc_score(ytr[k:], clf2.decision_function(A[k:])) if len(set(ytr[k:])) == 2 else 0
            if best is None or s > best[0]:
                best = (s, C, clf)
        a, lo, hi = auc_ci(yte, best[2].decision_function(Bm))
        rows.append({"模型": name, "AUC": a, "CI下界": lo, "CI上界": hi, "C": best[1], "測試事件": len(yte), "測試中有反應比例": yte.mean()})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "text_predict_reaction.csv", index=False)
    print(out.round(3).to_string())
    # 最能區分「有反應」的詞（用全部資料重配 TF-IDF + L2 邏輯迴歸）
    allT = vec.fit_transform(df.段落文字.map(mask_companies))
    clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000).fit(allT, df.有反應)
    terms = np.array(vec.get_feature_names_out()); co = clf.coef_[0]
    top = pd.DataFrame({"詞": terms, "係數": co, "出現事件數": np.asarray((allT > 0).sum(axis=0)).ravel()})
    pd.concat([top.sort_values("係數", ascending=False).head(15).assign(方向="偏有反應"),
               top.sort_values("係數").head(15).assign(方向="偏沒反應")]).to_csv(RESULTS / "text_top_words.csv", index=False)


def validation_sample(n=100):
    from common import find_companies
    ev = pd.read_csv(PROC / "events_full.csv")
    path = ROOT / "data" / "validation_sample.csv"
    if path.exists():
        old = pd.read_csv(path)
        filled = old.filter(like="請填").notna().any(axis=None) or old.filter(like="備註").notna().any(axis=None)
        if filled:
            print("validation_sample.csv 已有人工填寫內容，不覆蓋")
            return
    s = ev.sample(n, random_state=RANDOM_STATE).copy()
    snippets, words = [], []
    for text, ticker in zip(s.段落文字.astype(str), s.股票代號):
        text = re.sub(r"\s+", " ", text)
        spans = find_companies(text).get(ticker, [])
        if not spans:  # 理論上不會發生（事件就是比對出來的）；保險起見退回取開頭
            snippets.append(text[:300])
            words.append("")
            continue
        a, b = spans[0]
        lo, hi = max(0, a - 150), min(len(text), b + 150)
        snippets.append(("…" if lo > 0 else "") + text[lo:a] + "【" + text[a:b] + "】" + text[b:hi]
                        + ("…" if hi < len(text) else ""))
        words.append("/".join(sorted({text[x:y] for x, y in spans})))
    s["片段"] = snippets
    s["命中詞"] = words
    s[["事件編號", "發言者", "發言形式", "被點名公司", "點名類型", "命中詞", "片段"]].assign(
        是否真的在談該公司_請填1或0="", 備註="").to_csv(
        ROOT / "data" / "validation_sample.csv", index=False, encoding="utf-8-sig")


def main():
    print("variant:", VARIANT)
    df = load()
    regressions(df)
    predict_reaction(df)
    validation_sample()


if __name__ == "__main__":
    main()
