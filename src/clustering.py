"""工作包三：K-Means 分群，看哪一類發言最容易讓股價動。

公司名稱先換成 [COMPANY]，讓分群依「說了什麼」而不是「說了誰」。
"""
import re

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import Normalizer

from common import _patterns, mixed_tokens
from config import RANDOM_STATE, RESULTS
from evaluate import load_dataset


def mask_companies(t):
    t = t.replace("|||", " ").replace("…", " ")
    t = re.sub(r"@\w+", " ", t)                                   # 推文中的 @帳號
    t = re.sub(r"(https?://|pic\.twitter\.com/|x\.com/|twitter\.com/)\S*", " ", t)  # 連結
    for _, cs, ci in _patterns():
        for rx in (cs, ci):
            if rx is not None:
                t = rx.sub(" companytoken ", t)
    return re.sub(r"\s+", " ", t)


def main():
    df = load_dataset()
    df["absSCAR"] = df.累積異常報酬.abs() / df.門檻
    texts = df.段落文字.map(mask_companies)
    # 中英混合斷詞（英文單字＋雙字詞、中文字元雙連），去掉遮蔽後的公司記號與純數字
    tok = lambda t: [w for w in mixed_tokens(t) if "companytoken" not in w and not w.isdigit()]
    vec = TfidfVectorizer(tokenizer=tok, token_pattern=None, lowercase=False, min_df=3, max_df=0.5, sublinear_tf=True)
    X = vec.fit_transform(texts)
    # LSA 降到 100 維再分群（高維稀疏向量直接 K-Means 效果差）
    svd = TruncatedSVD(100, random_state=RANDOM_STATE)
    Z = Normalizer().fit_transform(svd.fit_transform(X))
    sil = {}
    for k in range(4, 9):
        km = KMeans(k, n_init=20, random_state=RANDOM_STATE).fit(Z)
        sil[k] = silhouette_score(Z, km.labels_)
    pd.Series(sil, name="silhouette").to_csv(RESULTS / "kmeans_silhouette.csv")
    k = max(sil, key=sil.get)
    print("silhouette:", {a: round(b, 3) for a, b in sil.items()}, "→ k =", k)
    km = KMeans(k, n_init=20, random_state=RANDOM_STATE).fit(Z)
    df["cluster"] = km.labels_
    # 每群代表詞：回到 TF-IDF 空間取群內平均權重最高的詞
    terms = np.array(vec.get_feature_names_out())
    rows = []
    for c in range(k):
        mask = df.cluster.values == c
        cen = np.asarray(X[mask].mean(axis=0)).ravel()
        top = [t for t in terms[cen.argsort()[::-1]] if "companytoken" not in t][:12]
        g = df[mask]
        rows.append({"群": c, "事件數": int(mask.sum()), "代表詞": ", ".join(top),
                     "演講比例": (g.發言形式 == "演講").mean(), "自家比例": (g.點名類型 == "自家").mean(),
                     "主要發言者": g.發言者.value_counts().index[0],
                     "平均|SCAR|": g.absSCAR.mean(), "漲": (g.標籤 == "漲").mean(), "跌": (g.標籤 == "跌").mean(),
                     "有反應比例": (g.標籤 != "沒反應").mean()})
        ex = g.sort_values("absSCAR", ascending=False).段落文字.head(3).str.slice(0, 200).tolist()
        print(f"\n== 群 {c} (n={mask.sum()}) {', '.join(top)}\n   " + "\n   ".join(ex))
    summ = pd.DataFrame(rows)
    ct = pd.crosstab(df.cluster, df.標籤)
    chi2, p, dof, _ = chi2_contingency(ct)
    summ.to_csv(RESULTS / "kmeans_clusters.csv", index=False)
    df[["事件編號", "cluster"]].to_csv(RESULTS / "kmeans_assignments.csv", index=False)
    print(summ.drop(columns="代表詞").round(3).to_string())
    print(f"群 × 標籤 卡方檢定：chi2={chi2:.2f}, dof={dof}, p={p:.3f}")
    (RESULTS / "kmeans_chi2.txt").write_text(f"k={k}\nchi2={chi2:.4f}\ndof={dof}\np={p:.4f}\n")


if __name__ == "__main__":
    main()
