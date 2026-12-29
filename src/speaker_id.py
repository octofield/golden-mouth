"""講者辨識：遮蔽公司名與講者姓名後，文字還看不看得出是誰說的？

用同一批文字、同一套 TF-IDF + LinearSVC、同一個時間切點，分別預測
(1) 講者 (2) 股價標籤（漲／跌／沒反應），比較文字裡有哪一種訊號。
只用英文事件與五位主要講者（核心四人＋川普）。輸出（results/<版本>/）：
  speaker_identification.csv  兩種任務的 macro-F1、cluster bootstrap CI、全猜最多類、隨機猜期望值
  speaker_confusion.csv       講者辨識的混淆矩陣
  speaker_top_words.csv       每位講者 SVM 權重最高的詞
  speaker_style.csv           說話風格（情緒、具體數字、情境）
  speaker_from_cluster.csv    只看 K-Means 群猜講者的準確率（全部事件）
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from clustering import mask_companies
from common import is_chinese
from config import PROC, RANDOM_STATE, RESULTS
from evaluate import load_dataset, time_split

CORE = ["馬斯克", "川普", "黃仁勳", "納德拉", "蘇姿丰"]
NAMES = r"\b(trump|donald|djt|musk|elon|jensen|huang|satya|nadella|lisa|su)\b"


def boot_ci(y, p, groups, n=1000):
    """以同一場發言／同一天貼文（source_id）為單位重抽，算 macro-F1 的 95% 信賴區間。"""
    rng = np.random.default_rng(RANDOM_STATE)
    y, p = np.asarray(y), np.asarray(p)
    labels = np.unique(y)
    idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    s = []
    for _ in range(n):
        k = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        s.append(f1_score(y[k], p[k], labels=labels, average="macro", zero_division=0))
    return np.percentile(s, [2.5, 97.5])


def random_guess(ytr, yte, n=2000):
    """依訓練集比例隨機猜 n 次的 macro-F1 分布。"""
    rng = np.random.default_rng(RANDOM_STATE)
    lab, cnt = np.unique(ytr, return_counts=True)
    return np.array([f1_score(yte, rng.choice(lab, len(yte), p=cnt / cnt.sum()), labels=lab,
                              average="macro", zero_division=0) for _ in range(n)])


def run(d, target, name, rows):
    tr, te = time_split(d)
    pipe = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.5, sublinear_tf=True, stop_words="english"),
        LinearSVC(class_weight="balanced", random_state=RANDOM_STATE))
    pred = pipe.fit(tr.x, tr[target]).predict(te.x)
    major = np.repeat(tr[target].mode()[0], len(te))
    lo, hi = boot_ci(te[target], pred, te.source_id.values)
    f1 = f1_score(te[target], pred, average="macro")
    rnd = random_guess(tr[target].values.astype(str), te[target].values.astype(str))
    rows.append({"任務": name, "類別數": d[target].nunique(), "訓練": len(tr), "測試": len(te),
                 "macro-F1": f1, "95%CI下界": lo, "95%CI上界": hi,
                 "準確率": accuracy_score(te[target], pred),
                 "隨機猜平均": rnd.mean(), "隨機猜2.5%": np.percentile(rnd, 2.5), "隨機猜97.5%": np.percentile(rnd, 97.5),
                 "隨機猜高於模型的比例": (rnd >= f1).mean(),
                 "全猜最多類 macro-F1": f1_score(te[target], major, average="macro"),
                 "全猜最多類 準確率": accuracy_score(te[target], major)})
    return te[target], pred, pipe


def main():
    d = load_dataset()
    d = d[~d.段落文字.map(is_chinese) & d.發言者.isin(CORE)].copy()
    d["x"] = (d.段落文字.map(mask_companies).str.lower()
              .str.replace(NAMES, " ", regex=True).str.replace("companytoken", " "))
    rows = []
    y, p, pipe = run(d, "發言者", "講者（五位主要講者）", rows)
    pd.DataFrame(confusion_matrix(y, p, labels=CORE), index=CORE, columns=CORE).to_csv(RESULTS / "speaker_confusion.csv")
    terms, clf = pipe[0].get_feature_names_out(), pipe[1]
    pd.DataFrame([{"發言者": c, "名次": i + 1, "詞": terms[j], "權重": w[j]}
                  for c, w in zip(clf.classes_, clf.coef_) for i, j in enumerate(w.argsort()[::-1][:15])]
                 ).to_csv(RESULTS / "speaker_top_words.csv", index=False)
    run(d, "標籤", "股價標籤（同一批文字）", rows)
    posts = d[(d.發言形式 == "貼文") & d.發言者.isin(["馬斯克", "川普"])]
    run(posts, "發言者", "講者（只看貼文：馬斯克 vs 川普）", rows)
    talks = d[(d.發言形式 != "貼文") & d.發言者.isin(["黃仁勳", "納德拉", "蘇姿丰"])]
    run(talks, "發言者", "講者（只看演講與專訪：黃仁勳、納德拉、蘇姿丰）", rows)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "speaker_identification.csv", index=False)
    print(out.round(3).T.to_string())

    # 說話風格：每位講者英文事件的平均（特徵見 text_features.py）
    cols = ["情緒分數", "含具體數字", "情境_產品發布", "情境_合作夥伴", "情境_財務需求", "情境_競爭比較", "情境_寒暄稱讚"]
    g = d.merge(pd.read_csv(PROC / "text_features.csv")[["事件編號"] + cols], on="事件編號").groupby("發言者")
    style = g[cols].mean().loc[CORE]
    style.insert(0, "n", g.size())
    style.to_csv(RESULTS / "speaker_style.csv")
    print(style.round(3).to_string())

    # 只看分群猜講者：每群都猜該群最常見的講者（樣本內準確率）
    a = load_dataset().merge(pd.read_csv(RESULTS / "kmeans_assignments.csv"), on="事件編號")
    ct = pd.crosstab(a.cluster, a.發言者)
    res = pd.DataFrame([{"n": len(a), "依群猜講者準確率": ct.max(axis=1).sum() / len(a),
                         "全猜最多的講者準確率": ct.sum().max() / len(a)}])
    res.to_csv(RESULTS / "speaker_from_cluster.csv", index=False)
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
