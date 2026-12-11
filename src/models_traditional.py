"""工作包三：傳統文字探勘模型與非文字基準。

模型都以「訓練集內的時間序交叉驗證（TimeSeriesSplit，3 折，macro-F1）」挑超參數，
最後在 2024-07-01 之後的測試集上評估一次。
"""
import json

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC

from common import load_company_dict, mixed_tokens
from config import RANDOM_STATE, RESULTS
from evaluate import evaluate, load_dataset, macro_f1, time_split

CV = TimeSeriesSplit(n_splits=3)
SCORER = "f1_macro"


def clean(t):
    return t.replace("|||", " ").replace("…", " ")


def meta_frame(df):
    g = load_company_dict().set_index("ticker")["group"]
    mk = load_company_dict().set_index("ticker")["market"]
    return pd.DataFrame({
        "speaker": df.發言者.values,
        "form": df.發言形式.values,
        "self": df.點名類型.values,
        "market": df.股票代號.map(mk).values,
        "group": df.股票代號.map(g).values,
    })


def fit_grid(pipe, grid, Xtr, ytr):
    gs = GridSearchCV(pipe, grid, cv=CV, scoring=SCORER, n_jobs=1)
    gs.fit(Xtr, ytr)
    return gs.best_estimator_, gs.best_params_


def main():
    df = load_dataset()
    tr, te = time_split(df)
    # pandas 3 的字串欄位是 arrow 型別，sklearn 交叉驗證切分時無法索引 → 轉成 object 陣列
    Xtr, Xte = tr.段落文字.map(clean).astype(object), te.段落文字.map(clean).astype(object)
    ytr, yte = tr.標籤.astype(object).values, te.標籤.astype(object).values
    print("train", len(tr), dict(pd.Series(ytr).value_counts()), "| test", len(te), dict(pd.Series(yte).value_counts()))
    results, params, preds = [], {}, {}

    # ---- 基準 ----
    for name, strat in [("基準：全猜沒反應", "most_frequent"), ("基準：依比例隨機猜", "stratified")]:
        m = DummyClassifier(strategy=strat, random_state=RANDOM_STATE).fit(Xtr.to_frame(), ytr)
        p = m.predict(Xte.to_frame())
        results.append(evaluate(name, yte, p)); preds[name] = p

    # ---- 非文字基準：只看「誰說的、點名哪家、怎麼說」 ----
    Mtr, Mte = meta_frame(tr), meta_frame(te)
    ohe = OneHotEncoder(handle_unknown="ignore")
    meta_pipe = Pipeline([("ohe", ohe), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
    m, bp = fit_grid(meta_pipe, {"clf__C": [0.01, 0.1, 1, 10]}, Mtr, ytr)
    p = m.predict(Mte); results.append(evaluate("非文字基準（LogReg）", yte, p)); params["非文字基準"] = bp; preds["非文字基準"] = p

    # 中英混合斷詞（階段 4 加入中文媒體談話後改用；英文部分等同原本的單字＋雙字詞、去停用字）
    tfidf = dict(tokenizer=mixed_tokens, token_pattern=None, lowercase=False, min_df=2, max_df=0.9, sublinear_tf=True)

    # ---- TF-IDF + Naive Bayes ----
    nb = Pipeline([("tfidf", TfidfVectorizer(**tfidf)), ("clf", ComplementNB())])
    m, bp = fit_grid(nb, {"clf__alpha": [0.1, 0.3, 1.0, 3.0]}, Xtr, ytr)
    p = m.predict(Xte); results.append(evaluate("TF-IDF + Naive Bayes", yte, p)); params["NB"] = bp; preds["NB"] = p

    # ---- TF-IDF + KNN（cosine） ----
    knn = Pipeline([("tfidf", TfidfVectorizer(**tfidf)), ("clf", KNeighborsClassifier(metric="cosine", weights="distance"))])
    m, bp = fit_grid(knn, {"clf__n_neighbors": [3, 5, 9, 15]}, Xtr, ytr)
    p = m.predict(Xte); results.append(evaluate("TF-IDF + KNN", yte, p)); params["KNN"] = bp; preds["KNN"] = p

    # ---- TF-IDF + 線性 SVM ----
    svm = Pipeline([("tfidf", TfidfVectorizer(**tfidf)), ("clf", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE))])
    m, bp = fit_grid(svm, {"clf__C": [0.01, 0.1, 1, 10]}, Xtr, ytr)
    p = m.predict(Xte); results.append(evaluate("TF-IDF + SVM", yte, p)); params["SVM"] = bp; preds["SVM"] = p

    # ---- 文字 + 非文字（檢驗「加入文字是否變準」）----
    best_c = params["SVM"]["clf__C"]
    vec = TfidfVectorizer(**tfidf).fit(Xtr)
    ohe2 = OneHotEncoder(handle_unknown="ignore").fit(Mtr)
    Ztr = hstack([vec.transform(Xtr), ohe2.transform(Mtr)]).tocsr()
    Zte = hstack([vec.transform(Xte), ohe2.transform(Mte)]).tocsr()
    clf = LinearSVC(class_weight="balanced", C=best_c, random_state=RANDOM_STATE).fit(Ztr, ytr)
    p = clf.predict(Zte); results.append(evaluate("TF-IDF + 非文字特徵 + SVM", yte, p)); preds["SVM+meta"] = p

    res = pd.DataFrame(results)
    res.to_csv(RESULTS / "classification_traditional.csv", index=False)
    (RESULTS / "params_traditional.json").write_text(json.dumps(params, ensure_ascii=False, indent=1))
    out = te[["事件編號", "發言者", "標籤"]].copy()
    for k, v in preds.items():
        out[k] = v
    out.to_csv(RESULTS / "test_predictions_traditional.csv", index=False)
    print(res.drop(columns="混淆矩陣").round(3).to_string())
    print(params)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    main()
