"""成對 bootstrap：同一組測試事件重抽，比較兩個模型的 macro-F1 差異。"""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from config import RANDOM_STATE, RESULTS
from evaluate import load_dataset, macro_f1, time_split
from models_bert import load_embeddings


def main():
    df = load_dataset()
    tr, te = time_split(df)
    pred = pd.read_csv(RESULTS / "test_predictions_traditional.csv")
    bert = pd.read_csv(RESULTS / "classification_bert.csv").set_index("模型")
    keys = [k.replace(" + SVM", "") for k in bert.index]
    for key in keys:
        E = load_embeddings(key, df)
        C = bert.loc[f"{key} + SVM", "best_C"]
        m = Pipeline([("sc", StandardScaler()), ("clf", LinearSVC(class_weight="balanced", C=C, random_state=RANDOM_STATE, max_iter=20000))])
        m.fit(E[tr.index.values], tr.標籤.values)
        pred[key] = m.predict(E[te.index.values])
    pred.to_csv(RESULTS / "test_predictions_all.csv", index=False)
    y = pred.標籤.values
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.integers(0, len(y), (2000, len(y)))
    # 比較組合沿用擴充前（FinBERT 為主），再加 mBERT
    pairs = [("FinBERT", "基準：全猜沒反應"), ("FinBERT", "基準：依比例隨機猜"), ("FinBERT", "非文字基準"),
             ("FinBERT", "SVM"), ("SVM", "非文字基準"), ("SVM", "基準：全猜沒反應"), ("BERT-base", "SVM")]
    pairs += [(k, "SVM") for k in keys if k not in ("FinBERT", "BERT-base")]
    pairs += [(k, "基準：全猜沒反應") for k in keys if k not in ("FinBERT", "BERT-base")]
    rows = []
    for a, b in pairs:
        pa, pb = pred[a].values, pred[b].values
        d = np.array([macro_f1(y[i], pa[i]) - macro_f1(y[i], pb[i]) for i in idx])
        rows.append({"比較": f"{a} − {b}", "macro-F1差異": macro_f1(y, pa) - macro_f1(y, pb),
                     "CI下界": np.percentile(d, 2.5), "CI上界": np.percentile(d, 97.5), "差異≤0的比例": (d <= 0).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "paired_bootstrap.csv", index=False)
    print(out.round(3).to_string())
    # 依發言者拆分 FinBERT 的表現
    by = pred.groupby("發言者").apply(lambda g: pd.Series({"n": len(g), **{k: macro_f1(g.標籤, g[k]) for k in keys},
                                                         "SVM": macro_f1(g.標籤, g.SVM),
                                                         "全猜沒反應": macro_f1(g.標籤, g["基準：全猜沒反應"])}))
    by.to_csv(RESULTS / "f1_by_speaker.csv")
    print(by.round(3))


if __name__ == "__main__":
    main()
