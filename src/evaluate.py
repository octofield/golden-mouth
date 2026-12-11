"""工作包四：全組共用評估程式。

- load_dataset()：合併事件表與標籤表，排除「是否排除=是」與無標籤事件
- time_split()：較早事件訓練、較晚事件測試（模擬用過去預測未來）
- evaluate()：macro-F1、準確率、混淆矩陣，以及 macro-F1 的 bootstrap 95% 信賴區間
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from config import LABELS, PROC, RANDOM_STATE, SPLIT_DATE, VPROC


def load_dataset():
    ev = pd.read_csv(PROC / "events_full.csv")
    lab = pd.read_csv(VPROC / "labels.csv")
    df = ev.merge(lab, on="事件編號")
    df = df[(df.是否排除 == "否") & df.標籤.notna()].copy()
    df["對應交易日"] = pd.to_datetime(df.對應交易日)
    return df.sort_values("對應交易日").reset_index(drop=True)


def time_split(df, split_date=SPLIT_DATE):
    tr = df[df.對應交易日 < pd.Timestamp(split_date)]
    te = df[df.對應交易日 >= pd.Timestamp(split_date)]
    return tr, te


def bootstrap_ci(y_true, y_pred, metric, n=2000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        vals.append(metric(y_true[idx], y_pred[idx]))
    return np.percentile(vals, [2.5, 97.5])


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)


def evaluate(name, y_true, y_pred):
    lo, hi = bootstrap_ci(y_true, y_pred, macro_f1)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    per = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {
        "模型": name,
        "macro-F1": macro_f1(y_true, y_pred),
        "95%CI下界": lo,
        "95%CI上界": hi,
        "準確率": accuracy_score(y_true, y_pred),
        **{f"F1_{l}": v for l, v in zip(LABELS, per)},
        "混淆矩陣": cm.tolist(),
    }


if __name__ == "__main__":
    # 用假資料自我測試（不進報告）
    rng = np.random.default_rng(0)
    y = rng.choice(LABELS, 200, p=[0.1, 0.8, 0.1])
    print(evaluate("全猜沒反應", y, ["沒反應"] * 200))
