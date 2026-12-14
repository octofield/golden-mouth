"""事件偵測精確率：讀人工填好的 data/validation_sample.csv。

- 整體精確率（填 1 的比例）與 Wilson 95% 信賴區間，並依發言形式／發言者／點名類型分組
- 若有第二位標註者欄（是否真的在談該公司_標註者2），另算兩人一致率與 Cohen's kappa，
  精確率以第一位標註者為準
- 只有部分填寫時，只用有填的列（輸出會列出已填筆數）

輸出：results/validation_precision.csv、results/validation_agreement.csv（有第二位標註者時）
用法：python validation_precision.py [檔案路徑]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import ROOT

COL1 = "是否真的在談該公司_請填1或0"
COL2 = "是否真的在談該公司_標註者2"


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def to01(s):
    return pd.to_numeric(s.astype(str).str.strip().replace({"": np.nan, "nan": np.nan}), errors="coerce")


def cohen_kappa(a, b):
    po = (a == b).mean()
    pe = sum(((a == v).mean() * (b == v).mean()) for v in (0, 1))
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def main(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["y"] = to01(df[COL1])
    bad = df.y.notna() & ~df.y.isin([0, 1])
    if bad.any():
        raise SystemExit(f"{COL1} 只能填 1 或 0，以下事件有其他值：{df.loc[bad, '事件編號'].tolist()}")
    lab = df[df.y.notna()]
    if lab.empty:
        print("validation_sample.csv 尚未填寫，略過")
        return
    rows = []
    groups = [("全部", None)] + [(c, c) for c in ["發言形式", "發言者", "點名類型"] if c in lab]
    for name, col in groups:
        parts = [("全部", lab)] if col is None else list(lab.groupby(col))
        for val, g in parts:
            k, n = int(g.y.sum()), len(g)
            lo, hi = wilson(k, n)
            rows.append({"分組": name, "類別": val, "已填筆數": n, "正確(1)": k, "精確率": k / n,
                         "95%CI下界": lo, "95%CI上界": hi})
    out = pd.DataFrame(rows)
    res = ROOT / "results"
    out.to_csv(res / "validation_precision.csv", index=False)
    print(f"已填 {len(lab)} / {len(df)} 筆")
    print(out.round(3).to_string())

    if COL2 in df:
        df["y2"] = to01(df[COL2])
        both = df[df.y.notna() & df.y2.notna()]
        if len(both):
            agree = pd.DataFrame([{"兩人都填的筆數": len(both), "一致率": (both.y == both.y2).mean(),
                                   "Cohen_kappa": cohen_kappa(both.y.values, both.y2.values),
                                   "不一致的事件": " ".join(both.loc[both.y != both.y2, "事件編號"])}])
            agree.to_csv(res / "validation_agreement.csv", index=False)
            print(agree.round(3).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "validation_sample.csv")
