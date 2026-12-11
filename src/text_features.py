"""階段五（A、B、C）：把文字轉成「有解釋意義」的特徵，而不只是預測用的向量。

特徵（與分析版本無關，對所有事件計算一次，存到 data/processed/text_features.csv）：
- 情緒：FinBERT-tone 的 正面／負面／中性機率（長文切塊後平均），score = 正面 − 負面。
- 資訊量：具體數字（含金額、百分比、年份）的密度、發言內容相對於「同講者先前發言」的新穎度（TF-IDF 餘弦距離）。
- 情境標籤：產品發布／合作夥伴／財務與需求／競爭比較／寒暄稱讚（關鍵詞規則，透明可檢查）。
- 主題：NMF 主題模型（8 個主題，公司名遮蔽後），每筆取機率最高的主題。

情緒模型、情境關鍵詞與英文 TF-IDF 只適用英文，因此中文事件（中央社媒體談話）的這些特徵設為空值，
欄位「語言」標記中／英，text_analysis.py 只用英文事件。
"""
import re

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from clustering import mask_companies
from common import WordPiece, event_keys, is_chinese
from config import PROC, RANDOM_STATE

torch.set_num_threads(4)
SENT_MODEL = "yiyanghkust/finbert-tone"
MAX_CHUNKS = 6

CONTEXT = {
    "產品發布": r"\b(launch\w*|announc\w*|introduc\w*|unveil\w*|reveal\w*|available|shipping|ships|releas\w*|rolling out|debut\w*|coming soon|now live)\b",
    "合作夥伴": r"\b(partner\w*|collaborat\w*|together with|working with|integrat\w*|alliance|joint|customers?)\b",
    "財務需求": r"\b(revenue|profit\w*|margins?|earnings|guidance|forecast\w*|billions?|millions?|growth|sales|stock|shares|market cap|demand|orders?)\b",
    "競爭比較": r"\b(compet\w*|rivals?|versus|vs\.?|better than|faster than|beat\w*|outperform\w*|alternatives?)\b",
    "寒暄稱讚": r"\b(congrat\w*|thank\w*|great|awesome|cool|wow|nice|amazing|exciting)\b",
}


def clean(t):
    t = t.replace("|||", " ").replace("…", " ")
    t = re.sub(r"@\w+", " ", t)
    t = re.sub(r"(https?://|pic\.twitter\.com/|x\.com/|twitter\.com/)\S*", " ", t)
    return re.sub(r"\s+", " ", t).strip()


@torch.no_grad()
def sentiment(texts):
    from transformers import AutoModelForSequenceClassification
    tok = WordPiece(SENT_MODEL)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(SENT_MODEL).eval()
    except ValueError:
        # config.json 沒寫 model_type，明確指定為 BERT 架構
        from transformers import BertConfig, BertForSequenceClassification
        model = BertForSequenceClassification.from_pretrained(SENT_MODEL, config=BertConfig.from_pretrained(SENT_MODEL)).eval()
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    print("labels:", id2label)
    out = []
    for i, t in enumerate(texts):
        ids = tok.encode(t) or [tok.unk_id]
        chunks = [ids[j:j + 510] for j in range(0, len(ids), 510)][:MAX_CHUNKS]
        probs = []
        for c in chunks:
            inp = torch.tensor([[tok.cls_id] + c + [tok.sep_id]])
            logits = model(input_ids=inp, attention_mask=torch.ones_like(inp)).logits[0]
            probs.append(torch.softmax(logits, -1).numpy())
        p = np.mean(probs, axis=0)
        out.append({id2label[k]: p[k] for k in id2label})
        if i % 200 == 0:
            print("sentiment", i, "/", len(texts), flush=True)
    return pd.DataFrame(out)


def main():
    ev = pd.read_csv(PROC / "events_full.csv")
    raw = ev.段落文字.map(clean)
    zh = ev.段落文字.map(is_chinese).values
    feats = pd.DataFrame({"事件編號": ev.事件編號, "語言": np.where(zh, "中文", "英文")})
    print("中文事件（不計算英文特徵）：", int(zh.sum()))

    s = sentiment(raw[~zh].tolist())
    s.index = ev.index[~zh]
    feats["情緒_正面"], feats["情緒_負面"], feats["情緒_中性"] = s["positive"], s["negative"], s["neutral"]
    feats["情緒分數"] = feats.情緒_正面 - feats.情緒_負面

    words = raw.str.split().str.len().clip(lower=1)
    feats["字數"] = words
    num = raw.str.count(r"\$?\d[\d,\.]*%?")
    feats["數字個數"] = num
    feats["數字密度"] = num / words * 100
    feats["含具體數字"] = (num > 0).astype(int)

    for k, rx in CONTEXT.items():
        feats[f"情境_{k}"] = raw.str.contains(rx, flags=re.I, regex=True).astype(int)
    eng_only = ["字數", "數字個數", "數字密度", "含具體數字"] + [f"情境_{k}" for k in CONTEXT]
    feats[eng_only] = feats[eng_only].astype(float)
    feats.loc[zh, eng_only] = np.nan

    en_idx = ev.index[~zh]
    masked = ev.段落文字[~zh].map(mask_companies)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.5, sublinear_tf=True, stop_words="english",
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    X = vec.fit_transform(masked)

    # 新穎度：與同講者「較早、不同場次／不同日」發言的最大餘弦相似度；新穎度 = 1 − 最大相似度
    # X 的列對應 en_idx；pos 把事件索引換成 X 的列號
    pos = pd.Series(range(len(en_idx)), index=en_idx)
    sub = ev.loc[en_idx]
    order = sub.assign(t=pd.to_datetime(sub.發言時間_utc)).sort_values("t").index
    nov = pd.Series(np.nan, index=ev.index)
    for spk, idx in sub.loc[order].groupby("發言者", sort=False).groups.items():
        idx = list(idx)
        rows_ = pos[idx].values
        sim = cosine_similarity(X[rows_])
        sid = ev.loc[idx, "source_id"].values
        for a in range(1, len(idx)):
            prev = [b for b in range(a) if sid[b] != sid[a]]
            if prev:
                nov.loc[idx[a]] = 1 - sim[a, prev].max()
    nov[en_idx] = nov[en_idx].fillna(nov[en_idx].median())
    feats["新穎度"] = nov.values

    nmf = NMF(8, random_state=RANDOM_STATE, init="nndsvd", max_iter=500)
    W = nmf.fit_transform(X)
    terms = np.array(vec.get_feature_names_out())
    names = []
    for c in range(8):
        top = [t for t in terms[nmf.components_[c].argsort()[::-1]] if "companytoken" not in t][:6]
        names.append(f"主題{c}：" + "、".join(top))
    feats["主題"] = -1
    feats.loc[en_idx, "主題"] = W.argmax(axis=1)
    pd.Series(names, name="主題代表詞").to_csv(PROC / "topic_terms.csv", index_label="主題")
    feats.to_csv(PROC / "text_features.csv", index=False)
    pd.DataFrame({"key": event_keys(ev)}).to_csv(PROC / "text_features_keys.csv", index=False)
    print(feats.describe().round(3).T.to_string())
    print("\n".join(names))


if __name__ == "__main__":
    main()
