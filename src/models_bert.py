"""工作包四：BERT 向量 + SVM，與 TF-IDF 比較。

文字超過 512 token 時切成多段、各自取 [CLS] 以外 token 的平均向量（mean pooling），
再把各段平均，得到一筆事件的向量。模型：bert-base-uncased、FinBERT（財經語料預訓練）、
多語 BERT（bert-base-multilingual-cased，可讀中央社中文談話）。

向量只跟文字有關、與分析版本無關，因此以事件編號為鍵快取在 data/processed/emb_<模型>.npy（＋ emb_ids.csv）。
"""
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from transformers import AutoModel

from common import WordPiece, event_keys
from config import PROC, RANDOM_STATE, RESULTS
from evaluate import evaluate, load_dataset, time_split
from models_traditional import clean

MODELS = {"BERT-base": "bert-base-uncased", "FinBERT": "yiyanghkust/finbert-pretrain",
          "mBERT": "bert-base-multilingual-cased"}
ALL = tuple(MODELS)
MAX_CHUNKS = 6
torch.set_num_threads(4)


@torch.no_grad()
def embed(texts, name):
    tok = WordPiece(name)
    try:
        model = AutoModel.from_pretrained(name).eval()
    except ValueError:
        # FinBERT 的 config.json 沒寫 model_type，明確指定為 BERT 架構
        from transformers import BertConfig, BertModel
        model = BertModel.from_pretrained(name, config=BertConfig.from_pretrained(name)).eval()
    out = []
    for i, t in enumerate(texts):
        ids = tok.encode(t) or [tok.unk_id]
        chunks = [ids[j:j + 510] for j in range(0, max(1, len(ids)), 510)][:MAX_CHUNKS]
        vecs = []
        for c in chunks:
            inp = torch.tensor([[tok.cls_id] + c + [tok.sep_id]])
            h = model(input_ids=inp, attention_mask=torch.ones_like(inp)).last_hidden_state[0, 1:-1]
            vecs.append(h.mean(0).numpy())
        out.append(np.mean(vecs, axis=0))
        if i % 100 == 0:
            print(name, i, "/", len(texts), flush=True)
    return np.vstack(out)


def load_embeddings(key, df):
    """回傳與 df 列順序對齊的向量矩陣；全部事件只算一次，之後依事件編號取用。"""
    cache, ids_path = PROC / f"emb_{key}.npy", PROC / "emb_ids.csv"
    ev = pd.read_csv(PROC / "events_full.csv")
    ids, keys = ev.事件編號.tolist(), event_keys(ev)
    if cache.exists() and ids_path.exists() and pd.read_csv(ids_path).key.tolist() == keys:
        E = np.load(cache)
    else:
        E = embed(ev.段落文字.map(clean).tolist(), MODELS[key])
        np.save(cache, E)
        pd.DataFrame({"key": keys}).to_csv(ids_path, index=False)
    pos = pd.Series(range(len(ids)), index=ids)
    return E[pos[df.事件編號].values]


def main(which=ALL):
    df = load_dataset()
    tr, te = time_split(df)
    itr, ite = tr.index.values, te.index.values
    results = []
    for key in which:
        E = load_embeddings(key, df)
        pipe = Pipeline([("sc", StandardScaler()), ("clf", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE, max_iter=20000))])
        gs = GridSearchCV(pipe, {"clf__C": [0.0001, 0.001, 0.01, 0.1]}, cv=TimeSeriesSplit(3), scoring="f1_macro")
        gs.fit(E[itr], df.標籤.astype(object).values[itr])
        p = gs.predict(E[ite])
        r = evaluate(f"{key} + SVM", df.標籤.astype(object).values[ite], p)
        r["best_C"] = gs.best_params_["clf__C"]
        results.append(r)
        print(pd.DataFrame([r]).drop(columns="混淆矩陣").round(3).to_string())
    pd.DataFrame(results).to_csv(RESULTS / "classification_bert.csv", index=False)


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ALL)
