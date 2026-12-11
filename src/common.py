"""共用工具：公司名稱比對、交易日對應、異常報酬計算。"""
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from config import AR_MODEL, EST_WINDOW, MARKET_CLOSE, MARKET_INDEX, MARKET_TZ, MIN_EST_OBS, RAW, ROOT


# ---------- 公司名稱詞典 ----------
@lru_cache(maxsize=1)
def load_company_dict():
    return pd.read_csv(ROOT / "data" / "company_dict.csv").fillna("")


@lru_cache(maxsize=1)
def _patterns():
    """回傳 [(ticker, compiled_regex)]。aliases 區分大小寫，ci_aliases 不分大小寫。"""
    pats = []
    for _, r in load_company_dict().iterrows():
        parts = []
        for a in [x for x in r.aliases.split("|") if x]:
            if a.startswith("(?"):
                parts.append(a)  # 已是正規表示式（如 (?<!美)超微，避免把「美超微」算成超微）
            elif re.search(r"[一-鿿]", a):
                parts.append(re.escape(a))  # 中文不需要字邊界
            else:
                parts.append(r"(?<![A-Za-z0-9])" + re.escape(a) + r"(?![A-Za-z0-9])")
        cs = re.compile("|".join(parts)) if parts else None
        ci_parts = [r"(?<![A-Za-z0-9])" + re.escape(a) + r"(?![A-Za-z0-9])"
                    for a in r.ci_aliases.split("|") if a]
        ci = re.compile("|".join(ci_parts), re.IGNORECASE) if ci_parts else None
        pats.append((r.ticker, cs, ci))
    return pats


def find_companies(text):
    """回傳 {ticker: [(start, end), ...]}，列出文字中每家公司被提到的位置。"""
    hits = {}
    for ticker, cs, ci in _patterns():
        spans = []
        for rx in (cs, ci):
            if rx is not None:
                spans += [m.span() for m in rx.finditer(text)]
        if spans:
            hits[ticker] = sorted(set(spans))
    return hits


def ticker_market(ticker):
    d = load_company_dict().set_index("ticker")
    return d.loc[ticker, "market"]


# ---------- 中英混合斷詞 ----------
_EN = re.compile(r"[A-Za-z][A-Za-z0-9'&.-]*[A-Za-z0-9]|[A-Za-z]")
_CJK = re.compile(r"[\u4e00-\u9fff]+")


def mixed_tokens(t):
    """英文取小寫單字與相鄰雙字詞（去停用字），中文取字元雙連（character bigram，Nie et al., 2000）。

    中央社的黃仁勳談話是中文，其餘逐字稿與貼文是英文；中文沒有空白，預設的 \\w+ 會把整句當成一個 token。
    """
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    en = [re.sub(r"'s$", "", w.lower()) for w in _EN.findall(t)]
    en = [w for w in en if w not in ENGLISH_STOP_WORDS and len(w) > 1]
    toks = en + [a + " " + b for a, b in zip(en, en[1:])]
    for run in _CJK.findall(t):
        toks += [run[i:i + 2] for i in range(len(run) - 1)] if len(run) > 1 else [run]
    return toks


def is_chinese(t, thr=0.3):
    """中文字元占非空白字元三成以上視為中文文本（中央社媒體談話）。"""
    t = re.sub(r"\s", "", str(t))
    return len(t) > 0 and len(_CJK.findall(t)) > 0 and sum(len(x) for x in _CJK.findall(t)) / len(t) >= thr


def event_keys(ev):
    """事件指紋（事件編號|來源|股票代號），用來判斷快取的文字特徵／向量是否對應目前的事件表。"""
    return (ev.事件編號 + "|" + ev.source_id.astype(str) + "|" + ev.股票代號).tolist()


# ---------- 股價與交易日 ----------
@lru_cache(maxsize=1)
def load_prices():
    px = pd.read_csv(RAW / "prices" / "close.csv", index_col=0, parse_dates=True)
    return px


@lru_cache(maxsize=2)
def trading_days(market):
    """以該市場大盤指數有收盤價的日子當作交易日（自動處理颱風假等臨時休市）。"""
    idx = load_prices()[MARKET_INDEX[market]].dropna().index
    return pd.DatetimeIndex(idx).normalize()


def effective_day(ts_utc, market):
    """發言時間 → 第一個「收盤時間晚於發言時間」的交易日（收盤後的發言算到下一個交易日）。"""
    ts_utc = pd.Timestamp(ts_utc)
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.tz_localize("UTC")
    local = ts_utc.tz_convert(MARKET_TZ[market])
    hh, mm = map(int, MARKET_CLOSE[market].split(":"))
    days = trading_days(market)
    d = pd.Timestamp(local.date())
    close_today = local.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if d in days and local < close_today:
        return d
    pos = days.searchsorted(d, side="right")
    return days[pos] if pos < len(days) else pd.NaT


@lru_cache(maxsize=None)
def _returns(ticker, index=None):
    """回傳 (個股日報酬, 大盤日報酬)，只用該市場的交易日。"""
    market = ticker_market(ticker)
    px = load_prices()
    days = trading_days(market)
    idx_name = index or MARKET_INDEX[market]
    r = px[ticker].reindex(days).pct_change(fill_method=None)
    rm = px[idx_name].reindex(days).pct_change(fill_method=None)
    return r, rm


def abnormal_returns(ticker, index=None):
    """市場調整模型：AR = 個股日報酬 − 大盤日報酬（beta 固定為 1）。"""
    r, rm = _returns(ticker, index)
    return (r - rm).rename(ticker)


def car_detail(ticker, day0, window=(0, 1), index=None, model=None):
    """回傳 dict：car、sd（估計期單日 AR 標準差）、n_est、beta、alpha。

    model="market_adj"：AR = R − Rm（原始版本）。
    model="market_model"：估計期 [-120,-11] 以 OLS 估 R = a + b·Rm，AR = R − (a + b·Rm)，sd 為殘差標準差（自由度 n−2）。
    """
    model = model or AR_MODEL
    r, rm = _returns(ticker, index)
    days = r.index
    bad = {"car": np.nan, "sd": np.nan, "n_est": 0, "beta": np.nan, "alpha": np.nan}
    if day0 not in days:
        return bad
    k = days.get_loc(day0)
    lo, hi = k + window[0], k + window[1]
    if hi >= len(days):
        return bad
    e0, e1 = max(0, k + EST_WINDOW[0]), max(0, k + EST_WINDOW[1] + 1)
    if model == "market_adj":
        ar = r - rm
        c = ar.iloc[lo:hi + 1].sum(min_count=hi - lo + 1)
        est = ar.iloc[e0:e1].dropna()
        sd = est.std(ddof=1) if len(est) >= MIN_EST_OBS else np.nan
        return {"car": c, "sd": sd, "n_est": len(est), "beta": 1.0, "alpha": 0.0}
    if model != "market_model":
        raise ValueError(model)
    est = pd.concat([r.iloc[e0:e1], rm.iloc[e0:e1]], axis=1, keys=["r", "m"]).dropna()
    if len(est) < MIN_EST_OBS:
        return {**bad, "n_est": len(est)}
    x, y = est.m.values, est.r.values
    beta = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    alpha = y.mean() - beta * x.mean()
    resid = y - (alpha + beta * x)
    sd = resid.std(ddof=2)
    ar_ev = r.iloc[lo:hi + 1] - (alpha + beta * rm.iloc[lo:hi + 1])
    c = ar_ev.sum(min_count=hi - lo + 1)
    return {"car": c, "sd": sd, "n_est": len(est), "beta": beta, "alpha": alpha}


def car(ticker, day0, window=(0, 1), index=None):
    """回傳 (CAR, 估計期 AR 標準差, 估計期觀測數)。模型由 config.AR_MODEL 決定。"""
    d = car_detail(ticker, day0, window, index)
    return d["car"], d["sd"], d["n_est"]


# ---------- BERT 類模型的 tokenizer ----------
class WordPiece:
    """只附 vocab.txt 的模型（FinBERT）用 tokenizers 套件直接建 WordPiece；其餘模型走 AutoTokenizer。
    （新版 transformers 用 BertTokenizerFast(vocab_file=...) 會讓所有字變成 [UNK]，所以不用那個寫法。）"""

    def __init__(self, name):
        if "finbert" in name:
            from huggingface_hub import hf_hub_download
            from tokenizers import BertWordPieceTokenizer
            self._tk = BertWordPieceTokenizer(hf_hub_download(name, "vocab.txt"), lowercase=True)
            self.cls_id, self.sep_id, self.unk_id = (self._tk.token_to_id(x) for x in ("[CLS]", "[SEP]", "[UNK]"))
            self._enc = lambda s: self._tk.encode(s, add_special_tokens=False).ids
        else:
            from transformers import AutoTokenizer
            tk = AutoTokenizer.from_pretrained(name)
            self.cls_id, self.sep_id, self.unk_id = tk.cls_token_id, tk.sep_token_id, tk.unk_token_id
            self._enc = lambda s: tk(s, add_special_tokens=False)["input_ids"]

    def encode(self, text):
        return self._enc(text)
