"""全組共用設定：發言者、市場、期間、門檻。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

# ---------- 分析版本（用環境變數切換，各版本的標籤、結果、圖互不覆蓋）----------
# AR_MODEL：market_adj = 個股 − 大盤（beta 固定為 1，原始版本）；market_model = 估計期迴歸出 alpha、beta
# EXCLUDE_MODE：earn = 只排除財報日；earn_macro = 財報 + FOMC/CPI；none = 都不排除
AR_MODEL = os.environ.get("AR_MODEL", "market_model")
EXCLUDE_MODE = os.environ.get("EXCLUDE_MODE", "earn")
_SHORT = {"market_model": "mm", "market_adj": "ma"}
VARIANT = os.environ.get("VARIANT", f"{_SHORT[AR_MODEL]}__{EXCLUDE_MODE}")
VPROC = PROC / "variants" / VARIANT      # 該版本的 labels.csv、BERT 向量快取
RESULTS = ROOT / "results" / VARIANT
FIGS = ROOT / "figures" / VARIANT
for _d in (VPROC, RESULTS, FIGS):
    _d.mkdir(parents=True, exist_ok=True)

START = "2023-01-01"
END = "2025-12-31"
# 估計期要往前多抓，股價從這天開始下載
PRICE_START = "2022-06-01"
PRICE_END = "2026-01-15"

SPEAKERS = {
    "黃仁勳": {"en": "Jensen Huang", "own": "NVDA"},
    "蘇姿丰": {"en": "Lisa Su", "own": "AMD"},
    "納德拉": {"en": "Satya Nadella", "own": "MSFT"},
    "馬斯克": {"en": "Elon Musk", "own": "TSLA"},
}
# Bonus 對照組（階段 4 擴充，資料來自 whos_mouth_v2）：川普（自家＝DJT）、奧特曼與阿莫迪（公司未上市，只有「講他家」）、皮查伊（Google）
BONUS = {
    "川普": {"en": "Donald Trump", "own": "DJT"},
    "奧特曼": {"en": "Sam Altman", "own": None},
    "阿莫迪": {"en": "Dario Amodei", "own": None},
    "皮查伊": {"en": "Sundar Pichai", "own": "GOOGL"},
}
ALL_SPEAKERS = {**SPEAKERS, **BONUS}

# 階段 5 新增演講（S23–S28：馬斯克 Tesla 活動、AMD 分析師日）之前的演講場次，供敏感度比較
ORIGINAL_CORE_SPEECH_IDS = [f"S{i:02d}" for i in range(1, 23)]                   # 階段 3：核心四人 22 場
ORIGINAL_SPEECH_IDS = ORIGINAL_CORE_SPEECH_IDS + ["I01", "I02", "I03", "I08", "I09"]  # 階段 4：再加 Google I/O、DevDay

# 大盤：台股用加權指數，美股用 NASDAQ Composite（費半做穩健性檢查）
MARKET_INDEX = {"TW": "^TWII", "US": "^IXIC"}
ROBUST_INDEX = {"US": "^SOX"}

# 收盤時間（當地）
MARKET_TZ = {"TW": "Asia/Taipei", "US": "America/New_York"}
MARKET_CLOSE = {"TW": "13:30", "US": "16:00"}
CALENDAR = {"TW": "XTAI", "US": "XNYS"}

# 事件窗 [0, +1]；估計期 [-120, -11]（交易日）
EVENT_WINDOW = (0, 1)
EST_WINDOW = (-120, -11)
MIN_EST_OBS = 60

# 門檻：CAR 超過 k 倍「該股兩日 CAR 的平常波動」算漲/跌
K_SIGMA = 1.0

LABELS = ["跌", "沒反應", "漲"]
MIN_EVENTS_FOR_RANKING = 30

# 時間切分：這天（含）之前的事件訓練，之後測試
SPLIT_DATE = "2024-07-01"
RANDOM_STATE = 42
