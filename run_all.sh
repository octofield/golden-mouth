#!/usr/bin/env bash
# 一鍵重跑主分析版本（市場模型 + 只排財報）。其他版本：VARIANT=... AR_MODEL=... EXCLUDE_MODE=... bash run_all.sh
# 資料抓取（fetch_*.py）與事件建構只需做一次，這裡從標籤開始。事件建構順序：
#   build_events_speech.py → build_events_posts.py → build_events_media.py（媒體需要演講事件去重）
export PYTHONUTF8=1
set -e
cd "$(dirname "$0")/src"
export HF_HUB_DISABLE_XET=1
python make_labels.py          # 標籤（依 AR_MODEL / EXCLUDE_MODE）
python analysis_stats.py       # 講者排名、自家 vs 他家、安慰劑、外溢
python robustness.py           # cluster bootstrap、Holm 校正、檢定力、敏感度
python timestamp_check.py      # 演講時間戳不確定性
# 文字特徵與版本無關；事件指紋跟目前事件表不一致（事件表重建過）才重算
python -c "import pandas as pd,sys; from common import event_keys; f='../data/processed/'; sys.exit(0 if pd.read_csv(f+'text_features_keys.csv').key.tolist()==event_keys(pd.read_csv(f+'events_full.csv')) else 1)" 2>/dev/null || python text_features.py
python text_analysis.py        # 文字特徵迴歸與反應預測
python models_traditional.py   # 傳統分類
python models_bert.py          # BERT / FinBERT / mBERT 向量 + SVM（向量依事件編號快取，只算一次）
python compare_models.py
python clustering.py
python speaker_id.py            # 遮住公司名與姓名後，文字能不能認出講者
python figures.py
python validation_precision.py # 事件偵測精確率（validation_sample.csv 還沒人填時自動略過）
