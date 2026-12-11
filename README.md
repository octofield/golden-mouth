# 誰的嘴開過光？期末專題程式與資料

## 資料夾

| 路徑 | 內容 |
| --- | --- |
| `data/company_dict.csv` | 公司名稱詞典（118 家，含中文別名、CEO 名字、產品名；`(?` 開頭的別名是正規表示式） |
| `data/speeches.csv` | 22 場主題演講清單（影片 ID、開始時間、時區） |
| `data/interviews.csv` | 29 支專訪與 Bonus 大會影片（Google I/O、OpenAI DevDay；`form` 欄為「專訪」或「演講」） |
| `data/macro_dates.csv` | FOMC 與 CPI 公布日（排除清單用） |
| `data/raw/` | 逐字稿 JSON（S01–S22 演講、I01–I44 專訪）、貼文（`tweets/`）、中央社報導（`media/cna_jensen.csv`）、股價、財報日 |
| `data/processed/events.csv` | **事件表**（共用欄位） |
| `data/processed/events_full.csv` | 事件表加內部欄位（UTC 時間、活動名稱、提及次數） |
| `data/processed/text_features.csv` | 文字特徵（情緒、數字密度、新穎度、情境標籤、主題、語言），與分析版本無關；中文事件的英文特徵為空值 |
| `data/processed/emb_*.npy` | BERT／FinBERT／mBERT 向量快取（依事件指紋 `emb_ids.csv` 對齊，與版本無關） |
| `data/processed/variants/<版本>/labels.csv` | **標籤表**（每個分析版本一份，含 beta） |
| `results/<版本>/`、`figures/<版本>/` | 各版本的實驗結果與圖 |
| `results_v1/`、`data/processed_v1/` | 改版前（beta=1、排除財報+總經）的原始結果備份 |
| `backup_stage3/` | 階段 4 擴充前（只有核心四人演講＋馬斯克 X，850 筆事件）的程式、資料與結果 |
| `whos_mouth_v2/` | 平行版本（擴充資料的來源）；資料已併入本專案，程式與報告僅供參考 |
| `data/validation_sample.csv` | 事件偵測精確率的人工驗證樣本（待人工填寫；已有填寫內容時程式不會覆蓋） |

## 分析版本

用環境變數切換，各版本結果互不覆蓋（版本名 = `<報酬模型>__<排除規則>`）：

| 環境變數 | 選項 |
| --- | --- |
| `AR_MODEL` | `market_model`（預設，估計期迴歸 alpha、beta）／`market_adj`（個股 − 大盤，beta=1，原始版本） |
| `EXCLUDE_MODE` | `earn`（預設，只排除財報日）／`earn_macro`（再加 FOMC、CPI）／`none` |

**主版本 = `mm__earn`**（市場模型＋只排財報）。其他版本（`ma__earn_macro` 即原始版本、`mm__earn_macro`、`mm__none`）作為穩健性檢查。

## 執行順序

一鍵重跑：`bash run_all.sh`（從標籤開始；資料抓取與事件建構只需做一次）。完整順序（在 `src/` 底下；Windows 請設 `PYTHONUTF8=1`）：

| 步驟 | 指令 | 說明 |
| --- | --- | --- |
| 1 | `fetch_prices.py`、`fetch_earnings.py` | 股價、財報日 |
| 2 | `build_events_speech.py` | 主題演講＋專訪＋Bonus 大會 |
| 2b | `build_events_posts.py` | 馬斯克 X（`musk_posts_all.csv`）、川普 Truth Social；其他人的 X 檔案放進 `data/raw/tweets/x_*.csv` 會自動讀 |
| 2c | `build_events_media.py` | 中央社黃仁勳談話（需先有演講事件，用來去重） |
| 3 | `make_labels.py` | CAR、標籤、排除（依版本） |
| 4 | `analysis_stats.py` | 講者排名、自家 vs 他家、情境（形式 × 點名類型）安慰劑、台股外溢 |
| 5 | `robustness.py` | cluster bootstrap、驗證性假設 H1–H7 與探索性假設 E1–E6（各自 Holm 校正）、檢定力、事件窗與門檻敏感度 |
| 6 | `timestamp_check.py` | 演講時間戳不確定性 |
| 7 | `text_features.py`、`text_analysis.py` | 文字特徵與迴歸、反應預測（只用英文事件） |
| 8 | `models_traditional.py`、`models_bert.py`、`compare_models.py` | 分類模型（中英混合斷詞；BERT、FinBERT、mBERT）與比較 |
| 9 | `clustering.py`、`figures.py` | 分群、圖表 |

套件見 `requirements.txt`（另需 `ftfy`）。BERT 步驟需 `HF_HUB_DISABLE_XET=1`。

## 重要設定（`src/config.py`）

- 期間 2023-01-01 至 2025-12-31；事件窗 [0, +1]；估計期 [−120, −11] 交易日
- 門檻：CAR 超過 `K_SIGMA × √2 ×` 估計期單日 AR 標準差算「漲」，低於負門檻算「跌」
- 時間切分：2024-07-01 之前訓練、之後測試

## 主要結論（主版本 `mm__earn`，階段 4 擴充後）

樣本：8 位發言者（核心：黃仁勳、蘇姿丰、納德拉、馬斯克；Bonus：川普、奧特曼、Amodei、Pichai），
演講、專訪、貼文、中央社媒體談話四種形式，共 1,656 筆事件，只排除財報日後可用 **1,612 筆**（擴充前 827 筆）。
馬斯克占比從約 70% 降到 43%。

1. **名人點名公司，平均而言沒有可偵測的異常報酬。** 全部事件相對於隨機非事件日的 |SCAR| 差為 −0.048（Holm 校正 p = 0.11）；
   核心四人各自都不顯著。馬斯克換成市場模型後仍無效果（只有原始的市場調整＋全排除版本未校正 p < 0.05）。
2. **演講講自家公司，反應比講他家大：有跡象、未穩固。** |SCAR| 差 0.46，cluster 95% CI [0.16, 0.81]，Holm 校正 p = 0.006
   （擴充前 0.37、p = 0.020；只含核心四人的 22 場時仍是 0.37，擴充沒有改變原本的數字）。擴充後在 5 個分析版本下 Holm 校正都顯著，
   留一場次後最低 0.35（拿掉 Google I/O 2023）。但以下問題仍在，所以維持「未穩固」：
   - 只在兩日事件窗出現；[0,+3]（0.22，CI [−0.08, 0.55]）、[−1,+1]（0.21）下不顯著。
   - 對隨機非事件日的比較（H6）校正後不顯著（p = 0.20），只有 25 筆。
   - 自家事件仍是**整場演講合併成一筆**，解讀為「本人主題演講當天自家股票的反應」。
   - 專訪講自家方向一致（+0.31，n = 18）但不顯著；口頭（演講＋專訪）自家 − 他家為 0.40（探索性 Holm p = 0.002）。
3. **新資料的發現（探索性）**：
   - 黃仁勳在台媒體談話提到輝達的 14 筆全部「沒反應」；媒體談話整體與平常日無差別。
   - 川普貼文日的 |SCAR| 反而**低於**同股票隨機日（−0.14，Holm p = 0.004；市場調整模型下校正後不顯著）。原因未查明，可能是發文集中在高波動期間、估計期標準差偏大，不宜解讀為「川普讓股價變穩」。
   - 台股外溢：40 個來源中，被點名台股與同日沒被點名台股的 CAR 差 −0.20 個百分點（CI [−0.67, 0.28]），沒有差異。
4. **文字仍無法解釋或預測反應。** 只用英文事件（1,514 筆）時，情緒、具體數字、新穎度、情境標籤對 |SCAR| 的係數大多含 0（少數未校正 p ≈ 0.04，在多重比較下不穩）；
   預測「有沒有反應」的 AUC 約 0.52–0.57。分類 macro-F1：BERT+SVM 0.34、TF-IDF+KNN 0.33、FinBERT+SVM 0.33、mBERT+SVM 0.32，
   全猜「沒反應」0.29、依比例隨機猜 0.31；FinBERT 勝過全猜沒反應（差 0.04，CI [0.005, 0.07]），但與依比例隨機猜無顯著差異。
   K-Means（k = 8）主要依發言者分群，群與標籤的卡方檢定 p = 0.10。
5. **演講時間戳不是問題**：整體平移 ±2 小時，結論不變。

## 限制

- 貼文只有馬斯克與川普，形式與人仍無法完全分離；其他巨頭的 X 貼文待補。
- 馬斯克貼文資料只到 2025-05-08，川普到 2025-10-25。
- 專訪以影片上架時間為發言時間，部分節目錄影早於上架。
- 檢定力有限：演講自家最小可偵測效果約 0.46 個標準差。
- 事件偵測精確率尚未人工驗證（`data/validation_sample.csv`，已依擴充後的事件重新抽樣）。
- `whos_mouth_v2` 裡的 `pre_drift.py`（事件前後漂移）、`two_stage.py`（兩階段預測）與額外非文字基準尚未移植。

## 資料取得說明

- YouTube 字幕：雲端環境被 YouTube 暫時封鎖，改由瀏覽器開啟各影片的「顯示轉錄稿」面板取得英文字幕（`fetch_transcripts.py` 是原本的自動版本，網路正常時可用）。
- 馬斯克貼文：Hugging Face `fdaudens/musk-tweets`，只涵蓋到 2025-05-08；`musk_posts.csv` 已先篩出 2023 年起、本人發的原創與回覆、且提到詞典內公司的 1,091 則。
