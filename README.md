# 誰的嘴開過光？期末專題程式與資料

完整報告見 [REPORT.md](REPORT.md)。

## 資料夾

| 路徑 | 內容 |
| --- | --- |
| `data/company_dict.csv` | 公司名稱詞典（118 家，含中文別名、CEO 名字、產品名；`(?` 開頭的別名是正規表示式） |
| `data/speeches.csv` | 28 場主題演講清單（影片 ID、開始時間、時區）：核心四人 22 場＋馬斯克 Tesla 活動 5 場＋AMD 2025 分析師日 |
| `data/interviews.csv` | 30 支專訪與 Bonus 大會影片（Google I/O、OpenAI DevDay；`form` 欄為「專訪」或「演講」，`時間類型` 欄為 podcast／電視／現場活動） |
| `data/macro_dates.csv` | FOMC 與 CPI 公布日（排除清單用） |
| `data/raw/` | 逐字稿 JSON（S01–S28 演講、I01–I45 專訪）、貼文（`tweets/`）、中央社報導（`media/cna_jensen.csv`）、股價、財報日 |
| `data/raw/tweets/` | `musk_x_original.csv`、`trump_posts_2023_2025.csv`（由 `scripts/convert_posts.py` 產生）；`source/` 放原始大檔（不進 git） |
| `data/processed/events.csv` | **事件表**（共用欄位） |
| `data/processed/events_full.csv` | 事件表加內部欄位（UTC 時間、活動名稱、提及次數） |
| `data/processed/text_features.csv` | 文字特徵（情緒、數字密度、新穎度、情境標籤、主題、語言），與分析版本無關；中文事件的英文特徵為空值 |
| `data/processed/emb_*.npy` | BERT／FinBERT／mBERT 向量快取（依事件指紋 `emb_ids.csv` 對齊，與版本無關） |
| `data/processed/variants/<版本>/labels.csv` | **標籤表**（每個分析版本一份，含 beta） |
| `results/<版本>/`、`figures/<版本>/` | 各版本的實驗結果與圖 |
| `data/validation_sample.csv` | 事件偵測精確率的人工驗證樣本（待人工填寫；已有填寫內容時程式不會覆蓋）；填好後跑 `src/validation_precision.py` |
| `results_stage4_replies/`、`figures_stage4_replies/`、`data/processed_stage4/` | 階段 5 更新前的備份（馬斯克含回覆、DJT 未修正、安慰劑抽 30 天；不進 git） |
| `results_v1/`、`data/processed_v1/`、`backup_stage3/`、`whos_mouth_v2/` | 更早的備份與平行版本（不進 git） |

## 分析版本

用環境變數切換，各版本結果互不覆蓋（版本名 = `<報酬模型>__<排除規則>`）：

| 環境變數 | 選項 |
| --- | --- |
| `AR_MODEL` | `market_model`（預設，估計期迴歸 alpha、beta）／`market_adj`（個股 − 大盤，beta=1，原始版本） |
| `EXCLUDE_MODE` | `earn`（預設，只排除財報日）／`earn_macro`（再加 FOMC、CPI）／`none` |

**主版本 = `mm__earn`**（市場模型＋只排財報）。其他版本（`mm__earn_macro`、`mm__none`、`ma__earn`、`ma__earn_macro`）作為穩健性檢查。

## 執行順序

一鍵重跑：`bash run_all.sh`（從標籤開始；資料抓取與事件建構只需做一次）。完整順序（在 `src/` 底下；Windows 請設 `PYTHONUTF8=1`）：

| 步驟 | 指令 | 說明 |
| --- | --- | --- |
| 1 | `fetch_prices.py`、`fetch_earnings.py` | 股價、財報日 |
| 1b | `fetch_transcripts.py` | 演講與專訪的 YouTube 字幕（已有的跳過；需 `youtube-transcript-api`） |
| 1c | `python scripts/convert_posts.py`（專案根目錄） | 原始貼文檔 → 馬斯克、川普貼文 CSV |
| 2 | `build_events_speech.py` | 主題演講＋專訪＋Bonus 大會 |
| 2b | `build_events_posts.py` | 馬斯克 X、川普 Truth Social（都只用原創貼文＋引用）；其他人的 X 檔案放進 `data/raw/tweets/x_*.csv` 會自動讀 |
| 2c | `build_events_media.py` | 中央社黃仁勳談話（需先有演講事件，用來去重） |
| 3 | `make_labels.py` | CAR、標籤、排除（依版本） |
| 4 | `analysis_stats.py` | 講者排名、自家 vs 他家、情境（形式 × 點名類型）安慰劑、台股外溢 |
| 5 | `robustness.py` | cluster bootstrap、驗證性假設 H1–H7 與探索性假設 E1–E6（各自 Holm 校正）、檢定力、事件窗與門檻敏感度、原場次敏感度 |
| 6 | `timestamp_check.py` | 演講時間戳不確定性、專訪時間敏感度 |
| 7 | `text_features.py`、`text_analysis.py` | 文字特徵與迴歸、反應預測（只用英文事件）、驗證樣本 |
| 8 | `models_traditional.py`、`models_bert.py`、`compare_models.py` | 分類模型（中英混合斷詞；BERT、FinBERT、mBERT）與比較 |
| 9 | `clustering.py`、`figures.py` | 分群、圖表 |
| 10 | `validation_precision.py` | 事件偵測精確率（驗證樣本有人填才執行） |

套件見 `requirements.txt`（含 `ftfy`、`youtube-transcript-api`、`yt-dlp`）。BERT 步驟需 `HF_HUB_DISABLE_XET=1`。

## 重要設定（`src/config.py`）

- 期間 2023-01-01 至 2025-12-31；事件窗 [0, +1]；估計期 [−120, −11] 交易日
- 門檻：CAR 超過 `K_SIGMA × √2 ×` 估計期單日 AR 標準差算「漲」，低於負門檻算「跌」
- 時間切分：2024-07-01 之前訓練、之後測試
- 安慰劑：同一檔股票在期間內**所有**合格非事件日的平均（不抽樣，無抽樣誤差）

## 主要結論（主版本 `mm__earn`，階段 5 更新後）

樣本：8 位發言者（核心：黃仁勳、蘇姿丰、納德拉、馬斯克；Bonus：川普、奧特曼、Amodei、Pichai），
演講、專訪、貼文、中央社媒體談話四種形式，共 1,232 筆事件，只排除財報日後可用 **1,202 筆**。
貼文只用原創貼文與引用（不含回覆），馬斯克占比 32%。
公司詞典已修正 INTC、GS、AMZN、GM 的名稱誤判（PR #1，移除 24 筆事件）。

1. **名人點名公司，平均而言沒有可偵測的異常報酬。** 全部事件相對於同股票非事件日的 |SCAR| 差為 −0.034（Holm 校正 p = 0.35），
   5 個分析版本都不顯著；核心四人中只有蘇姿丰邊緣顯著（見第 3 點）。
2. **演講講自家公司，反應比講他家大：有跡象、未穩固。** |SCAR| 差 0.45，cluster 95% CI [0.20, 0.75]，Holm 校正 p = 0.003，
   5 個分析版本都顯著，留一場次後最低 0.37；只含原 22 場時仍是 0.36。演講講自家相對於平常日（H6）0.35，Holm p = 0.036（3/5 個版本顯著，ma__earn 剛好 0.050）。
   但以下問題仍在，所以維持「未穩固」：
   - 只在兩日事件窗出現；[0,+3]（0.23，CI [−0.03, 0.49]）、[−1,+1]（0.21）下不顯著。
   - H6 變顯著主要來自新增的 Tesla 活動與 AMD 分析師日；只含原 22 場時為 0.25（未校正 p = 0.08）。
   - 自家事件仍是**整場演講合併成一筆**（31 筆），解讀為「本人主題演講當天自家股票的反應」。
   - 專訪講自家方向一致（+0.23，n = 19）但不顯著；口頭（演講＋專訪）自家 − 他家為 0.37（探索性 Holm p = 0.005）。
3. **其他發現（探索性）**：
   - 川普貼文日與同股票平常日沒有差異（−0.099，Holm p = 0.15）。先前「川普顯著低於平常日」是詞典把川普簽名「DJT」誤判成川普媒體科技，加上安慰劑只抽 30 天的抽樣誤差造成。
   - 黃仁勳在台媒體談話提到輝達的 14 筆全部「沒反應」；媒體談話整體與平常日無差別。
   - 台股外溢：42 個來源中，被點名台股與同日沒被點名台股的 CAR 差 −0.19 個百分點（CI [−0.64, 0.28]），沒有差異。
   - 蘇姿丰的事件 |SCAR| 高於平常日 0.12（H4，Holm p = 0.036；3/5 個版本顯著）。但只有 11 個 cluster，屬於**邊緣、不穩健**的結果。
4. **文字幾乎無法解釋或預測反應。** 只用英文事件（1,104 筆）時，情緒、具體數字、新穎度、情境標籤對 |SCAR| 的係數都含 0
   （只看演講時「含具體數字」p = 0.055，也不顯著）；
   預測「有沒有反應」的 AUC 約 0.52–0.56，不如只用講者／形式／自家的非文字基準（0.60）。
   分類 macro-F1：mBERT+SVM 0.34、TF-IDF+KNN 0.34、BERT+SVM 0.32、FinBERT+SVM 0.31，全猜「沒反應」0.29、依比例隨機猜 0.31（單次抽樣）。
   **mBERT 勉強勝過最簡單的基準，但不穩健**：mBERT − 全猜沒反應 = 0.052，CI [0.015, 0.088]；
   但詞典修正只拿掉 23 筆可用事件，mBERT 就從 0.31 跳到 0.34，成對比較也沒有做多重比較校正。其他文字模型都沒有顯著勝過基準。
   K-Means（k = 8）主要依發言者分群，群與標籤的卡方檢定 p = 0.89。
5. **時間戳不是問題**：演講時間整體平移 ±2 小時，結論不變；專訪改成「只用 podcast」或「全部提前一個交易日」，E6 仍顯著。

## 限制

- 其他巨頭（納德拉、蘇姿丰、Pichai、奧特曼）沒有 X 貼文資料（API 需付費），貼文只有馬斯克與川普，形式與人仍無法完全分離。
- 馬斯克貼文只到 2025-12-10，且不含回覆；川普到 2025-12-31。
- Tesla Investor Day 大部分時間由其他高層發言，事件仍算在馬斯克名下。
- 專訪以影片上架時間為發言時間；現場活動類已盡量更正為活動日（I06），其他以敏感度分析檢查。
- 檢定力有限：演講自家的最小可偵測效果約 0.40 個標準差。
- 事件偵測精確率尚未人工驗證（`data/validation_sample.csv`）。
- 詞典已知漏判 1 筆：川普 2025-10-07 只有連結的貼文（網址含 `trumps-intel-investment`），小寫 intel 無法和情報單位區分。
- 灰色地帶尚未決定：川普宣傳書籍的「#1 on Amazon」3 筆、引用「CBS News poll」當消息來源的貼文。
- `whos_mouth_v2` 裡的 `pre_drift.py`（事件前後漂移）、`two_stage.py`（兩階段預測）與額外非文字基準尚未移植。

## 資料取得說明

- YouTube 字幕：`fetch_transcripts.py` 用 `youtube-transcript-api` 自動抓；若被 YouTube 封鎖，改由瀏覽器開啟「顯示轉錄稿」面板取得（`scripts/extract_browser_transcript.py`）。開始時間用 `yt-dlp` 讀直播開始時間。
- 馬斯克貼文：主要來自爬蟲輸出的 `elonmusk-ALL-2025-12-10.json`（原創＋引用，到 2025-12-10）；其 2023-11-29 至 12-24 的空洞與約 3% 缺漏，用 Hugging Face `fdaudens/musk-tweets` 的原創貼文補上（同一秒去重）。
- 川普貼文：`djt_posts_dec2025.csv`（Truth Social＋X，到 2025-12-31），排除轉貼、保留已刪除貼文。
