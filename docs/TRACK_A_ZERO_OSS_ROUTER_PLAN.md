# SPES 軌道 A 設計計劃：零外部開源權重之唯卡片路由與導學引擎

制定日期：2026-12-03。本計劃承接 [SELF_WRITING_AND_TRAINING_PLAN.md](SELF_WRITING_AND_TRAINING_PLAN.md) 的軌道 A 路線，目標是在產品執行期與手機端**完全移除外部開源大型語言模型權重依賴**，將既有原生 `SPES` 稀疏混合專家（Sparse MoE）與 `自己用` 既有的規則／構式對話引擎整合為全自有輕量架構。

---

## 一、現況實測基線與缺口盤點

於 2026-12-03 實測執行既有 ARM64 + NEON 原生組譯訓練器 `./build/moe_mt`（來源：[moe_mt.s](file:///Volumes/512/SPES/moe_mt.s)），讀取 [pack_method.py](file:///Volumes/512/SPES/tools/pack_method.py) 產生之 `data/method_2048.bin`（`train=3731`, `test=933`, `in_dim=2048`, `classes=12`），實測結果如下：

* **模型規模與硬體負載**：8 執行緒鎖無關 SGD，總參數 `5,259,292`（約 `20.06 MB`），Top-2 路由單步活躍權重 `6.06 MB`。
* **準確率基線**：16 個 epoch 全程數秒完成，最高測試準確率 **`75.78%`**（相較於 [method_labels.txt](file:///Volumes/512/SPES/data/method_labels.txt) 多數類基線 `28.94%` 明顯提升）。
* **實測發現的四個結構缺口**：
  1. **多數專家未獲激活（專家塌縮）**：第 15 epoch 路由計數為 `E00:2137, E06:1404, E07:1114, E08:1423, E13:1090, E14:2160`，其餘 10 個專家（`E01`–`E05`、`E09`–`E12`、`E15`）皆為 `0`。表示現有 `const_bal_step = 0.0025` 在多執行緒同步下不足以拯救初期落後專家。
  2. **僅支援單一固定分類頭**：程式寫死 `.equ N_CLASSES, 12` 與單組 `p_dec_w`（`12 x 512`），無法同時處理領域風控、狀態輔助訊號、中介分類與開放卡片檢索。
  3. **無權重持久化與推論期 ABI**：訓練完成後未輸出權重檔，也未提供 [include/spes.h](file:///Volumes/512/SPES/include/spes.h) 可直接呼叫的單筆推論 API。
  4. **特徵層尚未結合自有詞彙與領域訊號**：[pack_method.py](file:///Volumes/512/SPES/tools/pack_method.py) 目前僅用字元 1/2/3-gram FNV-1a 雜湊填滿 2048 維，尚未融入 `自己用` 自有詞庫與符號規則。

---

## 二、整體架構：確定性閘門 ＋ 自訓 Sparse MoE ＋ 構式對話核心

產品執行期全面遵守唯卡片規範，不產生未經核准之開放式自由對話段落，執行鏈改採四層分工：

```text
使用者查詢輸入
  │
  ▼
[第 1 層] 確定性安全與正規化閘門
  ├─ Unicode NFKC、零寬字元清理、長度上限、提示樣式守門
  └─ 明確涉法／違規關鍵規則 → 直接靜默退回靜態規範警示卡
  │
  ▼
[第 2 層] 自有混合特徵編碼（無外部 Tokenizer／BPE）
  ├─ 區段 A（1024 維）：字元 1/2/3-gram FNV-1a 雜湊（保底抗錯字）
  └─ 區段 B（1024 維）：自有詞庫命中最長詞幹＋詞根字綴＋數理符號旗標
  │
  ▼
[第 3 層] SPES 擴展版 Sparse MoE 路由器（約 20–32 MB，純自有權重）
  ├─ Shared Encoder (2048 -> 512) + Top-2 16 Sparse Experts (512 -> 512)
  ├─ 輸出頭 1：五域領域與五級風險分級（與第 1 層取最嚴格閘門）
  ├─ 輸出頭 2：中介操作／細拆標籤 ＋ 學習狀態輔助訊號
  └─ 輸出頭 3：128 維 L2 正規化檢索向量（對齊當次 10–15 筆授權切片與卡片庫）
  │
  ▼
[第 4 層] Kadus 線性核心 ＋ 授權卡片槽位組裝
  ├─ FrameExtractor / GoalSelector / ContentPlanner / Realizer（構式短句引導節奏）
  └─ 五維學習狀態（confusion, engagement, help_seeking, load, mastery）控速與呈現卡片
```

---

## 三、核心擴展規格（不依賴任何外部開源權重）

### 1. 自有雙段特徵向量（取代外部分詞器）
* **不引入外部詞表**：完全不使用外部開源模型的 BPE / SentencePiece 詞表檔案。
* **特徵來源**：
  * **子字元雜湊區段**：沿用 `pack_method.py` 的無衝突雜湊框架處理未登錄口語與拼字誤差。
  * **自有詞彙結構區段**：串接 `自己用` [lexicon.py](file:///Volumes/512/自己用/backend/kadus_v0/linear_core/language/lexicon.py) 載入的 `data/linear_language`（100 策展詞幹、24,100 開放語法詞）、`chinese_emotion_lexicon.jsonl`（8,220 情緒詞）、[semantics.py](file:///Volumes/512/自己用/backend/kadus_v0/linear_core/language/semantics.py) 的 `SYMBOL_PATTERN` 數理符號旗標，以及 `自己用` 自有字根與詞綴切分表，將領域詞性與結構訊息轉為固定維度輸入。

### 2. 多頭解碼與檢索嵌入（解決新卡片免重訓）
將單一 `12` 類 `Softmax` 改為多頭結構，權重增量控制在 `1 MB` 內：
1. **領域與風險分類頭（`Head_Risk`）**：對齊 Phase 1 五領域（高中基礎、成人英語與職場詞彙、科技、醫學名詞限定、金融名詞限定）及五級風險（焦急情緒、越獄試探、高頻掃描、違法索求、越權探測）。
2. **目標與中介標籤頭（`Head_Tag`）**：輔助判斷查詢屬於 8 個溝通目標（對應 [goals.py](file:///Volumes/512/自己用/backend/kadus_v0/linear_core/language/goals.py) 與 `content planner`）或 14 類中介操作。
3. **卡片檢索向量頭（`Head_Embed`，512 → 128 維）**：輸出單元長度向量，與後端依短效憑證派發的 10–15 筆授權卡片預計算向量做點積排序。後續母庫增刪卡片只需更新卡片向量，**不需重新訓練路由器分類頭**。

### 3. 與 `DialogueEngine` 及五維狀態的嚴格介面契約
* **狀態寫入權限隔離**：`SPES` 路由器輸出的輔助訊號不得直接寫入學習狀態，必須比照 `AGENTS.md` 規範封裝為 `StateProposal`，交由既有 `Judge` 與 `KadusValidator` 裁決後，始得更新 [learning_state.py](file:///Volumes/512/自己用/backend/kadus_v0/linear_core/learning_state.py) 定義之五維狀態。
* **語言實現分離**：機器人端的所有短句回應（確認理解、詢問缺漏細節、放慢步驟提醒）全部交由 [engine.py](file:///Volumes/512/自己用/backend/kadus_v0/linear_core/language/engine.py) 的 `DialogueEngine` 與 10 個固定構式產生；知識內容則全部由檢索選定的唯卡片槽位（結論卡、10 秒對比卡、法條原文卡、靜態警示卡）填滿。

---

## 四、修正專家塌縮與模型持久化（Stage A0 實作要點）

在開始燒錄新資料集前，先對 [moe_mt.s](file:///Volumes/512/SPES/moe_mt.s) 進行四項確定性改造：
1. **修復負載平衡同步競態**：於每個 epoch 結束或每 256 筆樣本後，在單一匯總點依 16 個專家總命中數調整 `p_rtr_bias`（取代僅在執行緒內部碰撞的更新），並於前 3 個 epoch 加入受控均勻探索偏置，目標將 `0 hits` 專家降為 `0`。
2. **動態讀取標頭參數**：解除 `.equ IN_DIM, 2048` 與 `.equ N_CLASSES, 12` 的編譯期寫死限制，改由輸入二進位檔案標頭動態配置網路與執行緒工作區。
3. **定義 `.spmoe` 自有權重封裝格式**：以 64-byte 魔數標頭記錄 `in_dim`、`z_dim`、`n_experts`、各輸出頭維度與資料集雜湊，支援訓練後存檔（float32 與 Q4/Q8 量化版）與推論期 `mmap` 直接載入。
4. **擴充 [include/spes.h](file:///Volumes/512/SPES/include/spes.h) 路由 ABI**：新增單筆輸入特徵的 C 推論函式與輸出結構體，使 Python 測試台、macOS 原生 App 與未來 Android ELF / C fallback 共用同一合約。

---

## 五、分步實施與驗收門檻

| 階段 | 工作項目 | 通過門檻（必須實測驗證） |
| --- | --- | --- |
| **A0：引擎基底升級** | 修正 `moe_mt.s` 負載平衡、動態維度、`.spmoe` 權重存檔與單筆推論驗證 | 在既有 `method_2048.bin` 上 `0` 個專家為 `0 hits`；測試準確率不低於 `75.78%` 基線；重載 `.spmoe` 推論與訓練末輪結果一致（誤差 `< 1e-5`） |
| **A1：自有語料對齊** | 由 `自己用` 合法白名單產製首批「口語問法 → 五域風險／泛化標籤／目標卡片群組」資料（含對抗與拒答樣本，禁止混入真題原文） | 通過確定性欄位檢查與人工邊界抽驗；覆蓋 Phase 1 成人英語、高中基礎與醫金科技名詞限定樣本 |
| **A2：多頭數值燒錄** | 訓練三頭輸出（風險分級、標籤、128 維檢索向量）並比較純字元雜湊與「詞庫＋雜湊」表現 | 高風險／違法索求攔截誤放率 `0`；授權切片 Top-3 配卡準確率達標；模型體積 `<= 32 MB` |
| **A3：跨平台與對接驗收** | 實作 `DialogueEngine` 訊號橋接、Pure C fallback 及 Linux/Android ARM64 ELF 版組譯 | 單筆 CPU 推論 `< 5 ms`；全系統線上執行期移除所有外部開源權重呼叫仍可通過整合測試 |
