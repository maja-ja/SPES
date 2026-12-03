# SPES 特製引擎定位與跨平台算力架構（Specialized Engine Positioning v1.1）

修訂日期：2026-12-03（修正第一版誤將目標平台限縮於 Apple 生態之表述）。本文件界定 **SPES** 專案的工程定位：這是一顆**為知識卡片生態、低耗能裝置推論與結構化拆解裁剪的跨平台特製引擎**。

---

## 一、核心定位：統一 ABI 與二進位格式的跨平台特製內核

SPES 的「特製」在於任務與資料契約本身，而非綁死單一硬體品牌：

1. **跨平台不變的特製契約層**
   - **統一計算介面（`include/spes.h` C ABI）**：固定提供 `spes_load`、`spes_reset_kv`、`spes_forward`、`spes_forward_kv`（跳過預填 `LM Head`）、`spes_sample` 與 `spes_free`，供上層 Python、Swift、Kotlin JNI 或 C/C++ 無縫替換底層運算實作。
   - **統一權重封裝（48-byte `SPQ4` / `SPQ9`）**：同時相容 `Qwen2.5`（`0.5B / 1.5B / 3B / 7B`）與 `Llama-3`（`3B / 8B`，128,256 詞表），讓手機端低耗能選卡與工作站端離線產題共用同一套模型封裝。
   - **為唯卡片與受控輸出裁剪**：原生支援 `spes_forward_kv` 預填加速、高頻詞彙與符號直覺檢索（`spes_kadus` 算式攔截），以及無自由聊天之結構化標籤／JSON 輸出契約。
2. **可替換的硬體計算後端（現況與延伸）**
   - **Apple Silicon ARM64 Mach-O 後端（現已完成）**：`spes_q4.s`／`spes_qwen.s`（`NEON` + `SDOT` 四倍展開 + 無鎖執行緒池）與 `spes_metal.m`（Metal 異質記憶體驗證）。
   - **Android / Linux ARM64 ELF 後端（待補齊移植）**：將現有 ARM64 組合語言核心從 Darwin Mach-O 符號與重定位語法調整為標準 ELF ABI，即可讓 Android 手機與 ARM Linux 設備直接執行同一份 `SPES` C ABI 與 `.spq4` 權重。
   - **x86_64 與 GPU 後端（待補齊移植，含 Google Colab / 一般 PC）**：針對 x86_64（`AVX2`／`AVX-512 VNNI`）與 CUDA GPU 實作同一份 `spes.h` ABI 後，Google Colab 與一般伺服器即可**直接運行 `SPES` 引擎本身**而非借用外部框架。

---

## 二、雙場景職責與各平台驗證邊界

1. **雙場景任務分工**
   - **終端裝置（iOS / Android / 筆電，以 `0.5B` / `1.5B` 為主）**：負責高頻、低耗能本地泛化、從中央領取 10～15 筆授權切片配卡、個人狀態節奏判定與本機紀錄。
   - **工作站與雲端算力節點（以 `3B / 8B / 14B+` 為主）**：負責離線大量拆題、跨科記號與陷阱萃取、以及產題品質驗證。
2. **在現階段對 Google Colab 的實際可測範圍**
   - **目前現況**：在尚未補齊 x86_64 / CUDA 版 `spes.h` 後端之前，現行 `spes_q4.s` 為 Apple Mach-O ARM64 語法，**現階段尚不能直接把 `spes_q4.s` 丟進 Colab 編譯執行**。
   - **短期做法**：Colab 現階段可直接以標準 CUDA 環境測「14B／32B／70B 拆題智商與準確率天花板」。
   - **中期目標**：一旦補上 CUDA／x86_64 後端實作同一個 `spes.h` ABI 與 `.spq4` 讀取器，就能直接在 Colab 上以真實 GPU 頻寬實測 **`SPES` 特製引擎本身在 14B–70B 下的速度與品質雙重天花板**。
