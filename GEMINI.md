# 自動 Git 提交規則 (Auto Git Commit Rule)

## 核心原則
在每一次對話或任務處理完畢、回覆使用者之前，只要本工作區內有任何檔案變更（新增、修改、刪除），LLM 必須主動執行 git 提交，確保開發歷程完整被記錄。

## 執行步驟
1. **檢查變更**：
   執行 `git status --porcelain`，確認是否有 staged 或 unstaged 的變更。
2. **暫存變更**：
   若有變更，執行 `git add -A`（或針對本次相關異動檔案執行 `git add`）。
3. **提交 Commit**：
   依據本次對話實際進行的工作內容，撰寫簡明具體且有意義的 Commit 訊息。
   - 範例格式：`<type>: <description>`（例如 `feat: 新增 SPES-32 指令集實作` 或 `refactor: 調整 vm 記憶體存取邏輯`）
4. **輸出紀錄摘要**：
   在對話結尾處簡要告知使用者本次的 Commit Hash 與訊息（例如 `[git] a1b2c3d: <commit message>`）。

## 例外情況
- 若當次對話僅為純文字詢問、分析或查閱檔案，工作目錄沒有任何變更，則無需執行 git commit。
