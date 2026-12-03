#!/usr/bin/env bash
# 本機終端機 Metal 測試監看腳本（在不受沙盒限制的系統終端機執行）
# 用法：
#   cd /Volumes/512/SPES && bash tools/watch_metal_test.sh       # 預設跑 Phase H1 (Q4)
#   cd /Volumes/512/SPES && bash tools/watch_metal_test.sh moe   # 啟動即跑 Phase H2 (MoE)
# 每當 build/.metal_trigger 更新時（內容以 moe 開頭跑 H2，否則跑 H1），
# 自動重建 dylib、執行數值等價測試與多組 SPES_GPU_PCT 測速，並寫入 build/metal_test.log。

set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR" || exit 1

TRIGGER_FILE="build/.metal_trigger"
LOG_FILE="build/metal_test.log"
STATUS_FILE="build/.metal_status"

mkdir -p build

run_once() {
    local mode="${1:-q4}"
    local ts
    ts="$(date '+%Y-%m-%d %H:%M:%S')"
    echo "running $ts ($mode)" > "$STATUS_FILE"
    {
        echo "============================================================"
        echo "[SPES Metal Watcher] Run started at: $ts (mode=$mode)"
        echo "============================================================"
        if [[ "$mode" == moe* ]]; then
            echo "--- 1. Build libspes_hetero_moe.dylib ---"
            make build/libspes_hetero_moe.dylib build/libspes_moe.dylib
            local build_rc=$?
            if [ $build_rc -ne 0 ]; then
                echo "[ERROR] Build failed with exit code $build_rc"
                echo "failed_build $ts" > "$STATUS_FILE"
                return $build_rc
            fi

            echo ""
            echo "--- 2. Unit test (tests/test_hetero_moe.py) ---"
            python3 -m unittest -v tests/test_hetero_moe.py
            local test_rc=$?

            echo ""
            echo "--- 3. Metal GPU + CPU MoE Benchmark (tools/bench_hetero_moe.py) ---"
            python3 tools/bench_hetero_moe.py
            local bench_rc=$?
        else
            echo "--- 1. Build libspes_hetero_q4.dylib ---"
            make build/libspes_hetero_q4.dylib build/libspes_q4.dylib
            local build_rc=$?
            if [ $build_rc -ne 0 ]; then
                echo "[ERROR] Build failed with exit code $build_rc"
                echo "failed_build $ts" > "$STATUS_FILE"
                return $build_rc
            fi

            echo ""
            echo "--- 2. Unit test (tests/test_hetero_q4.py) ---"
            python3 -m unittest -v tests/test_hetero_q4.py
            local test_rc=$?

            echo ""
            echo "--- 3. Metal GPU + CPU Benchmark (tools/bench_hetero_q4.py --include-8b) ---"
            python3 tools/bench_hetero_q4.py --include-8b
            local bench_rc=$?
        fi

        echo ""
        echo "[SPES Metal Watcher] Finished at: $(date '+%Y-%m-%d %H:%M:%S') (test_rc=$test_rc, bench_rc=$bench_rc)"
        if [ $test_rc -eq 0 ] && [ $bench_rc -eq 0 ]; then
            echo "done_ok $(date '+%Y-%m-%d %H:%M:%S')" > "$STATUS_FILE"
        else
            echo "done_err $(date '+%Y-%m-%d %H:%M:%S') test=$test_rc bench=$bench_rc" > "$STATUS_FILE"
        fi
    } 2>&1 | tee "$LOG_FILE"
}

echo "[SPES Metal Watcher] Started in $ROOT_DIR"
echo "[SPES Metal Watcher] Log output -> $ROOT_DIR/$LOG_FILE"
echo "[SPES Metal Watcher] Press Ctrl+C to stop."

INIT_MODE="${1:-q4}"
run_once "$INIT_MODE"

LAST_SIG=""
if [ -f "$TRIGGER_FILE" ]; then
    LAST_SIG="$(cat "$TRIGGER_FILE" 2>/dev/null || true)"
fi

while true; do
    if [ -f "$TRIGGER_FILE" ]; then
        CUR_SIG="$(cat "$TRIGGER_FILE" 2>/dev/null || true)"
        if [ "$CUR_SIG" != "$LAST_SIG" ]; then
            LAST_SIG="$CUR_SIG"
            echo ""
            echo "[SPES Metal Watcher] Trigger detected ($CUR_SIG), running suite..."
            run_once "$CUR_SIG"
        fi
    fi
    sleep 1
done
