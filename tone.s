.global _main
.align 4

.data
    // 呼叫 macOS 內建的 afplay，讀取 raw PCM 格式 (44100Hz, 16-bit signed, 單聲道)
    cmd:  .asciz "afplay -f LEI16 -r 44100 -c 1 -"
    mode: .asciz "w"

.text
_main:
    // 保存堆疊與返回位址
    stp x29, x30, [sp, #-16]!
    mov x29, sp

    // 1. 呼叫 _popen 開啟音訊管線
    adrp x0, cmd@PAGE
    add x0, x0, cmd@PAGEOFF
    adrp x1, mode@PAGE
    add x1, x1, mode@PAGEOFF
    bl _popen
    mov x19, x0             // x19 保存 FILE* 指標

    // 在堆疊分配 2 bytes 空間存放單一音訊取樣 (16-bit)
    sub sp, sp, #16

    // 2. 設定頻率與時間參數
    // 取樣率 44100Hz，目標頻率 440Hz：
    // 一個完整週期 = 44100 / 440 ≈ 100 個取樣點
    // 半週期 (高電位與低電位各佔) = 50 個取樣點
    mov w20, #0             // w20 = 總取樣計數器
    mov w21, #44100         // 總取樣數 44100 (播放 1 秒)
    mov w22, #50            // 半週期取樣數 (決定頻率！改小變高音，改大變低音)
    mov w23, #0             // 週期內計數器
    mov w24, #8000          // 振幅大小 (音量，最大 32767)

loop:
    cmp w20, w21            // 檢查是否播滿 1 秒
    b.ge done

    // 判斷目前在前半週期(正波)還是後半週期(負波)
    cmp w23, w22
    b.lt positive
    neg w25, w24            // 後半週期：負振幅 (-8000)
    b write_sample

positive:
    mov w25, w24            // 前半週期：正振幅 (+8000)

write_sample:
    strh w25, [sp]          // 將 16-bit 波形數值寫入記憶體

    // 呼叫 _fwrite(ptr, size=2, count=1, stream) 送出震動資料
    mov x0, sp
    mov x1, #2
    mov x2, #1
    mov x3, x19
    bl _fwrite

    // 更新計數器
    add w20, w20, #1
    add w23, w23, #1
    mov w26, #100           // 完整週期 = 100
    cmp w23, w26
    b.lt loop
    mov w23, #0             // 滿一個週期歸零
    b loop

done:
    add sp, sp, #16         // 釋放堆疊空間

    // 3. 關閉管線並結束
    mov x0, x19
    bl _pclose

    mov w0, #0
    ldp x29, x30, [sp], #16
    ret
