// SPES Stage 0: Minimal PE32+ (Windows x86_64 .exe) Parser Prototype in ARM64 Assembly
// Build: clang 3.s -o spes_pe
// Usage: ./spes_pe <path-to-file.exe>

.section __TEXT,__text,regular,pure_instructions
.globl _main
.p2align 2

// ============================================================================
// _main(int argc, char **argv)
// ============================================================================
_main:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    stp     x19, x20, [sp, #-16]!
    stp     x21, x22, [sp, #-16]!
    stp     x23, x24, [sp, #-16]!
    stp     x25, x26, [sp, #-16]!
    stp     x27, x28, [sp, #-16]!

    // x19 = base, x20 = file_size, x21 = sec_ptr, x22 = num_sections
    // x23 = size_of_headers, x24 = import_rva
    mov     x19, #0
    mov     x20, #0

    cmp     w0, #2
    b.ge    L_args_ok
    adrp    x0, str_usage@PAGE
    add     x0, x0, str_usage@PAGEOFF
    ldr     x1, [x1]                // argv[0]
    bl      _printf_1
    mov     w0, #1
    b       L_exit_done

L_args_ok:
    ldr     x25, [x1, #8]           // x25 = argv[1] (file path)

    // fd = open(path, O_RDONLY=0)
    mov     x0, x25
    mov     w1, #0
    bl      _open
    cmp     w0, #0
    b.ge    L_open_ok
    adrp    x0, str_err_open@PAGE
    add     x0, x0, str_err_open@PAGEOFF
    mov     x1, x25
    bl      _printf_1
    mov     w0, #1
    b       L_exit_done

L_open_ok:
    mov     w26, w0                 // w26 = fd

    // file_size = lseek(fd, 0, SEEK_END=2)
    mov     w0, w26
    mov     x1, #0
    mov     w2, #2
    bl      _lseek
    cmp     x0, #64
    b.ge    L_size_ok
    mov     w0, w26
    bl      _close
    adrp    x0, str_err_size@PAGE
    add     x0, x0, str_err_size@PAGEOFF
    bl      _printf_0
    mov     w0, #1
    b       L_exit_done

L_size_ok:
    mov     x20, x0                 // x20 = file_size

    // base = mmap(NULL, file_size, PROT_READ=1, MAP_PRIVATE=2, fd, 0)
    mov     x0, #0
    mov     x1, x20
    mov     w2, #1
    mov     w3, #2
    mov     w4, w26
    mov     x5, #0
    bl      _mmap
    mov     x19, x0                 // x19 = base

    // close(fd) regardless of mmap result
    mov     w0, w26
    bl      _close

    cmn     x19, #1                 // MAP_FAILED == -1
    b.ne    L_mmap_ok
    mov     x19, #0
    adrp    x0, str_err_mmap@PAGE
    add     x0, x0, str_err_mmap@PAGEOFF
    bl      _printf_0
    mov     w0, #1
    b       L_exit_done

L_mmap_ok:
    adrp    x0, str_header@PAGE
    add     x0, x0, str_header@PAGEOFF
    mov     x1, x25
    mov     x2, x20
    bl      _printf_2

    // 1. Check DOS Header ("MZ" = 0x5A4D)
    ldrh    w8, [x19]
    mov     w9, #0x5a4d
    cmp     w8, w9
    b.eq    L_mz_ok
    adrp    x0, str_err_mz@PAGE
    add     x0, x0, str_err_mz@PAGEOFF
    bl      _printf_0
    mov     w0, #1
    b       L_cleanup

L_mz_ok:
    ldr     w8, [x19, #0x3c]        // e_lfanew
    add     x9, x8, #24
    cmp     x9, x20
    b.ls    L_pe_bounds_ok
    adrp    x0, str_err_pe@PAGE
    add     x0, x0, str_err_pe@PAGEOFF
    bl      _printf_0
    mov     w0, #1
    b       L_cleanup

L_pe_bounds_ok:
    add     x27, x19, x8            // x27 = NT headers pointer
    ldr     w9, [x27]               // Signature
    mov     w10, #0x4550            // "PE\0\0"
    cmp     w9, w10
    b.eq    L_pe_sig_ok
    adrp    x0, str_err_pe@PAGE
    add     x0, x0, str_err_pe@PAGEOFF
    bl      _printf_0
    mov     w0, #1
    b       L_cleanup

L_pe_sig_ok:
    // 2. COFF File Header (at NT + 4)
    add     x28, x27, #4            // x28 = COFF header
    ldrh    w1, [x28, #0]           // Machine
    ldrh    w22, [x28, #2]          // x22 = NumberOfSections
    ldrh    w26, [x28, #16]         // w26 = SizeOfOptionalHeader

    // Identify Machine label
    adrp    x2, str_mach_other@PAGE
    add     x2, x2, str_mach_other@PAGEOFF
    mov     w9, #0x8664
    cmp     w1, w9
    b.ne    L_chk_arm64
    adrp    x2, str_mach_x64@PAGE
    add     x2, x2, str_mach_x64@PAGEOFF
    b       L_print_mach
L_chk_arm64:
    mov     w9, #0xaa64
    cmp     w1, w9
    b.ne    L_chk_x86
    adrp    x2, str_mach_arm64@PAGE
    add     x2, x2, str_mach_arm64@PAGEOFF
    b       L_print_mach
L_chk_x86:
    mov     w9, #0x014c
    cmp     w1, w9
    b.ne    L_print_mach
    adrp    x2, str_mach_x86@PAGE
    add     x2, x2, str_mach_x86@PAGEOFF
L_print_mach:
    adrp    x0, str_machine@PAGE
    add     x0, x0, str_machine@PAGEOFF
    bl      _printf_2

    // Bounds check OptionalHeader + SectionTable
    add     x25, x27, #24           // x25 = OptionalHeader ptr
    add     x21, x25, x26           // x21 = SectionTable ptr
    sub     x8, x21, x19            // sec_table_off = x21 - base
    mov     x9, #40
    mul     x9, x22, x9
    add     x8, x8, x9
    cmp     x8, x20
    b.ls    L_sec_bounds_ok
    adrp    x0, str_err_sec@PAGE
    add     x0, x0, str_err_sec@PAGEOFF
    bl      _printf_0
    mov     w0, #1
    b       L_cleanup

L_sec_bounds_ok:
    // 3. Optional Header (PE32+ Magic == 0x020B)
    cmp     w26, #128
    b.hs    L_opt_size_ok
    adrp    x0, str_err_opt@PAGE
    add     x0, x0, str_err_opt@PAGEOFF
    bl      _printf_0
    mov     w0, #1
    b       L_cleanup

L_opt_size_ok:
    ldrh    w1, [x25, #0]           // Magic
    mov     w9, #0x020b
    cmp     w1, w9
    b.eq    L_is_pe32plus
    adrp    x0, str_err_magic@PAGE
    add     x0, x0, str_err_magic@PAGEOFF
    bl      _printf_1
    mov     w0, #1
    b       L_cleanup

L_is_pe32plus:
    adrp    x0, str_pe32plus@PAGE
    add     x0, x0, str_pe32plus@PAGEOFF
    bl      _printf_0

    ldr     w1, [x25, #16]          // AddressOfEntryPoint
    adrp    x0, str_entry@PAGE
    add     x0, x0, str_entry@PAGEOFF
    bl      _printf_1

    ldr     x1, [x25, #24]          // ImageBase (64-bit)
    adrp    x0, str_imgbase@PAGE
    add     x0, x0, str_imgbase@PAGEOFF
    bl      _printf_1

    ldr     w23, [x25, #60]         // x23 = SizeOfHeaders
    ldr     w8, [x25, #108]         // NumberOfRvaAndSizes
    mov     w24, #0
    cmp     w8, #2
    b.lo    L_no_import_dir
    ldr     w24, [x25, #120]        // x24 = DataDirectory[1].VirtualAddress (Import)
L_no_import_dir:

    // 4. Print Sections
    adrp    x0, str_sections_hdr@PAGE
    add     x0, x0, str_sections_hdr@PAGEOFF
    mov     x1, x22
    bl      _printf_1

    mov     x25, #0                 // section index i
L_sec_loop:
    cmp     x25, x22
    b.hs    L_sec_done
    mov     x9, #40
    mul     x9, x25, x9
    add     x26, x21, x9            // x26 = &sections[i]

    adrp    x0, str_section_row@PAGE
    add     x0, x0, str_section_row@PAGEOFF
    mov     x1, x25                 // index
    mov     x2, x26                 // 8-byte Name (printed with %.8s)
    ldr     w3, [x26, #12]          // VirtualAddress
    ldr     w4, [x26, #20]          // PointerToRawData
    ldr     w5, [x26, #16]          // SizeOfRawData
    bl      _printf_5

    add     x25, x25, #1
    b       L_sec_loop

L_sec_done:
    // 5. Parse Import Directory Table
    cbnz    w24, L_has_imports
    adrp    x0, str_imports_none@PAGE
    add     x0, x0, str_imports_none@PAGEOFF
    bl      _printf_0
    mov     w0, #0
    b       L_cleanup

L_has_imports:
    adrp    x0, str_imports_hdr@PAGE
    add     x0, x0, str_imports_hdr@PAGEOFF
    bl      _printf_0

    mov     w0, w24
    bl      _rva_to_off_ctx
    cmp     x0, #0
    b.lt    L_imp_invalid
    mov     x25, x0                 // x25 = current descriptor file offset

L_dll_loop:
    add     x8, x25, #20
    cmp     x8, x20
    b.hi    L_imp_done

    add     x26, x19, x25           // x26 = &IMAGE_IMPORT_DESCRIPTOR
    ldr     w8, [x26, #0]           // OriginalFirstThunk (ILT)
    ldr     w9, [x26, #12]          // Name RVA
    ldr     w10, [x26, #16]         // FirstThunk (IAT)
    orr     w11, w8, w9
    orr     w11, w11, w10
    cbz     w11, L_imp_done         // All-zero terminator

    // Resolve and print DLL Name
    mov     w27, w8                 // save ILT RVA
    mov     w28, w10                // save IAT RVA
    mov     w0, w9
    bl      _rva_to_off_ctx
    cmp     x0, #0
    b.lt    L_next_dll
    mov     x8, x0                  // save name_off
    bl      _cstr_in_bounds_ctx
    cbz     x0, L_next_dll

    adrp    x0, str_dll_name@PAGE
    add     x0, x0, str_dll_name@PAGEOFF
    add     x1, x19, x8
    bl      _printf_1

    // Pick ILT if non-zero, otherwise fall back to IAT
    mov     w0, w27
    cbnz    w0, L_use_ilt
    mov     w0, w28
L_use_ilt:
    cbz     w0, L_next_dll
    bl      _rva_to_off_ctx
    cmp     x0, #0
    b.lt    L_next_dll
    mov     x26, x0                 // x26 = current thunk file offset

L_thunk_loop:
    add     x8, x26, #8
    cmp     x8, x20
    b.hi    L_next_dll

    ldr     x27, [x19, x26]         // x27 = IMAGE_THUNK_DATA64
    cbz     x27, L_next_dll

    // Bit 63 == 1 => import by ordinal
    tbz     x27, #63, L_import_by_name
    adrp    x0, str_imp_ordinal@PAGE
    add     x0, x0, str_imp_ordinal@PAGEOFF
    and     x1, x27, #0xffff
    bl      _printf_1
    b       L_next_thunk

L_import_by_name:
    and     w0, w27, #0x7fffffff
    bl      _rva_to_off_ctx
    cmp     x0, #0
    b.lt    L_next_thunk
    add     x8, x0, #3              // need at least 2-byte Hint + 1 byte char
    cmp     x8, x20
    b.hi    L_next_thunk

    mov     x28, x0                 // x28 = Hint/Name offset
    add     x0, x28, #2
    bl      _cstr_in_bounds_ctx
    cbz     x0, L_next_thunk

    adrp    x0, str_imp_name@PAGE
    add     x0, x0, str_imp_name@PAGEOFF
    add     x1, x19, x28
    add     x1, x1, #2              // Name string
    ldrh    w2, [x19, x28]          // Hint
    bl      _printf_2

L_next_thunk:
    add     x26, x26, #8
    b       L_thunk_loop

L_next_dll:
    add     x25, x25, #20
    b       L_dll_loop

L_imp_invalid:
    adrp    x0, str_err_imp@PAGE
    add     x0, x0, str_err_imp@PAGEOFF
    bl      _printf_0
    mov     w0, #1
    b       L_cleanup

L_imp_done:
    mov     w0, #0

L_cleanup:
    mov     w25, w0                 // preserve exit status
    cbz     x19, L_ret_status
    mov     x0, x19
    mov     x1, x20
    bl      _munmap
L_ret_status:
    mov     w0, w25

L_exit_done:
    ldp     x27, x28, [sp], #16
    ldp     x25, x26, [sp], #16
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret

// ============================================================================
// _rva_to_off_ctx(w0 = rva) -> x0 = file_offset, or -1 if invalid
// Uses context registers: x20=file_size, x21=sec_ptr, x22=num_sections, x23=size_of_headers
// ============================================================================
.p2align 2
_rva_to_off_ctx:
    mov     w0, w0                  // zero-extend 32-bit RVA
    cmp     x0, x23
    b.hs    L_rva_scan_secs
    cmp     x0, x20
    b.hs    L_rva_fail
    ret

L_rva_scan_secs:
    mov     x9, #0                  // section idx
L_rva_loop:
    cmp     x9, x22
    b.hs    L_rva_fail
    mov     x10, #40
    mul     x10, x9, x10
    add     x10, x21, x10           // &sections[i]

    ldr     w11, [x10, #12]         // VirtualAddress
    ldr     w12, [x10, #8]          // VirtualSize
    ldr     w13, [x10, #16]         // SizeOfRawData
    ldr     w14, [x10, #20]         // PointerToRawData

    cmp     w12, w13
    csel    w15, w12, w13, hi       // span = max(VirtualSize, SizeOfRawData)
    add     x15, x11, x15           // end_va = va + span

    cmp     x0, x11
    b.lo    L_rva_next
    cmp     x0, x15
    b.hs    L_rva_next

    sub     x16, x0, x11            // delta = rva - va
    cmp     x16, x13
    b.hs    L_rva_fail              // outside raw data on disk
    add     x0, x14, x16            // file_offset = PointerToRawData + delta
    cmp     x0, x20
    b.hs    L_rva_fail
    ret

L_rva_next:
    add     x9, x9, #1
    b       L_rva_loop

L_rva_fail:
    mov     x0, #-1
    ret

// ============================================================================
// _cstr_in_bounds_ctx(x0 = file_offset) -> x0 = 1 if NUL-terminated within file_size, else 0
// Uses context registers: x19=base, x20=file_size
// ============================================================================
.p2align 2
_cstr_in_bounds_ctx:
    mov     x9, x0
    mov     x10, #0                 // max length guard (512 bytes)
L_cstr_loop:
    cmp     x9, x20
    b.hs    L_cstr_bad
    cmp     x10, #512
    b.hs    L_cstr_bad
    ldrb    w11, [x19, x9]
    cbz     w11, L_cstr_ok
    add     x9, x9, #1
    add     x10, x10, #1
    b       L_cstr_loop
L_cstr_ok:
    mov     x0, #1
    ret
L_cstr_bad:
    mov     x0, #0
    ret

// ============================================================================
// Apple ARM64 variadic printf wrappers (variadic args placed on stack)
// ============================================================================
.p2align 2
_printf_0:
    stp     x29, x30, [sp, #-16]!
    bl      _printf
    ldp     x29, x30, [sp], #16
    ret

.p2align 2
_printf_1:
    sub     sp, sp, #32
    stp     x29, x30, [sp, #16]
    str     x1, [sp, #0]
    bl      _printf
    ldp     x29, x30, [sp, #16]
    add     sp, sp, #32
    ret

.p2align 2
_printf_2:
    sub     sp, sp, #32
    stp     x29, x30, [sp, #16]
    str     x1, [sp, #0]
    str     x2, [sp, #8]
    bl      _printf
    ldp     x29, x30, [sp, #16]
    add     sp, sp, #32
    ret

.p2align 2
_printf_5:
    sub     sp, sp, #64
    stp     x29, x30, [sp, #48]
    str     x1, [sp, #0]
    str     x2, [sp, #8]
    str     x3, [sp, #16]
    str     x4, [sp, #24]
    str     x5, [sp, #32]
    bl      _printf
    ldp     x29, x30, [sp, #48]
    add     sp, sp, #64
    ret

// ============================================================================
// String Literals
// ============================================================================
.section __TEXT,__cstring,cstring_literals
str_usage:          .asciz "Usage: %s <file.exe>\n"
str_err_open:       .asciz "Error: cannot open '%s'\n"
str_err_size:       .asciz "Error: file too small or lseek failed\n"
str_err_mmap:       .asciz "Error: mmap failed\n"
str_err_mz:         .asciz "Error: invalid DOS signature (expected MZ)\n"
str_err_pe:         .asciz "Error: invalid PE signature\n"
str_err_sec:        .asciz "Error: section table out of bounds\n"
str_err_opt:        .asciz "Error: optional header too small\n"
str_err_magic:      .asciz "Error: unsupported optional magic 0x%04x (expected PE32+ 0x020b)\n"
str_err_imp:        .asciz "Error: invalid import directory RVA\n"

str_header:         .asciz "[SPES PE Parser] File: %s (%llu bytes)\n"
str_machine:        .asciz "Machine : 0x%04x (%s)\n"
str_mach_x64:       .asciz "x86_64 / AMD64"
str_mach_arm64:     .asciz "ARM64"
str_mach_x86:       .asciz "x86 (32-bit)"
str_mach_other:     .asciz "Other"
str_pe32plus:       .asciz "Format  : PE32+ (64-bit)\n"
str_entry:          .asciz "EntryRVA: 0x%08x\n"
str_imgbase:        .asciz "ImgBase : 0x%016llx\n"
str_sections_hdr:   .asciz "Sections (%llu):\n"
str_section_row:    .asciz "  [%llu] %-8.8s VA=0x%08x RawPtr=0x%08x RawSize=0x%08x\n"
str_imports_hdr:    .asciz "Imports:\n"
str_imports_none:   .asciz "Imports : (none)\n"
str_dll_name:       .asciz "  DLL: %s\n"
str_imp_name:       .asciz "    - %s (hint=%u)\n"
str_imp_ordinal:    .asciz "    - [Ordinal] #%llu\n"
