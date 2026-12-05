; ============================================================================
; test_hello_sm120.asm -- Phase 0 Blackwell (RTX 5090 / sm_120) bring-up test
;
; Same contract as test_hello.asm (256 threads write out[tid] = 3*tid + 0x1000,
; QMD release semaphore, DMA readback), but launched the Blackwell way:
;   - compute class BLACKWELL_COMPUTE_B (0xCEC0), detected by gpu_init
;   - QMD v05_00 (384 B, program addr >> 4, cbuf addr >> 6, SASS_VERSION 0xA4)
;   - cbuf0 driver window: 224 dwords, mem windows at dw188..191, dw223=0xfffdc0
; Kernel bytes + QMD template come from gen_sm120_hello.py (ptxas oracle).
; ============================================================================
bits 64
default rel

%include "nvrm_consts.inc"
%include "sm120_hello.inc"

extern g_gpu
extern gpu_init
extern gpu_alloc
extern gpu_submit_compute
extern gpu_wait_u64
extern gpu_dma_copy
extern sys_write_str
extern sys_print_u64
extern sys_print_hex64

%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16

%define CB0_OFF     0x400           ; cbuf0 inside ctrl page (256-aligned)
%define PB_OFF      0x1000
%define SEM_OFF     0x2000
%define RB_OFF      0x3000

; patch_dw base, field, value-reg(64-bit), shift: dword |= (value >> shift) & mask
%macro PATCH_OR 4
    mov     rax, %3
    shr     rax, %4
    and     rax, Q5_%2_MASK
    or      [%1 + Q5_%2_DW*4], eax
%endmacro

section .rodata
msg_banner:  db "=== llm.asm Phase 0: SM120 (Blackwell) bring-up, 0 libcuda ===", 10, 0
msg_class:   db "[OK] gpu_init online, compute class=", 0
msg_notbw:   db "[FAIL] compute class is not BLACKWELL_COMPUTE_B (0xCEC0)", 10, 0
msg_initfl:  db "[FAIL] gpu_init failed with step=", 0
msg_rmstat:  db " rmStatus=", 0
msg_nl:      db 10, 0
msg_launch:  db "[..] Launching sm_120 kernel (256 threads) via QMD v05_00...", 10, 0
msg_done:    db "[OK] QMD v05 release semaphore signaled", 10, 0
msg_dmaok:   db "[OK] DMA copy VRAM->sysmem done", 10, 0
msg_pass:    db "[PASS] 256/256 threads correct on SM120. out[0]=", 0
msg_out255:  db " out[255]=", 0
msg_fail:    db "[FAIL] Mismatch at tid=", 0
msg_got:     db " got=", 0
msg_exp:     db " exp=", 0

section .text
global _start
_start:
    lea     rdi, [rel msg_banner]
    call    sys_write_str

    xor     edi, edi
    call    gpu_init
    test    rax, rax
    jns     .init_ok
    neg     rax
    push    rax
    lea     rdi, [rel msg_initfl]
    call    sys_write_str
    pop     rdi
    call    sys_print_u64
    lea     rdi, [rel msg_rmstat]
    call    sys_write_str
    lea     rax, [rel g_gpu]
    mov     edi, [rax + 84]             ; GPU_LAST_ERR
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    mov     edi, 1
    mov     eax, SYS_exit_group
    syscall

.init_ok:
    lea     rdi, [rel msg_class]
    call    sys_write_str
    lea     rax, [rel g_gpu]
    mov     edi, [rax + GPU_COMPUTE_CLASS]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    lea     rax, [rel g_gpu]
    cmp     dword [rax + GPU_COMPUTE_CLASS], BLACKWELL_COMPUTE_B
    je      .is_bw
    lea     rdi, [rel msg_notbw]
    call    sys_write_str
    mov     edi, 3
    mov     eax, SYS_exit_group
    syscall

.is_bw:
    ; Program buffer (VRAM, CPU write-combined) -- 64 KiB leaves >4 KiB of
    ; zero padding past the kernel for instruction prefetch.
    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC)
    call    gpu_alloc
    mov     r12, rax                    ; r12 = prog_va
    mov     rdi, r12
    lea     rsi, [rel sm120_hello_kernel]
    mov     rcx, SM120_HELLO_SIZE
    rep     movsb
    sfence

    ; Control page (sysmem, low VA, CPU coherent): QMD, cbuf0, pushbuf, sem, readback
    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    mov     r13, rax
    mov     rdi, r13
    xor     eax, eax
    mov     rcx, 0x4000
    rep     stosb

    ; Output buffer in pure VRAM
    mov     rdi, 0x10000
    xor     esi, esi
    call    gpu_alloc
    mov     r14, rax

    ; --- QMD v05: copy static template, patch addresses ---
    mov     rdi, r13
    lea     rsi, [rel q5_hello_template]
    mov     rcx, 384
    rep     movsb

    mov     rax, r12
    shr     rax, 4
    mov     [r13 + Q5_PROGRAM_ADDRESS_LOWER_SHIFTED4_DW*4], eax
    PATCH_OR r13, PROGRAM_ADDRESS_UPPER_SHIFTED4, r12, 36
    mov     rax, r12
    shr     rax, 8
    mov     [r13 + Q5_PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED_DW*4], eax
    PATCH_OR r13, PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED, r12, 40

    lea     r15, [r13 + CB0_OFF]
    mov     rax, r15
    shr     rax, 6
    mov     [r13 + Q5_CONSTANT_BUFFER_ADDR_LOWER_SHIFTED6_0_DW*4], eax
    PATCH_OR r13, CONSTANT_BUFFER_ADDR_UPPER_SHIFTED6_0, r15, 38

    lea     rdx, [r13 + SEM_OFF]
    mov     [r13 + Q5_RELEASE_SEMAPHORE0_ADDR_LOWER_DW*4], edx
    PATCH_OR r13, RELEASE_SEMAPHORE0_ADDR_UPPER, rdx, 32
    mov     dword [r13 + Q5_RELEASE_SEMAPHORE0_PAYLOAD_LOWER_DW*4], 0x12345678
    mov     dword [r13 + Q5_RELEASE_SEMAPHORE0_PAYLOAD_UPPER_DW*4], 0xcafebabe

    ; --- cbuf0: Blackwell driver window + kernel params ---
    mov     rax, GPU_SHARED_MEM_WINDOW
    mov     [r15 + 188*4], rax
    mov     rax, GPU_LOCAL_MEM_WINDOW
    mov     [r15 + 190*4], rax
    mov     dword [r15 + 223*4], 0xfffdc0
    mov     [r15 + SM120_PARAM_OFF], r14            ; out (u64)
    mov     dword [r15 + SM120_PARAM_OFF + 8], 0x1000 ; k (u32)
    mfence

    ; --- pushbuffer: invalidate caches, SEND_PCAS_A(qmd>>8), schedule ---
    lea     r8, [r13 + PB_OFF]
    mov     dword [r8 + 0*4], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [r8 + 1*4], NVC7C0_INV_ALL_CACHES_VAL
    mov     dword [r8 + 2*4], NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    mov     rax, r13
    shr     rax, 8
    mov     [r8 + 3*4], eax
    mov     dword [r8 + 4*4], NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    mov     dword [r8 + 5*4], NVC7C0_PCAS_PREFETCH_SCHEDULE

    lea     rdi, [rel msg_launch]
    call    sys_write_str
    lea     rdi, [r13 + PB_OFF]
    mov     esi, 6
    call    gpu_submit_compute

    lea     rdi, [r13 + SEM_OFF]
    mov     rsi, 0xcafebabe12345678
    call    gpu_wait_u64
    lea     rdi, [rel msg_done]
    call    sys_write_str

    lea     rdi, [r13 + RB_OFF]
    mov     rsi, r14
    mov     rdx, 1024
    call    gpu_dma_copy
    lea     rdi, [rel msg_dmaok]
    call    sys_write_str

    lea     r8, [r13 + RB_OFF]
    xor     ecx, ecx
.verify_lp:
    cmp     ecx, 256
    jae     .all_pass
    mov     eax, [r8 + rcx*4]
    lea     edx, [rcx + rcx*2 + 0x1000]
    cmp     eax, edx
    jne     .mismatch
    inc     ecx
    jmp     .verify_lp

.mismatch:
    push    rdx
    push    rax
    push    rcx
    lea     rdi, [rel msg_fail]
    call    sys_write_str
    pop     rdi
    call    sys_print_u64
    lea     rdi, [rel msg_got]
    call    sys_write_str
    pop     rdi
    call    sys_print_hex64
    lea     rdi, [rel msg_exp]
    call    sys_write_str
    pop     rdi
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    mov     edi, 2
    mov     eax, SYS_exit_group
    syscall

.all_pass:
    lea     rdi, [rel msg_pass]
    call    sys_write_str
    mov     edi, [r8]
    call    sys_print_hex64
    lea     rdi, [rel msg_out255]
    call    sys_write_str
    mov     edi, [r8 + 255*4]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall
