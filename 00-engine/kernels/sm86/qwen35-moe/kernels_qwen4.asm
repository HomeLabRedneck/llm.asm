; ============================================================================
; kernels_qwen4.asm - Ampere SM86 (GA102) Hand-Assembled SASS Kernels for
;                     Qwen4-35B-A3B (qwen4exp):
;                       - 4-stream Hyper-Connections (HC)
;                       - PLE / Engram N-gram GPU block (layer 1)
;                       - Turbo 4-warp/CTA IQ4_XS MoE Gate+Up+SwiGLU
;                       - MTP eh_proj stream combine helper
; ============================================================================

; Helper: write 16-entry float kvalues_iq4nl LUT into SMEM[0..63]
; Clobbers R10, P0; uses tid in R0. Uses predicated STS (ZERO warp divergence on SM86 ITS!).
%macro EMIT_INIT_IQ4NL_SMEM 0
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_MOV_I             R10, 0xc2fe0000, CTRL_ALU(6)    ; -127.0f
    S_STS               RZ,  0, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc2d00000, CTRL_WAIT(32, 6) ; -104.0f
    S_STS               RZ,  4, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc2a60000, CTRL_WAIT(32, 6) ; -83.0f
    S_STS               RZ,  8, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc2820000, CTRL_WAIT(32, 6) ; -65.0f
    S_STS               RZ, 12, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc2440000, CTRL_WAIT(32, 6) ; -49.0f
    S_STS               RZ, 16, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc20c0000, CTRL_WAIT(32, 6) ; -35.0f
    S_STS               RZ, 20, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc1b00000, CTRL_WAIT(32, 6) ; -22.0f
    S_STS               RZ, 24, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0xc1200000, CTRL_WAIT(32, 6) ; -10.0f
    S_STS               RZ, 28, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x3f800000, CTRL_WAIT(32, 6) ; +1.0f
    S_STS               RZ, 32, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x41500000, CTRL_WAIT(32, 6) ; +13.0f
    S_STS               RZ, 36, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x41c80000, CTRL_WAIT(32, 6) ; +25.0f
    S_STS               RZ, 40, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x42180000, CTRL_WAIT(32, 6) ; +38.0f
    S_STS               RZ, 44, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x42540000, CTRL_WAIT(32, 6) ; +53.0f
    S_STS               RZ, 48, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x428a0000, CTRL_WAIT(32, 6) ; +69.0f
    S_STS               RZ, 52, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x42b20000, CTRL_WAIT(32, 6) ; +89.0f
    S_STS               RZ, 56, R10, CTRL_RD(5, 2), PRED_P0
    S_MOV_I             R10, 0x42e20000, CTRL_WAIT(32, 6) ; +113.0f
    S_STS               RZ, 60, R10, CTRL_RD(5, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)
%endmacro

; ============================================================================
; 1. k_hc_broadcast
;    Broadcast [batch, dim] -> [batch, 4, dim] (4 identical residual streams)
;    grid = ((dim + 255) / 256, batch, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 src_va
;    c0[0x168] u64 dst_va
;    c0[0x170] u32 dim
; ============================================================================
KERNEL k_hc_broadcast
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; src_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; dst_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(4)         ; dim

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6) ; d = cta_x*256 + tid
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; src_ptr = src_va + (b * dim + d) * 4
    S_IMAD_R            R13, R2, R10, R12, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(6)
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)

    ; dst_ptr = dst_va + (b * 4 * dim + d) * 4
    S_SHL_I             R14, R2, 2, CTRL_ALU(6)         ; b * 4
    S_IMAD_R            R14, R14, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(6)
    S_SHL_I             R15, R10, 2, CTRL_ALU(6)        ; stride = dim * 4

    S_STG_E             R6, 0, R16, CTRL_WR_RD_WAIT(7, 5, 1, 2)
    S_IMAD_WIDE_U32_I   R6, R15, 1, R6, CTRL_WAIT(32, 6)
    S_STG_E             R6, 0, R16, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R6, R15, 1, R6, CTRL_WAIT(32, 6)
    S_STG_E             R6, 0, R16, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R6, R15, 1, R6, CTRL_WAIT(32, 6)
    S_STG_E             R6, 0, R16, CTRL_ALU(6)
    FINISH

; ============================================================================
; 2. k_hc_norm4
;    Per-stream RMSNorm over [batch, 4, dim] with weight [4, dim] -> [batch, 4, dim]
;    grid = (4, batch, 1), block = 256, regs = 48, shmem = 0x400
;    c0[0x160] u64 x_va
;    c0[0x168] u64 w_va
;    c0[0x170] u64 y_va
;    c0[0x178] u32 dim            (multiple of 4; 1-pass fast path for dim==2048)
;    c0[0x17c] f32 eps
;    c0[0x180] f32 inv_dim        (1.0 / dim)
; ============================================================================
KERNEL k_hc_norm4
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; c (0..3)
    S_S2R               R38, SR_CTAID_Y, CTRL_WR(2, 1)  ; b (0..batch-1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; y_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; dim
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)         ; eps
    S_MOV_C0            R12, 0x180, CTRL_ALU(4)         ; inv_dim

    ; stream_idx = b * 4 + c
    S_IMAD_I            R39, R38, 4, R1, CTRL_WAIT(6, 6)
    S_IMAD_R            R14, R39, R10, RZ, CTRL_ALU(6)  ; stream_idx * dim
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)     ; x_base
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)     ; y_base
    S_IMAD_R            R14, R1, R10, RZ, CTRL_ALU(6)   ; c * dim
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(4)     ; w_base

    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_WAIT(1, 1) ; lane
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)          ; warp (0..7)
    S_SHL_I             R15, R0, 2, CTRL_ALU(1)         ; tid * 4
    S_MOV_I             R13, F32_ZERO, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_EQ, P3, R10, 2048, CTRL_YLD(13)
    S_BRA               .hcn_fast2048, PRED_P3, CTRL_ALU(5)
    S_BRA               .hcn_gen_ss,   PRED_PT, CTRL_ALU(5)

.hcn_fast2048:
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R15, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R15, 4, R8, CTRL_ALU(6)
    S_LDG_E_128         R16, R32, 0,    CTRL_WR(1, 1)
    S_LDG_E_128         R20, R32, 4096, CTRL_WR(2, 1)
    S_LDG_E_128         R24, R34, 0,    CTRL_WR(3, 1)
    S_LDG_E_128         R28, R34, 4096, CTRL_WR(4, 2)

    S_FMUL_R            R13, R16, R16, CTRL_WAIT(2, 1)
    S_FMUL_R            R14, R17, R17, CTRL_ALU(4)
    S_FFMA_R            R13, R18, R18, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R19, R19, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R20, R20, R13, CTRL_WAIT(4, 1)
    S_FFMA_R            R14, R21, R21, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R22, R22, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R23, R23, R14, CTRL_ALU(4)
    S_FADD_R            R13, R13, R14, CTRL_ALU(6)
    S_BRA               .hcn_reduce, PRED_PT, CTRL_ALU(5)

.hcn_gen_ss:
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_BRA               .hcn_reduce, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_ALU(6)
    S_LDG_E_128         R16, R32, 0, CTRL_WR(1, 2)
    S_IADD3_I           R15, R15, 1024, RZ, CTRL_ALU(1)
    S_FFMA_R            R13, R16, R16, R13, CTRL_WAIT(2, 4)
    S_FFMA_R            R13, R17, R17, R13, CTRL_ALU(4)
    S_FFMA_R            R13, R18, R18, R13, CTRL_ALU(4)
    S_FFMA_R            R13, R19, R19, R13, CTRL_ALU(4)
    S_BRA               .hcn_gen_ss, PRED_PT, CTRL_ALU(5)

.hcn_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R14, R13, _d, CTRL_WR(0, 4)
        S_FADD_R        R13, R13, R14, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_SHL_I             R14, R3, 2, CTRL_ALU(6)
    S_STS               R14, 0, R13, CTRL_ALU(4), PRED_P0
    S_BAR_SYNC          CTRL_ALU(6)

    S_LDS_128           R32, RZ, 0, CTRL_WR(0, 4)
    S_FADD_R            R13, R32, R33, CTRL_WAIT(1, 1)
    S_FADD_R            R14, R34, R35, CTRL_ALU(4)
    S_LDS_128           R32, RZ, 16, CTRL_WR(0, 1)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)
    S_FADD_R            R14, R32, R33, CTRL_WAIT(1, 1)
    S_FADD_R            R15, R34, R35, CTRL_ALU(4)
    S_FADD_R            R14, R14, R15, CTRL_ALU(4)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R13, R12, R11, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R13, R13, CTRL_WR(0, 4)

    S_BRA               .hcn_wr2048, PRED_P3, CTRL_ALU(5)
    S_BRA               .hcn_gen_wr, PRED_PT, CTRL_ALU(5)

.hcn_wr2048:
    S_FMUL_R            R16, R16, R13, CTRL_WAIT(25, 1)
    S_FMUL_R            R17, R17, R13, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R13, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R13, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R13, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R13, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R13, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R13, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R24, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R28, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R29, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R30, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R31, CTRL_ALU(4)
    S_STG_E_128         R36, 0,    R16, CTRL_ALU(1)
    S_STG_E_128         R36, 4096, R20, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.hcn_gen_wr:
    S_SHL_I             R15, R0, 2, CTRL_WAIT(1, 6)
.hcn_gen_lp:
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_BRA               .hcn_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R15, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R15, 4, R8, CTRL_ALU(6)
    S_LDG_E_128         R16, R32, 0, CTRL_WR(1, 1)
    S_LDG_E_128         R24, R34, 0, CTRL_WR(2, 2)
    S_IADD3_I           R15, R15, 1024, RZ, CTRL_ALU(2)
    S_FMUL_R            R16, R16, R13, CTRL_WAIT(6, 1)
    S_FMUL_R            R17, R17, R13, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R13, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R13, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R24, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(4)
    S_STG_E_128         R36, 0, R16, CTRL_ALU(6)
    S_BRA               .hcn_gen_lp, PRED_PT, CTRL_ALU(5)
.hcn_done:
    FINISH

; ============================================================================
; 3. k_hc_down_silu
;    In-place: lo[i] = silu(lo[i] * inv_hc)
;    grid = ((count + 255) / 256, 1, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 lo_va
;    c0[0x168] u32 count
;    c0[0x16c] f32 inv_hc         (0.25f = 1/4)
; ============================================================================
KERNEL k_hc_down_silu
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x168, CTRL_ALU(1)         ; count
    S_MOV_C0            R11, 0x16c, CTRL_ALU(4)         ; inv_hc

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(6)
    S_LDG_E             R14, R4, 0, CTRL_WR(0, 4)
    S_FMUL_R            R14, R14, R11, CTRL_WAIT(1, 6)  ; v = lo * inv_hc
    S_FMUL_I            R15, R14, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R15, R15, CTRL_WR(0, 4)
    S_FADD_I            R15, R15, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R15, R15, CTRL_WR(0, 4)
    S_FMUL_R            R14, R14, R15, CTRL_WAIT(1, 6)
    S_STG_E             R4, 0, R14, CTRL_ALU(6)
    FINISH

; ============================================================================
; 4. k_hc_gate_mean
;    mixed[b, d] = 0.25 * sum_{c=0..3} (xn[b, c, d] * sigmoid(gr[b, c, d]))
;    grid = ((dim + 255) / 256, batch, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 xn_va
;    c0[0x168] u64 gr_va
;    c0[0x170] u64 out_va
;    c0[0x178] u32 dim
; ============================================================================
KERNEL k_hc_gate_mean
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; xn_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; gr_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; out_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)         ; dim

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6) ; d
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHL_I             R13, R2, 2, CTRL_WAIT(4, 6)     ; b * 4
    S_IMAD_R            R13, R13, R10, R12, CTRL_ALU(6) ; b*4*dim + d
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(1)     ; xn_ptr
    S_IMAD_WIDE_U32_I   R6, R13, 4, R6, CTRL_ALU(1)     ; gr_ptr
    S_IMAD_R            R14, R2, R10, R12, CTRL_ALU(6)  ; b*dim + d
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)     ; out_ptr
    S_SHL_I             R15, R10, 2, CTRL_ALU(4)        ; stride = dim * 4

    S_MOV_I             R20, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(4)             ; c = 0
.hcgm_lp:
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)       ; xn[c]
    S_LDG_E             R17, R6, 0, CTRL_WR(1, 4)       ; gr[c]
    S_FMUL_I            R18, R17, F32_NEG_LOG2E, CTRL_WAIT(2, 6)
    S_MUFU              MUFU_EX2, R18, R18, CTRL_WR(1, 4)
    S_FADD_I            R18, R18, F32_ONE, CTRL_WAIT(2, 6)
    S_MUFU              MUFU_RCP, R18, R18, CTRL_WR(1, 4)
    S_FFMA_R            R20, R16, R18, R20, CTRL_WAIT(3, 6)
    S_IMAD_WIDE_U32_I   R4, R15, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R15, 1, R6, CTRL_ALU(1)
    S_IADD3_I           R21, R21, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R21, 4, CTRL_YLD(13)
    S_BRA               .hcgm_lp, PRED_P0, CTRL_ALU(5)

    S_FMUL_I            R20, R20, 0x3e800000, CTRL_ALU(6) ; * 0.25f
    S_STG_E             R8, 0, R20, CTRL_ALU(6)
    FINISH

; ============================================================================
; 5. k_hc_write
;    R[b, c, d] += blk_out[b, d] * (2.0 * sigmoid(inject[b, c] * 0.25))
;    grid = ((dim + 255) / 256, batch, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 R_va           (in-place [batch, 4*dim])
;    c0[0x168] u64 bo_va          ([batch, dim])
;    c0[0x170] u64 inj_va         ([batch, 4])
;    c0[0x178] u32 dim
; ============================================================================
KERNEL k_hc_write
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; R_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; bo_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; inj_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)         ; dim

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6) ; d
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_R            R13, R2, R10, R12, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R6, R13, 4, R6, CTRL_ALU(1)     ; bo_ptr
    S_IMAD_WIDE_U32_I   R8, R2, 16, R8, CTRL_ALU(1)     ; inj_ptr[b]
    S_SHL_I             R14, R2, 2, CTRL_ALU(6)         ; b * 4
    S_IMAD_R            R14, R14, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R14, 4, R4, CTRL_ALU(1)     ; R_ptr[b,0,d]
    S_SHL_I             R15, R10, 2, CTRL_ALU(4)        ; stride = dim * 4

    S_LDG_E             R24, R6, 0, CTRL_WR(0, 1)       ; bo (bar 0)
    S_LDG_E_128         R16, R8, 0, CTRL_WR(1, 4)       ; inj[0..3] (bar 1)

    ; w[c] = 2.0 * sigmoid(inj[c] * 0.25) for c=0..3
    %assign _c 0
    %rep 4
        %if _c == 0
            S_FMUL_I    R20, (R16+_c), 0xbe800000, CTRL_WAIT(2, 6) ; -0.25 * inj -> wait bar 1
        %else
            S_FMUL_I    R20, (R16+_c), 0xbe800000, CTRL_ALU(6)
        %endif
        S_FMUL_I        R20, R20, F32_LOG2E, CTRL_ALU(6)
        S_MUFU          MUFU_EX2, R20, R20, CTRL_WR(2, 4)
        S_FADD_I        R20, R20, F32_ONE, CTRL_WAIT(4, 6)
        S_MUFU          MUFU_RCP, R20, R20, CTRL_WR(2, 4)
        S_FMUL_I        R20, R20, 0x40000000, CTRL_WAIT(4, 6) ; 2.0 * sigmoid
        S_LDG_E         R25, R4, 0, CTRL_WR(3, 4)
        %if _c == 0
            S_FMUL_R    R21, R24, R20, CTRL_WAIT(1, 6)  ; wait bar 0 (bo)
        %else
            S_FMUL_R    R21, R24, R20, CTRL_ALU(6)
        %endif
        S_FADD_R        R25, R25, R21, CTRL_WAIT(8, 6)  ; wait bar 3 (R)
        S_STG_E         R4, 0, R25, CTRL_RD(5, 2)
        %if _c < 3
            S_IMAD_WIDE_U32_I R4, R15, 1, R4, CTRL_WAIT(32, 6)
        %endif
        %assign _c _c+1
    %endrep
    FINISH

; ============================================================================
; 6. k_ple_gate_bcast
;    For each (b, c):
;      s = dot(key[b,c], qry[b,c]) * inv_sqrt_dim
;      g = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))
;      gated[b, c, d] = val[b, d] * g
;    grid = (4, batch, 1), block = 256, regs = 48, shmem = 0x400
;    c0[0x160] u64 key_va         ([batch, 4*dim])
;    c0[0x168] u64 qry_va         ([batch, 4*dim])
;    c0[0x170] u64 val_va         ([batch, dim])
;    c0[0x178] u64 gated_va       ([batch, 4*dim])
;    c0[0x180] u32 dim            (multiple of 4; 2048 for Qwen4-35B-A3B)
;    c0[0x184] f32 inv_sqrt_dim   (1 / sqrt(dim))
; ============================================================================
KERNEL k_ple_gate_bcast
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; c (0..3)
    S_S2R               R38, SR_CTAID_Y, CTRL_WR(2, 1)  ; b (0..batch-1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; key_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; qry_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; val_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R24, 0x178, CTRL_ALU(1)         ; gated_va
    S_MOV_C0            R25, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)         ; dim
    S_MOV_C0            R11, 0x184, CTRL_ALU(4)         ; inv_sqrt_dim

    ; stream_idx = b * 4 + c
    S_IMAD_I            R39, R38, 4, R1, CTRL_WAIT(6, 6)
    S_IMAD_R            R14, R39, R10, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R14, 4, R4,  CTRL_ALU(1)   ; key_base
    S_IMAD_WIDE_U32_I   R6,  R14, 4, R6,  CTRL_ALU(1)   ; qry_base
    S_IMAD_WIDE_U32_I   R24, R14, 4, R24, CTRL_ALU(1)   ; gated_base
    S_IMAD_R            R14, R38, R10, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R14, 4, R8,  CTRL_ALU(4)   ; val_base

    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_WAIT(1, 1) ; lane
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)          ; warp (0..7)
    S_SHL_I             R15, R0, 2, CTRL_ALU(1)         ; tid * 4
    S_MOV_I             R13, F32_ZERO, CTRL_ALU(4)

.pg_dot_lp:
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_BRA               .pg_reduce, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R15, 4, R6, CTRL_ALU(6)
    S_LDG_E_128         R16, R32, 0, CTRL_WR(1, 1)      ; key[4]
    S_LDG_E_128         R20, R34, 0, CTRL_WR(2, 2)      ; qry[4]
    S_IADD3_I           R15, R15, 1024, RZ, CTRL_ALU(2)
    S_FFMA_R            R13, R16, R20, R13, CTRL_WAIT(6, 4)
    S_FFMA_R            R13, R17, R21, R13, CTRL_ALU(4)
    S_FFMA_R            R13, R18, R22, R13, CTRL_ALU(4)
    S_FFMA_R            R13, R19, R23, R13, CTRL_ALU(4)
    S_BRA               .pg_dot_lp, PRED_PT, CTRL_ALU(5)

.pg_reduce:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R14, R13, _d, CTRL_WR(0, 4)
        S_FADD_R        R13, R13, R14, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_SHL_I             R14, R3, 2, CTRL_ALU(6)
    S_STS               R14, 0, R13, CTRL_ALU(4), PRED_P0
    S_BAR_SYNC          CTRL_ALU(6)

    S_LDS_128           R32, RZ, 0, CTRL_WR(0, 4)
    S_FADD_R            R13, R32, R33, CTRL_WAIT(1, 1)
    S_FADD_R            R14, R34, R35, CTRL_ALU(4)
    S_LDS_128           R32, RZ, 16, CTRL_WR(0, 1)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)
    S_FADD_R            R14, R32, R33, CTRL_WAIT(1, 1)
    S_FADD_R            R15, R34, R35, CTRL_ALU(4)
    S_FADD_R            R14, R14, R15, CTRL_ALU(4)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)      ; dot
    S_FMUL_R            R13, R13, R11, CTRL_ALU(6)      ; s = dot * inv_sqrt_dim

    ; signed sqrt: mag = sqrt(max(|s|, 1e-6)), restore sign (0 if |s| == 0)
    S_LOP3_I            R26, R13, 0x80000000, LOP3_AND, CTRL_ALU(1) ; sign_bit
    S_LOP3_I            R27, R13, 0x7fffffff, LOP3_AND, CTRL_ALU(6) ; abs_s
    S_ISETP_U32_I       CMP_EQ, P2, R27, 0, CTRL_ALU(1)
    S_MOV_I             R28, 0x358637bd, CTRL_ALU(4)    ; 1e-6f
    S_FMAX_R            R28, R27, R28, CTRL_ALU(6)      ; clamped = max(|s|, 1e-6)
    S_MUFU              MUFU_RSQ, R29, R28, CTRL_WR(0, 4)
    S_FMUL_R            R28, R28, R29, CTRL_WAIT(1, 6)  ; sqrt(clamped)
    S_LOP3_R            R28, R28, R26, LOP3_OR, CTRL_ALU(6) ; apply sign
    S_SEL_R             R28, RZ, R28, P2, CTRL_ALU(6)   ; 0 if s == 0

    ; g = sigmoid(R28)
    S_FMUL_I            R28, R28, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R28, R28, CTRL_WR(0, 4)
    S_FADD_I            R28, R28, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R28, R28, CTRL_WR(0, 4)

    ; gated[stream_idx, d] = val[b, d] * g
    S_SHL_I             R15, R0, 2, CTRL_WAIT(1, 6)
.pg_wr_lp:
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_BRA               .pg_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R32, R15, 4, R8,  CTRL_ALU(1)   ; val
    S_IMAD_WIDE_U32_I   R34, R15, 4, R24, CTRL_ALU(6)   ; gated
    S_LDG_E_128         R16, R32, 0, CTRL_WR(1, 2)
    S_IADD3_I           R15, R15, 1024, RZ, CTRL_ALU(2)
    S_FMUL_R            R16, R16, R28, CTRL_WAIT(2, 1)
    S_FMUL_R            R17, R17, R28, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R28, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R28, CTRL_ALU(4)
    S_STG_E_128         R34, 0, R16, CTRL_ALU(6)
    S_BRA               .pg_wr_lp, PRED_PT, CTRL_ALU(5)
.pg_done:
    FINISH

; ============================================================================
; 7. k_ple_conv_add
;    Causal dilated depthwise conv (kern=4, dil=3, nhist=9) + SiLU + add3 + shift hist
;    Processes full batch sequentially per channel in registers (1 load + 1 store of hist!).
;    grid = ((hc_dim + 255) / 256, 1, 1), block = 256, regs = 48, shmem = 0x400
;    c0[0x160] u64 R_va           (in-place [batch, hc_dim])
;    c0[0x168] u64 gated_va       ([batch, hc_dim])
;    c0[0x170] u64 norm_va        ([batch, hc_dim])
;    c0[0x178] u64 hist_va        ([hc_dim, 9], row-fastest: hist[ch*9 + r])
;    c0[0x180] u64 kw_f16_va      ([hc_dim, 4] f16: kw[ch*4 + k])
;    c0[0x188] u32 hc_dim         (8192)
;    c0[0x18c] u32 batch
; ============================================================================
KERNEL k_ple_conv_add
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; R_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; gated_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; norm_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; hist_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; kw_f16_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)         ; hc_dim
    S_MOV_C0            R15, 0x18c, CTRL_ALU(4)         ; batch

    S_IMAD_I            R2, R1, 256, R0, CTRL_WAIT(3, 6) ; ch
    S_ISETP_U32_R       CMP_GE, P0, R2, R14, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Advance pointers to channel ch
    S_IMAD_WIDE_U32_I   R4,  R2, 4,  R4,  CTRL_ALU(1)   ; R[0, ch]
    S_IMAD_WIDE_U32_I   R6,  R2, 4,  R6,  CTRL_ALU(1)   ; gated[0, ch]
    S_IMAD_WIDE_U32_I   R8,  R2, 4,  R8,  CTRL_ALU(1)   ; norm[0, ch]
    S_IMAD_WIDE_U32_I   R10, R2, 36, R10, CTRL_ALU(1)   ; hist[ch*9] (9*4=36B)
    S_IMAD_WIDE_U32_I   R12, R2, 8,  R12, CTRL_ALU(6)   ; kw_f16[ch*4] (4*2=8B)

    ; Load 4 F16 taps -> R16..R19 (f32)
    S_LDG_E_64          R30, R12, 0, CTRL_WR(0, 1)      ; R30=w0|w1, R31=w2|w3
    ; Load 9 history floats -> R20..R28
    S_LDG_E             R20, R10, 0,  CTRL_WR(1, 1)
    S_LDG_E             R21, R10, 4,  CTRL_WR(1, 1)
    S_LDG_E             R22, R10, 8,  CTRL_WR(1, 1)
    S_LDG_E             R23, R10, 12, CTRL_WR(1, 1)
    S_LDG_E             R24, R10, 16, CTRL_WR(1, 1)
    S_LDG_E             R25, R10, 20, CTRL_WR(1, 1)
    S_LDG_E             R26, R10, 24, CTRL_WR(1, 1)
    S_LDG_E             R27, R10, 28, CTRL_WR(1, 1)
    S_LDG_E             R28, R10, 32, CTRL_WR(1, 2)

    S_F16_TO_F32_H0     R16, R30, CTRL_WAIT(1, 1)       ; w0
    S_F16_TO_F32_H1     R17, R30, CTRL_ALU(1)           ; w1
    S_F16_TO_F32_H0     R18, R31, CTRL_ALU(1)           ; w2
    S_F16_TO_F32_H1     R19, R31, CTRL_ALU(1)           ; w3
    S_SHL_I             R36, R14, 2, CTRL_ALU(1)        ; row_stride_bytes = hc_dim * 4
    S_MOV_I             R37, 0, CTRL_WAIT(2, 4)         ; b = 0, wait bar 1 (hist)

.pc_lp:
    S_LDG_E             R29, R8, 0, CTRL_WR(0, 1)       ; h9 = norm[b, ch]
    S_LDG_E             R32, R6, 0, CTRL_WR(1, 1)       ; g  = gated[b, ch]
    S_LDG_E             R33, R4, 0, CTRL_WR(2, 2)       ; r  = R[b, ch]

    ; acc = w0*h0 + w1*h3 + w2*h6 + w3*h9
    S_FMUL_R            R34, R16, R20, CTRL_ALU(4)
    S_FFMA_R            R34, R17, R23, R34, CTRL_ALU(4)
    S_FFMA_R            R34, R18, R26, R34, CTRL_ALU(4)
    S_FFMA_R            R34, R19, R29, R34, CTRL_WAIT(1, 6) ; wait bar 0 (h9)

    ; silu(acc) = acc * sigmoid(acc)
    S_FMUL_I            R35, R34, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R35, R35, CTRL_WR(3, 4)
    S_FADD_I            R35, R35, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R35, R35, CTRL_WR(3, 4)
    S_FMUL_R            R34, R34, R35, CTRL_WAIT(8, 6)  ; conv

    ; R[b, ch] = r + g + conv
    S_FADD_R            R33, R33, R32, CTRL_WAIT(6, 6)  ; wait bars 1+2 (g, r)
    S_FADD_R            R33, R33, R34, CTRL_ALU(6)
    S_STG_E             R4, 0, R33, CTRL_RD(5, 2)

    ; Shift history in registers: h0..h7 <- h1..h8, h8 <- h9
    S_MOV_R             R20, R21, CTRL_ALU(1)
    S_MOV_R             R21, R22, CTRL_ALU(1)
    S_MOV_R             R22, R23, CTRL_ALU(1)
    S_MOV_R             R23, R24, CTRL_ALU(1)
    S_MOV_R             R24, R25, CTRL_ALU(1)
    S_MOV_R             R25, R26, CTRL_ALU(1)
    S_MOV_R             R26, R27, CTRL_ALU(1)
    S_MOV_R             R27, R28, CTRL_ALU(1)
    S_MOV_R             R28, R29, CTRL_ALU(1)

    S_IMAD_WIDE_U32_I   R4, R36, 1, R4, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R6, R36, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R36, 1, R8, CTRL_ALU(1)
    S_IADD3_I           R37, R37, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R37, R15, CTRL_YLD(13)
    S_BRA               .pc_lp, PRED_P0, CTRL_ALU(5)

    ; Write back updated 9 history floats
    S_STG_E             R10, 0,  R20, CTRL_ALU(1)
    S_STG_E             R10, 4,  R21, CTRL_ALU(1)
    S_STG_E             R10, 8,  R22, CTRL_ALU(1)
    S_STG_E             R10, 12, R23, CTRL_ALU(1)
    S_STG_E             R10, 16, R24, CTRL_ALU(1)
    S_STG_E             R10, 20, R25, CTRL_ALU(1)
    S_STG_E             R10, 24, R26, CTRL_ALU(1)
    S_STG_E             R10, 28, R27, CTRL_ALU(1)
    S_STG_E             R10, 32, R28, CTRL_ALU(6)
    FINISH

; ============================================================================
; 8. k_moe_gate_up_swiglu_iq4xs
;    High-throughput 4-warp/CTA fused IQ4_XS Gate+Up+SwiGLU for MoE experts!
;    Reads x ONCE per warp for both Gate and Up projections.
;    IQ4_XS block (256 elems = 136 bytes):
;      +0: d (fp16), +2: scales_h (u16), +4: scales_l (u32), +8: qs (128B)
;      8 sub-blocks of 32 elems (ib=0..7):
;        ls = ((sl >> (4*ib)) & 15) | (((sh >> (2*ib)) & 3) << 4)
;        dl = d * (float)(ls - 32)
;        lane 0..15 -> low nibble of qs[16*ib + lane], lane 16..31 -> high nibble of qs[16*ib + lane-16]
;    grid = ((N + 3) / 4, topk, batch), block = 128, regs = 64, shmem = 0x400
;    Same ABI as k_moe_gate_up_swiglu_q4k:
;      c0[0x160] u64 w_gate_va
;      c0[0x168] u64 w_up_va
;      c0[0x170] u64 x_va
;      c0[0x178] u64 y_va
;      c0[0x180] u64 ids_va
;      c0[0x188] u32 N (ffwidth)
;      c0[0x18c] u32 K (dim, mult of 256)
;      c0[0x190] u32 row_stride ((K / 256) * 136)
;      c0[0x194] u32 topk
; ============================================================================
KERNEL k_moe_gate_up_swiglu_iq4xs
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2,  SR_CTAID_Y, CTRL_WR(2, 1)  ; rank (0..topk-1)
    S_S2R               R3,  SR_CTAID_Z, CTRL_WR(3, 1)  ; tok (0..batch-1)

    ; Initialize 16-entry float kvalues_iq4nl LUT in SMEM[0..63]
    S_NOP               CTRL_WAIT(1, 1)                 ; wait R0 (tid)
    EMIT_INIT_IQ4NL_SMEM

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; w_gate_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; w_up_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R40, 0x178, CTRL_ALU(1)         ; y_va
    S_MOV_C0            R41, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R42, 0x180, CTRL_ALU(1)         ; ids_va
    S_MOV_C0            R43, 0x184, CTRL_ALU(1)
    S_MOV_C0            R44, 0x188, CTRL_ALU(1)         ; N
    S_MOV_C0            R45, 0x18c, CTRL_ALU(1)         ; K
    S_MOV_C0            R46, 0x190, CTRL_ALU(1)         ; row_stride
    S_MOV_C0            R47, 0x194, CTRL_ALU(4)         ; topk

    ; warp = tid >> 5, lane = tid & 31, row = cta_x*4 + warp
    S_SHF_R_U32_I       R12, R0, 5, CTRL_WAIT(14, 1)    ; wait bars 1..3
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R12, CTRL_ALU(6)     ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R44, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Load expert id = ids[tok * topk + rank]
    S_IMAD_R            R13, R3, R47, R2, CTRL_ALU(6)   ; slot = tok*topk + rank
    S_IMAD_WIDE_U32_I   R42, R13, 4, R42, CTRL_ALU(6)
    S_LDG_E             R14, R42, 0, CTRL_WR(0, 1)      ; eid (bar 0)

    ; y_ptr = y_va + (slot * N + row) * 4
    S_IMAD_R            R15, R13, R44, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R15, 4, R40, CTRL_ALU(1)

    ; x_ptr = x_va + (tok * K + lane) * 4
    S_IMAD_R            R15, R3, R45, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(1)

    ; Persistent lane helpers: R48 = lane & 15, P1 = (lane >= 16)
    S_LOP3_I            R48, R0, 15, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P1, R0, 16, CTRL_ALU(1)
    S_MOV_I             R49, 136, CTRL_ALU(1)           ; IQ4_XS block bytes
    S_MOV_I             R50, 1024, CTRL_ALU(1)          ; 256 floats = 1024 bytes

    ; w_gate_ptr & w_up_ptr = base + (eid * N + row) * row_stride
    S_IMAD_R            R14, R14, R44, R1, CTRL_WAIT(1, 6) ; wait bar 0 (eid)
    S_IMAD_WIDE_U32_R   R4, R14, R46, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, R14, R46, R6, CTRL_ALU(4)

    S_MOV_I             R28, F32_ZERO, CTRL_ALU(1)      ; acc_gate
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)      ; acc_up
    S_MOV_I             R51, 0, CTRL_ALU(4)             ; k = 0

.iq4gu_blk:
    ; Load headers of Gate (R4) and Up (R6) super-blocks (136 B each)
    S_LDG_E_U16         R16, R4, 0, CTRL_WR(0, 1)       ; g_d (fp16)
    S_LDG_E_U16         R17, R4, 2, CTRL_WR(0, 1)       ; g_sh (u16)
    S_LDG_E             R18, R4, 4, CTRL_WR(0, 1)       ; g_sl (u32)
    S_LDG_E_U16         R19, R6, 0, CTRL_WR(1, 1)       ; u_d (fp16)
    S_LDG_E_U16         R20, R6, 2, CTRL_WR(1, 1)       ; u_sh (u16)
    S_LDG_E             R21, R6, 4, CTRL_WR(1, 2)       ; u_sl (u32)

    ; Lane qs pointers: R52 = R4 + 8 + (lane&15), R54 = R6 + 8 + (lane&15)
    S_IADD3_I           R56, R48, 8, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R56, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R56, 1, R6, CTRL_ALU(2)

    S_F16_TO_F32_H0     R16, R16, CTRL_WAIT(1, 1)       ; g_d f32
    S_F16_TO_F32_H0     R19, R19, CTRL_WAIT(2, 4)       ; u_d f32

    ; Process 8 sub-blocks in 2 waves of 4 (batch-issue 12 LDGs per wave to hide VRAM latency!)
    %assign _half 0
    %rep 2
        %assign _base (_half * 4)
        %assign _j 0
        %rep 4
            %assign _ib (_base + _j)
            S_LDG_E     (57 + _j), R8,  _ib*128, CTRL_WR(2, 1)
            S_LDG_E_U8  (32 + _j), R52, _ib*16,  CTRL_WR(3, 1)
            S_LDG_E_U8  (36 + _j), R54, _ib*16,  CTRL_WR(4, 1)
            %assign _j _j+1
        %endrep

        %assign _j 0
        %rep 4
            %assign _ib (_base + _j)
            ; Compute g_ls = ((g_sl >> 4*ib) & 15) | (((g_sh >> 2*ib) & 3) << 4)
            %if _ib == 0
                S_LOP3_I    R25, R18, 15, LOP3_AND, CTRL_ALU(1)
                S_LOP3_I    R26, R17, 3,  LOP3_AND, CTRL_ALU(6)
            %else
                S_SHF_R_U32_I R25, R18, _ib*4, CTRL_ALU(1)
                S_SHF_R_U32_I R26, R17, _ib*2, CTRL_ALU(6)
                S_LOP3_I    R25, R25, 15, LOP3_AND, CTRL_ALU(1)
                S_LOP3_I    R26, R26, 3,  LOP3_AND, CTRL_ALU(6)
            %endif
            S_SHL_I         R26, R26, 4, CTRL_ALU(6)
            S_LOP3_R        R25, R25, R26, LOP3_OR, CTRL_ALU(6)
            ; Exact float(ls - 32) without XU pipe: (0x4b000000 | ls) + (-8388640.0f)
            S_LOP3_I        R25, R25, 0x4b000000, LOP3_OR, CTRL_ALU(6)
            S_FADD_I        R25, R25, 0xcb000020, CTRL_ALU(1)

            ; Compute u_ls = ((u_sl >> 4*ib) & 15) | (((u_sh >> 2*ib) & 3) << 4)
            %if _ib == 0
                S_LOP3_I    R26, R21, 15, LOP3_AND, CTRL_ALU(1)
                S_LOP3_I    R27, R20, 3,  LOP3_AND, CTRL_ALU(6)
            %else
                S_SHF_R_U32_I R26, R21, _ib*4, CTRL_ALU(1)
                S_SHF_R_U32_I R27, R20, _ib*2, CTRL_ALU(6)
                S_LOP3_I    R26, R26, 15, LOP3_AND, CTRL_ALU(1)
                S_LOP3_I    R27, R27, 3,  LOP3_AND, CTRL_ALU(6)
            %endif
            S_SHL_I         R27, R27, 4, CTRL_ALU(6)
            S_LOP3_R        R26, R26, R27, LOP3_OR, CTRL_ALU(6)
            S_LOP3_I        R26, R26, 0x4b000000, LOP3_OR, CTRL_ALU(6)
            S_FADD_I        R26, R26, 0xcb000020, CTRL_ALU(6)

            ; Decode nibbles -> SMEM LUT byte offset (code * 4); wait bars 3+4 once per wave
            %if _j == 0
                S_NOP       CTRL_WAIT(24, 1)
            %endif
            S_SHF_R_U32_I   (32 + _j), (32 + _j), 4, CTRL_ALU(1), PRED_P1
            S_SHF_R_U32_I   (36 + _j), (36 + _j), 4, CTRL_ALU(6), PRED_P1
            S_LOP3_I        R23, (32 + _j), 15, LOP3_AND, CTRL_ALU(1)
            S_LOP3_I        R24, (36 + _j), 15, LOP3_AND, CTRL_ALU(6)
            S_SHL_I         R23, R23, 2, CTRL_ALU(1)
            S_SHL_I         R24, R24, 2, CTRL_ALU(6)
            S_LDS           R30, R23, 0, CTRL_WR(0, 1)      ; kvalues[g_q] (bar 0)
            S_LDS           R31, R24, 0, CTRL_WR(5, 2)      ; kvalues[u_q] (bar 5)

            ; dl = d * (ls - 32), val = dl * kvalue, acc += val * x
            S_FMUL_R        R25, R25, R16, CTRL_ALU(1)      ; g_dl
            S_FMUL_R        R26, R26, R19, CTRL_ALU(6)      ; u_dl
            S_FMUL_R        R30, R30, R25, CTRL_WAIT(1, 1)  ; g_w (wait bar 0)
            S_FMUL_R        R31, R31, R26, CTRL_WAIT(32, 4) ; u_w (wait bar 5)
            S_FFMA_R        R28, R30, (57 + _j), R28, CTRL_WAIT((_j == 0) * 4, 1)
            S_FFMA_R        R29, R31, (57 + _j), R29, CTRL_ALU(4)
            %assign _j _j+1
        %endrep
        %assign _half _half+1
    %endrep

    S_IMAD_WIDE_U32_I   R4, R49, 1, R4, CTRL_ALU(1)     ; +136
    S_IMAD_WIDE_U32_I   R6, R49, 1, R6, CTRL_ALU(1)     ; +136
    S_IMAD_WIDE_U32_I   R8, R50, 1, R8, CTRL_ALU(1)     ; +1024
    S_IADD3_I           R51, R51, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R51, R45, CTRL_YLD(13)
    S_BRA               .iq4gu_blk, PRED_P0, CTRL_ALU(5)

    ; Warp reductions of R28 (gate) and R29 (up)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R28, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R21, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R28, R28, R20, CTRL_WAIT(1, 1)
        S_FADD_R        R29, R29, R21, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; silu(gate) * up -> y_ptr
    S_FMUL_I            R20, R28, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(0, 4)
    S_FADD_I            R20, R20, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R20, R20, CTRL_WR(0, 4)
    S_FMUL_R            R28, R28, R20, CTRL_WAIT(1, 6)
    S_FMUL_R            R28, R28, R29, CTRL_ALU(6)
    S_STG_E             R40, 0, R28, CTRL_ALU(6)
    FINISH

; ============================================================================
; 8b. k_moe_gate_up_swiglu_iq4xs_v2  (K == 2048, N % 16 == 0)
;    x[tok] staged in SMEM once per CTA; 4 warps x 4 rows = 16 rows per CTA.
;    Per row, lane l owns sub-block ib = l >> 2, qs bytes 16*ib + 4*(l & 3) .. +3
;    (8 weights: 4 low nibbles -> elems 4q..4q+3, 4 high -> 16+4q..16+4q+3).
;    All 8 super-block headers (LDG.64) and qs words (LDG.32) of gate and up
;    are issued before any math: one memory round trip per row.
;    grid = (N / 16, topk, batch), block = 128, regs = 128, shmem = 0x2200
;    SMEM: [0, 64) kvalues_iq4nl f32 LUT, [64, 64 + 8192) x[tok] f32.
;    Same c0 ABI as k_moe_gate_up_swiglu_iq4xs.
; ============================================================================
KERNEL k_moe_gate_up_swiglu_iq4xs_v2
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2,  SR_CTAID_Y, CTRL_WR(2, 1)  ; rank
    S_S2R               R3,  SR_CTAID_Z, CTRL_WR(3, 1)  ; tok
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; w_gate_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; w_up_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R40, 0x178, CTRL_ALU(1)         ; y_va
    S_MOV_C0            R41, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R42, 0x180, CTRL_ALU(1)         ; ids_va
    S_MOV_C0            R43, 0x184, CTRL_ALU(1)
    S_MOV_C0            R44, 0x188, CTRL_ALU(1)         ; N
    S_MOV_C0            R45, 0x18c, CTRL_ALU(1)         ; K (2048)
    S_MOV_C0            R46, 0x190, CTRL_ALU(1)         ; row_stride
    S_MOV_C0            R47, 0x194, CTRL_ALU(4)         ; topk

    ; expert id = ids[tok * topk + rank]   (bar 2)
    S_IMAD_R            R13, R3, R47, R2, CTRL_WAIT(12, 6) ; wait S2R bars 2+3
    S_IMAD_WIDE_U32_I   R42, R13, 4, R42, CTRL_ALU(6)
    S_LDG_E             R14, R42, 0, CTRL_WR(2, 1)

    ; Stage x[tok] (2048 f32): thread t copies bytes t*16 + {0,2048,4096,6144}
    S_IMAD_R            R15, R3, R45, RZ, CTRL_WAIT(1, 6) ; wait tid (bar 0)
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R0, 16, R8, CTRL_ALU(6)
    S_LDG_E_128         R16, R8, 0,    CTRL_WR(1, 1)
    S_LDG_E_128         R20, R8, 2048, CTRL_WR(1, 1)
    S_LDG_E_128         R24, R8, 4096, CTRL_WR(1, 1)
    S_LDG_E_128         R28, R8, 6144, CTRL_WR(1, 1)
    S_IMAD_I            R11, R0, 16, RZ, CTRL_ALU(6)
    S_IADD3_I           R11, R11, 64, RZ, CTRL_ALU(6)   ; smem dst = 64 + t*16
    S_STS_128           R11, 0,    R16, CTRL_RD_WAIT(5, 2, 2) ; wait x loads (bar 1)
    S_STS_128           R11, 2048, R20, CTRL_RD(5, 2)
    S_STS_128           R11, 4096, R24, CTRL_RD(5, 2)
    S_STS_128           R11, 6144, R28, CTRL_RD(5, 2)

    ; kvalues LUT -> SMEM[0..63]; ends with BAR.SYNC (also covers the x stores)
    EMIT_INIT_IQ4NL_SMEM

    ; warp, lane and per-lane constants
    S_SHF_R_U32_I       R12, R0, 5, CTRL_ALU(1)         ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_LOP3_I            R49, R0, 0x1c, LOP3_AND, CTRL_ALU(1) ; sh4 = 4*ib
    S_SHF_R_U32_I       R50, R0, 1, CTRL_ALU(6)
    S_LOP3_I            R50, R50, 0xe, LOP3_AND, CTRL_ALU(1) ; sh2 = 2*ib
    S_IMAD_I            R51, R0, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R51, R51, 8, RZ, CTRL_ALU(1)    ; qoff = 8 + 4*lane
    S_LOP3_I            R52, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R53, R49, 32, RZ, CTRL_ALU(6)   ; 128*ib
    S_IMAD_I            R53, R52, 16, R53, CTRL_ALU(6)  ; + 16*q
    S_IADD3_I           R53, R53, 64, RZ, CTRL_ALU(1)   ; xoff
    S_ISETP_U32_I       CMP_EQ, P2, R0, 0, CTRL_ALU(1)  ; lane 0 stores

    ; first row = cta_x*16 + warp*4 ; eidN = eid * N
    S_SHL_I             R62, R1, 4, CTRL_ALU(6)
    S_IMAD_I            R62, R12, 4, R62, CTRL_ALU(1)
    S_IMAD_R            R48, R14, R44, RZ, CTRL_WAIT(4, 6) ; wait eid (bar 2)
    S_IMAD_R            R13, R13, R44, RZ, CTRL_ALU(1)  ; slot * N
    S_MOV_I             R15, 0, CTRL_ALU(4)             ; r = 0

.v2_row:
    ; row pointers: base + (eidN + row) * row_stride (+ qoff for the qs words)
    S_IADD3_R           R52, R48, R62, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R54, R52, R46, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R56, R52, R46, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R58, R51, 1, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R60, R51, 1, R56, CTRL_ALU(6)
%assign _s 0
%rep 8
    S_LDG_E_64          (64 + 2*_s), R54, _s*136, CTRL_WR(1, 1)
    S_LDG_E             (80 + _s),   R58, _s*136, CTRL_WR(1, 1)
    S_LDG_E_64          (88 + 2*_s), R56, _s*136, CTRL_WR(1, 1)
    S_LDG_E             (104 + _s),  R60, _s*136, CTRL_WR(1, 1)
%assign _s _s+1
%endrep
    S_MOV_I             R28, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

%assign _s 0
%rep 8
    ; x: lo = elems 4q..4q+3 (R16..19), hi = 16+4q.. (R20..23)   (bar 3)
    S_LDS_128           R16, R53, _s*1024,      CTRL_WR(3, 1)
    S_LDS_128           R20, R53, _s*1024 + 64, CTRL_WR(3, 1)
  %assign _m 0
  %rep 2
    %if _m == 0
      %define _HD (64 + 2*_s)
      %define _QS (80 + _s)
      %define _AC 28
    %else
      %define _HD (88 + 2*_s)
      %define _QS (104 + _s)
      %define _AC 29
    %endif
    %if _s == 0 && _m == 0
    S_F16_TO_F32_H0     R24, _HD, CTRL_WAIT(2, 1)       ; d (wait row loads, bar 1)
    %else
    S_F16_TO_F32_H0     R24, _HD, CTRL_ALU(1)           ; d
    %endif
    S_SHF_R_U32_I       R25, _HD, 16, CTRL_ALU(6)       ; sh
    S_SHF_R_U32_HI_R    R25, R50, R25, CTRL_ALU(6)
    S_LOP3_I            R25, R25, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R25, R25, 4, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R26, R49, (_HD + 1), CTRL_ALU(6) ; sl >> 4*ib
    S_LOP3_I            R26, R26, 15, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R25, LOP3_OR, CTRL_ALU(6)
    S_LOP3_I            R26, R26, 0x4b000000, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R26, R26, 0xcb000020, CTRL_ALU(6) ; float(ls - 32)
    S_FMUL_R            R24, R24, R26, CTRL_ALU(1)      ; dl
    ; LUT byte offsets: lo_k = (qs >> 8k) & 15, hi_k = (qs >> 8k+4) & 15, times 4
    S_SHL_I             R112, _QS, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R113, _QS, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R114, _QS, 6, CTRL_ALU(1)
    S_SHF_R_U32_I       R115, _QS, 10, CTRL_ALU(1)
    S_SHF_R_U32_I       R116, _QS, 14, CTRL_ALU(1)
    S_SHF_R_U32_I       R117, _QS, 18, CTRL_ALU(1)
    S_SHF_R_U32_I       R118, _QS, 22, CTRL_ALU(1)
    S_SHF_R_U32_I       R119, _QS, 26, CTRL_ALU(1)
    S_LOP3_I            R112, R112, 0x3c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R113, R113, 0x3c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R114, R114, 0x3c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R115, R115, 0x3c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R116, R116, 0x3c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R117, R117, 0x3c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R118, R118, 0x3c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R119, R119, 0x3c, LOP3_AND, CTRL_ALU(4)
    ; R112: lo0, R113: hi0, R114: lo1, R115: hi1, ... (bar 4)
    S_LDS               R32, R112, 0, CTRL_WR(4, 1)
    S_LDS               R33, R113, 0, CTRL_WR(4, 1)
    S_LDS               R34, R114, 0, CTRL_WR(4, 1)
    S_LDS               R35, R115, 0, CTRL_WR(4, 1)
    S_LDS               R36, R116, 0, CTRL_WR(4, 1)
    S_LDS               R37, R117, 0, CTRL_WR(4, 1)
    S_LDS               R38, R118, 0, CTRL_WR(4, 1)
    S_LDS               R39, R119, 0, CTRL_WR(4, 1)
    %if _m == 0
    S_FMUL_R            R27, R32, R16, CTRL_WAIT(24, 4) ; wait LUT (bar 4) + x (bar 3)
    %else
    S_FMUL_R            R27, R32, R16, CTRL_WAIT(16, 4) ; wait LUT (bar 4)
    %endif
    S_FFMA_R            R27, R33, R20, R27, CTRL_ALU(4)
    S_FFMA_R            R27, R34, R17, R27, CTRL_ALU(4)
    S_FFMA_R            R27, R35, R21, R27, CTRL_ALU(4)
    S_FFMA_R            R27, R36, R18, R27, CTRL_ALU(4)
    S_FFMA_R            R27, R37, R22, R27, CTRL_ALU(4)
    S_FFMA_R            R27, R38, R19, R27, CTRL_ALU(4)
    S_FFMA_R            R27, R39, R23, R27, CTRL_ALU(4)
    S_FFMA_R            _AC, R24, R27, _AC, CTRL_ALU(4)
    %undef _HD
    %undef _QS
    %undef _AC
    %assign _m _m+1
  %endrep
%assign _s _s+1
%endrep

    ; warp reductions of R28 (gate) and R29 (up)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R122, R28, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R123, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R28, R28, R122, CTRL_WAIT(1, 1)
        S_FADD_R        R29, R29, R123, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    ; lane 0: y[slot * N + row] = silu(gate) * up
    S_FMUL_I            R122, R28, F32_NEG_LOG2E, CTRL_ALU(6), PRED_P2
    S_MUFU              MUFU_EX2, R122, R122, CTRL_WR(0, 4), PRED_P2
    S_FADD_I            R122, R122, F32_ONE, CTRL_WAIT(1, 6), PRED_P2
    S_MUFU              MUFU_RCP, R122, R122, CTRL_WR(0, 4), PRED_P2
    S_FMUL_R            R28, R28, R122, CTRL_WAIT(1, 6), PRED_P2
    S_FMUL_R            R28, R28, R29, CTRL_ALU(1), PRED_P2
    S_IADD3_R           R52, R13, R62, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R120, R52, 4, R40, CTRL_ALU(6)
    S_STG_E             R120, 0, R28, CTRL_RD(5, 2), PRED_P2

    ; next row
    S_IADD3_I           R62, R62, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R15, 4, CTRL_WAIT_YLD(32, 13) ; store read R28/R120 (bar 5)
    S_BRA               .v2_row, PRED_P0, CTRL_ALU(5)
    FINISH

; ============================================================================
; 8e. k_moe_gate_up_swiglu_iq4xs_v3  (K == 2048, N % 16 == 0)  -- generated by gen_moe3.py
;    x[tok] quantized per 32-block to int8 in SMEM once per CTA (word order per block:
;    A_w = x[4w], x[16+4w], x[4w+1], x[17+4w]; B_w = x[4w+2], x[18+4w], x[4w+3], x[19+4w]).
;    Lane l: sub-block k = l & 7 of super-blocks l >> 3 and (l >> 3) + 4; its int8 x stays in
;    registers for all 4 rows. IQ4_XS nibbles -> int8 kvalues by PRMT, then IDP.4A.
;    Rows double-buffered: row r+2 loads while row r computes. 4 warps x 4 rows = 16 rows/CTA.
;    grid = (N / 16, topk, batch), block = 128, regs = 128, shmem = 0x1100
;    SMEM: [0, 2048) x hi int8, [2048, 4096) x lo int8, [4096, 4352) scales f32 (x = s * (254 q1 + q2)). Same c0 ABI as v2.
; ============================================================================
KERNEL k_moe_gate_up_swiglu_iq4xs_v3
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2,  SR_CTAID_Y, CTRL_WR(2, 1)  ; rank
    S_S2R               R3,  SR_CTAID_Z, CTRL_WR(3, 1)  ; tok
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R40, 0x178, CTRL_ALU(1)
    S_MOV_C0            R41, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R42, 0x180, CTRL_ALU(1)
    S_MOV_C0            R43, 0x184, CTRL_ALU(1)
    S_MOV_C0            R44, 0x188, CTRL_ALU(1)
    S_MOV_C0            R45, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R46, 0x190, CTRL_ALU(1)
    S_MOV_C0            R47, 0x194, CTRL_ALU(4)
    S_IMAD_R            R13, R3, R47, R2, CTRL_WAIT(12, 6) ; slot = tok * topk + rank
    S_IMAD_WIDE_U32_I   R42, R13, 4, R42, CTRL_ALU(6)
    S_LDG_E             R14, R42, 0, CTRL_WR(4, 1)    ; eid (bar 4)
    S_IMAD_R            R58, R13, R44, RZ, CTRL_ALU(1) ; slot * N
    S_IMAD_R            R15, R3, R45, RZ, CTRL_WAIT(1, 6) ; tok * K (wait tid)
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(1)
    S_SHF_R_U32_I       R10, R0, 1, CTRL_ALU(1)
    S_LOP3_I            R11, R0, 1, LOP3_AND, CTRL_ALU(4)
    S_IMAD_I            R12, R10, 128, RZ, CTRL_ALU(4)
    S_IMAD_I            R12, R11, 32, R12, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R8, R12, 1, R8, CTRL_ALU(5)
    S_LDG_E_128         R16, R8, 0,  CTRL_WR(1, 1)   ; x[8h .. 8h+7]   (bar 1)
    S_LDG_E_128         R20, R8, 16, CTRL_WR(1, 1)
    S_LDG_E_128         R24, R8, 64, CTRL_WR(1, 1)   ; x[16+8h .. 16+8h+7]
    S_LDG_E_128         R28, R8, 80, CTRL_WR(1, 1)
    S_SHF_R_U32_I       R12, R0, 5, CTRL_ALU(1)       ; warp
    S_LOP3_I            R10, R0, 31, LOP3_AND, CTRL_ALU(1) ; lane
    S_LOP3_I            R11, R0, 7, LOP3_AND, CTRL_ALU(1)  ; k
    S_SHF_R_U32_I       R15, R10, 3, CTRL_ALU(4)      ; s0
    S_IMAD_I            R48, R11, 4, RZ, CTRL_ALU(1)  ; sh4 = 4k
    S_IMAD_I            R49, R11, 2, RZ, CTRL_ALU(1)
    S_IMAD_I            R59, R15, 136, RZ, CTRL_ALU(1) ; lane_off = 136 s0
    S_IMAD_I            R60, R11, 16, RZ, CTRL_ALU(4)
    S_IADD3_I           R49, R49, 12, RZ, CTRL_ALU(1) ; sh2 = 12 + 2k
    S_IADD3_R           R60, R60, R59, RZ, CTRL_ALU(4)
    S_IADD3_I           R60, R60, 8, RZ, CTRL_ALU(1)  ; qlane = lane_off + 8 + 16k
    S_ISETP_U32_I       CMP_EQ, P2, R10, 0, CTRL_YLD(13) ; lane 0 stores
    S_SHL_I             R61, R1, 4, CTRL_ALU(4)
    S_IMAD_I            R61, R12, 4, R61, CTRL_ALU(4) ; row0 = cx*16 + warp*4
    S_IADD3_R           R58, R58, R61, RZ, CTRL_ALU(1) ; y index base
    S_IMAD_R            R15, R14, R44, R61, CTRL_WAIT(16, 6) ; rowidx0 = eid*N + row0 (wait eid)
    S_IMAD_WIDE_U32_R   R50, R15, R46, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R54, R15, R46, R6, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R52, R60, 1, R50, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R56, R60, 1, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R50, R59, 1, R50, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R59, 1, R54, CTRL_ALU(5)
    S_LDG_E_64          R64,   R50, 0,       CTRL_WR(2, 1)
    S_LDG_E_64          R66, R50, 544,   CTRL_WR(2, 1)
    S_LDG_E_64          R68, R52, 0,       CTRL_WR(2, 1)
    S_LDG_E_64          R70, R52, 8,     CTRL_WR(2, 1)
    S_LDG_E_64          R72, R52, 544,   CTRL_WR(2, 1)
    S_LDG_E_64          R74, R52, 552,  CTRL_WR(2, 1)
    S_LDG_E_64          R76,   R54, 0,       CTRL_WR(2, 1)
    S_LDG_E_64          R78, R54, 544,   CTRL_WR(2, 1)
    S_LDG_E_64          R80, R56, 0,       CTRL_WR(2, 1)
    S_LDG_E_64          R82, R56, 8,     CTRL_WR(2, 1)
    S_LDG_E_64          R84, R56, 544,   CTRL_WR(2, 1)
    S_LDG_E_64          R86, R56, 552,  CTRL_WR(2, 1)
    S_LDG_E_64          R88,   R50, 1088,       CTRL_WR(3, 1)
    S_LDG_E_64          R90, R50, 1632,   CTRL_WR(3, 1)
    S_LDG_E_64          R92, R52, 1088,       CTRL_WR(3, 1)
    S_LDG_E_64          R94, R52, 1096,     CTRL_WR(3, 1)
    S_LDG_E_64          R96, R52, 1632,   CTRL_WR(3, 1)
    S_LDG_E_64          R98, R52, 1640,  CTRL_WR(3, 1)
    S_LDG_E_64          R100,   R54, 1088,       CTRL_WR(3, 1)
    S_LDG_E_64          R102, R54, 1632,   CTRL_WR(3, 1)
    S_LDG_E_64          R104, R56, 1088,       CTRL_WR(3, 1)
    S_LDG_E_64          R106, R56, 1096,     CTRL_WR(3, 1)
    S_LDG_E_64          R108, R56, 1632,   CTRL_WR(3, 1)
    S_LDG_E_64          R110, R56, 1640,  CTRL_WR(3, 1)
    S_MOV_I             R34, 0xbfad9881, CTRL_ALU(1)  ; kvalues_iq4nl int8 [0..3]
    S_MOV_I             R35, 0xf6eaddcf, CTRL_ALU(1)
    S_MOV_I             R36, 0x26190d01, CTRL_ALU(1)
    S_MOV_I             R37, 0x71594535, CTRL_ALU(1)
    S_MOV_I             R38, 0x32103210, CTRL_ALU(1)
    S_MOV_I             R39, 0x4b000000, CTRL_ALU(1)
    S_FMAX_ABS_R        R59, RZ, R16, CTRL_WAIT(2, 1)  ; wait x (bar 1)
    S_FMAX_ABS_R        R60, RZ, R24, CTRL_ALU(1)
    S_FMAX_ABS_R        R59, R59, R17, CTRL_ALU(1)
    S_FMAX_ABS_R        R60, R60, R25, CTRL_ALU(1)
    S_FMAX_ABS_R        R59, R59, R18, CTRL_ALU(1)
    S_FMAX_ABS_R        R60, R60, R26, CTRL_ALU(1)
    S_FMAX_ABS_R        R59, R59, R19, CTRL_ALU(1)
    S_FMAX_ABS_R        R60, R60, R27, CTRL_ALU(1)
    S_FMAX_ABS_R        R59, R59, R20, CTRL_ALU(1)
    S_FMAX_ABS_R        R60, R60, R28, CTRL_ALU(1)
    S_FMAX_ABS_R        R59, R59, R21, CTRL_ALU(1)
    S_FMAX_ABS_R        R60, R60, R29, CTRL_ALU(1)
    S_FMAX_ABS_R        R59, R59, R22, CTRL_ALU(1)
    S_FMAX_ABS_R        R60, R60, R30, CTRL_ALU(1)
    S_FMAX_ABS_R        R59, R59, R23, CTRL_ALU(1)
    S_FMAX_ABS_R        R60, R60, R31, CTRL_ALU(1)
    S_FMAX_R            R59, R59, R60, CTRL_ALU(5)
    S_SHFL_BFLY         R60, R59, 1, CTRL_WR(0, 1)
    S_FMAX_R            R59, R59, R60, CTRL_WAIT(1, 5)  ; amax
    S_FMUL_I            R62, R59, 0x38020610, CTRL_ALU(1) ; xs = amax / (127 * 254)
    S_MUFU              MUFU_RCP, R61, R59, CTRL_WR(0, 1)
    S_FSETP_R           CMP_GT, P3, R59, RZ, CTRL_YLD(13)
    S_MOV_I             R123, 0x4b400000, CTRL_ALU(1) ; 1.5 * 2^23
    S_MOV_I             R124, 0x437e0000, CTRL_ALU(1) ; 254
    S_MOV_I             R125, 0xbf800000, CTRL_ALU(1) ; -1
    S_FSEL_R            R61, R61, RZ, P3, CTRL_WAIT(1, 5)
    S_FMUL_I            R61, R61, 0x42fe0000, CTRL_ALU(5) ; 127 / amax
    S_FMUL_R            R16, R16, R61, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R61, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R61, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R61, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R61, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R61, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R61, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R61, CTRL_ALU(1)
    S_FMUL_R            R24, R24, R61, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R61, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R61, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R61, CTRL_ALU(1)
    S_FMUL_R            R28, R28, R61, CTRL_ALU(1)
    S_FMUL_R            R29, R29, R61, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R61, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R61, CTRL_ALU(1)
    S_FADD_I            R112, R16, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R116, R112, 0xcb400000, CTRL_ALU(1)  ; q1
    S_FFMA_R            R16, R116, R125, R16, CTRL_ALU(1)  ; y - q1
    S_FFMA_R            R16, R16, R124, R123, CTRL_ALU(1)  ; q2 bits
    S_FADD_I            R113, R24, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R116, R113, 0xcb400000, CTRL_ALU(1)  ; q1
    S_FFMA_R            R24, R116, R125, R24, CTRL_ALU(1)  ; y - q1
    S_FFMA_R            R24, R24, R124, R123, CTRL_ALU(1)  ; q2 bits
    S_FADD_I            R114, R17, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R116, R114, 0xcb400000, CTRL_ALU(1)  ; q1
    S_FFMA_R            R17, R116, R125, R17, CTRL_ALU(1)  ; y - q1
    S_FFMA_R            R17, R17, R124, R123, CTRL_ALU(1)  ; q2 bits
    S_FADD_I            R115, R25, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R116, R115, 0xcb400000, CTRL_ALU(1)  ; q1
    S_FFMA_R            R25, R116, R125, R25, CTRL_ALU(1)  ; y - q1
    S_FFMA_R            R25, R25, R124, R123, CTRL_ALU(1)  ; q2 bits
    S_PRMT_I            R112, R112, 0x0040, R113, CTRL_ALU(1)
    S_PRMT_I            R114, R114, 0x0040, R115, CTRL_ALU(1)
    S_PRMT_I            R12, R112, 0x5410, R114, CTRL_ALU(1)
    S_FADD_I            R112, R18, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R116, R112, 0xcb400000, CTRL_ALU(1)  ; q1
    S_FFMA_R            R18, R116, R125, R18, CTRL_ALU(1)  ; y - q1
    S_FFMA_R            R18, R18, R124, R123, CTRL_ALU(1)  ; q2 bits
    S_FADD_I            R113, R26, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R116, R113, 0xcb400000, CTRL_ALU(1)  ; q1
    S_FFMA_R            R26, R116, R125, R26, CTRL_ALU(1)  ; y - q1
    S_FFMA_R            R26, R26, R124, R123, CTRL_ALU(1)  ; q2 bits
    S_FADD_I            R114, R19, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R116, R114, 0xcb400000, CTRL_ALU(1)  ; q1
    S_FFMA_R            R19, R116, R125, R19, CTRL_ALU(1)  ; y - q1
    S_FFMA_R            R19, R19, R124, R123, CTRL_ALU(1)  ; q2 bits
    S_FADD_I            R115, R27, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R116, R115, 0xcb400000, CTRL_ALU(1)  ; q1
    S_FFMA_R            R27, R116, R125, R27, CTRL_ALU(1)  ; y - q1
    S_FFMA_R            R27, R27, R124, R123, CTRL_ALU(1)  ; q2 bits
    S_PRMT_I            R112, R112, 0x0040, R113, CTRL_ALU(1)
    S_PRMT_I            R114, R114, 0x0040, R115, CTRL_ALU(1)
    S_PRMT_I            R13, R112, 0x5410, R114, CTRL_ALU(1)
    S_FADD_I            R112, R20, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R116, R112, 0xcb400000, CTRL_ALU(1)  ; q1
    S_FFMA_R            R20, R116, R125, R20, CTRL_ALU(1)  ; y - q1
    S_FFMA_R            R20, R20, R124, R123, CTRL_ALU(1)  ; q2 bits
    S_FADD_I            R113, R28, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R116, R113, 0xcb400000, CTRL_ALU(1)  ; q1
    S_FFMA_R            R28, R116, R125, R28, CTRL_ALU(1)  ; y - q1
    S_FFMA_R            R28, R28, R124, R123, CTRL_ALU(1)  ; q2 bits
    S_FADD_I            R114, R21, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R116, R114, 0xcb400000, CTRL_ALU(1)  ; q1
    S_FFMA_R            R21, R116, R125, R21, CTRL_ALU(1)  ; y - q1
    S_FFMA_R            R21, R21, R124, R123, CTRL_ALU(1)  ; q2 bits
    S_FADD_I            R115, R29, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R116, R115, 0xcb400000, CTRL_ALU(1)  ; q1
    S_FFMA_R            R29, R116, R125, R29, CTRL_ALU(1)  ; y - q1
    S_FFMA_R            R29, R29, R124, R123, CTRL_ALU(1)  ; q2 bits
    S_PRMT_I            R112, R112, 0x0040, R113, CTRL_ALU(1)
    S_PRMT_I            R114, R114, 0x0040, R115, CTRL_ALU(1)
    S_PRMT_I            R14, R112, 0x5410, R114, CTRL_ALU(1)
    S_FADD_I            R112, R22, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R116, R112, 0xcb400000, CTRL_ALU(1)  ; q1
    S_FFMA_R            R22, R116, R125, R22, CTRL_ALU(1)  ; y - q1
    S_FFMA_R            R22, R22, R124, R123, CTRL_ALU(1)  ; q2 bits
    S_FADD_I            R113, R30, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R116, R113, 0xcb400000, CTRL_ALU(1)  ; q1
    S_FFMA_R            R30, R116, R125, R30, CTRL_ALU(1)  ; y - q1
    S_FFMA_R            R30, R30, R124, R123, CTRL_ALU(1)  ; q2 bits
    S_FADD_I            R114, R23, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R116, R114, 0xcb400000, CTRL_ALU(1)  ; q1
    S_FFMA_R            R23, R116, R125, R23, CTRL_ALU(1)  ; y - q1
    S_FFMA_R            R23, R23, R124, R123, CTRL_ALU(1)  ; q2 bits
    S_FADD_I            R115, R31, 0x4b400000, CTRL_ALU(1)
    S_FADD_I            R116, R115, 0xcb400000, CTRL_ALU(1)  ; q1
    S_FFMA_R            R31, R116, R125, R31, CTRL_ALU(1)  ; y - q1
    S_FFMA_R            R31, R31, R124, R123, CTRL_ALU(1)  ; q2 bits
    S_PRMT_I            R112, R112, 0x0040, R113, CTRL_ALU(1)
    S_PRMT_I            R114, R114, 0x0040, R115, CTRL_ALU(1)
    S_PRMT_I            R15, R112, 0x5410, R114, CTRL_ALU(1)
    S_PRMT_I            R16, R16, 0x0040, R24, CTRL_ALU(1)
    S_PRMT_I            R17, R17, 0x0040, R25, CTRL_ALU(1)
    S_PRMT_I            R116, R16, 0x5410, R17, CTRL_ALU(1)
    S_PRMT_I            R18, R18, 0x0040, R26, CTRL_ALU(1)
    S_PRMT_I            R19, R19, 0x0040, R27, CTRL_ALU(1)
    S_PRMT_I            R117, R18, 0x5410, R19, CTRL_ALU(1)
    S_PRMT_I            R20, R20, 0x0040, R28, CTRL_ALU(1)
    S_PRMT_I            R21, R21, 0x0040, R29, CTRL_ALU(1)
    S_PRMT_I            R118, R20, 0x5410, R21, CTRL_ALU(1)
    S_PRMT_I            R22, R22, 0x0040, R30, CTRL_ALU(1)
    S_PRMT_I            R23, R23, 0x0040, R31, CTRL_ALU(1)
    S_PRMT_I            R119, R22, 0x5410, R23, CTRL_ALU(1)
    S_IMAD_I            R59, R0, 16, RZ, CTRL_ALU(1)  ; smem x dst = t*16
    S_SHF_R_U32_I       R60, R0, 1, CTRL_ALU(4)
    S_IMAD_I            R60, R60, 4, RZ, CTRL_ALU(5)  ; b*4
    S_STS_128           R59, 0, R12, CTRL_ALU(1)
    S_STS_128           R59, 2048, R116, CTRL_ALU(1)
    S_STS               R60, 4096, R62, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IMAD_I            R63, R10, 32, RZ, CTRL_ALU(1)
    S_IMAD_I            R60, R10, 4, RZ, CTRL_ALU(5)
    S_LDS_128           R16, R63, 0,    CTRL_WR(4, 1)  ; (bar 4)
    S_LDS_128           R20, R63, 16,   CTRL_WR(4, 1)
    S_LDS_128           R24, R63, 1024, CTRL_WR(4, 1)
    S_LDS_128           R28, R63, 1040, CTRL_WR(4, 1)
    S_LDS               R32, R60, 4096, CTRL_WR(4, 1)
    S_LDS               R33, R60, 4224, CTRL_WR(4, 1)
    S_NOP               CTRL_WAIT(20, 1)
    S_LDS_128           R4, R63, 2048, CTRL_WR(4, 1)
    S_LDS_128           R40, R63, 3072, CTRL_WR(4, 1)
    S_LDS_128           R8, R63, 2064, CTRL_WR(4, 1)
    S_LDS_128           R44, R63, 3088, CTRL_WR(4, 1)
    S_SHF_R_U32_HI_R    R59, R48, R65, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R61, R48, R67, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R60, R49, R64, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R62, R49, R66, CTRL_ALU(1)
    S_LOP3_I            R120, R68, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R0, R72, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_LOP3_3I           R60, R60, 0x30, R39, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R62, R62, 0x30, R39, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_LOP3_3I           R59, R59, 0xf, R60, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R61, R61, 0xf, R62, 0xea, CTRL_ALU(1)
    S_F16_TO_F32_H0     R60, R64, CTRL_ALU(1)
    S_F16_TO_F32_H0     R62, R66, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_FADD_I            R59, R59, 0xcb000020, CTRL_ALU(1)
    S_FADD_I            R61, R61, 0xcb000020, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_FMUL_R            R59, R60, R59, CTRL_ALU(1)
    S_FMUL_R            R61, R62, R61, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_FMUL_R            R59, R59, R32, CTRL_ALU(1)
    S_FMUL_R            R61, R61, R33, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R68, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R72, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R120, R69, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R16, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R24, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R4, RZ, CTRL_WAIT(16, 1)
    S_IDP4A_S8          R62, R2, R40, RZ, CTRL_WAIT(16, 1)
    S_LOP3_I            R0, R73, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R17, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R25, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R5, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R41, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R69, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R73, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R120, R70, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R18, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R26, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R6, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R42, R62, CTRL_ALU(1)
    S_LOP3_I            R0, R74, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R19, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R27, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R7, R60, CTRL_ALU(1)
    S_LDS_128           R4, R63, 2048, CTRL_WR(4, 1)
    S_IDP4A_S8          R62, R14, R43, R62, CTRL_ALU(1)
    S_LDS_128           R40, R63, 3072, CTRL_WR(4, 1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R70, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R74, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R120, R71, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R20, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R28, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R8, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R44, R62, CTRL_ALU(1)
    S_LOP3_I            R0, R75, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R21, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R29, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R9, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R45, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R71, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R75, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_LOP3_I            R120, R80, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R0, R84, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R22, R12, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R30, R13, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R10, R60, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R80, 1, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R23, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R31, R13, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R46, R62, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R84, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R11, R60, CTRL_ALU(1)
    S_LDS_128           R8, R63, 2064, CTRL_WR(4, 1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_LOP3_I            R120, R81, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R47, R62, CTRL_ALU(1)
    S_LDS_128           R44, R63, 3088, CTRL_WR(4, 1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_LOP3_I            R0, R85, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_IMAD_I            R12, R12, 254, R60, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R60, R49, R76, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 254, R62, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R62, R49, R78, CTRL_ALU(1)
    S_LOP3_3I           R60, R60, 0x30, R39, 0xea, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_I2F_S32           R12, R12, CTRL_ALU(1)
    S_I2F_S32           R13, R13, CTRL_ALU(1)
    S_LOP3_3I           R62, R62, 0x30, R39, 0xea, CTRL_ALU(1)
    S_FMUL_R            R112, R59, R12, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R59, R48, R77, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R16, RZ, CTRL_ALU(1)
    S_FFMA_R            R112, R61, R13, R112, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R61, R48, R79, CTRL_ALU(1)
    S_LOP3_3I           R59, R59, 0xf, R60, 0xea, CTRL_ALU(1)
    S_F16_TO_F32_H0     R60, R76, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R24, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R17, R12, CTRL_ALU(1)
    S_LOP3_3I           R61, R61, 0xf, R62, 0xea, CTRL_ALU(1)
    S_FADD_I            R59, R59, 0xcb000020, CTRL_ALU(1)
    S_F16_TO_F32_H0     R62, R78, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R25, R13, CTRL_ALU(1)
    S_FADD_I            R61, R61, 0xcb000020, CTRL_ALU(1)
    S_FMUL_R            R59, R60, R59, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R4, RZ, CTRL_WAIT(16, 1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R81, 1, CTRL_ALU(1)
    S_FMUL_R            R61, R62, R61, CTRL_ALU(1)
    S_FMUL_R            R59, R59, R32, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R40, RZ, CTRL_WAIT(16, 1)
    S_IDP4A_S8          R60, R124, R5, R60, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_FMUL_R            R61, R61, R33, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R41, R62, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R85, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_LOP3_I            R120, R82, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R18, R12, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R6, R60, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R26, R13, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R42, R62, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R19, R12, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R7, R60, CTRL_ALU(1)
    S_LOP3_I            R0, R86, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R27, R13, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R43, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R82, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R86, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R120, R83, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R20, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R28, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R8, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R44, R62, CTRL_ALU(1)
    S_LOP3_I            R0, R87, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R21, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R29, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R9, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R45, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R83, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R87, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R22, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R30, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R10, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R46, R62, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R23, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R31, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R11, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R47, R62, CTRL_ALU(1)
    S_IMAD_I            R12, R12, 254, R60, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 254, R62, CTRL_ALU(1)
    S_I2F_S32           R12, R12, CTRL_ALU(1)
    S_I2F_S32           R13, R13, CTRL_ALU(1)
    S_FMUL_R            R113, R59, R12, CTRL_ALU(1)
    S_FFMA_R            R113, R61, R13, R113, CTRL_ALU(1)
    S_LDG_E_64          R64,   R50, 2176,       CTRL_WR(2, 1)
    S_LDG_E_64          R66, R50, 2720,   CTRL_WR(2, 1)
    S_LDG_E_64          R68, R52, 2176,       CTRL_WR(2, 1)
    S_LDG_E_64          R70, R52, 2184,     CTRL_WR(2, 1)
    S_LDG_E_64          R72, R52, 2720,   CTRL_WR(2, 1)
    S_LDG_E_64          R74, R52, 2728,  CTRL_WR(2, 1)
    S_LDG_E_64          R76,   R54, 2176,       CTRL_WR(2, 1)
    S_LDG_E_64          R78, R54, 2720,   CTRL_WR(2, 1)
    S_LDG_E_64          R80, R56, 2176,       CTRL_WR(2, 1)
    S_LDG_E_64          R82, R56, 2184,     CTRL_WR(2, 1)
    S_LDG_E_64          R84, R56, 2720,   CTRL_WR(2, 1)
    S_LDG_E_64          R86, R56, 2728,  CTRL_WR(2, 1)
    S_NOP               CTRL_WAIT(8, 1)
    S_LDS_128           R4, R63, 2048, CTRL_WR(4, 1)
    S_LDS_128           R40, R63, 3072, CTRL_WR(4, 1)
    S_LDS_128           R8, R63, 2064, CTRL_WR(4, 1)
    S_LDS_128           R44, R63, 3088, CTRL_WR(4, 1)
    S_SHF_R_U32_HI_R    R59, R48, R89, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R61, R48, R91, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R60, R49, R88, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R62, R49, R90, CTRL_ALU(1)
    S_LOP3_I            R120, R92, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R0, R96, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_LOP3_3I           R60, R60, 0x30, R39, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R62, R62, 0x30, R39, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_LOP3_3I           R59, R59, 0xf, R60, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R61, R61, 0xf, R62, 0xea, CTRL_ALU(1)
    S_F16_TO_F32_H0     R60, R88, CTRL_ALU(1)
    S_F16_TO_F32_H0     R62, R90, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_FADD_I            R59, R59, 0xcb000020, CTRL_ALU(1)
    S_FADD_I            R61, R61, 0xcb000020, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_FMUL_R            R59, R60, R59, CTRL_ALU(1)
    S_FMUL_R            R61, R62, R61, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_FMUL_R            R59, R59, R32, CTRL_ALU(1)
    S_FMUL_R            R61, R61, R33, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R92, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R96, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R120, R93, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R16, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R24, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R4, RZ, CTRL_WAIT(16, 1)
    S_IDP4A_S8          R62, R2, R40, RZ, CTRL_WAIT(16, 1)
    S_LOP3_I            R0, R97, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R17, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R25, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R5, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R41, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R93, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R97, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R120, R94, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R18, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R26, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R6, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R42, R62, CTRL_ALU(1)
    S_LOP3_I            R0, R98, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R19, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R27, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R7, R60, CTRL_ALU(1)
    S_LDS_128           R4, R63, 2048, CTRL_WR(4, 1)
    S_IDP4A_S8          R62, R14, R43, R62, CTRL_ALU(1)
    S_LDS_128           R40, R63, 3072, CTRL_WR(4, 1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R94, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R98, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R120, R95, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R20, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R28, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R8, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R44, R62, CTRL_ALU(1)
    S_LOP3_I            R0, R99, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R21, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R29, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R9, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R45, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R95, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R99, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_LOP3_I            R120, R104, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R0, R108, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R22, R12, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R30, R13, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R10, R60, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R104, 1, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R23, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R31, R13, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R46, R62, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R108, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R11, R60, CTRL_ALU(1)
    S_LDS_128           R8, R63, 2064, CTRL_WR(4, 1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_LOP3_I            R120, R105, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R47, R62, CTRL_ALU(1)
    S_LDS_128           R44, R63, 3088, CTRL_WR(4, 1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_LOP3_I            R0, R109, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_IMAD_I            R12, R12, 254, R60, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R60, R49, R100, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 254, R62, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R62, R49, R102, CTRL_ALU(1)
    S_LOP3_3I           R60, R60, 0x30, R39, 0xea, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_I2F_S32           R12, R12, CTRL_ALU(1)
    S_I2F_S32           R13, R13, CTRL_ALU(1)
    S_LOP3_3I           R62, R62, 0x30, R39, 0xea, CTRL_ALU(1)
    S_FMUL_R            R114, R59, R12, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R59, R48, R101, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R16, RZ, CTRL_ALU(1)
    S_FFMA_R            R114, R61, R13, R114, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R61, R48, R103, CTRL_ALU(1)
    S_LOP3_3I           R59, R59, 0xf, R60, 0xea, CTRL_ALU(1)
    S_F16_TO_F32_H0     R60, R100, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R24, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R17, R12, CTRL_ALU(1)
    S_LOP3_3I           R61, R61, 0xf, R62, 0xea, CTRL_ALU(1)
    S_FADD_I            R59, R59, 0xcb000020, CTRL_ALU(1)
    S_F16_TO_F32_H0     R62, R102, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R25, R13, CTRL_ALU(1)
    S_FADD_I            R61, R61, 0xcb000020, CTRL_ALU(1)
    S_FMUL_R            R59, R60, R59, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R4, RZ, CTRL_WAIT(16, 1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R105, 1, CTRL_ALU(1)
    S_FMUL_R            R61, R62, R61, CTRL_ALU(1)
    S_FMUL_R            R59, R59, R32, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R40, RZ, CTRL_WAIT(16, 1)
    S_IDP4A_S8          R60, R124, R5, R60, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_FMUL_R            R61, R61, R33, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R41, R62, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R109, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_LOP3_I            R120, R106, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R18, R12, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R6, R60, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R26, R13, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R42, R62, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R19, R12, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R7, R60, CTRL_ALU(1)
    S_LOP3_I            R0, R110, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R27, R13, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R43, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R106, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R110, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R120, R107, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R20, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R28, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R8, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R44, R62, CTRL_ALU(1)
    S_LOP3_I            R0, R111, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R21, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R29, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R9, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R45, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R107, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R111, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R22, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R30, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R10, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R46, R62, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R23, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R31, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R11, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R47, R62, CTRL_ALU(1)
    S_IMAD_I            R12, R12, 254, R60, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 254, R62, CTRL_ALU(1)
    S_I2F_S32           R12, R12, CTRL_ALU(1)
    S_I2F_S32           R13, R13, CTRL_ALU(1)
    S_FMUL_R            R115, R59, R12, CTRL_ALU(1)
    S_FFMA_R            R115, R61, R13, R115, CTRL_ALU(1)
    S_LDG_E_64          R88,   R50, 3264,       CTRL_WR(3, 1)
    S_LDG_E_64          R90, R50, 3808,   CTRL_WR(3, 1)
    S_LDG_E_64          R92, R52, 3264,       CTRL_WR(3, 1)
    S_LDG_E_64          R94, R52, 3272,     CTRL_WR(3, 1)
    S_LDG_E_64          R96, R52, 3808,   CTRL_WR(3, 1)
    S_LDG_E_64          R98, R52, 3816,  CTRL_WR(3, 1)
    S_LDG_E_64          R100,   R54, 3264,       CTRL_WR(3, 1)
    S_LDG_E_64          R102, R54, 3808,   CTRL_WR(3, 1)
    S_LDG_E_64          R104, R56, 3264,       CTRL_WR(3, 1)
    S_LDG_E_64          R106, R56, 3272,     CTRL_WR(3, 1)
    S_LDG_E_64          R108, R56, 3808,   CTRL_WR(3, 1)
    S_LDG_E_64          R110, R56, 3816,  CTRL_WR(3, 1)
    S_NOP               CTRL_WAIT(4, 1)
    S_LDS_128           R4, R63, 2048, CTRL_WR(4, 1)
    S_LDS_128           R40, R63, 3072, CTRL_WR(4, 1)
    S_LDS_128           R8, R63, 2064, CTRL_WR(4, 1)
    S_LDS_128           R44, R63, 3088, CTRL_WR(4, 1)
    S_SHF_R_U32_HI_R    R59, R48, R65, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R61, R48, R67, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R60, R49, R64, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R62, R49, R66, CTRL_ALU(1)
    S_LOP3_I            R120, R68, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R0, R72, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_LOP3_3I           R60, R60, 0x30, R39, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R62, R62, 0x30, R39, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_LOP3_3I           R59, R59, 0xf, R60, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R61, R61, 0xf, R62, 0xea, CTRL_ALU(1)
    S_F16_TO_F32_H0     R60, R64, CTRL_ALU(1)
    S_F16_TO_F32_H0     R62, R66, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_FADD_I            R59, R59, 0xcb000020, CTRL_ALU(1)
    S_FADD_I            R61, R61, 0xcb000020, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_FMUL_R            R59, R60, R59, CTRL_ALU(1)
    S_FMUL_R            R61, R62, R61, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_FMUL_R            R59, R59, R32, CTRL_ALU(1)
    S_FMUL_R            R61, R61, R33, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R68, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R72, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R120, R69, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R16, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R24, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R4, RZ, CTRL_WAIT(16, 1)
    S_IDP4A_S8          R62, R2, R40, RZ, CTRL_WAIT(16, 1)
    S_LOP3_I            R0, R73, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R17, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R25, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R5, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R41, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R69, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R73, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R120, R70, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R18, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R26, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R6, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R42, R62, CTRL_ALU(1)
    S_LOP3_I            R0, R74, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R19, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R27, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R7, R60, CTRL_ALU(1)
    S_LDS_128           R4, R63, 2048, CTRL_WR(4, 1)
    S_IDP4A_S8          R62, R14, R43, R62, CTRL_ALU(1)
    S_LDS_128           R40, R63, 3072, CTRL_WR(4, 1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R70, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R74, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R120, R71, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R20, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R28, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R8, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R44, R62, CTRL_ALU(1)
    S_LOP3_I            R0, R75, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R21, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R29, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R9, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R45, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R71, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R75, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_LOP3_I            R120, R80, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R0, R84, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R22, R12, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R30, R13, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R10, R60, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R80, 1, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R23, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R31, R13, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R46, R62, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R84, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R11, R60, CTRL_ALU(1)
    S_LDS_128           R8, R63, 2064, CTRL_WR(4, 1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_LOP3_I            R120, R81, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R47, R62, CTRL_ALU(1)
    S_LDS_128           R44, R63, 3088, CTRL_WR(4, 1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_LOP3_I            R0, R85, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_IMAD_I            R12, R12, 254, R60, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R60, R49, R76, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 254, R62, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R62, R49, R78, CTRL_ALU(1)
    S_LOP3_3I           R60, R60, 0x30, R39, 0xea, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_I2F_S32           R12, R12, CTRL_ALU(1)
    S_I2F_S32           R13, R13, CTRL_ALU(1)
    S_LOP3_3I           R62, R62, 0x30, R39, 0xea, CTRL_ALU(1)
    S_FMUL_R            R116, R59, R12, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R59, R48, R77, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R16, RZ, CTRL_ALU(1)
    S_FFMA_R            R116, R61, R13, R116, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R61, R48, R79, CTRL_ALU(1)
    S_LOP3_3I           R59, R59, 0xf, R60, 0xea, CTRL_ALU(1)
    S_F16_TO_F32_H0     R60, R76, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R24, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R17, R12, CTRL_ALU(1)
    S_LOP3_3I           R61, R61, 0xf, R62, 0xea, CTRL_ALU(1)
    S_FADD_I            R59, R59, 0xcb000020, CTRL_ALU(1)
    S_F16_TO_F32_H0     R62, R78, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R25, R13, CTRL_ALU(1)
    S_FADD_I            R61, R61, 0xcb000020, CTRL_ALU(1)
    S_FMUL_R            R59, R60, R59, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R4, RZ, CTRL_WAIT(16, 1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R81, 1, CTRL_ALU(1)
    S_FMUL_R            R61, R62, R61, CTRL_ALU(1)
    S_FMUL_R            R59, R59, R32, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R40, RZ, CTRL_WAIT(16, 1)
    S_IDP4A_S8          R60, R124, R5, R60, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_FMUL_R            R61, R61, R33, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R41, R62, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R85, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_LOP3_I            R120, R82, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R18, R12, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R6, R60, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R26, R13, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R42, R62, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R19, R12, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R7, R60, CTRL_ALU(1)
    S_LOP3_I            R0, R86, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R27, R13, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R43, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R82, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R86, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R120, R83, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R20, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R28, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R8, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R44, R62, CTRL_ALU(1)
    S_LOP3_I            R0, R87, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R21, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R29, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R9, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R45, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R83, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R87, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R22, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R30, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R10, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R46, R62, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R23, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R31, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R11, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R47, R62, CTRL_ALU(1)
    S_IMAD_I            R12, R12, 254, R60, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 254, R62, CTRL_ALU(1)
    S_I2F_S32           R12, R12, CTRL_ALU(1)
    S_I2F_S32           R13, R13, CTRL_ALU(1)
    S_FMUL_R            R117, R59, R12, CTRL_ALU(1)
    S_FFMA_R            R117, R61, R13, R117, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(8, 1)
    S_LDS_128           R4, R63, 2048, CTRL_WR(4, 1)
    S_LDS_128           R40, R63, 3072, CTRL_WR(4, 1)
    S_LDS_128           R8, R63, 2064, CTRL_WR(4, 1)
    S_LDS_128           R44, R63, 3088, CTRL_WR(4, 1)
    S_SHF_R_U32_HI_R    R59, R48, R89, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R61, R48, R91, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R60, R49, R88, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R62, R49, R90, CTRL_ALU(1)
    S_LOP3_I            R120, R92, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R0, R96, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_LOP3_3I           R60, R60, 0x30, R39, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R62, R62, 0x30, R39, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_LOP3_3I           R59, R59, 0xf, R60, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R61, R61, 0xf, R62, 0xea, CTRL_ALU(1)
    S_F16_TO_F32_H0     R60, R88, CTRL_ALU(1)
    S_F16_TO_F32_H0     R62, R90, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_FADD_I            R59, R59, 0xcb000020, CTRL_ALU(1)
    S_FADD_I            R61, R61, 0xcb000020, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_FMUL_R            R59, R60, R59, CTRL_ALU(1)
    S_FMUL_R            R61, R62, R61, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_FMUL_R            R59, R59, R32, CTRL_ALU(1)
    S_FMUL_R            R61, R61, R33, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R92, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R96, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R120, R93, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R16, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R24, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R4, RZ, CTRL_WAIT(16, 1)
    S_IDP4A_S8          R62, R2, R40, RZ, CTRL_WAIT(16, 1)
    S_LOP3_I            R0, R97, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R17, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R25, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R5, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R41, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R93, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R97, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R120, R94, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R18, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R26, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R6, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R42, R62, CTRL_ALU(1)
    S_LOP3_I            R0, R98, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R19, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R27, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R7, R60, CTRL_ALU(1)
    S_LDS_128           R4, R63, 2048, CTRL_WR(4, 1)
    S_IDP4A_S8          R62, R14, R43, R62, CTRL_ALU(1)
    S_LDS_128           R40, R63, 3072, CTRL_WR(4, 1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R94, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R98, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R120, R95, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R20, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R28, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R8, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R44, R62, CTRL_ALU(1)
    S_LOP3_I            R0, R99, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R21, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R29, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R9, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R45, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R95, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R99, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_LOP3_I            R120, R104, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R0, R108, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R22, R12, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R30, R13, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R10, R60, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R104, 1, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R23, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R31, R13, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R46, R62, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R108, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R11, R60, CTRL_ALU(1)
    S_LDS_128           R8, R63, 2064, CTRL_WR(4, 1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_LOP3_I            R120, R105, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R47, R62, CTRL_ALU(1)
    S_LDS_128           R44, R63, 3088, CTRL_WR(4, 1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_LOP3_I            R0, R109, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_IMAD_I            R12, R12, 254, R60, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R60, R49, R100, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 254, R62, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R62, R49, R102, CTRL_ALU(1)
    S_LOP3_3I           R60, R60, 0x30, R39, 0xea, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_I2F_S32           R12, R12, CTRL_ALU(1)
    S_I2F_S32           R13, R13, CTRL_ALU(1)
    S_LOP3_3I           R62, R62, 0x30, R39, 0xea, CTRL_ALU(1)
    S_FMUL_R            R118, R59, R12, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R59, R48, R101, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R16, RZ, CTRL_ALU(1)
    S_FFMA_R            R118, R61, R13, R118, CTRL_ALU(1)
    S_SHF_R_U32_HI_R    R61, R48, R103, CTRL_ALU(1)
    S_LOP3_3I           R59, R59, 0xf, R60, 0xea, CTRL_ALU(1)
    S_F16_TO_F32_H0     R60, R100, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R24, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R17, R12, CTRL_ALU(1)
    S_LOP3_3I           R61, R61, 0xf, R62, 0xea, CTRL_ALU(1)
    S_FADD_I            R59, R59, 0xcb000020, CTRL_ALU(1)
    S_F16_TO_F32_H0     R62, R102, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R25, R13, CTRL_ALU(1)
    S_FADD_I            R61, R61, 0xcb000020, CTRL_ALU(1)
    S_FMUL_R            R59, R60, R59, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R4, RZ, CTRL_WAIT(16, 1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R105, 1, CTRL_ALU(1)
    S_FMUL_R            R61, R62, R61, CTRL_ALU(1)
    S_FMUL_R            R59, R59, R32, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R40, RZ, CTRL_WAIT(16, 1)
    S_IDP4A_S8          R60, R124, R5, R60, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_FMUL_R            R61, R61, R33, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R41, R62, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R109, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_LOP3_I            R120, R106, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R18, R12, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R6, R60, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R26, R13, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R42, R62, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R19, R12, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R7, R60, CTRL_ALU(1)
    S_LOP3_I            R0, R110, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R27, R13, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R43, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R106, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R110, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_LOP3_I            R120, R107, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R20, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R28, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R8, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R44, R62, CTRL_ALU(1)
    S_LOP3_I            R0, R111, 0x77777777, LOP3_AND, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R21, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R29, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R9, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R45, R62, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R34, R120, R35, CTRL_ALU(1)
    S_PRMT_R            R2, R34, R0, R35, CTRL_ALU(1)
    S_PRMT_R            R123, R36, R120, R37, CTRL_ALU(1)
    S_PRMT_R            R3, R36, R0, R37, CTRL_ALU(1)
    S_PRMT_R            R124, R34, R121, R35, CTRL_ALU(1)
    S_PRMT_R            R14, R34, R1, R35, CTRL_ALU(1)
    S_PRMT_R            R125, R36, R121, R37, CTRL_ALU(1)
    S_PRMT_R            R15, R36, R1, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       R120, R107, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R111, 1, CTRL_ALU(1)
    S_LOP3_3I           R120, R120, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_LOP3_3I           R0, R0, 0x44444444, R38, 0xea, CTRL_ALU(1)
    S_SHF_R_U32_I       R121, R120, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R1, R0, 16, CTRL_ALU(1)
    S_PRMT_R            R122, R122, R120, R123, CTRL_ALU(1)
    S_PRMT_R            R2, R2, R0, R3, CTRL_ALU(1)
    S_PRMT_R            R124, R124, R121, R125, CTRL_ALU(1)
    S_PRMT_R            R14, R14, R1, R15, CTRL_ALU(1)
    S_IDP4A_S8          R12, R122, R22, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R2, R30, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R122, R10, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R2, R46, R62, CTRL_ALU(1)
    S_IDP4A_S8          R12, R124, R23, R12, CTRL_ALU(1)
    S_IDP4A_S8          R13, R14, R31, R13, CTRL_ALU(1)
    S_IDP4A_S8          R60, R124, R11, R60, CTRL_ALU(1)
    S_IDP4A_S8          R62, R14, R47, R62, CTRL_ALU(1)
    S_IMAD_I            R12, R12, 254, R60, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 254, R62, CTRL_ALU(1)
    S_I2F_S32           R12, R12, CTRL_ALU(1)
    S_I2F_S32           R13, R13, CTRL_ALU(1)
    S_FMUL_R            R119, R59, R12, CTRL_ALU(1)
    S_FFMA_R            R119, R61, R13, R119, CTRL_ALU(1)
    S_SHFL_BFLY         R120, R112, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R121, R113, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R122, R114, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R123, R115, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R124, R116, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R125, R117, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R12, R118, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R13, R119, 16, CTRL_WR(0, 1)
    S_FADD_R            R112, R112, R120, CTRL_WAIT(1, 1)
    S_FADD_R            R113, R113, R121, CTRL_ALU(1)
    S_FADD_R            R114, R114, R122, CTRL_ALU(1)
    S_FADD_R            R115, R115, R123, CTRL_ALU(1)
    S_FADD_R            R116, R116, R124, CTRL_ALU(1)
    S_FADD_R            R117, R117, R125, CTRL_ALU(1)
    S_FADD_R            R118, R118, R12, CTRL_ALU(1)
    S_FADD_R            R119, R119, R13, CTRL_ALU(1)
    S_SHFL_BFLY         R120, R112, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R121, R113, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R122, R114, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R123, R115, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R124, R116, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R125, R117, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R12, R118, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R13, R119, 8, CTRL_WR(0, 1)
    S_FADD_R            R112, R112, R120, CTRL_WAIT(1, 1)
    S_FADD_R            R113, R113, R121, CTRL_ALU(1)
    S_FADD_R            R114, R114, R122, CTRL_ALU(1)
    S_FADD_R            R115, R115, R123, CTRL_ALU(1)
    S_FADD_R            R116, R116, R124, CTRL_ALU(1)
    S_FADD_R            R117, R117, R125, CTRL_ALU(1)
    S_FADD_R            R118, R118, R12, CTRL_ALU(1)
    S_FADD_R            R119, R119, R13, CTRL_ALU(1)
    S_SHFL_BFLY         R120, R112, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R121, R113, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R122, R114, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R123, R115, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R124, R116, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R125, R117, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R12, R118, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R13, R119, 4, CTRL_WR(0, 1)
    S_FADD_R            R112, R112, R120, CTRL_WAIT(1, 1)
    S_FADD_R            R113, R113, R121, CTRL_ALU(1)
    S_FADD_R            R114, R114, R122, CTRL_ALU(1)
    S_FADD_R            R115, R115, R123, CTRL_ALU(1)
    S_FADD_R            R116, R116, R124, CTRL_ALU(1)
    S_FADD_R            R117, R117, R125, CTRL_ALU(1)
    S_FADD_R            R118, R118, R12, CTRL_ALU(1)
    S_FADD_R            R119, R119, R13, CTRL_ALU(1)
    S_SHFL_BFLY         R120, R112, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R121, R113, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R122, R114, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R123, R115, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R124, R116, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R125, R117, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R12, R118, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R13, R119, 2, CTRL_WR(0, 1)
    S_FADD_R            R112, R112, R120, CTRL_WAIT(1, 1)
    S_FADD_R            R113, R113, R121, CTRL_ALU(1)
    S_FADD_R            R114, R114, R122, CTRL_ALU(1)
    S_FADD_R            R115, R115, R123, CTRL_ALU(1)
    S_FADD_R            R116, R116, R124, CTRL_ALU(1)
    S_FADD_R            R117, R117, R125, CTRL_ALU(1)
    S_FADD_R            R118, R118, R12, CTRL_ALU(1)
    S_FADD_R            R119, R119, R13, CTRL_ALU(1)
    S_SHFL_BFLY         R120, R112, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R121, R113, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R122, R114, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R123, R115, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R124, R116, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R125, R117, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R12, R118, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R13, R119, 1, CTRL_WR(0, 1)
    S_FADD_R            R112, R112, R120, CTRL_WAIT(1, 1)
    S_FADD_R            R113, R113, R121, CTRL_ALU(1)
    S_FADD_R            R114, R114, R122, CTRL_ALU(1)
    S_FADD_R            R115, R115, R123, CTRL_ALU(1)
    S_FADD_R            R116, R116, R124, CTRL_ALU(1)
    S_FADD_R            R117, R117, R125, CTRL_ALU(1)
    S_FADD_R            R118, R118, R12, CTRL_ALU(1)
    S_FADD_R            R119, R119, R13, CTRL_ALU(1)
    S_FMUL_I            R120, R112, F32_NEG_LOG2E, CTRL_ALU(5), PRED_P2
    S_MUFU              MUFU_EX2, R120, R120, CTRL_WR(0, 1), PRED_P2
    S_FADD_I            R120, R120, F32_ONE, CTRL_WAIT(1, 5), PRED_P2
    S_MUFU              MUFU_RCP, R120, R120, CTRL_WR(0, 1), PRED_P2
    S_FMUL_R            R112, R112, R120, CTRL_WAIT(1, 5), PRED_P2
    S_FMUL_R            R120, R112, R113, CTRL_ALU(5), PRED_P2
    S_FMUL_I            R121, R114, F32_NEG_LOG2E, CTRL_ALU(5), PRED_P2
    S_MUFU              MUFU_EX2, R121, R121, CTRL_WR(0, 1), PRED_P2
    S_FADD_I            R121, R121, F32_ONE, CTRL_WAIT(1, 5), PRED_P2
    S_MUFU              MUFU_RCP, R121, R121, CTRL_WR(0, 1), PRED_P2
    S_FMUL_R            R114, R114, R121, CTRL_WAIT(1, 5), PRED_P2
    S_FMUL_R            R121, R114, R115, CTRL_ALU(5), PRED_P2
    S_FMUL_I            R122, R116, F32_NEG_LOG2E, CTRL_ALU(5), PRED_P2
    S_MUFU              MUFU_EX2, R122, R122, CTRL_WR(0, 1), PRED_P2
    S_FADD_I            R122, R122, F32_ONE, CTRL_WAIT(1, 5), PRED_P2
    S_MUFU              MUFU_RCP, R122, R122, CTRL_WR(0, 1), PRED_P2
    S_FMUL_R            R116, R116, R122, CTRL_WAIT(1, 5), PRED_P2
    S_FMUL_R            R122, R116, R117, CTRL_ALU(5), PRED_P2
    S_FMUL_I            R123, R118, F32_NEG_LOG2E, CTRL_ALU(5), PRED_P2
    S_MUFU              MUFU_EX2, R123, R123, CTRL_WR(0, 1), PRED_P2
    S_FADD_I            R123, R123, F32_ONE, CTRL_WAIT(1, 5), PRED_P2
    S_MUFU              MUFU_RCP, R123, R123, CTRL_WR(0, 1), PRED_P2
    S_FMUL_R            R118, R118, R123, CTRL_WAIT(1, 5), PRED_P2
    S_FMUL_R            R123, R118, R119, CTRL_ALU(5), PRED_P2
    S_MOV_C0            R40, 0x178, CTRL_ALU(1)
    S_MOV_C0            R41, 0x17c, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R124, R58, 4, R40, CTRL_ALU(5)
    S_STG_E_128         R124, 0, R120, CTRL_RD(0, 1), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(1, 5) ; SM120 frees registers at EXIT: wait for the store read
    FINISH

; ============================================================================
; 8c. k_hc_down_inj_q8  (Q8_0, K == 8192, batch <= 2)
;    Rows [0, hc_lr) -> y_lo[t*hc_lr + row], rows [hc_lr, hc_lr+4) -> y_inj[t*4 + row-hc_lr]
;    (down and inject are consecutive rows of one hc_*_down_inject tensor).
;    CTA = 4 rows x both tokens; warp w (0..15) owns chunks w and w+16
;    (chunk = 256 elems = 8 Q8_0 blocks = 272 B). All 40 loads per lane issue
;    up front; each weight is decoded once and used for both tokens.
;    grid = ((hc_lr + 4) / 4, 1, 1), block = 512, regs = 112, shmem = 0x400
;    c0[0x160] u64 w_va (row 0)   c0[0x168] u64 x_va [batch, 8192] f32
;    c0[0x170] u64 y_lo_va        c0[0x178] u64 y_inj_va
;    c0[0x180] u32 row_stride     c0[0x184] u32 batch   c0[0x188] u32 hc_lr
; ============================================================================
KERNEL k_hc_down_inj_q8
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R12, 0x168, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R13, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x180, CTRL_ALU(1)         ; row_stride
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(1)
    S_MOV_I             R5, 0x80808080, CTRL_ALU(4)

    S_SHF_R_U32_I       R8, R0, 5, CTRL_WAIT(3, 6)      ; warp (wait tid + ctaid)
    S_LOP3_I            R9, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_SHF_R_U32_I       R50, R9, 2, CTRL_ALU(6)         ; blk
    S_LOP3_I            R51, R9, 3, LOP3_AND, CTRL_ALU(6) ; sub
    S_LOP3_I            R52, R50, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R52, 0, CTRL_ALU(1) ; P4 = odd blk (qs 4-aligned)
    S_IMAD_I            R50, R50, 34, RZ, CTRL_ALU(6)   ; off_d = blk*34
    S_IMAD_I            R51, R51, 8, R50, CTRL_ALU(6)
    S_IADD3_I           R51, R51, 2, RZ, CTRL_ALU(6)
    S_LOP3_I            R51, R51, 0xfffffffc, LOP3_AND, CTRL_ALU(1) ; off_q

    ; P = w + (cta*4) * row_stride + warp*272
    S_SHL_I             R53, R1, 2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R6, R53, R14, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R8, 272, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R50, 1, R6, CTRL_ALU(1)    ; Pd
    S_IMAD_WIDE_U32_I   R6, R51, 1, R6, CTRL_ALU(1)     ; Pq
    ; Px = x + warp*1024 + lane*32
    S_IMAD_WIDE_U32_I   R12, R8, 1024, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R9, 32, R12, CTRL_ALU(6)

    S_LDG_E_128         R16, R12, 0, CTRL_WR(1, 1)
    S_LDG_E_128         R20, R12, 16, CTRL_WR(1, 1)
    S_LDG_E_128         R24, R12, 16384, CTRL_WR(1, 1)
    S_LDG_E_128         R28, R12, 16400, CTRL_WR(1, 1)
    S_LDG_E_128         R32, R12, 32768, CTRL_WR(1, 1)
    S_LDG_E_128         R36, R12, 32784, CTRL_WR(1, 1)
    S_LDG_E_128         R40, R12, 49152, CTRL_WR(1, 1)
    S_LDG_E_128         R44, R12, 49168, CTRL_WR(1, 1)
    S_LDG_E             R64, R6, 0*8704 + 0*4352, CTRL_WR(1, 1)
    S_LDG_E             R65, R6, 0*8704 + 0*4352 + 4, CTRL_WR(1, 1)
    S_LDG_E             R66, R6, 0*8704 + 0*4352 + 8, CTRL_WR(1, 1), PRED_NP4
    S_LDG_E_U16         R67, R10, 0*8704 + 0*4352, CTRL_WR(1, 1)
    S_LDG_E             R68, R6, 1*8704 + 0*4352, CTRL_WR(1, 1)
    S_LDG_E             R69, R6, 1*8704 + 0*4352 + 4, CTRL_WR(1, 1)
    S_LDG_E             R70, R6, 1*8704 + 0*4352 + 8, CTRL_WR(1, 1), PRED_NP4
    S_LDG_E_U16         R71, R10, 1*8704 + 0*4352, CTRL_WR(1, 1)
    S_LDG_E             R72, R6, 2*8704 + 0*4352, CTRL_WR(1, 1)
    S_LDG_E             R73, R6, 2*8704 + 0*4352 + 4, CTRL_WR(1, 1)
    S_LDG_E             R74, R6, 2*8704 + 0*4352 + 8, CTRL_WR(1, 1), PRED_NP4
    S_LDG_E_U16         R75, R10, 2*8704 + 0*4352, CTRL_WR(1, 1)
    S_LDG_E             R76, R6, 3*8704 + 0*4352, CTRL_WR(1, 1)
    S_LDG_E             R77, R6, 3*8704 + 0*4352 + 4, CTRL_WR(1, 1)
    S_LDG_E             R78, R6, 3*8704 + 0*4352 + 8, CTRL_WR(1, 1), PRED_NP4
    S_LDG_E_U16         R79, R10, 3*8704 + 0*4352, CTRL_WR(1, 1)
    S_LDG_E             R80, R6, 0*8704 + 1*4352, CTRL_WR(1, 1)
    S_LDG_E             R81, R6, 0*8704 + 1*4352 + 4, CTRL_WR(1, 1)
    S_LDG_E             R82, R6, 0*8704 + 1*4352 + 8, CTRL_WR(1, 1), PRED_NP4
    S_LDG_E_U16         R83, R10, 0*8704 + 1*4352, CTRL_WR(1, 1)
    S_LDG_E             R84, R6, 1*8704 + 1*4352, CTRL_WR(1, 1)
    S_LDG_E             R85, R6, 1*8704 + 1*4352 + 4, CTRL_WR(1, 1)
    S_LDG_E             R86, R6, 1*8704 + 1*4352 + 8, CTRL_WR(1, 1), PRED_NP4
    S_LDG_E_U16         R87, R10, 1*8704 + 1*4352, CTRL_WR(1, 1)
    S_LDG_E             R88, R6, 2*8704 + 1*4352, CTRL_WR(1, 1)
    S_LDG_E             R89, R6, 2*8704 + 1*4352 + 4, CTRL_WR(1, 1)
    S_LDG_E             R90, R6, 2*8704 + 1*4352 + 8, CTRL_WR(1, 1), PRED_NP4
    S_LDG_E_U16         R91, R10, 2*8704 + 1*4352, CTRL_WR(1, 1)
    S_LDG_E             R92, R6, 3*8704 + 1*4352, CTRL_WR(1, 1)
    S_LDG_E             R93, R6, 3*8704 + 1*4352 + 4, CTRL_WR(1, 1)
    S_LDG_E             R94, R6, 3*8704 + 1*4352 + 8, CTRL_WR(1, 1), PRED_NP4
    S_LDG_E_U16         R95, R10, 3*8704 + 1*4352, CTRL_WR(1, 1)
    S_MOV_I             R96, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R97, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R98, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R99, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R100, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R101, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R102, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R103, F32_ZERO, CTRL_ALU(1)
    ; ---- chunk j=0, row 0
    S_F16_TO_F32_H0     R60, R67, CTRL_WAIT(2, 1)
    S_SHF_R_U32_2R      R64, R64, 16, R65, CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      R65, R65, 16, R66, CTRL_ALU(4), PRED_NP4
    S_LOP3_R            R56, R64, R5, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R57, R65, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R58, R56, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R57, 16, CTRL_ALU(1)
    S_LOP3_3I           R48, R56, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R49, R56, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R50, R58, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R51, R58, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R52, R57, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R53, R57, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R54, R59, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R59, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R48, R48, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R49, R49, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R50, R50, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R51, R51, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R52, R52, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R53, R53, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R61, R48, R16, CTRL_ALU(1)
    S_FMUL_R            R62, R49, R17, CTRL_ALU(4)
    S_FFMA_R            R61, R50, R18, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R51, R19, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R52, R20, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R53, R21, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R54, R22, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R55, R23, R62, CTRL_ALU(4)
    S_FADD_R            R61, R61, R62, CTRL_ALU(4)
    S_FFMA_R            R96, R61, R60, R96, CTRL_ALU(4)
    S_FMUL_R            R61, R48, R32, CTRL_ALU(1)
    S_FMUL_R            R62, R49, R33, CTRL_ALU(4)
    S_FFMA_R            R61, R50, R34, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R51, R35, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R52, R36, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R53, R37, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R54, R38, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R55, R39, R62, CTRL_ALU(4)
    S_FADD_R            R61, R61, R62, CTRL_ALU(4)
    S_FFMA_R            R97, R61, R60, R97, CTRL_ALU(4)
    ; ---- chunk j=0, row 1
    S_F16_TO_F32_H0     R60, R71, CTRL_ALU(1)
    S_SHF_R_U32_2R      R68, R68, 16, R69, CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      R69, R69, 16, R70, CTRL_ALU(4), PRED_NP4
    S_LOP3_R            R56, R68, R5, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R57, R69, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R58, R56, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R57, 16, CTRL_ALU(1)
    S_LOP3_3I           R48, R56, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R49, R56, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R50, R58, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R51, R58, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R52, R57, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R53, R57, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R54, R59, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R59, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R48, R48, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R49, R49, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R50, R50, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R51, R51, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R52, R52, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R53, R53, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R61, R48, R16, CTRL_ALU(1)
    S_FMUL_R            R62, R49, R17, CTRL_ALU(4)
    S_FFMA_R            R61, R50, R18, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R51, R19, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R52, R20, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R53, R21, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R54, R22, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R55, R23, R62, CTRL_ALU(4)
    S_FADD_R            R61, R61, R62, CTRL_ALU(4)
    S_FFMA_R            R98, R61, R60, R98, CTRL_ALU(4)
    S_FMUL_R            R61, R48, R32, CTRL_ALU(1)
    S_FMUL_R            R62, R49, R33, CTRL_ALU(4)
    S_FFMA_R            R61, R50, R34, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R51, R35, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R52, R36, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R53, R37, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R54, R38, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R55, R39, R62, CTRL_ALU(4)
    S_FADD_R            R61, R61, R62, CTRL_ALU(4)
    S_FFMA_R            R99, R61, R60, R99, CTRL_ALU(4)
    ; ---- chunk j=0, row 2
    S_F16_TO_F32_H0     R60, R75, CTRL_ALU(1)
    S_SHF_R_U32_2R      R72, R72, 16, R73, CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      R73, R73, 16, R74, CTRL_ALU(4), PRED_NP4
    S_LOP3_R            R56, R72, R5, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R57, R73, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R58, R56, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R57, 16, CTRL_ALU(1)
    S_LOP3_3I           R48, R56, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R49, R56, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R50, R58, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R51, R58, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R52, R57, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R53, R57, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R54, R59, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R59, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R48, R48, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R49, R49, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R50, R50, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R51, R51, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R52, R52, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R53, R53, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R61, R48, R16, CTRL_ALU(1)
    S_FMUL_R            R62, R49, R17, CTRL_ALU(4)
    S_FFMA_R            R61, R50, R18, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R51, R19, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R52, R20, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R53, R21, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R54, R22, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R55, R23, R62, CTRL_ALU(4)
    S_FADD_R            R61, R61, R62, CTRL_ALU(4)
    S_FFMA_R            R100, R61, R60, R100, CTRL_ALU(4)
    S_FMUL_R            R61, R48, R32, CTRL_ALU(1)
    S_FMUL_R            R62, R49, R33, CTRL_ALU(4)
    S_FFMA_R            R61, R50, R34, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R51, R35, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R52, R36, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R53, R37, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R54, R38, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R55, R39, R62, CTRL_ALU(4)
    S_FADD_R            R61, R61, R62, CTRL_ALU(4)
    S_FFMA_R            R101, R61, R60, R101, CTRL_ALU(4)
    ; ---- chunk j=0, row 3
    S_F16_TO_F32_H0     R60, R79, CTRL_ALU(1)
    S_SHF_R_U32_2R      R76, R76, 16, R77, CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      R77, R77, 16, R78, CTRL_ALU(4), PRED_NP4
    S_LOP3_R            R56, R76, R5, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R57, R77, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R58, R56, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R57, 16, CTRL_ALU(1)
    S_LOP3_3I           R48, R56, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R49, R56, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R50, R58, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R51, R58, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R52, R57, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R53, R57, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R54, R59, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R59, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R48, R48, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R49, R49, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R50, R50, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R51, R51, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R52, R52, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R53, R53, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R61, R48, R16, CTRL_ALU(1)
    S_FMUL_R            R62, R49, R17, CTRL_ALU(4)
    S_FFMA_R            R61, R50, R18, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R51, R19, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R52, R20, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R53, R21, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R54, R22, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R55, R23, R62, CTRL_ALU(4)
    S_FADD_R            R61, R61, R62, CTRL_ALU(4)
    S_FFMA_R            R102, R61, R60, R102, CTRL_ALU(4)
    S_FMUL_R            R61, R48, R32, CTRL_ALU(1)
    S_FMUL_R            R62, R49, R33, CTRL_ALU(4)
    S_FFMA_R            R61, R50, R34, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R51, R35, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R52, R36, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R53, R37, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R54, R38, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R55, R39, R62, CTRL_ALU(4)
    S_FADD_R            R61, R61, R62, CTRL_ALU(4)
    S_FFMA_R            R103, R61, R60, R103, CTRL_ALU(4)
    ; ---- chunk j=1, row 0
    S_F16_TO_F32_H0     R60, R83, CTRL_ALU(1)
    S_SHF_R_U32_2R      R80, R80, 16, R81, CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      R81, R81, 16, R82, CTRL_ALU(4), PRED_NP4
    S_LOP3_R            R56, R80, R5, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R57, R81, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R58, R56, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R57, 16, CTRL_ALU(1)
    S_LOP3_3I           R48, R56, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R49, R56, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R50, R58, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R51, R58, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R52, R57, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R53, R57, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R54, R59, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R59, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R48, R48, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R49, R49, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R50, R50, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R51, R51, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R52, R52, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R53, R53, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R61, R48, R24, CTRL_ALU(1)
    S_FMUL_R            R62, R49, R25, CTRL_ALU(4)
    S_FFMA_R            R61, R50, R26, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R51, R27, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R52, R28, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R53, R29, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R54, R30, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R55, R31, R62, CTRL_ALU(4)
    S_FADD_R            R61, R61, R62, CTRL_ALU(4)
    S_FFMA_R            R96, R61, R60, R96, CTRL_ALU(4)
    S_FMUL_R            R61, R48, R40, CTRL_ALU(1)
    S_FMUL_R            R62, R49, R41, CTRL_ALU(4)
    S_FFMA_R            R61, R50, R42, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R51, R43, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R52, R44, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R53, R45, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R54, R46, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R55, R47, R62, CTRL_ALU(4)
    S_FADD_R            R61, R61, R62, CTRL_ALU(4)
    S_FFMA_R            R97, R61, R60, R97, CTRL_ALU(4)
    ; ---- chunk j=1, row 1
    S_F16_TO_F32_H0     R60, R87, CTRL_ALU(1)
    S_SHF_R_U32_2R      R84, R84, 16, R85, CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      R85, R85, 16, R86, CTRL_ALU(4), PRED_NP4
    S_LOP3_R            R56, R84, R5, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R57, R85, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R58, R56, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R57, 16, CTRL_ALU(1)
    S_LOP3_3I           R48, R56, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R49, R56, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R50, R58, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R51, R58, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R52, R57, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R53, R57, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R54, R59, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R59, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R48, R48, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R49, R49, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R50, R50, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R51, R51, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R52, R52, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R53, R53, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R61, R48, R24, CTRL_ALU(1)
    S_FMUL_R            R62, R49, R25, CTRL_ALU(4)
    S_FFMA_R            R61, R50, R26, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R51, R27, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R52, R28, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R53, R29, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R54, R30, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R55, R31, R62, CTRL_ALU(4)
    S_FADD_R            R61, R61, R62, CTRL_ALU(4)
    S_FFMA_R            R98, R61, R60, R98, CTRL_ALU(4)
    S_FMUL_R            R61, R48, R40, CTRL_ALU(1)
    S_FMUL_R            R62, R49, R41, CTRL_ALU(4)
    S_FFMA_R            R61, R50, R42, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R51, R43, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R52, R44, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R53, R45, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R54, R46, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R55, R47, R62, CTRL_ALU(4)
    S_FADD_R            R61, R61, R62, CTRL_ALU(4)
    S_FFMA_R            R99, R61, R60, R99, CTRL_ALU(4)
    ; ---- chunk j=1, row 2
    S_F16_TO_F32_H0     R60, R91, CTRL_ALU(1)
    S_SHF_R_U32_2R      R88, R88, 16, R89, CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      R89, R89, 16, R90, CTRL_ALU(4), PRED_NP4
    S_LOP3_R            R56, R88, R5, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R57, R89, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R58, R56, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R57, 16, CTRL_ALU(1)
    S_LOP3_3I           R48, R56, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R49, R56, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R50, R58, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R51, R58, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R52, R57, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R53, R57, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R54, R59, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R59, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R48, R48, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R49, R49, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R50, R50, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R51, R51, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R52, R52, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R53, R53, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R61, R48, R24, CTRL_ALU(1)
    S_FMUL_R            R62, R49, R25, CTRL_ALU(4)
    S_FFMA_R            R61, R50, R26, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R51, R27, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R52, R28, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R53, R29, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R54, R30, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R55, R31, R62, CTRL_ALU(4)
    S_FADD_R            R61, R61, R62, CTRL_ALU(4)
    S_FFMA_R            R100, R61, R60, R100, CTRL_ALU(4)
    S_FMUL_R            R61, R48, R40, CTRL_ALU(1)
    S_FMUL_R            R62, R49, R41, CTRL_ALU(4)
    S_FFMA_R            R61, R50, R42, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R51, R43, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R52, R44, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R53, R45, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R54, R46, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R55, R47, R62, CTRL_ALU(4)
    S_FADD_R            R61, R61, R62, CTRL_ALU(4)
    S_FFMA_R            R101, R61, R60, R101, CTRL_ALU(4)
    ; ---- chunk j=1, row 3
    S_F16_TO_F32_H0     R60, R95, CTRL_ALU(1)
    S_SHF_R_U32_2R      R92, R92, 16, R93, CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      R93, R93, 16, R94, CTRL_ALU(4), PRED_NP4
    S_LOP3_R            R56, R92, R5, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R57, R93, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R58, R56, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R57, 16, CTRL_ALU(1)
    S_LOP3_3I           R48, R56, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R49, R56, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R50, R58, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R51, R58, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R52, R57, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R53, R57, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R54, R59, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R59, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R48, R48, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R49, R49, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R50, R50, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R51, R51, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R52, R52, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R53, R53, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R61, R48, R24, CTRL_ALU(1)
    S_FMUL_R            R62, R49, R25, CTRL_ALU(4)
    S_FFMA_R            R61, R50, R26, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R51, R27, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R52, R28, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R53, R29, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R54, R30, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R55, R31, R62, CTRL_ALU(4)
    S_FADD_R            R61, R61, R62, CTRL_ALU(4)
    S_FFMA_R            R102, R61, R60, R102, CTRL_ALU(4)
    S_FMUL_R            R61, R48, R40, CTRL_ALU(1)
    S_FMUL_R            R62, R49, R41, CTRL_ALU(4)
    S_FFMA_R            R61, R50, R42, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R51, R43, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R52, R44, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R53, R45, R62, CTRL_ALU(4)
    S_FFMA_R            R61, R54, R46, R61, CTRL_ALU(4)
    S_FFMA_R            R62, R55, R47, R62, CTRL_ALU(4)
    S_FADD_R            R61, R61, R62, CTRL_ALU(4)
    S_FFMA_R            R103, R61, R60, R103, CTRL_ALU(4)
    ; warp reductions
    S_SHFL_BFLY         R104, R96, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R105, R97, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R106, R98, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R107, R99, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R108, R100, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R109, R101, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R110, R102, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R111, R103, 16, CTRL_WR(1, 1)
    S_FADD_R            R96, R96, R104, CTRL_WAIT(1, 1)
    S_FADD_R            R97, R97, R105, CTRL_WAIT(2, 1)
    S_FADD_R            R98, R98, R106, CTRL_WAIT(1, 1)
    S_FADD_R            R99, R99, R107, CTRL_WAIT(2, 1)
    S_FADD_R            R100, R100, R108, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R109, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R110, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R111, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R104, R96, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R105, R97, 8, CTRL_WR(1, 1)
    S_SHFL_BFLY         R106, R98, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R107, R99, 8, CTRL_WR(1, 1)
    S_SHFL_BFLY         R108, R100, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R109, R101, 8, CTRL_WR(1, 1)
    S_SHFL_BFLY         R110, R102, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R111, R103, 8, CTRL_WR(1, 1)
    S_FADD_R            R96, R96, R104, CTRL_WAIT(1, 1)
    S_FADD_R            R97, R97, R105, CTRL_WAIT(2, 1)
    S_FADD_R            R98, R98, R106, CTRL_WAIT(1, 1)
    S_FADD_R            R99, R99, R107, CTRL_WAIT(2, 1)
    S_FADD_R            R100, R100, R108, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R109, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R110, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R111, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R104, R96, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R105, R97, 4, CTRL_WR(1, 1)
    S_SHFL_BFLY         R106, R98, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R107, R99, 4, CTRL_WR(1, 1)
    S_SHFL_BFLY         R108, R100, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R109, R101, 4, CTRL_WR(1, 1)
    S_SHFL_BFLY         R110, R102, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R111, R103, 4, CTRL_WR(1, 1)
    S_FADD_R            R96, R96, R104, CTRL_WAIT(1, 1)
    S_FADD_R            R97, R97, R105, CTRL_WAIT(2, 1)
    S_FADD_R            R98, R98, R106, CTRL_WAIT(1, 1)
    S_FADD_R            R99, R99, R107, CTRL_WAIT(2, 1)
    S_FADD_R            R100, R100, R108, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R109, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R110, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R111, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R104, R96, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R105, R97, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R106, R98, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R107, R99, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R108, R100, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R109, R101, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R110, R102, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R111, R103, 2, CTRL_WR(1, 1)
    S_FADD_R            R96, R96, R104, CTRL_WAIT(1, 1)
    S_FADD_R            R97, R97, R105, CTRL_WAIT(2, 1)
    S_FADD_R            R98, R98, R106, CTRL_WAIT(1, 1)
    S_FADD_R            R99, R99, R107, CTRL_WAIT(2, 1)
    S_FADD_R            R100, R100, R108, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R109, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R110, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R111, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R104, R96, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R105, R97, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R106, R98, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R107, R99, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R108, R100, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R109, R101, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R110, R102, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R111, R103, 1, CTRL_WR(1, 1)
    S_FADD_R            R96, R96, R104, CTRL_WAIT(1, 1)
    S_FADD_R            R97, R97, R105, CTRL_WAIT(2, 1)
    S_FADD_R            R98, R98, R106, CTRL_WAIT(1, 1)
    S_FADD_R            R99, R99, R107, CTRL_WAIT(2, 1)
    S_FADD_R            R100, R100, R108, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R109, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R110, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R111, CTRL_WAIT(2, 1)
    ; lane 0 of each warp: SMEM[warp*32 + i*4] = acc[i]
    S_ISETP_U32_I       CMP_EQ, P0, R9, 0, CTRL_YLD(13) ; predicate feeds STS: needs 13
    S_SHL_I             R53, R8, 5, CTRL_ALU(6)
    S_STS               R53, 0, R96, CTRL_RD(5, 2), PRED_P0
    S_STS               R53, 4, R97, CTRL_RD(5, 2), PRED_P0
    S_STS               R53, 8, R98, CTRL_RD(5, 2), PRED_P0
    S_STS               R53, 12, R99, CTRL_RD(5, 2), PRED_P0
    S_STS               R53, 16, R100, CTRL_RD(5, 2), PRED_P0
    S_STS               R53, 20, R101, CTRL_RD(5, 2), PRED_P0
    S_STS               R53, 24, R102, CTRL_RD(5, 2), PRED_P0
    S_STS               R53, 28, R103, CTRL_RD(5, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    ; threads 0..7: i = tid (row r = i>>1, token t = i&1); sum 16 warp partials
    S_ISETP_U32_I       CMP_GE, P0, R0, 8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_SHL_I             R53, R0, 2, CTRL_ALU(6)
    S_LDS               R64, R53, 0, CTRL_WR(0, 1)
    S_LDS               R65, R53, 32, CTRL_WR(0, 1)
    S_LDS               R66, R53, 64, CTRL_WR(0, 1)
    S_LDS               R67, R53, 96, CTRL_WR(0, 1)
    S_LDS               R68, R53, 128, CTRL_WR(0, 1)
    S_LDS               R69, R53, 160, CTRL_WR(0, 1)
    S_LDS               R70, R53, 192, CTRL_WR(0, 1)
    S_LDS               R71, R53, 224, CTRL_WR(0, 1)
    S_LDS               R72, R53, 256, CTRL_WR(0, 1)
    S_LDS               R73, R53, 288, CTRL_WR(0, 1)
    S_LDS               R74, R53, 320, CTRL_WR(0, 1)
    S_LDS               R75, R53, 352, CTRL_WR(0, 1)
    S_LDS               R76, R53, 384, CTRL_WR(0, 1)
    S_LDS               R77, R53, 416, CTRL_WR(0, 1)
    S_LDS               R78, R53, 448, CTRL_WR(0, 1)
    S_LDS               R79, R53, 480, CTRL_WR(0, 1)
    S_FADD_R            R60, R64, R65, CTRL_WAIT(1, 4)
    S_FADD_R            R60, R60, R66, CTRL_ALU(4)
    S_FADD_R            R60, R60, R67, CTRL_ALU(4)
    S_FADD_R            R60, R60, R68, CTRL_ALU(4)
    S_FADD_R            R60, R60, R69, CTRL_ALU(4)
    S_FADD_R            R60, R60, R70, CTRL_ALU(4)
    S_FADD_R            R60, R60, R71, CTRL_ALU(4)
    S_FADD_R            R60, R60, R72, CTRL_ALU(4)
    S_FADD_R            R60, R60, R73, CTRL_ALU(4)
    S_FADD_R            R60, R60, R74, CTRL_ALU(4)
    S_FADD_R            R60, R60, R75, CTRL_ALU(4)
    S_FADD_R            R60, R60, R76, CTRL_ALU(4)
    S_FADD_R            R60, R60, R77, CTRL_ALU(4)
    S_FADD_R            R60, R60, R78, CTRL_ALU(4)
    S_FADD_R            R60, R60, R79, CTRL_ALU(4)
    S_MOV_C0            R54, 0x184, CTRL_ALU(1)         ; batch
    S_MOV_C0            R55, 0x188, CTRL_ALU(1)         ; hc_lr
    S_LOP3_I            R56, R0, 1, LOP3_AND, CTRL_ALU(1) ; t
    S_SHF_R_U32_I       R57, R0, 1, CTRL_ALU(6)         ; r
    S_ISETP_U32_R       CMP_GE, P0, R56, R54, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)            ; token beyond batch
    S_SHL_I             R58, R1, 2, CTRL_ALU(6)
    S_IADD3_R           R58, R58, R57, RZ, CTRL_ALU(6)  ; row
    S_ISETP_U32_R       CMP_GE, P1, R58, R55, CTRL_YLD(13)
    S_BRA               .hcdi_inj, PRED_P1, CTRL_ALU(5)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)          ; y_lo
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_IMAD_R            R59, R56, R55, R58, CTRL_ALU(6) ; t*hc_lr + row
    S_IMAD_WIDE_U32_I   R6, R59, 4, R6, CTRL_ALU(6)
    S_STG_E             R6, 0, R60, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(4)
.hcdi_inj:
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)          ; y_inj
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_ISUB_R            R58, R58, R55, CTRL_ALU(6)
    S_IMAD_I            R59, R56, 4, R58, CTRL_ALU(6)   ; t*4 + (row - hc_lr)
    S_IMAD_WIDE_U32_I   R6, R59, 4, R6, CTRL_ALU(6)
    S_STG_E             R6, 0, R60, CTRL_ALU(6)
    FINISH

; ============================================================================
; 8d. k_hc_up_gate_q6k  (fused silu + Q6_K hc up + gate mean, batch <= 2, dim 2048)
;    mixed[t, d] = 0.25 * sum_c xn[t, c*2048 + d] * sigmoid(up[c*2048 + d] . silu(lo[t] * inv_hc))
;    up: [8192 rows x 256] Q6_K (one 210-byte block per row). Warp w owns d = cta*8 + w and its
;    4 stream rows; lane: h = lane>>4, j = lane&15 (same element map as k_gemv_q6k_b2).
;    grid = (256, 1, 1), block = 256, regs = 120, shmem = 0x400
;    c0[0x160] u64 w_va   c0[0x168] u64 lo_va [batch, 256] (raw, pre-silu)
;    c0[0x170] u64 xn_va [batch, 8192]   c0[0x178] u64 out_va [batch, 2048]
;    c0[0x180] u32 dim (2048)   c0[0x184] u32 batch   c0[0x188] f32 inv_hc
; ============================================================================
KERNEL k_hc_up_gate_q6k
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; lo_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)         ; xn_va
    S_MOV_C0            R13, 0x174, CTRL_ALU(1)
    S_MOV_C0            R104, 0x188, CTRL_ALU(1)        ; inv_hc
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R3, F32_MAGIC_B1, CTRL_ALU(4)
    S_SHF_R_U32_I       R14, R0, 5, CTRL_WAIT(3, 6)     ; warp
    S_LOP3_I            R15, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_IMAD_I            R14, R1, 8, R14, CTRL_ALU(6)    ; d
    S_SHF_R_U32_I       R48, R15, 4, CTRL_ALU(1)        ; h
    S_LOP3_I            R49, R15, 15, LOP3_AND, CTRL_ALU(6) ; j
    S_SHL_I             R50, R49, 1, CTRL_ALU(6)        ; 2j
    S_IMAD_WIDE_U32_I   R6, R14, 210, R6, CTRL_ALU(6)   ; row base (stream 0)
    S_IMAD_I            R51, R48, 64, R50, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R51, 1, R6, CTRL_ALU(1)    ; ql = base + h*64 + 2j
    S_IMAD_I            R51, R48, 32, R50, CTRL_ALU(6)
    S_IADD3_I           R51, R51, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R51, 1, R6, CTRL_ALU(1)     ; qh = base + 128 + h*32 + 2j
    S_SHF_R_U32_I       R51, R49, 3, CTRL_ALU(6)
    S_IMAD_I            R51, R48, 8, R51, CTRL_ALU(6)
    S_IADD3_I           R51, R51, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R51, 1, R6, CTRL_ALU(1)    ; sc = base + 192 + h*8 + (j>>3)
    S_IMAD_I            R51, R48, 128, R50, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R51, 4, R8, CTRL_ALU(1)     ; x = lo + (h*128 + 2j)*4
    S_IMAD_WIDE_U32_I   R12, R14, 4, R12, CTRL_ALU(6)   ; xn + d*4
    ; all loads up front: weights (SB1), x (SB2), xn (SB3)
    S_LDG_E_U16         R64, R10, 0, CTRL_WR(1, 1)
    S_LDG_E_U16         R65, R10, 32, CTRL_WR(1, 1)
    S_LDG_E_U16         R66, R4, 0, CTRL_WR(1, 1)
    S_LDG_E_S8          R67, R52, 0, CTRL_WR(1, 1)
    S_LDG_E_S8          R68, R52, 2, CTRL_WR(1, 1)
    S_LDG_E_S8          R69, R52, 4, CTRL_WR(1, 1)
    S_LDG_E_S8          R70, R52, 6, CTRL_WR(1, 1)
    S_LDG_E_U16         R71, R6, 208, CTRL_WR(1, 1)
    S_LDG_E_U16         R72, R10, 430080, CTRL_WR(1, 1)
    S_LDG_E_U16         R73, R10, 430112, CTRL_WR(1, 1)
    S_LDG_E_U16         R74, R4, 430080, CTRL_WR(1, 1)
    S_LDG_E_S8          R75, R52, 430080, CTRL_WR(1, 1)
    S_LDG_E_S8          R76, R52, 430082, CTRL_WR(1, 1)
    S_LDG_E_S8          R77, R52, 430084, CTRL_WR(1, 1)
    S_LDG_E_S8          R78, R52, 430086, CTRL_WR(1, 1)
    S_LDG_E_U16         R79, R6, 430288, CTRL_WR(1, 1)
    S_LDG_E_U16         R80, R10, 860160, CTRL_WR(1, 1)
    S_LDG_E_U16         R81, R10, 860192, CTRL_WR(1, 1)
    S_LDG_E_U16         R82, R4, 860160, CTRL_WR(1, 1)
    S_LDG_E_S8          R83, R52, 860160, CTRL_WR(1, 1)
    S_LDG_E_S8          R84, R52, 860162, CTRL_WR(1, 1)
    S_LDG_E_S8          R85, R52, 860164, CTRL_WR(1, 1)
    S_LDG_E_S8          R86, R52, 860166, CTRL_WR(1, 1)
    S_LDG_E_U16         R87, R6, 860368, CTRL_WR(1, 1)
    S_LDG_E_U16         R88, R10, 1290240, CTRL_WR(1, 1)
    S_LDG_E_U16         R89, R10, 1290272, CTRL_WR(1, 1)
    S_LDG_E_U16         R90, R4, 1290240, CTRL_WR(1, 1)
    S_LDG_E_S8          R91, R52, 1290240, CTRL_WR(1, 1)
    S_LDG_E_S8          R92, R52, 1290242, CTRL_WR(1, 1)
    S_LDG_E_S8          R93, R52, 1290244, CTRL_WR(1, 1)
    S_LDG_E_S8          R94, R52, 1290246, CTRL_WR(1, 1)
    S_LDG_E_U16         R95, R6, 1290448, CTRL_WR(1, 1)
    S_LDG_E_64          R16, R8, 0, CTRL_WR(2, 1)
    S_LDG_E_64          R18, R8, 128, CTRL_WR(2, 1)
    S_LDG_E_64          R20, R8, 256, CTRL_WR(2, 1)
    S_LDG_E_64          R22, R8, 384, CTRL_WR(2, 1)
    S_LDG_E_64          R24, R8, 1024, CTRL_WR(2, 1)
    S_LDG_E_64          R26, R8, 1152, CTRL_WR(2, 1)
    S_LDG_E_64          R28, R8, 1280, CTRL_WR(2, 1)
    S_LDG_E_64          R30, R8, 1408, CTRL_WR(2, 1)
    S_LDG_E             R56, R12, 0, CTRL_WR(3, 1)
    S_LDG_E             R57, R12, 8192, CTRL_WR(3, 1)
    S_LDG_E             R58, R12, 16384, CTRL_WR(3, 1)
    S_LDG_E             R59, R12, 24576, CTRL_WR(3, 1)
    S_LDG_E             R60, R12, 32768, CTRL_WR(3, 1)
    S_LDG_E             R61, R12, 40960, CTRL_WR(3, 1)
    S_LDG_E             R62, R12, 49152, CTRL_WR(3, 1)
    S_LDG_E             R63, R12, 57344, CTRL_WR(3, 1)
    S_MOV_I             R96, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R97, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R98, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R99, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R100, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R101, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R102, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R103, F32_ZERO, CTRL_ALU(1)
    ; x = silu(lo * inv_hc) for the 16 values this lane uses
    S_FMUL_R            R16, R16, R104, CTRL_WAIT(4, 1)
    S_FMUL_R            R17, R17, R104, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R104, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R104, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R104, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R104, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R104, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R104, CTRL_ALU(1)
    S_FMUL_R            R24, R24, R104, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R104, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R104, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R104, CTRL_ALU(1)
    S_FMUL_R            R28, R28, R104, CTRL_ALU(1)
    S_FMUL_R            R29, R29, R104, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R104, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R104, CTRL_ALU(1)
    S_FMUL_I            R32, R16, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R33, R17, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R34, R18, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R35, R19, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R36, R20, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R37, R21, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R38, R22, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R39, R23, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R40, R24, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R41, R25, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R42, R26, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R43, R27, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R44, R28, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R45, R29, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R46, R30, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R47, R31, F32_NEG_LOG2E, CTRL_ALU(1)
    S_MUFU              MUFU_EX2, R32, R32, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R33, R33, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R34, R34, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R35, R35, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R36, R36, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R37, R37, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R38, R38, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R39, R39, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R40, R40, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R41, R41, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R42, R42, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R43, R43, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R44, R44, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R45, R45, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R46, R46, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R47, R47, CTRL_WR(4, 1)
    S_FADD_I            R32, R32, F32_ONE, CTRL_WAIT(16, 1)
    S_FADD_I            R33, R33, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R34, R34, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R35, R35, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R37, R37, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R38, R38, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R39, R39, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R40, R40, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R41, R41, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R42, R42, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R43, R43, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R44, R44, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R45, R45, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R46, R46, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R47, R47, F32_ONE, CTRL_ALU(1)
    S_MUFU              MUFU_RCP, R32, R32, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R33, R33, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R34, R34, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R35, R35, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R36, R36, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R37, R37, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R38, R38, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R39, R39, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R40, R40, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R41, R41, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R42, R42, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R43, R43, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R44, R44, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R45, R45, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R46, R46, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R47, R47, CTRL_WR(4, 1)
    S_FMUL_R            R16, R16, R32, CTRL_WAIT(16, 1)
    S_FMUL_R            R17, R17, R33, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R34, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R35, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R36, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R37, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R38, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R39, CTRL_ALU(1)
    S_FMUL_R            R24, R24, R40, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R41, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R42, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R43, CTRL_ALU(1)
    S_FMUL_R            R28, R28, R44, CTRL_ALU(1)
    S_FMUL_R            R29, R29, R45, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R46, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R47, CTRL_ALU(1)
    ; ---- stream row c=0
    S_IADD3_I           R67, R67, I32_MAGIC_S8_BIAS, RZ, CTRL_WAIT(2, 1)
    S_IADD3_I           R68, R68, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R69, R69, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R70, R70, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_F16_TO_F32_H0     R71, R71, CTRL_ALU(2)
    S_FADD_I            R67, R67, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R68, R68, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R69, R69, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R70, R70, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FMUL_R            R67, R67, R71, CTRL_ALU(1)
    S_FMUL_R            R68, R68, R71, CTRL_ALU(1)
    S_FMUL_R            R69, R69, R71, CTRL_ALU(1)
    S_FMUL_R            R70, R70, R71, CTRL_ALU(4)
    S_LOP3_I            R49, R66, 0x0303, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R49, R49, 4, CTRL_ALU(6)
    S_LOP3_3I           R48, R64, 0x0f0f, R49, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R54, R48, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R48, 0x3f00, R3, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R54, R54, R67, CTRL_ALU(1)
    S_FMUL_R            R55, R55, R67, CTRL_ALU(4)
    S_FFMA_R            R96, R54, R16, R96, CTRL_ALU(1)
    S_FFMA_R            R97, R54, R24, R97, CTRL_ALU(4)
    S_FFMA_R            R96, R55, R17, R96, CTRL_ALU(1)
    S_FFMA_R            R97, R55, R25, R97, CTRL_ALU(4)
    S_LOP3_I            R49, R66, 0x0c0c, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R49, R49, 2, CTRL_ALU(6)
    S_LOP3_3I           R48, R65, 0x0f0f, R49, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R54, R48, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R48, 0x3f00, R3, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R54, R54, R68, CTRL_ALU(1)
    S_FMUL_R            R55, R55, R68, CTRL_ALU(4)
    S_FFMA_R            R96, R54, R18, R96, CTRL_ALU(1)
    S_FFMA_R            R97, R54, R26, R97, CTRL_ALU(4)
    S_FFMA_R            R96, R55, R19, R96, CTRL_ALU(1)
    S_FFMA_R            R97, R55, R27, R97, CTRL_ALU(4)
    S_SHF_R_U32_I       R50, R64, 4, CTRL_ALU(1)
    S_LOP3_I            R49, R66, 0x3030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R48, R50, 0x0f0f, R49, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R54, R48, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R48, 0x3f00, R3, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R54, R54, R69, CTRL_ALU(1)
    S_FMUL_R            R55, R55, R69, CTRL_ALU(4)
    S_FFMA_R            R96, R54, R20, R96, CTRL_ALU(1)
    S_FFMA_R            R97, R54, R28, R97, CTRL_ALU(4)
    S_FFMA_R            R96, R55, R21, R96, CTRL_ALU(1)
    S_FFMA_R            R97, R55, R29, R97, CTRL_ALU(4)
    S_SHF_R_U32_I       R50, R65, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R51, R66, 2, CTRL_ALU(6)
    S_LOP3_I            R49, R51, 0x3030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R48, R50, 0x0f0f, R49, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R54, R48, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R48, 0x3f00, R3, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R54, R54, R70, CTRL_ALU(1)
    S_FMUL_R            R55, R55, R70, CTRL_ALU(4)
    S_FFMA_R            R96, R54, R22, R96, CTRL_ALU(1)
    S_FFMA_R            R97, R54, R30, R97, CTRL_ALU(4)
    S_FFMA_R            R96, R55, R23, R96, CTRL_ALU(1)
    S_FFMA_R            R97, R55, R31, R97, CTRL_ALU(4)
    ; ---- stream row c=1
    S_IADD3_I           R75, R75, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R76, R76, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R77, R77, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R78, R78, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_F16_TO_F32_H0     R79, R79, CTRL_ALU(2)
    S_FADD_I            R75, R75, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R76, R76, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R77, R77, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R78, R78, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FMUL_R            R75, R75, R79, CTRL_ALU(1)
    S_FMUL_R            R76, R76, R79, CTRL_ALU(1)
    S_FMUL_R            R77, R77, R79, CTRL_ALU(1)
    S_FMUL_R            R78, R78, R79, CTRL_ALU(4)
    S_LOP3_I            R49, R74, 0x0303, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R49, R49, 4, CTRL_ALU(6)
    S_LOP3_3I           R48, R72, 0x0f0f, R49, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R54, R48, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R48, 0x3f00, R3, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R54, R54, R75, CTRL_ALU(1)
    S_FMUL_R            R55, R55, R75, CTRL_ALU(4)
    S_FFMA_R            R98, R54, R16, R98, CTRL_ALU(1)
    S_FFMA_R            R99, R54, R24, R99, CTRL_ALU(4)
    S_FFMA_R            R98, R55, R17, R98, CTRL_ALU(1)
    S_FFMA_R            R99, R55, R25, R99, CTRL_ALU(4)
    S_LOP3_I            R49, R74, 0x0c0c, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R49, R49, 2, CTRL_ALU(6)
    S_LOP3_3I           R48, R73, 0x0f0f, R49, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R54, R48, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R48, 0x3f00, R3, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R54, R54, R76, CTRL_ALU(1)
    S_FMUL_R            R55, R55, R76, CTRL_ALU(4)
    S_FFMA_R            R98, R54, R18, R98, CTRL_ALU(1)
    S_FFMA_R            R99, R54, R26, R99, CTRL_ALU(4)
    S_FFMA_R            R98, R55, R19, R98, CTRL_ALU(1)
    S_FFMA_R            R99, R55, R27, R99, CTRL_ALU(4)
    S_SHF_R_U32_I       R50, R72, 4, CTRL_ALU(1)
    S_LOP3_I            R49, R74, 0x3030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R48, R50, 0x0f0f, R49, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R54, R48, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R48, 0x3f00, R3, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R54, R54, R77, CTRL_ALU(1)
    S_FMUL_R            R55, R55, R77, CTRL_ALU(4)
    S_FFMA_R            R98, R54, R20, R98, CTRL_ALU(1)
    S_FFMA_R            R99, R54, R28, R99, CTRL_ALU(4)
    S_FFMA_R            R98, R55, R21, R98, CTRL_ALU(1)
    S_FFMA_R            R99, R55, R29, R99, CTRL_ALU(4)
    S_SHF_R_U32_I       R50, R73, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R51, R74, 2, CTRL_ALU(6)
    S_LOP3_I            R49, R51, 0x3030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R48, R50, 0x0f0f, R49, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R54, R48, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R48, 0x3f00, R3, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R54, R54, R78, CTRL_ALU(1)
    S_FMUL_R            R55, R55, R78, CTRL_ALU(4)
    S_FFMA_R            R98, R54, R22, R98, CTRL_ALU(1)
    S_FFMA_R            R99, R54, R30, R99, CTRL_ALU(4)
    S_FFMA_R            R98, R55, R23, R98, CTRL_ALU(1)
    S_FFMA_R            R99, R55, R31, R99, CTRL_ALU(4)
    ; ---- stream row c=2
    S_IADD3_I           R83, R83, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R84, R84, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R85, R85, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R86, R86, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_F16_TO_F32_H0     R87, R87, CTRL_ALU(2)
    S_FADD_I            R83, R83, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R84, R84, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R85, R85, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R86, R86, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FMUL_R            R83, R83, R87, CTRL_ALU(1)
    S_FMUL_R            R84, R84, R87, CTRL_ALU(1)
    S_FMUL_R            R85, R85, R87, CTRL_ALU(1)
    S_FMUL_R            R86, R86, R87, CTRL_ALU(4)
    S_LOP3_I            R49, R82, 0x0303, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R49, R49, 4, CTRL_ALU(6)
    S_LOP3_3I           R48, R80, 0x0f0f, R49, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R54, R48, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R48, 0x3f00, R3, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R54, R54, R83, CTRL_ALU(1)
    S_FMUL_R            R55, R55, R83, CTRL_ALU(4)
    S_FFMA_R            R100, R54, R16, R100, CTRL_ALU(1)
    S_FFMA_R            R101, R54, R24, R101, CTRL_ALU(4)
    S_FFMA_R            R100, R55, R17, R100, CTRL_ALU(1)
    S_FFMA_R            R101, R55, R25, R101, CTRL_ALU(4)
    S_LOP3_I            R49, R82, 0x0c0c, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R49, R49, 2, CTRL_ALU(6)
    S_LOP3_3I           R48, R81, 0x0f0f, R49, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R54, R48, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R48, 0x3f00, R3, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R54, R54, R84, CTRL_ALU(1)
    S_FMUL_R            R55, R55, R84, CTRL_ALU(4)
    S_FFMA_R            R100, R54, R18, R100, CTRL_ALU(1)
    S_FFMA_R            R101, R54, R26, R101, CTRL_ALU(4)
    S_FFMA_R            R100, R55, R19, R100, CTRL_ALU(1)
    S_FFMA_R            R101, R55, R27, R101, CTRL_ALU(4)
    S_SHF_R_U32_I       R50, R80, 4, CTRL_ALU(1)
    S_LOP3_I            R49, R82, 0x3030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R48, R50, 0x0f0f, R49, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R54, R48, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R48, 0x3f00, R3, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R54, R54, R85, CTRL_ALU(1)
    S_FMUL_R            R55, R55, R85, CTRL_ALU(4)
    S_FFMA_R            R100, R54, R20, R100, CTRL_ALU(1)
    S_FFMA_R            R101, R54, R28, R101, CTRL_ALU(4)
    S_FFMA_R            R100, R55, R21, R100, CTRL_ALU(1)
    S_FFMA_R            R101, R55, R29, R101, CTRL_ALU(4)
    S_SHF_R_U32_I       R50, R81, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R51, R82, 2, CTRL_ALU(6)
    S_LOP3_I            R49, R51, 0x3030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R48, R50, 0x0f0f, R49, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R54, R48, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R48, 0x3f00, R3, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R54, R54, R86, CTRL_ALU(1)
    S_FMUL_R            R55, R55, R86, CTRL_ALU(4)
    S_FFMA_R            R100, R54, R22, R100, CTRL_ALU(1)
    S_FFMA_R            R101, R54, R30, R101, CTRL_ALU(4)
    S_FFMA_R            R100, R55, R23, R100, CTRL_ALU(1)
    S_FFMA_R            R101, R55, R31, R101, CTRL_ALU(4)
    ; ---- stream row c=3
    S_IADD3_I           R91, R91, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R92, R92, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R93, R93, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R94, R94, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_F16_TO_F32_H0     R95, R95, CTRL_ALU(2)
    S_FADD_I            R91, R91, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R92, R92, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R93, R93, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R94, R94, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FMUL_R            R91, R91, R95, CTRL_ALU(1)
    S_FMUL_R            R92, R92, R95, CTRL_ALU(1)
    S_FMUL_R            R93, R93, R95, CTRL_ALU(1)
    S_FMUL_R            R94, R94, R95, CTRL_ALU(4)
    S_LOP3_I            R49, R90, 0x0303, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R49, R49, 4, CTRL_ALU(6)
    S_LOP3_3I           R48, R88, 0x0f0f, R49, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R54, R48, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R48, 0x3f00, R3, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R54, R54, R91, CTRL_ALU(1)
    S_FMUL_R            R55, R55, R91, CTRL_ALU(4)
    S_FFMA_R            R102, R54, R16, R102, CTRL_ALU(1)
    S_FFMA_R            R103, R54, R24, R103, CTRL_ALU(4)
    S_FFMA_R            R102, R55, R17, R102, CTRL_ALU(1)
    S_FFMA_R            R103, R55, R25, R103, CTRL_ALU(4)
    S_LOP3_I            R49, R90, 0x0c0c, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R49, R49, 2, CTRL_ALU(6)
    S_LOP3_3I           R48, R89, 0x0f0f, R49, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R54, R48, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R48, 0x3f00, R3, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R54, R54, R92, CTRL_ALU(1)
    S_FMUL_R            R55, R55, R92, CTRL_ALU(4)
    S_FFMA_R            R102, R54, R18, R102, CTRL_ALU(1)
    S_FFMA_R            R103, R54, R26, R103, CTRL_ALU(4)
    S_FFMA_R            R102, R55, R19, R102, CTRL_ALU(1)
    S_FFMA_R            R103, R55, R27, R103, CTRL_ALU(4)
    S_SHF_R_U32_I       R50, R88, 4, CTRL_ALU(1)
    S_LOP3_I            R49, R90, 0x3030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R48, R50, 0x0f0f, R49, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R54, R48, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R48, 0x3f00, R3, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R54, R54, R93, CTRL_ALU(1)
    S_FMUL_R            R55, R55, R93, CTRL_ALU(4)
    S_FFMA_R            R102, R54, R20, R102, CTRL_ALU(1)
    S_FFMA_R            R103, R54, R28, R103, CTRL_ALU(4)
    S_FFMA_R            R102, R55, R21, R102, CTRL_ALU(1)
    S_FFMA_R            R103, R55, R29, R103, CTRL_ALU(4)
    S_SHF_R_U32_I       R50, R89, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R51, R90, 2, CTRL_ALU(6)
    S_LOP3_I            R49, R51, 0x3030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R48, R50, 0x0f0f, R49, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R54, R48, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R55, R48, 0x3f00, R3, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R54, R54, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R55, R55, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R54, R54, R94, CTRL_ALU(1)
    S_FMUL_R            R55, R55, R94, CTRL_ALU(4)
    S_FFMA_R            R102, R54, R22, R102, CTRL_ALU(1)
    S_FFMA_R            R103, R54, R30, R103, CTRL_ALU(4)
    S_FFMA_R            R102, R55, R23, R102, CTRL_ALU(1)
    S_FFMA_R            R103, R55, R31, R103, CTRL_ALU(4)
    ; warp reductions (8 sums)
    S_SHFL_BFLY         R104, R96, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R105, R97, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R106, R98, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R107, R99, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R108, R100, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R109, R101, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R110, R102, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R111, R103, 16, CTRL_WR(1, 1)
    S_FADD_R            R96, R96, R104, CTRL_WAIT(1, 1)
    S_FADD_R            R97, R97, R105, CTRL_WAIT(2, 1)
    S_FADD_R            R98, R98, R106, CTRL_WAIT(1, 1)
    S_FADD_R            R99, R99, R107, CTRL_WAIT(2, 1)
    S_FADD_R            R100, R100, R108, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R109, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R110, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R111, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R104, R96, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R105, R97, 8, CTRL_WR(1, 1)
    S_SHFL_BFLY         R106, R98, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R107, R99, 8, CTRL_WR(1, 1)
    S_SHFL_BFLY         R108, R100, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R109, R101, 8, CTRL_WR(1, 1)
    S_SHFL_BFLY         R110, R102, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R111, R103, 8, CTRL_WR(1, 1)
    S_FADD_R            R96, R96, R104, CTRL_WAIT(1, 1)
    S_FADD_R            R97, R97, R105, CTRL_WAIT(2, 1)
    S_FADD_R            R98, R98, R106, CTRL_WAIT(1, 1)
    S_FADD_R            R99, R99, R107, CTRL_WAIT(2, 1)
    S_FADD_R            R100, R100, R108, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R109, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R110, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R111, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R104, R96, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R105, R97, 4, CTRL_WR(1, 1)
    S_SHFL_BFLY         R106, R98, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R107, R99, 4, CTRL_WR(1, 1)
    S_SHFL_BFLY         R108, R100, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R109, R101, 4, CTRL_WR(1, 1)
    S_SHFL_BFLY         R110, R102, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R111, R103, 4, CTRL_WR(1, 1)
    S_FADD_R            R96, R96, R104, CTRL_WAIT(1, 1)
    S_FADD_R            R97, R97, R105, CTRL_WAIT(2, 1)
    S_FADD_R            R98, R98, R106, CTRL_WAIT(1, 1)
    S_FADD_R            R99, R99, R107, CTRL_WAIT(2, 1)
    S_FADD_R            R100, R100, R108, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R109, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R110, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R111, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R104, R96, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R105, R97, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R106, R98, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R107, R99, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R108, R100, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R109, R101, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R110, R102, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R111, R103, 2, CTRL_WR(1, 1)
    S_FADD_R            R96, R96, R104, CTRL_WAIT(1, 1)
    S_FADD_R            R97, R97, R105, CTRL_WAIT(2, 1)
    S_FADD_R            R98, R98, R106, CTRL_WAIT(1, 1)
    S_FADD_R            R99, R99, R107, CTRL_WAIT(2, 1)
    S_FADD_R            R100, R100, R108, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R109, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R110, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R111, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R104, R96, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R105, R97, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R106, R98, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R107, R99, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R108, R100, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R109, R101, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R110, R102, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R111, R103, 1, CTRL_WR(1, 1)
    S_FADD_R            R96, R96, R104, CTRL_WAIT(1, 1)
    S_FADD_R            R97, R97, R105, CTRL_WAIT(2, 1)
    S_FADD_R            R98, R98, R106, CTRL_WAIT(1, 1)
    S_FADD_R            R99, R99, R107, CTRL_WAIT(2, 1)
    S_FADD_R            R100, R100, R108, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R109, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R110, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R111, CTRL_WAIT(2, 1)
    ; sigmoid of the 8 gate values (uniform across lanes)
    S_FMUL_I            R96, R96, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R97, R97, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R98, R98, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R99, R99, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R100, R100, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R101, R101, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R102, R102, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R103, R103, F32_NEG_LOG2E, CTRL_ALU(1)
    S_MUFU              MUFU_EX2, R96, R96, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R97, R97, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R98, R98, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R99, R99, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R100, R100, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R101, R101, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R102, R102, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R103, R103, CTRL_WR(4, 1)
    S_FADD_I            R96, R96, F32_ONE, CTRL_WAIT(16, 1)
    S_FADD_I            R97, R97, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R98, R98, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R99, R99, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R100, R100, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R101, R101, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R102, R102, F32_ONE, CTRL_ALU(1)
    S_FADD_I            R103, R103, F32_ONE, CTRL_ALU(1)
    S_MUFU              MUFU_RCP, R96, R96, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R97, R97, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R98, R98, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R99, R99, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R100, R100, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R101, R101, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R102, R102, CTRL_WR(4, 1)
    S_MUFU              MUFU_RCP, R103, R103, CTRL_WR(4, 1)
    ; mixed[t] = 0.25 * sum_c xn[t][c] * sig[c][t]   (wait RCP SB4 + xn SB3)
    S_FMUL_R            R105, R56, R96, CTRL_WAIT(24, 4)
    S_FMUL_R            R106, R60, R97, CTRL_ALU(4)
    S_FFMA_R            R105, R57, R98, R105, CTRL_ALU(1)
    S_FFMA_R            R106, R61, R99, R106, CTRL_ALU(4)
    S_FFMA_R            R105, R58, R100, R105, CTRL_ALU(1)
    S_FFMA_R            R106, R62, R101, R106, CTRL_ALU(4)
    S_FFMA_R            R105, R59, R102, R105, CTRL_ALU(1)
    S_FFMA_R            R106, R63, R103, R106, CTRL_ALU(4)
    S_FMUL_I            R105, R105, 0x3e800000, CTRL_ALU(1)
    S_FMUL_I            R106, R106, 0x3e800000, CTRL_ALU(1)
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)          ; out_va
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R107, 0x184, CTRL_ALU(4)        ; batch
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R15, 0, CTRL_YLD(13) ; predicate feeds EXIT: needs 13
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_STG_E             R6, 0, R105, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P1, R107, 2, CTRL_YLD(13)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_STG_E             R6, 8192, R106, CTRL_ALU(6)
    FINISH

; ============================================================================
; k_gemv_q8p_b2_k4096  (planar Q8_0 GEMV, batch == 2, K == 4096; weights read once for both tokens)
;    grid = (M / 2, 1, 1), block = 128, regs = 128, shmem = 0x400
;    WK=4 warps split K, 2 rows per warp, 2 rows per CTA
;    Same c0 ABI as k_gemv_q8_1w single-matrix: 0x160 w(planar) 0x168 x 0x170 y 0x178 M
;    0x17c K 0x180 row_stride 0x184 flags (bit0 add_res, bit1 mul sigmoid(scale_va[t])) 0x188 scale_va
; ============================================================================
KERNEL k_gemv_q8p_b2_k4096
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va (planar)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x168, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R15, 0x16c, CTRL_ALU(1)
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(1)
    S_MOV_I             R5, 0x80808080, CTRL_ALU(4)
    S_SHF_R_U32_I       R3, R0, 5, CTRL_WAIT(3, 6)      ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_LOP3_I            R10, R3, 3, LOP3_AND, CTRL_ALU(1) ; kw
    S_SHF_R_U32_I       R11, R3, 2, CTRL_ALU(6)        ; rw
    S_IMAD_I            R11, R11, 2, RZ, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 2, R11, CTRL_ALU(6)    ; row0
    S_IMAD_WIDE_U32_I   R6, R1, 4352, R6, CTRL_ALU(1)     ; row0 base
    S_SHL_I             R13, R0, 4, CTRL_ALU(1)         ; lane*16
    S_IMAD_I            R10, R10, 1024, R13, CTRL_ALU(6)  ; col = kw*S*512 + lane*16
    S_IMAD_WIDE_U32_I   R8, R10, 1, R6, CTRL_ALU(1)     ; weight ptr
    S_SHF_R_U32_I       R11, R10, 5, CTRL_ALU(6)        ; block
    S_IMAD_I            R11, R11, 2, RZ, CTRL_ALU(6)
    S_IADD3_I           R11, R11, 4096, RZ, CTRL_ALU(6)   ; K + block*2
    S_IMAD_WIDE_U32_I   R12, R11, 1, R6, CTRL_ALU(1)    ; scale ptr
    S_IMAD_WIDE_U32_I   R14, R10, 4, R14, CTRL_ALU(6)   ; x ptr
    ; all loads up front: weights SB1, scales SB2, x SB3
    S_LDG_E_128         R80, R8, 0, CTRL_WR(1, 1)
    S_LDG_E_128         R84, R8, 512, CTRL_WR(1, 1)
    S_LDG_E_128         R88, R8, 4352, CTRL_WR(1, 1)
    S_LDG_E_128         R92, R8, 4864, CTRL_WR(1, 1)
    S_LDG_E_U16         R96, R12, 0, CTRL_WR(2, 1)
    S_LDG_E_U16         R97, R12, 32, CTRL_WR(2, 1)
    S_LDG_E_U16         R98, R12, 4352, CTRL_WR(2, 1)
    S_LDG_E_U16         R99, R12, 4384, CTRL_WR(2, 1)
    S_LDG_E_128         R16, R14, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R20, R14, 16, CTRL_WR(3, 1)
    S_LDG_E_128         R24, R14, 32, CTRL_WR(3, 1)
    S_LDG_E_128         R28, R14, 48, CTRL_WR(3, 1)
    S_LDG_E_128         R32, R14, 2048, CTRL_WR(3, 1)
    S_LDG_E_128         R36, R14, 2064, CTRL_WR(3, 1)
    S_LDG_E_128         R40, R14, 2080, CTRL_WR(3, 1)
    S_LDG_E_128         R44, R14, 2096, CTRL_WR(3, 1)
    S_LDG_E_128         R48, R14, 16384, CTRL_WR(3, 1)
    S_LDG_E_128         R52, R14, 16400, CTRL_WR(3, 1)
    S_LDG_E_128         R56, R14, 16416, CTRL_WR(3, 1)
    S_LDG_E_128         R60, R14, 16432, CTRL_WR(3, 1)
    S_LDG_E_128         R64, R14, 18432, CTRL_WR(3, 1)
    S_LDG_E_128         R68, R14, 18448, CTRL_WR(3, 1)
    S_LDG_E_128         R72, R14, 18464, CTRL_WR(3, 1)
    S_LDG_E_128         R76, R14, 18480, CTRL_WR(3, 1)
    S_MOV_I             R100, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R101, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R102, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R103, F32_ZERO, CTRL_ALU(1)
    ; ---- row 0 superchunk 0
    S_F16_TO_F32_H0     R116, R96, CTRL_WAIT(14, 1)
    S_LOP3_R            R112, R80, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R114, R108, R16, CTRL_ALU(1)
    S_FMUL_R            R115, R108, R48, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R17, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R49, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R18, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R50, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R19, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R51, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R81, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R20, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R52, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R21, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R53, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R22, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R54, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R23, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R55, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R82, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R24, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R56, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R25, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R57, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R26, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R58, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R27, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R59, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R83, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R28, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R60, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R29, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R61, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R30, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R62, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R31, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R63, R115, CTRL_ALU(4)
    S_FFMA_R            R100, R114, R116, R100, CTRL_ALU(1)
    S_FFMA_R            R101, R115, R116, R101, CTRL_ALU(4)
    ; ---- row 0 superchunk 1
    S_F16_TO_F32_H0     R116, R97, CTRL_ALU(1)
    S_LOP3_R            R112, R84, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R114, R108, R32, CTRL_ALU(1)
    S_FMUL_R            R115, R108, R64, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R33, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R65, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R34, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R66, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R35, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R67, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R85, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R36, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R68, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R37, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R69, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R38, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R70, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R39, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R71, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R86, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R40, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R72, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R41, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R73, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R42, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R74, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R43, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R75, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R87, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R44, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R76, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R45, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R77, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R46, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R78, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R47, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R79, R115, CTRL_ALU(4)
    S_FFMA_R            R100, R114, R116, R100, CTRL_ALU(1)
    S_FFMA_R            R101, R115, R116, R101, CTRL_ALU(4)
    ; ---- row 1 superchunk 0
    S_F16_TO_F32_H0     R116, R98, CTRL_ALU(1)
    S_LOP3_R            R112, R88, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R114, R108, R16, CTRL_ALU(1)
    S_FMUL_R            R115, R108, R48, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R17, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R49, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R18, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R50, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R19, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R51, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R89, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R20, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R52, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R21, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R53, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R22, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R54, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R23, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R55, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R90, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R24, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R56, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R25, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R57, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R26, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R58, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R27, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R59, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R91, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R28, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R60, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R29, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R61, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R30, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R62, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R31, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R63, R115, CTRL_ALU(4)
    S_FFMA_R            R102, R114, R116, R102, CTRL_ALU(1)
    S_FFMA_R            R103, R115, R116, R103, CTRL_ALU(4)
    ; ---- row 1 superchunk 1
    S_F16_TO_F32_H0     R116, R99, CTRL_ALU(1)
    S_LOP3_R            R112, R92, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R114, R108, R32, CTRL_ALU(1)
    S_FMUL_R            R115, R108, R64, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R33, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R65, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R34, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R66, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R35, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R67, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R93, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R36, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R68, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R37, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R69, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R38, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R70, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R39, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R71, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R94, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R40, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R72, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R41, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R73, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R42, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R74, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R43, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R75, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R95, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R44, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R76, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R45, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R77, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R46, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R78, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R47, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R79, R115, CTRL_ALU(4)
    S_FFMA_R            R102, R114, R116, R102, CTRL_ALU(1)
    S_FFMA_R            R103, R115, R116, R103, CTRL_ALU(4)
    ; warp reductions (4 sums)
    S_SHFL_BFLY         R16, R100, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R101, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R18, R102, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R103, 16, CTRL_WR(1, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R17, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R19, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R16, R100, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R101, 8, CTRL_WR(1, 1)
    S_SHFL_BFLY         R18, R102, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R103, 8, CTRL_WR(1, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R17, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R19, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R16, R100, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R101, 4, CTRL_WR(1, 1)
    S_SHFL_BFLY         R18, R102, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R103, 4, CTRL_WR(1, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R17, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R19, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R16, R100, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R101, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R18, R102, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R103, 2, CTRL_WR(1, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R17, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R19, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R16, R100, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R101, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R18, R102, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R103, 1, CTRL_WR(1, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R17, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R19, CTRL_WAIT(2, 1)
    ; cross-warp K reduction through shared memory (warp 0 finishes)
    S_SHL_I             R9, R3, 5, CTRL_ALU(6)          ; warp*32 bytes
    S_STS               R9, 0, R100, CTRL_RD(5, 1)
    S_STS               R9, 4, R101, CTRL_RD(5, 1)
    S_STS               R9, 8, R102, CTRL_RD(5, 1)
    S_STS               R9, 12, R103, CTRL_RD(5, 1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_ISETP_U32_I       CMP_NE, P0, R3, 0, CTRL_YLD(13) ; predicate feeds EXIT: needs 13
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_LDS               R16, RZ, 32, CTRL_WR(4, 1)
    S_LDS               R17, RZ, 36, CTRL_WR(4, 1)
    S_LDS               R18, RZ, 40, CTRL_WR(4, 1)
    S_LDS               R19, RZ, 44, CTRL_WR(4, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(16, 1)
    S_FADD_R            R101, R101, R17, CTRL_ALU(1)
    S_FADD_R            R102, R102, R18, CTRL_ALU(1)
    S_FADD_R            R103, R103, R19, CTRL_ALU(1)
    S_LDS               R16, RZ, 64, CTRL_WR(4, 1)
    S_LDS               R17, RZ, 68, CTRL_WR(4, 1)
    S_LDS               R18, RZ, 72, CTRL_WR(4, 1)
    S_LDS               R19, RZ, 76, CTRL_WR(4, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(16, 1)
    S_FADD_R            R101, R101, R17, CTRL_ALU(1)
    S_FADD_R            R102, R102, R18, CTRL_ALU(1)
    S_FADD_R            R103, R103, R19, CTRL_ALU(1)
    S_LDS               R16, RZ, 96, CTRL_WR(4, 1)
    S_LDS               R17, RZ, 100, CTRL_WR(4, 1)
    S_LDS               R18, RZ, 104, CTRL_WR(4, 1)
    S_LDS               R19, RZ, 108, CTRL_WR(4, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(16, 1)
    S_FADD_R            R101, R101, R17, CTRL_ALU(1)
    S_FADD_R            R102, R102, R18, CTRL_ALU(1)
    S_FADD_R            R103, R103, R19, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13) ; predicate feeds EXIT: needs 13
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_MOV_C0            R12, 0x184, CTRL_ALU(6)         ; flags
    S_LOP3_I            R13, R12, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA               .k_gemv_q8p_b2_k4096_nosig, PRED_P2, CTRL_ALU(5)
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)          ; scale_va
    S_MOV_C0            R7, 0x18c, CTRL_ALU(6)
    S_LDG_E             R16, R6, 0, CTRL_WR(2, 1)
    S_LDG_E             R17, R6, 4, CTRL_WR(2, 1)
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(4, 1)
    S_FMUL_I            R17, R17, F32_NEG_LOG2E, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(2, 1)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R17, R17, F32_ONE, CTRL_ALU(4)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(2, 1)
    S_FMUL_R            R100, R100, R16, CTRL_WAIT(4, 1)
    S_FMUL_R            R101, R101, R17, CTRL_ALU(1)
    S_FMUL_R            R102, R102, R16, CTRL_ALU(1)
    S_FMUL_R            R103, R103, R17, CTRL_ALU(1)
.k_gemv_q8p_b2_k4096_nosig:
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)          ; y_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R13, 0x178, CTRL_ALU(1)         ; M
    S_MOV_I             R11, 4, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)      ; y + row0 (token 0)
    S_IMAD_WIDE_U32_R   R8, R13, R11, R6, CTRL_ALU(4)   ; token 1 = + M
    S_LOP3_I            R13, R12, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P3, R13, 0, CTRL_YLD(13)
    S_BRA               .k_gemv_q8p_b2_k4096_store, PRED_P3, CTRL_ALU(5)
    S_LDG_E             R16, R6, 0, CTRL_WR(2, 1)
    S_LDG_E             R17, R8, 0, CTRL_WR(2, 1)
    S_LDG_E             R18, R6, 4, CTRL_WR(2, 1)
    S_LDG_E             R19, R8, 4, CTRL_WR(2, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(4, 1)
    S_FADD_R            R101, R101, R17, CTRL_ALU(1)
    S_FADD_R            R102, R102, R18, CTRL_ALU(1)
    S_FADD_R            R103, R103, R19, CTRL_ALU(1)
.k_gemv_q8p_b2_k4096_store:
    S_STG_E             R6, 0, R100, CTRL_ALU(1)
    S_STG_E             R8, 0, R101, CTRL_ALU(1)
    S_STG_E             R6, 4, R102, CTRL_ALU(1)
    S_STG_E             R8, 4, R103, CTRL_ALU(1)
    FINISH

; ============================================================================
; k_gemv_q8p_b2_k2048  (planar Q8_0 GEMV, batch == 2, K == 2048; weights read once for both tokens)
;    grid = (M / 4, 1, 1), block = 128, regs = 128, shmem = 0x400
;    WK=4 warps split K, 4 rows per warp, 4 rows per CTA
;    Same c0 ABI as k_gemv_q8_1w single-matrix: 0x160 w(planar) 0x168 x 0x170 y 0x178 M
;    0x17c K 0x180 row_stride 0x184 flags (bit0 add_res, bit1 mul sigmoid(scale_va[t])) 0x188 scale_va
; ============================================================================
KERNEL k_gemv_q8p_b2_k2048
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va (planar)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x168, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R15, 0x16c, CTRL_ALU(1)
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(1)
    S_MOV_I             R5, 0x80808080, CTRL_ALU(4)
    S_SHF_R_U32_I       R3, R0, 5, CTRL_WAIT(3, 6)      ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_LOP3_I            R10, R3, 3, LOP3_AND, CTRL_ALU(1) ; kw
    S_SHF_R_U32_I       R11, R3, 2, CTRL_ALU(6)        ; rw
    S_IMAD_I            R11, R11, 4, RZ, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R11, CTRL_ALU(6)    ; row0
    S_IMAD_WIDE_U32_I   R6, R1, 2176, R6, CTRL_ALU(1)     ; row0 base
    S_SHL_I             R13, R0, 4, CTRL_ALU(1)         ; lane*16
    S_IMAD_I            R10, R10, 512, R13, CTRL_ALU(6)  ; col = kw*S*512 + lane*16
    S_IMAD_WIDE_U32_I   R8, R10, 1, R6, CTRL_ALU(1)     ; weight ptr
    S_SHF_R_U32_I       R11, R10, 5, CTRL_ALU(6)        ; block
    S_IMAD_I            R11, R11, 2, RZ, CTRL_ALU(6)
    S_IADD3_I           R11, R11, 2048, RZ, CTRL_ALU(6)   ; K + block*2
    S_IMAD_WIDE_U32_I   R12, R11, 1, R6, CTRL_ALU(1)    ; scale ptr
    S_IMAD_WIDE_U32_I   R14, R10, 4, R14, CTRL_ALU(6)   ; x ptr
    ; all loads up front: weights SB1, scales SB2, x SB3
    S_LDG_E_128         R80, R8, 0, CTRL_WR(1, 1)
    S_LDG_E_128         R84, R8, 2176, CTRL_WR(1, 1)
    S_LDG_E_128         R88, R8, 4352, CTRL_WR(1, 1)
    S_LDG_E_128         R92, R8, 6528, CTRL_WR(1, 1)
    S_LDG_E_U16         R96, R12, 0, CTRL_WR(2, 1)
    S_LDG_E_U16         R97, R12, 2176, CTRL_WR(2, 1)
    S_LDG_E_U16         R98, R12, 4352, CTRL_WR(2, 1)
    S_LDG_E_U16         R99, R12, 6528, CTRL_WR(2, 1)
    S_LDG_E_128         R16, R14, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R20, R14, 16, CTRL_WR(3, 1)
    S_LDG_E_128         R24, R14, 32, CTRL_WR(3, 1)
    S_LDG_E_128         R28, R14, 48, CTRL_WR(3, 1)
    S_LDG_E_128         R32, R14, 8192, CTRL_WR(3, 1)
    S_LDG_E_128         R36, R14, 8208, CTRL_WR(3, 1)
    S_LDG_E_128         R40, R14, 8224, CTRL_WR(3, 1)
    S_LDG_E_128         R44, R14, 8240, CTRL_WR(3, 1)
    S_MOV_I             R100, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R101, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R102, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R103, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R104, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R105, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R106, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R107, F32_ZERO, CTRL_ALU(1)
    ; ---- row 0 superchunk 0
    S_F16_TO_F32_H0     R116, R96, CTRL_WAIT(14, 1)
    S_LOP3_R            R112, R80, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R114, R108, R16, CTRL_ALU(1)
    S_FMUL_R            R115, R108, R32, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R17, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R33, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R18, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R34, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R19, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R35, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R81, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R20, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R36, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R21, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R37, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R22, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R38, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R23, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R39, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R82, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R24, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R40, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R25, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R41, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R26, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R42, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R27, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R43, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R83, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R28, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R44, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R29, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R45, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R30, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R46, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R31, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R47, R115, CTRL_ALU(4)
    S_FFMA_R            R100, R114, R116, R100, CTRL_ALU(1)
    S_FFMA_R            R101, R115, R116, R101, CTRL_ALU(4)
    ; ---- row 1 superchunk 0
    S_F16_TO_F32_H0     R116, R97, CTRL_ALU(1)
    S_LOP3_R            R112, R84, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R114, R108, R16, CTRL_ALU(1)
    S_FMUL_R            R115, R108, R32, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R17, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R33, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R18, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R34, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R19, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R35, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R85, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R20, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R36, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R21, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R37, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R22, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R38, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R23, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R39, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R86, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R24, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R40, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R25, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R41, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R26, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R42, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R27, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R43, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R87, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R28, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R44, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R29, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R45, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R30, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R46, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R31, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R47, R115, CTRL_ALU(4)
    S_FFMA_R            R102, R114, R116, R102, CTRL_ALU(1)
    S_FFMA_R            R103, R115, R116, R103, CTRL_ALU(4)
    ; ---- row 2 superchunk 0
    S_F16_TO_F32_H0     R116, R98, CTRL_ALU(1)
    S_LOP3_R            R112, R88, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R114, R108, R16, CTRL_ALU(1)
    S_FMUL_R            R115, R108, R32, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R17, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R33, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R18, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R34, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R19, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R35, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R89, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R20, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R36, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R21, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R37, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R22, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R38, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R23, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R39, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R90, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R24, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R40, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R25, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R41, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R26, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R42, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R27, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R43, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R91, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R28, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R44, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R29, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R45, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R30, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R46, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R31, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R47, R115, CTRL_ALU(4)
    S_FFMA_R            R104, R114, R116, R104, CTRL_ALU(1)
    S_FFMA_R            R105, R115, R116, R105, CTRL_ALU(4)
    ; ---- row 3 superchunk 0
    S_F16_TO_F32_H0     R116, R99, CTRL_ALU(1)
    S_LOP3_R            R112, R92, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R114, R108, R16, CTRL_ALU(1)
    S_FMUL_R            R115, R108, R32, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R17, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R33, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R18, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R34, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R19, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R35, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R93, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R20, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R36, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R21, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R37, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R22, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R38, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R23, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R39, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R94, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R24, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R40, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R25, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R41, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R26, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R42, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R27, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R43, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R95, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R28, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R44, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R29, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R45, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R30, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R46, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R31, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R47, R115, CTRL_ALU(4)
    S_FFMA_R            R106, R114, R116, R106, CTRL_ALU(1)
    S_FFMA_R            R107, R115, R116, R107, CTRL_ALU(4)
    ; warp reductions (8 sums)
    S_SHFL_BFLY         R16, R100, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R101, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R18, R102, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R103, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R20, R104, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R21, R105, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R22, R106, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R23, R107, 16, CTRL_WR(1, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R17, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R19, CTRL_WAIT(2, 1)
    S_FADD_R            R104, R104, R20, CTRL_WAIT(1, 1)
    S_FADD_R            R105, R105, R21, CTRL_WAIT(2, 1)
    S_FADD_R            R106, R106, R22, CTRL_WAIT(1, 1)
    S_FADD_R            R107, R107, R23, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R16, R100, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R101, 8, CTRL_WR(1, 1)
    S_SHFL_BFLY         R18, R102, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R103, 8, CTRL_WR(1, 1)
    S_SHFL_BFLY         R20, R104, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R21, R105, 8, CTRL_WR(1, 1)
    S_SHFL_BFLY         R22, R106, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R23, R107, 8, CTRL_WR(1, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R17, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R19, CTRL_WAIT(2, 1)
    S_FADD_R            R104, R104, R20, CTRL_WAIT(1, 1)
    S_FADD_R            R105, R105, R21, CTRL_WAIT(2, 1)
    S_FADD_R            R106, R106, R22, CTRL_WAIT(1, 1)
    S_FADD_R            R107, R107, R23, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R16, R100, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R101, 4, CTRL_WR(1, 1)
    S_SHFL_BFLY         R18, R102, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R103, 4, CTRL_WR(1, 1)
    S_SHFL_BFLY         R20, R104, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R21, R105, 4, CTRL_WR(1, 1)
    S_SHFL_BFLY         R22, R106, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R23, R107, 4, CTRL_WR(1, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R17, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R19, CTRL_WAIT(2, 1)
    S_FADD_R            R104, R104, R20, CTRL_WAIT(1, 1)
    S_FADD_R            R105, R105, R21, CTRL_WAIT(2, 1)
    S_FADD_R            R106, R106, R22, CTRL_WAIT(1, 1)
    S_FADD_R            R107, R107, R23, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R16, R100, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R101, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R18, R102, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R103, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R20, R104, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R21, R105, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R22, R106, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R23, R107, 2, CTRL_WR(1, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R17, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R19, CTRL_WAIT(2, 1)
    S_FADD_R            R104, R104, R20, CTRL_WAIT(1, 1)
    S_FADD_R            R105, R105, R21, CTRL_WAIT(2, 1)
    S_FADD_R            R106, R106, R22, CTRL_WAIT(1, 1)
    S_FADD_R            R107, R107, R23, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R16, R100, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R101, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R18, R102, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R103, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R20, R104, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R21, R105, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R22, R106, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R23, R107, 1, CTRL_WR(1, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R17, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R19, CTRL_WAIT(2, 1)
    S_FADD_R            R104, R104, R20, CTRL_WAIT(1, 1)
    S_FADD_R            R105, R105, R21, CTRL_WAIT(2, 1)
    S_FADD_R            R106, R106, R22, CTRL_WAIT(1, 1)
    S_FADD_R            R107, R107, R23, CTRL_WAIT(2, 1)
    ; cross-warp K reduction through shared memory (warp 0 finishes)
    S_SHL_I             R9, R3, 5, CTRL_ALU(6)          ; warp*32 bytes
    S_STS               R9, 0, R100, CTRL_RD(5, 1)
    S_STS               R9, 4, R101, CTRL_RD(5, 1)
    S_STS               R9, 8, R102, CTRL_RD(5, 1)
    S_STS               R9, 12, R103, CTRL_RD(5, 1)
    S_STS               R9, 16, R104, CTRL_RD(5, 1)
    S_STS               R9, 20, R105, CTRL_RD(5, 1)
    S_STS               R9, 24, R106, CTRL_RD(5, 1)
    S_STS               R9, 28, R107, CTRL_RD(5, 1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_ISETP_U32_I       CMP_NE, P0, R3, 0, CTRL_YLD(13) ; predicate feeds EXIT: needs 13
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_LDS               R16, RZ, 32, CTRL_WR(4, 1)
    S_LDS               R17, RZ, 36, CTRL_WR(4, 1)
    S_LDS               R18, RZ, 40, CTRL_WR(4, 1)
    S_LDS               R19, RZ, 44, CTRL_WR(4, 1)
    S_LDS               R20, RZ, 48, CTRL_WR(4, 1)
    S_LDS               R21, RZ, 52, CTRL_WR(4, 1)
    S_LDS               R22, RZ, 56, CTRL_WR(4, 1)
    S_LDS               R23, RZ, 60, CTRL_WR(4, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(16, 1)
    S_FADD_R            R101, R101, R17, CTRL_ALU(1)
    S_FADD_R            R102, R102, R18, CTRL_ALU(1)
    S_FADD_R            R103, R103, R19, CTRL_ALU(1)
    S_FADD_R            R104, R104, R20, CTRL_ALU(1)
    S_FADD_R            R105, R105, R21, CTRL_ALU(1)
    S_FADD_R            R106, R106, R22, CTRL_ALU(1)
    S_FADD_R            R107, R107, R23, CTRL_ALU(1)
    S_LDS               R16, RZ, 64, CTRL_WR(4, 1)
    S_LDS               R17, RZ, 68, CTRL_WR(4, 1)
    S_LDS               R18, RZ, 72, CTRL_WR(4, 1)
    S_LDS               R19, RZ, 76, CTRL_WR(4, 1)
    S_LDS               R20, RZ, 80, CTRL_WR(4, 1)
    S_LDS               R21, RZ, 84, CTRL_WR(4, 1)
    S_LDS               R22, RZ, 88, CTRL_WR(4, 1)
    S_LDS               R23, RZ, 92, CTRL_WR(4, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(16, 1)
    S_FADD_R            R101, R101, R17, CTRL_ALU(1)
    S_FADD_R            R102, R102, R18, CTRL_ALU(1)
    S_FADD_R            R103, R103, R19, CTRL_ALU(1)
    S_FADD_R            R104, R104, R20, CTRL_ALU(1)
    S_FADD_R            R105, R105, R21, CTRL_ALU(1)
    S_FADD_R            R106, R106, R22, CTRL_ALU(1)
    S_FADD_R            R107, R107, R23, CTRL_ALU(1)
    S_LDS               R16, RZ, 96, CTRL_WR(4, 1)
    S_LDS               R17, RZ, 100, CTRL_WR(4, 1)
    S_LDS               R18, RZ, 104, CTRL_WR(4, 1)
    S_LDS               R19, RZ, 108, CTRL_WR(4, 1)
    S_LDS               R20, RZ, 112, CTRL_WR(4, 1)
    S_LDS               R21, RZ, 116, CTRL_WR(4, 1)
    S_LDS               R22, RZ, 120, CTRL_WR(4, 1)
    S_LDS               R23, RZ, 124, CTRL_WR(4, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(16, 1)
    S_FADD_R            R101, R101, R17, CTRL_ALU(1)
    S_FADD_R            R102, R102, R18, CTRL_ALU(1)
    S_FADD_R            R103, R103, R19, CTRL_ALU(1)
    S_FADD_R            R104, R104, R20, CTRL_ALU(1)
    S_FADD_R            R105, R105, R21, CTRL_ALU(1)
    S_FADD_R            R106, R106, R22, CTRL_ALU(1)
    S_FADD_R            R107, R107, R23, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13) ; predicate feeds EXIT: needs 13
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_MOV_C0            R12, 0x184, CTRL_ALU(6)         ; flags
    S_LOP3_I            R13, R12, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA               .k_gemv_q8p_b2_k2048_nosig, PRED_P2, CTRL_ALU(5)
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)          ; scale_va
    S_MOV_C0            R7, 0x18c, CTRL_ALU(6)
    S_LDG_E             R16, R6, 0, CTRL_WR(2, 1)
    S_LDG_E             R17, R6, 4, CTRL_WR(2, 1)
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(4, 1)
    S_FMUL_I            R17, R17, F32_NEG_LOG2E, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(2, 1)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R17, R17, F32_ONE, CTRL_ALU(4)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(2, 1)
    S_FMUL_R            R100, R100, R16, CTRL_WAIT(4, 1)
    S_FMUL_R            R101, R101, R17, CTRL_ALU(1)
    S_FMUL_R            R102, R102, R16, CTRL_ALU(1)
    S_FMUL_R            R103, R103, R17, CTRL_ALU(1)
    S_FMUL_R            R104, R104, R16, CTRL_ALU(1)
    S_FMUL_R            R105, R105, R17, CTRL_ALU(1)
    S_FMUL_R            R106, R106, R16, CTRL_ALU(1)
    S_FMUL_R            R107, R107, R17, CTRL_ALU(1)
.k_gemv_q8p_b2_k2048_nosig:
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)          ; y_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R13, 0x178, CTRL_ALU(1)         ; M
    S_MOV_I             R11, 4, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)      ; y + row0 (token 0)
    S_IMAD_WIDE_U32_R   R8, R13, R11, R6, CTRL_ALU(4)   ; token 1 = + M
    S_LOP3_I            R13, R12, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P3, R13, 0, CTRL_YLD(13)
    S_BRA               .k_gemv_q8p_b2_k2048_store, PRED_P3, CTRL_ALU(5)
    S_LDG_E             R16, R6, 0, CTRL_WR(2, 1)
    S_LDG_E             R17, R8, 0, CTRL_WR(2, 1)
    S_LDG_E             R18, R6, 4, CTRL_WR(2, 1)
    S_LDG_E             R19, R8, 4, CTRL_WR(2, 1)
    S_LDG_E             R20, R6, 8, CTRL_WR(2, 1)
    S_LDG_E             R21, R8, 8, CTRL_WR(2, 1)
    S_LDG_E             R22, R6, 12, CTRL_WR(2, 1)
    S_LDG_E             R23, R8, 12, CTRL_WR(2, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(4, 1)
    S_FADD_R            R101, R101, R17, CTRL_ALU(1)
    S_FADD_R            R102, R102, R18, CTRL_ALU(1)
    S_FADD_R            R103, R103, R19, CTRL_ALU(1)
    S_FADD_R            R104, R104, R20, CTRL_ALU(1)
    S_FADD_R            R105, R105, R21, CTRL_ALU(1)
    S_FADD_R            R106, R106, R22, CTRL_ALU(1)
    S_FADD_R            R107, R107, R23, CTRL_ALU(1)
.k_gemv_q8p_b2_k2048_store:
    S_STG_E             R6, 0, R100, CTRL_ALU(1)
    S_STG_E             R8, 0, R101, CTRL_ALU(1)
    S_STG_E             R6, 4, R102, CTRL_ALU(1)
    S_STG_E             R8, 4, R103, CTRL_ALU(1)
    S_STG_E             R6, 8, R104, CTRL_ALU(1)
    S_STG_E             R8, 8, R105, CTRL_ALU(1)
    S_STG_E             R6, 12, R106, CTRL_ALU(1)
    S_STG_E             R8, 12, R107, CTRL_ALU(1)
    FINISH

; ============================================================================
; k_gemv_q8p_b2_k512  (planar Q8_0 GEMV, batch == 2, K == 512; weights read once for both tokens)
;    grid = (M / 8, 1, 1), block = 128, regs = 128, shmem = 0x400
;    WK=1 warps split K, 2 rows per warp, 8 rows per CTA
;    Same c0 ABI as k_gemv_q8_1w single-matrix: 0x160 w(planar) 0x168 x 0x170 y 0x178 M
;    0x17c K 0x180 row_stride 0x184 flags (bit0 add_res, bit1 mul sigmoid(scale_va[t])) 0x188 scale_va
; ============================================================================
KERNEL k_gemv_q8p_b2_k512
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va (planar)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x168, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R15, 0x16c, CTRL_ALU(1)
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(1)
    S_MOV_I             R5, 0x80808080, CTRL_ALU(4)
    S_SHF_R_U32_I       R3, R0, 5, CTRL_WAIT(3, 6)      ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_LOP3_I            R10, R3, 0, LOP3_AND, CTRL_ALU(1) ; kw
    S_SHF_R_U32_I       R11, R3, 0, CTRL_ALU(6)        ; rw
    S_IMAD_I            R11, R11, 2, RZ, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 8, R11, CTRL_ALU(6)    ; row0
    S_IMAD_WIDE_U32_I   R6, R1, 544, R6, CTRL_ALU(1)     ; row0 base
    S_SHL_I             R13, R0, 4, CTRL_ALU(1)         ; lane*16
    S_IMAD_I            R10, R10, 512, R13, CTRL_ALU(6)  ; col = kw*S*512 + lane*16
    S_IMAD_WIDE_U32_I   R8, R10, 1, R6, CTRL_ALU(1)     ; weight ptr
    S_SHF_R_U32_I       R11, R10, 5, CTRL_ALU(6)        ; block
    S_IMAD_I            R11, R11, 2, RZ, CTRL_ALU(6)
    S_IADD3_I           R11, R11, 512, RZ, CTRL_ALU(6)   ; K + block*2
    S_IMAD_WIDE_U32_I   R12, R11, 1, R6, CTRL_ALU(1)    ; scale ptr
    S_IMAD_WIDE_U32_I   R14, R10, 4, R14, CTRL_ALU(6)   ; x ptr
    ; all loads up front: weights SB1, scales SB2, x SB3
    S_LDG_E_128         R80, R8, 0, CTRL_WR(1, 1)
    S_LDG_E_128         R84, R8, 544, CTRL_WR(1, 1)
    S_LDG_E_U16         R96, R12, 0, CTRL_WR(2, 1)
    S_LDG_E_U16         R97, R12, 544, CTRL_WR(2, 1)
    S_LDG_E_128         R16, R14, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R20, R14, 16, CTRL_WR(3, 1)
    S_LDG_E_128         R24, R14, 32, CTRL_WR(3, 1)
    S_LDG_E_128         R28, R14, 48, CTRL_WR(3, 1)
    S_LDG_E_128         R32, R14, 2048, CTRL_WR(3, 1)
    S_LDG_E_128         R36, R14, 2064, CTRL_WR(3, 1)
    S_LDG_E_128         R40, R14, 2080, CTRL_WR(3, 1)
    S_LDG_E_128         R44, R14, 2096, CTRL_WR(3, 1)
    S_MOV_I             R100, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R101, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R102, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R103, F32_ZERO, CTRL_ALU(1)
    ; ---- row 0 superchunk 0
    S_F16_TO_F32_H0     R116, R96, CTRL_WAIT(14, 1)
    S_LOP3_R            R112, R80, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R114, R108, R16, CTRL_ALU(1)
    S_FMUL_R            R115, R108, R32, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R17, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R33, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R18, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R34, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R19, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R35, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R81, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R20, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R36, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R21, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R37, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R22, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R38, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R23, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R39, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R82, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R24, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R40, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R25, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R41, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R26, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R42, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R27, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R43, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R83, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R28, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R44, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R29, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R45, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R30, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R46, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R31, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R47, R115, CTRL_ALU(4)
    S_FFMA_R            R100, R114, R116, R100, CTRL_ALU(1)
    S_FFMA_R            R101, R115, R116, R101, CTRL_ALU(4)
    ; ---- row 1 superchunk 0
    S_F16_TO_F32_H0     R116, R97, CTRL_ALU(1)
    S_LOP3_R            R112, R84, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FMUL_R            R114, R108, R16, CTRL_ALU(1)
    S_FMUL_R            R115, R108, R32, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R17, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R33, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R18, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R34, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R19, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R35, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R85, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R20, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R36, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R21, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R37, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R22, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R38, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R23, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R39, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R86, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R24, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R40, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R25, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R41, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R26, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R42, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R27, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R43, R115, CTRL_ALU(4)
    S_LOP3_R            R112, R87, R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R113, R112, 16, CTRL_ALU(1)
    S_LOP3_3I           R108, R112, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R109, R112, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R110, R113, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R111, R113, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R108, R108, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R109, R109, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R110, R110, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R111, R111, F32_NEG_MAGIC_B1_M128, CTRL_ALU(4)
    S_FFMA_R            R114, R108, R28, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R108, R44, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R109, R29, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R109, R45, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R110, R30, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R110, R46, R115, CTRL_ALU(1)
    S_FFMA_R            R114, R111, R31, R114, CTRL_ALU(1)
    S_FFMA_R            R115, R111, R47, R115, CTRL_ALU(4)
    S_FFMA_R            R102, R114, R116, R102, CTRL_ALU(1)
    S_FFMA_R            R103, R115, R116, R103, CTRL_ALU(4)
    ; warp reductions (4 sums)
    S_SHFL_BFLY         R16, R100, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R101, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R18, R102, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R103, 16, CTRL_WR(1, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R17, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R19, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R16, R100, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R101, 8, CTRL_WR(1, 1)
    S_SHFL_BFLY         R18, R102, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R103, 8, CTRL_WR(1, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R17, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R19, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R16, R100, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R101, 4, CTRL_WR(1, 1)
    S_SHFL_BFLY         R18, R102, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R103, 4, CTRL_WR(1, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R17, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R19, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R16, R100, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R101, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R18, R102, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R103, 2, CTRL_WR(1, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R17, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R19, CTRL_WAIT(2, 1)
    S_SHFL_BFLY         R16, R100, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R101, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R18, R102, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R103, 1, CTRL_WR(1, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(1, 1)
    S_FADD_R            R101, R101, R17, CTRL_WAIT(2, 1)
    S_FADD_R            R102, R102, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R103, R103, R19, CTRL_WAIT(2, 1)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13) ; predicate feeds EXIT: needs 13
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_MOV_C0            R12, 0x184, CTRL_ALU(6)         ; flags
    S_LOP3_I            R13, R12, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA               .k_gemv_q8p_b2_k512_nosig, PRED_P2, CTRL_ALU(5)
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)          ; scale_va
    S_MOV_C0            R7, 0x18c, CTRL_ALU(6)
    S_LDG_E             R16, R6, 0, CTRL_WR(2, 1)
    S_LDG_E             R17, R6, 4, CTRL_WR(2, 1)
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(4, 1)
    S_FMUL_I            R17, R17, F32_NEG_LOG2E, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(2, 1)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R17, R17, F32_ONE, CTRL_ALU(4)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(2, 1)
    S_FMUL_R            R100, R100, R16, CTRL_WAIT(4, 1)
    S_FMUL_R            R101, R101, R17, CTRL_ALU(1)
    S_FMUL_R            R102, R102, R16, CTRL_ALU(1)
    S_FMUL_R            R103, R103, R17, CTRL_ALU(1)
.k_gemv_q8p_b2_k512_nosig:
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)          ; y_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R13, 0x178, CTRL_ALU(1)         ; M
    S_MOV_I             R11, 4, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)      ; y + row0 (token 0)
    S_IMAD_WIDE_U32_R   R8, R13, R11, R6, CTRL_ALU(4)   ; token 1 = + M
    S_LOP3_I            R13, R12, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P3, R13, 0, CTRL_YLD(13)
    S_BRA               .k_gemv_q8p_b2_k512_store, PRED_P3, CTRL_ALU(5)
    S_LDG_E             R16, R6, 0, CTRL_WR(2, 1)
    S_LDG_E             R17, R8, 0, CTRL_WR(2, 1)
    S_LDG_E             R18, R6, 4, CTRL_WR(2, 1)
    S_LDG_E             R19, R8, 4, CTRL_WR(2, 1)
    S_FADD_R            R100, R100, R16, CTRL_WAIT(4, 1)
    S_FADD_R            R101, R101, R17, CTRL_ALU(1)
    S_FADD_R            R102, R102, R18, CTRL_ALU(1)
    S_FADD_R            R103, R103, R19, CTRL_ALU(1)
.k_gemv_q8p_b2_k512_store:
    S_STG_E             R6, 0, R100, CTRL_ALU(1)
    S_STG_E             R8, 0, R101, CTRL_ALU(1)
    S_STG_E             R6, 4, R102, CTRL_ALU(1)
    S_STG_E             R8, 4, R103, CTRL_ALU(1)
    FINISH

; ============================================================================
; 9. k_mtp_eh_combine
;    For MTP input: R_out[b, c, d] = e2[b, d] + h2[b, c, d]
;    grid = ((dim + 255) / 256, batch, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 e2_va          ([batch, dim])
;    c0[0x168] u64 h2_va          ([batch, 4*dim])
;    c0[0x170] u64 out_va         ([batch, 4*dim])
;    c0[0x178] u32 dim
; ============================================================================
KERNEL k_mtp_eh_combine
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6)
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_R            R13, R2, R10, R12, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(6)
    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)       ; e2[b, d]

    S_SHL_I             R14, R2, 2, CTRL_ALU(6)
    S_IMAD_R            R14, R14, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)
    S_SHL_I             R15, R10, 2, CTRL_ALU(4)

    %assign _c 0
    %rep 4
        S_LDG_E         R17, R6, 0, CTRL_WR(1, 4)
        %if _c == 0
            S_FADD_R    R17, R17, R16, CTRL_WAIT(3, 6)
        %else
            S_FADD_R    R17, R17, R16, CTRL_WAIT(2, 6)
        %endif
        S_STG_E         R8, 0, R17, CTRL_RD(5, 2)
        %if _c < 3
            S_IMAD_WIDE_U32_I R6, R15, 1, R6, CTRL_ALU(1)
            S_IMAD_WIDE_U32_I R8, R15, 1, R8, CTRL_WAIT(32, 6)
        %endif
        %assign _c _c+1
    %endrep
    FINISH

; ============================================================================
; 10. k_rmsnorm_sigmoid_heads
;     Qwen4 GDN output norm: y = rms_norm(o, eps) * ssm_norm * sigmoid(z)
;     grid = (hvalue, T, 1), block = 128, regs = 32, shmem = 0x400
; ============================================================================
KERNEL k_rmsnorm_sigmoid_heads
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(4)

    S_IMAD_I            R14, R1, 128, R0, CTRL_WAIT(7, 6)
    S_IMAD_R            R14, R2, R12, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R14, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R0,  4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R14, 4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(6)

    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R17, R6, 0, CTRL_WR(1, 1)
    S_LDG_E             R18, R8, 0, CTRL_WR(2, 1)

    S_LOP3_I            R19, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R20, R0, 5, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R19, 0, CTRL_ALU(1)
    S_SHL_I             R20, R20, 2, CTRL_ALU(1)

    ; Start sigmoid(z) = 1 / (1 + exp(-z))
    S_FMUL_I            R21, R18, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_EX2, R21, R21, CTRL_WR(3, 1)

    ; RMSNorm over 128 elements (wait bar 0 = sout)
    S_FMUL_R            R22, R16, R16, CTRL_WAIT(1, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R23, R22, _d, CTRL_WR(4, 4)
        S_FADD_R        R22, R22, R23, CTRL_WAIT(16, 6)
        %assign _d (_d >> 1)
    %endrep
    S_STS               R20, 0, R22, CTRL_ALU(4), PRED_P0
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS_128           R24, RZ, 0, CTRL_WR(4, 4)
    S_FADD_R            R22, R24, R25, CTRL_WAIT(16, 1)
    S_FADD_R            R23, R26, R27, CTRL_ALU(4)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FFMA_I            R22, R22, 0x3c000000, R13, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R22, R22, CTRL_WR(4, 1)

    ; Finish sigmoid(z) = 1 / (1 + exp(-z)) (wait bar 3)
    S_FADD_I            R21, R21, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R21, R21, CTRL_WR(3, 4)

    ; out = sout * inv_rms * w * sigmoid(z) (wait bars 1+3+4 = mask 26)
    S_FMUL_R            R16, R16, R22, CTRL_WAIT(26, 4)
    S_FMUL_R            R16, R16, R17, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R21, CTRL_ALU(6)
    S_STG_E             R10, 0, R16, CTRL_ALU(6)
    FINISH

; ============================================================================
; 11. k_gemv_q5k_1w
;     Turbo 4-warp/CTA (1 warp/row, 2-stage software pipelined) Q5_K GEMV!
;     Reuses EMIT_Q5K_COMPUTE_STAGE from kernels_decode.asm.
;     grid = ((M + 3) / 4, batch, 1), block = 128, regs = 64, shmem = 0x400
;     c0[0x160] u64 w_va, c0[0x168] u64 x_va, c0[0x170] u64 y_va
;     c0[0x178] u32 M, c0[0x17c] u32 K (mult of 256), c0[0x180] u32 row_stride, c0[0x184] u32 flags (bit0=add_res)
; ============================================================================
KERNEL k_gemv_q5k_1w
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R37, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 1)      ; warp = tid >> 5
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane = tid & 31
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)      ; row = cta_x*4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    ; Weight pointers: R6 = w_hdr, R10 = w_hdr + 48 + lane*4, R42 = w_hdr + 16 + (lane&7)*4
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_SHL_I             R5, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 48, RZ, CTRL_ALU(1)
    S_SHL_I             R12, R12, 2, CTRL_ALU(6)
    S_IADD3_I           R12, R12, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R12, 1, R6, CTRL_ALU(2)

    ; X pointer: x_va + (tok * K + (lane>>3)*64 + (lane&7)*4) * 4
    S_IMAD_R            R12, R37, R3, RZ, CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R8, R12, 4, R8, CTRL_ALU(6)
    S_SHF_R_U32_I       R5, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(6)
    S_IMAD_I            R5, R5, 256, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R5, 1, R8, CTRL_ALU(2)

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)          ; n_blocks = K / 256
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(6)

    ; Prologue: load Stage A (hdr->R12..15, qs->R30, qh->R31) + x (R16..23)
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R31, R42, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R6,  R28, Q5K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q5K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R28, Q5K_BLOCK_BYTES, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)

.q5_1w_lp:
    S_LDG_E_128         R48, R6,  0, CTRL_WR_RD_WAIT(2, 0, 0, 1), PRED_P1
    S_LDG_E             R52, R10, 0, CTRL_WR_RD_WAIT(2, 0, 0, 1), PRED_P1
    S_LDG_E             R53, R42, 0, CTRL_WR_RD_WAIT(2, 0, 0, 2), PRED_P1
    EMIT_Q5K_COMPUTE_STAGE 12, 30, 31, 2, 0
    S_BRA               .q5_1w_done, PRED_NP1, CTRL_ALU(5)

    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R6,  R28, Q5K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q5K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R28, Q5K_BLOCK_BYTES, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)

    S_LDG_E_128         R12, R6,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R30, R10, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R31, R42, 0, CTRL_WR_RD_WAIT(1, 0, 0, 2), PRED_P1
    EMIT_Q5K_COMPUTE_STAGE 48, 52, 53, 4, 0
    S_BRA               .q5_1w_done, PRED_NP1, CTRL_ALU(5)

    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R6,  R28, Q5K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q5K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R28, Q5K_BLOCK_BYTES, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_BRA               .q5_1w_lp, PRED_PT, CTRL_ALU(5)

.q5_1w_done:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_IMAD_R            R12, R37, R2, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               .q5_1w_st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
.q5_1w_st:
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    FINISH

; ============================================================================
; 12. k_mtp_pack_eh
;     Pack [enorm(emb) (dim) | hnorm(R)[c] (dim)] into dst[b*4 + c, 2*dim]
;     so blk.40.nextn.eh_proj.weight (Q5_K, K=2*dim, N=dim) runs in ONE GEMV!
;     grid = ((dim + 255) / 256, 4, batch), block = 256, regs = 32, shmem = 0x400
;     c0[0x160] u64 emb_norm_va    ([batch, dim])
;     c0[0x168] u64 hid_norm_va    ([batch, 4*dim])
;     c0[0x170] u64 dst_va         ([batch*4, 2*dim])
;     c0[0x178] u32 dim
; ============================================================================
KERNEL k_mtp_pack_eh
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; c (0..3)
    S_S2R               R3, SR_CTAID_Z, CTRL_WR(3, 1)   ; b (0..batch-1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(4)         ; dim

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(15, 6) ; d
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; emb_ptr = emb_va + (b * dim + d) * 4
    S_IMAD_R            R13, R3, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R13, 4, R4, CTRL_ALU(1)
    ; stream = b * 4 + c
    S_IMAD_I            R14, R3, 4, R2, CTRL_ALU(6)
    ; hid_ptr = hid_va + (stream * dim + d) * 4
    S_IMAD_R            R15, R14, R10, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R15, 4, R6, CTRL_ALU(1)
    ; dst_ptr = dst_va + (stream * 2*dim + d) * 4
    S_SHL_I             R16, R14, 1, CTRL_ALU(6)        ; stream * 2
    S_IMAD_R            R16, R16, R10, R12, CTRL_ALU(6) ; stream * 2*dim + d
    S_IMAD_WIDE_U32_I   R8, R16, 4, R8, CTRL_ALU(1)
    S_SHL_I             R17, R10, 2, CTRL_ALU(4)        ; dim * 4 bytes

    S_LDG_E             R18, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R19, R6, 0, CTRL_WR(1, 2)
    S_STG_E             R8, 0, R18, CTRL_WR_RD_WAIT(7, 5, 1, 2)
    S_IMAD_WIDE_U32_I   R8, R17, 1, R8, CTRL_WAIT(32, 6)
    S_STG_E             R8, 0, R19, CTRL_WAIT(2, 6)
    FINISH

; ============================================================================
; 13. k_vram_copy_128
;     High-bandwidth 128-bit GPU->GPU copy for MTP state snapshots/rollbacks.
;     grid = ((n_f32 + 1023) / 1024, 1, 1), block = 256, regs = 32, shmem = 0x400
;     c0[0x160] u64 dst_va
;     c0[0x168] u64 src_va
;     c0[0x170] u32 n_f32          (multiple of 4)
; ============================================================================
KERNEL k_vram_copy_128
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; dst_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; src_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(4)         ; n_f32

    S_IMAD_I            R12, R1, 256, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R12, R12, 2, CTRL_ALU(6)        ; idx = (cta*256 + tid) * 4
    S_ISETP_U32_R       CMP_GE, P0, R12, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(6)
    S_LDG_E_128         R16, R6, 0, CTRL_WR(0, 4)
    S_STG_E_128         R4, 0, R16, CTRL_WAIT(1, 6)
    FINISH

; ============================================================================
; 14. k_gemv_q8_b4
;     4-token shared-weight Q8_0 GEMV (reads every weight byte ONCE for batch=4!).
;     Supports any K % 32 == 0, flags bit0=add_res, bit1=mul_sigmoid(scale_va).
;     grid = ((M + 3) / 4, 1, 1), block = 128, regs = 48, shmem = 0x400
;     c0[0x160] u64 w_va, c0[0x168] u64 x_va, c0[0x170] u64 y_va
;     c0[0x178] u32 M, c0[0x17c] u32 K, c0[0x180] u32 row_stride, c0[0x184] u32 flags
;     c0[0x188] u64 scale_va
; ============================================================================
%macro GEMV_Q8_BN 2
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)         ; row_stride
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R24, F32_ZERO, CTRL_ALU(1)      ; acc0
    S_MOV_I             R25, F32_ZERO, CTRL_ALU(1)      ; acc1
%if %2 == 4
    S_MOV_I             R26, F32_ZERO, CTRL_ALU(1)      ; acc2
    S_MOV_I             R27, F32_ZERO, CTRL_ALU(4)      ; acc3
%else
    S_NOP               CTRL_ALU(4)
%endif

    S_SHF_R_U32_I       R23, R0, 5, CTRL_WAIT(3, 1)     ; warp = tid >> 5
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane = tid & 31
    S_IMAD_I            R1, R1, 4, R23, CTRL_ALU(6)     ; row = cta_x*4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Weight pointers: R4 = w_va + row*row_stride, R6 = R4 + 2 + lane
    S_IMAD_WIDE_U32_R   R4, R1, R22, R4, CTRL_ALU(6)
    S_IADD3_I           R23, R0, 2, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R23, 1, R4, CTRL_ALU(1)

    ; X pointers: x0..x{NB-1} spaced by K*4 bytes
    S_SHL_I             R22, R3, 2, CTRL_ALU(6)         ; K * 4
    S_IMAD_WIDE_U32_I   R8, R0, 4, R8, CTRL_ALU(6)      ; x0
    S_IMAD_WIDE_U32_I   R10, R22, 1, R8, CTRL_ALU(6)    ; x1
%if %2 == 4
    S_IMAD_WIDE_U32_I   R12, R22, 1, R10, CTRL_ALU(6)   ; x2
    S_IMAD_WIDE_U32_I   R14, R22, 1, R12, CTRL_ALU(2)   ; x3
%endif
    S_SHF_R_U32_I       R3, R3, 5, CTRL_ALU(4)          ; n_blocks = K / 32

%%lp:
    S_LDG_E_U16         R16, R4,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_S8          R17, R6,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R18, R8,  0, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R19, R10, 0, CTRL_WR_RD_WAIT(2, 0, 0, 1)
%if %2 == 4
    S_LDG_E             R20, R12, 0, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R21, R14, 0, CTRL_WR_RD_WAIT(2, 0, 0, 2)
%endif

    S_IMAD_WIDE_U32_I   R4,  R28, 34,  R4,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R6,  R28, 34,  R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 128, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R28, 128, R10, CTRL_ALU(1)
%if %2 == 4
    S_IMAD_WIDE_U32_I   R12, R28, 128, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R28, 128, R14, CTRL_ALU(1)
%endif
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(2)

    S_F16_TO_F32_H0     R16, R16, CTRL_WAIT(2, 1)
    ; Exact float(s8) without XU pipe: ((q + 128) | 0x4b000000) + (-8388736.0f)
    S_IADD3_I           R17, R17, 128, RZ, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 0x4b000000, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R17, R17, 0xcb000080, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R17, CTRL_ALU(6)      ; w = d * float(q)
    S_FFMA_R            R24, R16, R18, R24, CTRL_WAIT(4, 1)
%if %2 == 4
    S_FFMA_R            R25, R16, R19, R25, CTRL_ALU(1)
    S_FFMA_R            R26, R16, R20, R26, CTRL_ALU(1)
    S_FFMA_R            R27, R16, R21, R27, CTRL_ALU(4)
%else
    S_FFMA_R            R25, R16, R19, R25, CTRL_ALU(4)
%endif
    S_BRA               %%lp, PRED_P1, CTRL_ALU(5)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R16, R24, _d, CTRL_WR(1, 1)
%if %2 == 4
        S_SHFL_BFLY     R17, R25, _d, CTRL_WR(2, 1)
        S_SHFL_BFLY     R18, R26, _d, CTRL_WR(3, 1)
        S_SHFL_BFLY     R19, R27, _d, CTRL_WR(4, 4)
        S_FADD_R        R24, R24, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R25, R25, R17, CTRL_WAIT(4, 1)
        S_FADD_R        R26, R26, R18, CTRL_WAIT(8, 1)
        S_FADD_R        R27, R27, R19, CTRL_WAIT(16, 6)
%else
        S_SHFL_BFLY     R17, R25, _d, CTRL_WR(2, 4)
        S_FADD_R        R24, R24, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R25, R25, R17, CTRL_WAIT(4, 6)
%endif
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x170, CTRL_ALU(1)          ; y_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R22, 0x184, CTRL_ALU(1)         ; flags
    S_MOV_C0            R30, 0x188, CTRL_ALU(1)         ; scale_va
    S_MOV_C0            R31, 0x18c, CTRL_ALU(6)

    ; Optional mul_sigmoid(scale_va[0..NB-1]) when flags & 2
    S_LOP3_I            R23, R22, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R23, 0, CTRL_YLD(13)
    S_BRA               %%no_sig, PRED_P2, CTRL_ALU(5)
%if %2 == 4
    S_LDG_E_128         R16, R30, 0, CTRL_WR(1, 4)
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(2, 1)
    S_FMUL_I            R17, R17, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R18, R18, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R19, R19, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R18, R18, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R19, R19, CTRL_WR(4, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R17, R17, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R18, R18, F32_ONE, CTRL_WAIT(8, 1)
    S_FADD_I            R19, R19, F32_ONE, CTRL_WAIT(16, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R18, R18, CTRL_WR(3, 1)
    S_MUFU              MUFU_RCP, R19, R19, CTRL_WR(4, 4)
    S_FMUL_R            R24, R24, R16, CTRL_WAIT(2, 1)
    S_FMUL_R            R25, R25, R17, CTRL_WAIT(4, 1)
    S_FMUL_R            R26, R26, R18, CTRL_WAIT(8, 1)
    S_FMUL_R            R27, R27, R19, CTRL_WAIT(16, 6)
%else
    S_LDG_E_64          R16, R30, 0, CTRL_WR(1, 4)
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(2, 1)
    S_FMUL_I            R17, R17, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(2, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R17, R17, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(2, 4)
    S_FMUL_R            R24, R24, R16, CTRL_WAIT(2, 1)
    S_FMUL_R            R25, R25, R17, CTRL_WAIT(4, 6)
%endif
%%no_sig:
    ; Compute y0..y{NB-1} pointers
    S_SHL_I             R23, R2, 2, CTRL_ALU(6)         ; M * 4
    S_IMAD_WIDE_U32_I   R6,  R1,  4, R6,  CTRL_ALU(6)   ; y0
    S_IMAD_WIDE_U32_I   R8,  R23, 1, R6,  CTRL_ALU(6)   ; y1
%if %2 == 4
    S_IMAD_WIDE_U32_I   R10, R23, 1, R8,  CTRL_ALU(6)   ; y2
    S_IMAD_WIDE_U32_I   R12, R23, 1, R10, CTRL_ALU(6)   ; y3
%endif

    S_LOP3_I            R23, R22, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R23, 0, CTRL_YLD(13)
    S_BRA               %%st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R16, R6,  0, CTRL_WR(1, 1)
%if %2 == 4
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 1)
    S_LDG_E             R18, R10, 0, CTRL_WR(3, 1)
    S_LDG_E             R19, R12, 0, CTRL_WR(4, 4)
    S_FADD_R            R24, R24, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R25, R25, R17, CTRL_WAIT(4, 1)
    S_FADD_R            R26, R26, R18, CTRL_WAIT(8, 1)
    S_FADD_R            R27, R27, R19, CTRL_WAIT(16, 6)
%else
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 4)
    S_FADD_R            R24, R24, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R25, R25, R17, CTRL_WAIT(4, 6)
%endif
%%st:
    S_STG_E             R6,  0, R24, CTRL_ALU(1)
%if %2 == 4
    S_STG_E             R8,  0, R25, CTRL_ALU(1)
    S_STG_E             R10, 0, R26, CTRL_ALU(1)
    S_STG_E             R12, 0, R27, CTRL_ALU(6)
%else
    S_STG_E             R8,  0, R25, CTRL_ALU(6)
%endif
    FINISH
%endmacro

GEMV_Q8_BN k_gemv_q8_b4, 4
GEMV_Q8_BN k_gemv_q8_b2, 2

; ============================================================================
; 15. k_gemv_q5k_b4
;     4-token shared-weight Q5_K GEMV (reads every Q5_K block ONCE for batch=4!).
;     grid = ((M + 3) / 4, 1, 1), block = 128, regs = 64, shmem = 0x400
;     c0[0x160] u64 w_va, c0[0x168] u64 x_va, c0[0x170] u64 y_va
;     c0[0x178] u32 M, c0[0x17c] u32 K (mult of 256), c0[0x180] u32 row_stride, c0[0x184] u32 flags
; ============================================================================
%macro GEMV_Q5K_BN 2
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R44, F32_ZERO, CTRL_ALU(1)      ; acc0
    S_MOV_I             R45, F32_ZERO, CTRL_ALU(1)      ; acc1
%if %2 == 4
    S_MOV_I             R46, F32_ZERO, CTRL_ALU(1)      ; acc2
    S_MOV_I             R47, F32_ZERO, CTRL_ALU(4)      ; acc3
%else
    S_NOP               CTRL_ALU(4)
%endif

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    ; Weight pointers: R6 = w_hdr, R10 = w_qs, R42 = w_qh
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_SHL_I             R5, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 48, RZ, CTRL_ALU(1)
    S_SHL_I             R12, R12, 2, CTRL_ALU(6)
    S_IADD3_I           R12, R12, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R12, 1, R6, CTRL_ALU(2)

    ; X pointers: x0..x{NB-1} at lane offset + b * K * 4
    S_SHF_R_U32_I       R5, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(6)
    S_IMAD_I            R5, R5, 256, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R5, 1, R8, CTRL_ALU(6)      ; x0
    S_SHL_I             R5, R3, 2, CTRL_ALU(6)          ; K * 4
    S_IMAD_WIDE_U32_I   R48, R5, 1, R8,  CTRL_ALU(6)    ; x1
%if %2 == 4
    S_IMAD_WIDE_U32_I   R50, R5, 1, R48, CTRL_ALU(6)    ; x2
    S_IMAD_WIDE_U32_I   R52, R5, 1, R50, CTRL_ALU(2)    ; x3
%endif

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)          ; n_blocks = K / 256
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(6)

%%lp:
    ; Load Q5_K weight block ONCE + x0
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R31, R42, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)

    S_IMAD_WIDE_U32_I   R6,  R28, Q5K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q5K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R28, Q5K_BLOCK_BYTES, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 1024,            R8,  CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(2)

    ; Wait bar 1 (mask 2): decode scales + mins + 8 float weights into R32..R39!
    S_SHF_R_U32_I       R31, R31, 4, CTRL_WAIT(2, 4), PRED_P4
    S_SHF_R_U32_I       R31, R31, 2, CTRL_ALU(4), PRED_P5

    S_LOP3_I            R24, R31, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R31, 0x02020202, LOP3_AND, CTRL_ALU(4)
    S_SHL_I             R24, R24, 4, CTRL_ALU(1)
    S_SHL_I             R25, R25, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R30, 4, CTRL_ALU(4)
    S_LOP3_3I           R30, R30, 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1) ; 4x 5-bit q_lo
    S_LOP3_3I           R31, R26, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(4) ; 4x 5-bit q_hi

    ; Decode header scales/mins (R12=d|dmin, R13..15=scales[0..11])
    S_SHF_R_U32_I       R24, R13, 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R25, R14, 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R58, R15, 4, CTRL_ALU(4), PRED_P4
    S_LOP3_I            R24, R24, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R25, R25, 0x30303030, LOP3_AND, CTRL_ALU(4), PRED_P4
    S_F16_TO_F32_H0     R26, R12, CTRL_ALU(1)           ; d
    S_LOP3_3I           R13, R15, 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_F16_TO_F32_H1     R27, R12, CTRL_ALU(1)           ; dmin
    S_LOP3_3I           R14, R58, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(4), PRED_P4

    S_SHF_R_U32_I       R13, R13, 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       R14, R14, 16, CTRL_ALU(4), PRED_P5

    S_LOP3_3I           R24, R13, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R14, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R58, R13, 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R59, R14, 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1) ; sc_lo
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B0, CTRL_ALU(1) ; m_lo
    S_FADD_I            R58, R58, F32_NEG_MAGIC_B1, CTRL_ALU(1) ; sc_hi
    S_FADD_I            R59, R59, F32_NEG_MAGIC_B1, CTRL_ALU(4) ; m_hi

    ; ds_lo = d*sc_lo (R24), dm_lo = -dmin*m_lo (R25), ds_hi = d*sc_hi (R58), dm_hi = -dmin*m_hi (R59)
    S_FMUL_R            R24, R26, R24, CTRL_ALU(1)
    S_FMUL_R            R25, R27, R25, CTRL_ALU(1)
    S_FMUL_R            R58, R26, R58, CTRL_ALU(1)
    S_FMUL_R            R59, R27, R59, CTRL_ALU(4)
    S_LOP3_I            R25, R25, 0x80000000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R59, R59, 0x80000000, LOP3_XOR, CTRL_ALU(6)

    ; Materialize 8 dequantized float weights: w_lo[0..3] -> R32..35, w_hi[0..3] -> R36..39
    S_SHF_R_U32_I       R12, R30, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R13, R31, 16, CTRL_ALU(4)
    S_LOP3_3I           R32, R30, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R33, R30, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R12, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R12, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R31, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R37, R31, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R38, R13, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R39, R13, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(4)

    S_FADD_I            R32, R32, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R34, R34, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R37, R37, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R38, R38, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R39, R39, F32_NEG_MAGIC_B1, CTRL_ALU(4)

    S_FFMA_R            R32, R24, R32, R25, CTRL_ALU(1)
    S_FFMA_R            R33, R24, R33, R25, CTRL_ALU(1)
    S_FFMA_R            R34, R24, R34, R25, CTRL_ALU(1)
    S_FFMA_R            R35, R24, R35, R25, CTRL_ALU(1)
    S_FFMA_R            R36, R58, R36, R59, CTRL_ALU(1)
    S_FFMA_R            R37, R58, R37, R59, CTRL_ALU(1)
    S_FFMA_R            R38, R58, R38, R59, CTRL_ALU(1)
    S_FFMA_R            R39, R58, R39, R59, CTRL_ALU(4)

    ; Token 0 dot product (wait bar 3 & 4 = mask 24)
    S_FFMA_R            R44, R32, R16, R44, CTRL_WAIT(24, 4)
    S_FFMA_R            R44, R33, R17, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R34, R18, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R35, R19, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R36, R20, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R37, R21, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R38, R22, R44, CTRL_ALU(4)
    S_FFMA_R            R44, R39, R23, R44, CTRL_ALU(4)

    ; Token 1
    S_LDG_E_128         R16, R48, 0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R48, 128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R48, R28, 1024, R48, CTRL_WAIT(1, 2)
    S_FFMA_R            R45, R32, R16, R45, CTRL_WAIT(24, 4)
    S_FFMA_R            R45, R33, R17, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R34, R18, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R35, R19, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R36, R20, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R37, R21, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R38, R22, R45, CTRL_ALU(4)
    S_FFMA_R            R45, R39, R23, R45, CTRL_ALU(4)

%if %2 == 4
    ; Token 2
    S_LDG_E_128         R16, R50, 0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R50, 128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R50, R28, 1024, R50, CTRL_WAIT(1, 2)
    S_FFMA_R            R46, R32, R16, R46, CTRL_WAIT(24, 4)
    S_FFMA_R            R46, R33, R17, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R34, R18, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R35, R19, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R36, R20, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R37, R21, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R38, R22, R46, CTRL_ALU(4)
    S_FFMA_R            R46, R39, R23, R46, CTRL_ALU(4)

    ; Token 3
    S_LDG_E_128         R16, R52, 0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R52, 128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R52, R28, 1024, R52, CTRL_WAIT(1, 2)
    S_FFMA_R            R47, R32, R16, R47, CTRL_WAIT(24, 4)
    S_FFMA_R            R47, R33, R17, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R34, R18, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R35, R19, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R36, R20, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R37, R21, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R38, R22, R47, CTRL_ALU(4)
    S_FFMA_R            R47, R39, R23, R47, CTRL_ALU(4)
%endif
    S_BRA               %%lp, PRED_P1, CTRL_ALU(5)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R16, R44, _d, CTRL_WR(1, 1)
%if %2 == 4
        S_SHFL_BFLY     R17, R45, _d, CTRL_WR(2, 1)
        S_SHFL_BFLY     R18, R46, _d, CTRL_WR(3, 1)
        S_SHFL_BFLY     R19, R47, _d, CTRL_WR(4, 4)
        S_FADD_R        R44, R44, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R45, R45, R17, CTRL_WAIT(4, 1)
        S_FADD_R        R46, R46, R18, CTRL_WAIT(8, 1)
        S_FADD_R        R47, R47, R19, CTRL_WAIT(16, 6)
%else
        S_SHFL_BFLY     R17, R45, _d, CTRL_WR(2, 4)
        S_FADD_R        R44, R44, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R45, R45, R17, CTRL_WAIT(4, 6)
%endif
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_SHL_I             R23, R2, 2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R1,  4, R6,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R23, 1, R6,  CTRL_ALU(6)
%if %2 == 4
    S_IMAD_WIDE_U32_I   R10, R23, 1, R8,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R23, 1, R10, CTRL_ALU(6)
%endif
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               %%st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R16, R6,  0, CTRL_WR(1, 1)
%if %2 == 4
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 1)
    S_LDG_E             R18, R10, 0, CTRL_WR(3, 1)
    S_LDG_E             R19, R12, 0, CTRL_WR(4, 4)
    S_FADD_R            R44, R44, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R45, R45, R17, CTRL_WAIT(4, 1)
    S_FADD_R            R46, R46, R18, CTRL_WAIT(8, 1)
    S_FADD_R            R47, R47, R19, CTRL_WAIT(16, 6)
%else
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 4)
    S_FADD_R            R44, R44, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R45, R45, R17, CTRL_WAIT(4, 6)
%endif
%%st:
    S_STG_E             R6,  0, R44, CTRL_ALU(1)
%if %2 == 4
    S_STG_E             R8,  0, R45, CTRL_ALU(1)
    S_STG_E             R10, 0, R46, CTRL_ALU(1)
    S_STG_E             R12, 0, R47, CTRL_ALU(6)
%else
    S_STG_E             R8,  0, R45, CTRL_ALU(6)
%endif
    FINISH
%endmacro

GEMV_Q5K_BN k_gemv_q5k_b4, 4
GEMV_Q5K_BN k_gemv_q5k_b2, 2

; ============================================================================
; 16. k_gemv_q6k_b4
;     4-token shared-weight Q6_K GEMV (reads lm_head / hc_up ONCE for batch=4!).
;     grid = ((M + 3) / 4, 1, 1), block = 128, regs = 64, shmem = 0x400
;     c0[0x160] u64 w_va, c0[0x168] u64 x_va, c0[0x170] u64 y_va
;     c0[0x178] u32 M, c0[0x17c] u32 K (mult of 256), c0[0x180] u32 row_stride, c0[0x184] u32 flags
; ============================================================================
%macro GEMV_Q6K_BN 2
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R44, F32_ZERO, CTRL_ALU(1)      ; acc0
    S_MOV_I             R45, F32_ZERO, CTRL_ALU(1)      ; acc1
%if %2 == 4
    S_MOV_I             R46, F32_ZERO, CTRL_ALU(1)      ; acc2
    S_MOV_I             R47, F32_ZERO, CTRL_ALU(4)      ; acc3
%else
    S_NOP               CTRL_ALU(4)
%endif

    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)

    S_SHF_R_U32_I       R16, R0, 4, CTRL_ALU(1)
    S_LOP3_I            R17, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R18, R17, 3, CTRL_ALU(1)
    S_SHL_I             R19, R17, 1, CTRL_ALU(6)

    S_IMAD_I            R20, R16, 64, R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R20, 1, R6, CTRL_ALU(2)    ; ql ptr

    S_IMAD_I            R20, R16, 32, R19, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R20, 1, R6, CTRL_ALU(2)    ; qh ptr

    S_IMAD_I            R20, R16, 8, R18, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R20, 1, R6, CTRL_ALU(2)    ; sc ptr

    S_SHL_I             R20, R17, 3, CTRL_ALU(6)
    S_IMAD_I            R20, R16, 512, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R20, 1, R8,  CTRL_ALU(6)   ; x0
    S_SHL_I             R20, R3, 2, CTRL_ALU(6)         ; K * 4
    S_IMAD_WIDE_U32_I   R48, R20, 1, R8,  CTRL_ALU(6)   ; x1
%if %2 == 4
    S_IMAD_WIDE_U32_I   R50, R20, 1, R48, CTRL_ALU(6)   ; x2
    S_IMAD_WIDE_U32_I   R52, R20, 1, R50, CTRL_ALU(2)   ; x3
%endif

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)          ; n_blocks = K / 256
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)

%%lp:
    S_LDG_E_U16         R16, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_U16         R17, R10, 32,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_U16         R18, R12, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_S8          R30, R14, 0,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_S8          R31, R14, 2,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_S8          R32, R14, 4,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_S8          R33, R14, 6,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_U16         R34, R6,  208, CTRL_WR_RD_WAIT(2, 0, 0, 2)

    S_IMAD_WIDE_U32_I   R6,  R28, Q6K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R28, Q6K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R28, Q6K_BLOCK_BYTES, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R28, Q6K_BLOCK_BYTES, R14, CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(2)

    ; Convert scales * d -> R30..R33
    S_IADD3_I           R30, R30, I32_MAGIC_S8_BIAS, RZ, CTRL_WAIT(4, 1)
    S_IADD3_I           R31, R31, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R32, R32, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_IADD3_I           R33, R33, I32_MAGIC_S8_BIAS, RZ, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R34, CTRL_ALU(2)
    S_FADD_I            R30, R30, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R31, R31, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R32, R32, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(1)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_S8_BIAS, CTRL_ALU(4)
    S_FMUL_R            R30, R30, R34, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R34, CTRL_ALU(1)
    S_FMUL_R            R32, R32, R34, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R34, CTRL_ALU(4)

    ; Group 1 (offset 0, scale R30)
    S_LDG_E_64          R20, R8,  0, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_64          R22, R48, 0, CTRL_WR_RD_WAIT(3, 0, 0, 1)
%if %2 == 4
    S_LDG_E_64          R24, R50, 0, CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_LDG_E_64          R26, R52, 0, CTRL_WR_RD_WAIT(4, 0, 0, 1)
%endif
    S_LOP3_I            R19, R18, 0x0303, LOP3_AND, CTRL_WAIT(2, 6)
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)
    S_LOP3_3I           R19, R16, 0x0f0f, R19, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R35, R35, R30, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R30, CTRL_ALU(4)
    S_FFMA_R            R44, R35, R20, R44, CTRL_WAIT(8, 1)
    S_FFMA_R            R45, R35, R22, R45, CTRL_ALU(4)
    S_FFMA_R            R44, R36, R21, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R36, R23, R45, CTRL_ALU(4)
%if %2 == 4
    S_FFMA_R            R46, R35, R24, R46, CTRL_WAIT(16, 1)
    S_FFMA_R            R47, R35, R26, R47, CTRL_ALU(4)
    S_FFMA_R            R46, R36, R25, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R36, R27, R47, CTRL_ALU(4)
%endif

    ; Group 2 (offset 128, scale R31)
    S_LDG_E_64          R20, R8,  128, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_64          R22, R48, 128, CTRL_WR_RD_WAIT(3, 0, 0, 1)
%if %2 == 4
    S_LDG_E_64          R24, R50, 128, CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_LDG_E_64          R26, R52, 128, CTRL_WR_RD_WAIT(4, 0, 0, 1)
%endif
    S_LOP3_I            R19, R18, 0x0c0c, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)
    S_LOP3_3I           R19, R17, 0x0f0f, R19, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R35, R35, R31, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R31, CTRL_ALU(4)
    S_FFMA_R            R44, R35, R20, R44, CTRL_WAIT(8, 1)
    S_FFMA_R            R45, R35, R22, R45, CTRL_ALU(4)
    S_FFMA_R            R44, R36, R21, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R36, R23, R45, CTRL_ALU(4)
%if %2 == 4
    S_FFMA_R            R46, R35, R24, R46, CTRL_WAIT(16, 1)
    S_FFMA_R            R47, R35, R26, R47, CTRL_ALU(4)
    S_FFMA_R            R46, R36, R25, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R36, R27, R47, CTRL_ALU(4)
%endif

    ; Group 3 (offset 256, scale R32)
    S_LDG_E_64          R20, R8,  256, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_64          R22, R48, 256, CTRL_WR_RD_WAIT(3, 0, 0, 1)
%if %2 == 4
    S_LDG_E_64          R24, R50, 256, CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_LDG_E_64          R26, R52, 256, CTRL_WR_RD_WAIT(4, 0, 0, 1)
%endif
    S_SHF_R_U32_I       R16, R16, 4, CTRL_ALU(1)
    S_LOP3_I            R19, R18, 0x3030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R19, R16, 0x0f0f, R19, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R35, R35, R32, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R32, CTRL_ALU(4)
    S_FFMA_R            R44, R35, R20, R44, CTRL_WAIT(8, 1)
    S_FFMA_R            R45, R35, R22, R45, CTRL_ALU(4)
    S_FFMA_R            R44, R36, R21, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R36, R23, R45, CTRL_ALU(4)
%if %2 == 4
    S_FFMA_R            R46, R35, R24, R46, CTRL_WAIT(16, 1)
    S_FFMA_R            R47, R35, R26, R47, CTRL_ALU(4)
    S_FFMA_R            R46, R36, R25, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R36, R27, R47, CTRL_ALU(4)
%endif

    ; Group 4 (offset 384, scale R33) + advance x0..x{NB-1}
    S_LDG_E_64          R20, R8,  384, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_64          R22, R48, 384, CTRL_WR_RD_WAIT(3, 0, 0, 2)
%if %2 == 4
    S_LDG_E_64          R24, R50, 384, CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_LDG_E_64          R26, R52, 384, CTRL_WR_RD_WAIT(4, 0, 0, 2)
%endif
    S_IMAD_WIDE_U32_I   R8,  R28, 1024, R8,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R48, R28, 1024, R48, CTRL_ALU(1)
%if %2 == 4
    S_IMAD_WIDE_U32_I   R50, R28, 1024, R50, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R28, 1024, R52, CTRL_ALU(1)
%endif
    S_SHF_R_U32_I       R17, R17, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R18, 2, CTRL_ALU(6)
    S_LOP3_I            R19, R18, 0x3030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R19, R17, 0x0f0f, R19, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R35, R19, 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R36, R19, 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(4)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B0_M32, CTRL_ALU(1)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_B1_M32, CTRL_ALU(4)
    S_FMUL_R            R35, R35, R33, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R33, CTRL_ALU(4)
    S_FFMA_R            R44, R35, R20, R44, CTRL_WAIT(8, 1)
    S_FFMA_R            R45, R35, R22, R45, CTRL_ALU(4)
    S_FFMA_R            R44, R36, R21, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R36, R23, R45, CTRL_ALU(4)
%if %2 == 4
    S_FFMA_R            R46, R35, R24, R46, CTRL_WAIT(16, 1)
    S_FFMA_R            R47, R35, R26, R47, CTRL_ALU(4)
    S_FFMA_R            R46, R36, R25, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R36, R27, R47, CTRL_ALU(4)
%endif
    S_BRA               %%lp, PRED_P1, CTRL_ALU(5)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R16, R44, _d, CTRL_WR(1, 1)
%if %2 == 4
        S_SHFL_BFLY     R17, R45, _d, CTRL_WR(2, 1)
        S_SHFL_BFLY     R18, R46, _d, CTRL_WR(3, 1)
        S_SHFL_BFLY     R19, R47, _d, CTRL_WR(4, 4)
        S_FADD_R        R44, R44, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R45, R45, R17, CTRL_WAIT(4, 1)
        S_FADD_R        R46, R46, R18, CTRL_WAIT(8, 1)
        S_FADD_R        R47, R47, R19, CTRL_WAIT(16, 6)
%else
        S_SHFL_BFLY     R17, R45, _d, CTRL_WR(2, 4)
        S_FADD_R        R44, R44, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R45, R45, R17, CTRL_WAIT(4, 6)
%endif
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)
    S_MOV_C0            R14, 0x184, CTRL_ALU(6)
    S_SHL_I             R23, R2, 2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R1,  4, R6,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R23, 1, R6,  CTRL_ALU(6)
%if %2 == 4
    S_IMAD_WIDE_U32_I   R10, R23, 1, R8,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R23, 1, R10, CTRL_ALU(6)
%endif
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_BRA               %%st, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R16, R6,  0, CTRL_WR(1, 1)
%if %2 == 4
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 1)
    S_LDG_E             R18, R10, 0, CTRL_WR(3, 1)
    S_LDG_E             R19, R12, 0, CTRL_WR(4, 4)
    S_FADD_R            R44, R44, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R45, R45, R17, CTRL_WAIT(4, 1)
    S_FADD_R            R46, R46, R18, CTRL_WAIT(8, 1)
    S_FADD_R            R47, R47, R19, CTRL_WAIT(16, 6)
%else
    S_LDG_E             R17, R8,  0, CTRL_WR(2, 4)
    S_FADD_R            R44, R44, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R45, R45, R17, CTRL_WAIT(4, 6)
%endif
%%st:
    S_STG_E             R6,  0, R44, CTRL_ALU(1)
%if %2 == 4
    S_STG_E             R8,  0, R45, CTRL_ALU(1)
    S_STG_E             R10, 0, R46, CTRL_ALU(1)
    S_STG_E             R12, 0, R47, CTRL_ALU(6)
%else
    S_STG_E             R8,  0, R45, CTRL_ALU(6)
%endif
    FINISH
%endmacro

GEMV_Q6K_BN k_gemv_q6k_b4, 4
GEMV_Q6K_BN k_gemv_q6k_b2, 2
