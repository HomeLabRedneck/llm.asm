; Head dimension 256, FP16 cache. One warp computes 16 queries and a
; 64-channel value panel. The host selects complete 16-token causal tiles.
; R96..159 hold all Q fragments. R160..191 hold the FP32 output fragments.
KERNEL k_flash256_half
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R R3, SR_CTAID_Z, CTRL_WR(3, 1)
    S_MOV_C0 R10, 0x160, CTRL_ALU(1)
    S_MOV_C0 R11, 0x164, CTRL_ALU(1)
    S_MOV_C0 R14, 0x168, CTRL_ALU(1)
    S_MOV_C0 R15, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R80, 0x170, CTRL_ALU(1)
    S_MOV_C0 R81, 0x174, CTRL_ALU(1)
    S_MOV_C0 R26, 0x178, CTRL_ALU(1)
    S_MOV_C0 R27, 0x17c, CTRL_ALU(1)
    S_MOV_C0 R22, 0x180, CTRL_ALU(1)
    S_MOV_C0 R23, 0x184, CTRL_ALU(1)
    S_MOV_C0 R6, 0x1a4, CTRL_ALU(1)     ; qwidth
    S_MOV_C0 R7, 0x1a8, CTRL_ALU(1)     ; kvwidth
    S_MOV_C0 R39, 0x1ac, CTRL_ALU(1)    ; position before this batch
    S_MOV_C0 R9, 0x198, CTRL_ALU(4)     ; log2 GQA group size
    S_SHF_R_U32_I R4, R0, 2, CTRL_WAIT(15, 1)
    S_LOP3_I R5, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R5, R5, 1, CTRL_ALU(1)      ; pair column
    S_SHL_I R2, R2, 4, CTRL_ALU(1)      ; tile's first query
    S_SHL_I R3, R3, 6, CTRL_ALU(6)
    S_IADD3_R R39, R39, R2, RZ, CTRL_ALU(1)
    S_IADD3_R R8, R2, R4, RZ, CTRL_ALU(6)
    S_IMAD_R R8, R8, R6, RZ, CTRL_ALU(6)
    S_IMAD_I R8, R1, 256, R8, CTRL_ALU(6)
    S_IADD3_R R32, R8, R5, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R32, 4, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R12, R6, 32, R10, CTRL_ALU(1)
    S_IADD3_R R32, R32, R3, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R22, R32, 4, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R24, R6, 32, R22, CTRL_ALU(1)
    S_IADD3_R R32, R32, R8, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R26, R32, 4, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R28, R6, 64, R26, CTRL_ALU(1)
    S_MOV_R R8, R1, CTRL_ALU(6)
.kh:
    S_ISETP_U32_I CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_BRA .kh_done, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I R8, R8, 1, CTRL_ALU(1)
    S_IADD3_I R9, R9, -1, RZ, CTRL_ALU(6)
    S_BRA .kh, PRED_PT, CTRL_ALU(5)
.kh_done:
    S_IMAD_I R32, R8, 256, R5, CTRL_ALU(6)
    S_IMAD_R R32, R4, R7, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R14, R32, 2, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R16, R7, 16, R14, CTRL_ALU(1)
    S_SHF_R_U32_I R32, R0, 3, CTRL_ALU(1)
    S_LOP3_I R33, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I R33, R33, 8, R3, CTRL_ALU(6)
    S_IMAD_I R33, R8, 256, R33, CTRL_ALU(6)
    S_IMAD_R R32, R32, R7, R33, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R80, R32, 2, R80, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R82, R7, 8, R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R84, R7, 16, R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R86, R7, 24, R80, CTRL_ALU(1)
    S_SHL_I R30, R0, 4, CTRL_ALU(1)
    S_SHF_R_U32_I R31, R0, 4, CTRL_ALU(1)
    S_LOP3_I R32, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I R31, R32, 128, R31, CTRL_ALU(6)
    ; Each lane owns two adjacent channels of query g and query g+8.
    %assign _k 0
    %rep 16
        S_LDG_E_64 R64, R10, (_k*64), CTRL_WR(0, 1)
        S_LDG_E_64 R66, R12, (_k*64), CTRL_WR(1, 1)
        S_LDG_E_64 R68, R10, (_k*64+32), CTRL_WR(2, 1)
        S_LDG_E_64 R70, R12, (_k*64+32), CTRL_WR(3, 1)
        S_F32_TO_F16_PACK (96+_k*4), R65, R64, CTRL_WAIT(1, 1)
        S_F32_TO_F16_PACK (97+_k*4), R67, R66, CTRL_WAIT(2, 1)
        S_F32_TO_F16_PACK (98+_k*4), R69, R68, CTRL_WAIT(4, 1)
        S_F32_TO_F16_PACK (99+_k*4), R71, R70, CTRL_WAIT(8, 4)
        %assign _k _k+1
    %endrep
    S_MOV_R R32, R4, CTRL_ALU(1)
    S_IADD3_I R33, R4, 8, RZ, CTRL_ALU(1)
    S_MOV_R R34, R5, CTRL_ALU(1)
    S_IADD3_I R35, R5, 1, RZ, CTRL_ALU(1)
    S_IADD3_I R36, R5, 8, RZ, CTRL_ALU(1)
    S_IADD3_I R37, R5, 9, RZ, CTRL_ALU(1)
    S_MOV_I R38, 0, CTRL_ALU(1)
    S_MOV_I R40, 0xff800000, CTRL_ALU(1)
    S_MOV_I R41, 0xff800000, CTRL_ALU(1)
    S_MOV_I R42, 0, CTRL_ALU(1)
    S_MOV_I R43, 0, CTRL_ALU(1)
    %assign _i 0
    %rep 32
        S_MOV_I (160+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
.tile:
    ; Stage 16 rows x 64 FP16 values while the warp multiplies Q by K.
    %assign _i 0
    %rep 4
        S_LDG_E_128 (64+4*_i), (80+2*_i), 0, CTRL_WR(_i, 1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 4
        S_STS_128 R30, (_i*512), (64+4*_i), CTRL_RD_WAIT(4, (1 << _i), 1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_MOV_I (48+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_NOP CTRL_WAIT(16, 1)
    %assign _k 0
    %rep 4
        %assign _i 0
        %rep 4
            S_LDG_E (64+4*_i), R14, ((_k+_i)*32), CTRL_WR(_i, 1)
            S_LDG_E (65+4*_i), R14, ((_k+_i)*32+16), CTRL_WR(_i, 1)
            S_LDG_E (66+4*_i), R16, ((_k+_i)*32), CTRL_WR(_i, 1)
            S_LDG_E (67+4*_i), R16, ((_k+_i)*32+16), CTRL_WR(_i, 1)
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 4
            S_HMMA_16816_F32 R48, (96+4*(_k+_i)), (64+4*_i), R48, CTRL_WAIT((1<<_i), 4)
            S_HMMA_16816_F32 R52, (96+4*(_k+_i)), (66+4*_i), R52, CTRL_ALU(4)
            %assign _i _i+1
        %endrep
        %assign _k _k+4
    %endrep
    S_ISETP_U32_R CMP_EQ, P4, R38, R39, CTRL_YLD(13)
    S_NOP CTRL_YLD(12)
    %assign _i 0
    %rep 8
        S_FMUL_I (48+_i), (48+_i), 0x3d800000, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_BRA .scores, PRED_NP4, CTRL_ALU(5)
    %assign _i 0
    %rep 8
        S_ISETP_U32_R CMP_GT, P0, (34+(_i>>2)*2+(_i&1)), (32+((_i>>1)&1)), CTRL_YLD(13)
        S_MOV_I (48+_i), 0xff800000, CTRL_ALU(1), PRED_P0
        %assign _i _i+1
    %endrep
.scores:
    ; Softmax statistics are shared by the four lanes of each query row.
    %assign _r 0
    %rep 2
        S_FMAX_R R56, (48+2*_r), (49+2*_r), CTRL_ALU(1)
        S_FMAX_R R57, (52+2*_r), (53+2*_r), CTRL_ALU(6)
        S_FMAX_R R56, R56, R57, CTRL_ALU(6)
        S_SHFL_BFLY R89, R56, 2, CTRL_WR(0, 2)
        S_FMAX_R R90, R56, R89, CTRL_WAIT(1, 6)
        S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
        S_FMAX_R R56, R90, R91, CTRL_WAIT(2, 6)
        S_FMAX_R R56, R56, (40+_r), CTRL_ALU(6)
        S_FSUB_R R57, (40+_r), R56, CTRL_ALU(1)
        S_MOV_R (40+_r), R56, CTRL_ALU(1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            S_FSUB_R _s, _s, R56, CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_FMUL_I R57, R57, F32_LOG2E, CTRL_ALU(6)
        S_MUFU MUFU_EX2, R58, R57, CTRL_WR(4, 1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            S_FMUL_I _s, _s, F32_LOG2E, CTRL_ALU(6)
            S_MUFU MUFU_EX2, _s, _s, CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 8
            S_FMUL_R (160+4*_j+2*_r), (160+4*_j+2*_r), R58, CTRL_WAIT((_j==0)*16, 1)
            S_FMUL_R (161+4*_j+2*_r), (161+4*_j+2*_r), R58, CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_FADD_R R56, (48+2*_r), (49+2*_r), CTRL_WAIT(3, 1)
        S_FADD_R R57, (52+2*_r), (53+2*_r), CTRL_WAIT(12, 6)
        S_FADD_R R56, R56, R57, CTRL_ALU(6)
        S_SHFL_BFLY R89, R56, 2, CTRL_WR(0, 2)
        S_FADD_R R90, R56, R89, CTRL_WAIT(1, 6)
        S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
        S_FADD_R R56, R90, R91, CTRL_WAIT(2, 6)
        S_FFMA_R (42+_r), (42+_r), R58, R56, CTRL_ALU(6)
        %assign _r _r+1
    %endrep
    S_F32_TO_F16_PACK R56, R49, R48, CTRL_ALU(1)
    S_F32_TO_F16_PACK R57, R51, R50, CTRL_ALU(1)
    S_F32_TO_F16_PACK R58, R53, R52, CTRL_ALU(1)
    S_F32_TO_F16_PACK R59, R55, R54, CTRL_ALU(6)
    S_BAR_SYNC CTRL_ALU(6)
    %assign _i 0
    %rep 4
        S_LDSM_16_MT88_4 (64+4*_i), R31, (_i*32), CTRL_WR(_i, 1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_HMMA_16816_F32 (160+4*_i), R56, (64+2*_i), (160+4*_i), CTRL_WAIT(((_i&1)==0) << (_i/2), 4)
        %assign _i _i+1
    %endrep
    S_IMAD_WIDE_U32_I R14, R7, 32, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R16, R7, 32, R16, CTRL_ALU(1)
    %assign _i 0
    %rep 4
        S_IMAD_WIDE_U32_I (80+2*_i), R7, 32, (80+2*_i), CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_IADD3_I R38, R38, 16, RZ, CTRL_ALU(6)
    S_BRA .tile, PRED_NP4, CTRL_ALU(5)
    ; The gate follows its query in the interleaved raw projection.
    S_MUFU MUFU_RCP, R42, R42, CTRL_WR(0, 1)
    S_MUFU MUFU_RCP, R43, R43, CTRL_WR(1, 1)
    S_NOP CTRL_WAIT(3, 1)
    %assign _i 0
    %rep 8
        S_LDG_E_64 R64, R26, (1024+32*_i), CTRL_WR(2, 1)
        S_LDG_E_64 R66, R28, (1024+32*_i), CTRL_WR(3, 1)
        %assign _j 0
        %rep 4
            S_FMUL_I (64+_j), (64+_j), F32_NEG_LOG2E, CTRL_WAIT(((_j&1)==0) << (2+(_j/2)), 6)
            S_MUFU MUFU_EX2, (68+_j), (64+_j), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_FADD_I (68+_j), (68+_j), F32_ONE, CTRL_WAIT(1<<_j, 6)
            S_MUFU MUFU_RCP, (68+_j), (68+_j), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_FMUL_R (68+_j), (68+_j), (42+(_j/2)), CTRL_WAIT(1<<_j, 4)
            S_FMUL_R (68+_j), (68+_j), (160+_i*4+_j), CTRL_ALU(6)
            %assign _j _j+1
        %endrep
        S_STG_E_64 R22, (_i*32), R68, CTRL_RD(5, 1)
        S_STG_E_64 R24, (_i*32), R70, CTRL_RD(5, 1)
        S_NOP CTRL_WAIT(32, 1)
        %assign _i _i+1
    %endrep
    FINISH

; A lane owns one score stripe. All eight warps in a head CTA compute identical
; coefficients, then each thread reduces one of the 256 output channels.
; K8V4 variant of k_flash256_half (same grid, block, args and shared layout).
; K token record = nkv*260 B: nkv x 256 uint8 (q+128), then nkv f32 scales.
; V token record = nkv*144 B: nkv x 128 B of nibbles (q+8), then nkv x 8 f16
; group scales (32 elements). Word l of a V head holds elements 4l..4l+3 in
; nibbles 0-3 and 128+4l..128+4l+3 in nibbles 4-7.
; Q.K: each lane loads one K word = 4 channels and feeds them to HMMA k-slots
; (2c,2c+1,2c+8,2c+9); Q is loaded with the same channel permutation, so the
; dot product is unchanged. K scales multiply the score columns after HMMA.
; V: lane (token lane>>1, half lane&1) expands 32 channels (one scale group)
; to FP16 into the same [16 tok][64 ch] shared tile k_flash256_half uses.
KERNEL k_flash256_q
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R R3, SR_CTAID_Z, CTRL_WR(3, 1)
    S_MOV_C0 R10, 0x160, CTRL_ALU(1)
    S_MOV_C0 R11, 0x164, CTRL_ALU(1)
    S_MOV_C0 R14, 0x168, CTRL_ALU(1)
    S_MOV_C0 R15, 0x16c, CTRL_ALU(1)
    S_MOV_C0 192, 0x168, CTRL_ALU(1)
    S_MOV_C0 193, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R80, 0x170, CTRL_ALU(1)
    S_MOV_C0 R81, 0x174, CTRL_ALU(1)
    S_MOV_C0 R82, 0x170, CTRL_ALU(1)
    S_MOV_C0 R83, 0x174, CTRL_ALU(1)
    S_MOV_C0 R26, 0x178, CTRL_ALU(1)
    S_MOV_C0 R27, 0x17c, CTRL_ALU(1)
    S_MOV_C0 R22, 0x180, CTRL_ALU(1)
    S_MOV_C0 R23, 0x184, CTRL_ALU(1)
    S_MOV_C0 R18, 0x194, CTRL_ALU(1)    ; nkv
    S_MOV_C0 R6, 0x1a4, CTRL_ALU(1)     ; qwidth
    S_MOV_C0 R39, 0x1ac, CTRL_ALU(1)    ; position before this batch
    S_MOV_C0 R9, 0x198, CTRL_ALU(4)     ; log2 GQA group size
    S_IMAD_I R7, R18, 260, RZ, CTRL_ALU(1)      ; K token bytes
    S_IMAD_I R19, R18, 144, RZ, CTRL_ALU(1)     ; V token bytes
    S_MOV_I 200, 0x64646464, CTRL_ALU(1)
    S_MOV_I 201, 0xe480e480, CTRL_ALU(1)       ; -1152.0 x2
    S_MOV_I 203, 0x2c003c00, CTRL_ALU(1)       ; {1, 1/16}
    S_MOV_I 204, 0xd480e408, CTRL_ALU(1)       ; {-1032, -72}
    S_SHF_R_U32_I R4, R0, 2, CTRL_WAIT(15, 1)
    S_LOP3_I R5, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R5, R5, 1, CTRL_ALU(1)      ; pair column
    S_SHL_I R2, R2, 4, CTRL_ALU(1)      ; tile's first query
    S_SHL_I R3, R3, 6, CTRL_ALU(6)
    S_IADD3_R R39, R39, R2, RZ, CTRL_ALU(1)
    S_IADD3_R R8, R2, R4, RZ, CTRL_ALU(6)
    S_IMAD_R R8, R8, R6, RZ, CTRL_ALU(6)
    S_IMAD_I R8, R1, 256, R8, CTRL_ALU(6)
    S_IADD3_R R32, R8, R5, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R32, 4, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R12, R6, 32, R10, CTRL_ALU(1)
    S_IADD3_R R32, R32, R3, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R22, R32, 4, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R24, R6, 32, R22, CTRL_ALU(1)
    S_IADD3_R R32, R32, R8, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R26, R32, 4, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R28, R6, 64, R26, CTRL_ALU(1)
    ; Q columns start at channel 4c (permuted k-slots), not 2c.
    S_IMAD_WIDE_U32_I R10, R5, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R12, R5, 4, R12, CTRL_ALU(1)
    S_MOV_R R8, R1, CTRL_ALU(6)
.kh:
    S_ISETP_U32_I CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_BRA .kh_done, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I R8, R8, 1, CTRL_ALU(1)
    S_IADD3_I R9, R9, -1, RZ, CTRL_ALU(6)
    S_BRA .kh, PRED_PT, CTRL_ALU(5)
.kh_done:
    ; K data: k + g*KT + kh*256 + 4c ; token g+8 at +8*KT
    S_IMAD_I R32, R8, 256, R5, CTRL_ALU(6)
    S_IADD3_R R32, R32, R5, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R14, R32, 1, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R R14, R4, R7, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R16, R7, 8, R14, CTRL_ALU(1)
    ; K scales for tokens 2c, 2c+1, 2c+8, 2c+9: k + t*KT + nkv*256 + kh*4
    S_SHL_I R33, R8, 2, CTRL_ALU(6)
    S_IMAD_I R33, R18, 256, R33, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I 192, R33, 1, 192, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R 192, R5, R7, 192, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I 194, R7, 1, 192, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I 196, R7, 8, 192, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I 198, R7, 9, 192, CTRL_ALU(1)
    ; V: token r = lane>>1, half h = lane&1, panel z = R3>>6
    S_SHF_R_U32_I R34, R0, 1, CTRL_ALU(1)       ; r
    S_LOP3_I R35, R0, 1, LOP3_AND, CTRL_ALU(1)  ; h
    S_SHF_R_U32_I R36, R3, 6, CTRL_ALU(6)       ; z
    S_LOP3_I R37, R36, 1, LOP3_AND, CTRL_ALU(6) ; z&1
    S_SHL_I R33, R8, 7, CTRL_ALU(6)             ; kh*128
    S_IMAD_I R33, R37, 64, R33, CTRL_ALU(6)
    S_IMAD_I R33, R35, 32, R33, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R80, R33, 1, R80, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R R80, R34, R19, R80, CTRL_ALU(6)
    S_SHL_I R33, R8, 4, CTRL_ALU(6)             ; kh*16
    S_IMAD_I R33, R18, 128, R33, CTRL_ALU(6)
    S_IMAD_I R33, R36, 4, R33, CTRL_ALU(6)
    S_IMAD_I R33, R35, 2, R33, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R82, R33, 1, R82, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R R82, R34, R19, R82, CTRL_ALU(6)
    S_ISETP_U32_I CMP_GT, P3, R3, 64, CTRL_ALU(1)   ; panels 2,3 use nibbles 4-7
    S_SHL_I R30, R0, 6, CTRL_ALU(1)
    S_SHF_R_U32_I R31, R0, 4, CTRL_ALU(1)
    S_LOP3_I R32, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I R31, R32, 128, R31, CTRL_ALU(6)
    ; Each lane owns channels 4c..4c+3 of every 16-channel chunk, rows g and g+8.
    %assign _k 0
    %rep 16
        S_LDG_E_128 R64, R10, (_k*64), CTRL_WR(0, 1)
        S_LDG_E_128 R68, R12, (_k*64), CTRL_WR(1, 1)
        S_F32_TO_F16_PACK (96+_k*4), R65, R64, CTRL_WAIT(1, 1)
        S_F32_TO_F16_PACK (98+_k*4), R67, R66, CTRL_ALU(1)
        S_F32_TO_F16_PACK (97+_k*4), R69, R68, CTRL_WAIT(2, 1)
        S_F32_TO_F16_PACK (99+_k*4), R71, R70, CTRL_ALU(4)
        %assign _k _k+1
    %endrep
    S_MOV_R R32, R4, CTRL_ALU(1)
    S_IADD3_I R33, R4, 8, RZ, CTRL_ALU(1)
    S_MOV_R R34, R5, CTRL_ALU(1)
    S_IADD3_I R35, R5, 1, RZ, CTRL_ALU(1)
    S_IADD3_I R36, R5, 8, RZ, CTRL_ALU(1)
    S_IADD3_I R37, R5, 9, RZ, CTRL_ALU(1)
    S_MOV_I R38, 0, CTRL_ALU(1)
    S_MOV_I R40, 0xff800000, CTRL_ALU(1)
    S_MOV_I R41, 0xff800000, CTRL_ALU(1)
    S_MOV_I R42, 0, CTRL_ALU(1)
    S_MOV_I R43, 0, CTRL_ALU(1)
    %assign _i 0
    %rep 32
        S_MOV_I (160+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_LDG_E 84, R14, 0, CTRL_WR(0, 1)
    S_LDG_E 85, R16, 0, CTRL_WR(0, 1)
    S_LDG_E 86, R14, 16, CTRL_WR(0, 1)
    S_LDG_E 87, R16, 16, CTRL_WR(0, 1)
    S_LDG_E 88, R14, 32, CTRL_WR(0, 1)
    S_LDG_E 210, R16, 32, CTRL_WR(0, 1)
    S_LDG_E 211, R14, 48, CTRL_WR(0, 1)
    S_LDG_E 220, R16, 48, CTRL_WR(0, 1)
.tile:
    ; V words, V group scale and the four K scales arrive on SB4.
    S_LDG_E_128 212, R80, 0, CTRL_WR(4, 1)
    S_LDG_E_128 216, R80, 16, CTRL_WR(4, 1)
    S_LDG_E_U16 209, R82, 0, CTRL_WR(4, 1)
    S_LDG_E 205, 192, 0, CTRL_WR(4, 1)
    S_LDG_E 206, 194, 0, CTRL_WR(4, 1)
    S_LDG_E 207, 196, 0, CTRL_WR(4, 1)
    S_LDG_E 208, 198, 0, CTRL_WR(4, 1)
    %assign _i 0
    %rep 8
        S_MOV_I (48+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    ; K words double-buffered: even groups in R84-R88, R210, R211, R220 (SB0), odd groups in R56-R63 (SB1).
    ; Group g+1 is in flight while g converts; group 0 is prefetched by the previous tile.
    ; biased u8 -> (0x64 << 8 | u8) half pairs -> exact q
    S_LDG_E 56, R14, 64, CTRL_WR(1, 1)
    S_LDG_E 57, R16, 64, CTRL_WR(1, 1)
    S_LDG_E 58, R14, 80, CTRL_WR(1, 1)
    S_LDG_E 59, R16, 80, CTRL_WR(1, 1)
    S_LDG_E 60, R14, 96, CTRL_WR(1, 1)
    S_LDG_E 61, R16, 96, CTRL_WR(1, 1)
    S_LDG_E 62, R14, 112, CTRL_WR(1, 1)
    S_LDG_E 63, R16, 112, CTRL_WR(1, 1)
    S_PRMT_I 64, 84, 0x4140, 200, CTRL_WAIT(1, 1)
    S_PRMT_I 65, 84, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 66, 85, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 67, 85, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 68, 86, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 69, 86, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 70, 87, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 71, 87, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 72, 88, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 73, 88, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 74, 210, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 75, 210, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 76, 211, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 77, 211, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 78, 220, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 79, 220, 0x4342, 200, CTRL_ALU(1)
    S_HADD2_R 64, 64, 201, CTRL_ALU(1)
    S_HADD2_R 65, 65, 201, CTRL_ALU(1)
    S_HADD2_R 66, 66, 201, CTRL_ALU(1)
    S_HADD2_R 67, 67, 201, CTRL_ALU(1)
    S_HADD2_R 68, 68, 201, CTRL_ALU(1)
    S_HADD2_R 69, 69, 201, CTRL_ALU(1)
    S_HADD2_R 70, 70, 201, CTRL_ALU(1)
    S_HADD2_R 71, 71, 201, CTRL_ALU(1)
    S_HADD2_R 72, 72, 201, CTRL_ALU(1)
    S_HADD2_R 73, 73, 201, CTRL_ALU(1)
    S_HADD2_R 74, 74, 201, CTRL_ALU(1)
    S_HADD2_R 75, 75, 201, CTRL_ALU(1)
    S_HADD2_R 76, 76, 201, CTRL_ALU(1)
    S_HADD2_R 77, 77, 201, CTRL_ALU(1)
    S_HADD2_R 78, 78, 201, CTRL_ALU(1)
    S_HADD2_R 79, 79, 201, CTRL_ALU(1)
    S_NOP CTRL_ALU(5)
    S_HMMA_16816_F32 R48, 96, 64, R48, CTRL_ALU(4)
    S_HMMA_16816_F32 R52, 96, 66, R52, CTRL_ALU(4)
    S_HMMA_16816_F32 R48, 100, 68, R48, CTRL_ALU(4)
    S_HMMA_16816_F32 R52, 100, 70, R52, CTRL_ALU(4)
    S_HMMA_16816_F32 R48, 104, 72, R48, CTRL_ALU(4)
    S_HMMA_16816_F32 R52, 104, 74, R52, CTRL_ALU(4)
    S_HMMA_16816_F32 R48, 108, 76, R48, CTRL_ALU(4)
    S_HMMA_16816_F32 R52, 108, 78, R52, CTRL_ALU(4)
    S_LDG_E 84, R14, 128, CTRL_WR(0, 1)
    S_LDG_E 85, R16, 128, CTRL_WR(0, 1)
    S_LDG_E 86, R14, 144, CTRL_WR(0, 1)
    S_LDG_E 87, R16, 144, CTRL_WR(0, 1)
    S_LDG_E 88, R14, 160, CTRL_WR(0, 1)
    S_LDG_E 210, R16, 160, CTRL_WR(0, 1)
    S_LDG_E 211, R14, 176, CTRL_WR(0, 1)
    S_LDG_E 220, R16, 176, CTRL_WR(0, 1)
    S_PRMT_I 64, 56, 0x4140, 200, CTRL_WAIT(2, 1)
    S_PRMT_I 65, 56, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 66, 57, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 67, 57, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 68, 58, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 69, 58, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 70, 59, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 71, 59, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 72, 60, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 73, 60, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 74, 61, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 75, 61, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 76, 62, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 77, 62, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 78, 63, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 79, 63, 0x4342, 200, CTRL_ALU(1)
    S_HADD2_R 64, 64, 201, CTRL_ALU(1)
    S_HADD2_R 65, 65, 201, CTRL_ALU(1)
    S_HADD2_R 66, 66, 201, CTRL_ALU(1)
    S_HADD2_R 67, 67, 201, CTRL_ALU(1)
    S_HADD2_R 68, 68, 201, CTRL_ALU(1)
    S_HADD2_R 69, 69, 201, CTRL_ALU(1)
    S_HADD2_R 70, 70, 201, CTRL_ALU(1)
    S_HADD2_R 71, 71, 201, CTRL_ALU(1)
    S_HADD2_R 72, 72, 201, CTRL_ALU(1)
    S_HADD2_R 73, 73, 201, CTRL_ALU(1)
    S_HADD2_R 74, 74, 201, CTRL_ALU(1)
    S_HADD2_R 75, 75, 201, CTRL_ALU(1)
    S_HADD2_R 76, 76, 201, CTRL_ALU(1)
    S_HADD2_R 77, 77, 201, CTRL_ALU(1)
    S_HADD2_R 78, 78, 201, CTRL_ALU(1)
    S_HADD2_R 79, 79, 201, CTRL_ALU(1)
    S_NOP CTRL_ALU(5)
    S_HMMA_16816_F32 R48, 112, 64, R48, CTRL_ALU(4)
    S_HMMA_16816_F32 R52, 112, 66, R52, CTRL_ALU(4)
    S_HMMA_16816_F32 R48, 116, 68, R48, CTRL_ALU(4)
    S_HMMA_16816_F32 R52, 116, 70, R52, CTRL_ALU(4)
    S_HMMA_16816_F32 R48, 120, 72, R48, CTRL_ALU(4)
    S_HMMA_16816_F32 R52, 120, 74, R52, CTRL_ALU(4)
    S_HMMA_16816_F32 R48, 124, 76, R48, CTRL_ALU(4)
    S_HMMA_16816_F32 R52, 124, 78, R52, CTRL_ALU(4)
    S_LDG_E 56, R14, 192, CTRL_WR(1, 1)
    S_LDG_E 57, R16, 192, CTRL_WR(1, 1)
    S_LDG_E 58, R14, 208, CTRL_WR(1, 1)
    S_LDG_E 59, R16, 208, CTRL_WR(1, 1)
    S_LDG_E 60, R14, 224, CTRL_WR(1, 1)
    S_LDG_E 61, R16, 224, CTRL_WR(1, 1)
    S_LDG_E 62, R14, 240, CTRL_WR(1, 1)
    S_LDG_E 63, R16, 240, CTRL_WR(1, 1)
    S_PRMT_I 64, 84, 0x4140, 200, CTRL_WAIT(1, 1)
    S_PRMT_I 65, 84, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 66, 85, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 67, 85, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 68, 86, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 69, 86, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 70, 87, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 71, 87, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 72, 88, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 73, 88, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 74, 210, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 75, 210, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 76, 211, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 77, 211, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 78, 220, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 79, 220, 0x4342, 200, CTRL_ALU(1)
    S_HADD2_R 64, 64, 201, CTRL_ALU(1)
    S_HADD2_R 65, 65, 201, CTRL_ALU(1)
    S_HADD2_R 66, 66, 201, CTRL_ALU(1)
    S_HADD2_R 67, 67, 201, CTRL_ALU(1)
    S_HADD2_R 68, 68, 201, CTRL_ALU(1)
    S_HADD2_R 69, 69, 201, CTRL_ALU(1)
    S_HADD2_R 70, 70, 201, CTRL_ALU(1)
    S_HADD2_R 71, 71, 201, CTRL_ALU(1)
    S_HADD2_R 72, 72, 201, CTRL_ALU(1)
    S_HADD2_R 73, 73, 201, CTRL_ALU(1)
    S_HADD2_R 74, 74, 201, CTRL_ALU(1)
    S_HADD2_R 75, 75, 201, CTRL_ALU(1)
    S_HADD2_R 76, 76, 201, CTRL_ALU(1)
    S_HADD2_R 77, 77, 201, CTRL_ALU(1)
    S_HADD2_R 78, 78, 201, CTRL_ALU(1)
    S_HADD2_R 79, 79, 201, CTRL_ALU(1)
    S_NOP CTRL_ALU(5)
    S_HMMA_16816_F32 R48, 128, 64, R48, CTRL_ALU(4)
    S_HMMA_16816_F32 R52, 128, 66, R52, CTRL_ALU(4)
    S_HMMA_16816_F32 R48, 132, 68, R48, CTRL_ALU(4)
    S_HMMA_16816_F32 R52, 132, 70, R52, CTRL_ALU(4)
    S_HMMA_16816_F32 R48, 136, 72, R48, CTRL_ALU(4)
    S_HMMA_16816_F32 R52, 136, 74, R52, CTRL_ALU(4)
    S_HMMA_16816_F32 R48, 140, 76, R48, CTRL_ALU(4)
    S_HMMA_16816_F32 R52, 140, 78, R52, CTRL_ALU(4)
    S_PRMT_I 64, 56, 0x4140, 200, CTRL_WAIT(2, 1)
    S_PRMT_I 65, 56, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 66, 57, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 67, 57, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 68, 58, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 69, 58, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 70, 59, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 71, 59, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 72, 60, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 73, 60, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 74, 61, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 75, 61, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 76, 62, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 77, 62, 0x4342, 200, CTRL_ALU(1)
    S_PRMT_I 78, 63, 0x4140, 200, CTRL_ALU(1)
    S_PRMT_I 79, 63, 0x4342, 200, CTRL_ALU(1)
    S_HADD2_R 64, 64, 201, CTRL_ALU(1)
    S_HADD2_R 65, 65, 201, CTRL_ALU(1)
    S_HADD2_R 66, 66, 201, CTRL_ALU(1)
    S_HADD2_R 67, 67, 201, CTRL_ALU(1)
    S_HADD2_R 68, 68, 201, CTRL_ALU(1)
    S_HADD2_R 69, 69, 201, CTRL_ALU(1)
    S_HADD2_R 70, 70, 201, CTRL_ALU(1)
    S_HADD2_R 71, 71, 201, CTRL_ALU(1)
    S_HADD2_R 72, 72, 201, CTRL_ALU(1)
    S_HADD2_R 73, 73, 201, CTRL_ALU(1)
    S_HADD2_R 74, 74, 201, CTRL_ALU(1)
    S_HADD2_R 75, 75, 201, CTRL_ALU(1)
    S_HADD2_R 76, 76, 201, CTRL_ALU(1)
    S_HADD2_R 77, 77, 201, CTRL_ALU(1)
    S_HADD2_R 78, 78, 201, CTRL_ALU(1)
    S_HADD2_R 79, 79, 201, CTRL_ALU(1)
    S_NOP CTRL_ALU(5)
    S_HMMA_16816_F32 R48, 144, 64, R48, CTRL_ALU(4)
    S_HMMA_16816_F32 R52, 144, 66, R52, CTRL_ALU(4)
    S_HMMA_16816_F32 R48, 148, 68, R48, CTRL_ALU(4)
    S_HMMA_16816_F32 R52, 148, 70, R52, CTRL_ALU(4)
    S_HMMA_16816_F32 R48, 152, 72, R48, CTRL_ALU(4)
    S_HMMA_16816_F32 R52, 152, 74, R52, CTRL_ALU(4)
    S_HMMA_16816_F32 R48, 156, 76, R48, CTRL_ALU(4)
    S_HMMA_16816_F32 R52, 156, 78, R52, CTRL_ALU(4)
    ; V: expand 8 words (32 channels of one scale group) into four FP16 quads.
    S_NOP CTRL_WAIT(16, 1)
    S_PRMT_I 209, 209, 0x1010, RZ, CTRL_ALU(1)    ; {s, s}
    %assign _j 0
    %rep 4
        S_FMUL_I (205+_j), (205+_j), 0x3d800000, CTRL_ALU(1)
        %assign _j _j+1
    %endrep
    %assign _j 0
    %rep 8
        S_SHF_R_U32_2R (212+_j), (212+_j), 16, (212+_j), CTRL_ALU(1), PRED_P3
        %assign _j _j+1
    %endrep
    %assign _j 0
    %rep 8
        %if _j < 2
            %assign _q 44
        %elif _j < 4
            %assign _q 56
        %elif _j < 6
            %assign _q 60
        %else
            %assign _q 92
        %endif
        %assign _d (_q + 2*(_j&1))
        S_PRMT_I _d, (212+_j), 0x4040, 200, CTRL_ALU(1)
        S_PRMT_I (_d+1), (212+_j), 0x4141, 200, CTRL_ALU(4)
        S_LOP3_I _d, _d, 0xfff0ff0f, LOP3_AND, CTRL_ALU(1)
        S_LOP3_I (_d+1), (_d+1), 0xfff0ff0f, LOP3_AND, CTRL_ALU(4)
        S_HFMA2_R _d, _d, 203, 204, CTRL_ALU(1)
        S_HFMA2_R (_d+1), (_d+1), 203, 204, CTRL_ALU(4)
        S_HMUL2_R _d, _d, 209, CTRL_ALU(1)
        S_HMUL2_R (_d+1), (_d+1), 209, CTRL_ALU(1)
        %assign _j _j+1
    %endrep
    S_NOP CTRL_ALU(4)
    S_STS_128 R30, 0, R44, CTRL_RD(4, 1)
    S_STS_128 R30, 16, R56, CTRL_RD(4, 1)
    S_STS_128 R30, 32, R60, CTRL_RD(4, 1)
    S_STS_128 R30, 48, R92, CTRL_RD(4, 1)
    S_ISETP_U32_R CMP_EQ, P4, R38, R39, CTRL_YLD(13)
    S_NOP CTRL_WAIT_YLD(16, 12)
    S_FMUL_R R48, R48, 205, CTRL_ALU(1)
    S_FMUL_R R49, R49, 206, CTRL_ALU(1)
    S_FMUL_R R50, R50, 205, CTRL_ALU(1)
    S_FMUL_R R51, R51, 206, CTRL_ALU(1)
    S_FMUL_R R52, R52, 207, CTRL_ALU(1)
    S_FMUL_R R53, R53, 208, CTRL_ALU(1)
    S_FMUL_R R54, R54, 207, CTRL_ALU(1)
    S_FMUL_R R55, R55, 208, CTRL_ALU(1)
    S_BRA .scores, PRED_NP4, CTRL_ALU(5)
    %assign _i 0
    %rep 8
        S_ISETP_U32_R CMP_GT, P0, (34+(_i>>2)*2+(_i&1)), (32+((_i>>1)&1)), CTRL_YLD(13)
        S_MOV_I (48+_i), 0xff800000, CTRL_ALU(1), PRED_P0
        %assign _i _i+1
    %endrep
.scores:
    %assign _r 0
    %rep 2
        S_FMAX_R R56, (48+2*_r), (49+2*_r), CTRL_ALU(1)
        S_FMAX_R R57, (52+2*_r), (53+2*_r), CTRL_ALU(6)
        S_FMAX_R R56, R56, R57, CTRL_ALU(6)
        S_SHFL_BFLY R89, R56, 2, CTRL_WR(0, 2)
        S_FMAX_R R90, R56, R89, CTRL_WAIT(1, 6)
        S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
        S_FMAX_R R56, R90, R91, CTRL_WAIT(2, 6)
        S_FMAX_R R56, R56, (40+_r), CTRL_ALU(6)
        S_FSUB_R R57, (40+_r), R56, CTRL_ALU(1)
        S_MOV_R (40+_r), R56, CTRL_ALU(1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            S_FSUB_R _s, _s, R56, CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_FMUL_I R57, R57, F32_LOG2E, CTRL_ALU(6)
        S_MUFU MUFU_EX2, R58, R57, CTRL_WR(4, 1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            S_FMUL_I _s, _s, F32_LOG2E, CTRL_ALU(6)
            S_MUFU MUFU_EX2, _s, _s, CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 8
            S_FMUL_R (160+4*_j+2*_r), (160+4*_j+2*_r), R58, CTRL_WAIT((_j==0)*16, 1)
            S_FMUL_R (161+4*_j+2*_r), (161+4*_j+2*_r), R58, CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_FADD_R R56, (48+2*_r), (49+2*_r), CTRL_WAIT(3, 1)
        S_FADD_R R57, (52+2*_r), (53+2*_r), CTRL_WAIT(12, 6)
        S_FADD_R R56, R56, R57, CTRL_ALU(6)
        S_SHFL_BFLY R89, R56, 2, CTRL_WR(0, 2)
        S_FADD_R R90, R56, R89, CTRL_WAIT(1, 6)
        S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
        S_FADD_R R56, R90, R91, CTRL_WAIT(2, 6)
        S_FFMA_R (42+_r), (42+_r), R58, R56, CTRL_ALU(6)
        %assign _r _r+1
    %endrep
    S_F32_TO_F16_PACK R56, R49, R48, CTRL_ALU(1)
    S_F32_TO_F16_PACK R57, R51, R50, CTRL_ALU(1)
    S_F32_TO_F16_PACK R58, R53, R52, CTRL_ALU(1)
    S_F32_TO_F16_PACK R59, R55, R54, CTRL_ALU(6)
    S_BAR_SYNC CTRL_ALU(6)
    %assign _i 0
    %rep 4
        S_LDSM_16_MT88_4 (64+4*_i), R31, (_i*32), CTRL_WR(_i, 1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_HMMA_16816_F32 (160+4*_i), R56, (64+2*_i), (160+4*_i), CTRL_WAIT(((_i&1)==0) << (_i/2), 4)
        %assign _i _i+1
    %endrep
    S_IMAD_WIDE_U32_I R14, R7, 16, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R16, R7, 16, R16, CTRL_ALU(1)
    %assign _i 0
    %rep 4
        S_IMAD_WIDE_U32_I (192+2*_i), R7, 16, (192+2*_i), CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_IMAD_WIDE_U32_I R80, R19, 16, R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R82, R19, 16, R82, CTRL_ALU(1)
    S_NOP CTRL_ALU(6)
    S_LDG_E 84, R14, 0, CTRL_WR(0, 1), PRED_NP4
    S_LDG_E 85, R16, 0, CTRL_WR(0, 1), PRED_NP4
    S_LDG_E 86, R14, 16, CTRL_WR(0, 1), PRED_NP4
    S_LDG_E 87, R16, 16, CTRL_WR(0, 1), PRED_NP4
    S_LDG_E 88, R14, 32, CTRL_WR(0, 1), PRED_NP4
    S_LDG_E 210, R16, 32, CTRL_WR(0, 1), PRED_NP4
    S_LDG_E 211, R14, 48, CTRL_WR(0, 1), PRED_NP4
    S_LDG_E 220, R16, 48, CTRL_WR(0, 1), PRED_NP4
    S_IADD3_I R38, R38, 16, RZ, CTRL_ALU(6)
    S_BRA .tile, PRED_NP4, CTRL_ALU(5)
    S_MUFU MUFU_RCP, R42, R42, CTRL_WR(0, 1)
    S_MUFU MUFU_RCP, R43, R43, CTRL_WR(1, 1)
    S_NOP CTRL_WAIT(3, 1)
    %assign _i 0
    %rep 8
        S_LDG_E_64 R64, R26, (1024+32*_i), CTRL_WR(2, 1)
        S_LDG_E_64 R66, R28, (1024+32*_i), CTRL_WR(3, 1)
        %assign _j 0
        %rep 4
            S_FMUL_I (64+_j), (64+_j), F32_NEG_LOG2E, CTRL_WAIT(((_j&1)==0) << (2+(_j/2)), 6)
            S_MUFU MUFU_EX2, (68+_j), (64+_j), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_FADD_I (68+_j), (68+_j), F32_ONE, CTRL_WAIT(1<<_j, 6)
            S_MUFU MUFU_RCP, (68+_j), (68+_j), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_FMUL_R (68+_j), (68+_j), (42+(_j/2)), CTRL_WAIT(1<<_j, 4)
            S_FMUL_R (68+_j), (68+_j), (160+_i*4+_j), CTRL_ALU(6)
            %assign _j _j+1
        %endrep
        S_STG_E_64 R22, (_i*32), R68, CTRL_RD(5, 1)
        S_STG_E_64 R24, (_i*32), R70, CTRL_RD(5, 1)
        S_NOP CTRL_WAIT(32, 1)
        %assign _i _i+1
    %endrep
    FINISH

; k_attn_merge_stripes{2,4}: k_attn_merge_stripes for P = 32*%2 partial slots.
; Lane l owns slots l + 32*j (j < %2); grid = (nhead, B), block = 256 (one output each).
%macro ATTN_MERGE_STRIPES_K 2
KERNEL %1
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0 R4, 0x1a0, CTRL_ALU(1)
    S_MOV_C0 R5, 0x1a4, CTRL_ALU(1)
    S_MOV_C0 R6, 0x178, CTRL_ALU(1)
    S_MOV_C0 R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0 R8, 0x180, CTRL_ALU(1)
    S_MOV_C0 R9, 0x184, CTRL_ALU(1)
    S_MOV_C0 R14, 0x190, CTRL_ALU(6)
    S_LOP3_I R2, R0, 31, LOP3_AND, CTRL_WAIT(1, 1)
    S_IMAD_R R1, R3, R14, R1, CTRL_WAIT(6, 6)
    S_IMAD_WIDE_U32_I R4, R1, (33792*%2), R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R2, 1056, R4, CTRL_ALU(6)
    %assign _j 0
    %rep %2
        S_LDG_E_64 (32+2*_j), R10, (_j*33792+1024), CTRL_WR(0, 1)
        %assign _j _j+1
    %endrep
    S_IMAD_I R12, R1, 512, R0, CTRL_ALU(1)
    S_IMAD_I R13, R1, 256, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R6, R12, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8, R13, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R4, R0, 4, R4, CTRL_ALU(6)
    S_LDG_E R24, R6, 1024, CTRL_WR(1, 1)
    S_MOV_R R18, R32, CTRL_WAIT(1, 6)
    %assign _j 1
    %rep (%2-1)
        S_FMAX_R R18, R18, (32+2*_j), CTRL_ALU(6)
        %assign _j _j+1
    %endrep
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R19, R18, _d, CTRL_WR(2, 4)
        S_FMAX_R R18, R18, R19, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    S_MOV_I R19, F32_ZERO, CTRL_ALU(1)
    %assign _j 0
    %rep %2
        S_FSUB_R (40+_j), (32+2*_j), R18, CTRL_ALU(6)
        S_FMUL_I (40+_j), (40+_j), F32_LOG2E, CTRL_ALU(6)
        S_MUFU MUFU_EX2, (40+_j), (40+_j), CTRL_WR(2, 4)
        S_FFMA_R R19, (33+2*_j), (40+_j), R19, CTRL_WAIT(4, 6)
        %assign _j _j+1
    %endrep
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R20, R19, _d, CTRL_WR(2, 4)
        S_FADD_R R19, R19, R20, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    S_MUFU MUFU_RCP, R19, R19, CTRL_WR(2, 4)
    S_NOP CTRL_WAIT(4, 6)
    %assign _j 0
    %rep %2
        S_FMUL_R (40+_j), (40+_j), R19, CTRL_ALU(6)
        %assign _j _j+1
    %endrep
    S_FMUL_I R24, R24, F32_NEG_LOG2E, CTRL_WAIT(2, 6)
    S_MUFU MUFU_EX2, R24, R24, CTRL_WR(2, 4)
    S_FADD_I R24, R24, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU MUFU_RCP, R24, R24, CTRL_WR(2, 4)
    S_MOV_R R25, R24, CTRL_WAIT(4, 4)
    S_MOV_I R26, 0, CTRL_ALU(1)
    S_MOV_I R27, 0, CTRL_ALU(1)
    %assign _part 0
    %rep (8*%2)
        %assign _j 0
        %rep 4
            S_LDG_E (28+_j), R4, ((_part+_j)*1056), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_SHFL_IDX R20, (40+((_part+_j)>>5)), ((_part+_j)&31), CTRL_WR(4, 4)
            S_FFMA_R (26+(_j & 1)), (28+_j), R20, (26+(_j & 1)), CTRL_WAIT(16 | (1<<_j), 4)
            %assign _j _j+1
        %endrep
        %assign _part _part+4
    %endrep
    S_FADD_R R26, R26, R27, CTRL_ALU(6)
    S_FMUL_R R26, R26, R25, CTRL_ALU(6)
    S_STG_E R8, 0, R26, CTRL_ALU(4)
    FINISH
%endmacro
ATTN_MERGE_STRIPES_K k_attn_merge_stripes2, 2
ATTN_MERGE_STRIPES_K k_attn_merge_stripes4, 4

KERNEL k_attn_merge_stripes
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0 R4, 0x1a0, CTRL_ALU(1)
    S_MOV_C0 R5, 0x1a4, CTRL_ALU(1)
    S_MOV_C0 R6, 0x178, CTRL_ALU(1)
    S_MOV_C0 R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0 R8, 0x180, CTRL_ALU(1)
    S_MOV_C0 R9, 0x184, CTRL_ALU(1)
    S_MOV_C0 R14, 0x190, CTRL_ALU(6)
    S_LOP3_I R2, R0, 31, LOP3_AND, CTRL_WAIT(1, 1)
    S_IMAD_R R1, R3, R14, R1, CTRL_WAIT(6, 6)
    S_IMAD_WIDE_U32_I R4, R1, 33792, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R2, 1056, R4, CTRL_ALU(6)
    S_LDG_E_64 R16, R10, 1024, CTRL_WR(0, 1)
    S_IMAD_I R12, R1, 512, R0, CTRL_ALU(1)
    S_IMAD_I R13, R1, 256, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R6, R12, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8, R13, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R4, R0, 4, R4, CTRL_ALU(6)
    S_LDG_E R24, R6, 1024, CTRL_WR(1, 1)
    S_MOV_R R18, R16, CTRL_WAIT(1, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R19, R18, _d, CTRL_WR(2, 4)
        S_FMAX_R R18, R18, R19, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    S_FSUB_R R18, R16, R18, CTRL_ALU(6)
    S_FMUL_I R18, R18, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, R18, R18, CTRL_WR(2, 4)
    S_FMUL_R R19, R17, R18, CTRL_WAIT(4, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R20, R19, _d, CTRL_WR(2, 4)
        S_FADD_R R19, R19, R20, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    S_MUFU MUFU_RCP, R19, R19, CTRL_WR(2, 4)
    S_FMUL_R R18, R18, R19, CTRL_WAIT(4, 6)
    S_FMUL_I R24, R24, F32_NEG_LOG2E, CTRL_WAIT(2, 6)
    S_MUFU MUFU_EX2, R24, R24, CTRL_WR(2, 4)
    S_FADD_I R24, R24, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU MUFU_RCP, R24, R24, CTRL_WR(2, 4)
    S_MOV_R R25, R24, CTRL_WAIT(4, 4)
    S_MOV_I R26, 0, CTRL_ALU(1)
    S_MOV_I R27, 0, CTRL_ALU(1)
    %assign _part 0
    %rep 8
        %assign _j 0
        %rep 4
            S_LDG_E (28+_j), R4, ((_part+_j)*1056), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_SHFL_IDX R20, R18, (_part+_j), CTRL_WR(4, 4)
            S_FFMA_R (26+(_j & 1)), (28+_j), R20, (26+(_j & 1)), CTRL_WAIT(16 | (1<<_j), 4)
            %assign _j _j+1
        %endrep
        %assign _part _part+4
    %endrep
    S_FADD_R R26, R26, R27, CTRL_ALU(6)
    S_FMUL_R R26, R26, R25, CTRL_ALU(6)
    S_STG_E R8, 0, R26, CTRL_ALU(4)
    FINISH
