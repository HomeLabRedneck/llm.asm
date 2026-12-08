"""Generate k_moe_gate_up_swiglu_iq4xs_v3 (K == 2048, N % 16 == 0).

grid = (N / 16, topk, batch), block = 128 (4 warps x 4 rows), regs = 128, shmem = 0x900.
x[tok] is quantized per 32-block to int8 (Q8_0 style) once per CTA into SMEM; each lane keeps
its 2 blocks of int8 x in registers for all 4 rows. IQ4_XS nibbles decode to int8 kvalues with
PRMT (no LUT in SMEM) and multiply with IDP.4A. Lane l: sub-block k = l & 7 of super-blocks
s0 = l >> 3 and s0 + 4. Row loads are double-buffered (rows r+2 load while r computes).
"""
import sys

out = []
def E(s): out.append('    ' + s)

# ---------------------------------------------------------------- registers
TID, CX, CY, CZ = 0, 1, 2, 3
WG, WU, XVA = 4, 6, 8
YVA, IDS, NN, KK, STR, TOPK = 40, 42, 44, 45, 46, 47
XR = 16                    # x int8 regs R16..R31
XS0, XS1 = 32, 33
T0 = 34                    # T0..T3 = R34..R37
C3210, MAG = 38, 39
SH4, SH2 = 48, 49
HG, QG, HU, QU = 50, 52, 54, 56
YB = 58
BUF = (64, 88)
ACC = 112                  # gate r -> 112 + 2r, up r -> 113 + 2r
TSET = ((120, 121, 122, 123, 124, 125), (0, 1, 2, 3, 14, 15))
SCR = ((59, 60), (61, 62))  # s2 doubles as the lo-limb dot
DOT = (12, 13)
LO = (4, 40)               # lo-limb x words per block (8 regs each)
LANE32 = 63

CTRL1 = 'CTRL_ALU(1)'

# ---------------------------------------------------------------- prologue
E('S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)')
E('S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)')
E('S_S2R               R2,  SR_CTAID_Y, CTRL_WR(2, 1)  ; rank')
E('S_S2R               R3,  SR_CTAID_Z, CTRL_WR(3, 1)  ; tok')
for r, off in ((4, 0x160), (5, 0x164), (6, 0x168), (7, 0x16c), (8, 0x170), (9, 0x174),
               (40, 0x178), (41, 0x17c), (42, 0x180), (43, 0x184), (44, 0x188), (45, 0x18c),
               (46, 0x190), (47, 0x194)):
    E(f'S_MOV_C0            R{r}, {off:#x}, CTRL_ALU({4 if r == 47 else 1})')
E('S_IMAD_R            R13, R3, R47, R2, CTRL_WAIT(12, 6) ; slot = tok * topk + rank')
E('S_IMAD_WIDE_U32_I   R42, R13, 4, R42, CTRL_ALU(6)')
E('S_LDG_E             R14, R42, 0, CTRL_WR(4, 1)    ; eid (bar 4)')
E('S_IMAD_R            R58, R13, R44, RZ, CTRL_ALU(1) ; slot * N')
# x staging address: x + tok*K*4 + 128*(t>>1) + 32*(t&1)
E('S_IMAD_R            R15, R3, R45, RZ, CTRL_WAIT(1, 6) ; tok * K (wait tid)')
E('S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(1)')
E('S_SHF_R_U32_I       R10, R0, 1, CTRL_ALU(1)')
E('S_LOP3_I            R11, R0, 1, LOP3_AND, CTRL_ALU(4)')
E('S_IMAD_I            R12, R10, 128, RZ, CTRL_ALU(4)')
E('S_IMAD_I            R12, R11, 32, R12, CTRL_ALU(4)')
E('S_IMAD_WIDE_U32_I   R8, R12, 1, R8, CTRL_ALU(5)')
E('S_LDG_E_128         R16, R8, 0,  CTRL_WR(1, 1)   ; x[8h .. 8h+7]   (bar 1)')
E('S_LDG_E_128         R20, R8, 16, CTRL_WR(1, 1)')
E('S_LDG_E_128         R24, R8, 64, CTRL_WR(1, 1)   ; x[16+8h .. 16+8h+7]')
E('S_LDG_E_128         R28, R8, 80, CTRL_WR(1, 1)')
# lane constants
E('S_SHF_R_U32_I       R12, R0, 5, CTRL_ALU(1)       ; warp')
E('S_LOP3_I            R10, R0, 31, LOP3_AND, CTRL_ALU(1) ; lane')
E('S_LOP3_I            R11, R0, 7, LOP3_AND, CTRL_ALU(1)  ; k')
E('S_SHF_R_U32_I       R15, R10, 3, CTRL_ALU(4)      ; s0')
E('S_IMAD_I            R48, R11, 4, RZ, CTRL_ALU(1)  ; sh4 = 4k')
E('S_IMAD_I            R49, R11, 2, RZ, CTRL_ALU(1)')
E('S_IMAD_I            R59, R15, 136, RZ, CTRL_ALU(1) ; lane_off = 136 s0')
E('S_IMAD_I            R60, R11, 16, RZ, CTRL_ALU(4)')
E('S_IADD3_I           R49, R49, 12, RZ, CTRL_ALU(1) ; sh2 = 12 + 2k')
E('S_IADD3_R           R60, R60, R59, RZ, CTRL_ALU(4)')
E('S_IADD3_I           R60, R60, 8, RZ, CTRL_ALU(1)  ; qlane = lane_off + 8 + 16k')
E('S_ISETP_U32_I       CMP_EQ, P2, R10, 0, CTRL_YLD(13) ; lane 0 stores')
E('S_SHL_I             R61, R1, 4, CTRL_ALU(4)')
E('S_IMAD_I            R61, R12, 4, R61, CTRL_ALU(4) ; row0 = cx*16 + warp*4')
E('S_IADD3_R           R58, R58, R61, RZ, CTRL_ALU(1) ; y index base')
E('S_IMAD_R            R15, R14, R44, R61, CTRL_WAIT(16, 6) ; rowidx0 = eid*N + row0 (wait eid)')
E('S_IMAD_WIDE_U32_R   R50, R15, R46, R4, CTRL_ALU(1)')
E('S_IMAD_WIDE_U32_R   R54, R15, R46, R6, CTRL_ALU(5)')
E('S_IMAD_WIDE_U32_I   R52, R60, 1, R50, CTRL_ALU(1)')
E('S_IMAD_WIDE_U32_I   R56, R60, 1, R54, CTRL_ALU(1)')
E('S_IMAD_WIDE_U32_I   R50, R59, 1, R50, CTRL_ALU(1)')
E('S_IMAD_WIDE_U32_I   R54, R59, 1, R54, CTRL_ALU(5)')

def row_loads(r, buf, bar):
    ro = r * 1088
    for m, (h, q) in enumerate(((HG, QG), (HU, QU))):
        b = buf + 12 * m
        E(f'S_LDG_E_64          R{b},   R{h}, {ro},       CTRL_WR({bar}, 1)')
        E(f'S_LDG_E_64          R{b+2}, R{h}, {ro+544},   CTRL_WR({bar}, 1)')
        E(f'S_LDG_E_64          R{b+4}, R{q}, {ro},       CTRL_WR({bar}, 1)')
        E(f'S_LDG_E_64          R{b+6}, R{q}, {ro+8},     CTRL_WR({bar}, 1)')
        E(f'S_LDG_E_64          R{b+8}, R{q}, {ro+544},   CTRL_WR({bar}, 1)')
        E(f'S_LDG_E_64          R{b+10}, R{q}, {ro+552},  CTRL_WR({bar}, 1)')

row_loads(0, BUF[0], 2)
row_loads(1, BUF[1], 3)

# constants for the decode
E('S_MOV_I             R34, 0xbfad9881, CTRL_ALU(1)  ; kvalues_iq4nl int8 [0..3]')
E('S_MOV_I             R35, 0xf6eaddcf, CTRL_ALU(1)')
E('S_MOV_I             R36, 0x26190d01, CTRL_ALU(1)')
E('S_MOV_I             R37, 0x71594535, CTRL_ALU(1)')
E('S_MOV_I             R38, 0x32103210, CTRL_ALU(1)')
E('S_MOV_I             R39, 0x4b000000, CTRL_ALU(1)')

# ---- quantize x: thread pair (h = 0, 1) shares one 32-block
xs = list(range(16, 32))
E('S_FMAX_ABS_R        R59, RZ, R16, CTRL_WAIT(2, 1)  ; wait x (bar 1)')
E('S_FMAX_ABS_R        R60, RZ, R24, CTRL_ALU(1)')
for i in range(1, 8):
    E(f'S_FMAX_ABS_R        R59, R59, R{16+i}, CTRL_ALU(1)')
    E(f'S_FMAX_ABS_R        R60, R60, R{24+i}, CTRL_ALU(1)')
E('S_FMAX_R            R59, R59, R60, CTRL_ALU(5)')
E('S_SHFL_BFLY         R60, R59, 1, CTRL_WR(0, 1)')
E('S_FMAX_R            R59, R59, R60, CTRL_WAIT(1, 5)  ; amax')
E('S_FMUL_I            R62, R59, 0x38020610, CTRL_ALU(1) ; xs = amax / (127 * 254)')
E('S_MUFU              MUFU_RCP, R61, R59, CTRL_WR(0, 1)')
E('S_FSETP_R           CMP_GT, P3, R59, RZ, CTRL_YLD(13)')
E('S_MOV_I             R123, 0x4b400000, CTRL_ALU(1) ; 1.5 * 2^23')
E('S_MOV_I             R124, 0x437e0000, CTRL_ALU(1) ; 254')
E('S_MOV_I             R125, 0xbf800000, CTRL_ALU(1) ; -1')
E('S_FSEL_R            R61, R61, RZ, P3, CTRL_WAIT(1, 5)')
E('S_FMUL_I            R61, R61, 0x42fe0000, CTRL_ALU(5) ; 127 / amax')
for x in xs:
    E(f'S_FMUL_R            R{x}, R{x}, R61, CTRL_ALU(1)')
# two int8 limbs: y = x * 127/amax = q1 + q2 / 254 (q1 = rne(y), q2 = rne(254 (y - q1)));
# both come out as the low byte of y + 1.5 * 2^23. Hi words -> R12..R15, lo words -> R116..R119.
# word order A_j = [L4j, H4j, L4j+1, H4j+1], B_j = [L4j+2, H4j+2, L4j+3, H4j+3]
for wi in range(4):
    els = (16 + 2 * wi, 24 + 2 * wi, 17 + 2 * wi, 25 + 2 * wi)    # L, H, L+1, H+1
    for j, x in enumerate(els):
        t = 112 + j
        E(f'S_FADD_I            R{t}, R{x}, 0x4b400000, CTRL_ALU(1)')
        E(f'S_FADD_I            R116, R{t}, 0xcb400000, CTRL_ALU(1)  ; q1')
        E(f'S_FFMA_R            R{x}, R116, R125, R{x}, CTRL_ALU(1)  ; y - q1')
        E(f'S_FFMA_R            R{x}, R{x}, R124, R123, CTRL_ALU(1)  ; q2 bits')
    E('S_PRMT_I            R112, R112, 0x0040, R113, CTRL_ALU(1)')
    E('S_PRMT_I            R114, R114, 0x0040, R115, CTRL_ALU(1)')
    E(f'S_PRMT_I            R{12+wi}, R112, 0x5410, R114, CTRL_ALU(1)')
for wi in range(4):
    a, b = 16 + 2 * wi, 24 + 2 * wi
    E(f'S_PRMT_I            R{a}, R{a}, 0x0040, R{b}, CTRL_ALU(1)')
    E(f'S_PRMT_I            R{a+1}, R{a+1}, 0x0040, R{b+1}, CTRL_ALU(1)')
    E(f'S_PRMT_I            R{116+wi}, R{a}, 0x5410, R{a+1}, CTRL_ALU(1)')
E('S_IMAD_I            R59, R0, 16, RZ, CTRL_ALU(1)  ; smem x dst = t*16')
E('S_SHF_R_U32_I       R60, R0, 1, CTRL_ALU(4)')
E('S_IMAD_I            R60, R60, 4, RZ, CTRL_ALU(5)  ; b*4')
E('S_STS_128           R59, 0, R12, CTRL_ALU(1)')
E('S_STS_128           R59, 2048, R116, CTRL_ALU(1)')
E('S_STS               R60, 4096, R62, CTRL_ALU(1)')
E('S_BAR_SYNC          CTRL_ALU(6)')
# lane loads: hi int8 x for blocks lane and lane+32, scales (lo limbs load per block)
E(f'S_IMAD_I            R{LANE32}, R10, 32, RZ, CTRL_ALU(1)')
E('S_IMAD_I            R60, R10, 4, RZ, CTRL_ALU(5)')
E(f'S_LDS_128           R16, R{LANE32}, 0,    CTRL_WR(4, 1)  ; (bar 4)')
E(f'S_LDS_128           R20, R{LANE32}, 16,   CTRL_WR(4, 1)')
E(f'S_LDS_128           R24, R{LANE32}, 1024, CTRL_WR(4, 1)')
E(f'S_LDS_128           R28, R{LANE32}, 1040, CTRL_WR(4, 1)')
E('S_LDS               R32, R60, 4096, CTRL_WR(4, 1)')
E('S_LDS               R33, R60, 4224, CTRL_WR(4, 1)')

# ---------------------------------------------------------------- compute
def block_ops(buf, m, sb, tset, scr, dot, acc, first_acc, lo):
    """ops: (text, dsts, srcs, ctrl, latency)"""
    b = buf + 12 * m
    hd = b + 2 * sb
    qs = b + 4 + 4 * sb
    xb = XR + 8 * sb
    xsr = XS0 + sb
    q7, q7h, a0, b0, a1, b1 = tset
    s1, s2 = scr
    o = []
    def op(t, d, s, c=CTRL1, lat=5): o.append((t, d, s, c, lat))
    op(f'S_LDS_128           R{lo}, R{LANE32}, {2048 + 1024*sb}', list(range(lo, lo + 4)), [LANE32],
       'CTRL_WR(4, 1)', 25)
    op(f'S_LDS_128           R{lo+4}, R{LANE32}, {2064 + 1024*sb}', list(range(lo + 4, lo + 8)), [LANE32],
       'CTRL_WR(4, 1)', 25)
    op(f'S_SHF_R_U32_HI_R    R{s1}, R{SH4}, R{hd+1}', [s1], [SH4, hd + 1])
    op(f'S_SHF_R_U32_HI_R    R{s2}, R{SH2}, R{hd}', [s2], [SH2, hd])
    op(f'S_LOP3_3I           R{s2}, R{s2}, 0x30, R{MAG}, 0xea', [s2], [s2, MAG])
    op(f'S_LOP3_3I           R{s1}, R{s1}, 0xf, R{s2}, 0xea', [s1], [s1, s2])
    op(f'S_FADD_I            R{s1}, R{s1}, 0xcb000020', [s1], [s1])
    op(f'S_F16_TO_F32_H0     R{s2}, R{hd}', [s2], [hd])
    op(f'S_FMUL_R            R{s1}, R{s2}, R{s1}', [s1], [s2, s1])
    op(f'S_FMUL_R            R{s1}, R{s1}, R{xsr}', [s1], [s1, xsr])
    for w in range(4):
        q = qs + w
        op(f'S_LOP3_I            R{q7}, R{q}, 0x77777777, LOP3_AND', [q7], [q])
        op(f'S_SHF_R_U32_I       R{q7h}, R{q7}, 16', [q7h], [q7])
        op(f'S_PRMT_R            R{a0}, R{T0}, R{q7}, R{T0+1}', [a0], [T0, q7, T0 + 1])
        op(f'S_PRMT_R            R{b0}, R{T0+2}, R{q7}, R{T0+3}', [b0], [T0 + 2, q7, T0 + 3])
        op(f'S_PRMT_R            R{a1}, R{T0}, R{q7h}, R{T0+1}', [a1], [T0, q7h, T0 + 1])
        op(f'S_PRMT_R            R{b1}, R{T0+2}, R{q7h}, R{T0+3}', [b1], [T0 + 2, q7h, T0 + 3])
        op(f'S_SHF_R_U32_I       R{q7}, R{q}, 1', [q7], [q])
        op(f'S_LOP3_3I           R{q7}, R{q7}, 0x44444444, R{C3210}, 0xea', [q7], [q7, C3210])
        op(f'S_SHF_R_U32_I       R{q7h}, R{q7}, 16', [q7h], [q7])
        op(f'S_PRMT_R            R{a0}, R{a0}, R{q7}, R{b0}', [a0], [a0, q7, b0])
        op(f'S_PRMT_R            R{a1}, R{a1}, R{q7h}, R{b1}', [a1], [a1, q7h, b1])
        src = 'RZ' if w == 0 else f'R{dot}'
        op(f'S_IDP4A_S8          R{dot}, R{a0}, R{xb+2*w}, {src}', [dot], [a0, xb + 2 * w] + ([dot] if w else []))
        op(f'S_IDP4A_S8          R{dot}, R{a1}, R{xb+2*w+1}, R{dot}', [dot], [a1, xb + 2 * w + 1, dot])
        srcl = 'RZ' if w == 0 else f'R{s2}'
        op(f'S_IDP4A_S8          R{s2}, R{a0}, R{lo+2*w}, {srcl}', [s2], [a0, lo + 2 * w] + ([s2] if w else [lo + 4]),
           'CTRL_WAIT(16, 1)' if w == 0 else CTRL1)
        op(f'S_IDP4A_S8          R{s2}, R{a1}, R{lo+2*w+1}, R{s2}', [s2], [a1, lo + 2 * w + 1, s2])
    op(f'S_IMAD_I            R{dot}, R{dot}, 254, R{s2}', [dot], [dot, s2])
    op(f'S_I2F_S32           R{dot}, R{dot}', [dot], [dot])  # I2FP.F32.S32: fixed latency on SM120
    if first_acc:
        op(f'S_FMUL_R            R{acc}, R{s1}, R{dot}', [acc], [s1, dot])
    else:
        op(f'S_FFMA_R            R{acc}, R{s1}, R{dot}, R{acc}', [acc], [s1, dot, acc])
    return o

def schedule(streams):
    """Greedy list schedule of independent-ish streams. RAW gap 5, WAR/WAW order."""
    ops = []
    for si, st in enumerate(streams):
        for pi, (t, d, s, c, lat) in enumerate(st):
            ops.append(dict(t=t, d=d, s=s, c=c, lat=lat, prio=(pi, si)))
    # dependencies in a merged program order: stream-by-stream concatenation is a valid
    # sequential order (the original), so build deps over it
    lw, rd = {}, {}
    for i, o in enumerate(ops):
        o['pred'] = []
        for r in o['s']:
            if r in lw:
                o["pred"].append((lw[r], ops[lw[r]]["lat"]))
        for r in o['d']:
            if r in lw:
                o['pred'].append((lw[r], 1))
            for j in rd.get(r, []):
                if j != i:
                    o['pred'].append((j, 1))
        for r in o['s']:
            rd.setdefault(r, []).append(i)
        for r in o['d']:
            lw[r] = i
            rd[r] = []
    done, tm, order, t = set(), {}, [], 0
    while len(order) < len(ops):
        best = None
        for i, o in enumerate(ops):
            if i in done or any(p not in done for p, _ in o['pred']):
                continue
            ready = max([tm[p] + l for p, l in o['pred']] + [0])
            key = (max(ready, t), o['prio'])
            if best is None or key < best[0]:
                best = (key, i)
        i = best[1]
        t = max(t, best[0][0])
        tm[i] = t
        t += 1
        done.add(i)
        order.append(i)
    return [(ops[i]["t"], ops[i]["c"]) for i in order]

def compute_row(r, buf, wait_mask):
    E(f'S_NOP               CTRL_WAIT({wait_mask}, 1)')
    ag, au = ACC + 2 * r, ACC + 2 * r + 1
    streams = [block_ops(buf, 0, 0, TSET[0], SCR[0], DOT[0], ag, True, LO[0]),
               block_ops(buf, 0, 1, TSET[1], SCR[1], DOT[1], ag, False, LO[1]),
               block_ops(buf, 1, 0, TSET[0], SCR[0], DOT[0], au, True, LO[0]),
               block_ops(buf, 1, 1, TSET[1], SCR[1], DOT[1], au, False, LO[1])]
    for t, c in schedule(streams):
        E(f"{t}, {c}")

compute_row(0, BUF[0], 4 | 16)
row_loads(2, BUF[0], 2)
compute_row(1, BUF[1], 8)
row_loads(3, BUF[1], 3)
compute_row(2, BUF[0], 4)
compute_row(3, BUF[1], 8)

# ---------------------------------------------------------------- reduce + store
tmp = [120, 121, 122, 123, 124, 125, 12, 13]
d = 16
while d:
    for i in range(8):
        E(f'S_SHFL_BFLY         R{tmp[i]}, R{ACC+i}, {d}, CTRL_WR(0, 1)')
    for i in range(8):
        c = 'CTRL_WAIT(1, 1)' if i == 0 else CTRL1
        E(f'S_FADD_R            R{ACC+i}, R{ACC+i}, R{tmp[i]}, {c}')
    d >>= 1
for r in range(4):
    g, u, e = ACC + 2 * r, ACC + 2 * r + 1, 120 + r
    E(f'S_FMUL_I            R{e}, R{g}, F32_NEG_LOG2E, CTRL_ALU(5), PRED_P2')
    E(f'S_MUFU              MUFU_EX2, R{e}, R{e}, CTRL_WR(0, 1), PRED_P2')
    E(f'S_FADD_I            R{e}, R{e}, F32_ONE, CTRL_WAIT(1, 5), PRED_P2')
    E(f'S_MUFU              MUFU_RCP, R{e}, R{e}, CTRL_WR(0, 1), PRED_P2')
    E(f'S_FMUL_R            R{g}, R{g}, R{e}, CTRL_WAIT(1, 5), PRED_P2')
    E(f'S_FMUL_R            R{e}, R{g}, R{u}, CTRL_ALU(5), PRED_P2')
E('S_MOV_C0            R40, 0x178, CTRL_ALU(1)')
E('S_MOV_C0            R41, 0x17c, CTRL_ALU(5)')
E('S_IMAD_WIDE_U32_I   R124, R58, 4, R40, CTRL_ALU(5)')
E('S_STG_E_128         R124, 0, R120, CTRL_RD(0, 1), PRED_P2')
E('S_EXIT              PRED_PT, CTRL_WAIT(1, 5) ; SM120 frees registers at EXIT: wait for the store read')

hdr = """; ============================================================================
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
"""
sys.stdout.write(hdr + '\n'.join(out) + '\n    FINISH\n\n')
