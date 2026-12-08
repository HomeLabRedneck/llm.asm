"""Generate k_gemv_q5k_b2_k2048 (batch 2, K == 2048, M % 4 == 0, row stride 1408).

grid = (M / 4, 1, 1), block = 128, regs = 128, shmem = 0x80. Same c0 ABI as k_gemv_q5k_b2:
c0[0x160] w_va, [0x168] x_va, [0x170] y_va, [0x178] M, [0x17c] K, [0x180] row_stride, [0x184] flags.

The 4 warps split K: thread t owns super-block bk = t >> 4, sub-block pair p = (t >> 2) & 3,
columns 8c .. 8c+7 (c = t & 3) of sub-blocks 2p and 2p+1. Its 16 x values per token stay in
registers for all 4 rows of the CTA, and all 4 rows' weight loads are issued up front (one
DRAM round trip per CTA). Float math throughout, with sum(x) per 8-group precomputed so the
min term is one FFMA per sub-block: acc += d*sc * sum(q*x) - dmin*m * sum(x).
Reduction: 8 values (4 rows x 2 tokens) by transposing butterfly (7 SHFL), then SMEM across warps.
"""
import sys

out = []
def E(s): out.append('    ' + s)

MB0, MB1, SP = 13, 6, 12
PH, PQ, PE, XP = 14, 16, 18, 4
XB = (20, 36)                  # token t: sb0 x[0..7] at XB[t], sb1 at XB[t] + 8
NSX = 52                       # -sum(x): sb + 2 t
WR = 56                        # row r: h0..h3, q0, q1, e0, e1 at 56 + 8 r
ACC = 88                       # row r token t -> 88 + 2 r + t
SETS = (list(range(96, 111)), list(range(111, 126)))
CTRL1 = 'CTRL_ALU(1)'
STRIDE = 1408

# ---------------------------------------------------------------- prologue
E('S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)')
E('S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)')
E('S_MOV_C0            R2, 0x160, CTRL_ALU(1)          ; w_va')
E('S_MOV_C0            R3, 0x164, CTRL_ALU(1)')
E('S_MOV_C0            R4, 0x168, CTRL_ALU(1)          ; x_va')
E('S_MOV_C0            R5, 0x16c, CTRL_ALU(1)')
E('S_MOV_C0            R8, 0x180, CTRL_ALU(1)          ; row_stride')
E(f'S_MOV_I             R{MB0}, F32_MAGIC_B0, CTRL_ALU(1)')
E(f'S_MOV_I             R{MB1}, F32_MAGIC_B1, CTRL_ALU(1)')
E('S_SHL_I             R9, R1, 2, CTRL_WAIT(2, 6)      ; row0 = cta * 4 (wait ctaid)')
E('S_IMAD_WIDE_U32_R   R2, R9, R8, R2, CTRL_ALU(1)     ; w row0')
E('S_SHF_R_U32_I       R10, R0, 4, CTRL_WAIT(1, 1)     ; bk (wait tid)')
E('S_SHF_R_U32_I       R11, R0, 2, CTRL_ALU(1)')
E('S_LOP3_I            R7, R0, 3, LOP3_AND, CTRL_ALU(1) ; c')
E('S_LOP3_I            R11, R11, 3, LOP3_AND, CTRL_ALU(4) ; p')
E(f'S_IMAD_I            R{SP}, R11, 2, RZ, CTRL_ALU(1)  ; shift = 2p')
E(f'S_IMAD_WIDE_U32_I   R{PH}, R10, 176, R2, CTRL_ALU(1) ; hdr = w + 176 bk')
E('S_IMAD_I            R9, R11, 32, RZ, CTRL_ALU(4)')
E('S_IMAD_I            R9, R7, 8, R9, CTRL_ALU(1)')
E('S_IMAD_I            R8, R7, 8, RZ, CTRL_ALU(4)')
E('S_IADD3_I           R9, R9, 48, RZ, CTRL_ALU(1)')
E('S_IADD3_I           R8, R8, 16, RZ, CTRL_ALU(4)')
E(f'S_IMAD_WIDE_U32_I   R{PQ}, R9, 1, R{PH}, CTRL_ALU(1) ; qs + 32p + 8c')
E(f'S_IMAD_WIDE_U32_I   R{PE}, R8, 1, R{PH}, CTRL_ALU(5) ; qh + 8c')
for r in range(4):
    b, bar = WR + 8 * r, 2 + r
    E(f'S_LDG_E_128         R{b},   R{PH}, {r*STRIDE}, CTRL_WR({bar}, 1)')
    E(f'S_LDG_E_64          R{b+4}, R{PQ}, {r*STRIDE}, CTRL_WR({bar}, 1)')
    E(f'S_LDG_E_64          R{b+6}, R{PE}, {r*STRIDE}, CTRL_WR({bar}, 1)')
E('S_IMAD_I            R9, R10, 1024, RZ, CTRL_ALU(4)')
E('S_IMAD_I            R9, R11, 256, R9, CTRL_ALU(4)')
E('S_IMAD_I            R9, R7, 32, R9, CTRL_ALU(4)')
E(f'S_IMAD_WIDE_U32_I   R{XP}, R9, 1, R{XP}, CTRL_ALU(5)  ; x + 4 (256 bk + 64 p + 8 c)')
for t in range(2):
    for sb in range(2):
        base = XB[t] + 8 * sb
        off = 8192 * t + 128 * sb
        E(f'S_LDG_E_128         R{base},   R{XP}, {off},    CTRL_WR(1, 1)')
        E(f'S_LDG_E_128         R{base+4}, R{XP}, {off+16}, CTRL_WR(1, 1)')
E('S_ISETP_U32_I       CMP_GE, P4, R11, 2, CTRL_ALU(1)')
E('S_LOP3_I            R9, R11, 1, LOP3_AND, CTRL_ALU(4)')
E('S_ISETP_U32_I       CMP_NE, P5, R9, 0, CTRL_ALU(1)')
# output address + residual load now (threads 0..7), off the CTA's critical path:
# thread t < 8 stores row (t >> 1), token (t & 1) -> y + 4 (tok * M + cta * 4 + row)
E('S_MOV_C0            R2, 0x170, CTRL_ALU(1)          ; y_va')
E('S_MOV_C0            R3, 0x174, CTRL_ALU(1)')
E('S_MOV_C0            R8, 0x178, CTRL_ALU(1)          ; M')
E('S_MOV_C0            R7, 0x184, CTRL_ALU(1)          ; flags')
E('S_SHF_R_U32_I       R11, R0, 1, CTRL_ALU(1)')
E('S_LOP3_I            R9, R0, 1, LOP3_AND, CTRL_ALU(4)')
E('S_IMAD_I            R11, R1, 4, R11, CTRL_ALU(4)')
E('S_IMAD_R            R11, R9, R8, R11, CTRL_ALU(4)')
E('S_IMAD_WIDE_U32_I   R2, R11, 4, R2, CTRL_ALU(1)')
E('S_ISETP_U32_I       CMP_GE, P6, R0, 8, CTRL_YLD(13) ; threads >= 8 never touch y')
E('S_ISETP_U32_I       CMP_EQ, P3, R7, 0, CTRL_YLD(13) ; flags == 0: no residual')
E('S_LDG_E             R10, R2, 0, CTRL_WR(1, 1), PRED_NP6 ; residual (bar 1, with x)')
for i, bit in enumerate((16, 8, 4)):
    E(f'S_LOP3_I            R9, R0, {bit}, LOP3_AND, CTRL_ALU(4)')
    E(f'S_ISETP_U32_I       CMP_NE, P{i}, R9, 0, CTRL_ALU(1)')

# ---- -sum(x) per 8-group (x arrives from L2 well before the weights)
tA = list(range(96, 112))         # both temp sets are free here
E('S_NOP               CTRL_WAIT(2, 1)                 ; wait x (bar 1)')
for t in range(2):
    for sb in range(2):
        x = XB[t] + 8 * sb
        g = NSX + sb + 2 * t
        o = tA[4 * (sb + 2 * t):]
        E(f'S_FADD_R            R{o[0]}, R{x}, R{x+1}, CTRL_ALU(1)')
        E(f'S_FADD_R            R{o[1]}, R{x+2}, R{x+3}, CTRL_ALU(1)')
        E(f'S_FADD_R            R{o[2]}, R{x+4}, R{x+5}, CTRL_ALU(1)')
        E(f'S_FADD_R            R{o[3]}, R{x+6}, R{x+7}, CTRL_ALU(1)')
for t in range(2):
    for sb in range(2):
        g = NSX + sb + 2 * t
        o = tA[4 * (sb + 2 * t):]
        E(f'S_FADD_R            R{o[0]}, R{o[0]}, R{o[1]}, CTRL_ALU(1)')
        E(f'S_FADD_R            R{o[2]}, R{o[2]}, R{o[3]}, CTRL_ALU(1)')
for t in range(2):
    for sb in range(2):
        g = NSX + sb + 2 * t
        o = tA[4 * (sb + 2 * t):]
        E(f'S_FADD_R            R{g}, R{o[0]}, R{o[2]}, CTRL_ALU(1)')
for g in range(NSX, NSX + 4):
    E(f'S_LOP3_I            R{g}, R{g}, 0x80000000, LOP3_XOR, CTRL_ALU(1)')

# ---------------------------------------------------------------- compute
def row_ops(r, S):
    """ops: (text, dsts, srcs, pred)"""
    h0, h1, h2, h3, q0, q1, e0, e1 = range(WR + 8 * r, WR + 8 * r + 8)
    D = S[0:4]
    Er, T, W0, W1, WH = S[4:9]
    F = S[9:13]
    S0, S1 = S[13:15]
    o = []
    def op(t, d, s, pred=''): o.append((t, d, s, pred))
    P4, P5 = ', PRED_P4', ', PRED_P5'
    # 6-bit scales/mins of sub-blocks 2p, 2p+1 -> low two bytes of h1 (sc) and h2 (m)
    op(f'S_SHF_R_U32_I       R{S0}, R{h1}, 2', [S0], [h1], P4)
    op(f'S_LOP3_I            R{S0}, R{S0}, 0x30303030, LOP3_AND', [S0], [S0], P4)
    op(f'S_SHF_R_U32_I       R{S1}, R{h2}, 2', [S1], [h2], P4)
    op(f'S_LOP3_I            R{S1}, R{S1}, 0x30303030, LOP3_AND', [S1], [S1], P4)
    op(f'S_SHF_R_U32_I       R{WH}, R{h3}, 4', [WH], [h3], P4)
    op(f'S_LOP3_3I           R{h1}, R{h3}, 0x0f0f0f0f, R{S0}, LOP3_AB_OR_C', [h1], [h3, S0, h1], P4)
    op(f'S_LOP3_3I           R{h2}, R{WH}, 0x0f0f0f0f, R{S1}, LOP3_AB_OR_C', [h2], [WH, S1, h2], P4)
    op(f'S_SHF_R_U32_I       R{h1}, R{h1}, 16', [h1], [h1], P5)
    op(f'S_SHF_R_U32_I       R{h2}, R{h2}, 16', [h2], [h2], P5)
    op(f'S_LOP3_3I           R{F[0]}, R{h1}, 0x003f, R{MB0}, LOP3_AB_OR_C', [F[0]], [h1, MB0])
    op(f'S_LOP3_3I           R{F[1]}, R{h1}, 0x3f00, R{MB1}, LOP3_AB_OR_C', [F[1]], [h1, MB1])
    op(f'S_LOP3_3I           R{F[2]}, R{h2}, 0x003f, R{MB0}, LOP3_AB_OR_C', [F[2]], [h2, MB0])
    op(f'S_LOP3_3I           R{F[3]}, R{h2}, 0x3f00, R{MB1}, LOP3_AB_OR_C', [F[3]], [h2, MB1])
    for j, m in enumerate(('B0', 'B1', 'B0', 'B1')):
        op(f'S_FADD_I            R{F[j]}, R{F[j]}, F32_NEG_MAGIC_{m}', [F[j]], [F[j]])
    op(f'S_F16_TO_F32_H0     R{S0}, R{h0}', [S0], [h0])
    op(f'S_F16_TO_F32_H1     R{S1}, R{h0}', [S1], [h0])
    op(f'S_FMUL_R            R{h1}, R{S0}, R{F[0]}', [h1], [S0, F[0]])     # d * sc0
    op(f'S_FMUL_R            R{h2}, R{S0}, R{F[1]}', [h2], [S0, F[1]])     # d * sc1
    op(f'S_FMUL_R            R{h3}, R{S1}, R{F[2]}', [h3], [S1, F[2]])     # dmin * m0
    op(f'S_FMUL_R            R{h0}, R{S1}, R{F[3]}', [h0], [S1, F[3]])     # dmin * m1
    first = [True] * 4
    for k, (q, e) in enumerate(((q0, e0), (q1, e1))):
        op(f'S_SHF_R_U32_HI_R    R{Er}, R{SP}, R{e}', [Er], [SP, e])
        op(f'S_LOP3_I            R{W0}, R{q}, 0x0f0f0f0f, LOP3_AND', [W0], [q])
        op(f'S_LOP3_I            R{T}, R{Er}, 0x01010101, LOP3_AND', [T], [Er])
        op(f'S_IMAD_I            R{W0}, R{T}, 16, R{W0}', [W0], [T, W0])
        op(f'S_SHF_R_U32_I       R{W1}, R{q}, 4', [W1], [q])
        op(f'S_LOP3_I            R{W1}, R{W1}, 0x0f0f0f0f, LOP3_AND', [W1], [W1])
        op(f'S_LOP3_I            R{T}, R{Er}, 0x02020202, LOP3_AND', [T], [Er])
        op(f'S_IMAD_I            R{W1}, R{T}, 8, R{W1}', [W1], [T, W1])
        for sb, W in enumerate((W0, W1)):
            op(f'S_SHF_R_U32_I       R{WH}, R{W}, 16', [WH], [W])
            op(f'S_LOP3_3I           R{F[0]}, R{W}, 0x00ff, R{MB0}, LOP3_AB_OR_C', [F[0]], [W, MB0])
            op(f'S_LOP3_3I           R{F[1]}, R{W}, 0xff00, R{MB1}, LOP3_AB_OR_C', [F[1]], [W, MB1])
            op(f'S_LOP3_3I           R{F[2]}, R{WH}, 0x00ff, R{MB0}, LOP3_AB_OR_C', [F[2]], [WH, MB0])
            op(f'S_LOP3_3I           R{F[3]}, R{WH}, 0xff00, R{MB1}, LOP3_AB_OR_C', [F[3]], [WH, MB1])
            for j, m in enumerate(('B0', 'B1', 'B0', 'B1')):
                op(f'S_FADD_I            R{F[j]}, R{F[j]}, F32_NEG_MAGIC_{m}', [F[j]], [F[j]])
            for t in range(2):
                di = sb + 2 * t
                for j in range(4):
                    x = XB[t] + 8 * sb + 4 * k + j
                    if first[di]:
                        op(f'S_FMUL_R            R{D[di]}, R{F[j]}, R{x}', [D[di]], [F[j], x])
                        first[di] = False
                    else:
                        op(f'S_FFMA_R            R{D[di]}, R{F[j]}, R{x}, R{D[di]}', [D[di]], [F[j], x, D[di]])
    for t in range(2):
        a = ACC + 2 * r + t
        op(f'S_FMUL_R            R{a}, R{h1}, R{D[2*t]}', [a], [h1, D[2 * t]])
        op(f'S_FFMA_R            R{a}, R{h2}, R{D[1+2*t]}, R{a}', [a], [h2, D[1 + 2 * t], a])
        op(f'S_FFMA_R            R{a}, R{h3}, R{NSX+2*t}, R{a}', [a], [h3, NSX + 2 * t, a])
        op(f'S_FFMA_R            R{a}, R{h0}, R{NSX+1+2*t}, R{a}', [a], [h0, NSX + 1 + 2 * t, a])
    return o

def schedule(streams):
    """Greedy list schedule. RAW gap 5, WAR/WAW order (fix_latency inserts exact stalls)."""
    ops = []
    for si, st in enumerate(streams):
        for pi, (t, d, s, pred) in enumerate(st):
            ops.append(dict(t=t, d=d, s=s, pred=pred, prio=(pi, si)))
    lw, rd = {}, {}
    for i, o in enumerate(ops):
        o['dep'] = []
        for r in o['s']:
            if r in lw:
                o['dep'].append((lw[r], 5))
        for r in o['d']:
            if r in lw:
                o['dep'].append((lw[r], 1))
            for j in rd.get(r, []):
                if j != i:
                    o['dep'].append((j, 1))
        for r in o['s']:
            rd.setdefault(r, []).append(i)
        for r in o['d']:
            lw[r] = i
            rd[r] = []
    done, tm, order, t = set(), {}, [], 0
    while len(order) < len(ops):
        best = None
        for i, o in enumerate(ops):
            if i in done or any(p not in done for p, _ in o['dep']):
                continue
            ready = max([tm[p] + l for p, l in o['dep']] + [0])
            key = (max(ready, t), o['prio'])
            if best is None or key < best[0]:
                best = (key, i)
        i = best[1]
        t = max(t, best[0][0])
        tm[i] = t
        t += 1
        done.add(i)
        order.append(i)
    return [ops[i] for i in order]

E('S_NOP               CTRL_WAIT(60, 1)                ; wait all 4 rows (bars 2..5)')
for o in schedule([row_ops(r, SETS[r & 1]) for r in range(4)]):
    E(f"{o['t']}, {CTRL1}{o['pred']}")

# ---------------------------------------------------------------- reduce + store
V = list(range(ACC, ACC + 8))      # index v = 2 r + t
snd, kep, rcv = SETS[0][0:4], SETS[0][4:8], SETS[0][8:12]
n = 4
for d, P in ((16, 0), (8, 1), (4, 2)):
    for i in range(n):
        E(f'S_FSEL_R            R{snd[i]}, R{V[i]}, R{V[i+n]}, P{P}, CTRL_ALU(1)')
        E(f'S_FSEL_R            R{kep[i]}, R{V[i+n]}, R{V[i]}, P{P}, CTRL_ALU(1)')
    for i in range(n):
        E(f'S_SHFL_BFLY         R{rcv[i]}, R{snd[i]}, {d}, CTRL_WR(0, 1)')
    for i in range(n):
        c = 'CTRL_WAIT(1, 1)' if i == 0 else CTRL1
        E(f'S_FADD_R            R{V[i]}, R{kep[i]}, R{rcv[i]}, {c}')
    n >>= 1
for d in (2, 1):
    E(f'S_SHFL_BFLY         R{rcv[0]}, R{V[0]}, {d}, CTRL_WR(0, 1)')
    E(f'S_FADD_R            R{V[0]}, R{V[0]}, R{rcv[0]}, CTRL_WAIT(1, 1)')
# lane holds v = (t >> 2) & 7 of warp t >> 5; smem[(t >> 2) * 4] = [warp][v]
# all 4 lanes of a quad hold the same total: they all store it (no predicate)
E('S_LOP3_I            R9, R0, 0xfc, LOP3_AND, CTRL_ALU(4)')
E(f'S_STS               R9, 0, R{V[0]}, CTRL_RD(3, 1)')
E('S_BAR_SYNC          CTRL_WAIT(8, 6)                 ; STS data must land before the barrier (rd bar 3)')
E('S_EXIT              PRED_P6, CTRL_ALU(4)')
E('S_SHL_I             R9, R0, 2, CTRL_ALU(4)')
for w in range(4):
    E(f'S_LDS               R{96+w}, R9, {32*w}, CTRL_WR(1, 1)')
E('S_FADD_R            R96, R96, R97, CTRL_WAIT(2, 1)  ; wait lds (bar 1)')
E('S_FSEL_R            R10, RZ, R10, P3, CTRL_ALU(1)   ; flags == 0 -> no residual')
E('S_FADD_R            R96, R96, R98, CTRL_ALU(1)')
E('S_FADD_R            R96, R96, R99, CTRL_ALU(1)')
E('S_FADD_R            R96, R96, R10, CTRL_ALU(5)')
E('S_STG_E             R2, 0, R96, CTRL_RD(0, 1)')
E('S_EXIT              PRED_PT, CTRL_WAIT(1, 5) ; SM120 frees registers at EXIT: wait for the store read')

hdr = """; ============================================================================
; 15b. k_gemv_q5k_b2_k2048  (batch 2, K == 2048, M % 4 == 0, row stride 1408) -- generated by gen_q5k2.py
;    4 rows per CTA, the 4 warps split K. Thread t: super-block t >> 4, sub-blocks 2p, 2p+1
;    (p = (t >> 2) & 3), columns 8 (t & 3) .. +7. x stays in registers for all 4 rows; every
;    row's weights load up front. acc += d sc * sum(q x) - dmin m * sum(x), float throughout.
;    grid = (M / 4, 1, 1), block = 128, regs = 128, shmem = 0x80. Same c0 ABI as k_gemv_q5k_b2.
; ============================================================================
KERNEL k_gemv_q5k_b2_k2048
"""
sys.stdout.write(hdr + '\n'.join(out) + '\n    FINISH\n\n')
