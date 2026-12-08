"""Generate k_gemv_q5k_b2_k2048p: persistent, software-pipelined batch-2 Q5_K GEMV.

K == 2048, row stride 1408, M % 2 == 0, flags == 0 (no residual; the host routes flags != 0
to k_gemv_q5k_b2_k2048). block = 128, regs = 128, shmem = 1024. c0 as k_gemv_q5k_b2 plus
[0x188] y2_va, [0x190] M2, [0x194] G1, [0x198] G2; grid = G1 + G2 (host keeps it <= 680,
4 CTAs x 170 SMs). CTAs < G1 do segment 1 (M1 rows -> y), the rest do segment 2 (the next
M2 rows of the same weight tensor -> y2), so qkv and z of attn_qkv_gate share one launch.

Each CTA walks 2-row groups gi = cta, cta + G, ... (NG = M / 2). Per-thread layout as in
k_gemv_q5k_b2_k2048: super-block t >> 4, sub-blocks 2p, 2p+1 (p = (t >> 2) & 3), columns
8 (t & 3) .. +7; x (32 regs) and -sum(x) stay in registers for the whole kernel.
Weights are triple-buffered: buffer k (scoreboard 2 + k) holds one group; the loop is unrolled
x3 so body k computes from buffer k, then refills it with group gi + 3G while the other two
buffers' loads are in flight. One BAR per group (SMEM slot k, 64 B).
"""
import sys

out = []
def E(s): out.append('    ' + s)

MB0, MB1, SP = 13, 6, 12
GI, YP, LDA, NXT, NG, G, GB, G8, STA, G3 = 1, 2, 4, 5, 7, 8, 9, 10, 11, 123
PH, PQ, PE = 14, 16, 18
XB = (20, 36)
NSX = 52
BUF = 56                       # buffer k row r: h0..h3, q0, q1, e0, e1 at 56 + 16 k + 8 r
ACC = 104                      # row r token t -> 104 + 2 r + t
SET = list(range(108, 123))
CTRL1 = 'CTRL_ALU(1)'
STRIDE = 1408

# ---------------------------------------------------------------- prologue
E('S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)')
E('S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)')
E('S_MOV_C0            R2, 0x160, CTRL_ALU(1)          ; w_va')
E('S_MOV_C0            R3, 0x164, CTRL_ALU(1)')
E('S_MOV_C0            R5, 0x178, CTRL_ALU(1)          ; M1')
E('S_MOV_C0            R7, 0x194, CTRL_ALU(1)          ; G1')
E(f'S_MOV_C0            R{G}, 0x198, CTRL_ALU(1)        ; G2')
E('S_MOV_C0            R9, 0x190, CTRL_ALU(1)          ; M2')
E(f'S_MOV_I             R{MB0}, F32_MAGIC_B0, CTRL_ALU(1)')
E(f'S_MOV_I             R{MB1}, F32_MAGIC_B1, CTRL_ALU(1)')
# segment 2 (CTAs >= G1): weights follow segment 1's M1 rows, output y2 with M2 rows
E('S_ISETP_U32_R       CMP_GE, P6, R1, R7, CTRL_WAIT_YLD(2, 13) ; segment 2? (wait ctaid)')
E('S_IMAD_WIDE_U32_I   R124, R5, 1408, R2, CTRL_ALU(1) ; w2 = w + 1408 M1')
E('S_IMAD_I            R10, R7, 0xffffffff, R1, CTRL_ALU(6) ; cta - G1')
E('S_SEL_R             R2, R124, R2, P6, CTRL_ALU(1)')
E('S_SEL_R             R3, R125, R3, P6, CTRL_ALU(1)')
E('S_SEL_R             R1, R10, R1, P6, CTRL_ALU(1)    ; gi = segment-local cta')
E('S_SEL_R             R5, R9, R5, P6, CTRL_ALU(1)     ; M of this segment')
E(f'S_SEL_R             R{G}, R{G}, R7, P6, CTRL_ALU(6) ; G of this segment')
E(f'S_SHF_R_U32_I       R{NG}, R5, 1, CTRL_ALU(6)       ; NG = M / 2')
E(f'S_IMAD_I            R{GB}, R{G}, 2816, RZ, CTRL_ALU(1) ; G groups of weights')
E(f'S_IMAD_I            R{G8}, R{G}, 8, RZ, CTRL_ALU(1)   ; G groups of y')
E(f'S_IMAD_I            R{G3}, R{G}, 3, RZ, CTRL_ALU(1)')
E('S_IMAD_WIDE_U32_I   R2, R1, 2816, R2, CTRL_ALU(6)   ; w + 2816 gi')
E('S_SHF_R_U32_I       R124, R0, 4, CTRL_WAIT(1, 1)    ; bk (wait tid)')
E('S_SHF_R_U32_I       R125, R0, 2, CTRL_ALU(1)')
E(f'S_LOP3_I            R{STA}, R0, 3, LOP3_AND, CTRL_ALU(1) ; c')
E('S_LOP3_I            R125, R125, 3, LOP3_AND, CTRL_ALU(4) ; p')
E(f'S_IMAD_I            R{SP}, R125, 2, RZ, CTRL_ALU(1)  ; shift = 2p')
E(f'S_IMAD_WIDE_U32_I   R{PH}, R124, 176, R2, CTRL_ALU(1) ; hdr = w + 176 bk')
E('S_IMAD_I            R4, R125, 32, RZ, CTRL_ALU(4)')
E(f'S_IMAD_I            R4, R{STA}, 8, R4, CTRL_ALU(4)')
E('S_IADD3_I           R4, R4, 48, RZ, CTRL_ALU(4)')
E(f'S_IMAD_WIDE_U32_I   R{PQ}, R4, 1, R{PH}, CTRL_ALU(1) ; qs + 32p + 8c')
E(f'S_IMAD_I            R4, R{STA}, 8, RZ, CTRL_ALU(4)')
E('S_IADD3_I           R4, R4, 16, RZ, CTRL_ALU(4)')
E(f'S_IMAD_WIDE_U32_I   R{PE}, R4, 1, R{PH}, CTRL_ALU(6) ; qh + 8c')


def loads(k, pred=''):
    for r in range(2):
        b = BUF + 16 * k + 8 * r
        c = f'CTRL_WR_RD_WAIT({2 + k}, 5, 0, 1)'
        E(f'S_LDG_E_128         R{b},   R{PH}, {r*STRIDE}, {c}{pred}')
        E(f'S_LDG_E_64          R{b+4}, R{PQ}, {r*STRIDE}, {c}{pred}')
        E(f'S_LDG_E_64          R{b+6}, R{PE}, {r*STRIDE}, {c}{pred}')


def advance():
    """pointers += G groups, once the loads above have read them (rd bar 5)"""
    E(f'S_IMAD_WIDE_U32_I   R{PH}, R{GB}, 1, R{PH}, CTRL_WAIT(32, 1) ; loads read the pointers (rd bar 5)')
    E(f'S_IMAD_WIDE_U32_I   R{PQ}, R{GB}, 1, R{PQ}, CTRL_ALU(1)')
    E(f'S_IMAD_WIDE_U32_I   R{PE}, R{GB}, 1, R{PE}, CTRL_ALU(6)')


# groups cta, cta + G, cta + 2G -> buffers 0, 1, 2 (cta < G <= NG, so group 0 always exists)
loads(0)
advance()
E(f'S_IADD3_R           R{NXT}, R{GI}, R{G}, RZ, CTRL_ALU(6)')
E(f'S_ISETP_U32_R       CMP_LT, P3, R{NXT}, R{NG}, CTRL_YLD(13)')
loads(1, ', PRED_P3')
advance()
E(f'S_IADD3_R           R{NXT}, R{NXT}, R{G}, RZ, CTRL_ALU(6)')
E(f'S_ISETP_U32_R       CMP_LT, P2, R{NXT}, R{NG}, CTRL_YLD(13)')
loads(2, ', PRED_P2')
advance()

# x: 16 values per token, kept for every group
E('S_IMAD_I            R124, R124, 1024, RZ, CTRL_ALU(4)')
E('S_IMAD_I            R124, R125, 256, R124, CTRL_ALU(4)')
E(f'S_IMAD_I            R124, R{STA}, 32, R124, CTRL_ALU(4)')
E('S_MOV_C0            R2, 0x168, CTRL_ALU(1)          ; x_va')
E('S_MOV_C0            R3, 0x16c, CTRL_ALU(6)')
E('S_IMAD_WIDE_U32_I   R4, R124, 1, R2, CTRL_ALU(6)    ; x + 4 (256 bk + 64 p + 8 c)')
for t in range(2):
    for sb in range(2):
        base = XB[t] + 8 * sb
        off = 8192 * t + 128 * sb
        E(f'S_LDG_E_128         R{base},   R4, {off},    CTRL_WR_RD_WAIT(1, 5, 0, 1)')
        E(f'S_LDG_E_128         R{base+4}, R4, {off+16}, CTRL_WR_RD_WAIT(1, 5, 0, 1)')
E('S_ISETP_U32_I       CMP_GE, P4, R125, 2, CTRL_ALU(1)')
E('S_LOP3_I            R124, R125, 1, LOP3_AND, CTRL_ALU(4)')
E('S_ISETP_U32_I       CMP_NE, P5, R124, 0, CTRL_ALU(1)')
# y address for threads 0..3 (v = t: row t >> 1, token t & 1): y + 4 (tok M + 2 gi + row)
E('S_MOV_C0            R2, 0x170, CTRL_ALU(1)          ; y_va')
E('S_MOV_C0            R3, 0x174, CTRL_ALU(1)')
E('S_MOV_C0            R124, 0x188, CTRL_ALU(1)        ; y2_va')
E('S_MOV_C0            R125, 0x18c, CTRL_ALU(6)')
E('S_SEL_R             R2, R124, R2, P6, CTRL_ALU(1)   ; segment 2 -> y2')
E('S_SEL_R             R3, R125, R3, P6, CTRL_ALU(6)')
E('S_LOP3_I            R124, R0, 1, LOP3_AND, CTRL_ALU(1)')
E('S_SHF_R_U32_I       R125, R0, 1, CTRL_ALU(4)')
E('S_LOP3_I            R125, R125, 1, LOP3_AND, CTRL_ALU(4)')
E(f'S_IMAD_I            R125, R{GI}, 2, R125, CTRL_ALU(4)')
E(f'S_IMAD_R            R124, R124, R{NG}, RZ, CTRL_ALU(4)')
E('S_IMAD_I            R125, R124, 2, R125, CTRL_ALU(4)')
E(f'S_IMAD_WIDE_U32_I   R{YP}, R125, 4, R2, CTRL_ALU(1)')
E(f'S_SHF_R_U32_I       R{STA}, R0, 3, CTRL_ALU(4)')
E(f'S_SHL_I             R{STA}, R{STA}, 2, CTRL_ALU(1)   ; smem 16 w + 4 v')
for i, bit in enumerate((16, 8)):
    E(f'S_LOP3_I            R124, R0, {bit}, LOP3_AND, CTRL_ALU(4)')
    E(f'S_ISETP_U32_I       CMP_NE, P{i}, R124, 0, CTRL_ALU(1)')
E('S_ISETP_U32_I       CMP_GE, P6, R0, 4, CTRL_YLD(13) ; threads >= 4 never store')

# ---- -sum(x) per 8-group
tA = list(range(104, 120))
E('S_NOP               CTRL_WAIT(2, 1)                 ; wait x (bar 1)')
for t in range(2):
    for sb in range(2):
        x = XB[t] + 8 * sb
        o = tA[4 * (sb + 2 * t):]
        E(f'S_FADD_R            R{o[0]}, R{x}, R{x+1}, CTRL_ALU(1)')
        E(f'S_FADD_R            R{o[1]}, R{x+2}, R{x+3}, CTRL_ALU(1)')
        E(f'S_FADD_R            R{o[2]}, R{x+4}, R{x+5}, CTRL_ALU(1)')
        E(f'S_FADD_R            R{o[3]}, R{x+6}, R{x+7}, CTRL_ALU(1)')
for t in range(2):
    for sb in range(2):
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
E(f'S_LOP3_I            R{LDA}, R0, 3, LOP3_AND, CTRL_WAIT(32, 4) ; x loads read R4 (rd bar 5)')
E(f'S_SHL_I             R{LDA}, R{LDA}, 2, CTRL_ALU(6)   ; smem 4 v (threads 0..3)')


# ---------------------------------------------------------------- compute
def row_ops(wb, r, S):
    """ops: (text, dsts, srcs, pred) for row r with weights at wb"""
    h0, h1, h2, h3, q0, q1, e0, e1 = range(wb, wb + 8)
    D = S[0:4]
    Er, T, W0, W1, WH = S[4:9]
    F = S[9:13]
    S0, S1 = S[13:15]
    o = []
    def op(t, d, s, pred=''): o.append((t, d, s, pred))
    P4, P5 = ', PRED_P4', ', PRED_P5'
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
    op(f'S_FMUL_R            R{h1}, R{S0}, R{F[0]}', [h1], [S0, F[0]])
    op(f'S_FMUL_R            R{h2}, R{S0}, R{F[1]}', [h2], [S0, F[1]])
    op(f'S_FMUL_R            R{h3}, R{S1}, R{F[2]}', [h3], [S1, F[2]])
    op(f'S_FMUL_R            R{h0}, R{S1}, R{F[3]}', [h0], [S1, F[3]])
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


# ---------------------------------------------------------------- persistent loop
V = list(range(ACC, ACC + 4))      # v = 2 r + t
snd, kep, rcv = SET[0:2], SET[2:4], SET[4:6]
for k in range(3):
    lbl = f'.q5p_b{k}'
    out.append(f'{lbl}:')
    E(f'S_ISETP_U32_R       CMP_GE, P2, R{GI}, R{NG}, CTRL_YLD(13) ; group gi past the end?')
    E('S_BRA               .q5p_end, PRED_P2, CTRL_ALU(5)')
    E(f'S_IADD3_R           R{NXT}, R{GI}, R{G3}, RZ, CTRL_ALU(6)')
    E(f'S_ISETP_U32_R       CMP_LT, P3, R{NXT}, R{NG}, CTRL_YLD(13) ; refill buffer {k} with gi + 3G?')
    E(f'S_NOP               CTRL_WAIT({1 << (2 + k)}, 1)                ; buffer {k} (bar {2 + k})')
    wb = BUF + 16 * k
    for o in schedule([row_ops(wb + 8 * r, r, SET) for r in range(2)]):
        E(f"{o['t']}, {CTRL1}{o['pred']}")
    loads(k, ', PRED_P3')
    # transposing butterfly over the 4 values: lane ends with v = (lane >> 3) & 3
    n = 2
    for d, P in ((16, 0), (8, 1)):
        for i in range(n):
            E(f'S_FSEL_R            R{snd[i]}, R{V[i]}, R{V[i+n]}, P{P}, CTRL_ALU(1)')
            E(f'S_FSEL_R            R{kep[i]}, R{V[i+n]}, R{V[i]}, P{P}, CTRL_ALU(1)')
        for i in range(n):
            E(f'S_SHFL_BFLY         R{rcv[i]}, R{snd[i]}, {d}, CTRL_WR(0, 1)')
        for i in range(n):
            c = 'CTRL_WAIT(1, 1)' if i == 0 else CTRL1
            E(f'S_FADD_R            R{V[i]}, R{kep[i]}, R{rcv[i]}, {c}')
        n >>= 1
    for d in (4, 2, 1):
        E(f'S_SHFL_BFLY         R{rcv[0]}, R{V[0]}, {d}, CTRL_WR(0, 1)')
        E(f'S_FADD_R            R{V[0]}, R{V[0]}, R{rcv[0]}, CTRL_WAIT(1, 1)')
    advance()
    E(f'S_STS               R{STA}, {64*k}, R{V[0]}, CTRL_RD(5, 1)')
    E('S_BAR_SYNC          CTRL_WAIT(32, 6)                ; STS data must land before the barrier (rd bar 5)')
    for w in range(4):
        E(f'S_LDS               R{SET[w]}, R{LDA}, {64*k + 16*w}, CTRL_WR(1, 1)')
    E(f'S_FADD_R            R{SET[0]}, R{SET[0]}, R{SET[1]}, CTRL_WAIT(2, 1) ; wait lds (bar 1)')
    E(f'S_FADD_R            R{SET[0]}, R{SET[0]}, R{SET[2]}, CTRL_ALU(1)')
    E(f'S_FADD_R            R{SET[0]}, R{SET[0]}, R{SET[3]}, CTRL_ALU(5)')
    E(f'S_STG_E             R{YP}, 0, R{SET[0]}, CTRL_RD(0, 1), PRED_NP6')
    E(f'S_IMAD_WIDE_U32_I   R{YP}, R{G8}, 1, R{YP}, CTRL_WAIT(1, 1) ; store read y addr + data (rd bar 0)')
    E(f'S_IADD3_R           R{GI}, R{GI}, R{G}, RZ, CTRL_ALU(6)')
E('S_BRA               .q5p_b0, PRED_PT, CTRL_ALU(5)')
out.append('.q5p_end:')
E('S_EXIT              PRED_PT, CTRL_WAIT(1, 5) ; SM120 frees registers at EXIT: wait for the store read')

hdr = """; ============================================================================
; 15c. k_gemv_q5k_b2_k2048p  (batch 2, K == 2048, row stride 1408, M % 2 == 0, flags == 0)
;    -- generated by gen_q5k3.py. Persistent and software-pipelined: each CTA walks 2-row groups
;    cta, cta + G, ... with triple-buffered weights (group gi + 3G loads while gi computes).
;    Two segments in one launch (qkv + z of attn_qkv_gate): CTAs < G1 do M1 rows into y, CTAs
;    >= G1 do the next M2 rows (weights contiguous) into y2. grid = G1 + G2.
;    c0 as k_gemv_q5k_b2 plus [0x188] y2_va, [0x190] M2, [0x194] G1, [0x198] G2; flags must be 0.
;    block = 128, regs = 128, shmem = 1024. Lane layout and float math as k_gemv_q5k_b2_k2048.
; ============================================================================
KERNEL k_gemv_q5k_b2_k2048p
"""
sys.stdout.write(hdr + '\n'.join(out) + '\n    FINISH\n\n')
