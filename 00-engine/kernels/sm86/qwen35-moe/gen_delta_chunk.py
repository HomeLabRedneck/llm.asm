"""Generate delta_chunk.inc: chunked (WY) gated-delta prefill for SM120 (C = 64, Dk = Dv = 128).

  k_dchunk_prep   grid (NC, Hv), block 256: gates, L = cumsum log2 g, A, P, and the
                  triangular solve (I+A)[W | U~] = [diag(beta 2^L) K | diag(beta) V].
                  W -> W_va [T][VW], U~ -> sv in place, P -> P_va [NC*Hv][64][64], L -> L_va.
  k_dchunk_state  grid (VW/16), block 128, 97792 B smem: per (head, 16 value columns), serial
                  over chunks: U = U~ - W S,  O = 2^L Q S / sqrt(128) + P U,
                  S = 2^Lc S + K^T (2^(Lc-L) U).  W/Q/K tiles are double-buffered with cp.async
                  (Q lands during the U product, K during O, the next W/U~/L during the S update).

The emitter tracks variable-latency results (scoreboards) and inserts the waits itself.
Fixed-latency gaps are left to sm120.py's fix_latency, which does not count LDGSTS' shared
address (operand D) as a read: compute that register well before the copy.
Debug knobs (env): DSKIP=u,oq,op,s,g,f,ld skips work for profiling (wrong results),
DCUT/SCUT end a kernel early, DPROBE=all writes probes to a buffer at c0[0x1c8].
usage: gen_delta_chunk.py OUT.inc
"""
import os, sys
CUT = int(os.environ.get("DCUT", "99"))
SCUT = int(os.environ.get("SCUT", "99"))
SKIP = set(os.environ.get("DSKIP", "").split(","))
MUTE = [False]
CURK = [""]

OUT = []


class Em:
    def __init__(self):
        self.pw = {}     # reg -> sb (pending async write)
        self.pr = {}     # reg -> sb (pending async read: stores / addresses)
        self.pp = set()  # predicates written by ISETP (only for BRA/FSEL yield)

    def raw(self, s):
        OUT.append(s)

    def label(self, name):
        if not MUTE[0]:
            OUT.append(f"{name}:")

    def _wait(self, regs_r, regs_w):
        sbs = set()
        for r in regs_r | regs_w:
            if r in self.pw:
                sbs.add(self.pw[r])
        for r in regs_w:
            if r in self.pr:
                sbs.add(self.pr[r])
        for s in sbs:
            self.pw = {r: b for r, b in self.pw.items() if b != s}
            self.pr = {r: b for r, b in self.pr.items() if b != s}
        return sum(1 << s for s in sbs)

    def wait_sb(self, *sbs):
        """Force a wait (attached to the next instruction)."""
        self._force = getattr(self, "_force", 0)
        for s in sbs:
            self._force |= 1 << s
            self.pw = {r: b for r, b in self.pw.items() if b != s}
            self.pr = {r: b for r, b in self.pr.items() if b != s}

    def drain(self):
        self.wait_sb(*({*self.pw.values(), *self.pr.values()}))

    def op(self, text, d=(), s=(), wr=7, rd=7, st=1, yld=False, pred=None):
        if MUTE[0]:
            return
        d = {x for x in d if x != 255}
        s = {x for x in s if x != 255}
        wt = self._wait(s, d) | getattr(self, "_force", 0)
        self._force = 0
        ctrl = f"SASS_CTRL({st}, {0 if yld else 1}, {wr}, {rd}, {wt})"
        line = f"    {text}{', ' if ' ' in text else ' '}{ctrl}"
        if pred is not None:
            line += f", {pred}"
        OUT.append(line)
        if wr != 7:
            for r in d:
                self.pw[r] = wr
        if rd != 7:
            for r in s:
                self.pr[r] = rd


E = Em()
R = lambda n: f"R{n}" if n < 128 else ("RZ" if n == 255 else str(n))
RZ = 255
q4 = lambda r: [r, r + 1, r + 2, r + 3]
w2 = lambda r: [r, r + 1]

# ---------------------------------------------------------------- instruction helpers
def s2r(d, sr, sb): E.op(f"S_S2R {R(d)}, {sr}", [d], wr=sb)
def movc(d, off): E.op(f"S_MOV_C0 {R(d)}, {off:#x}", [d])
def movc64(d, off): movc(d, off); movc(d + 1, off + 4)
def movi(d, imm, pred=None): E.op(f"S_MOV_I {R(d)}, {imm:#x}", [d], pred=pred)
def movr(d, a, pred=None): E.op(f"S_MOV_R {R(d)}, {R(a)}", [d], [a], pred=pred)
def iadd(d, a, b, c=RZ, pred=None): E.op(f"S_IADD3_R {R(d)}, {R(a)}, {R(b)}, {R(c)}", [d], [a, b, c], pred=pred)
def iaddi(d, a, imm, c=RZ, pred=None): E.op(f"S_IADD3_I {R(d)}, {R(a)}, {imm & 0xffffffff:#x}, {R(c)}", [d], [a, c], pred=pred)
def isub(d, a, b): E.op(f"S_ISUB_R {R(d)}, {R(a)}, {R(b)}", [d], [a, b])
def imad(d, a, b, c): E.op(f"S_IMAD_R {R(d)}, {R(a)}, {R(b)}, {R(c)}", [d], [a, b, c])
def imadi(d, a, imm, c): E.op(f"S_IMAD_I {R(d)}, {R(a)}, {imm:#x}, {R(c)}", [d], [a, c])
def wide(d, a, imm, c): E.op(f"S_IMAD_WIDE_U32_I {R(d)}, {R(a)}, {imm:#x}, {R(c)}", w2(d), [a] + w2(c))
def wider(d, a, b, c): E.op(f"S_IMAD_WIDE_U32_R {R(d)}, {R(a)}, {R(b)}, {R(c)}", w2(d), [a, b] + w2(c))
def shr(d, a, n): E.op(f"S_SHF_R_U32_I {R(d)}, {R(a)}, {n}", [d], [a])
def shl(d, a, n): E.op(f"S_SHL_I {R(d)}, {R(a)}, {n}", [d], [a])
def andi(d, a, imm): E.op(f"S_LOP3_I {R(d)}, {R(a)}, {imm:#x}, LOP3_AND", [d], [a])
def setp(cmp, p, a, imm, signed=False, pred=None, yld=True):   # SM120: predicate readers need YLD
    E.op(f"S_ISETP_{'S' if signed else 'U'}32_I {cmp}, P{p}, {R(a)}, {imm & 0xffffffff:#x}", [], [a],
         st=13 if yld else 1, yld=yld, pred=pred)
def setpr(cmp, p, a, b, signed=False, pred=None, yld=True):
    E.op(f"S_ISETP_{'S' if signed else 'U'}32_R {cmp}, P{p}, {R(a)}, {R(b)}", [], [a, b],
         st=13 if yld else 1, yld=yld, pred=pred)
def sel(d, a, b, p): E.op(f"S_SEL_R {R(d)}, {R(a)}, {R(b)}, PRED_P{p}", [d], [a, b])
def fsel(d, a, b, p): E.op(f"S_FSEL_R {R(d)}, {R(a)}, {R(b)}, PRED_P{p}", [d], [a, b])
def fadd(d, a, b, pred=None): E.op(f"S_FADD_R {R(d)}, {R(a)}, {R(b)}", [d], [a, b], pred=pred)
def fsub(d, a, b): E.op(f"S_FSUB_R {R(d)}, {R(a)}, {R(b)}", [d], [a, b])
def faddi(d, a, imm): E.op(f"S_FADD_I {R(d)}, {R(a)}, {imm}", [d], [a])
def fmul(d, a, b): E.op(f"S_FMUL_R {R(d)}, {R(a)}, {R(b)}", [d], [a, b])
def fmuli(d, a, imm): E.op(f"S_FMUL_I {R(d)}, {R(a)}, {imm}", [d], [a])
def ffma(d, a, b, c): E.op(f"S_FFMA_R {R(d)}, {R(a)}, {R(b)}, {R(c)}", [d], [a, b, c])
def ffman(d, a, b, c): E.op(f"S_FFMA_NEGA_R {R(d)}, {R(a)}, {R(b)}, {R(c)}", [d], [a, b, c])
def ffmai(d, a, imm, c): E.op(f"S_FFMA_I {R(d)}, {R(a)}, {imm}, {R(c)}", [d], [a, c])
def fmax(d, a, b): E.op(f"S_FMAX_R {R(d)}, {R(a)}, {R(b)}", [d], [a, b])
def fmaxabs(d, a, b): E.op(f"S_FMAX_ABS_R {R(d)}, {R(a)}, {R(b)}", [d], [a, b])
def mufu(fn, d, a, sb): E.op(f"S_MUFU MUFU_{fn}, {R(d)}, {R(a)}", [d], [a], wr=sb)
def lds(d, a, imm, sb, pred=None): E.op(f"S_LDS {R(d)}, {R(a)}, {imm:#x}", [d], [a], wr=sb, pred=pred)
def lds4(d, a, imm, sb, pred=None, rd=7): E.op(f"S_LDS_128 {R(d)}, {R(a)}, {imm:#x}", q4(d), [a], wr=sb, rd=rd, pred=pred)
def sts(a, imm, v, pred=None): E.op(f"S_STS {R(a)}, {imm:#x}, {R(v)}", [], [a, v], rd=4, pred=pred)
def sts4(a, imm, v, pred=None): E.op(f"S_STS_128 {R(a)}, {imm:#x}, {R(v)}", [], [a] + q4(v), rd=4, pred=pred)
def ldg(d, a, imm, sb, pred=None): E.op(f"S_LDG_E {R(d)}, {R(a)}, {imm:#x}", [d], w2(a), wr=sb, rd=4, pred=pred)
def ldg4(d, a, imm, sb, pred=None): E.op(f"S_LDG_E_128 {R(d)}, {R(a)}, {imm:#x}", q4(d), w2(a), wr=sb, rd=4, pred=pred)
def stg(a, imm, v, pred=None): E.op(f"S_STG_E {R(a)}, {imm:#x}, {R(v)}", [], w2(a) + [v], rd=4, pred=pred)
def stg4(a, imm, v, pred=None): E.op(f"S_STG_E_128 {R(a)}, {imm:#x}, {R(v)}", [], w2(a) + q4(v), rd=4, pred=pred)
def bar():
    E.drain()
    E.op("S_BAR_SYNC", st=6)
def bra(lbl, pred="PRED_PT"):
    E.op(f"S_BRA {lbl}, {pred}", st=5)
def zero4(r):
    for i in range(4):
        movr(r + i, RZ)


def kernel_begin(name):
    E.__init__()
    OUT.append(f"KERNEL {name}")


def probe(n):
    if os.environ.get("DPROBE") == "all":     # dbg buffer at c0[0x1c8]: dbg[n] = n by every thread
        movc64(40, 0x1c8); movi(43, n)
        stg(40, 4 * n, 43)


def dbgv(slot, reg):
    if os.environ.get("DPROBE") == "all":   # dbg[256*slot + tid] = reg
        movc64(40, 0x1c8); imadi(42, 0, 4, RZ); iaddi(42, 42, 1024 * slot); wide(40, 42, 1, 40)
        stg(40, 0, reg)


def kernel_end():
    E.drain()
    E.op("S_NOP", st=1)
    OUT.append("    FINISH")
    OUT.append("")


def batch_load_rows(rows_per_thr, row_step, base_rows, rowbase, stride_bytes_reg, nvalid, row0,
                    data0, sb, addr0, fn_valid_pred=1):
    """Per i: row = row0 + row_step*i ; data[i] = LDG.128 [rowbase + i*row_step*stride] if row < nvalid.
    rowbase: 64-bit address of row row0. stride_bytes_reg: row_step*rowstride*4 (bytes)."""
    if "ld" in SKIP and CURK[0] == "state":
        return
    for i in range(rows_per_thr):
        zero4(data0 + 4 * i)
    for i in range(rows_per_thr):
        wide(addr0 + 2 * i, stride_bytes_reg, i, rowbase)
    for i in range(rows_per_thr):
        iaddi(base_rows, nvalid, -row_step * i)
        setpr("CMP_LT", fn_valid_pred, row0, base_rows, signed=True)
        ldg4(data0 + 4 * i, addr0 + 2 * i, 0, sb, pred=f"PRED_P{fn_valid_pred}")


# ======================================================================== k_dchunk_prep
KS, QS, AS = 0, 33792, 67584
BS, LS, LGS, BES = 83968, 84224, 84480, 84736
PREP_SHMEM = 84992
INV_SQRT128 = "F32_INV_SQRT128"
LGMIN, LGMIN_BITS = -24.0, 0xc1c00000     # per-token log2 gate floor (see phase 0)


def gen_prep():
    kernel_begin("k_dchunk_prep")
    s2r(0, "SR_TID_X", 0)
    s2r(1, "SR_CTAID_X", 0)
    s2r(2, "SR_CTAID_Y", 0)
    movc(3, 0x1b0)   # Hk
    movc(4, 0x1b4)   # Hv
    movc(5, 0x1b8)   # v_stride
    movc(6, 0x1bc)   # T
    movc(7, 0x1c0)   # keywidth
    movc(8, 0x1c4)   # VW
    iaddi(9, 3, -1)
    E.op("S_LOP3_R R9, R9, R2, LOP3_AND", [9], [9, 2])        # kh = h & (Hk-1)
    shl(10, 1, 6)                                             # r0
    isub(11, 6, 10)                                           # nvalid = T - r0
    imad(13, 1, 4, 2)                                         # cidx = chunk*Hv + h  (R13 kept)
    # ---- phase 0: gates (threads < 64)
    iadd(12, 10, 0)                                           # r = r0 + tid
    setp("CMP_LT", 0, 0, 64)
    setpr("CMP_LT", 0, 12, 6, pred="PRED_P0")                 # P0 = tid < 64 && r < T
    imad(14, 12, 4, 2)                                        # idx = r*Hv + h
    movc64(16, 0x178); movc64(18, 0x180); movc64(20, 0x188); movc64(22, 0x190)
    wide(16, 14, 4, 16); wide(18, 14, 4, 18); wide(20, 2, 4, 20); wide(22, 2, 4, 22)
    for r in (24, 25):
        movr(r, RZ)
    ldg(24, 16, 0, 1, pred="PRED_P0")     # alpha
    ldg(25, 18, 0, 1, pred="PRED_P0")     # beta raw
    ldg(26, 20, 0, 1)                     # A
    ldg(27, 22, 0, 1)                     # dt_bias
    fadd(24, 24, 27)                      # x
    fmuli(25, 25, "F32_NEG_LOG2E")
    fmaxabs(28, RZ, 24)
    mufu("EX2", 25, 25, 2)
    fmuli(28, 28, "F32_NEG_LOG2E")
    mufu("EX2", 28, 28, 3)                # u
    faddi(25, 25, "F32_ONE")
    faddi(29, 28, "F32_ONE")              # 1+u
    mufu("RCP", 25, 25, 2)                # beta_sig
    faddi(30, 29, "0xbf800000")
    mufu("RCP", 31, 29, 3)
    fsub(30, 28, 30)                      # lo
    mufu("LG2", 28, 29, 1)                # log2(1+u)
    fmul(30, 30, 31)
    fmax(24, 24, RZ)
    ffmai(28, 28, "F32_LN2", 30)
    fadd(24, 24, 28)                      # softplus
    fmul(24, 24, 26)
    fmuli(24, 24, "F32_LOG2E")            # log2 g
    # Clamp log2 g at LGMIN: the chunk forms every decay as 2^(L_t - L_j) from the in-chunk
    # cumsum L, so one near-zero gate (log2 g ~ -1e3) would leave L large and every later
    # difference short of fp32 digits.  A gate below 2^-24 keeps < 6e-8 of the old state.
    movi(29, LGMIN_BITS)
    fmax(24, 24, 29)
    fsel(25, 25, RZ, 0)
    fsel(24, 24, RZ, 0)
    shl(31, 0, 2)
    setp("CMP_LT", 1, 0, 64)              # P1 = tid < 64 (kept through phase 2)
    sts(31, BS, 25, pred="PRED_P1")
    sts(31, LGS, 24, pred="PRED_P1")
    if os.environ.get("DDBG"):
        movc64(40, 0x198); shl(42, 0, 3); wide(40, 42, 1, 40)
        stg(40, 0, 24); stg(40, 4, 25)
    if CUT <= 1: return kernel_end()
    probe(1)
    # ---- phase 1: K, Q rows -> smem [64][132]
    shr(12, 0, 5)                         # row_a
    andi(14, 0, 31)                       # c4
    iadd(15, 10, 12)
    shl(16, 9, 7)
    imadi(16, 14, 4, 16)                  # kh*128 + c4*4
    imad(15, 15, 7, 16)                   # elem offset
    movc64(18, 0x168); movc64(20, 0x160)
    wide(18, 15, 4, 18); wide(20, 15, 4, 20)
    shl(17, 7, 5)                         # 8 rows in bytes
    batch_load_rows(8, 8, 22, 18, 17, 11, 12, 32, 1, 96)
    batch_load_rows(8, 8, 22, 20, 17, 11, 12, 64, 2, 112, fn_valid_pred=2)
    imadi(23, 12, 528, RZ)
    imadi(23, 14, 16, 23)
    for i in range(8):
        sts4(23, KS + i * 8 * 528, 32 + 4 * i)
    for i in range(8):
        sts4(23, QS + i * 8 * 528, 64 + 4 * i)
    bar()
    if CUT <= 2: return kernel_end()
    probe(2)
    # ---- phase 2: L = cumsum, BE = beta 2^L   (all threads compute, tid < 64 store)
    movr(23, RZ)
    setp("CMP_LT", 1, 0, 64)              # P1 = tid < 64 (batch loads reused P1)
    for m in range(16):
        lds4(32 + 4 * m, 23, LGS + 16 * m, 1)
    probe(21)
    dbgv(4, 32)
    movr(24, RZ); movr(25, RZ)
    for i in range(64):
        setp("CMP_GE", 2, 0, i)
        fadd(24 + (i & 1), 24 + (i & 1), 32 + i, pred="PRED_P2")
    fadd(24, 24, 25)                      # L_t
    probe(22)
    dbgv(1, 24); dbgv(2, 32); dbgv(3, 33)
    lds(26, 31, BS, 1)
    mufu("EX2", 27, 24, 2)
    fmul(26, 26, 27)
    probe(231)
    sts(31, LS, 24, pred="PRED_P1")
    probe(232)
    sts(31, BES, 26, pred="PRED_P1")
    probe(23)
    movc64(28, 0x1a8)
    imadi(30, 13, 64, 0)
    wide(28, 30, 4, 28)
    stg(28, 0, 24, pred="PRED_P1")
    probe(24)
    if os.environ.get("DDBG2"):
        movc64(40, 0x198); shl(42, 0, 4); wide(40, 42, 1, 40)
        stg(40, 0, 24); stg(40, 4, 32); stg(40, 8, 33); stg(40, 12, 26)
    bar()
    if CUT <= 3: return kernel_end()
    probe(3)
    # ---- phase 3: G = K K^T, QK = Q K^T on 4x4 blocks, then A (smem) and P (global)
    shr(12, 0, 4)                         # bi
    andi(14, 0, 15)                       # bj
    imadi(15, 12, 2112, RZ)               # &K[4bi]
    imadi(16, 14, 2112, RZ)               # &K[4bj]
    iaddi(17, 15, QS)                     # &Q[4bi]
    for r in range(32, 64):
        movr(r, RZ)
    BANK = (64, 112)

    def g_loads(b, koff):
        base = BANK[b]
        for a in range(4):
            lds4(base + 4 * a, 15, KS + a * 528 + koff, 1 + b, rd=3)
        for a in range(4):
            lds4(base + 16 + 4 * a, 16, KS + a * 528 + koff, 1 + b, rd=3)
        for a in range(4):
            lds4(base + 32 + 4 * a, 17, a * 528 + koff, 1 + b, rd=3)

    def g_comp(b):
        base = BANK[b]
        for kk in range(4):
            for a in range(4):
                for bb in range(4):
                    ffma(32 + 4 * a + bb, base + 4 * a + kk, base + 16 + 4 * bb + kk, 32 + 4 * a + bb)
                    ffma(48 + 4 * a + bb, base + 32 + 4 * a + kk, base + 16 + 4 * bb + kk, 48 + 4 * a + bb)

    MUTE[0] = "g" in SKIP
    movr(18, RZ)                          # k counter
    g_loads(0, 0)
    E.label(".dcp_g_lp")
    g_loads(1, 16)
    g_comp(0)
    E.wait_sb(3)
    iaddi(15, 15, 32); iaddi(16, 16, 32); iaddi(17, 17, 32)
    g_loads(0, 0)
    g_comp(1)
    iaddi(18, 18, 1)
    setp("CMP_LT", 2, 18, 16, yld=True)
    bra(".dcp_g_lp", "PRED_P2")
    MUTE[0] = False
    E.drain()
    shl(19, 12, 4)
    shl(20, 14, 4)
    lds4(64, 19, BS, 1)                   # beta_t[4]
    lds4(68, 19, LS, 1)                   # L_t[4]
    lds4(72, 20, LS, 1)                   # L_j[4]
    isub(21, 12, 14)
    shl(21, 21, 2)                        # d4 = 4 (bi - bj)
    for a in range(4):
        for b in range(4):
            fsub(80 + 4 * a + b, 68 + a, 72 + b)
    for a in range(4):
        for b in range(4):
            mufu("EX2", 80 + 4 * a + b, 80 + 4 * a + b, 2)
    for a in range(4):
        for b in range(4):
            i = 4 * a + b
            fmul(32 + i, 32 + i, 80 + i)
            fmul(32 + i, 32 + i, 64 + a)
            fmul(48 + i, 48 + i, 80 + i)
            fmuli(48 + i, 48 + i, INV_SQRT128)
            setp("CMP_GT", 3, 21, b - a, signed=True, yld=True)
            fsel(32 + i, 32 + i, RZ, 3)
            setp("CMP_GT", 3, 21, b - a - 1, signed=True, yld=True)
            fsel(48 + i, 48 + i, RZ, 3)
    imadi(22, 12, 1024, RZ)
    iadd(22, 22, 20)
    for a in range(4):
        sts4(22, AS + a * 256, 32 + 4 * a)
    movc64(24, 0x1a0)
    imadi(26, 13, 4096, RZ)
    imadi(26, 12, 256, 26)
    imadi(26, 14, 4, 26)
    wide(24, 26, 4, 24)
    for a in range(4):
        stg4(24, a * 256, 48 + 4 * a)
    bar()
    if CUT <= 35: return kernel_end()
    probe(35)
    # ---- phase 3b: V rows -> QS region
    shr(12, 0, 5)
    andi(14, 0, 31)
    iadd(15, 10, 12)
    shl(16, 2, 7)
    imadi(16, 14, 4, 16)                  # h*128 + c4*4
    imad(15, 15, 5, 16)
    movc64(18, 0x170)
    wide(18, 15, 4, 18)
    shl(17, 5, 5)
    batch_load_rows(8, 8, 22, 18, 17, 11, 12, 32, 1, 96)
    imadi(23, 12, 528, RZ)
    imadi(23, 14, 16, 23)
    for i in range(8):
        sts4(23, QS + i * 8 * 528, 32 + 4 * i)
    bar()
    if CUT <= 4: return kernel_end()
    probe(4)
    # ---- phase 4: forward substitution, thread = column (0..127 K side, 128..255 V side)
    shl(12, 0, 2)
    setp("CMP_GE", 4, 0, 128)
    iaddi(12, 12, QS - 512, pred="PRED_P4")   # &X[0][c]
    movi(13, BES)
    movi(14, BS)
    sel(13, 14, 13, 4)                        # scale base: V side beta, K side beta 2^L
    movr(14, RZ)
    for t in range(64):
        lds(32 + t, 12, t * 528, 1)
    for m in range(16):
        lds4(96 + 4 * m, 13, 16 * m, 2)
    for t in range(64):
        fmul(32 + t, 32 + t, 96 + t)
    stream = [(t, g) for t in range(1, 64) for g in range((t + 15) // 16)]
    ABANK = (96, 112)

    def a_load(n):
        t, g = stream[n]
        b = n & 1
        for m in range(4):
            lds4(ABANK[b] + 4 * m, 14, AS + t * 256 + 64 * g + 16 * m, 1 + b)

    MUTE[0] = "f" in SKIP
    a_load(0)
    a_load(1)
    used = set()
    for n, (t, g) in enumerate(stream):
        b = n & 1
        if g == 0:
            used = set()
        for j in range(16 * g, min(16 * g + 16, t)):
            m = j & 3
            acc = 128 + m
            if m == 0 and 0 not in used:
                ffman(acc, ABANK[b] + (j - 16 * g), 32 + j, 32 + t)
            elif m not in used:
                ffman(acc, ABANK[b] + (j - 16 * g), 32 + j, RZ)
            else:
                ffman(acc, ABANK[b] + (j - 16 * g), 32 + j, acc)
            used.add(m)
        if n + 2 < len(stream):
            a_load(n + 2)
        if 16 * g + 16 >= t:      # row done
            accs = sorted(used)
            fadd(32 + t, 128 + accs[0], 128 + accs[1]) if len(accs) > 1 else movr(32 + t, 128 + accs[0])
            for m in accs[2:]:
                fadd(32 + t, 32 + t, 128 + m)
    MUTE[0] = False
    for t in range(64):
        sts(12, t * 528, 32 + t)
    bar()
    if CUT <= 5: return kernel_end()
    probe(5)
    # ---- phase 5: W rows <- KS, U~ rows -> sv (QS)
    shr(12, 0, 5)
    andi(14, 0, 31)
    imadi(23, 12, 528, RZ)
    imadi(23, 14, 16, 23)
    for i in range(8):
        lds4(32 + 4 * i, 23, KS + i * 8 * 528, 1)
        lds4(64 + 4 * i, 23, QS + i * 8 * 528, 2)
    iadd(15, 10, 12)
    shl(16, 2, 7)
    imadi(16, 14, 4, 16)                  # h*128 + c4*4
    imad(24, 15, 8, 16)                   # W elem offset (row stride VW)
    imad(25, 15, 5, 16)                   # sv elem offset
    movc64(18, 0x198); movc64(20, 0x170)
    wide(18, 24, 4, 18); wide(20, 25, 4, 20)
    shl(17, 8, 5); shl(22, 5, 5)
    for i in range(8):
        wide(96 + 2 * i, 17, i, 18)
        wide(112 + 2 * i, 22, i, 20)
    for i in range(8):
        iaddi(26, 11, -8 * i)
        setpr("CMP_LT", 2, 12, 26, signed=True)
        stg4(96 + 2 * i, 0, 32 + 4 * i, pred="PRED_P2")
        stg4(112 + 2 * i, 0, 64 + 4 * i, pred="PRED_P2")
    probe(99)
    kernel_end()


# ======================================================================== k_dchunk_state
SS, MS0, MS1, PS, US, LSM = 0, 8192, 41984, 75776, 93184, 97280
UF = PS                 # U*F reuses the P tile once O is done
STATE_SHMEM = 97792     # + pad: the pipelined LDS prefetch reads one block past the last k step


def ldgsts(s, soff, a, pred=None):
    if "ld" in SKIP:
        return
    E.op(f"S_LDGSTS_128 {R(s)}, {soff:#x}, {R(a)}, 0", [], [s] + w2(a), rd=4, pred=pred)


def commit():
    E.raw("    S_LDGDEPBAR")


def depbar0():
    E.raw("    S_DEPBAR_LE 0, CTRL_ALU(4)")


def gen_state():
    """128 threads, 16 v-columns per CTA.  matmul rows t = tid>>1, cols cg = (tid&1)*8;
    S update block S[kq..+3][cq..+3].  W/Q/K tiles double-buffered with cp.async (LDGSTS):
    Q streams in during U = U~ - W S, K during O, next chunk's W during the S update."""
    kernel_begin("k_dchunk_state")
    CURK[0] = "state"
    s2r(0, "SR_TID_X", 0)
    s2r(1, "SR_CTAID_X", 0)
    movc(4, 0x1a4)    # Hv
    movc(5, 0x1a8)    # v_stride
    movc(6, 0x1ac)    # T
    movc(7, 0x1b0)    # keywidth
    movc(8, 0x1b4)    # VW
    movc(9, 0x1b8)    # NC
    movc(3, 0x1a0)    # Hk
    shr(2, 1, 3)                          # h
    andi(10, 1, 7)
    shl(10, 10, 4)                        # c0 (column within head)
    iaddi(3, 3, -1)
    E.op("S_LOP3_R R3, R3, R2, LOP3_AND", [3], [3, 2])        # kh
    # ---- zero both tile buffers (rows a short last chunk never loads must stay finite)
    zero4(32)
    imadi(40, 0, 16, RZ)
    iaddi(40, 40, MS0)
    for i in range(2 * 33792 // 2048):
        sts4(40, i * 2048, 32)
    iaddi(41, 40, US - MS0)
    for i in range(2):
        sts4(41, i * 2048, 32)            # U~ pad rows too
    # ---- S tile in: thread col = tid>>3, kseg = (tid&7)*16
    shr(11, 0, 3)
    andi(12, 0, 7)
    shl(12, 12, 4)
    shl(13, 2, 7)
    iadd(13, 13, 10)
    iadd(13, 13, 11)                      # h*128 + c0 + col
    imadi(13, 13, 128, 12)                # *128 + kseg
    movc64(14, 0x190)
    wide(14, 13, 4, 14)                   # &state  (R14:15 kept)
    for i in range(4):
        ldg4(32 + 4 * i, 14, 16 * i, 1)
    imadi(16, 12, 64, RZ)
    imadi(16, 11, 4, 16)                  # &SS[kseg][col]  (R16 kept)
    for i in range(16):
        sts(16, i * 64, 32 + i)
    # persistent per-thread values
    shr(17, 0, 2)                         # t (matmul rows t, t+32)
    andi(18, 0, 3)
    shl(18, 18, 2)                        # cg (4 columns)
    imadi(19, 17, 528, RZ)                # t*528 (+ buffer base)
    imadi(20, 17, 272, RZ)
    iaddi(20, 20, PS)                     # &P[t][0]
    shl(21, 18, 2)                        # cg byte offset
    shr(22, 0, 2)
    shl(22, 22, 2)                        # kq
    andi(23, 0, 3)
    shl(23, 23, 2)                        # cq
    imadi(24, 22, 64, RZ)
    imadi(24, 23, 4, 24)                  # &SS[kq][cq]
    shl(25, 22, 2)                        # kq*4 (+ buffer base)
    imadi(26, 23, 4, RZ)
    iaddi(26, 26, UF)                     # &UF[0][cq]
    shr(27, 0, 5)                         # row_a (tile loads, 0..3)
    andi(28, 0, 31)                       # c4
    movr(29, RZ)                          # chunk n
    movr(30, RZ)                          # r0
    movi(181, MS0)                        # X: tile buffer holding W (then K)
    movi(182, MS1)                        # Y: tile buffer for Q (then next W)
    movc64(176, 0x180)                    # P chunk ptr  (advances Hv*16 KB per chunk)
    movc64(178, 0x188)                    # L chunk ptr  (advances Hv*256 B per chunk)
    imadi(154, 2, 16384, RZ)
    wide(176, 154, 1, 176)
    shl(154, 2, 8)
    wide(178, 154, 1, 178)
    isub(31, 6, 30)                       # nvalid
    bar()                                 # zero fill before any async tile write

    def issue_rows(buf, argoff, headreg, stridereg, r0reg, nvreg):
        """async: tile rows r0+row_a+4i (< nvalid) of a [T][stride] matrix, head cols -> buf."""
        iadd(154, r0reg, 27)
        shl(155, headreg, 7)
        imadi(155, 28, 4, 155)            # head*128 + c4*4
        imad(156, 154, stridereg, 155)
        movc64(158, argoff)
        wide(158, 156, 4, 158)
        shl(157, stridereg, 4)            # 4 rows in bytes
        imadi(161, 27, 528, buf)
        imadi(161, 28, 16, 161)
        for i in range(16):
            wide(32 + 2 * i, 157, i, 158)
        for i in range(16):
            iaddi(154, nvreg, -4 * i)
            setpr("CMP_LT", 1, 27, 154, signed=True)
            ldgsts(161, i * 4 * 528, 32 + 2 * i, pred="PRED_P1")

    def prefetch_small(r0reg, nvreg):
        """async: U~ tile [64][16] -> US (rows (tid>>2)+32i, cols (tid&3)*4), L chunk -> LSM.
        (LDGSTS, not LDG: a register prefetch would share a scoreboard with the LDS waits.)"""
        shr(162, 0, 2)                    # row 0..31
        andi(163, 0, 3)
        shl(163, 163, 2)                  # col 0,4,8,12
        imadi(167, 162, 64, RZ)
        imadi(167, 163, 4, 167)
        iaddi(167, 167, US)               # smem dst (early: LDGSTS' D operand escapes fix_latency)
        shl(160, 0, 4)
        iaddi(169, 160, LSM)
        iadd(156, r0reg, 162)
        shl(157, 2, 7)
        iadd(157, 157, 10)
        iadd(157, 157, 163)               # h*128 + c0 + col
        imad(157, 156, 5, 157)
        movc64(158, 0x170)
        wide(158, 157, 4, 158)
        shl(157, 5, 7)                    # 32 rows in bytes
        wide(184, 157, 1, 158)
        wide(186, 160, 1, 178)
        setpr("CMP_LT", 6, 162, nvreg, signed=True)
        ldgsts(167, 0, 158, pred="PRED_P6")
        iaddi(154, nvreg, -32)
        setpr("CMP_LT", 6, 162, 154, signed=True)
        ldgsts(167, 32 * 64, 184, pred="PRED_P6")
        setp("CMP_LT", 3, 0, 16)
        setp("CMP_GT", 3, nvreg, 0, signed=True, pred="PRED_P3")   # tid < 16 and chunk exists
        ldgsts(169, 0, 186, pred="PRED_P3")

    issue_rows(181, 0x178, 2, 8, 30, 31)  # W chunk 0 -> X
    prefetch_small(30, 31)
    commit()

    # generic pipelined product, 2x4 register tile:
    #   acc[4r+c] (+/-)= sum_k A[t+32r][k] * B[k][cg+c]   (r = 0,1; c = 0..3)
    def mm_rowB(aaddr, aoff, baddr, boff, nk, neg, tag, bstride=64, astride=528):
        BK = (64, 88)

        def loads(b, ko):
            base = BK[b]
            lds4(base, aaddr, aoff + 4 * ko, 1 + b, rd=3)
            lds4(base + 4, aaddr, aoff + 32 * astride + 4 * ko, 1 + b, rd=3)
            for i in range(4):
                lds4(base + 8 + 4 * i, baddr, boff + (ko + i) * bstride, 1 + b, rd=3)

        def comp(b):
            base = BK[b]
            for i in range(4):
                for r in range(2):
                    for c in range(4):
                        (ffman if neg else ffma)(136 + 4 * r + c, base + 4 * r + i, base + 8 + 4 * i + c,
                                                 136 + 4 * r + c)

        if tag in SKIP:
            return
        movr(164, aaddr); movr(165, baddr)
        a_, b_ = 164, 165
        aaddr, baddr = a_, b_
        movr(166, RZ)
        loads(0, 0)
        E.label(f".dcs_{tag}")
        loads(1, 4)
        comp(0)
        E.wait_sb(3)
        iaddi(a_, a_, 32)
        iaddi(b_, b_, 8 * bstride)
        loads(0, 0)
        comp(1)
        iaddi(166, 166, 1)
        setp("CMP_LT", 4, 166, nk // 8, yld=True)
        bra(f".dcs_{tag}", "PRED_P4")
        E.drain()

    E.label(".dcs_lp")
    depbar0()
    bar()                                 # W (X), U~ (US), L (LSM) of this chunk are in
    setpr("CMP_LT", 2, 17, 31, signed=True)   # P2: row t valid (kept through step 4)
    iaddi(154, 31, -32)
    setpr("CMP_LT", 5, 17, 154, signed=True)  # P5: row t+32 valid (kept through step 4)
    imadi(162, 17, 64, 21)                # &U[t][cg]
    shl(160, 17, 2)
    movr(195, RZ)
    lds4(136, 162, US, 1); lds4(140, 162, US + 2048, 1)
    lds(192, 160, LSM, 1)
    lds(194, 160, LSM + 128, 1)
    lds(193, 195, LSM + 252, 1)
    fsub(147, 193, 192)
    fsub(149, 193, 194)
    mufu("EX2", 146, 192, 0)
    mufu("EX2", 148, 194, 0)
    mufu("EX2", 147, 147, 0)
    mufu("EX2", 149, 149, 0)
    mufu("EX2", 180, 193, 0)              # gamma = 2^L63
    E.wait_sb(0)                          # before the next cp.async group joins SB0
    fmuli(146, 146, INV_SQRT128)          # E = 2^L / sqrt(128)  (rows t, t+32: 146, 148)
    fmuli(148, 148, INV_SQRT128)
    fsel(147, 147, RZ, 2)                 # F = 2^(L63-L), 0 on pad rows (UF pad rows = 0): 147, 149
    fsel(149, 149, RZ, 5)
    # ---- async: Q chunk -> Y, P chunk -> PS
    issue_rows(182, 0x160, 3, 7, 30, 31)
    shr(163, 0, 4)
    andi(162, 0, 15)
    imadi(165, 163, 256, RZ)
    imadi(165, 162, 16, 165)
    wide(158, 165, 1, 176)
    imadi(168, 163, 272, RZ)
    iaddi(168, 168, PS)
    imadi(168, 162, 16, 168)
    movi(157, 2048)
    for i in range(8):
        wide(64 + 2 * i, 157, i, 158)
    for i in range(8):
        ldgsts(168, i * 8 * 272, 64 + 2 * i)
    commit()
    # ---- step 2: U = U~ - W S
    iadd(150, 19, 181)
    mm_rowB(150, 0, 21, SS, 128, True, "u")
    imadi(162, 17, 64, 21)                # &U[t][cg] offset
    sts4(162, US, 136); sts4(162, US + 2048, 140)
    depbar0()
    bar()                                 # Q, P in; W (X) free
    # ---- async: K chunk -> X
    issue_rows(181, 0x168, 3, 7, 30, 31)
    commit()
    # ---- step 4: O = E_t Q S + P U
    for c in range(8):
        movr(136 + c, RZ)
    iadd(150, 19, 182)
    mm_rowB(150, 0, 21, SS, 128, False, "oq")
    for c in range(4):
        fmul(136 + c, 136 + c, 146)
        fmul(140 + c, 140 + c, 148)
    mm_rowB(20, 0, 21, US, 64, False, "op", astride=272)
    iadd(156, 30, 17)
    shl(157, 2, 7)
    iadd(157, 157, 10)
    iadd(157, 157, 18)
    imad(160, 156, 8, 157)
    movc64(158, 0x198)
    wide(158, 160, 4, 158)
    shl(157, 8, 7)                        # 32 rows of out in bytes
    wide(160, 157, 1, 158)
    stg4(158, 0, 136, pred="PRED_P2")
    stg4(160, 0, 140, pred="PRED_P5")
    depbar0()
    bar()                                 # K in; Q (Y) and PS free
    # UF = diag(F) U into the (now dead) P region
    imadi(162, 17, 64, 21)
    lds4(168, 162, US, 1); lds4(172, 162, US + 2048, 1)
    for c in range(4):
        fmul(168 + c, 168 + c, 147)
        fmul(172 + c, 172 + c, 149)
    sts4(162, UF, 168); sts4(162, UF + 2048, 172)
    # ---- async: next chunk's W -> Y, U~/L -> regs
    imadi(154, 4, 16384, RZ)
    wide(176, 154, 1, 176)
    shl(154, 4, 8)
    wide(178, 154, 1, 178)
    iaddi(152, 30, 64)                    # next r0
    iaddi(153, 31, -64)                   # next nvalid
    issue_rows(182, 0x178, 2, 8, 152, 153)
    bar()                                 # UF visible; US reads done before U~ lands there
    prefetch_small(152, 153)
    commit()
    # ---- step 6: S = gamma S + K^T UF   (thread block S[kq..+3][cq..+3])
    for a in range(4):
        lds4(32 + 4 * a, 24, SS + a * 64, 1)
    for i in range(16):
        fmul(136 + i, 32 + i, 180)
    BK = (64, 96)
    iadd(164, 25, 181); movr(165, 26); movr(166, RZ)

    def s_loads(b, to):
        for u in range(4):
            lds4(BK[b] + 8 * u, 164, (to + u) * 528, 1 + b, rd=3)
            lds4(BK[b] + 8 * u + 4, 165, (to + u) * 64, 1 + b, rd=3)

    def s_comp(b):
        for u in range(4):
            for a in range(4):
                for c in range(4):
                    ffma(136 + 4 * a + c, BK[b] + 8 * u + a, BK[b] + 8 * u + 4 + c, 136 + 4 * a + c)

    MUTE[0] = "s" in SKIP
    s_loads(0, 0)
    E.label(".dcs_s")
    s_loads(1, 4)
    s_comp(0)
    E.wait_sb(3)
    iaddi(164, 164, 8 * 528)
    iaddi(165, 165, 8 * 64)
    s_loads(0, 0)
    s_comp(1)
    iaddi(166, 166, 1)
    setp("CMP_LT", 4, 166, 8, yld=True)
    bra(".dcs_s", "PRED_P4")
    MUTE[0] = False
    E.drain()
    for a in range(4):
        sts4(24, SS + a * 64, 136 + 4 * a)
    # ---- next chunk: swap X/Y
    movr(183, 181); movr(181, 182); movr(182, 183)
    iaddi(29, 29, 1)
    iaddi(30, 30, 64)
    isub(31, 6, 30)
    setpr("CMP_LT", 5, 29, 9, yld=True)
    bra(".dcs_lp", "PRED_P5")
    E.drain()
    depbar0()
    bar()
    # ---- S tile out
    for i in range(16):
        lds(32 + i, 16, i * 64, 1)
    for i in range(4):
        stg4(14, 16 * i, 32 + 4 * i)
    kernel_end()


gen_prep()
gen_state()
hdr = [";; generated by gen_delta_chunk.py: chunked gated-delta prefill (SM120)",
       f"%define DCHUNK_PREP_SHMEM {PREP_SHMEM}", f"%define DCHUNK_STATE_SHMEM {STATE_SHMEM}"]
open(sys.argv[1] if len(sys.argv) > 1 else "delta_chunk.inc", "w").write("\n".join(hdr + OUT) + "\n")
print(len(OUT), "lines")
