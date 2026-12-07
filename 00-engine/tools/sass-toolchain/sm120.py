#!/usr/bin/env python3
"""SM86 -> SM120 (Blackwell GB20x, RTX 50xx) SASS translator.

Every rule is a 1:1 word rewrite, so instruction count, layout and branch
targets are preserved. Rules were derived from ptxas 12.9 -arch=sm_120 output
and nvdisasm 12.9 (see .planning notes):

  BRA            offset in 4-byte units: bits[23:16] = low 8, bits[81:34] = rest
  IMAD.MOV c[]   ALU constant-bank operands are gone on SM120 -> LDC (variable
                 latency): LDC sets write scoreboard 5, next instruction waits
  c[0x0][off]    params 0x160.. -> 0x380..; driver window 0x18/0x20/0x28 ->
                 dw188 (shared window), dw190 (local window), dw223
  IMNMX(.U32)    -> VIMNMX.S32/U32 (0x848/0x248), predicate outputs set to PT
  I2IP.SAT       saturate bit moved: hi 0x1000 -> 0x1400
  LDG/STG        SM86 code uses URZ (UR63) as "no descriptor"; SM120 needs an
                 even UR pair (UR63 -> Xid 13 Misaligned Register). Every kernel
                 entry gets one prepended LDCU.64 UR4, c[0x0][0x358] and every
                 LDG/STG points at desc[UR4]. Intra-kernel branches are relative
                 and unaffected; kernel entry offsets shift (returned to caller).
  everything else: identical encoding (nvdisasm-verified on the engines)

usage:
  sm120.py translate in.bin -o out.bin
  sm120.py verify --nvdisasm EXEC <obj_or_dir>...
"""
import argparse, re, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codec import Control, decode  # noqa: E402
from isa import FIELDS  # noqa: E402

M64 = (1 << 64) - 1
LDC_SB = 5                      # scoreboard reserved for translated LDCs
PARAM_SM86, PARAM_SM120 = 0x160, 0x380
WINDOW = {0x18: 0x2F0, 0x1C: 0x2F4, 0x20: 0x2F8, 0x24: 0x2FC, 0x28: 0x37C}


def map_cbuf(off):
    if off >= PARAM_SM86:
        return off - PARAM_SM86 + PARAM_SM120
    if off in WINDOW:
        return WINDOW[off]
    raise ValueError(f"no SM120 mapping for driver constant c[0x0][{off:#x}]")


def with_control(word, ctrl):
    return (word & ~(((1 << 21) - 1) << 105)) | ctrl.word()


def translate_word(word, pc):
    """Return (new_word, needs_wait_on_next)."""
    ins = decode(word, pc, "SM86")
    name, lo, hi = ins.form.name, word & M64, word >> 64
    tmpl = ins.form.template

    if name == "BRA":
        off = int(FIELDS["T"].format(ins.values["T"], pc), 0) - (pc + 16)
        assert off % 4 == 0 and lo >> 16 & 0xFF == 0
        w = off // 4
        word &= ~FIELDS["T"].mask
        word |= (w & 0xFF) << 16
        word |= ((w >> 8) & ((1 << 48) - 1)) << 34
        return word, False

    if name == "IMAD.MOV.U32" and "c[" in tmpl:
        ctrl = ins.control
        assert ctrl.wr == 7, f"{pc:#x}: IMAD.MOV c[] already owns a write scoreboard"
        coff = map_cbuf(ins.values["K"] * 4)
        new = 0xB82 | (ins.guard << 12) | (ins.values["D"] << 16) | (0xFF << 24) | ((coff // 4) << 40)
        new |= 0x800 << 64                                  # 32-bit LDC
        ctrl = Control(ctrl.stall, ctrl.yield_hint, LDC_SB, 7, ctrl.wait, 0)
        return with_control(new, ctrl), True

    if name in ("IMNMX", "IMNMX.U32"):
        assert hi & 0x7E0000 == 0
        signed = bool(hi & 0x200)
        opcode = 0x848 if "{I}" in tmpl else 0x248
        lo = (lo & ~0xFFF) | opcode
        hi = (hi & ~0x200) | (0x100 if signed else 0) | 0x7E0000
        return lo | hi << 64, False

    if name == "I2IP.S8.S32.SAT":
        return word | (0x400 << 64), False

    if name.startswith("LDGSTS"):
        # SM120 moves the size field up one bit and the descriptor flag into bit 83
        sm120 = {0x0b901c44: 0x0b981800, 0x0b921a44: 0x0b9a1400, 0x0b921844: 0x0b9a1000}
        h32 = hi & 0xFFFFFFFF
        assert h32 in sm120, f"{pc:#x}: unexpected LDGSTS encoding {h32:#x}"
        return (lo | ((hi & ~0xFFFFFFFF) | sm120[h32] | DESC_UR) << 64), False

    if name.startswith(("LDG", "STG")) and name != "LDGDEPBAR":
        pos = 32 if name.startswith("LDG") else 64
        assert (word >> pos) & 0x3F == 0x3F, f"{pc:#x}: {name} already uses a descriptor"
        return (word & ~(0x3F << pos)) | (DESC_UR << pos), False

    return word, False


DESC_UR = 4
# LDCU.64 UR4, c[0x0][0x358]  (ptxas 12.9 sm_120 encoding), write scoreboard LDC_SB
PROLOGUE = (0x00006B00FF0477AC | (0x08000A00 << 64))


def translate(data, entries=(0,)):
    """Translate an SM86 image. Returns (bytes, new_entry_offsets, pc_map)."""
    if len(data) % 16:
        raise ValueError("truncated image")
    words = [int.from_bytes(data[i:i + 16], "little") for i in range(0, len(data), 16)]
    starts = {e // 16 for e in entries}
    out, orig, pc_map, new_entries, pending = [], [], {}, [], False
    for i, w in enumerate(words):
        if i in starts:
            if pending:
                raise ValueError(f"translated LDC at {16 * i - 16:#x} has no consumer before next kernel")
            new_entries.append(16 * len(out))
            out.append(with_control(PROLOGUE, Control(1, 0, LDC_SB, 7, 0, 0)))
            orig.append(None)
            pending = True
        pc_map[16 * i] = 16 * len(out)
        orig.append(decode(w, 16 * len(out), "SM86"))
        nw, wait_next = translate_word(w, 16 * len(out))
        if pending:
            c = Control.decode(nw)
            nw = with_control(nw, Control(c.stall, c.yield_hint, c.wr, c.rd, c.wait | (1 << LDC_SB), c.reuse))
        out.append(nw)
        pending = wait_next
    if pending:
        raise ValueError("image ends with a translated LDC and no consumer slot")
    fix_untracked_reads(out, orig, new_entries)
    fix_latency(out, orig)
    return b"".join(w.to_bytes(16, "little") for w in out), new_entries, pc_map


# Fixed-latency results need 5 cycles before a dependent read on SM120; SM86
# ptxas schedules them at 4 (e.g. IADD3 s4 -> ISETP reads the stale register).
FIXED_LAT = 5
SB_GAP = 2
WIDE = (".64", ".128", "WIDE", "HMMA", "IMMA", "LDSM")
FLOW = ("BRA", "EXIT", "BAR")


def _regs(ins, keys):
    n = 4 if any(t in ins.form.name for t in WIDE) else 1
    return {r + k for f in keys if f in ins.values and ins.values[f] != 255
            and "{%s}" % f in ins.form.template for r in [ins.values[f]] for k in range(n)}


REG_MASK = (1 << 256) - 1
SCAN_LIMIT = 400                # instructions followed per memory op


def untracked_read_hazards(out, orig, lo, hi):
    """Memory ops in out[lo:hi] that set no read scoreboard but whose source
    registers a later non-memory instruction overwrites before anything proves
    the op has read them. Yields (op index, [overwriting indices]).

    An LSU op reads its registers when it leaves the MIO queue, not at issue. On
    GB20x that can be after a following BAR.SYNC and the instructions behind it
    (the grouped-MoE transpose Xid 13). Proof of the read: a wait on the op's own
    write scoreboard, or on a scoreboard of a LATER memory op (the queue is in
    order). A later memory op writing the register is ordered by the same queue."""
    from hazards import operands
    eff = {i: operands(orig[i]) for i in range(lo, hi) if orig[i] is not None}

    def succ(j):
        ins = orig[j]
        if ins is None:
            return [j + 1] if j + 1 < hi else []
        name, s = ins.form.name, []
        if name == "BRA" and ins.guard != 15:
            t = ins.branch_target() // 16
            if lo <= t < hi:
                s.append(t)
        if (name not in ("BRA", "EXIT") or ins.guard != 7) and j + 1 < hi:
            s.append(j + 1)
        return s

    for i in range(lo, hi):
        e = eff.get(i)
        if e is None or e.pipe != "LSU" or Control.decode(out[i]).rd != 7:
            continue
        reads = e.reads & REG_MASK
        if not reads:
            continue
        own = Control.decode(out[i]).wr
        clashes, best = set(), {}
        stack = [(n, 0, frozenset({own} - {6, 7})) for n in succ(i)]
        while stack:
            j, steps, bars = stack.pop()
            if steps > SCAN_LIMIT or best.get(j, SCAN_LIMIT + 1) <= steps:
                continue
            best[j] = steps
            c = Control.decode(out[j])
            if any(c.wait >> b & 1 for b in bars):
                continue
            f = eff.get(j)
            if f is not None and f.pipe != "LSU" and f.writes & reads:
                clashes.add(j)
                continue
            if f is not None and f.pipe == "LSU":
                bars = bars | ({c.wr, c.rd} - {6, 7})
            stack += [(n, steps + 1, bars) for n in succ(j)]
        if clashes:
            yield i, sorted(clashes)


def fix_untracked_reads(out, orig, entries):
    """Give each hazardous memory op a read scoreboard and make every overwriting
    instruction wait on it (what ptxas does). Extra waits are always safe; the
    scoreboard is the least-used one in the kernel that no XU/SFU op or LDC uses,
    else the LDC scoreboard."""
    from hazards import operands
    bounds = sorted(e // 16 for e in entries) + [len(out)]
    fixed = 0
    for lo, hi in zip(bounds, bounds[1:]):
        hits = list(untracked_read_hazards(out, orig, lo, hi))
        if not hits:
            continue
        use, banned = [0] * 6, {LDC_SB}
        for j in range(lo, hi):
            c = Control.decode(out[j])
            for b in {c.wr, c.rd} - {6, 7}:
                use[b] += 1
                if orig[j] is not None and operands(orig[j]).pipe in ("XU", "SFU"):
                    banned.add(b)
        for i, clashes in hits:
            c = Control.decode(out[i])
            free = [b for b in range(6) if b not in banned and b != c.wr]
            if not free and c.wr != LDC_SB:
                free = [LDC_SB]         # every LDC consumer waits on it at once: only extra waiting
            if not free:
                raise ValueError(f"{16 * i:#x}: no scoreboard free for an untracked memory read")
            b = min(free, key=lambda x: use[x])
            out[i] = with_control(out[i], Control(c.stall, c.yield_hint, c.wr, b, c.wait, c.reuse))
            for j in clashes:
                k = Control.decode(out[j])
                out[j] = with_control(out[j], Control(k.stall, k.yield_hint, k.wr, k.rd, k.wait | 1 << b, k.reuse))
            fixed += 1
    return fixed


def fix_latency(out, orig):
    """Raise stalls so every fixed-latency producer -> consumer gap is >= FIXED_LAT,
    and no instruction waits on a scoreboard set by the instruction 1 cycle before it
    (SM120 needs >= SB_GAP; SM86 tolerated 1, e.g. LDG s1 -> FMUL waiting on it)."""
    for i in range(len(out) - 1):
        k, n = Control.decode(out[i]), Control.decode(out[i + 1])
        if k.stall < SB_GAP and any(n.wait >> s & 1 for s in {k.wr, k.rd} - {7}):
            out[i] = with_control(out[i], Control(SB_GAP, k.yield_hint, k.wr, k.rd, k.wait, k.reuse))
    for i, p in enumerate(orig):
        if p is None or Control.decode(out[i]).wr != 7 or p.form.name.startswith(FLOW + ("ST", "NOP")):
            continue
        dregs = _regs(p, ("D",))
        dpred = {p.values["P"]} if p.form.name.startswith(("ISETP", "FSETP")) else set()
        if not dregs and not dpred:
            continue
        dist = 0
        for j in range(i + 1, len(out)):
            dist += Control.decode(out[j - 1]).stall
            c = orig[j]
            if dist >= FIXED_LAT or c is None:
                break
            reads = _regs(c, ("A", "B", "C"))
            preds = {c.guard & 7} | ({c.values["Q"]} if "{Q}" in c.form.template else set())
            if reads & dregs or preds & dpred:
                k = Control.decode(out[j - 1])
                out[j - 1] = with_control(out[j - 1], Control(min(15, k.stall + FIXED_LAT - dist),
                                                              k.yield_hint, k.wr, k.rd, k.wait, k.reuse))
                break
            if c.form.name.startswith(FLOW) or (dregs and _regs(c, ("D",)) >= dregs):
                break


# ---------------------------------------------------------------- verification
ROW = re.compile(r"/\*([0-9a-f]+)\*/\s*([^;\n]+?)\s*;", re.I)


def nvdis(exe, arch, data):
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "c.bin"
        p.write_bytes(data)
        r = subprocess.run([exe, "-b", arch, str(p)], capture_output=True, text=True)
    if r.returncode:
        raise ValueError(f"nvdisasm {arch}: {r.stderr.strip()[:200]}")
    rows = {int(a, 16): t.replace(".reuse", "").strip() for a, t in ROW.findall(r.stdout)}
    if len(rows) * 16 != len(data):
        raise ValueError(f"nvdisasm {arch} decoded {len(rows)} of {len(data) // 16}")
    return rows


def norm86(t):
    t = re.sub(r"c\[0x0\]\[(0x[0-9a-f]+)\]", lambda m: f"c[0x0][{map_cbuf(int(m[1], 16)):#x}]", t)
    t = re.sub(r"IMAD\.MOV\.U32 (R\d+), RZ, RZ, (c\[)", r"LDC \1, \2", t)
    return t.replace("F2FP.PACK_AB", "F2FP.F16.F32.PACK_AB")


def norm120(t):
    t = t.replace(f"desc[UR{DESC_UR}]", "")
    t = re.sub(r"^((?:@!?P\w+ )?IADD3) (R\w+), PT, PT, ", r"\1 \2, ", t)
    t = re.sub(r"VIMNMX\.S32", "IMNMX", t)
    return re.sub(r"VIMNMX\.U32", "IMNMX.U32", t)


def verify(exe, paths):
    from images import inventory, read_image
    total = bad = 0
    for f in inventory([Path(p) for p in paths]):
        if "sm120" in f.name:          # already-translated outputs
            continue
        try:
            img = read_image(f)
        except ValueError as e:
            print(f"skip {f}: {e}")
            continue
        if img is None:
            continue
        a = nvdis(exe, "SM86", img.data)
        data, entries, pc_map = translate(img.data, [e for e, _ in img.entries])
        b = nvdis(exe, "SM120", data)
        for e in entries:
            if b[e] != "LDCU.64 UR4, c[0x0][0x358]":
                bad += 1
                print(f"BAD PROLOGUE {f.name}+{e:#x}: {b[e]}")
        for pc in sorted(a):
            total += 1
            # nvdisasm prints absolute branch targets: move them by the prologues
            want = re.sub(r"BRA (0x[0-9a-f]+)$", lambda m: f"BRA {pc_map[int(m[1], 16)]:#x}", norm86(a[pc]))
            if want != norm120(b[pc_map[pc]]):
                bad += 1
                if bad <= 20:
                    print(f"MISMATCH {f.name}+{pc:#x}: {a[pc]}  ->  {b[pc_map[pc]]}")
    print(f"verified {total} instructions, {bad} mismatches")
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("translate"); t.add_argument("input", type=Path); t.add_argument("-o", "--output", type=Path, required=True)
    v = sub.add_parser("verify"); v.add_argument("--nvdisasm", required=True); v.add_argument("paths", nargs="+")
    a = ap.parse_args()
    if a.cmd == "translate":
        data, entries, _ = translate(a.input.read_bytes())
        a.output.write_bytes(data)
        print("entries:", " ".join(hex(e) for e in entries))
    else:
        sys.exit(0 if verify(a.nvdisasm, a.paths) else 1)


if __name__ == "__main__":
    main()
