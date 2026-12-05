#!/usr/bin/env python3
"""Phase 0 generator: sm_120 hello kernel + QMD v05 template for llm.asm.

Builds the hello kernel with NVIDIA ptxas (oracle only; Phase 1 replaces this
with the project's own SM120 encoder), reads register count and parameter
offset from the cubin, and emits a NASM include with:
  - the raw .text bytes of the kernel
  - a 384-byte QMD v05 template with every static field filled in
  - %defines for the dword/shift of each runtime-patched field
Field positions come from NVIDIA open-gpu-doc classes/compute/clcec0qmd.h.

usage: gen_sm120_hello.py <ptxas> <clcec0qmd.h> <out.inc>
"""
import re, struct, subprocess, sys, tempfile, os

PTX = r"""
.version 8.7
.target sm_120
.address_size 64
.visible .entry hello(.param .u64 out, .param .u32 k)
{
  .reg .b32 %r<4>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd1, [out];
  ld.param.u32 %r1, [k];
  mov.u32 %r2, %tid.x;
  mad.lo.u32 %r3, %r2, 3, %r1;
  cvta.to.global.u64 %rd2, %rd1;
  mul.wide.u32 %rd3, %r2, 4;
  add.s64 %rd2, %rd2, %rd3;
  st.global.u32 [%rd2], %r3;
  ret;
}
"""

def elf_sections(b):
    shoff, = struct.unpack_from("<Q", b, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x3A)
    secs = []
    for i in range(shnum):
        name, typ, flags, addr, off, size = struct.unpack_from("<IIQQQQ", b, shoff + i * shentsize)
        secs.append([name, off, size])
    stroff = secs[shstrndx][1]
    out = {}
    for name, off, size in secs:
        n = b[stroff + name: b.index(b"\0", stroff + name)].decode()
        out[n] = b[off: off + size]
    return out

def nv_info(data):
    """Yield (attr, payload) from an .nv.info section."""
    i = 0
    while i + 2 <= len(data):
        fmt, attr = data[i], data[i + 1]
        if fmt == 0x04:  # EIFMT_SVAL: u16 size + payload
            size, = struct.unpack_from("<H", data, i + 2)
            yield attr, data[i + 4: i + 4 + size]
            i += 4 + size
        elif fmt == 0x03:  # EIFMT_HVAL: u16 inline
            yield attr, data[i + 2: i + 4]
            i += 4
        elif fmt == 0x02:  # EIFMT_BVAL
            yield attr, data[i + 2: i + 4]
            i += 4
        else:  # EIFMT_NVAL
            yield attr, b""
            i += 2

def qmd_fields(hdr):
    f = {}
    pat = re.compile(r"#define NVCEC0_QMDV05_00_(\w+?)(\(i\))?\s+MW\((.+)\)\s*$")
    for line in open(hdr):
        m = pat.match(line.strip())
        if not m:
            continue
        name, idx, rng = m.group(1), m.group(2), m.group(3)
        hi, lo = rng.split(":")
        if idx:
            hi0, lo0 = eval(hi.replace("(i)", "0")), eval(lo.replace("(i)", "0"))
            f[name + "_0"] = (hi0, lo0)
        else:
            f[name] = (int(hi), int(lo))
    return f

def main():
    ptxas, hdr, outp = sys.argv[1:4]
    if len(sys.argv) == 6:
        # Translated mode: kernel bytes from sm120.py, no ptxas involved.
        text, regs = open(sys.argv[4], "rb").read(), int(sys.argv[5])
        param_off, param_size = 0x380, 12
        emit(hdr, outp, text, regs, param_off, param_size)
        return
    with tempfile.TemporaryDirectory() as d:
        src, cub = os.path.join(d, "hello.ptx"), os.path.join(d, "hello.cubin")
        open(src, "w").write(PTX)
        subprocess.check_call([ptxas, "-arch=sm_120", "-O3", src, "-o", cub])
        b = open(cub, "rb").read()
    secs = elf_sections(b)
    text = secs[".text.hello"]
    regs, param_off, param_size, stack = None, None, None, 0
    for attr, p in nv_info(secs.get(".nv.info", b"")):
        if attr == 0x2F:  # EIATTR_REGCOUNT
            regs = struct.unpack_from("<II", p)[1]
        elif attr == 0x12:  # EIATTR_MIN_STACK_SIZE
            stack = struct.unpack_from("<II", p)[1]
    for attr, p in nv_info(secs.get(".nv.info.hello", b"")):
        if attr == 0x0A:  # EIATTR_PARAM_CBANK: sym, u16 offset, u16 size
            _, param_off, param_size = struct.unpack_from("<IHH", p)
    assert regs is not None and param_off is not None, (regs, param_off)
    assert stack == 0, f"kernel needs local memory ({stack} B); not configured in Phase 0"
    emit(hdr, outp, text, regs, param_off, param_size)


def emit(hdr, outp, text, regs, param_off, param_size):
    F = qmd_fields(hdr)
    q = bytearray(384)
    def put(name, v):
        hi, lo = F[name]
        w = hi - lo + 1
        assert v >> w == 0, (name, v)
        n = int.from_bytes(q, "little")
        n = (n & ~(((1 << w) - 1) << lo)) | (v << lo)
        q[:] = n.to_bytes(384, "little")

    prog_sz = len(text)
    cbuf0_size = 0x400  # 224 driver dwords (0x380) + params, rounded to 256
    assert param_off + param_size <= cbuf0_size
    statics = dict(
        QMD_MAJOR_VERSION=5, QMD_TYPE=2, QMD_GROUP_ID=0x3F,
        INVALIDATE_TEXTURE_HEADER_CACHE=1, INVALIDATE_TEXTURE_SAMPLER_CACHE=1,
        INVALIDATE_TEXTURE_DATA_CACHE=1, INVALIDATE_SHADER_DATA_CACHE=1,
        API_VISIBLE_CALL_LIMIT=1, SAMPLER_INDEX=1, BARRIER_COUNT=1,
        CWD_MEMBAR_TYPE=1, CONSTANT_BUFFER_INVALIDATE_0=1,
        REGISTER_COUNT=regs, SHARED_MEMORY_SIZE_SHIFTED7=0x400 >> 7,
        MIN_SM_CONFIG_SHARED_MEM_SIZE=9, TARGET_SM_CONFIG_SHARED_MEM_SIZE=9,
        MAX_SM_CONFIG_SHARED_MEM_SIZE=0x1A,
        PROGRAM_PREFETCH_SIZE=max(1, min(prog_sz >> 8, 0x1FF)),
        SASS_VERSION=0xA4,
        CONSTANT_BUFFER_SIZE_SHIFTED4_0=cbuf0_size >> 4, CONSTANT_BUFFER_VALID_0=1,
        GRID_WIDTH=1, GRID_HEIGHT=1, GRID_DEPTH=1,
        CTA_THREAD_DIMENSION0=256, CTA_THREAD_DIMENSION1=1, CTA_THREAD_DIMENSION2=1,
        RELEASE_ENABLE_0=1, RELEASE_STRUCTURE_SIZE_0=2, RELEASE_PAYLOAD64B_0=1,
    )
    for k, v in statics.items():
        put(k, v)

    # Runtime-patched fields: each must start on a dword boundary.
    dyn = ["PROGRAM_ADDRESS_LOWER_SHIFTED4", "PROGRAM_ADDRESS_UPPER_SHIFTED4",
           "PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED", "PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED",
           "CONSTANT_BUFFER_ADDR_LOWER_SHIFTED6_0", "CONSTANT_BUFFER_ADDR_UPPER_SHIFTED6_0",
           "RELEASE_SEMAPHORE0_ADDR_LOWER", "RELEASE_SEMAPHORE0_ADDR_UPPER",
           "RELEASE_SEMAPHORE0_PAYLOAD_LOWER", "RELEASE_SEMAPHORE0_PAYLOAD_UPPER"]
    lines = ["; generated by gen_sm120_hello.py -- do not edit",
             f"; ptxas sm_120: regs={regs} param_off={param_off:#x} param_size={param_size} text={prog_sz} B"]
    for name in dyn:
        hi, lo = F[name]
        assert lo % 32 == 0, name
        lines.append(f"%define Q5_{name}_DW {lo // 32}")
        lines.append(f"%define Q5_{name}_MASK {(1 << (hi - lo + 1)) - 1:#x}")
    lines += [f"%define SM120_HELLO_REGS {regs}",
              f"%define SM120_PARAM_OFF {param_off:#x}",
              f"%define SM120_CBUF0_SIZE {cbuf0_size:#x}",
              "section .rodata", "align 256", "q5_hello_template:"]
    for i in range(0, 384, 16):
        lines.append("    dd " + ", ".join(f"0x{struct.unpack_from('<I', q, j)[0]:08x}" for j in range(i, i + 16, 4)))
    lines += ["align 256", "sm120_hello_kernel:"]
    for i in range(0, prog_sz, 16):
        lines.append("    db " + ", ".join(f"0x{x:02x}" for x in text[i:i + 16]))
    lines += ["sm120_hello_end:", "%define SM120_HELLO_SIZE (sm120_hello_end - sm120_hello_kernel)"]
    open(outp, "w").write("\n".join(lines) + "\n")
    print(f"ok regs={regs} param_off={param_off:#x} text={prog_sz}B -> {outp}")

if __name__ == "__main__":
    main()
