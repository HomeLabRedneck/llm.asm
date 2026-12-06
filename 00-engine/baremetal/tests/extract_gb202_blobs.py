#!/usr/bin/env python3
"""Extract MIT-licensed R610 GB202 GSP-FMC (prod-signed) + GspRmBoot blobs to NASM .inc.

GB202 boots GSP through FSP chain-of-trust: the FMC image, its SHA-384 hash,
public key and signature go into the COT payload unchanged. GspRmBoot is the
LibOS bootloader referenced from GspFwWprMeta.
"""
import pathlib
import re
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from extract_ga102_blobs import extract_arrays, emit_bytes  # noqa: E402


def pick(arrays: dict, suffix: str) -> bytes:
    return next(v for k, v in arrays.items() if k.endswith(suffix))


def extract_raw(path: pathlib.Path) -> dict:
    """Arrays stored uncompressed (compressed size == uncompressed size): no inflate.
    Upstream's extract_arrays tries raw-deflate first, which can 'succeed' with b''."""
    txt = path.read_text()
    out = {}
    for m in re.finditer(r"(\w+)_data\[\]\s*=\s*\{([^}]+)\};", txt):
        out[m.group(1)] = bytes(int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m.group(2)))
    return out


def main() -> None:
    nv = pathlib.Path(sys.argv[1])
    out_path = pathlib.Path(sys.argv[2])
    gen = nv / "src/nvidia/generated"
    fmc = extract_raw(gen / "g_bindata_kgspGetBinArchiveGspRmFmcGfwProdSigned_GB202.c")
    rb = extract_arrays(gen / "g_bindata_kgspGetBinArchiveGspRmBoot_GB202.c")

    fmc_img = pick(fmc, "BINDATA_LABEL_UCODE_IMAGE")
    fmc_hash = pick(fmc, "BINDATA_LABEL_UCODE_HASH")
    fmc_pkey = pick(fmc, "BINDATA_LABEL_UCODE_PKEY")
    fmc_sig = pick(fmc, "BINDATA_LABEL_UCODE_SIG")
    rb_img = pick(rb, "BINDATA_LABEL_UCODE_IMAGE_PROD")
    rb_desc = pick(rb, "BINDATA_LABEL_UCODE_DESC_PROD")
    assert (len(fmc_img), len(fmc_hash), len(fmc_pkey), len(fmc_sig)) == (287304, 48, 97, 96), \
        (len(fmc_img), len(fmc_hash), len(fmc_pkey), len(fmc_sig))
    assert len(rb_img) == 290816 and len(rb_desc) == 92

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.write("; Auto-generated from NVIDIA MIT-licensed R610 GB202 bindata\n")
        f.write(f"GB_FMC_SIZE equ {len(fmc_img)}\n")
        f.write(f"GB_FMC_HASH_SIZE equ {len(fmc_hash)}\n")
        f.write(f"GB_FMC_PKEY_SIZE equ {len(fmc_pkey)}\n")
        f.write(f"GB_FMC_SIG_SIZE equ {len(fmc_sig)}\n")
        f.write(f"GB_RMBOOT_SIZE equ {len(rb_img)}\n")
        f.write(f"GB_RMBOOT_DESC_SIZE equ {len(rb_desc)}\n")
        d = struct.unpack(f"<{len(rb_desc)//4}I", rb_desc[: len(rb_desc) // 4 * 4])
        for i, v in enumerate(d):
            f.write(f"GB_RMBOOT_DESC_{i} equ 0x{v:x}\n")
        f.write("\n")
        emit_bytes(f, "gb202_fmc_img", fmc_img, 4096)
        emit_bytes(f, "gb202_fmc_hash", fmc_hash, 16)
        emit_bytes(f, "gb202_fmc_pkey", fmc_pkey, 16)
        emit_bytes(f, "gb202_fmc_sig", fmc_sig, 16)
        emit_bytes(f, "gb202_rmboot_desc", rb_desc, 16)
        emit_bytes(f, "gb202_rmboot_img", rb_img, 4096)
    print(f"Wrote {out_path}: FMC={len(fmc_img)}B hash={len(fmc_hash)} pkey={len(fmc_pkey)} "
          f"sig={len(fmc_sig)} RmBoot={len(rb_img)}B desc={len(rb_desc)}B words={[hex(x) for x in d]}")


if __name__ == "__main__":
    main()
