# llm.asm — SM120 bare-metal port (RTX 5090)

A fork of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) that runs **Qwen4-35B-A3B on an RTX 5090 (Blackwell, sm_120) with no operating system**: a UEFI image boots straight into an x86-64 assembly engine that brings up the GPU through GSP firmware, launches hand-written SASS kernels, and serves an OpenAI-compatible HTTP API.

The upstream project targets Ampere (sm_86). This fork adds the Blackwell port, a bare-metal GB20x driver path, and a long series of decode-kernel optimizations for Qwen4-35B-A3B with multi-token prediction (MTP).

The upstream README is kept as [README.upstream.md](README.upstream.md).

## Results

Measured on one RTX 5090 (PCIe 5.0 x8) passed through to a VM with VFIO. No Linux, no `nvidia.ko` and no CUDA run in the guest.

| | |
|---|---|
| Model | Qwen4-35B-A3B, UD-IQ4_XS GGUF, MTP (1 draft token), INT8-K / INT4-V KV cache |
| Decode, 40-question set | **419 tok/s median**, 40/40 answers correct |
| Decode, short prompts | 373–401 tok/s |
| Context | 1,048,576 tokens |
| Prefill (prompt read) | 52K tokens in 12.9 s (4,000 tok/s); 122K-token needle answered in 51.5 s |
| Long-context needle | passphrase found at 17K, 48K and 122K tokens (3 depths) |

How it got there (same model, same hardware):

| Milestone | Decode |
|---|---|
| llm.asm on Linux, MTP on | ~204 tok/s |
| First zero-OS run | 92–106 tok/s |
| CPU-writable VRAM through BAR1 | 254–281 tok/s |
| Start of decode-kernel tuning | 281 tok/s |
| This branch | **419 tok/s** |

Every change was checked against the same 40-question set; most of the late changes produce byte-identical output. The full change log, including what was tried and dropped, is in [docs/SM120-RESULTS.md](docs/SM120-RESULTS.md).

## What is in this fork

- **SM120 code generation.** Kernels are still written as SM86 SASS macros. `00-engine/tools/sass-toolchain/sm120.py` translates the assembled image to SM120 (control codes, constant-bank layout, Blackwell fixed latencies, memory-read hazards) and `verify` cross-checks every instruction against `nvdisasm`.
- **QMD v05 launch path** for Blackwell (`gen_qmd_v05.py`, `clcec0qmd.h`).
- **Bare-metal GB20x bring-up** (`00-engine/baremetal/drivers/nvidia_gb20x/`): GSP boot, GMMU v3 page tables, BAR1 physical mode.
- **Qwen4-35B-A3B support** in the `qwen35-moe` engine: hc (hyper-connection) streams, PLE, MTP draft/verify graphs, K8V4 KV cache, 1M context.
- **Decode kernels** for the MTP verify pass (batch 2): fused hc kernels, batch-2 Q8_0 / Q5_K GEMVs, an IQ4_XS MoE gate/up kernel at ~1.5 TB/s, and single-launch GDN (DeltaNet) verify with in-kernel state snapshots.
- **Profilers**: `PROFILE_QMD` / `PROFILE_MTP` per-kernel timing over the serial console, analysed with `00-engine/tools/pm_an.py`.

## Requirements

**Hardware**

- An RTX 5090 (GB202). Other GPUs are not supported by this branch's Qwen4 path; upstream's Ampere path is unchanged.
- A host that can pass the GPU to a VM with VFIO (tested on Proxmox / QEMU q35), or a spare machine to boot the image directly (untested).
- Enough system RAM to hold the model while it uploads (the test VM had 36 GB).

**Build machine** (Linux, x86-64)

- `nasm`, `python3`, `make`, `mtools`, `dosfstools`, `xorriso`
- NVIDIA open GPU kernel modules source, version **610.43.02** (headers and firmware blobs are extracted from it at build time)
- GSP firmware `gsp_ga10x.bin` from the same driver version (`/lib/firmware/nvidia/610.43.02/`)
- Optional: `nvdisasm` (CUDA 12.8+) for `sm120.py verify`

**Model**

- Qwen4-35B-A3B **UD-IQ4_XS** GGUF, both shards (`…-00001-of-00002.gguf` main weights, `…-00002-of-00002.gguf` PLE). Model weights are not included in this repository.

## Build

```bash
# 1. Kernels: assemble the SM86 SASS and translate it to SM120
cd 00-engine/kernels/sm86/qwen35-moe
make build120/kernels.o

# Optional: check every translated instruction against nvdisasm
python3 ../../../tools/sass-toolchain/sm120.py verify --nvdisasm /path/to/nvdisasm build120/

# 2. Bootable image: engine + GB20x driver + GSP firmware + the model
cd ../../../baremetal
printf 'ASML' > build/placeholder.asmbin && truncate -s 4096 build/placeholder.asmbin
BM_NOPIN=1 make iso SM120=1 NASMFLAGS=-DGPU_TARGET_GB20X \
    NVIDIA=/path/to/open-gpu-kernel-modules-610.43.02 \
    FIRMWARE=/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin \
    MODEL=build/placeholder.asmbin \
    GGUF=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    PLE_GGUF=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
    ISO_OUT=build/llmasm-qwen4.iso
```

- `MODEL` is the small-model payload used by upstream's Qwen3-0.6B path. The Qwen4 engine does not use it, so a 4-byte-magic placeholder is enough.
- `BM_NOPIN=1` skips upstream's pinned checksums for that model and firmware.
- The engine finds the GGUF shards through a superblock 104 MiB into the image. The finished image is about 30 GB.

Profiling builds: add `ASMFLAGS=-DPROFILE_QMD` to step 1 and `QFLAGS=-DPROFILE_MTP` to step 2. Per-kernel timings print on the serial console every 300 MTP rounds; analyse them with `00-engine/tools/pm_an.py`.

## Run

Boot the image in a VM (or on bare hardware) with:

- UEFI firmware (OVMF), **Secure Boot off**
- The RTX 5090 passed through (`hostpci`, PCIe), and a 64-bit MMIO window large enough for BAR1 (the test VM used `X-PciMmio64Mb=131072`)
- The image attached as a CD-ROM and set as the boot device
- An **Intel e1000** NIC (the only network driver), on a network with DHCP
- A serial port, to watch the boot log and GPU temperature

Example Proxmox VM settings: `bios: ovmf`, `machine: q35`, `cpu: host`, `memory: 36864`, `hostpci0: <gpu>,pcie=1`, `net0: e1000=…`, `serial0: socket`, `args: -fw_cfg name=opt/ovmf/X-PciMmio64Mb,string=131072`.

Loading the model takes a few minutes. When the serial console prints `BARE-METAL LLM ENGINE READY` and a `NET: http://<ip>:8080/` line, the API is up:

```bash
curl http://<ip>:8080/health
curl http://<ip>:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"q","max_tokens":512,"messages":[{"role":"user","content":"What is a GPU?"}]}'
```

Streaming (`"stream": true`) is supported; the model's reasoning arrives in its own field.

> **Security:** the API has no authentication and the engine has no memory protection. Run it only on an isolated, trusted network.

## Limitations

- Verified only with Qwen4-35B-A3B UD-IQ4_XS on one RTX 5090. Other quantizations and models may load but are untested here.
- One request at a time.
- Networking is e1000 + DHCP only.
- A bad kernel or a corrupted output can hang or crash the machine; there is no OS to recover. Watch GPU temperature on the serial console during long runs.

## Credits and license

- Original project: [llm.asm](https://github.com/alesha-pro/llm.asm) by Alexey Fateev and contributors.
- SM120 / bare-metal Blackwell port and Qwen4 decode work: this fork.

MIT License, same as upstream — see [LICENSE](LICENSE). NVIDIA firmware and model weights are not part of this repository and remain under their own licenses.
