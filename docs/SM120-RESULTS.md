# SM120 port: results log

One row per change that moved a number, from the first Blackwell port to the current build. Commits are on this branch.

- **Hardware:** one RTX 5090 (GB202, sm_120), 32 GB GDDR7 (~1.79 TB/s), on PCIe 5.0 x8, passed through to a QEMU/KVM guest with VFIO.
- **Accuracy test:** 40 greedy questions with computed answers (multi-step math, facts, logic) plus multi-code recall at 8K–32K tokens. "40/40" means every answer was right.
- **Prefix:** the median common prefix, in characters, of the 40 outputs against the previous build. About 500–700 is normal floating-point-order drift. A big drop flags an accuracy loss even when the answers stay 40/40. "Byte-identical" means all 40 outputs matched exactly.

## Current state

| | |
|---|---|
| Model | Qwen4-35B-A3B UD-IQ4_XS, MTP with 1 draft token, K8V4 KV cache (INT8 K, INT4 V) |
| Runtime | zero-OS bare metal (UEFI image, VFIO guest) |
| Short-prompt decode | 373–401 tok/s |
| 40-question set median | 418.1 tok/s, 40/40 (419.2 before 1024-token prefill chunks) |
| MTP verify pass (batch 2) | 4052.5 µs, 795 kernel launches |
| Prefill | 6K tokens 0.57 s · 21K 2.27 s · 52K 7.29 s (7,095 tok/s) · 122K ~30 s |
| Context | 1,048,576 tokens |

## Linux-mode port and prefill

These rows are Qwen3.5-0.8B Q8_0 under Linux unless noted. pp512 is prompt processing over 512 tokens and tg128 is generation of 128 tokens, both in tok/s.

| Commit(s) | Change | pp512 | tg128 | Notes |
|---|---|---|---|---|
| — | SM86 → SM120 port: QMD v05 launches, SASS translator with nvdisasm cross-check | — | — | runs |
| — | Blackwell fixed latencies corrected; first benchmark (Q4_K_M) | 8,780 | 781 | coherent output |
| — | per-launch profiler; IMMA without a second weight copy (Q8_0) | 36.7k | 873 | +27% over upstream on an RTX 3090 |
| `ebc793f`, `916cbe9` | DeltaNet prefill rewrite; quantizer and fused SwiGLU | 41.5k → 49.9k | 873 | validation green |
| `b09d28e`, `30c78f9` | split-K IMMA; dense gate/up on IMMA | 58.5k | 871 | green |
| `63a9660` | VRAM state mirror | 64.5k | — | logits bit-identical |
| `28cc6da` | cp.async, fused gate/up, dual qkv+z, f32 skip | 68.2k | 872 | green |
| `de28d24`, `463aad9` | chunked (WY) DeltaNet prefill, opt-in `-DDCHUNK_MIN_BATCH=320` | 68.3k (71.3k opt-in) | 873 | logits cosine ≥ 0.998 |
| `02249cf`, `be4100b`, `d325a20` | context cap, HMMA hang fix, Qwen4 support | 68.4k | 875 | Qwen4: ~155 tok/s MTP off, ~204 tok/s MTP on |

## Bare metal: platform milestones (Qwen4-35B-A3B)

| Commit | Change | Before → after |
|---|---|---|
| `d4ea3c6` … | GSP boot, graphics-context promotion, kernels run with no OS | decode 106 (short) / 92 tok/s (paragraph) |
| `ca988a0` | BAR1 physical mode: CPU-writable VRAM through BAR1 instead of system memory | 106 → **281** short, 92 → **254** paragraph (Linux mode ~204) |
| `09bef5b` | context sized from free VRAM; e1000 receive ring 128 → 2048 (network stall fix) | context 64K → 458,752; API stable |
| `61a69bd`, `4d1a48b` | reasoning in its own API field; whole tokens per stream chunk | correctness |
| `7e5342f`, `7e3b6aa`, `dbb4b58`, `86bdaa0` | MoE prefill fault found and fixed | long prompts work |
| `4bb1e40`, `7bb9fc4`, `51e10f2` | K8V4 KV cache; tensor-core flash attention for prefill | context 458,752 → **1,048,576**; 48.5K-token needle 40.9 → 18.5 s; decode unchanged |
| `352e8ac` | GPU temperature on the serial console during prefill | monitoring |

## Bare metal: decode kernels

With MTP, each round drafts one token and verifies two. The verify pass at batch 2 is about 91% of each round, so nearly all of this work targets it.

| Commit | Change | Verify pass | 40-q median (tok/s) | Short decode (tok/s) | Accuracy |
|---|---|---|---|---|---|
| `d14fa11` | context-bucketed attention stripes (8/16/32), graph rebake | — | 281 | 281 | 40/40; 32K-token decode 149 → 230 |
| `0621d7e` | `PROFILE_MTP` per-launch profiler for the MTP pools | 6.33 ms | — | 253–266 (profiled) | — |
| `64d7ae5` | Q8 long-K few-row GEMVs → 4 warps per row | 6.33 → 5.76 ms | 281 → 307 | 276–291 | 40/40 |
| `c610767` | MoE gate/up v2: x in shared memory, 16 rows per CTA, all loads issued up front | 5.76 → 5.28 ms | 307 → 332 | 297–314 | 40/40 |
| `88b99ea` | fused hc down + inject | 5.28 → 4.88 ms | 332 → 355 | 315–334 | 40/40 |
| `a79e669` | fused hc SiLU + up + gate mean | 4.88 → 4.62 ms | 355 → 373 | 331–350 | 40/40, bit-identical |
| `e8771de` | batch-2 planar Q8_0 GEMVs (K = 4096 / 2048 / 512) | 4624 → 4592 µs | 373 → 375.7 | 338–353 | 40/40 |
| `05a5da3` | MoE gate/up v3: DP4A with two-limb int8 x | 4592 → 4507 µs | 375.7 → 382.8 | 342–359 | 40/40 |
| `1b674ca` | batch-2 Q5_K GEMV for K = 2048 | 4507 → 4468 µs | 382.8 → 384.7 | 347–365 | 40/40 |
| `4ffaf3e` | persistent pipelined Q5_K, qkv and z slices in one launch | 4468 → 4391.5 µs | 384.7 → 391.0 | 352–370 | 40/40, byte-identical |
| `4bfca15` | hc write fused with the next hc norm in one launch | 4391.5 → 4253.0 µs | 391.0 → 402.9 | 362–381 | 40/40, byte-identical |
| `5964d5c` | hc down + inject split over two K halves (130 CTAs) | 4253.0 → 4232.9 µs | 402.9 → 402.8 (noise) | 358–386 | 40/40 |
| `dc26ee5` | MTP verify GDN: one T=2 conv + delta-rule launch per layer, with kernels that snapshot the after-token-0 state (replaces 4 launches + 2 copies) | 4232.9 → 4052.5 µs | 402.8 → **419.2** | 373–401 | 40/40, byte-identical |

### Per-kernel detail

| Kernel | Before | After |
|---|---|---|
| hc down (256 rows, K 8192) | 7.7 µs | 6.4 µs |
| hc inject (4 rows) | 7.6 µs | 3.1 µs |
| hc down + inject | 6.4 + 3.1 µs | 3.4 µs (one launch) |
| hc SiLU + up + gate mean | 3 launches | 3.6 µs (one launch); 1183 → 1023 launches per round |
| MoE gate/up (IQ4_XS) | 13.97 µs | 11.83 µs (~1.5 TB/s effective) |
| Q5_K qkv + z per layer | 9.79 + 6.10 µs, 2 launches | 13.22 µs, 1 launch |
| hc write + norm | 1.75 + 1.49 µs, 2 launches | 1.59 µs, 1 launch |
| GDN verify per layer | 6 launches ≈ 11.6 µs | 2 launches ≈ 6.5 µs |

The biggest lesson: kernels within ~1.5 µs of their floor still pay a whole launch each, so fusing launches that share an input was often worth more than making any one kernel faster.

## Bare metal: prefill

Benchmark: varied natural text at 16 / 64 / 160 KB (6K / 21K / 52K tokens), `max_tokens` 16, client wall time; plus a needle-in-a-haystack prompt of 122K tokens with the passphrase at depth 0.2, 0.5 and 0.8. Every row keeps the 40-question set at 40/40 and decode at ~419 tok/s; outputs are byte-identical up to the 4-warp row, which changes the Q·K summation order.

| Commit | Change | 6K | 21K | 52K | 122K needle |
|---|---|---|---|---|---|
| baseline | (decode-tuned build) | 1.08 s | 5.16 s | 19.69 s | 89.4 s |
| `7106275` | `PROFILE_PF`: per-kernel prefill profiler (`QFLAGS="-DPROFILE_MTP -DPROFILE_PF"`) | – | – | – | – |
| `db6a2df`, `615bebe` | MTP-block prefill as one 511-pair batch per 512-token chunk instead of 64-token pieces; flash attention on its partial tiles | 0.96 s | 4.25 s | 15.26 s | 66.9 s |
| `a7f9400` | `k_flash256_q`: K loads double-buffered across two register sets, next tile's first group prefetched | 0.92 s | 3.84 s | 12.93 s | 51.5 s |
| `fc899ea` | `k_flash256_q` as one 4-warp CTA per (head, query tile): each warp loads a quarter of K and Q, partial scores are summed through shared memory, each warp then does its own output panel (was 4 CTAs each recomputing the full Q·K) | 0.91 s | 3.63 s | 11.64 s | ~44 s |
| `ff9b2dd` | prefill chunk 512 → 1024 tokens; activation slots padded by 68 KB | 0.71 s | 2.91 s | 9.59 s | ~39 s |
| `f375acb` | main-layer prompt tail on flash attention except the last <16 tokens (was the whole last chunk, up to 1023 tokens, on the exact SIMT kernel) | 0.69 s | 2.82 s | 9.36 s | ~39 s |
| `35a8516` | `k_flash256_q` packed into 168 registers with a 64 KB shared-memory carve-out: 3 CTAs per SM instead of 2 (worthless at 512-token chunks, 512 CTAs vs 510 slots; at 1024 it is 3 rounds instead of 4) | 0.68 s | 2.74 s | 8.89 s | ~35 s |
| `60e2f27` | prefill chunk 1024 → 2048 tokens (half the weight re-reads again; outputs byte-identical) | 0.60 s | 2.42 s | 7.88 s | ~31 s |
| `64080a7` | flash partial-score exchange double-buffered: one CTA barrier per 16-key tile instead of two (outputs byte-identical) | 0.60 s | 2.41 s | 7.76 s | ~31 s |
| `4f834ca` | prefill chunk 2048 → 4096 tokens; MoE bucketing sized for 768 tile descriptors (outputs byte-identical) | 0.57 s | 2.27 s | 7.29 s | ~30 s |

Why the MTP change mattered: every flash-attention launch makes one full pass over the KV cache (~3.7 ms at 26K context, plus ~7 µs per query), so running the MTP block in 64-token pieces cost 8 KV passes per chunk. At 52K the MTP block (1 of 41 layers) was ~27% of prefill.

Why 1024-token chunks mattered: at 512 tokens a flash launch is 512 CTAs (16 heads × 32 query tiles) on 170 SMs, 3.01 per SM, so the last partial wave cost a full round. Raising occupancy could not fix that (3 CTAs/SM = 510 slots for 512 CTAs), which is why four register/occupancy/prefetch experiments measured nothing. 1024 tokens gives ~6 CTAs per SM and halves how often MoE and dense weights are re-read per prompt token. Side effect: the doubled activation slots put the rows decode reads 32 MB apart, which slowed two small decode kernels (verify 4080 → 4120 µs); padding each slot by 68 KB restored 4078 µs. Decode median is 417 vs 419.

Accuracy gate: a single 122K needle is rounding-sensitive near the model's limit (merely reversing the Q·K summation order made one depth fail with the model claiming the prompt was cut off). Changes that alter numerics are judged on 40/40 plus the pass rate over 8 fresh 122K haystacks (4 seeds × 2 depths); the builds above all pass 8/8.

## Tried and dropped

| What | Result |
|---|---|
| control block in BAR1 VRAM | +0.7%, not worth it |
| verify at 24 attention stripes | no better than 16 |
| 2 or 3 MTP draft tokens | slower than 1 (219–237 and 209–232 vs 253–266 tok/s) |
| Q8 planar K=4096 at half rows per warp | slower: 8.53 µs, verify 4645 µs |
| one-limb int8 x in MoE gate/up | same speed as two limbs, measurable accuracy drift |
| chunked DeltaNet prefill for every batch size | worse at 128 tokens; kept opt-in |
| persistent pipelined Q5_K, one launch per slice | break-even; the win came from fusing the launches |
| prefetch the next hc kernel's weights into L2 from the previous kernel | next kernel 3.71 → 3.36 µs, but the prefetching kernel 3.83 → 4.77 µs; median 419.2 → 415.2. Reverted. |
| MoE gate/up: read experts shared by both verify tokens once | the two tokens share ~45% of their experts, but the dual-token CTAs did twice the compute and the duplicate reads were already L2 hits; median 419.2 → 415.5. Reverted. |
| flash attention on the prompt's last partial tile in the main layers | 52K 14.9 s, but the 122K needle failed at depth 0.5 and 0.8 (that needle later proved rounding-sensitive, see the accuracy gate). Main layers keep the exact SIMT kernel for the last <16 tokens only. |
| MTP prefill in 128-pair batches | 16.3 s at 52K vs 14.9 s for one 511-pair batch |

## Not done yet

- Prefill: flash attention is still the largest cost at long context; then the dense GEMMs and MoE gate/up.
- Decode: the last ~0.5% lost to activation-slot placement.
- MoE down: deeper prefetch, about 47 µs per round (~0.8%).
- The hc down/up pair as a single launch: needs a grid-wide barrier, which needs atomics and memory fences in the assembler.
- The restore after a rejected draft is still 77 small copy launches (~34.5 µs per round on average). One multi-region copy launch would remove most of it.
