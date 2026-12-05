# Linguistic Code-Page Grouping, Virtual-Page Locality, and `SLQW4PLE` Compression for `Qwen/Qwen4-35B-A3B`

This document describes the `tokenpage_ple` package, its shared 64-bit `SLQW4PLE` binary indirection ABI, and its standalone diagnostic tooling for `Qwen/Qwen4-35B-A3B`'s `38.15 GiB` Per-Layer Embedding (`PLE`) table.

## Scope and Measurement Honesty

All numbers below strictly separate **live measurements on the real `Qwen/Qwen4-35B-A3B` tokenizer** from **controlled CPU synthetic weight-regime benchmarks**:

1. **Real `Qwen/Qwen4-35B-A3B@849378c8db0d` Tokenizer & Metadata Measurements (Zero Weights Required Locally):**
   - Exact `248,320`-token vocabulary anatomy (`248,044` base BPE + `33` added + `243` reserved) partitioned into `7` mutually exclusive script/domain `TokenPage` code-pages and `82,758` morphological clusters (`35,068` multi-token clusters covering **`80.79%`** = `200,630 / 248,320` tokens).
   - Arabic *rasm* homography audit across `8,712` real Qwen4 Arabic tokens: pointed morphological light stemming groups `6,639` pointed *rasm* forms into `4,598` stems (`1.704x` reduction), whereas dotless *rasm* collapses `6,639 -> 5,125` — an extra **`22.80%`** false homograph collision rate, proving morphological grouping must preserve per-token residuals.
   - Disjoint 4-domain held-out virtual-page locality (`4 x 512` real Qwen4 tokens per domain): tiered `L2_plus` beats native BPE order (`L0`) on 4/4 domains (`1.21x` overall `4 KiB`, `1.48x` overall `64 KiB`, `2.31x-3.36x` on `arabic_multilingual` `64 KiB`), while remapping calibration-observed n-grams into N-Gram-Major `TokenPage` blocks cuts `4 KiB` page faults by **`10.03x-14.28x`** on covered n-grams.
   - Exact `int`/`Fraction` `layers.1.ple` tensor inventory (`128` shards x `[1,250,028, 128]` BF16 = `20,480,458,752` params = `38.1478 GiB`, `16` coprime prime-hashed heads, `262,144`-DOF `GL(128)^16` offline gauge) and exact `256`-point shifted `D4 + (1/2)^4` spherical ball (`||y||^2 <= 9`, `8 + 32 + 48 + 64 + 104 = 256`, exact `D^1 = D^3 = 0`, `D^2 = 432 I_4`).
2. **Controlled Synthetic Weight-Regime Benchmarks (`Reg-A` & `Reg-B`, `15/15` Blind Seeds):**
   - Evaluated on synthetic multi-head embedding manifolds (`Reg-A`: globally high-rank clustered manifold; `Reg-B`: adversarial unclustered isotropic kill gate) across `15` held-out blind seeds (`10..14`, `20..24`, `30..34`) with zero evaluation peeking.
   - In `Reg-A`, auto-gated `GL + Centroid + D4` (`1.875 bpw`) reaches `16.72-16.91 dB` SQNR (`15/15` blind wins, surpassing `4.125 bpw` flat INT4 at `2.20x` fewer bytes).
   - In `Reg-B`, the automatic `R^2_adj >= 0.30` gate disables centroid storage on `15/15` blind seeds (`0` false positives), achieving `13.18-13.29 dB` at `2.043 bpw` (`15/15` wins over flat `Z1`, Zipf, SVD, and unclustered baselines) with zero centroid overhead.
3. **Live Real-Weight Validation (Next Cloud GPU Step):**
   - Real pretrained `Qwen/Qwen4-35B-A3B` `embed_tokens` (`0.95 GiB`) and `layers.1.ple` (`38.15 GiB`) weight coherence (`R^2_adj`, `delta_cos`, `eta_half`, `kappa(M_h^*)`) has **not** yet been run on real checkpoints locally and is gated on running `scripts/diagnose_real_qwen4_ple.py` on cloud silicon (`~60-150 s`) before packing `SiliQwen-4-35B-A3B-8GB-B2-Pro`.

## Shared 64-Bit `SLQW4PLE` Descriptor & 128-Byte Header ABI

```text
PLEOptHeaderV4 (128 B aligned, CRC-32 + SHA-256 verified):
  magic              : "SLQW4PLE" (8 B)
  ple_mode           : 0=FULLRANK_GL_ZIPF, 1=LOWRANK_GL_ZIPF, 2=CENTROID_RESIDUAL_TOKENPAGE
  active_head_dim    : uint16 (128 full-rank, 64 low-rank)
  ple_proj_dtype     : uint8 (1=MXFP8_8P25BPW required when GL(d)^16 whitening is active)
  indirection_flags  : bit0=GPU_NGRAM_HOT_CACHE, bit1=TOKENPAGE_INDIRECTION,
                       bit2=CENTROID_RESIDUAL, bit3=GL_WHITENED

64-Bit Packed Descriptor Word:
  [63..62] tier_codec        (2b: 0=GPU_HOT_D4, 1=E8_4B, 2=D4_SHIFT256_2B, 3=D4_64PT_1P5B)
  [61..40] page_id           (22b: up to 4,194,304 4 KiB TokenPage blocks)
  [39..24] group_centroid_id (16b: 0..65,534 centroids; 0xFFFF disables centroid addition)
  [23..00] residual_slot     (24b: page-local residual offset)
```

## Quickstart & Verification

```bash
# Run unit, parity, and negative-control test suite (3x isolated)
PYTHONPATH=. python3 -I -B tests/test_tokenpage_ple.py
PYTHONPATH=. python3 -I -O -B tests/test_tokenpage_ple.py
PYTHONPATH=. python3 -I -B -W error tests/test_tokenpage_ple.py

# Extract deterministic 248,320-token linguistic clusters from local Qwen4 tokenizer.json
python3 -B scripts/build_qwen4_clusters.py --self-test
python3 -B scripts/build_qwen4_clusters.py \
  --tokenizer /path/to/qwen4/tokenizer.json \
  --out-dir ./qwen4_clusters_out

# Run live streaming PLE diagnostic on real Qwen/Qwen4-35B-A3B safetensors (or CPU mock)
python3 -B scripts/diagnose_real_qwen4_ple.py --mock-selftest
python3 -B scripts/diagnose_real_qwen4_ple.py \
  --model-dir /path/to/qwen4_bf16 \
  --clusters ./qwen4_clusters_out/qwen4_linguistic_clusters.parquet \
  --out-json ./real_qwen4_ple_diagnostic.json
```

## Attribution and Licenses

- **`Moissanite-Labs/tokenpage`** (MIT License): code-page taxonomy and `tokenpage_ple` package.
- **`Foundation-0/bayt-al-hikma`** (Apache-2.0 License, ref `fe53f834`): Arabic *rasm* normalization, light stemming, and dotless-*rasm* homography residual design.
- **`Moissanite-Labs/nullmodem`** (MIT License, ref `53c981f7`): shared anchor-plus-residual memory model and gauge-invariant latent preconditioning.
- **`Qwen/Qwen4-35B-A3B`** (Apache-2.0 License, rev `849378c8db0d4537b7c6731738147378729d8920`): upstream tokenizer and Per-Layer Embedding architecture specification.
