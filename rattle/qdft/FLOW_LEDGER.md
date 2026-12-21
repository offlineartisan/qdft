# Rattle DSP Flow Ledger — `qdft`

- **Upstream:** `jurihock/qdft` (commit `55ca40efc962b96f2e32fc375c306dc9e30dede8`), MIT
- **Target hardware:** `x86_64-linux`
- **Locked numerical contract:** **Regime B** (`0 ULP` Rattle vs pure-Rust; frozen `f64`/`f32` Rust+C++ cross-checked baselines across 5 plans and 11 test cases).

## Stage 1 — Oracle Freeze
- **Status:** `done` (delegated to [stage1-oracle: qdft](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Aoracle-qdft-1))
- **Fixtures:** 11 cases (`default_44k1_hann`, `default_44k1_rect`, `compact_8k_hann`, `erb_8k_hamming_lat_pos`, `compact_8k_rect_lat_neg`), 11 inputs + 52 goldens, 64/64 SHA-256 verified under `dsp_flow/qdft/oracle/`.
- **Cross-check & Upstream notes:**
  - Rust vs C++ (`g++ -O2 -fno-fast-math -std=c++17` with `std::acos(-1.0)` fix for upstream `qdft.h:102`): `0 ULP` on 7/8 cases, `<= 1.17e-16` on `multitone_erb_f64`.
  - `0` NaN/Inf across all outputs.
  - **Drift finding (`drift16k_compact_f32f32`)**: After 8,192 samples of silence (`>6` full periods after burst), `f32` recursive sliding DFT leaks a growing `5.426e-6` residual (`tail_rms = 6.94e-7`) due to `|twiddle| != 1` rounding; `f64` holds `~8e-15`.

## Stage 2 — GEDK Pure-Rust Port
- **Status:** `done` (delegated to [stage2-gedk: qdft](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Aab339713-e79c-4865-af5c-6305cf0c7e1c))
- **Parity:** `4/4` tests passed; **`0 ULP` (`0.000e0`)** across all 52/52 frozen golden files (30 plan files + 22 forward/inverse signal traces), `0` NaN/Inf; confirmed `f32` tail drift (`5.426e-6`) vs `f64` (`8.026e-15`).
- **Snapshot:** `gedk_app/orig_snapshot/dsp.rs` (`cmp -s` verified).
- **Pinned baseline (`taskset -c 0`, `block=1024`, 30 rounds):** `44k1_hann_f64 qdft = 1183.922 us` (`5.48 ns/bin`), `iqdft = 152.387 us`, `e2e = 1302.110 us`; `8k_compact_hann_f64 qdft = 295.362 us`.

## Stage 3 — Proved Rattle Baseline
- **Status:** `done` (delegated to [rattle-dsp-flow: qdft (Stages 3-6)](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Af505ed60-51ca-464c-802a-f00f325ff78c), Lead-audited)
- **Crates:** `prototypes/qdft/{qdft_core,opt_qdft,}` (`3` crates: `qdft_core`, `opt_qdft`, `qdft_bridge` / `libqdft_rattle.so`), `#![total]`, `proved = True`, **0 axioms / 0 postulates / 0 sorry / 0 admit / 0 unproved**.
- **Proved algebraic theorems (`Theorems.antt`):** 14 mechanized 0-axiom `ℚ`/`ℕ` theorems covering complex norm multiplicativity, unit-twiddle norm preservation, arbitrary-period sliding-DFT telescoping, Hann/Hamming 3-tap frequency-domain window identities, circular ring wrap invariants, and mirrored delay-buffer equivalence.
- **Verification:** `bazel test //qdft/... --nocache_test_results` (`2/2` passed); `QDFT_RATTLE={rust,base,opt,all}` all pass 52/52 frozen goldens at exact **`0 ULP`**.

## Stage 4 — Proved Rattle Optimization
- **Status:** `done` (Lead-audited)
- **Kernels (`opt_qdft`):** AoSoA-4 (`f64x4`) / AoSoA-8 (`f32x8`) tiled split-complex slabs, mirrored circular delay line with once-per-block proof-discharged bounds check (`all_lt` + `fetch_pos`), and 4-frame contiguous tiled `opt_iqdft_block_{f64,f32}`.
- **Planted-bug rejections verified & restored:** 2 semantic/bounds bugs rejected (`qdft_core` missing modulo wrap in `ring_push_f64`; `opt_qdft` `i < size` off-by-one SIMD loop) under `--nocache_test_results`.
- **`objdump -d` audit (`libqdft_rattle.so`):** **`0` `ud2`**, **`0` panic calls** across all 18 proved kernels (`765` `%ymm` refs in `opt_qdft`).

## Stage 5 — Backport & 3-Way Benchmark
- **Status:** `done` (Lead-audited)
- **Bucket A pure-Rust backport (`gedk_app/src/dsp.rs`):** AoSoA-4/8 layout, mirrored delay line + precomputed `(pos_left, pos_right)`, zero-alloc block batching, safe `#[target_feature(enable = "avx2")]` (no FMA → `0 ULP`), and 4-frame tiled `iqdft`.
- **Unified seeded-shuffled 3-way pinned benchmark (`taskset -c 0`, 21 rounds, seed `20261221`, `block=1024`, `bench/{timings.csv,run.json}`, hash `fe43f349f1d7369b`):**
  - `8k_compact_hann_f32f32_qdft`: `506.79 → 135.00 us` (**`3.75×`** Rattle) / `140.79 us` (`3.60×` Backport, `98.4%` capture)
  - `8k_compact_hann_f64_qdft`: `533.36 → 196.93 us` (**`2.71×`** Rattle) / `211.28 us` (`2.52×` Backport, `95.7%` capture)
  - `44k1_hann_f64_e2e`: `2491.65 → 1079.45 us` (**`2.31×`** Rattle) / `1159.00 us` (`2.15×` Backport, `94.4%` capture)
  - `44k1_hann_f64_qdft`: `2108.55 → 995.51 us` (**`2.12×`** Rattle) / `1198.74 us` (`1.76×` Backport, `81.7%` capture)
  - `44k1_rect_f64_iqdft`: `252.18 → 121.51 us` (`2.08×` Rattle) / **`110.92 us`** (`2.27×` Backport)
- **Gap attribution:** `gedk-rattle-opt` leads `1.04×–1.20×` on all windowed kernels via Bucket B proof-discharged bounds-check elision on delay-line gathers (`all_lt` + `fetch_pos`); safe pure Rust wins small `iqdft` blocks via zero FFI overhead.

## Stage 6 — Final Check
- **Status:** `done` (`./dsp_flow/qdft/check` Lead-audited exit `0`, `orig_snapshot/dsp.rs` intact, external `gedk` untouched).
