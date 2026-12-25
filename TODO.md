# TODO

1. DONE (2026-06-14). Restored the upstream BMI2 sequence-encoding path.
   - `ZSTD_encodeSequences_body` is now `#[inline(always)]` (mirrors upstream `FORCE_INLINE_TEMPLATE`), and `ZSTD_encodeSequences_bmi2` runtime-dispatches to a real `#[target_feature(enable = "bmi1,bmi2,lzcnt")]` wrapper (`ZSTD_encodeSequences_body_bmi2_impl`) when the CPU supports it, mirroring upstream's `DYNAMIC_BMI2` / `BMI2_TARGET_ATTRIBUTE`.
   - Verified: the monomorphized impl emits ~48 BZHI/SHLX/SHRX/SARX instructions in the hot loop (the scalar `_default` path has none).
   - Output is bitwise-identical (level-2 corpus → 106,787,160 bytes, matching prior snapshot) and two-way decode parity passes.

2. DONE (2026-06-14, with item 1). Bitstream lower-bit extraction now hits the upstream BMI2 codegen.
   - `BIT_getLowerBits` / `BIT_addBits` are `#[inline(always)]`, so once the sequence-encoder body is compiled under `#[target_feature]` the `& ((1<<n)-1)` mask lowers to BZHI and the `<< bitPos` shift to SHLX — no separate change in `bitstream.rs` was needed.

2b. DONE (2026-06-14). Same BMI2 fix applied to the HUF literal encoder.
   - `HUF_compress1X_usingCTable_internal` was dropping the `flags` bmi2 bit (always calling `_default`), `HUF_compress1X_usingCTable_internal_bmi2` was a no-op forward, and the common 4X path called `_body` directly — so HUF literal encoding had no BMI2 path at all.
   - Fix mirrors item 1: body is `#[inline(always)]`; added Rust-only `HUF_compress1X_usingCTable_internal_bmi2_impl` (`#[target_feature(enable = "bmi1,bmi2,lzcnt")]`); `_internal` dispatches on `flags & HUF_flags_bmi2`; the 4X path now routes each segment through `_internal(..., flags)` (matching upstream `huf_compress.c:1140-1210`).
   - Verified: impl emits ~162 BZHI/SHLX/SHRX/SARX; HUF encode share fell 4.34% → 3.65% of the L2 profile; output bitwise-identical (L1/L2/L3 match snapshot), deterministic across 10 runs, all 1117 tests pass.

3. PARTIAL (2026-06-14). Audited the fast no-dictionary matcher hot loop.
   - After fixing items 1+2, re-profiling level 2 shows `ZSTD_compressBlock_fast_noDict_generic_mls` is now ~58% of self-time (encodeSequences fell to ~13%), so it's the dominant remaining cost.
   - The port is already heavily optimized (raw-pointer loads, hoisted `hashTable` pointer, CMOV/branch match-found variants, const-generic MLS). The one genuine Rust-only divergence found: the repcode check at `ip2` used an explicit address *select* (`if rep_safe { ip2 - rep_offset1 } else { ip2 }`) where upstream does a single unconditional `ip2 - rep_offset1` subtract. Removed the select — now matches `zstd_fast.c` exactly and drops a CMOV from the per-search-step body. Output stays byte-identical; two-way decode parity holds at L1/L2.
   - Remaining gap is mostly memory-latency-bound (the dependent hash→lookup→load→compare chain, pipelined across `ip0..ip3`) and LLVM-vs-GCC codegen of that loop — not closable by further ALU/branch micro-opts without risky restructuring. Measurement is noisy on this shared host (load avg ~4); L2 min ~588 MB/s observed.
   - Possible follow-up (lower priority): the match backward-extension comparisons (`src[ip0-1] == src[match0-1]`) are still slice-indexed (bounds-checked) vs upstream's raw `ip0[-1]`, but they run only on match-found, not every search step.

4. PARTIAL (2026-06-14). Reduced MT job-buffer copy overhead.
   - The CLI default routes through the MT path (4 workers on this host — matches upstream's `ZSTDCLI_NBTHREADS_DEFAULT = MAX(1, MIN(4, cores/4))`). `ZSTDMT_spawnCompressionJob` deep-copied the whole `ZSTDMT_jobDescription` via `.cloned()` per job, including the `ZSTD_compressBound`-sized `dstBuff` and (owned path) `srcBuff`.
   - Fix: detach both large buffers before cloning the small fields — MOVE `dstBuff` to the worker (overwritten on join, never read meanwhile), and detach+restore `srcBuff` to the table so its allocation/address are unchanged. The worker reads `job.src`/`job.prefix` by raw pointer (`ZSTDMT_compressionJob`), never `job.srcBuff.data`.
   - GOTCHA (caught via determinism test): moving `srcBuff` out entirely makes output non-deterministic — the next job's prefix (`mtctx.inBuff.prefix`) points by raw pointer into the previous job's `srcBuff`, so the table must keep it alive until join. Restoring it preserves the exact lifetime `.cloned()` gave. Always verify MT changes by compressing the corpus ~20× and checking the output size is invariant.
   - Result: RSS 104.7 → 72.3 MiB (~31%); `memmove` 4.76% → 3.06% of profile (`ZSTDMT_jobDescription::clone` 0.53% → 0.00%). Output byte-identical (L2=106,787,160), deterministic across 20 runs, two-way decode parity passes, all tests pass.
   - Remaining: the leftover ~2.65% `memmove` is `ZSTDMT_copyToInputBuffer` staging input into the round buffer — inherent to MT and mirrors upstream's own input memcpy.
   - RSS gap diagnosis (2026-06-14): the round-buffer / bufPool / job-size formulas in `ZSTDMT_initCStream_internal` are byte-identical to upstream `zstdmt_compress.c` — NOT the cause. Measured at L2: single-thread is near memory-parity (5.0 vs 4.1 MiB, 1.23x); the gap is per-worker CCtx workspace (~+12 MiB/worker Rust vs ~+8 MiB upstream, ×4 default workers → the full ~1.5x). Root cause is the core CCtx using separate Vec allocations where C packs one `cwksp` arena; closing it is a large, parity-sensitive rework of the single-threaded compressor's workspace layout (affects all levels), not an MT-side fix. Deferred as not worth the risk for a memory-only gain.

5. Re-run correctness and benchmark checks after each completed item.
   - Required: `cargo test --features cli`.
   - Benchmark: update README table when results change, with speed, RSS, size, and two-way decode parity against original.

Latest verification:

- `cargo test --features cli` passes (1117 lib + integration tests).
- BMI2 sequence-encoder specialization (items 1+2): level-2 compression of the 311 MB `realistic_5x.tar` corpus rose from 503.1 MB/s to 567.2 MB/s (best-of-3; ratio vs upstream 0.68x → 0.76x) with byte-identical output and passing two-way decode parity. Lower levels improve similarly (best-of-3: L1 ~+7%, L5 ~+9%); the README table is a single-run snapshot and predates this change.
- Fast-matcher repcode address-select removal (item 3): byte-identical output (L1=113,940,911, L2=106,787,160), two-way decode parity passes; level-2 throughput neutral-to-slightly-positive (min ~588 MB/s, noisy shared host).
- MT job-buffer copy reduction (item 4): RSS 104.7 → 72.3 MiB at level 2; job-clone `memmove` eliminated; output byte-identical and deterministic; two-way decode parity passes.
- MT CLI wiring covers `-T1`, `-T2`, default workers, `--single-thread`, `--jobsize`, `-B`, `--zstd=overlapLog`, and `--zstd=ovlog`.
- Normal no-dictionary file/stream compression now routes worker count, job size, and overlap log through the translated CCtx/zstdmt boundary.
- Dictionary, CDict, and prefix MT streaming remain deliberately constrained to the audited fallback path rather than treated as normal no-dictionary MT.
