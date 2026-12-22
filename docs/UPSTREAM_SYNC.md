# Upstream sync plan

Goal: bring the port from the vendored upstream snapshot to **zstd v1.6.0**,
commit by commit. Then port only the **security and robustness fixes** made
upstream after v1.6.0. The full move to upstream `dev` is deferred.

## Baseline

| | Commit | Date |
|---|---|---|
| Vendored `zstd/` (start) | `48c0ed73` (`dev`) | 2026-04-01 |
| Target, phase 1 | `v1.6.0` = `916e8e70b` | 2026-11-23 |
| Reference for phase 2 | `origin/dev` = `6b69fd7c7` | 2026-12-18 |

Upstream's first-parent history from `48c0ed73` to `origin/dev` has 199
steps that touch `lib/` or `programs/`. One step is one merged PR or one
direct commit, numbered S1–S199 below. In `lib/` and `programs/`, v1.6.0 is
identical to `dev` at S111 (`01ddf4c41`).

## Scope

- **Port:** `lib/common`, `lib/compress`, `lib/decompress`,
  `lib/dictBuilder`, the public headers (`zstd.h`, `zdict.h`,
  `zstd_errors.h`), and the parts of `programs/` that `src/bin/zstd.rs`
  implements.
- **n/a:** legacy decoders (not ported), build files, BUCK, dll examples,
  man pages, zstdgrep/zstdless, the benchmark programs, async I/O, and APX
  and other assembly.
- **Rust-only divergences stay** where they exist for soundness (see
  `docs/PARITY_STATUS.md`). If an upstream change makes a divergence
  unnecessary, remove the divergence and its PARITY_STATUS entry.

## Phase 1: to v1.6.0 (S1–S111)

Steps are grouped into contiguous windows W1–W10. A window may be extended
to take in a later step that fixes a regression from an earlier one
(translate related commits together). Windows are processed in order, so
the C reference always matches what has been ported.

Per window:

1. Check out the window's last step in the vendored repo:
   `git -C zstd checkout <step hash>`. The C reference for `tools/parity`,
   `fuzz/` and the tests follows `zstd/`, so rebuild those
   (`tools/parity` `build.rs`).
2. For every commit in the window, read `git -C zstd show <hash>` and
   classify it:
   - **todo → ported:** translate 1-1, with the same function names
     (update `FUNCTIONS.md` / `ccc_mapping.toml` for new or renamed
     functions).
   - **already:** the port already has the behaviour (many fixes from our
     audit rounds overlap with upstream's). Note the Rust commit or test.
   - **n/a:** not applicable (see Scope).
3. Port upstream's tests where they test library behaviour that a Rust test
   can reach. Each behaviour change gets a regression test.
4. Gates:
   - `cargo test --features mt` and `cargo test --release --features cli`
   - clippy (`--features mt`) lib warnings don't increase
   - `tools/parity`: `parity` (filtered to the touched areas per window,
     in full at phase ends), `decparams`, `dicttrain`; the random
     harnesses (`capiseq`, `dapiseq`, `extreme`, `mtfuzz`, `dictfuzz`) only
     as small runs. No cargo-fuzz or long fuzz loops (shared machine, RAM).
   - Miri on single new tests that cover new or changed unsafe.
   - for perf-relevant steps, `bench --check BENCH_BASELINE.txt`
5. Commit, with the window and upstream hashes in the message, e.g.
   `upstream W3 (S18–S24): COVER/FASTCOVER fixes (c3e2c0d4c, …)`. Fill in
   the Status and Rust-commit columns below.

At the end of phase 1: update `docs/PARITY_STATUS.md`, README and
CLAUDE.md (vendored version), and make a local `upstream-v1.6.0`
checkpoint tag.

## Phase 2: security fixes after v1.6.0

The vendored reference stays at v1.6.0. For bitwise parity to keep holding,
the C side must contain the same fixes. **Approach:** in the vendored repo,
make a local branch `v1.6.0-sec` from `v1.6.0` and cherry-pick the upstream
fixes as they are ported. The parity harnesses then compare against
"v1.6.0 + the same fixes".

Steps marked **security** below are candidates. The rest are `deferred`
(features, perf, refactors, the decoder restructuring S178–S183) until a
full move to `dev`. Order of work:

1. Memory safety and UB in the decoder and entropy code: S190, S193, S196,
   S198, S199, S155, S157.
2. Input validation and limits: S156, S167, S164, S197, S149, S130.
3. Compressor: S185, S186, S187, S168, S174.
4. Dictionary builder: S145, S160, S195.
5. CLI: S133, S141, S143, S144, S147, S150, S151, S159.
6. S154 (11-bit Huffman code limit in frames): **port** (user decision,
   2026-12-22). Cherry-pick order on `v1.6.0-sec`: S154 → S157 → S196 →
   S198 → S199. Keep the 12-bit bound wherever dictionaries are read
   (`ENTROPY_TABLE_BYTES`, `HUF_readDTableX2`, `HUF_readCTable`).

Decisions for phase 1: S100/S101 (directory-relative file operations in the
CLI) use the pure-Rust `rustix` crate as an optional dependency of the `cli`
feature (user decision, 2026-12-22); the library stays dependency-free.
Pre-audit notes: `scratchpad/sync/pre_W8_W9.md`, `pre_W10_sec.md`.

## Step table

Status values: `todo`, `ported`, `already`, `n/a`, `check` (header or API
only: check whether the prelude is affected), `deferred`, `**security**`.


#### W1: S1–S8

| Step | Upstream | Date | Area | Commits | Status | Rust commit / note |
|---|---|---|---|---|---|---|
| S1 | `0716f554d` | 2026-08-22 | decompress | `c6f91a41a` fix: prevent OOB read/write in DDict hashset probe T283341343 | already | probe already wraps with `(idx + 1) & idxRangeMask` in `ZSTD_DDictHashSet_{emplace,get}DDict` (since 6a80296; Rust would panic, not read OOB). Upstream tests ported: `tests/upstream_sync.rs` `S1_ddict_hashset_probe_wraps_to_slot_zero` (fails with index 64 on the old probe) |
| S2 | `10da6ba6d` | 2026-08-27 | compress, decompress | `b89e8c2aa` perf: skip CPUID probe in CCtx when BMI2 is enabled at compile time<br>`1fcad5618` doc: clarify that ZSTD_[CD]Ctx_get_bmi2() is not a CPU capability test | ported | `ZSTD_CCtx_get_bmi2` added and used at the 5 dispatch sites (incl. `compressSequencesAndLiterals`, which passed 0). Skipping CPUID when BMI2 is compile-time: n/a, `is_x86_feature_detected!` already folds to a constant there. Output unchanged |
| S3 | `25218bd00` | 2026-09-11 | legacy | `30b43e375` remove X6 huffman decoder from legacy v0.2<br>`62daca7c0` Apply suggestion from @terrelln | n/a | legacy |
| S4 | `d79e72359` | 2026-09-11 | BUCK, README.md | `e5278409a` buck: add missing comma in the :errors target<br>`cbaf011e6` build: align remaining legacy defaults with ZSTD_LEGACY_SUPPORT=0<br>`96c4d2529` buck: stop compiling unreachable legacy decoders | n/a | BUCK / legacy build defaults |
| S5 | `942937f39` | 2026-09-07 | common, compress, decompress | `942937f39` lib: add fallback aliases for disabled BMI2 variants | n/a | preprocessor aliases for absent `_bmi2` variants; Rust always compiles the `#[target_feature]` variants on x86_64 |
| S6 | `cbbc114e5` | 2026-09-07 | BUCK, common, compress, decompress | `cbbc114e5` lib: allow integrations to override BMI2 dispatch | n/a | `ZSTD_USE_BMI2`/`ZSTD_SET_BMI2` override macros for the Linux kernel import; compile-time dispatch machinery with no Rust equivalent, default definitions behave as before |
| S7 | `fdfa3b802` | 2026-09-18 | compress | `ae7034256` compress: Elide long-offset path on 64-bit | ported | `ZSTD_encodeSequences_body`: `MEM_32bits() && LONG_OFFSETS` at both branches + debug assert. Already monomorphized on `LONG_OFFSETS`, so no perf change; output unchanged |
| S8 | `01b7154f1` | 2026-09-18 | decompress | `cc1019598` decompress: sink nextState/nbBits loads in ZSTD_decodeSequence | already | C codegen only (register spills). `ZSTD_decodeSequence{,_bmi2}` and the inline macro already read `nextState`/`nbBits` at the FSE update; `ZSTD_seqSymbol` is copied as one 8-byte value |

#### W2: S9–S17

| Step | Upstream | Date | Area | Commits | Status | Rust commit / note |
|---|---|---|---|---|---|---|
| S9 | `49bf1d14c` | 2026-11-04 | zstdcli.c | `895f83399` programs: mark the LDM and overlap globals used in decompress-only builds | n/a | `(void)` casts silencing unused-variable warnings in decompress-only C builds; no Rust counterpart |
| S10 | `5633b0e20` | 2026-11-07 | fileio.c, zstd.1.md | `b276bea24` programs: apply --memory to .xz and .lzma decompression | ported | `src/bin/zstd.rs` `decompress_frames`: xz/lzma go through the system `xz`, which now gets `--memlimit-decompress=<--memory>`; on its memory-limit error the CLI prints upstream's "Memory needed by xz/lzma decoder larger than maximum" and "Use --memory=<N>MB" (from xz's MiB figure, upstream prints liblzma's byte count; xz 5.4 reports 1 MiB for .xz streams, then only xz's own message is shown). Test: `tests/cli_roundtrip.rs` `S10_memory_limit_applies_to_xz_and_lzma` (playTests.sh case) |
| S11 | `8b985c516` | 2026-11-07 | fileio.c | `e47dfb3f1` programs: fix zstd -l infinite loop on a large skippable frame | n/a | `zstd -l` (list mode) is not implemented by `src/bin/zstd.rs` |
| S12 | `4b0e377d7` | 2026-11-07 | util.c | `6bdc1d32b` programs: don't follow symbolic links and junctions in -r on Windows | n/a | Windows-only, and `-r` is not implemented by `src/bin/zstd.rs` |
| S13 | `75aeac489` | 2026-11-05 | decompress | `75aeac489` decompress: reject output overrunning split literals and oversized blocks | ported | `ZSTD_decompressFrame{,_withOpStart}` reject a block decoding to more than `fParams.blockSizeMax` (`corruption_detected`), raw and RLE blocks included; the two unit tests that pinned the old acceptance now expect the rejection. `ZSTD_safecopyDstBeforeSrc` wildcopy fix: n/a (byte copy). `ZSTD_execSequenceEndSplitLitBuffer` check: n/a, split literals are staged outside `dst` (documented divergence, PARITY_STATUS updated: only `ZSTD_decompressBlock` can see it, and the port decodes such blocks correctly). Upstream tests ported: `tests/upstream_sync.rs` `S13_split_literals_overrun_by_output`, `S13_maxBlockSize_rejects_raw_and_rle_blocks` |
| S14 | `cc536937c` | 2026-11-09 | fileio.c | `cec5da450` programs: don't write the output through a symbolic link | ported | `open_dst_file`: a dangling symlink output counts as an existing file (refused without `-f`, removed and replaced with `-f`), never written through (dropped `dangling_symlink_target`); existing non-regular outputs are opened without truncation and refused with `File exists` if they turn out to be regular files. Regular outputs were already written via a temporary sibling renamed over the link. Test: `tests/cli_output_files.rs` `S14_output_is_not_written_through_dangling_symlink` (playTests.sh case) |
| S15 | `3b8634e05` | 2026-11-09 | api, decompress | `81c441487` decompress: drop the DDict hashset on ZSTD_DCtx_reset and ZSTD_DCtx_refDDict(NULL)<br>`75dd154d3` doc: ZSTD_DCtx_refDDict() table is freed by reset and refDDict(NULL) | ported | `ZSTD_DCtx_reset` (parameters) and refDDict(NULL) free `ddictSet` via new `ZSTD_freeDDictHashSet`; NULL is `ZSTD_DCtx_refDDict_internal(dctx, None)` (pub(crate), like `ZSTD_CCtx_refCDict_internal`). Rust's shared DDict handles meant no use-after-free, but the stale set still selected the old DDict. Tests: `tests/upstream_sync.rs` `S15_ddict_hash_set_is_dropped_by_reset` (upstream test, reset case), `zstd_ddict.rs` `S15_refDDict_null_and_parameter_reset_drop_ddict_hash_set` |
| S16 | `ad2018ca1` | 2026-11-10 | api, compress | `ed26f948c` compress: wait for an abandoned frame's jobs before freeing what they use<br>`54ade3a78` compress: wait for an empty job before releasing it<br>`a8af53bb3` compress: clear jobReady when the jobs are released | ported | `ZSTDMT_waitForPendingJobs` added and called from `ZSTD_CCtx_reset` (session), at the start of `ZSTDMT_freeCCtx` (whose order now follows upstream) and before `ZSTDMT_resize` in `ZSTDMT_initCStream_internal` (replaces the unconditional `ZSTDMT_releaseAllJobResources` there); `ZSTD_freeCCtxContent` frees the MT context before the dictionaries. Already: jobs own or share (Arc) everything they use, the wait joins each worker's completion message rather than `consumed < src.size` (so empty jobs are waited for, `54ade3a78`), and `ZSTDMT_releaseAllJobResources` already cleared `jobReady` (`a8af53bb3`). Output unchanged. Upstream test ported: `tests/upstream_sync.rs` `S16_abandon_mt_frame_with_job_in_progress` (passes before and after) |
| S17 | `c2095c7af` | 2026-11-10 | api, compress | `a2026f948` compress: stop using the previous pool after ZSTD_CCtx_refThreadPool()<br>`31db1af29` compress: don't resize a thread pool provided by the application | ported | `ZSTD_CCtx_refThreadPool` frees the MT context when the pool changes (`POOL_isSame`, a Rayon pool counts as a change) instead of rebinding it with `ZSTDMT_setThreadPool` (the rebinding already stopped use of the old pool, `a2026f948`); `ZSTDMT_resize` only resizes the context's own pool (`31db1af29`: it resized a shared pool before). Upstream test ported: `zstdmt_compress.rs` `S17_refThreadPool_rebinds_and_does_not_resize_shared_pool` (needs `POOL_sizeof`); `zstdmt_worker_count_change_resizes_attached_native_pool`, which pinned the old resize, now asserts the size is kept. W2 gates: `tests/audit_round5.rs` `mt_first_job_with_cdict_keeps_force_max_window` regenerated against `c2095c7af` with `w1_r5.c` (its corpus is upstream source; Rust matched C at both levels) |

#### W3: S18–S24

| Step | Upstream | Date | Area | Commits | Status | Rust commit / note |
|---|---|---|---|---|---|---|
| S18 | `c3e2c0d4c` | 2026-11-11 | dictBuilder | `c3e2c0d4c` Fix out-of-bounds read in FASTCOVER on small training samples (#4710) | ported | `FASTCOVER_ctx_init`: first check back to `totalSamplesSize < readLength`, separate `trainingSamplesSize < readLength` check after the sample-count checks, `nbDmers` from `readLength`. Behaviour already: since 0a44c6f the first check tested `trainingSamplesSize` (never larger than the total) instead, so `nbDmers` could not underflow and the same `srcSize_wrong` came back; now in upstream's shape. Upstream test ported: `tests/upstream_sync.rs` `S18_fastcover_rejects_training_set_smaller_than_a_dmer` (plus a case with k and d set) |
| S19 | `39ec35413` | 2026-11-11 | dictBuilder | `39ec35413` Fix size_t underflow in COVER_ctx_init for small training sets (#4690) | ported | translated together with S21–S23; final state ported (see S22) |
| S20 | `ac5660ce3` | 2026-11-10 | dictBuilder | `ac5660ce3` dictBuilder: break COVER sort ties by position, not by address (#4765) | already | `cover.rs` `stableSort` already sorts by the key (dmer, position): `COVER_compareDmers`, then the stored position, which is what the fixed `COVER_strict_cmp{,8}` compute. The key is unique, so the arrangement does not depend on the sort algorithm; trained dictionaries unchanged (`dicttrain`, `dictfuzz`). Comment updated. Upstream test ported: `tests/upstream_sync.rs` `S20_cover_orders_equal_dmers_by_position` (with a test-local port of `RDG_genBuffer`; matches upstream's hashes for d=8 and d=16) |
| S21 | `35a056ae0` | 2026-11-10 | dictBuilder | `35a056ae0` Revert "Fix size_t underflow in COVER_ctx_init for small training sets (#4690)" (#491 | ported | revert of S19, re-applied by S22/S23; final state ported (see S22) |
| S22 | `01136999e` | 2026-06-05 | dictBuilder | `01136999e` Fix size_t underflow in COVER_ctx_init for small training sets | ported | `COVER_ctx_init`: first check back to `totalSamplesSize < readLength`, then upstream's separate `trainingSamplesSize < MAX(d, 8)` check before the sample-count checks. Behaviour already: 0a44c6f tested `trainingSamplesSize` in the first check (same `srcSize_wrong`). Upstream test ported: `tests/upstream_sync.rs` `S22_cover_rejects_training_set_smaller_than_a_dmer` (plus a case with k and d set); upstream error codes checked with `w3_check.c` against S24 |
| S23 | `8fcf03f95` | 2026-11-10 | dictBuilder | `8fcf03f95` Factor out COVER read length calculation | ported | `readLength` local in `COVER_ctx_init`, used by the first check and `suffixSize` |
| S24 | `4dde8bf8c` | 2026-11-10 | legacy | `4dde8bf8c` Fix legacy dictionary magic out-of-bounds reads | n/a | legacy (v0.5/v0.6 decoders are not ported) |

#### W4: S25–S35

| Step | Upstream | Date | Area | Commits | Status | Rust commit / note |
|---|---|---|---|---|---|---|
| S25 | `974238ca9` | 2026-11-10 | compress | `974238ca9` Fix block splitter partition bounds | ported | `ZSTD_deriveBlockSplitsHelper` rechecks the split budget after the left recursion; `partitions` (in `ZSTD_blockSplitCtx` and the local arrays) has `ZSTD_MAX_NB_BLOCK_SPLITS + 1` entries for the terminating boundary; `ZSTD_deriveBlockSplits` asserts the count. Before, the port panicked (index 196 of 196) where upstream overwrote adjacent context state. Output changes only where the budget is exhausted. Upstream test ported: `tests/upstream_sync.rs` `S25_external_sequences_exhaust_the_block_split_budget` (197 blocks) |
| S26 | `a7b60c8ad` | 2026-11-10 | api, compress | `7d777bbfe` Reject a too large block in ZSTD_compressSequencesAndLiterals()<br>`918ade2db` zstd.h: state the block size limit of ZSTD_compressSequencesAndLiterals() | ported | `ZSTD_compressSequencesAndLiterals_internal` rejects `block.blockSize > cctx->blockSizeMax` (`externalSequences_invalid`) right after the literal check; `remaining` is now upstream's plain (wrapping) subtraction. Behaviour mostly already: the Rust-only check (a block over 128 KiB fails the final total check) gave the same error; its PARITY_STATUS entry is removed. The limit is `blockSizeMax`, so a block larger than a small pledged size now fails before compression (`audit_round7_capi` cases updated, values from upstream at S35 via `w4_check.c`). Doc comment states the limit. Upstream test ported: `S26_compressSequencesAndLiterals_rejects_a_too_large_block` |
| S27 | `719e52875` | 2026-11-10 | compress | `719e52875` compress: validate repcodes against retained dictionary content | ported | New `ZSTD_checkDictionaryRepCodes`, used by `ZSTD_loadCEntropy`, by `ZSTD_loadZstdDictionary` for CDicts (against the retained window `nextSrc - lowLimit`, at most `(1 << 24) - 2` bytes for short-cache CDicts) and by `ZSTD_resetCCtx_byAttachingCDict` before attaching; new `ZSTD_createCDict_advanced2_internal` forwards errors, so `ZSTD_initLocalDict` reports e.g. `dictionary_corrupted` / `dictionary_wrong` instead of `memory_allocation` (an invalid allocator is `parameter_combination_unsupported`); `ZSTD_createCDict_advanced2` wraps it. Matcher comments updated (fast, dfast, lazy); the lazy matcher's Rust-only literal fallback for out-of-range dictionary repcodes stays as a guard. Output changes only for the newly rejected dictionaries; no hot-loop change. Upstream tests ported: `S27_dictionary_repcodes_beyond_retained_content` (7 of upstream's 72 case/level/slot combinations), `S27_local_dictionary_load_errors`; `test_dictionaryRepcodesAfterOverflow` needs `ZSTD_WINDOW_OVERFLOW_CORRECT_FREQUENTLY` and internal state, not ported. `cctx_load_dictionary_advanced_honors_full_dict_content_type` now expects `dictionary_wrong` (upstream at S35) |
| S28 | `4cf889e60` | 2026-11-10 | compress | `61da23ab4` Enforce literal buffer capacity contract | ported | `ZSTD_compressSequencesAndLiterals` requires `litCapacity - litSize >= 8` (`workSpace_tooSmall`); the port never reads past the literals, the check is upstream's contract. Pinned tests updated to the margin (`compress_sequences_and_literals_requires_literal_capacity_margin`, `compressSequencesAndLiterals_literal_capacity_margin_matches_upstream`, `miri_paths`). Upstream test ported: `S28_compressSequencesAndLiterals_literal_capacity_margin` |
| S29 | `f01fa3ccc` | 2026-11-11 | fileio_asyncio.c | `3ea103de2` Fix overlapping copies in CLI read-buffer coalescing | n/a | async I/O (`fileio_asyncio.c`); the CLI's read buffer (`src/bin/zstd.rs` `compact`) already moves the remaining bytes with `copy_within` (memmove) |
| S30 | `56cb18011` | 2026-11-10 | api, compress | `56cb18011` Reject overflowing CDict workspace sizes | ported | `ZSTD_estimateCDictSize_internal` (checked sum, `memory_allocation` on overflow) shared by `ZSTD_estimateCDictSize_advanced` and `ZSTD_initStaticCDict`. Behaviour already: the estimate used checked arithmetic since the audit rounds, and Rust's constructors take slices, so the claimed sizes upstream rejects before reading cannot reach them (heap CDicts are not workspace-sized). PARITY_STATUS overflow entry narrowed to the 32-bit CCtx/LDM estimates. Upstream test ported: `S30_cdict_workspace_size_overflow` (estimates and static CDicts) |
| S31 | `7d4671262` | 2026-11-11 | api, decompress | `7d4671262` Reject overflowing DDict workspace sizes | ported | `ZSTD_estimateDDictSize` returns the base size for `ZSTD_dlm_byRef` and `memory_allocation` on overflow (was `srcSize_wrong`); `ZSTD_initStaticDDict` checks the estimate for an error. The Rust-only `srcSize_wrong` divergence is removed from PARITY_STATUS. Upstream test ported: `S31_ddict_workspace_size_overflow` |
| S32 | `eb1c85884` | 2026-11-10 | api, decompress | `eb1c85884` Fix static DCtx allocator initialization and dictionary loading | ported | `ZSTD_initDCtx_internal(dctx, customMem)` sets the allocator and `staticSize = 0`; `ZSTD_DCtx_loadDictionary_advanced` rejects a non-empty dictionary on a static DCtx with `memory_allocation` (covers by-reference loads, prefixes and `ZSTD_initDStream_usingDict`). The allocator part was already safe (a static DCtx is a leaked heap context with the default allocator). Upstream test ported: `S32_static_dctx_rejects_internal_ddict` |
| S33 | `7c2b35973` | 2026-10-15 | decompress | `7c2b35973` Drop single-use prefix in ZSTD_DCtx_reset if frame started | ported | `ZSTD_DCtx_reset` with a session reset drops a `ZSTD_use_once` dictionary when a frame was started (`streamStage != zdss_init`), before the parameter reset (the port's order). Rust's owned prefix copy (GH #2) meant no use-after-free, but the stale prefix applied to the next frame. Upstream tests ported: `S33_session_reset_drops_unconsumed_prefix_after_frame_start` |
| S34 | `52dac33ba` | 2026-11-11 | dictBuilder | `52dac33ba` Fix out-of-bounds read in COVER_selectDict shrink loop (#4922) | ported | `COVER_selectDict`: separate `largestDict`, `candidateDict` and `candidateContentSize`; the shrink loop is bounded by the content size and doubles the content size. Before, the port clamped the candidate to the content (no out-of-bounds read) but kept upstream's old progression. Unreachable through the public API (the optimizers force `shrinkDict = 0`). Upstream test ported: `cover.rs` `S34_selectDict_shrink_with_content_below_dictsize_min`. W4 gates: full `parity` (3507 checks), `decparams`, `dicttrain`, `extreme 970000 300`, `capiseq 970000 500 4` 0 failures, `dapiseq` only the known soft error-path classes; `bench --check` ok; `tests/audit_round5.rs` `mt_first_job_with_cdict_keeps_force_max_window` regenerated against `3ff3b8efd` with `w1_r5.c` (Rust matched C at both levels) |
| S35 | `3ff3b8efd` | 2026-11-11 | legacy | `038be8f27` legacy: check the v0.5 litlength header error before its table log | n/a | legacy (v0.5 decoder is not ported) |

#### W5: S36–S46

| Step | Upstream | Date | Area | Commits | Status | Rust commit / note |
|---|---|---|---|---|---|---|
| S36 | `96e0943c5` | 2026-11-11 | decompress | `e6dc2fbee` decompress: Remove stale Clang branch-hint comments | n/a | comments only (stale Clang branch-hint comments in `ZSTD_decodeSequence`); the port never carried them |
| S37 | `07fedcd67` | 2026-11-11 | decompress | `f40479334` lib: report corrupted dictionaries in ZSTD_DCtx_loadDictionary() | ported | New `ZSTD_createDDict_advanced_internal` (allocator check `parameter_combination_unsupported`, initialization errors forwarded), wrapped by `ZSTD_createDDict_advanced`; `ZSTD_DCtx_loadDictionary_advanced` forwards its error, so a corrupted dictionary is `dictionary_corrupted` (was `memory_allocation`). Upstream test ported: `tests/upstream_sync.rs` `S37_load_dictionary_reports_corrupted_dictionary` |
| S38 | `be8784e8f` | 2026-11-11 | api, decompress | `be8784e8f` Clarify bufferless decompression initialization requirements | ported | Doc comments on `ZSTD_decompressContinue` (zstd.h text). Behaviour, with S39: a session reset no longer resets the bufferless state. Audit round 7's `ZSTD_DCtx_resetFrameState` put the stage back to "frame header" (`expected = startingInputLength`) and dropped the history, so `ZSTD_decompressContinue` after a reset started a new frame without `ZSTD_decompressBegin`; it now keeps only the Rust-only release of the literal decoder's DDict handle (Huffman table copied). As upstream (checked with `w5_check.c`), a finished frame then needs a begin (`stage_wrong`) and an interrupted one resumes. PARITY_STATUS entry removed; `DCtx_session_reset_keeps_bufferless_decode_state` (was `..._restores_legacy_...`) and `DCtx_reset_parameters_clears_magicless_format` updated |
| S39 | `a75f1365a` | 2026-11-12 | decompress | `13192827d` Reject ZSTD_decompressContinue() without ZSTD_decompressBegin() | ported | `ZSTD_initDCtx_internal` sets `stage = ZSTDds_getFrameHeaderSize`, `expected = 0`; `ZSTD_decompressContinue` returns `stage_wrong` for that state (new context, finished frame). Rust read no memory there (srcSize 0 after a frame was `srcSize_wrong`); that upstream-misuse PARITY_STATUS entry is removed, and `dapiseq` now also feeds srcSize 0 after a finished frame. Upstream test ported: `S39_decompressContinue_requires_decompressBegin` (plus the reset and stream cases from `w5_check.c`); `initStatic_decompression_variants_construct_ctx_and_ddict` updated (a new context expects 0 bytes) |
| S40 | `5cfc430b0` | 2026-11-12 | compress | `308bfb66d` compress: drop pending stable input when the session is reset<br>`35eb4e691` compress: check pending stable input when compression starts<br>`c55665add` compress: let ZSTD_flushStream() and ZSTD_endStream() resume pending stable input | ported | `308bfb66d` already: the port's session reset cleared `stableIn_notConsumed` (audit rounds); the comment is now upstream's and the PARITY_STATUS note is removed. `35eb4e691` ported: `ZSTD_compressStream2` checks pending stable input before the continue shortcut, so also when the call starts compression, and rejects `ZSTD_c_stableInBuffer` disabled while input is pending (the port silently dropped that input; a different src pointer was already rejected by the Rust-only guard in `ZSTD_compressStream_generic`). `c55665add` (flush/end resume pending input through `inBuffer_forEndFlush`): not portable, Rust keeps no reference to the caller's stable buffer, so `ZSTD_flushStream`/`ZSTD_endStream` keep returning `stabilityCondition_notRespected` (documented divergence, PARITY_STATUS entry updated). Upstream tests ported: `S40_new_session_ignores_pending_stable_input`, `S40_pending_stable_input_is_checked_when_compression_starts`, `S40_endStream_on_pending_stable_input` (asserts the divergence and the `ZSTD_compressStream2` way to finish) |
| S41 | `e34256124` | 2026-11-11 | decompress | `e34256124` decompress: distinguish raw DDicts from empty hash slots | ported | Lookup ending at empty slots, not dictID 0: already (`ZSTD_DDictHashSet_getDDict` matched on `None` since 6a80296, see S1; comment added). The streaming "complete ordinary header only" selection is superseded by S45/S46 and ported in their final shape. Upstream test ported: `S41_multi_ddict_raw_dictionary_id_zero` (with S46's one-shot additions) |
| S42 | `f8936f645` | 2026-11-11 | decompress | `f8936f645` decompress: grow the DDict hash table at the intended load factor | ported | `ZSTD_DDictHashSet_addDDict` grows at `count * 4 >= size * 3` (was the 25% expression). Tests: `S42_multi_ddict_lookup_after_growth` (upstream test, lookup after rehash), `zstd_ddict.rs` `S42_ddict_hash_set_grows_at_the_intended_load_factor` (growth at entry 49; upstream counts allocations, Rust's allocator hooks are never invoked); `ddict_hashset_inserts_replaces_and_expands` now inserts 60 DDicts to reach the growth point |
| S43 | `91f8d02e4` | 2026-11-11 | api, decompress | `91f8d02e4` decompress: clear remaining multi-DDict references | ported | New `ZSTD_clearDDictSet`, used by `ZSTD_DCtx_reset` (parameters), `refDDict(NULL)`, every dictionary/prefix load (S44's final form) and `ZSTD_d_refMultipleDDicts` set to 0 (`ZSTD_freeDCtx`: Rust drop). Rust's shared handles meant no use-after-free, but the stale set kept selecting. Upstream test ported: `S43_multi_ddict_clear_references` (refDDict(NULL) half: S15's unit test); `zstd_ddict.rs` `S43_clearing_the_ddict_set_releases_every_handle` checks that every clearing path releases the context's handles |
| S44 | `b7ea60678` | 2026-11-11 | api, decompress | `b7ea60678` decompress: make local dictionaries and DDict sets mutually exclusive | ported | `ZSTD_DCtx_loadDictionary_advanced` (so also `refPrefix`, `initDStream_usingDict`) discards the DDict set without disabling the mode; `refDDict` already discarded the local dictionary. With S46 this fixes the upstream use-after-free listed in PARITY_STATUS (one-shot with a local dictionary and a set): the entry is removed, as is `dapiseq`'s filter for it (its state tracking now follows S43/S44). Upstream test ported: `S44_multi_ddict_local_dictionary_replacement` (with S45's correction) |
| S45 | `924411448` | 2026-11-11 | api, decompress | `924411448` decompress: require exact multi-DDict matches for nonzero frame IDs | ported | Final shape ported with S46: a missing nonzero dictID is `dictionary_wrong` instead of falling back to the current DDict; ID 0 selects the registered ID-0 DDict or no dictionary; selection only from a complete ordinary frame header, before any dictionary state is installed (one-shot per frame in `ZSTD_decompressMultiFrame_internal`, streaming after the header in `zdss_loadHeader`); `ZSTD_decodeFrameHeader` no longer selects. `dapiseq`'s filter for upstream's old ID-0 fallback is removed. `audit_round7_dapi` `session_reset_keeps_frame_params_for_ddict_selection` pinned the stale-dictID selection; it now decodes with the loaded dictionary (values from `w5_check.c`). Upstream tests ported: `S45_multi_ddict_streaming_frame_selection`, `S45_multi_ddict_strict_dictionary_id_matching`, `S45_multi_ddict_dictionary_free_frames` |
| S46 | `9eabb4c8c` | 2026-11-11 | api, decompress | `9eabb4c8c` decompress: resolve DDict-set entries per frame without a default | ported | `ZSTD_DCtx_getFrameDDict` (replaces `ZSTD_DCtx_selectFrameDDict`) returns the frame's DDict without touching the single-DDict state; with a set, `refDDict` only registers (no default DDict); `ZSTD_decompressDCtx` with a set goes through `ZSTD_decompressMultiFrame{,_internal}` with the new `useDDictSet` argument; explicit-dictionary entry points ignore the set; `ZSTD_decompressStream` uses the frame's DDict on both the single-pass and buffered paths; `ZSTD_getDDict` asserts that no set exists. Selection behaviour matches upstream; the DDicts stay shared copies (GH #2). n/a: NULL-content pointer arithmetic for empty DDicts (Rust uses integer addresses), `traceDictSize` (tracing not ported), the legacy-frame rejection (legacy not ported). Upstream tests ported: `S46_multi_ddict_one_shot_frame_selection`, `..._explicit_dictionary_apis`, `..._prefix_compatibility`, `..._disabling_the_set`, `..._empty_dictionaries`. The old `ZSTD_DCtx_selectFrameDDict` unit test now covers `ZSTD_DCtx_getFrameDDict`. W5 gates: `decparams` 0 failures; `parity` filtered (loaddict, cdict, prefix, level3/level19 nodict, big:l3; 1116 checks) 0 failures; `capiseq 970000 500 4` 0 failures; `dapiseq 970000 1000 4` 0 hard divergences (known soft error-path classes); `DAPISEQ_MISUSE=1 dapiseq 970000 500 4`: upstream's heap is corrupted by the documented misuse class (bufferless calls mixed into a stream in progress; also with the W4 harness), so it ran Rust-only (0 hard divergences) plus the seed ranges upstream survives (300 sequences, 0 hard); `tests/audit_round5.rs` `mt_first_job_with_cdict_keeps_force_max_window` regenerated against `9eabb4c8c` with `w1_r5.c` (Rust matched C at both levels). No new unsafe |

#### W6: S47–S58

| Step | Upstream | Date | Area | Commits | Status | Rust commit / note |
|---|---|---|---|---|---|---|
| S47 | `5a01e8f23` | 2026-11-13 | compress | `5a01e8f23` Fix 32-bit zstdmt round buffer size overflow (#4948) | ported | `ZSTDMT_initCStream_internal` computes the slack/sections/round-buffer totals in `u64` and returns `memory_allocation` when the total does not fit `usize`, before touching the round buffer. Behaviour mostly already: the port used saturating `usize` arithmetic, so on 32-bit the saturated size failed `try_grow` with the same error; now in upstream's shape. Upstream test ported: `tests/upstream_sync.rs` `S47_oversized_round_buffer_fails_cleanly_on_32bit` (no-op on 64-bit as upstream's; run under `cargo +nightly miri test --target i686-unknown-linux-gnu`) |
| S48 | `07490bdc4` | 2026-11-13 | compress | `07490bdc4` Reduce 32-bit zstdmt maximum job size to 256 MB (#4946) | ported | `ZSTDMT_JOBLOG_MAX` 29 -> 28 on 32-bit, so `ZSTDMT_JOBSIZE_MAX` (`1 << ZSTDMT_JOBLOG_MAX`) is 256 MB there; 64-bit unchanged (30, 1 GiB). Tests: `tests/upstream_sync.rs` `S48_mt_job_size_max` (`ZSTD_c_jobSize` bounds and clamping), `zstdmt_compress.rs` `S48_target_job_log_is_capped_at_256MB_on_32bit` (both also run under Miri on i686) |
| S49 | `baaa8ab5d` | 2026-11-12 | fileio.c | `baaa8ab5d` programs: reject incomplete skippable headers in list mode | n/a | `zstd -l` (list mode) is not implemented by `src/bin/zstd.rs` (see S11) |
| S50 | `e6285083f` | 2026-10-17 | zstd.1, zstd.1.md | `e6285083f` man: fix default thread counts for -T#, ZSTD_NBTHREADS and benchmark mode | n/a | man pages |
| S51 | `9948edfbb` | 2026-11-13 | libzstd.mk, Makefile | `ea8db4fa7` build: link the 32-bit targets without -z cet-report=error | n/a | build files |
| S52 | `3813e81fe` | 2026-06-10 | README.md, zstd.1, zstd.1.md, zstdcli.c | `3813e81fe` Document --max large-window decompression | ported | `src/bin/zstd.rs`: `--max` is no longer hidden in the help, with upstream's text "Enable the maximum compression settings.". The rest is man/README text. Decompression with `--max` already raised the window limit (the memory limit follows the `windowLog` that `--max` sets, as upstream's `memLimit`) |
| S53 | `16b63fd43` | 2026-11-13 | README.md | `16b63fd43` update readme wording | n/a | README wording |
| S54 | `66d34c31d` | 2026-04-07 | compress | `66d34c31d` zstd_preSplit: change abs64 name to ZSTD_abs64 | ported | `abs64` renamed `ZSTD_abs64` in `zstd_presplit.rs`; `ccc_mapping.toml` and `FUNCTIONS.md` updated. Output unchanged |
| S55 | `854d1e000` | 2026-11-13 | dibio.c | `854d1e000` programs: reject overflowing dictionary sample counts | n/a | dibio (`--train`) is not implemented by `src/bin/zstd.rs`; the library's `ZDICT_*` entry points take the sample sizes from the caller |
| S56 | `440519767` | 2026-07-23 | benchzstd.c | `440519767` fix result buffer overrun in decode-only benchmark | n/a | benchmark program |
| S57 | `b7a09933c` | 2026-09-30 | benchfn.c | `b7a09933c` benchfn: don't memset a NULL dst buffer of size 0 | n/a | benchmark program |
| S58 | `f2347f44d` | 2026-11-13 | api, compress, decompress | `f2347f44d` Remove deprecated ZSTD_copyCCtx() and ZSTD_copyDCtx() | ported | `ZSTD_copyCCtx`, `ZSTD_copyCCtx_internal` and `ZSTD_copyDCtx` removed from the code, the prelude, `FUNCTIONS.md`, `ccc_mapping.toml`, PARITY_STATUS (two copyCCtx soundness entries; the failed-reset `created` stage note stays) and the API notes. Tests: the copy-only unit tests are removed (`copyDCtx_copies_decoding_state_but_not_streaming_section`, `copy_cctx_keeps_block_input_contiguous`, the copy cases of the prelude reachability test, `audit_round4` `copy_cctx_rejects_source_last_used_multithreaded` and the copyCCtx interrupt of `one_shot_calls_abandon_a_stream_in_progress`); `audit_round2` `copy_cctx_into_small_static_cctx_reports_error` became `reset_of_small_static_cctx_to_larger_params_reports_error` (same failed reset via `ZSTD_compressBegin_advanced`, and the context then refuses to compress); `audit_round5_decoder` `window_limit_is_streaming_only_and_not_copied` keeps its bufferless half as `window_limit_is_streaming_only`. tools/parity: `capiseq` drops its `copyCCtx` op and `dapiseq` its `copyDCtx` op (the two contexts are still switched between); the op rolls shrink accordingly, so seeds from before W6 do not replay. fuzz did not use them. W6 gates: `cargo test --features mt` and `cargo test --release --features cli` pass; clippy (`--features mt`) 30 lib warnings; Miri on i686 passes for `S47_oversized_round_buffer_fails_cleanly_on_32bit`, `S48_mt_job_size_max` and `S48_target_job_log_is_capped_at_256MB_on_32bit`; tools/parity rebuilt against `f2347f44d`: `decparams` and `dicttrain` 0 failures, `parity` filtered to `mt` (33 checks) and `level3` (144 checks) 0 failures, `mtfuzz 970000 100` 0 failures, `capiseq 970000 500 4` 0 failures, `dapiseq 970000 300 4` 0 hard divergences; fuzz builds; `tests/audit_round5.rs` `mt_first_job_with_cdict_keeps_force_max_window` regenerated against `f2347f44d` with `w1_r5.c` (Rust matched C at both levels). No new unsafe |

#### W7: S59–S70

| Step | Upstream | Date | Area | Commits | Status | Rust commit / note |
|---|---|---|---|---|---|---|
| S59 | `64047114e` | 2026-11-13 | api, decompress | `64047114e` decompress: reject unrepresentable decompression bounds | ported | `ZSTD_decompressBound` returns `ZSTD_CONTENTSIZE_ERROR` when adding a frame's bound would reach the reserved values (`decompressedBound >= ZSTD_CONTENTSIZE_ERROR - bound`), plus upstream's `srcSize >= compressedSize` assert. Before, the port saturated at `u64::MAX` (= `ZSTD_CONTENTSIZE_UNKNOWN`) where upstream wrapped; that PARITY_STATUS entry is removed. Doc comment states the limit. Upstream test ported: `tests/upstream_sync.rs` `S59_decompressBound_rejects_unrepresentable_sums` (fails before). The `legacy.c` test and the fuzz-target assertion: n/a (legacy; no fuzz run) |
| S60 | `06e948c68` | 2026-11-13 | decompress | `06e948c68` decompress: preserve history after zero-byte output | ported | `ZSTD_insertBlock`, `ZSTD_decompressBlock` (so `_deprecated`) and `ZSTD_decompressContinue` move `previousDstEnd` only when bytes were inserted or decoded; the Rust-only streaming variants `ZSTD_decompressContinue_into_history` / `_into_prefix` do the same (their pointer `add`s became integer arithmetic). The port's copied history (`historyBuffer`/`stream_dict`) already decoded the following match correctly, so the visible change is the context's history state. Upstream test ported: `tests/upstream_sync.rs` `S60_zero_byte_output_preserves_history` (outputs, passes before and after; an empty slice stands for NULL) and `zstd_decompress.rs` `S60_zero_byte_output_keeps_history_pointers` (upstream's `FUZ_checkDCtxHistory` half) |
| S61 | `2cc947d6a` | 2026-11-13 | legacy | `2cc947d6a` legacy: reject zero match offsets in v0.1 and v0.2 | n/a | legacy (not ported) |
| S62 | `7f02a2899` | 2026-11-15 | util.c | `9776f6d64` programs: strip trailing '\r' from --filelist entries on Windows | n/a | `--filelist` is not implemented by `src/bin/zstd.rs` (Windows-only fix as well) |
| S63 | `5c4b8142b` | 2026-11-13 | fileio.c | `5c4b8142b` programs: verify source file identity after opening | ported | `open_src_file` (`FIO_openSrcFile`): after `File::open`, the opened file's metadata (fstat) is compared with the earlier stat (`UTIL_isSameFileStat`: device and inode; names on Windows, which always match) and a replaced source is refused with `zstd: <name> changed while opening -- ignored` (also `can't stat open file` on an fstat error); the opened file's metadata is then used, so the output gets permissions changed before the open. Upstream test ported: `tests/cli_output_files.rs` `S63_source_identity_is_verified_after_opening` (cli-tests `source-identity.sh`, with the LD_PRELOAD interposer adapted to `open`/`open64`, as Rust does not call `fopen`; Linux with `cc`, fails before). The `file-stat` trace expectations: n/a (no trace output) |
| S64 | `bb1b5e05d` | 2026-11-13 | legacy | `bb1b5e05d` legacy: enforce the decoded block-size limit | n/a | legacy (not ported) |
| S65 | `b60740ed3` | 2026-11-12 | legacy | `b60740ed3` legacy: copy raw literals after their header | n/a | legacy (not ported) |
| S66 | `b20b5bc60` | 2026-11-13 | decompress | `b20b5bc60` decompress: require a Huffman table in forced-X2 literals | already | Upstream's forced-X2 build (`HUF_FORCE_DECOMPRESS_X2`) called the generic `HUF_decompress1X_DCtx_wksp`, whose raw/RLE shortcuts left the literal table unset. The port has no forced-X2 configuration and `ZSTD_decodeLiteralsBlock` always calls the table-reading `HUF_decompress1X1_DCtx_wksp` (`zstd_decompress_block.rs`). Upstream test ported (its default-build controls): `zstd_decompress.rs` `S66_compressed_literals_require_a_huffman_table` (needs the HUF compressor internals) |
| S67 | `8656d43bf` | 2026-11-12 | benchzstd.c | `8656d43bf` programs: bound decode-only benchmark output slices | n/a | benchmark program |
| S68 | `63995ec06` | 2026-11-12 | benchzstd.c | `63995ec06` programs: clarify benchmark result-buffer invariants | n/a | benchmark program |
| S69 | `cbf6ae941` | 2026-11-12 | benchzstd.c | `cbf6ae941` programs: reuse validated benchmark decoded sizes | n/a | benchmark program |
| S70 | `fa7136c49` | 2026-11-13 | common, decompress | `fa7136c49` decompress: avoid NULL and out-of-range pointer arithmetic in the decoder | ported | Index-based in the port, so the C pointer UB had no Rust counterpart; the unsafe code was checked for each pattern (no `sub`/`offset` before a buffer start, no arithmetic on null; the remaining `add`s are base + in-range index). Ported for shape and behaviour: `HUF_initRemainingDStream_fromFast` (`HUF_initRemainingDStream`) uses upstream's distance check and rejects `ip < ilowest`; `HUF_decodeStreamX2{,_bmi2}` use `pLimit`; `ZSTD_totalHistorySize` is a wrapping difference (`ZSTD_wrappedPtrDiff`); the `BIT_reloadDStream` distance compare was already there (comment updated). Behaviour change: an empty DDict has no content, so `ZSTD_copyDDictParameters` leaves `prefixStart`/`virtualStart`/`dictEnd`/`previousDstEnd` unset (`None`, upstream NULL) and `ZSTD_decompressBegin_usingDDict` compares against `None`, so an empty DDict is no longer "cold" for a fresh context (`ddictIsCold` picks the decoder, which the parity traces record). `ZSTD_initStaticDDict` with an empty dictionary and `ZSTD_decompressContinueStream`'s `ZSTD_maybeNullPtrAdd`: already (slices, indices). Upstream test ported: `tests/upstream_sync.rs` `S70_decoder_pointer_boundaries` (library half), `zstd_ddict.rs` `S70_empty_ddict_has_no_history`, `bitstream.rs` `S70_reload_near_start_is_bounded_by_the_distance`, `huf_decompress.rs` `S70_huf_streams_at_minimum_sizes` (X1/X2, 1..=17 symbols, 4 streams with and without the fast loop). W7 gates: `cargo test --features mt` and `cargo test --release --features cli` pass; clippy (`--features mt`) 30 lib warnings; tools/parity rebuilt against `fa7136c49`: `decparams` 0 failures, full `parity` (3507 checks, compressed bytes and decoder traces) 0 failures, `dapiseq 970000 1000 4` 0 hard divergences (the known soft error-path classes); `bench --check BENCH_BASELINE.txt` ok (no ratio above its baseline); Miri (scalar and `+bmi1,+bmi2,+lzcnt`) passes for `S70_huf_streams_at_minimum_sizes`, `S70_reload_near_start_is_bounded_by_the_distance`, `S60_zero_byte_output_keeps_history_pointers`, `S66_compressed_literals_require_a_huffman_table` and upstream_sync `S60_zero_byte_output_preserves_history`, and with `-Zmiri-ignore-leaks` for `S70_empty_ddict_has_no_history` and upstream_sync `S70_decoder_pointer_boundaries` (`ZSTD_initStaticDDict` leaks its DDict by design); `tests/audit_round5.rs` `mt_first_job_with_cdict_keeps_force_max_window` regenerated against `fa7136c49` with `w1_r5.c` (Rust matched C at both levels). No new unsafe (two `ptr::add`s became integer arithmetic) |

#### W8: S71–S80

| Step | Upstream | Date | Area | Commits | Status | Rust commit / note |
|---|---|---|---|---|---|---|
| S71 | `d7e982e93` | 2026-11-16 | legacy | `7f41ad06f` legacy/v0.5: fix streaming regression from the wrap history fix | n/a | legacy (not ported) |
| S72 | `de6359d7e` | 2026-11-16 | legacy | `12864804a` legacy/v0.4: size the streaming output buffer for one extra block | n/a | legacy (not ported) |
| S73 | `56dd53151` | 2026-11-16 | common | `56dd53151` common: fix clang-cl ARM64 build errors, add CI | n/a | `compiler.h` only (`UNUSED_ATTR` for clang-cl, `MEM_STATIC` gets it, AArch64 `PREFETCH_L1/L2` casts) and CI: preprocessor/build changes with no Rust counterpart (the prefetch helpers have no inline asm) |
| S74 | `5f919857d` | 2026-11-02 | decompress | `5f919857d` decompress: check content size on empty last block in streaming | ported | Translated with S75 (same arm). `ZSTD_decompressContinue` `ZSTDds_decodeBlockHeader`: an empty last block checks `decodedSize` against the frame content size (`corruption_detected`), as `ZSTDds_decompressLastBlock` and the one-shot `ZSTD_decompressFrame` already did; the streaming decoder reaches it through `ZSTD_decompressContinue`. Upstream test ported: `tests/upstream_sync.rs` `S74_empty_last_block_underflows_content_size` (superseded upstream by S75's test, kept as the minimal case) |
| S75 | `24a1aff15` | 2026-11-16 | decompress | `24a1aff15` decompress: complete empty-block validation and tracing | ported | Same arm: a block header with size 0 that is not raw returns `corruption_detected` (in practice a compressed block with no payload; RLE always has size 1), as the one-shot decoder (`srcSize < MIN_CBLOCK_SIZE`) already did. The `ZSTD_DCtx_trace_end` call for an empty last raw block without a checksum is added for shape (no-op, no tracing in the port). `processedCSize` (trace-only, trivial so ported): `ZSTD_decodeFrameHeader` no longer adds `headerSize`, `ZSTD_decompressStream` sets `processedCSize = lhSize` after decoding the header; unit test `zstd_decompress.rs` (`ZSTD_decodeFrameHeader` dictID test) now expects 0. Upstream test ported: `tests/upstream_sync.rs` `S75_frame_completion` (`FUZ_testFrameCompletion`: 9 tails x FCS {none, 4, 5, 6} x checksum {none, ok, bad, ignored} x 6 APIs, without the trace assertions; the buffered-streaming FCS=4 case reports `dstSize_tooSmall` as upstream) |
| S76 | `756e62a9c` | 2026-11-17 | legacy | `1496cdf85` legacy/v0.2, v0.3: stop truncating the offset bound to 32 bits | n/a | legacy (not ported) |
| S77 | `c0523aa5f` | 2026-11-13 | decompress | `c0523aa5f` decompress: fix streaming split frame header issue | ported | `ZSTD_decompressStream` `zdss_loadHeader`: `headerFromThisCall = ip - istart == lhSize` (computed on each entry of the stage, as C re-enters the case after loading the header) gates the single-pass shortcut, so a header split across calls no longer lets the shortcut decode from the middle of the frame. The NULL guard is implied by slices; the legacy half is n/a. Upstream test ported: `tests/upstream_sync.rs` `S77_stream_split_frame_header` (`test_decompressStreamSplitHeader`: every split point of `embeddedFrame`, `embeddedLegacy` and a 257-byte level 1 frame) |
| S78 | `7ecc5bea9` | 2026-11-17 | compress | `7ecc5bea9` Check pledged src size in multithreaded streaming compression (#4931) | ported | Decision: follow upstream. `ZSTD_compressStream2` (MT branch, `ZSTD_compressStream2_internal`) checks the pledged size before input is handed to ZSTDMT (counting `stableIn_notConsumed`, before its rewind) unless `ZSTDMT_isFrameEnded`, and returns `srcSize_wrong` without a reset; the Rust-only post-check (which reset the session after consuming input) is removed, and the `flushMin == 0` path gets upstream's debug assert. New `ZSTDMT_isFrameEnded` (FUNCTIONS.md, ccc_mapping.toml). `ZSTDMT_compressStream_generic`: no input is loaded once `frameEnded`, and leftover input no longer forces a nonzero return once the frame has ended, so the frame completes and the input stays for the next frame. Upstream test ported: `tests/upstream_sync.rs` `S78_mt_pledged_src_size` (zstreamtest MT block: too large, the 3 "new input while flushing the end of a frame" variants, too small with `cSize == 0`, exact; it failed before the port). `tests/audit_round7_mtdict.rs` `mt_rejects_mismatched_pledges_across_jobs` resets the session between its pledges. PARITY_STATUS MT pledged-size entry removed; `tools/parity` `mtfuzz` no longer exempts wrong pledges rejected only by Rust. CLI test `mt-stream-size.sh`: n/a (no `--stream-size`) |
| S79 | `cfd06da02` | 2026-11-17 | compress | `cfd06da02` compress: fix dictionary IDs near UINT32_MAX on 32-bit builds (#4976) | ported | `ZSTD_loadZstdDictionary` / `ZSTD_compress_insertDictionary` return 0 or an error and report the ID through `dictIDPtr: &mut u32` (set to 0 first in insertDictionary); `ZSTD_compressBegin_internal` and `ZSTD_initCDict_internal` take it from there. 64-bit output unchanged. Upstream test ported: `tests/upstream_sync.rs` `S79_dictionary_ids_in_the_error_range` (IDs {1, 0x7FFFFFFF, 0x80000000, 0xFFFFFF88, 0xFFFFFF89, 0xFFFFFFFF} x `ZSTD_compress_usingDict` / CDict / `ZSTD_CCtx_loadDictionary`), run under Miri with `--target i686-unknown-linux-gnu` (passes). That Miri run found a pre-existing 32-bit bug in `ZSTD_compressBlock_doubleFast_dictMatchState_generic`: the short dictionary-match check computed `match_pos + 4` on a wrapped position (an empty hash slot whose tag matched, index below the dictionary base) and overflowed (debug panic; in release the wrap could read a wrong dictionary position where upstream rejects the index with `dictMatchIndexS > dictStartIndex`). It now checks `match_pos < dictEnd` first, as the long-match checks already did; 64-bit output is unchanged |
| S80 | `98e7b6ac7` | 2026-11-17 | compress | `98e7b6ac7` compress: fix target-block bounds check | ported | Decision: follow upstream. `zstd_compress_superblock.rs`: `ZSTD_compressSubBlock_literal` (RLE `dstSize < 4`, `dstSize < lhSize`, `hufDesSize` larger than the room), `ZSTD_compressSubBlock_sequences` (`fseTablesSize`) and `ZSTD_compressSubBlock` (`dstCapacity < ZSTD_blockHeaderSize`) return `dstSize_tooSmall` where the port returned 0 (not compressible); `op` advances after the checks as upstream. Upstream test ported: `tests/upstream_sync.rs` `S80_targetCBlockSize_dst_capacity`; in addition, the result (error or size + XXH64 of the frame) for every capacity 0..=bound of both sizes is identical to C at `98e7b6ac7` (9654 capacities, `w8_check.c`). Superblock unit tests pinned to 0 now expect `dstSize_tooSmall`. PARITY_STATUS targetCBlockSize heap-overflow entry and `tools/parity` `capiseq`'s workaround (unbounded capacity with targetCBlockSize) removed. W8 gates: `cargo test --features mt` and `cargo test --release --features cli` pass (one earlier CLI run hung in `cli_parity` `mixed_zstd_and_gzip_members_decode_like_upstream` while the shared machine's pipe-page limit gave new pipes 4 KB buffers: the harness writes all stdin before reading and our CLI writes its output before reading all input, which deadlocks with 4 KB pipes, unlike upstream's blocking `fread`; independent of W8, passes with 64 KB pipes); clippy (`--features mt`) 30 lib warnings; tools/parity rebuilt against `98e7b6ac7`: `decparams` 0 failures, full `parity` (3507 checks, compressed bytes and decoder traces) 0 failures, `capiseq 970000 500 4` 0 failures (now with small capacities under targetCBlockSize), `mtfuzz 970000 100` 0 failures (wrong pledges now fail on both sides), `dapiseq 970000 1000 4` 0 hard divergences (the known soft error-path classes); `bench --check BENCH_BASELINE.txt` ok (one noisy `compress_l9` flag reproduced on the pre-W8 code too); Miri passes for upstream_sync `S79_dictionary_ids_in_the_error_range` (`--target i686-unknown-linux-gnu`), `S74_empty_last_block_underflows_content_size`, `S77_stream_split_frame_header` and `S75_frame_completion` (a Miri subset); `tests/audit_round5.rs` `mt_first_job_with_cdict_keeps_force_max_window` regenerated against `98e7b6ac7` with `w1_r5.c` (Rust matched C at both levels). No new unsafe |

#### W9: S81–S90

| Step | Upstream | Date | Area | Commits | Status | Rust commit / note |
|---|---|---|---|---|---|---|
| S81 | `7763ed3a6` | 2026-11-18 | legacy | `7763ed3a6` Merge pull request #4680 from evilgensec/fix-zstd-v01-offset-check | n/a | |
| S82 | `ae0791674` | 2026-11-16 | api, decompress | `ae0791674` decompress: reset streaming session in one-shot APIs, document prefix lifetime | todo | |
| S83 | `e41dea515` | 2026-11-18 | legacy | `342f7e408` legacy: drop the offset checks against pointer addresses in v0.1-v0.3 | n/a | |
| S84 | `f148665f9` | 2026-11-02 | util.c | `f148665f9` util: compare file identity in UTIL_isSameFile on Windows | todo | |
| S85 | `779f7338b` | 2026-11-18 | fileio.c, fileio.h, zstd.1.md | `779f7338b` Fail on output filename collisions before processing (#4974) | todo | |
| S86 | `35f14d320` | 2026-11-16 | compress | `35f14d320` Fix optimal-parser dictionary frequency initialization | todo | |
| S87 | `47dc19bfd` | 2026-11-18 | compress | `47dc19bfd` Fix sequence length overflow in ZSTD_compressSequences | todo | |
| S88 | `56b0b168b` | 2026-11-18 | decompress | `56b0b168b` decompress: exclude formatted DDict headers from match history | todo | |
| S89 | `efd56a380` | 2026-11-19 | fileio.c | `41e64e53a` programs: only remove the source file --rm just processed | todo | |
| S90 | `7141f247e` | 2026-11-18 | compress | `7141f247e` Fix SVE2 histogram counter overflow | todo | |

#### W10: S91–S111

| Step | Upstream | Date | Area | Commits | Status | Rust commit / note |
|---|---|---|---|---|---|---|
| S91 | `33e4fb9c0` | 2026-11-18 | dll | `33e4fb9c0` Copy lib file and add ci | n/a | |
| S92 | `78ddee1b4` | 2026-11-18 | dll | `78ddee1b4` Fix windows package example build error | n/a | |
| S93 | `1658a42d7` | 2026-11-19 | fileio.c | `4fd7ff9b2` programs: only remove the output file a failed operation created | todo | |
| S94 | `c6415ed16` | 2026-11-20 | compress | `c6415ed16` compress: check ZSTD_writeFrameHeader error in ZSTD_compressSequences | todo | |
| S95 | `0b9c8641c` | 2026-11-09 | fileio.c | `0b9c8641c` Fix type casting for contentChecksumFlag | todo | |
| S96 | `03e6c9ffe` | 2026-11-20 | fileio.c | `03e6c9ffe` fileio: define LZ4F_contentChecksum_t for lz4 <= v1.6.0 | todo | |
| S97 | `44b5d31ba` | 2026-11-20 | fileio.c | `44b5d31ba` fileio: honor --check in lz4 frames | todo | |
| S98 | `1fe007c2d` | 2026-11-20 | compress | `1fe007c2d` compress: exclude long lengths at a sequence chunk's end | todo | |
| S99 | `cf2bae0bf` | 2026-11-20 | compress | `cf2bae0bf` compress: preserve the reset LDM gear hash | todo | |
| S100 | `20e37a702` | 2026-11-20 | util.c, util.h | `20e37a702` programs: add directory-relative file helpers | todo | |
| S101 | `dca70ea1c` | 2026-11-20 | fileio.c | `dca70ea1c` programs: keep file handling consistent across directory renames | todo | |
| S102 | `2f5bb3951` | 2026-11-10 | zstdcli.c | `2f5bb3951` cli: fix --memlimit-decompress= argument parsing | todo | |
| S103 | `18e2fe4d1` | 2026-11-04 | fileio.c | `18e2fe4d1` fileio: don't call FIO_highbit64(0) for an empty --patch-from source | todo | |
| S104 | `d1b607918` | 2026-11-17 | zstdcli.c | `d1b607918` cli: clamp --adapt=min= and max= to the supported levels | todo | |
| S105 | `2b72723ac` | 2026-11-20 | zstdcli.c | `2b72723ac` cli: clamp --adapt bounds before comparing them | todo | |
| S106 | `b4875c86e` | 2026-11-20 | zstdcli.c | `b4875c86e` cli: reject --adapt bounds beyond int | todo | |
| S107 | `6db854ca3` | 2026-11-14 | zstdgrep, zstdgrep.1, zstdgrep.1.md | `6db854ca3` zstdgrep: exit 0 when any of several files matches | n/a | |
| S108 | `2b9c78315` | 2026-11-20 | compress | `2b9c78315` compress: protect MT ring input with external prefixes | todo | |
| S109 | `b1063773c` | 2026-11-23 | api | `b1063773c` api: move frame header and advanced dictionary loaders to stable | check | |
| S110 | `0c9d29753` | 2026-11-06 | decompress | `0c9d29753` decompress: prevent stale literal leaks after output buffer wraps | todo | |
| S111 | `01ddf4c41` | 2026-11-23 | zstd.1, zstdgrep.1, zstdless.1 | `01ddf4c41` docs: update man pages | n/a | |

### Phase 2: S112–S199, security fixes only

| Step | Upstream | Date | Area | Commits | Status | Rust commit / note |
|---|---|---|---|---|---|---|
| S112 | `439044eeb` | 2026-11-21 | zstd.1, zstd.1.md, zstdcli.c | `439044eeb` cli: - still means standard input after -- | deferred | |
| S113 | `2d91690fb` | 2026-11-21 | zstdless | `2d91690fb` zstdless: pass file names to zstd after -- | n/a | |
| S114 | `bbcc6389c` | 2026-11-23 | api | `bbcc6389c` doc: decompression may use the whole dst buffer as workspace | deferred | |
| S115 | `230eede35` | 2026-10-04 | common | `230eede35` Fix MSVC x86 prefetch architecture check | deferred | |
| S116 | `28c9bdb01` | 2026-11-24 | Makefile, README.md | `28c9bdb01` lib/Makefile: fix MinGW installation issues (#4441) | n/a | |
| S117 | `b022b64ea` | 2026-09-16 | api, deprecated | `b022b64ea` headers: fix GCC version checks for deprecation messages | deferred | |
| S118 | `e50cdb0d4` | 2026-11-10 | decompress | `e50cdb0d4` Store FSE statePtr and force-inline ZSTD_initFseState | deferred | |
| S119 | `9a576818d` | 2026-11-30 | compress | `9a576818d` Fix AArch64 Neon C++ narrowing in sequence conversion | deferred | |
| S120 | `ead87912d` | 2026-11-25 | dibio.c, dibio.h, README.md, zstd.1, zstd.1.md, zstdcli.c | `ead87912d` cli: --raw-dict saves a raw dictionary | deferred | |
| S121 | `9e8dde20a` | 2026-11-25 | README.md, zstd.1, zstd.1.md, zstdcli.c | `9e8dde20a` cli: ZSTD_MEMORY sets the default memory limit | deferred | |
| S122 | `4903dfb42` | 2026-11-25 | README.md, zstdcli.c | `4903dfb42` cli: -M# is in bytes, not megabytes | deferred | |
| S123 | `769239558` | 2026-11-16 | zstdcli.c | `769239558` cli: allow symlink input when reading to stdout | deferred | |
| S124 | `42f1caa91` | 2026-11-25 | zstd.1.md, zstdcli.c | `42f1caa91` Keep symlink filter for -r, add -r test coverage, update docs | deferred | |
| S125 | `7d2b066ca` | 2026-11-30 | zstd.1.md | `7d2b066ca` Update man page | n/a | |
| S126 | `397e33c27` | 2026-10-15 | zstd.1.md | `397e33c27` docs: clarify --fast level bounds and selection | n/a | |
| S127 | `fc6f0e9f3` | 2026-08-19 | api, compress | `fc6f0e9f3` Make opt-in option ZSTD_c_deterministicRefPrefix apply to ZSTD_createCDict_byReferenc | deferred | |
| S128 | `0da59039d` | 2026-11-13 | compress | `0da59039d` Optimze compress, use fake index instead of fake address. | deferred | |
| S129 | `a0f279f53` | 2026-12-01 | util.c | `a0f279f53` util: strip trailing '/' in convertPathnameToDirName() | deferred | |
| S130 | `d395b7486` | 2026-11-04 | decompress | `d395b7486` decompress: return 0 from ZSTD_getDictID_fromFrame() for skippable frames | **security** (correctness) | |
| S131 | `a6e4045a4` | 2026-11-30 | api | `a6e4045a4` Document compatibility and determinism guarantees in zstd.h | deferred | |
| S132 | `f338caecb` | 2026-12-02 | zstd.1.md | `f338caecb` man: document --progress | n/a | |
| S133 | `f8ebfae68` | 2026-06-05 | util.c | `f8ebfae68` Fix hang on cyclic symlinks with -r -f | **security** (CLI: hang) | |
| S134 | `2da2b9c8c` | 2026-11-26 | fileio.c | `2da2b9c8c` cli: don't pre-split blocks with --patch-from | deferred | |
| S135 | `965a3aa14` | 2026-11-26 | api | `965a3aa14` lib: hide ZSTD_isDeterministicBuild() with the experimental API | deferred | |
| S136 | `a7d94d256` | 2026-11-24 | api | `a7d94d256` swift: expose the static-only API in the libzstd module | deferred | |
| S137 | `230880794` | 2026-11-20 | util.c | `230880794` programs: consolidate recursive filename-list construction | deferred | |
| S138 | `75f39ebe3` | 2026-11-23 | util.c | `75f39ebe3` programs: skip non-regular files found during -r recursion | deferred | |
| S139 | `3a82fd581` | 2026-12-03 | util.c, util.h, zstdcli.c | `3a82fd581` programs: report non-regular files skipped by -r in the exit code | deferred | |
| S140 | `12192f820` | 2026-11-20 | util.c, util.h | `12192f820` programs: retain file identities during recursive expansion | deferred | |
| S141 | `3a66c73e9` | 2026-11-20 | fileio.c, fileio.h, zstdcli.c | `3a66c73e9` programs: check recursive inputs when opening | **security** (CLI: file identity) | |
| S142 | `b59b23fe4` | 2026-12-03 | util.c | `b59b23fe4` programs: simplify the identity-table growth checks | deferred | |
| S143 | `1282daee6` | 2026-12-03 | util.c, util.h, zstdcli.c | `1282daee6` programs: skip recursive entries that cannot be stat()-ed | **security** (CLI) | |
| S144 | `42aeb1f5b` | 2026-12-03 | util.c | `42aeb1f5b` cli: fix a heap read with --output-dir-mirror=/ | **security** (CLI: heap read) | |
| S145 | `2737692a9` | 2026-11-30 | dictBuilder | `2737692a9` dictBuilder: keep dictionary content suffix on finalize truncation | **security** (dict builder) | |
| S146 | `8fe7ad923` | 2026-12-03 | fileio.c, util.c, util.h | `8fe7ad923` programs: check recursive inputs on Windows too | deferred | |
| S147 | `b9e790798` | 2026-12-03 | fileio.c | `b9e790798` programs: bind output directories before opening inputs | **security** (CLI: file identity) | |
| S148 | `2fbcab63d` | 2026-11-20 | zstdgrep, zstdgrep.1, zstdgrep.1.md | `2fbcab63d` zstdgrep: rewrite, to parse options as grep does | n/a | |
| S149 | `539a64c42` | 2026-10-09 | api, decompress | `539a64c42` decompress: return the skippable header size from ZSTD_frameHeaderSize() | **security** (API) | |
| S150 | `f9c899e04` | 2026-12-03 | fileio.c, util.c, util.h | `f9c899e04` programs: report output-directory lookup errors | **security** (CLI) | |
| S151 | `2270c8ce5` | 2026-12-04 | fileio.c, util.c, util.h | `2270c8ce5` programs: check file identities on Windows when opening and removing | **security** (CLI (Windows)) | |
| S152 | `1801af5a2` | 2026-12-04 | api | `1801af5a2` manual: list error codes from zstd_errors.h | deferred | |
| S153 | `9f432920b` | 2026-11-26 | decompress | `9f432920b` decompress: keep prevOffset in local scalars in ZSTD_decodeSequence | deferred | |
| S154 | `9c4a5eab7` | 2026-12-03 | common, compress, decompress | `9c4a5eab7` huf: limit Huffman codes in frames to 11 bits, as the Zstandard format requires | **security** (format compliance; changes compressed output: decide) | |
| S155 | `5e8fa6177` | 2026-12-07 | decompress | `f6ec32585` decompress: require Huffman streams to be exactly consumed | **security** (validation) | |
| S156 | `b5645df97` | 2026-12-07 | decompress | `d5cd7f28b` decompress: check block compressed size against Block_Maximum_Size in one-shot | **security** (validation) | |
| S157 | `d1296a2bb` | 2026-12-07 | common | `d8bd91a27` common: reject FSE table descriptions with a single symbol | **security** (validation) | |
| S158 | `da7c19884` | 2026-12-07 | api | `9238c019a` doc: allow raw content dictionaries smaller than 8 bytes | deferred | |
| S159 | `340e1c5f0` | 2026-12-09 | dibio.c | `340e1c5f0` dibio: fix unsigned underflow in DiB_findMaxMem, guard nbSamples overflow (#4708) | **security** (CLI dibio: underflow) | |
| S160 | `7c1d37c3b` | 2026-12-09 | dictBuilder | `7c1d37c3b` fix(dictBuilder): keep dictItem slot index valid across the merge fixpoint (#4724) | **security** (dict builder: memory) | |
| S161 | `53a5d56c4` | 2026-12-08 | common | `53a5d56c4` compiler: make TARGET_ATTRIBUTE and LIKELY/UNLIKELY capability checks consistent unde | deferred | |
| S162 | `557458318` | 2026-11-23 | dll | `557458318` build_package: copy libzstd.lib and preserve zstd.dll for CMake package | n/a | |
| S163 | `52b43d1fd` | 2026-12-08 | dll | `52b43d1fd` make win-arm64 DLL and lib match win32/win64 | n/a | |
| S164 | `38853a77c` | 2026-12-09 | decompress | `38853a77c` decompress: accept skippable frames with Frame_Size >= 0xFFFFFFF8 (#4966) | **security** (format compliance) | |
| S165 | `8e67f08ca` | 2026-10-01 | decompress | `8e67f08ca` decompress: decode legacy frames whose header is split across calls | deferred | |
| S166 | `a815f31b8` | 2026-12-10 | common, compress | `a815f31b8` lib: add restrict qualifiers to row match finder (#4867) | deferred | |
| S167 | `fc21513f4` | 2026-12-09 | api, compress, decompress | `d470a4592` Reject a Frame_Content_Size of 2^64-2 or 2^64-1 | **security** (validation) | |
| S168 | `ec54f30ac` | 2026-11-27 | compress | `ec54f30ac` compress: reset the sequence collector in ZSTD_generateSequences() | **security** (correctness) | |
| S169 | `e72c172d6` | 2026-07-09 | common, libzstd.mk | `e72c172d6` common: add APX (Intel Advanced Performance Extensions) detection and target attribut | n/a | |
| S170 | `75f082cde` | 2026-11-17 | common, libzstd.mk | `75f082cde` build: detect assembler support for APX | n/a | |
| S171 | `2670b9d2b` | 2026-07-09 | common | `2670b9d2b` common: add HUF_flags_apxf flag | n/a | |
| S172 | `ae354200e` | 2026-11-17 | decompress | `ae354200e` huf: add APX versions of the 4X1 and 4X2 fast asm loops | n/a | |
| S173 | `40cafd54f` | 2026-07-09 | common, decompress | `40cafd54f` decompress: add APX dynamic dispatch for sequence decoding | n/a | |
| S174 | `a1afcaade` | 2026-11-24 | api, compress | `a1afcaade` compress: reset streaming session in one-shot APIs | **security** (correctness) | |
| S175 | `4a4124a21` | 2026-12-10 | compress | `4a4124a21` compress: replace redundant cctx NULL checks with asserts | deferred | |
| S176 | `caf525e49` | 2026-12-14 | compress | `caf525e49` zstdmt: switch rsyncable mode to the LDM gear hash (#5146) | deferred | |
| S177 | `a0391b6fd` | 2026-11-18 | fileio.c | `a0391b6fd` programs: keep `zstd -l` DictID at 0 after a dictionary ID mismatch | deferred | |
| S178 | `b8272f6fc` | 2026-12-04 | decompress, README.md | `b8272f6fc` decompress: remove split literals | deferred | |
| S179 | `1031dc53f` | 2026-12-08 | decompress | `1031dc53f` decompress: replace virtualStart with extDictSize | deferred | |
| S180 | `7b12d679f` | 2026-12-04 | decompress | `7b12d679f` decompress: cap the block output space instead of passing a streaming flag | deferred | |
| S181 | `cca3dffe8` | 2026-12-04 | decompress | `cca3dffe8` decompress: let the decoder write blockSizeMax + 2 * WILDCOPY_OVERLENGTH | deferred | |
| S182 | `fbd1c876c` | 2026-12-04 | common, decompress | `fbd1c876c` decompress: add a call-free fast sequence decoding loop | deferred | |
| S183 | `3df9f4d4b` | 2026-12-07 | decompress | `3df9f4d4b` decompress: store large literals at the end of dst, shrink litBuffer to 4KB | deferred | |
| S184 | `711dc1565` | 2026-12-14 | benchfn.c, benchfn.h, benchzstd.c, benchzstd.h, zstd.1.md, zstdcli.c | `711dc1565` cli: add --perf-counters to benchmark mode (Linux perf_event_open) | deferred | |
| S185 | `f7219934b` | 2026-12-07 | api, compress, zstd.1.md | `f7219934b` Cap hashLog and ldmHashLog on 32-bit so table sizes fit in size_t | **security** (32-bit overflow) | |
| S186 | `92ab1b09c` | 2026-12-06 | compress | `92ab1b09c` compress: validate sequences before converting their offsets | **security** (validation) | |
| S187 | `b092c919a` | 2026-12-14 | compress | `b092c919a` compress: also reject zero offset and cap offsetBound in ZSTD_validateSequence() | **security** (validation) | |
| S188 | `2a83dc5cd` | 2026-12-08 | fileio.c | `2a83dc5cd` cli: catch --output-dir-flat collisions on Windows that differ in case or use / | deferred | |
| S189 | `6735d686c` | 2026-03-31 | BUCK, common, compress, legacy, README.md | `6735d686c` Fix typos | deferred | |
| S190 | `99e319817` | 2026-12-15 | common | `99e319817` [bitstream] Clamp limitPtr to the container size | **security** (UB) | |
| S191 | `8a31a7849` | 2026-09-06 | dictBuilder, README.md | `8a31a7849` dictBuilder: sort COVER dmers with a multi-key quicksort | deferred | |
| S192 | `c858aa3ed` | 2026-11-10 | common | `c858aa3ed` common: remove leftovers of the qsort_r dispatch | deferred | |
| S193 | `b8ec98084` | 2026-12-16 | decompress | `b8ec98084` decompress: avoid forming an out-of-bounds pointer in ZSTD_loadDEntropy() | **security** (UB) | |
| S194 | `631d986d3` | 2026-12-16 | decompress | `631d986d3` decompress: remove obsolete invalid dst check | deferred | |
| S195 | `929d86c5c` | 2026-12-16 | dictBuilder | `8fd1b8163` dictBuilder: prevent shift UB and allocation overflow in COVER_map_init | **security** (UB / alloc overflow) | |
| S196 | `8c24c160a` | 2026-12-16 | common, decompress | `8c24c160a` huf: reject weights tables naming symbols beyond the maximum weight | **security** (validation) | |
| S197 | `b65d2f634` | 2026-12-16 | decompress | `e632f3e18` decompress: enforce windowLogMax before the single-pass shortcut | **security** (memory limit) | |
| S198 | `da39a838e` | 2026-12-16 | common | `da39a838e` decompress: Validate FSE_readNCount does not read past end | **security** (OOB read) | |
| S199 | `5a241e625` | 2026-12-16 | common | `5a241e625` decompress: HUF_readStats defensive changes | **security** (validation) | |
