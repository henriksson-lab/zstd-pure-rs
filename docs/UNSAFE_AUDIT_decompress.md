# Unsafe audit: `src/decompress/*` and `src/common/*` (round 10)

A block-by-block pass over every `unsafe` block, `unsafe fn` and
`unsafe impl` in the decoder and the shared primitives. For each one: the
precondition it relies on, where that precondition is established (traced up
to the public API), and a verdict for all inputs safe code can produce.
Line numbers refer to the round 10 working tree.

## Summary

| | count |
|---|---|
| `unsafe` blocks, production | 74 (also 74 before the round: 3 replaced by safe code, 3 added at call sites of a function that became `unsafe fn`) |
| `unsafe fn`, production | 33 (32 before: `ZSTD_decompressSequencesLong_body_impl` became `unsafe`) |
| `unsafe impl` (`Send`/`Sync`/other) | 0 in the decoder and shared primitives |
| `unsafe` blocks in `#[cfg(test)]` code | 18 (Arc/Box round trips through `*mut c_void` in `pool.rs`/`threading.rs`, `u64`-to-byte views for static-context tests, direct calls of raw helpers in tests) |

Verdicts over the 107 production items:

| verdict | blocks | fns |
|---|---|---|
| sound, already documented (`D`) | 13 | 2 |
| sound, `SAFETY:` / `# Safety` added in this round (`A`) | 52 | 29 |
| sound under a crate-internal contract, contract documented in this round (`C`) | 4 | 1 |
| site of an unsound safe API (D1-D3), fixed in this round (`F`) | 5 | 1 |

Plus three blocks removed by the fixes (the two `BIT_flushBits{,Fast}`
stores of D4, now safe code, and the `set_basic` table copy).

No defect is reachable through the public API: in each case the only
production caller passes arguments that satisfy the unchecked precondition.
They were nevertheless real soundness bugs of crate-internal *safe*
functions (safe code inside the crate could trigger UB), proven with Miri.

## Defects found and fixed

| id | where | defect | proof (before the fix) | fix |
|---|---|---|---|---|
| D1 | `zstd_decompress_block.rs:250` `ZSTD_overlapCopy8` (safe `pub fn`) | 8-byte unchecked store at `op`; `ip <= op` and `op + 8 <= buf.len()` only `debug_assert`ed | `cargo +nightly miri test --release --lib r10_overlap_copy8_rejects_out_of_range_op`: "attempting to access 8 bytes, but got alloc+0x4 which is only 4 bytes from the end of the allocation" at line 287 | hard `assert!` of the contract (one compare per call; the only caller always satisfies it) |
| D2 | `ZSTD_decompressSequences_body`, `_withLongOffset`, `_body_bmi2` (safe) | `litSize` passed on as the readable length of `litBuf` unchecked; the literal copies read past `litBuf` | `cargo +nightly miri test --lib r10_sequences_body_lit_size_beyond_lit_buf`: UB at the tail `copy_nonoverlapping` (60 bytes past a 4-byte buffer) | clamp to `litBuf.len()`, as `ZSTD_decompressSequencesLong_body_impl` already did |
| D3 | `ZSTD_decompressSequencesLong_body_impl<const BMI2>` (safe fn) | the `<true>` instance calls the `#[target_feature(enable = "bmi1,bmi2,lzcnt")]` `ZSTD_decodeSequence_bmi2` with no CPU check | `cargo +nightly miri test --lib r10_long_body_bmi2_from_safe_code`: "Undefined Behavior: calling a function that requires unavailable target features: bmi1, bmi2, lzcnt" | now `unsafe fn` with `# Safety`; both production call sites already detect the features first (now under documented `unsafe` blocks) |
| D4 | `common/bitstream.rs` `BIT_flushBits{,Fast}` / `BIT_initCStream` (safe) | unchecked 8-byte store at `ptr <= endPtr`; `endPtr` derived from the `dstCapacity` argument (not the slice length), and a failed init (buffer < 8 bytes) still allowed a flush | `cargo +nightly miri test --release --lib r10_init_cstream_capacity_beyond_buffer`: out-of-bounds 8-byte write at bitstream.rs:121 | store replaced by safe `BIT_storeContainer` (`get_mut` + `copy_from_slice`, skips the store of a failed stream whose output is discarded anyway); `dstCapacity` clamped to the slice length |
| H1 | split-literal bodies, `zstd_decompress_block.rs` tail of `ZSTD_decompressSequences_bodySplitLitBuffer_raw_impl` and `ZSTD_decompressSequencesLong_bodySplitLitBuffer_impl` | `litSize - lit_dst_len - extraPtr` unchecked: a short `litSize` wraps into a huge copy length | dead code (`ZSTD_allocateLiteralsBuffer` never selects `ZSTD_split`), shown by unit test `r10_split_lit_tail_rejects_short_lit_size` (debug: overflow panic) | checked subtraction, bounded by `lit_extra.len()`, else `CorruptionDetected` |

Also replaced by safe code: the `set_basic` default-table copy in
`ZSTD_buildSeqTable` (`ptr::copy_nonoverlapping` of two disjoint borrows ->
`copy_from_slice`).

Regression tests: unit module `audit_round10_unsafe` in
`zstd_decompress_block.rs` (D1, D2, D3, H1), `r10_init_cstream_capacity_beyond_buffer`
in `bitstream.rs` (D4), and public-API Miri targets in
`tests/audit_round10_unsafe.rs` (DDict prefetch decoder with literals in and
out of `dst`, block API with dictionary history, streaming into the history
buffer with a dictionary, compression into every too-small buffer).

## Shared contracts

**FSE decode-table invariant** (documented on `ZSTD_decodeSequence`). Each
sequence table slice holds at least `1 + (1 << tableLog)` entries
(`tableLog` = header in slot 0) and every entry `e` in `1..=1 << tableLog`
has `e.nextState + (1 << e.nbBits) <= 1 << tableLog`. Then a state set by
`ZSTD_initFseState` (`BIT_readBits(tableLog)`) and advanced by
`nextState + BIT_readBits(nbBits)` stays below `1 << tableLog` on any input,
because `BIT_readBits` masks to `nbBits` even when the stream is overread.
Established by: `ZSTD_buildFSETable` (asserts its inputs: counts sum to
`tableSize`, so the odd-step spread writes every cell with a symbol `<
maxSV1`, and `nextState in [n, 2n)` gives the bound), `ZSTD_buildSeqTable_rle`
(tableLog 0), the static default tables, and a zeroed `ZSTD_DCtx` table
(tableLog 0). The decoder passes only `active_*_table_from(...)`, which
trims a context table to exactly `1 + (1 << tableLog)`; DDict tables are
copied whole. Only `ZSTD_buildFSETable` writes headers. Crate-internal:
the safe sequence-body wrappers accept table slices and rely on callers
passing tables from these builders (all callers do; validating every entry
per block would cost O(1536) per block).

**Literal-pointer contract** (`# Safety` of `ZSTD_execSequence_rawLit`).
`lit_base` is readable for `lit_len_total` bytes that do not overlap the
`dst` slice and are not invalidated by writes through it: a separate
allocation, or bytes after `dst`'s end in the same buffer with both derived
from one raw pointer. `ZSTD_decompressBlock_internal_with_ext_history`
asserts `out_limit <= lit_abs && lit_abs + litSize <= dst.len()` before
deriving `lit_base` and `dst_limited = dst[..out_limit]` from one
`dst.as_mut_ptr()`; the `&mut` retag of `dst_limited` covers only bytes
before the literals (Stacked and Tree Borrows).

**`BIT_DStream_t` invariant** (documented on `BIT_readContainer`): `ptr +
CONTAINER_BYTES <= src.len()` whenever a container is loaded. Fields are
`pub` (crate-internal); only `BIT_initDStream`, the reloads and
`HUF_initRemainingDStream_fromFast` write them.

**`#[target_feature]`**: every `*_bmi2*` `unsafe fn` is reached only from
another such function or right after
`is_x86_feature_detected!("bmi1") && ("bmi2") && ("lzcnt")` (checked at
every call site below). Under Miri the detection reports no BMI2, so the
BMI2 bodies run only with `RUSTFLAGS="-C target-feature=+bmi1,+bmi2,+lzcnt"`.

**`cfg(not(miri))` code**: two `core::arch::asm!` code-alignment paddings
(`.p2align` + `nop`, `options(nomem, nostack, preserves_flags)`) in the BMI2
sequence bodies, and the aarch64 `prfm` prefetches in `zstd_internal.rs`.
None touches memory; Miri skips them, nothing else is excluded.

## Block-by-block table

`D` = sound, documented before; `A` = sound, comment added this round;
`C` = sound under a crate-internal contract (documented); `F` = was unsound
(safe wrapper), fixed; `T` = test-only.

### `src/common`

| file:line | kind | precondition | why it holds | verdict |
|---|---|---|---|---|
| bitstream.rs:43 `BIT_readContainer` | block | `ptr + 8 <= src.len()` (unaligned read) | `BIT_DStream_t` invariant: init sets `ptr = len - 8` (short streams keep `ptr < limitPtr` and never load); reloads only lower `ptr`, by `bitsConsumed>>3 <= 8` from `ptr >= limitPtr = start + 8` (normal: `bitsConsumed <= 64` checked; fast: only the 4-stream HUF loops, <= 4 symbols of <= 12 bits after a reload leaving <= 7) or by `<= ptr - start` (cautious); overflow sentinel = 8 zero bytes, `ptr = 0`; `fromFast` checks `ptr + 8 <= len` with a safe load | C |
| bitstream.rs (former 118, 143) `BIT_flushBits{,Fast}` | block x2 | `ptr + 8 <= dst.len()` | not guaranteed for failed/over-capacity init | F (D4): replaced by safe `BIT_storeContainer` (bitstream.rs:133) |
| entropy_common.rs:491 `bytemuck_u32_as_u8` | block | `&mut [u32]` viewed as `len*4` bytes | `u8` has alignment 1, every byte pattern is valid, length from the same slice, lifetime tied to the input borrow | D |
| mod.rs:27 `try_box` (`alloc`) | block | nonzero layout | zero-size handled above | D |
| mod.rs:29 `try_box` (`write`, `Box::from_raw`) | block | pointer from the global allocator with `Layout::new::<T>()`, initialized before `from_raw` | as stated; matches `Box`'s allocator and layout | D |
| zstd_internal.rs:16, 22, 48, 54 `_mm_prefetch` | block x4 | SSE enabled | `cfg(target_feature = "sse")`; prefetch never dereferences, any address allowed | A |
| zstd_internal.rs:29, 61 aarch64 `prfm` asm | block x2 | asm reads no memory | `options(nostack, readonly, preserves_flags)`, hint only; `cfg(not(miri))` | A |
| pool.rs:314-434, threading.rs:166, 196 | block x8 | `Arc`/`Box::from_raw` on pointers made by `into_raw` | tests only; each pointer is consumed once | T |
| pool.rs, threading.rs | (no unsafe) | `POOL_add`/`ZSTD_pthread_create` pass the opaque pointer as `usize` across threads | safe: a safe `fn(*mut c_void)` cannot dereference it; the dereferences are in `zstdmt_compress.rs` (out of scope) | - |

`fse_decompress.rs`, `mem.rs`, `xxhash.rs`, `error.rs`, `bits.rs`,
`zstd_common.rs`, `debug.rs`: no `unsafe`.

### `src/decompress/huf_decompress.rs`

| line | kind | precondition | why it holds | verdict |
|---|---|---|---|---|
| 46 `HUF_lookBitsFast_bmi2` | fn | BMI1/2+LZCNT (`_bextr_u64`) | callers: X1/X2 symbol decoders below, all `target_feature` fns | A |
| 616 `HUF_decodeSymbolX2_bmi2`, 682 `HUF_decodeLastSymbolX2_bmi2`, 803 `HUF_decodeStreamX2_bmi2`, 1263 `HUF_decodeSymbolX1_bmi2`, 1339 `HUF_decodeStreamX1_bmi2` | fn x5 | CPU features only (bodies use checked indexing) | called only from `*_bmi2_impl` `target_feature` fns | A |
| 1426 `HUF_decompress1X1_usingDTable_internal_bmi2_impl`, 1904 `HUF_decompress4X1_..._bmi2_impl`, 2169 `HUF_decompress1X2_..._bmi2_impl`, 2720 `HUF_decompress4X2_..._bmi2_impl` | fn x4 | CPU features | each called from one safe dispatcher after detection (blocks below) | A |
| 1470, 1888, 2209, 2704 | block x4 | as above | `is_x86_feature_detected!` x3 immediately before | A |
| 1585 / 2375 `HUF_decompress4X{1,2}_..._fast_c_loop_bmi2` | fn x2 | CPU features | `_fast_c_loop_dispatch` detects first | A |
| 1571 / 2361 | block x2 | as above | detection right before | D |
| 2447 X2 fast loop, 2-byte store | block | `op[s] + 2 <= oend[s] <= dst.len()` | `args.oend <= dst.len()` checked on entry; `iters = min((oend[s]-op[s])/10)`; an iteration writes <= 10 bytes per stream (5 symbols, advance clamped to {1,2} from bit 25 whatever the table holds); op[3] advances >= 5 per iteration up to `olimit = op[3] + 5*iters` | D |
| 2477 X2 fast loop, 8-byte reload | block | `ilowest <= ip[s]` and `ip[s] + 8 <= cSrc.len()` | entry check `ip[s] + 8 <= len`; ip only decreases, by <= 7 per iteration (`ctz` capped at 63), `iters <= (ip[0]-ilowest)/7` and `ip[0] <= ip[1..]` checked per outer loop | D |

The X1 fast loop and all scalar decoders use checked indexing.

### `src/decompress/zstd_decompress.rs`

| line | kind | precondition | why it holds | verdict |
|---|---|---|---|---|
| 8886 `set_len(old_len)` | block | `old_len <= capacity`, elements initialized | shrinking after `resize(old_len + cap)` | D |
| 8894 `from_raw_parts_mut(historyBuffer.as_mut_ptr().add(old_len), cap)` | block | allocated and initialized, no other access to that range while `dst` lives | `resize` initialized it; `Vec::as_mut_ptr` creates no reference; the block decoder only reads `historyBuffer[..old_len]` (a disjoint `&[u8]` retag) and never resizes it while `dst` is live (checked: lines 3786-3863 of the block decoder are reads) | D |
| 8939 `set_len(old_len + rSize)` | block | `rSize <= cap`, initialized | checked just before; region initialized by `resize` | D |
| 5361-5448 | block x5 | `u64` buffer viewed as bytes | tests only | T |

### `src/decompress/zstd_decompress_block.rs`

| line | kind | precondition | why it holds | verdict |
|---|---|---|---|---|
| 250-298 `ZSTD_overlapCopy8` (blocks 268, 292) | block x2 | `ip <= op`, `op + 8 <= len` | was `debug_assert` only | F (D1): asserted |
| 357 `BIT_readBitsFast_bmi2`, 378 `BIT_readBits_bmi2` (`_bzhi_u64`), 401 `ZSTD_updateFseStateWithDInfo_bmi2` | fn x3 | CPU features | called from BMI2 bodies / `ZSTD_decodeSequence_bmi2` only | A |
| 457, 459, 461 `ZSTD_decodeSequence` `get_unchecked` x3 | block x3 | `1 + state < table.len()` | FSE decode-table invariant | C |
| 597 `ZSTD_decodeSequence_bmi2` (`get_unchecked` x3 inside) | fn | CPU features + table invariant | callers: split/Long bodies with `BMI2 = true`, reached only after detection | C/A |
| `ZSTD_decodeSequence_bmi2_inline!` (raw `*ptr.add(idx)` x3, macro at ~739) | implicit | table pointers from whole slices; invariant | expanded only in `_body_bmi2_rawLit` / `_noExt_rawLit`, which pass `LLTable.as_ptr()` of the full slice (the 1-entry views go only to `ZSTD_initFseState`, which reads slot 0) | A |
| 900 `ZSTD_execSequence` -> `_rawLit` | block | literal contract | `litBuf` is a separate `&[u8]`, length passed is its `len()` | A |
| 929 `ZSTD_execSequence_rawLit` | fn | literal contract | bodies: `oMatchEnd <= oend`, `iLitEnd <= lit_len_total`, `offset <= oLitEnd + ext.len()`, `matchLength >= 1` checked first; 16-byte literal stamps gated on 16 bytes of slack on both sides (`ceil(ll/16)*16 <= ll+15`); `copy_nonoverlapping` of literals (no overlap by contract) | A |
| 1069, 1085, 1103 match copies with `offset >= max(16, ml)` | block x3 | source and destination in `dst`, disjoint where required | `match_src = oLitEnd - offset >= 0`; 16-byte stamp needs `oLitEnd + 16 <= oend`; wildcopy needs `oLitEnd + ml + 16 <= oend`; `copy_nonoverlapping` with `offset >= ml` | D/A |
| 1127, 1139 `offset >= 16`, overlapping match | block x2 | each 16-byte stamp in bounds | loop stops at `copied + 16 <= ml`; tail stamp gated on `oLitEnd + copied + 16 <= oend`; source 16+ bytes behind | A |
| 1172 short-offset 8-byte stamps after `ZSTD_overlapCopy8` | block | in bounds | writes end at `oMatchEnd`; source behind `out_idx` | A |
| 1196 `_rawLit_fallback` | fn | as `_rawLit` | forwards | A |
| 1226 `_rawLit_fast`, 1305 `_rawLit_fast_ptr` | fn x2 | `ml >= 1`, `offset <= oLitEnd`, `litPtr + ll + 16 <= litSize`, `op + ll + ml + 32 <= dst_len`; literal contract; one pointer | callers (`_bmi2_rawLit`, `_noExt_rawLit`) test exactly these four conditions, else take the checked fallback; `_noExt` re-derives `dst_ptr` after every fallback reborrow | A |
| 1257 `ZSTD_overlapCopy8_ptr` | fn | `ip <= op`, `ptr[ip..op+8]` valid | from `_fast_ptr` with `op + 8 <= oMatchEnd + 32` | A |
| 1990 `ZSTD_decompressSequences_body` -> `_rawLit` | block | `litSize <= litBuf.len()` | was unchecked | F (D2): clamped |
| 2016 `ZSTD_decompressSequences_body_rawLit` (tail `copy_nonoverlapping`) | fn | literal contract, tables | `litPtr <= litEnd` (every executed sequence checks), `op + last <= dst.len()` checked | A |
| 2128, 2318, 2396, 2444 split-literal fns | fn x4 | pointer contract of the split functions; BMI2 for `<true>`/`_bmi2_raw` | unreachable (`ZSTD_split` is never selected); internal copies bounded by checks; tail made checked | A, H1 fixed |
| 2492 `_body_bmi2_impl`, 2533 `_body_bmi2_rawLit`, 2691 `_noExt_rawLit` | fn x3 | CPU features, literal contract, tables; `from_raw_parts(table, 1)` header views | `_body_bmi2_impl` only from `ZSTD_decompressSequences_body_bmi2` after detection; `_rawLit` from it and from the in-dst path after detection; `_noExt` from `_rawLit` | A |
| 2868 / 2888 `ZSTD_decompressSequences_body_bmi2` | block x2 | detection; `litSize <= litBuf.len()` | detection inline; `litSize` was unchecked | F (D2): clamped; A |
| 2922 `_withLongOffset` | block | `litSize <= litBuf.len()` | was unchecked | F (D2): clamped |
| 3057 `ZSTD_prefetchMatch_rust` | block | `add` in bounds; SSE | `1 <= into_ext <= ext.len()`, `idx < dst.len()`; second line `wrapping_add`, prefetch only | A |
| 3101 `ZSTD_decompressSequencesLong_body_impl` | fn | BMI2 for `<true>`; tables | was a safe fn | F (D3): now `unsafe fn` |
| 3117 its body block | block | literal contract | `litBuf` separate, clamped length | D |
| 3146 `_Long_body_rawLit_impl` | fn | literal contract; BMI2 for `<true>` | callers: `_Long_body_impl` and the in-dst path (after detection for `<true>`) | D |
| 3335 `ZSTD_decompressSequencesLong_body` | block | portable instance | no CPU feature needed | A |
| 3371 `_Long_bodySplitLitBuffer_impl` (blocks 3430, 3471, 3499, 3538, 3569) | fn + block x5 | split contract, BMI2 for `<true>` | unreachable; `from_raw_parts` views only feed prefetch addresses; tail now checked | D/A, H1 fixed |
| 3614 `_Long_body_bmi2_impl` | fn | CPU features | from `ZSTD_decompressSequencesLong_bmi2` (block 3759) after detection | A |
| 4159, 4285 `dst_ptr.add(lit_abs)` | block x2 | `lit_abs <= dst.len()` | `assert!` just before | A |
| 4289 `from_raw_parts_mut(dst_ptr, out_limit)` | block | `out_limit <= lit_abs <= len`; `dst` unused meanwhile | `assert!` just before; the retag covers bytes before the literals only | A |
| 4171, 4196, 4228, 4253 (split), 4300, 4321, 4348, 4369 (in-dst) dispatch | block x8 | detection for BMI2 callees; literal/split contract; active tables | each BMI2 call is under `ZSTD_DCtx_get_bmi2 && is_x86_feature_detected!` x3; ranges asserted | A |
| 4399, 4418 `Long_body_impl::<true/false>` dispatch | block x2 | detection for `<true>` | detection right before; added with D3 | A |
| 5136, 5139 `MaybeUninit::uninit().assume_init()` | block x2 | array of `MaybeUninit` | sound by definition; elements written before read (below) | A |
| 5152-5255 `ZSTD_buildFSETable` raw accesses | block x13 | indices < lengths; `symbolNext[symbol]` initialized | asserted: `5 <= tableLog <= 9`, `maxSV1 <= 53`, slice lengths, counts >= -1 summing to `tableSize`; at most `tableSize` low-probability symbols keep `highThreshold >= 0`; odd step over a power-of-two table visits every cell once, so every cell gets a symbol `< maxSV1` whose `symbolNext` was written in the first loop; `dt_ptr` re-derived after the `seq_header_write` reborrow | A |
| (former 5059) `ZSTD_buildSeqTable` set_basic copy | block | disjoint, in bounds | borrows are disjoint | replaced by `copy_from_slice` |
| 6212-6279 | block x4 | raw helpers called directly | tests only | T |

## Miri runs

Run these checks individually from the repository root.

- scalar: `cargo +nightly miri test --lib r10_`, `cargo +nightly miri test --test audit_round10_unsafe`
- BMI2 compiled in (`RUSTFLAGS="-C target-feature=+bmi1,+bmi2,+lzcnt"`): the same two
- release (debug assertions off) for D1 and D4: `cargo +nightly miri test --release --lib r10_`
