# Plan: 1-1 port of compression orchestration and window model

Decided 2026-11-24: replace the custom compression window/stream design with a
1-1 port of upstream's, then evaluate (parity, speed). See
`PARITY_STATUS.md` for why.

## Memory model (the one deliberate representation change)

Upstream's `ZSTD_window_t` holds raw pointers `base`, `dictBase`, `nextSrc`
into memory owned by someone else (caller input, `inBuff`, a CDict, a prefix
buffer). Rust keeps the indices and replaces each pointer by
*which buffer it points into* plus the index of that buffer's first byte:

| upstream | Rust |
|---|---|
| `window.base` | `window.base_offset` (index of `mem[0]`) + `window.base_mem` (tag) |
| `window.dictBase` | `window.dictBase_offset` + `window.dictBase_mem` |
| `src == window.nextSrc` (contiguity) | same tag, `base_offset + pos == nextSrc` |

Tags (`ZSTD_winMem`): `None`, `Src` (input of the current call; for
stable-in streams the same caller buffer re-supplied and checked by address),
`InBuff` (`cctx.inBuff`), `Owned(k)` (cctx-owned copies: prefix/dictionary
bytes the caller lent upstream, retained `ZSTD_compressContinue` input),
`CDict` (content of the CDict held by the cctx).

Rust can't hold caller memory across calls, so where upstream keeps a pointer
to caller memory after the call returns, Rust keeps a copy (`Owned`). Address
adjacency of successive `ZSTD_compressContinue` inputs is detected by
comparing addresses (no dereference), so contiguous callers keep a prefix
exactly as upstream does.

At block time the orchestration resolves both tags to slices and passes them
to the match finders as `ZSTD_windowBufs { prefix, ext }`:

- `prefix[0]` has index `base_offset`; the block is `prefix[src_pos..]`
  (prefix ends at the block end);
- `ext[0]` has index `dictBase_offset` (upstream `dictBase`);
- the attached dictionary is `ms.dictMatchState: Option<Arc<ZSTD_MatchState_t>>`
  shared with the CDict (upstream: pointer to `cdict->matchState`), reading
  its own bytes from the CDict.

As implemented, the slices handed to the match finders start at `dictLimit`
(prefix) and `lowLimit` (extDict), and `ms.window.base_offset` /
`dictBase_offset` are set to those indexes while a finder runs
(`ZSTD_blockView_enter`/`_exit`). Slicing is the bounds check: a window
that disagrees with its memory is an error, not an out-of-bounds read.

## Steps

Status (2026-11-24): steps 1-4 done; step 5 partly (jobs compress prefix
and input as one contiguous buffer; the MT layer itself is not yet 1-1).
Results in `PARITY_STATUS.md`.

1. `dictMatchState` by shared reference (no per-frame clone of CDict tables).
2. Match finders: one Rust function per upstream block compressor, all taking
   `(ms, seqStore, rep, ZSTD_windowBufs, src_pos)`; `ms.dictContent` reads
   become `ext`. Remove the `_with_istart` / `_window` / `_with_start`
   duplicates.
3. CCtx fields and orchestration 1-1: `ZSTD_compressStream2`,
   `ZSTD_compressStream_generic` (inBuff/outBuff, zcss stages),
   `ZSTD_CCtx_init_compressStream2`, `ZSTD_compress2`,
   `ZSTD_compressContinue_internal`, `ZSTD_compress_frameChunk`,
   `ZSTD_compressBlock_internal`, `ZSTD_buildSeqStore`,
   `ZSTD_compressBegin_internal`, `ZSTD_resetCCtx_*`,
   `ZSTD_compress_insertDictionary`, `ZSTD_loadDictionaryContent`,
   `ZSTD_initLocalDict`, prefix dictionaries. Remove the custom stream paths.
4. LDM over the same window (extDict candidates), remove stopgaps.
5. MT jobs: prefix and job input contiguous, as upstream.

Gate after each step: `cargo test`, clippy, `tools/parity` (no CORRUPT/PANIC,
byte matches not lower than before except where noted), fuzz `roundtrip`.
