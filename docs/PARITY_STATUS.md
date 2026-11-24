# Parity status against upstream

Measured with `tools/parity` (see its README) against the vendored upstream
library, plus `fuzz/` (cargo-fuzz, AddressSanitizer, differential against
upstream). Status as of 2026-11-24, branch `soundness-0.3`.

## Summary

| check | result |
|---|---|
| corrupt frames (Rust output upstream cannot decode) | 0 of 2913 cases |
| panics / errors where upstream succeeds | 0 |
| decoder call traces on identical frames | identical in all cases |
| decoder parameters (stable output, multiple DDicts, max block size) | 26/26 identical traces |
| `ZDICT_finalizeDictionary` | byte-identical |
| compressed bytes identical | 2550 of 2913 cases (363 differ, all decodable) |

Before this work the same grid found corrupt frames (dictionary streams with
flushes; LDM streams, including plain level 22), segfaults (LDM streams,
small windows) and panics (prefix streams, small windows). Those are fixed;
see the commit log from `f3134ac` onward.

## Remaining byte-parity gaps

All produce valid frames; they differ from upstream's bytes.

| area | cases | API paths | likely cause |
|---|---|---|---|
| dictionaries (load, CDict, prefix) | 283 | mostly streaming, 40 one-shot | dictionary paths outside the attach case are not 1-1 (see below) |
| negative levels / literal compression modes | 34 | streaming | windowed stream path |
| `srcSizeHint`, small windows, level 22 | 26 | streaming | windowed stream path |
| the 4.3 MB input (plain level 3, LDM, MT) | 20 | one-shot and streaming | input larger than the window (window sliding / max-distance handling), LDM sequence generation, MT job split |

One-shot `ZSTD_compress2` without dictionaries matches upstream for every
level, strategy and parameter in the grid on inputs up to ~1 MB. On the
4.3 MB input, which is larger than level 3's 2 MB window, even plain level 3
differs, but barely: the frames have the same size and exactly one of
293,884 sequences differs (input position 3.53 MB, both a 5-byte match,
offsets 993,587 upstream vs 993,322 here, well inside the window). One
double-fast hash slot holds a different candidate; not yet traced.

## Root cause: the compression window model

Upstream's match finders address history through window pointers
(`base`, `dictBase`) into memory that stays valid: the caller's earlier
input, or the streaming ring buffer `inBuff`, whose old segment becomes the
extDict when it wraps. This port uses virtual indices instead
(`ms.window.base_offset` and friends) and history lives in Rust buffers:

- `ZSTD_compress_frameChunk` rebuilds history by copying dictionary + input
  into a new `Vec` per call;
- streaming uses a custom "windowed" path (`zstd_compressStream_windowed`,
  `zstd_stream_*` helpers) and a "buffered" path
  (`zstd_compressStream_continue_buffered`, `zstd_endStream_buffered`) in
  place of upstream's `ZSTD_compressStream_generic` / `zcss_*` stages;
- `ZSTD_compressStream2` has no transparent init stage, and
  `ZSTD_CCtx_init_compressStream2` is only partly on the path;
- `ZSTD_resetCCtx_byCopyingCDict` and `ZSTD_initLocalDict` are not ports
  (the copy case loads dictionary bytes as a prefix; the local CDict is now
  used only when upstream would attach it);
- `ZSTD_compressContinue` across calls cannot see the previous call's input
  (upstream keeps referencing it), so continuation calls now start a fresh
  non-contiguous segment with no extDict: safe, but different output.

A 1-1 port of compression streaming (as was done for
`ZSTD_decompressStream`, which now matches upstream call for call) needs a
window that can reference retained buffers by index the way upstream does
by pointer, under every matcher. That is the decision to make before
chasing the remaining gaps one by one.

Rust-only safety net added meanwhile: `ZSTD_window_validForBuffers` checks,
once per block before the window-aware matchers, that the window agrees with
the buffers they will read (O(1)); an inconsistency is an error instead of
an out-of-bounds read.

## Fuzzing

`fuzz/` (cargo-fuzz, AddressSanitizer). `decompress` checks one-shot and
streaming decoding against upstream on arbitrary input; `roundtrip`
compresses arbitrary data with arbitrary level, window, strategy, LDM,
dictionary, chunking and flushes, and requires the frame to decode back with
both upstream and our decoder (an error is accepted only where upstream
errors too).

Found and fixed in the first runs (all saved inputs pass):

- UB in the decoder's split-literal-buffer path (aliasing; the compiler
  turned an overlapping memmove into memcpy);
- one-shot decoding rejected oversized raw/RLE blocks that upstream accepts;
- corrupt frames when ending a flushed dictionary stream with small output
  buffers;
- LDM + dictionary: corrupt frames (LDM table filled at the wrong index),
  out-of-bounds reads and a use-after-free (attached dictionary with LDM),
  divide-by-zero (unadjusted LDM parameters), index panics (extDict read
  from the stream buffer).

## Temporary divergences (safe, output differs from upstream)

- With LDM enabled a dictionary is loaded rather than attached: the
  attached-dictionary match finders lack window-aware variants for
  fast/dfast/bt, needed because LDM compresses gaps starting mid-block.
- LDM sequence generation ignores extDict candidates (the extDict lives in
  `ms.dictContent`, not in the buffer LDM searches).
- `ZSTD_compressContinue` continuation calls start a segment without
  history (see above).
- Literal sections upstream would split across the end of `dst` are staged
  in the DCtx buffer instead (aliasing; no observable difference).

## Other open items

- Legacy formats (v0.1-v0.7, `lib/legacy`, ~26k lines of C) are not
  ported. Upstream's library build defaults to `ZSTD_LEGACY_SUPPORT=0`.
- `ZSTD_customMem` is stored but not invoked (soundness, see README).
- Static (`ZSTD_initStatic*`) contexts still allocate their internal buffers.
- Speed vs upstream: `tools/parity/BENCH_BASELINE.txt`, Rust 1.1-1.5x
  upstream's time (one-shot, levels -1..19).
