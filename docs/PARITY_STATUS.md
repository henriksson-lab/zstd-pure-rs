# Parity status against upstream

Measured with `tools/parity` (see its README) against the vendored upstream
library, plus `fuzz/` (cargo-fuzz, AddressSanitizer, differential against
upstream). Status as of 2026-11-24, branch `soundness-0.3`, after the 1-1
port of the compression orchestration (`docs/COMPRESS_PORT_PLAN.md`).

## Summary

| check | result |
|---|---|
| corrupt frames (Rust output upstream cannot decode) | 0 of 2913 cases |
| panics / errors where upstream succeeds | 0 |
| decoder call traces on identical frames | identical in all cases |
| decoder parameters (stable output, multiple DDicts, max block size) | 26/26 identical traces |
| `ZDICT_finalizeDictionary` | byte-identical |
| compressed bytes identical | 2895 of 2913 cases (18 differ, all decodable) |

History of the byte-identical count: 2550 before the port, 2858 after
steps 1-2 and the first fixes, 2895 now.

## Remaining byte-parity gaps

All produce valid frames.

| area | cases | notes |
|---|---|---|
| multi-threaded compression (`nbWorkers > 0`) on the 4.3 MB input | 12 | job/block layout differs from upstream's; the job compression itself is 1-1 (prefix and input contiguous, as upstream) but the MT layer (`zstdmt_compress`) is not yet a 1-1 port: no dictionary support (frames with dictionaries are compressed single-threaded), serial LDM is a Rust design |
| level 19 with `windowLog=12`, streaming | 6 | from block 208 of 222 on: the optimal parser picks a 4-byte instead of a 5-byte match for a candidate in the extDict right after the 8 KB stream buffer wraps; not yet traced to the cause |

## Rust-specific representation (output identical to upstream)

Upstream's window holds pointers into memory owned by others; Rust records
which buffer each window pointer refers to (`ZSTD_winMem`) and keeps a copy
where upstream would keep referencing caller memory after a call:

- `ZSTD_compressContinue` / `ZSTD_compressEnd` / `ZSTD_compressBlock` copy
  their input into the context (appended when the input continues the
  previous one in memory, which keeps upstream's contiguous case);
- prefix and dictionary bytes given as slices are copied
  (`ZSTD_CCtx_refPrefix`, `ZSTD_compressBegin_usingDict`, ...);
- a CDict keeps its dictionary twice (`dictContent` and its match state's
  window memory).

## Behaviour that differs from upstream on purpose

- Stable input buffer (`ZSTD_c_stableInBuffer`): `ZSTD_flushStream` /
  `ZSTD_endStream` cannot finish input that an earlier call reported as
  consumed but did not compress (upstream re-reads the caller's buffer);
  they return `stabilityCondition_notRespected`, and the caller finishes
  with `ZSTD_compressStream2` and the same buffer. Upstream would also read
  out of bounds if that input was never given; Rust returns the error.
- `ZSTD_generateSequences` switches sequence collection off after the call
  (upstream leaves the context collecting into the caller's array).
- `ZSTD_resetCCtx_internal` resolves unresolved advanced parameters
  (row match finder, block splitter, LDM, max block size) instead of
  asserting.
- Multi-threaded compression with a dictionary runs single-threaded (see
  above).
- `ZSTD_customMem` is stored but not invoked (soundness, see README).
- Static (`ZSTD_initStatic*`) contexts still allocate their internal buffers.

## Decoder gap found on the way

`ZSTD_insertBlock` records only the address of the inserted block, so
`ZSTD_decompressBlock` cannot read history that lives in another buffer
(the old compressor never produced such blocks). Tracked by the ignored
test `insertBlock_history_feeds_standalone_decompressBlock`.

## Fuzzing

`fuzz/` (cargo-fuzz, AddressSanitizer). `decompress` checks one-shot and
streaming decoding against upstream on arbitrary input; `roundtrip`
compresses arbitrary data with arbitrary level, window, strategy, LDM,
dictionary, chunking and flushes, and requires the frame to decode back with
both upstream and our decoder (an error is accepted only where upstream
errors too).

## Other open items

- Legacy formats (v0.1-v0.7, `lib/legacy`, ~26k lines of C) are not
  ported. Upstream's library build defaults to `ZSTD_LEGACY_SUPPORT=0`.
- Speed vs upstream: `tools/parity/BENCH_BASELINE.txt`.
