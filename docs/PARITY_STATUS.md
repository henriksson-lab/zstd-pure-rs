# Parity status against upstream

Measured with `tools/parity` (see its README) against the vendored upstream
library, plus `fuzz/` (cargo-fuzz, AddressSanitizer, differential against
upstream). Status as of 2026-11-24, branch `soundness-0.3`, after the 1-1
port of the compression orchestration (`docs/COMPRESS_PORT_PLAN.md`).

## Summary

| check | result |
|---|---|
| corrupt frames (Rust output upstream cannot decode) | 0 of 3507 cases |
| panics / errors where upstream succeeds | 0 |
| decoder call traces on identical frames | identical in all cases |
| decoder parameters (stable output, multiple DDicts, max block size) | 26/26 identical traces |
| stateful decoder call sequences, valid and corrupted input (`zstd-parity dapiseq`) | no differences outside the documented classes below (120,000 sequences, ~37M calls) |
| `ZDICT_finalizeDictionary` | byte-identical |
| dictionary trainers (legacy, COVER, fastCover, optimizers, default; `zstd-parity dicttrain`) | 55/55 byte-identical |
| compressed bytes identical | 3507 of 3507 cases |
| same, with overflow correction forced (`ZSTD_WINDOW_OVERFLOW_CORRECT_FREQUENTLY` on both sides) | 3507 of 3507 cases |
| extreme parameters (`zstd-parity extreme`, random limit values, also under ASan and with forced overflow correction) | 9500 of 9500 cases identical |

History of the byte-identical count: 2550 of 2913 before the port, 2858
after steps 1-2, 2895 after step 4, 2913 of 2913 after the fixes listed
below; the grid then gained the multi-threaded dictionary cases (2931) and dedicated dictionary search (3507).

## Gaps closed in the last round

Found by tracing the first differing sequence against an instrumented
copy of upstream (see `tools/parity/README.md`):

- optimal parser / lazy binary tree: a candidate starting in the extDict
  whose common length already reaches the prefix was counted from the
  wrong position (`base + matchIndex + matchLength` must be computed in
  32-bit index arithmetic);
- double-fast: `ZSTD_selectAddr` accepts `index >= lowLimit` (upstream's
  comment says `>`), so a match at the first prefix byte counts;
- multi-threaded: each job is compressed in 512 KB chunks (chunk ends
  steer block splitting); the serial LDM step runs over a window spanning
  the round buffer, not only the job's overlap; dictionaries are handled
  by the MT context (a raw prefix becomes the first job's prefix, other
  dictionaries a CDict for the first job) instead of falling back to one
  thread.

## Decoder fixes from `dapiseq` (audit round 7)

Random call sequences on one decoding context (parameters, dictionaries,
resets, streaming with random chunking and output sizes, one-shot,
bufferless and block-level calls, `ZSTD_copyDCtx`, frame queries) on
valid and mutated frames, compared call by call with upstream:

- bufferless decoding (`ZSTD_decompressContinue`) into a `dst` that does
  not continue the previous output kept the whole history and the
  dictionary; upstream keeps only the previous segment (as the block-level
  API already did);
- treeless (repeat-table) 4-stream literals went straight to the strict
  Huffman decoder; upstream tries its fast loop first, which does not
  require each bitstream to end exactly, so some corrupted blocks decode
  there;
- a session reset cleared the last frame's parameters; upstream keeps them,
  and with `ZSTD_d_refMultipleDDicts` a stream selects its DDict from them
  before the next header is complete;
- a block that failed after the sequence decoder had saved its repcodes
  (trailing literals not fitting `dst`) dropped them; upstream keeps them in
  the context for the next block.

## Decoder fixes from audit round 8

Block and entropy decoders, checked against small C programs on
`zstd/lib` and with `fuzz/` target `decompress_cap` (caller-chosen output
capacities, dictionaries, block-level API):

- 4-stream Huffman literals: an upstream build that dispatches BMI2 at run
  time (`DYNAMIC_BMI2`: x86 compiled without BMI2, the default) runs the
  fast loop only when the context's `bmi2` flag is set, so on a CPU
  without BMI2 a corrupted stream that only the fast loop accepts fails;
  the port always tried the fast loop;
- the prefetching sequence decoder (cold DDict, many long offsets) was
  replaced by the regular one when the literals sat in `dst`; the two
  check the end of the bitstream at different points, so a corrupted block
  could report `dstSize_tooSmall` instead of `corruption_detected`.

## Rust-specific representation (output identical to upstream)

Upstream's window holds pointers into memory owned by others; Rust records
which buffer each window pointer refers to (`ZSTD_winMem`) and keeps a copy
where upstream would keep referencing caller memory after a call:

- `ZSTD_compressContinue` / `ZSTD_compressEnd` / `ZSTD_compressBlock` copy
  their input into the context (appended when the input continues the
  previous one in memory, which keeps upstream's contiguous case);
- prefix and dictionary bytes given as slices are copied
  (`ZSTD_CCtx_refPrefix`, `ZSTD_compressBegin_usingDict`, ...; also by the
  multi-threaded context, for the first job's prefix and the LDM window);
- a CDict keeps its dictionary twice (`dictContent` and its match state's
  window memory);
- decoder: a DDict digests its entropy tables once, as upstream, and each
  frame copies them and the dictionary content into the context
  (`ZSTD_copyDDictParameters`, where upstream points at the DDict). The
  context references its dictionary through a shared DDict handle
  (`ZSTD_DCtx_loadDictionary` / `refPrefix` create one, `refDDict` shares
  the caller's), so every frame starts from `ZSTD_decompressBegin` state
  plus that dictionary (`ZSTD_getDDict` + `ZSTD_decompressBegin_usingDDict`,
  as upstream).
- decoder streaming (buffered output): blocks are decoded into the rolling
  history instead of upstream's `outBuff`, but with upstream's capacity
  `outBuffSize - outStart` (`outBuffPos` tracks upstream's `outStart`), so
  a frame whose blocks overrun a content size smaller than the window
  fails with `dstSize_tooSmall` at the same point as upstream.

Where upstream's result depends on where the caller's buffers sit in
memory, the copies make Rust's output differ (it stays decodable):

- a prefix (`ZSTD_CCtx_refPrefix`) or a `ZSTD_compressBegin_usingDict`
  dictionary placed directly before the input in memory: upstream treats
  them as one contiguous segment, Rust as dictionary plus input;
- `ZSTD_compressContinue` / `ZSTD_compressBlock` input that overlaps or
  reuses the memory of earlier input: upstream drops the overwritten
  history, Rust keeps its copy (and compresses better).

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
- Multi-threaded compression runs the serial LDM step on the calling
  thread when a job is created (upstream: on the worker, in job order);
  output is the same.
- `ZSTD_customMem` is stored but not invoked (soundness, see README).
- Static (`ZSTD_initStatic*`) contexts still allocate their internal buffers,
  and the context itself lives in a leaked allocation rather than in the
  caller's workspace (a typed write there would leave padding bytes
  uninitialized for safe code to read afterwards). The workspace still
  gates creation and sets `staticSize`.
- The dictionary trainers check caller-supplied lengths (`samplesSizes`,
  `dictBufferCapacity`) against the slices they describe.
- `ZSTD_CCtx_refThreadPool` / `refRayonThreadPool` keep shared ownership of
  the pool (the rayon variant takes `&Arc<ThreadPool>`) instead of a raw
  pointer the caller must keep alive.
- CDict creation (`ZSTD_initStaticCDict`, `ZSTD_initCDict_internal`)
  rejects compression parameters that fail `ZSTD_checkCParams`; upstream
  only asserts, and a CDict with e.g. `hashLog = 0` made the matchers index
  past their tables once copied into a context.
- `ZSTD_copyCCtx` returns the error of its context reset (upstream ignores
  it and copies tables into a static context too small for them), and a
  failed reset leaves the context in the `created` stage so it cannot
  compress with tables that no longer match its parameters.
- Allocations sized by parameters (match-finder and LDM tables of a context
  or CDict, the streaming buffers, the multi-threaded round buffer and LDM
  state) fail with `memory_allocation` as upstream's `malloc` failure does,
  instead of aborting. A context whose reset fails this way is left in the
  `created` stage (upstream has freed its workspace and would keep
  compressing a bufferless frame into it). Other Rust allocations (e.g.
  multi-threaded job buffers, dictionary copies) still abort on failure.
- Public functions return an error where upstream asserts or reads out of
  bounds on bad input:
  - external sequences with an offset above `u32::MAX - 3`, a zero match
    length with a non-zero offset, or two lengths over 16 bits in one
    block (`ExternalSequencesInvalid`);
  - invalid cParams in the size estimates and `ZSTD_compressBegin_advanced`
    (`ParameterOutOfBound`);
  - size estimates whose sum overflows `size_t` (upstream wraps):
    `ZSTD_estimateDDictSize` with a dictionary size near `SIZE_MAX`
    (`SrcSizeWrong`), and on 32-bit targets the CCtx, CDict and LDM table
    estimates (`MemoryAllocation`);
  - on 32-bit targets, external sequences whose length sums overflow
    `size_t` (`ExternalSequencesInvalid`; upstream wraps and can then read
    past the source);
  - bufferless decoding calls after a failed block, and bufferless calls
    mixed into a stream in progress (`SrcSizeWrong` / `StageWrong`);
  - `ZSTD_decompressContinue` with `srcSize` 0 where a frame header is
    expected (upstream asserts, then reads the magic number past `src`;
    `SrcSizeWrong`);
  - a bufferless frame-header chunk longer than the header of the
    current format, e.g. after switching to magicless (`SrcSizeWrong`);
  - window sizes whose decoding buffer size overflows
    (`FrameParameterWindowTooLarge`);
  - COVER `k - d + 1 >= 2^29`, whose map would not fit the u32 hash;
  - a dictionary size whose u32 cast wraps in `ZDICT_finalizeDictionary`
    (`DictionaryCreationFailed`);
  - `ZSTD_DECOMPRESSION_MARGIN` with a zero block size (upstream's macro
    divides by zero) or a margin that overflows (`ParameterOutOfBound` /
    `SrcSizeWrong`).
- `ZSTD_decompressBound` saturates at `u64::MAX` when the per-frame bounds
  overflow (upstream's sum wraps, e.g. to 0 for two frames declaring
  2^63 bytes each).
- `ZSTD_d_format` no longer resets `expected` (upstream only stores the
  format); a stream sets it per frame, as upstream's
  `ZSTD_decompressBegin` does.
- The trainer optimizers stop when `k` would overflow u32 (upstream wraps
  to 0 and restarts the search). `ZSTD_estimateCCtxSize` /
  `ZSTD_estimateCStreamSize` stop at the maximum level.
- The row matcher's hashLog limit is applied in `ZSTD_resetCCtx_internal`
  too, for parameters that skip `ZSTD_adjustCParams`
  (`ZSTD_compressBegin_advanced`, `ZSTD_compress_advanced`).
- A panic in a multi-threaded job is caught on the worker (native pool
  and rayon), so the pool keeps its thread and the frame fails with an
  error instead of hanging or aborting.
- Multi-threaded compression with a raw prefix (`ZSTD_CCtx_refPrefix`)
  keeps the first job's source protected in the round buffer (upstream
  protects that job's prefix, which here is the separate dictionary copy,
  so the round buffer could be overwritten while the job read it). Output
  is unchanged; the main thread may wait longer.
- A multi-threaded job dispatched from a thread of the same rayon pool
  runs on that thread (upstream has no rayon pool; blocking there could
  leave no thread to run the job).
- `ZSTD_resetCCtx_internal` puts the stream stage back to `zcss_init`, so
  a one-shot or bufferless call made while a stream is in progress
  abandons the stream (upstream resumes it with positions into the
  reallocated buffers). A session reset also drops stable input the
  abandoned frame had left unconsumed.
- `ZSTD_copyCCtx` refuses a source whose last frame was multi-threaded
  (`stage_wrong`), and `ZSTD_compressSequences` /
  `ZSTD_compressSequencesAndLiterals` refuse inputs that would take the
  multi-threaded path (`parameter_unsupported`); upstream emits a frame
  from single-threaded state that was never reset.
- `ZSTD_initStaticCDict` applies the table-size limits
  `ZSTD_adjustCParams_internal` applies to other CDicts (tagged fast/dfast
  tables, row-matcher hashLog).
- The fastCover optimizer refuses `f > FASTCOVER_MAX_F`
  (`parameter_outOfBound`) where upstream allocates `(U64)1 << f` counters
  (memory exhaustion, and undefined for `f >= 64`). Other parameters are
  checked in upstream's order, so a `k` larger than the capacity fails as
  upstream's does (`dstSize_tooSmall`, `srcSize_wrong`, or `GENERIC` when no
  `k` fits); only `k = UINT_MAX`, where upstream loops forever, ends early.
- COVER / fastCover context init requires the training part of the samples
  (`splitPoint < 1`) to hold one d-mer; upstream checks the total, then
  computes a wrapped size from the training part and fails on the
  allocation, or in fastCover reads out of bounds or (training part one
  byte short, so zero d-mers) divides by zero in `COVER_computeEpochs`.
  Rust returns `srcSize_wrong` there.
- Rust flushes a multi-threaded job's output once the job completes. Upstream
  can also flush finished blocks of running jobs. Output is the
  same whenever upstream's is deterministic; upstream's own job boundaries
  depend on worker timing when `ZSTD_e_flush` stops on a full output buffer
  and more input arrives before the flush completes, or when a parameter is
  changed mid-stream (it reaches the jobs created after the change, and
  whether buffered input has become a job by then depends on worker
  progress); there Rust's frames
  can differ from upstream's (they stay valid; `tools/parity` `mtfuzz`
  checks such cases only for validity).
- `ZSTD_decompressBegin` (so also a one-shot or bufferless call) drops the
  output a stream in progress still holds (upstream's `outBuff` is separate
  from the bufferless history); such a stream then fails with `StageWrong`
  or `SrcSizeWrong` instead of resuming from stale state. A session reset
  also puts the bufferless stage back to "frame header" and drops the
  history kept for bufferless and block-level calls (upstream reads the
  caller's earlier output by pointer, so a block-level call after the
  reset can still reference it). The entropy tables, repeat offsets and
  dictionary content stay, as upstream's do.
- `ZDICT_trainFromBuffer_legacy` stops comparing at the end of its buffer
  (upstream relies on the noise guard band and reads past it when the
  samples repeat that noise).
- Upstream memory errors on API misuse or small buffers, found by
  `zstd-parity capiseq` (Rust returns an error instead):
  - `ZSTD_compressBlock` with a block larger than the block size a small
    pledged size gave the context (e.g. `ZSTD_compressBegin_usingCDict_advanced`
    with `pledgedSrcSize = 0`): upstream's buffers are sized for the pledged
    size and the optimal parser writes through a NULL pointer; Rust returns
    `srcSize_wrong`.
  - With `ZSTD_c_targetCBlockSize`, a `dstCapacity` too small for a
    sub-block's Huffman table description: `ZSTD_compressSubBlock_literal`
    copies it past the end of `dst` (heap overflow); Rust treats the
    literals as not compressible there (the frame then fails with
    `dstSize_tooSmall`).
  - `ZSTD_compressSequences` / `ZSTD_compressSequencesAndLiterals` with
    `dstCapacity` below the frame header size: upstream ignores the
    frame-header error and advances its output pointer by the error code;
    Rust returns `dstSize_tooSmall`.
  - `ZSTD_compressSequencesAndLiterals` with a block whose sequences cover
    more than the 128 KiB block maximum: upstream emits a frame it cannot
    decode itself (`dstSize_tooSmall`); Rust returns
    `externalSequences_invalid`.
- Upstream reads uninitialized memory when an accepted dictionary's
  match-length (or literal-length / offset) table does not cover every
  symbol and the optimal parser seeds its prices from the dictionary
  (`ZSTD_rescaleFreqs` reads `symbolTT` past the table's
  `maxSymbolValue`; found with a corrupted trained dictionary and
  MemorySanitizer). Upstream's output then depends on heap contents; Rust's
  matches upstream with zeroed memory. `zstd-parity capiseq` hits this
  through its damaged dictionary (scenario dictionary 5) in a CDict used
  with btopt..btultra2 (e.g. seeds 906156, 909617, 915854: a size
  mismatch that showed up only in multi-threaded runs, where the C CDict's
  workspace reused freed heap). capiseq therefore zeroes upstream's
  allocations; `CAPISEQ_DIRTY_HEAP=1 MALLOC_PERTURB_=170 zstd-parity
  capiseq one <seed>` shows the divergence.

## Block-level decoding

`ZSTD_decompressBlock` / `ZSTD_insertBlock` decode with the caller's earlier
blocks as history, which upstream reads by pointer. Rust keeps a copy of
that history (cut to the previous segment when a block is not contiguous
with the one before, as upstream's window moves). It grows with long runs
of contiguous blocks, as upstream's readable history does.

## Fuzzing

`fuzz/` (cargo-fuzz, AddressSanitizer). `decompress` checks one-shot and
streaming decoding against upstream on arbitrary input; `roundtrip`
compresses arbitrary data with arbitrary level, window, strategy, LDM,
dictionary, chunking and flushes, and requires the frame to decode back with
both upstream and our decoder (an error is accepted only where upstream
errors too); `decompress_cap` decodes arbitrary input one-shot into a `dst`
of arbitrary size, with a dictionary cut from the input, and as a sequence
of blocks through `ZSTD_decompressBlock`, and requires upstream's return
values (error codes included) and output.

## Other open items

- Decoder error codes on invalid data: buffered and stable-output
  streaming decode a block into the context's history with room for
  `blockSizeMax` (upstream: the rest of its ring buffer, or the caller's
  buffer), so a corrupted block can report `dstSize_tooSmall` where
  upstream reports `corruption_detected` or the reverse, and near the end
  of upstream's ring a block upstream rejects can decode. Valid frames are
  unaffected, except that a frame whose blocks exceed a smaller
  `ZSTD_d_maxBlockSize` fails with `dstSize_tooSmall` instead of upstream's
  `corruption_detected` (both reject it).
- Literals that upstream would split between `dst` and its extra buffer
  are staged outside `dst` (soundness, see `ZSTD_allocateLiteralsBuffer`),
  so upstream's limit on how far such a block may regenerate is not
  applied: since upstream `75aeac489` (S13) `ZSTD_execSequenceEndSplitLitBuffer`
  rejects a sequence whose output runs past the end of the literals it
  consumes (`dstSize_tooSmall`), and the port decodes such a block
  correctly. Only the block API (`ZSTD_decompressBlock`) can see this: the
  frame decoders (one-shot since S13, and streaming) reject any block that
  decodes to more than `blockSizeMax`, and valid blocks stay far enough
  behind the literals. The in-`dst` placements, including copied raw
  literals, keep upstream's limit. (S13's `ZSTD_safecopyDstBeforeSrc`
  wildcopy fix has no Rust counterpart: the port copies byte by byte.)
- Offsets beyond the frame's window (only in invalid frames, e.g. a
  corrupted window descriptor, or a single-segment content size smaller
  than the content): upstream does not check them against the window and
  reads whatever its history holds (all output so far for one-shot and
  bufferless decoding, its ring buffer or the caller's buffer when
  streaming). Streaming and bufferless decoding here keep `windowSize`
  bytes of history, so such a frame fails with `corruption_detected` where
  upstream can decode it (or, with a dictionary in front of that history,
  decodes other bytes). One-shot decoding matches upstream.
- The prefetching sequence decoder is chosen after a dictionary change
  (`ddictIsCold`), which upstream decides by comparing the context's
  dictionary end with the DDict's address; Rust's copies live elsewhere, so
  the choice can differ. Valid data decodes the same; on a corrupted block
  the error code can differ (`corruption_detected` / `dstSize_tooSmall`).
- When a call fails, the bytes it has already written to `dst` differ
  (upstream often writes decoded data before detecting the error, Rust
  often decodes into its own buffers first). The API leaves them
  unspecified.
- Upstream bug: `ZSTD_decompressDCtx` (one-shot through the context's own
  dictionary) with `ZSTD_d_refMultipleDDicts` and a dictionary loaded into
  the context (`loadDictionary` / `refPrefix`) starts the frame from that
  dictionary, then `ZSTD_decodeFrameHeader` selects the frame's DDict from
  the set and frees the local one whose tables and content are still in
  use. Upstream then decodes from freed memory (typically
  `corruption_detected`); Rust decodes with the dictionary it started from.
- `ZSTD_d_refMultipleDDicts` lookup probes the DDict set with wrap-around;
  upstream's probe treats a registered DDict with dictID 0 like an empty
  slot and can step past the table end.

- Legacy formats (v0.1-v0.7, `lib/legacy`, ~26k lines of C) are not
  ported. Upstream's library build defaults to `ZSTD_LEGACY_SUPPORT=0`.
- Speed vs upstream: `tools/parity/BENCH_BASELINE.txt`.
- Multi-threaded compression returns `srcSize_wrong` when accepted input
  exceeds the pledge or a completed frame has received fewer bytes than
  pledged. Upstream can report success when those frames span several jobs,
  leaving the wrong pledged size in the frame header.
- On 32-bit targets the superblock encoder (`ZSTD_c_targetCBlockSize`)
  chooses the long-offset bit packing from the offset codes it emits, as
  the regular block encoder does (`ZSTD_seqToCodes`). Upstream's superblock
  decides from `windowLog > 25`, so an offset needing 25 or more extra bits
  under a smaller window (a large dictionary, or unvalidated external
  sequences) overflows its 32-bit bit container and the frame is corrupt.
  64-bit output is unchanged.
- Shared with upstream (same bytes, wrong result): after
  `ZSTD_compressBegin_usingCDict` with an attached dictionary, a first
  `ZSTD_compressBlock` of 1-7 bytes (stored, not compressed) followed by
  blocks from other memory leaves the dictionary attached with a stale
  index delta, and the later blocks do not decode to their input.
  Upstream only catches this with debug asserts. Dropping the dictionary
  when the window moves also changes the (valid) output of ordinary
  block sequences, so it is left as upstream has it.
- `zstd/lib/libzstd.a` in the vendored tree predates the vendored sources
  and does not match them (e.g. streaming with unknown size); compare
  against a build of the sources (`tools/parity` builds one).
