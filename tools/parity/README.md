# zstd-parity

Differential checks of zstd-pure-rs against the vendored upstream C library
(`../../zstd/lib`, compiled by `build.rs` with `ZSTD_DISABLE_ASM`, no legacy
formats). Both sides go through the same public API calls. This is a
standalone cargo workspace, not part of the published crate.

```sh
cd tools/parity
cargo run --release -- parity                  # full grid (~1 h; debug assertions on)
cargo run --release -- parity "level3 cdict"   # substring filter on the case label
cargo run --release -- decparams               # decoder parameters vs upstream
cargo run --release -- dapiseq 0 20000 32       # decoder API call sequences (seeds, count, threads)
cargo build --profile perf && ./target/perf/zstd-parity bench --check BENCH_BASELINE.txt
```

## parity

Every case label is `<config> <dict mode> <api> <input>`:

- configs: levels -5..22, flag combinations, every strategy, window logs,
  targetCBlockSize, block splitter levels, literal compression modes, row
  match finder modes, magicless format, forceMaxWindow, srcSizeHint,
  maxBlockSize, and on a larger input LDM, MT (2/4 workers, job size,
  overlap log, rsyncable);
- dict modes: none, `ZSTD_CCtx_loadDictionary`, `ZSTD_CCtx_refCDict`,
  `ZSTD_CCtx_refPrefix`;
- APIs: `ZSTD_compress2`, `ZSTD_compressStream2` with small input chunks,
  with a small output buffer, and with `ZSTD_e_flush` after every chunk.

For each case it reports:

- `COMPRESS MISMATCH`: different bytes. The Rust frame is decoded with
  upstream; `(Rust frame decodes correctly)` means a parity gap,
  `** RUST FRAME CORRUPT **` means a correctness bug.
- `COMPRESS RESULT MISMATCH`: one side errored (`Rust PANIC` if it panicked).
- `DECODE MISMATCH`: for identical frames, the streaming decoder call trace
  `(return value, input pos, output pos)` differs from upstream for one of
  three chunkings, or the output differs.

`PARITY_DUMP=dir` writes `c.zst`, `rs.zst` (and `dict.bin`) for the last
byte mismatch. `PARITY_TRACE=1` prints each streaming compression call.

## extreme

```sh
./target/release/zstd-parity extreme [seed] [count] [filter]
```

Random configurations with parameters at their limits: every strategy,
windowLog / hashLog / chainLog / searchLog at their minimum and maximum,
minMatch 3..7, targetLength 0 and maximum, LDM with hash log / min match /
bucket size / hash rate extremes, row match finder modes, tiny and huge
`srcSizeHint`, pledged sizes, max block size, block splitter,
targetCBlockSize, workers; raw and full dictionaries (loaded, CDict with
forced attach or copy, prefix, dedicated dictionary search); one-shot or
streamed with chunks down to 1 byte; inputs crossing small windows several
times. Compressed bytes must equal upstream's and decode back with the
Rust decoder. `EXTREME_VERBOSE=1` prints each case label to stderr.
Multi-threaded cases do not flush (upstream's output then depends on thread
timing).

Index overflow correction normally starts near 3.5 GB of input. Building
both sides with upstream's `ZSTD_WINDOW_OVERFLOW_CORRECT_FREQUENTLY`
(the C library with `ZSTD_PARITY_OCF=1`, the crate with
`--cfg zstd_overflow_correct_frequently`) corrects as soon as
`ZSTD_window_canOverflowCorrect` allows, so `parity` and `extreme` compare
the correction paths on small inputs:

```sh
ZSTD_PARITY_OCF=1 RUSTFLAGS="--cfg zstd_overflow_correct_frequently" \
    cargo run --release --target-dir target/ocf -- parity
```

## decparams

Decoder parameters (`ZSTD_d_stableOutBuffer`, `ZSTD_d_refMultipleDDicts`,
`ZSTD_d_maxBlockSize`, `ZSTD_d_disableHuffmanAssembly`) compared as call
traces, including error cases, plus a byte check of
`ZDICT_finalizeDictionary`.

## mtfuzz, dictfuzz

```sh
./target/release/zstd-parity mtfuzz [seed] [count] [max input size]
./target/release/zstd-parity mtone <seed> [reps]      # rerun one mtfuzz case, hashes per run
./target/release/zstd-parity mtmem <MB> <workers> <ldm 0/1> <c|rust>   # peak RSS of a long MT stream
./target/release/zstd-parity dictfuzz [seed] [count]
./target/release/zstd-parity dictcheck                # upstream's results for the round-7 optimizer regressions
```

`mtfuzz` generates multi-threaded compression cases (1-8 workers, job size
from the minimum to 1 GB, overlap log, rsyncable, LDM, window log,
strategy, advanced parameters, the three dictionary modes, exact or wrong
pledged sizes, stable buffers, a compression level changed mid-stream, and
chunked streaming with flushes into small or large output buffers) and
compares the bytes with upstream; identical frames are also decoded with
upstream. Upstream's job boundaries depend on worker timing when a flush
stops on a full output buffer, so for those cases only the Rust frame's
validity is checked. `MTFUZZ_RUST_ONLY=1` skips upstream and checks the
round trip with the Rust decoder (for sanitizer builds).

`dictfuzz` runs every trainer, both optimizers, `ZDICT_finalizeDictionary`
and `ZDICT_addEntropyTablesFromBuffer` on adversarial sample sets (none,
one, identical, empty, tiny, periodic, random, thousands of tiny samples)
with parameter extremes, and compares return codes and dictionary bytes.
Divergences documented in `docs/PARITY_STATUS.md` are not counted.

## capiseq

```sh
cargo run --release -- capiseq [start] [count] [threads]   # seeds start..start+count
./target/release/zstd-parity capiseq one <seed> [min [dumpdir]]
```

Random, seeded sequences (3-42 calls) of the stateful compression API on one
context, run identically on a Rust and an upstream `ZSTD_CCtx`:
`ZSTD_CCtx_setParameter` / `getParameter` (every parameter, extreme and
invalid values; `nbWorkers` 0 only), `ZSTD_CCtx_setParametersUsingCCtxParams`,
`setCParams` / `setFParams` / `setParams`, `setPledgedSrcSize`, `reset`,
`loadDictionary[_advanced]`, `refPrefix[_advanced]`, `refCDict` (CDicts from
`createCDict`, `_byReference`, `_advanced`, `_advanced2`, all load methods
and content types), `compress2`, `compressCCtx`, `compress_usingDict`,
`compress_usingCDict[_advanced]`, `compress_advanced`, the bufferless API
(`compressBegin*`, `compressContinue`, `compressEnd`, `compressBlock`),
streaming (`compressStream2` with continue/flush/end and growing or tiny
buffers, `compressStream`, `flushStream`, `endStream`, `initCStream*`,
`resetCStream`, with `getFrameProgression` / `toFlushNow` after each call),
`compressSequences`, `compressSequencesAndLiterals` and
`generateSequences`. Return values (error codes included), stream positions
and output bytes must be identical, and every frame must decode back to its
input with both decoders. Rust panics are reported as failures (run the dev
build too: debug assertions count; it uses smaller inputs unless
`CAPISEQ_BIG` is set).

Upstream behaviour that is undefined or documented as different is avoided
by the generator or executor (see the comments in `src/capiseq.rs`).
`one <seed> min` greedily removes calls while the failure stays the same;
`CAPISEQ_ONLY=3,7,8` keeps only those calls; `V=1` prints each call;
`CAPISEQ_TRACE=1` prints seed start/end on stderr (to find the seed that
crashed upstream).

Before upstream S86 its optimal parser read uninitialized CDict memory with
a damaged dictionary, so capiseq made upstream's `ZSTD_malloc` zero its
memory. Since S86 (W9) upstream's output no longer depends on heap
contents there (`capiseq 970000 500 4` and the seeds that showed it,
906156, 909617 and 915854, match with `MALLOC_PERTURB_=170`), so upstream
uses plain `malloc` again. `CAPISEQ_ZERO_HEAP=1` zeroes its allocations
(`csrc/parity_alloc.c`), to tell a heap dependence from a port bug.


## dapiseq

Random seeded call sequences on two decoding contexts per side (switched
between at random): `ZSTD_DCtx_setParameter` (all decoder parameters, valid
and out of range), dictionaries (`loadDictionary*`, `refPrefix`, DDicts by
copy / reference, raw / full / auto), resets, `initDStream*`, streaming
with random input chunks and output sizes (including 0 and stable output),
one-shot calls, bufferless (`decompressBegin*`, `decompressContinue`,
`nextSrcSizeToDecompress`, `nextInputType`, non-contiguous `dst`) and
block-level calls (`decompressBlock`, `insertBlock`), and frame queries.
Inputs are ~130 frames of many shapes from both encoders, block sequences
from `ZSTD_compressBlock`, and mutated / truncated versions of them.
Every return value, position and output byte is compared; differences are
reported as hard (panic, success vs error, different values or output) or
soft (error code only, bytes written before an error). The harness avoids
call orders upstream does not support (a stream not reset after an error)
and the documented divergences (see `docs/PARITY_STATUS.md`). A streaming
or bufferless status or output difference on an input whose mutation
shrank the frame's window (window descriptor, or single-segment content
size) is the documented "offsets beyond the frame's window" class: it is
reported as soft `Window` and ends the sequence.

```sh
./target/release/zstd-parity dapiseq <first seed> <count> <threads>
./target/release/zstd-parity dapiseq -v <seed>     # call log of one sequence
./target/release/zstd-parity dapiseq -min <seed>   # reduce a diverging sequence
```

`DAPISEQ_MISUSE=1` also keeps using a stream after an error or after a
bufferless call without a reset, and counts only Rust panics. (One-shot
calls reset the streaming session first since upstream S82, so the stream
starts over after them in either mode.) Upstream's state is undefined
there. One case corrupts upstream's heap: a stream stopped inside a
skippable frame, then `ZSTD_decompressBegin` (from a bufferless or
block-level call), then more streaming input;
the stale `inPos` overflows the input buffer (`docs/PARITY_STATUS.md`,
upstream memory errors on API misuse). Before each C `ZSTD_decompressStream`
the harness checks for that state (`csrc/parity_dctx.c` reads the
`ZSTD_DCtx` fields); if it is there, the C call is skipped, the Rust call
still runs (a panic is hard), and the sequence ends, counted as soft
`UpstreamUb`. The state is unreachable in valid usage; outside misuse mode
reaching it is reported as a hard "harness bug". `DAPISEQ_C_UB=1` makes the
C call anyway (to reproduce the overflow under AddressSanitizer).
`DAPISEQ_RUST_ONLY=1` runs the Rust side only (its own results drive the
sequence). `DAPISEQ_TRACE_SEED=1` prints each seed before it runs.

## seqdiff, blkdiff (debugging aids)

```sh
./target/release/zstd-parity seqdiff <level> <input> <none|cdict|cdict-attach|load|prefix> [truncate|-] [param=value...]
./target/release/zstd-parity blkdiff <level> <input> <chunk> [nodict]
```

`seqdiff` runs `ZSTD_generateSequences` on both sides (so one-shot
compression) and prints the first differing sequence with its input
position; extra `param=value` pairs use upstream's numeric
`ZSTD_cParameter` ids (e.g. `101=17` for windowLog 17). `blkdiff` uses the
block-level API (`ZSTD_compressBegin_usingDict`, `ZSTD_compressContinue`
per chunk, `ZSTD_compressEnd`) and prints the first differing chunk with its
block headers.

For streaming cases neither applies; `ZSTD_TRACE_SEQ_BLOCK=<n>` makes the
Rust side print block `n`'s window and sequences, and the same print can be
added to a scratch copy of the C library to compare.

## bench

Rust/C time ratios for one-shot compression and decompression at several
levels on a ~4 MB source-code input. `--save FILE` writes a baseline,
`--check FILE` fails when a ratio is more than 15% worse. Ratios cancel
most machine load, but run on an idle machine: under load, individual
ratios moved by up to 0.2 between consecutive runs.
