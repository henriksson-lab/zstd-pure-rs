# Plan: idiomatic Rust API for 0.3.0

Status: proposal for review. Input: `docs/ZSTD_API_RESEARCH.md` and its
inventories. Nothing here is implemented yet.

## Goals and constraints

- A safe, `Result`-based API that covers the P0 and P1 capabilities from the
  research: bulk and streaming compression/decompression, configuration,
  dictionaries, prefixes, frame inspection, dictionary training, and workers.
- **Built only on the public C-style prelude.** The new layer adds no `unsafe`
  and calls no internals, so the soundness boundary stays at the prelude
  (GH #3). Where the prelude lacks something, add the upstream function 1-1
  first, then wrap it.
- **Output stays bit-identical.** The wrappers only sequence prelude calls, so
  frames match upstream for the same parameters.
- The C-style prelude stays as is. The new layer sits beside it.

## Shape

New public module tree (names are proposals, see "Open decisions"):

```text
zstd_pure_rs::
  Error, ErrorKind, Result                  // error.rs
  compress(src, level) -> Result<Vec<u8>>   // convenience
  decompress(src, limit) -> Result<Vec<u8>>
  bulk::{Compressor, Decompressor}
  stream::{Encoder, Decoder, Progress, DecodeStatus}
  io::{Writer, Reader}                      // std::io adapters over stream::
  dict::{EncoderDictionary, DecoderDictionary, DictKind, train, finalize}
  frame::{content_size, compressed_size, header, dict_id, FrameHeader, ContentSize}
  options::{CompressOptions, DecompressOptions, Strategy}
```

### Errors

- `Error` wraps the upstream `ErrorCode` (already in `common::error`) and
  implements `std::error::Error` + `Display` via `ZSTD_getErrorName`.
- `ErrorKind` is `#[non_exhaustive]`, grouping codes into what callers branch
  on: `Corrupted`, `DstTooSmall`, `WindowTooLarge`, `DictionaryMismatch`,
  `Unsupported` (e.g. workers without `mt`), `InvalidParameter`, `Other`.
- "Needs more input/output" is never an error. It is reported through
  `Progress`/`DecodeStatus`.

### Options

- `CompressOptions`: builder with `level`, `checksum`, `content_size`
  (default on), `dict_id` (default on), `window_log`, `long_distance`,
  `workers`, `pledged_size`, plus an escape hatch
  `set_raw(ZSTD_cParameter, i32)` for the advanced parameters. Applied
  with `ZSTD_CCtx_setParameter`, validated eagerly, and errors returned from
  the setter.
- `DecompressOptions`: `max_window_log`, `max_output` (total decoded-size
  limit, separate from the window limit), `frames: FramePolicy::{Single,
  Concatenated}` (default `Concatenated` for bulk, `Single` available for
  streams), `ignore_checksum`.
- Unknown and empty source sizes are distinct: `pledged_size(Option<u64>)`.

### Bulk (`bulk::Compressor` / `Decompressor`)

- Own a `Box<ZSTD_CCtx>` / `Box<ZSTD_DCtx>`; reusable across packets
  (MySQL/ClickHouse pattern).
- `compress_into(&mut self, src, dst: &mut [u8]) -> Result<usize>` and
  `compress(&mut self, src) -> Result<Vec<u8>>` (sized via
  `ZSTD_compressBound`); both go through `ZSTD_compress2` so options apply,
  as python-zstandard does.
- `decompress_into(src, dst) -> Result<usize>`;
  `decompress(src, limit) -> Result<Vec<u8>>`. That uses the frame content size
  when present and ≤ limit, otherwise grows in steps up to `limit`, and never
  trusts the header for allocation beyond `limit`.
- `reset_session()` keeps options and dictionary; `reset_all()` clears them
  (`ZSTD_reset_session_only` / `ZSTD_reset_session_and_parameters`).
- `set_dictionary(&EncoderDictionary)`, `load_dictionary(&[u8], DictKind)`,
  `set_prefix(&[u8])` (next frame only; copies, documented as such).
- `memory_usage()` → `ZSTD_sizeof_CCtx` (documented as an estimate).

### Streaming (`stream::Encoder` / `Decoder`)

Low-level, no I/O, caller-owned buffers (curl/CPython/pg_dump pattern):

- `Encoder::write(&mut self, input: &[u8], output: &mut [u8]) -> Result<Progress>`
  (`ZSTD_e_continue`), `flush(output) -> Result<Progress>`,
  `finish(output) -> Result<Progress>`. `Progress { consumed, produced,
  remaining }`, where `remaining == 0` means flush/finish complete. Repeated
  `finish` calls drain the frame.
- `Decoder::read(&mut self, input: &[u8], output: &mut [u8]) ->
  Result<DecodeStatus>` with `{ consumed, produced, frame_finished: bool,
  hint }` mapped from the now upstream-exact `ZSTD_decompressStream`
  (`frame_finished` iff return 0). Because of upstream's hostage byte,
  `consumed` may stop one byte short until output is drained; documented, and
  the `io::Reader` hides it.
- `FramePolicy::Single`: after `frame_finished` the decoder refuses further
  input until `reset_session()`. Unused input is simply what wasn't consumed
  (systemd/libarchive pattern).
- Skippable frames: skipped, not an error. Trailing non-zstd bytes: error in
  `Concatenated` mode, left unconsumed in `Single` mode. Truncated input at
  EOF: `ErrorKind::Corrupted` from `io::Reader`, a status the caller sees
  for `stream::Decoder`.

### `std::io` adapters (`io::Writer<W>` / `io::Reader<R>`)

- `Writer<W: Write>`: `Write` impl. `flush()` maps to `ZSTD_e_flush` and
  writes everything, `finish(self) -> Result<W>` writes the epilogue, and
  `Drop` attempts finish but ignores errors (documented: call `finish`).
- `Reader<R: BufRead>`: `Read` impl. With `FramePolicy::Single` it stops at
  the frame end without consuming further bytes from `R` (it uses `BufRead`
  to only `consume` what was used), and `into_inner()` returns `R` positioned
  after the frame.

### Dictionaries (`dict::`)

- `EncoderDictionary::new(bytes, level, DictKind)` → `ZSTD_createCDict_advanced`;
  `DecoderDictionary::new(bytes, DictKind)` → `ZSTD_createDDict_advanced`.
  Both own their data, are `Send + Sync`, and are shareable via `Arc`.
- `DictKind::{Auto, Raw, Trained}` ↔ `ZSTD_dct_*`.
- `dict::train(samples: &[&[u8]], max_size) -> Result<Vec<u8>>`,
  `dict::finalize(content, samples, options) -> Result<Vec<u8>>` over
  `ZDICT_trainFromBuffer` / `ZDICT_finalizeDictionary`.
- **Prerequisite (perf):** `ZSTD_CCtx_refCDict` currently clones the whole
  CDict on every attach, which makes `set_dictionary` cost O(dict) per
  packet. Before shipping, change the CCtx to hold the CDict by `Arc` (a
  Rust-side ownership change with no behavioral divergence), or document the cost.

### Frame inspection (`frame::`)

- `content_size(src) -> Result<ContentSize>` where
  `ContentSize::{Known(u64), Unknown}` and malformed is an `Err`
  (`ZSTD_getFrameContentSize`'s two sentinels split apart).
- `compressed_size(src) -> Result<usize>` (`ZSTD_findFrameCompressedSize`),
  `header(src) -> Result<FrameHeader>` (`ZSTD_getFrameHeader`),
  `dict_id(src) -> Option<NonZeroU32>`, `decompress_bound(src)`.

### Workers

`CompressOptions::workers(n)`: with the `mt` feature it sets
`ZSTD_c_nbWorkers`, and without it returns `ErrorKind::Unsupported`
when `n > 0`. Shared pools (`ZSTD_CCtx_refThreadPool`) are P2 and left out of 0.3.0.

### Out of scope for 0.3.0

Static/no-alloc contexts, custom allocators (already divergent),
block-level API, `Sequence` APIs, legacy formats, stable-output-buffer mode.
They remain reachable through the C-style prelude where they exist.

## Validation

The research's seven acceptance scenarios become integration tests in
`tests/rust_api.rs`:

1. Reused bulk context across packets; exact sizes; `DstTooSmall`.
2. Fragmented input and tiny outputs; repeated flush/finish until drained.
3. Two concatenated frames under both policies; consumed position and
   trailing bytes recovered via `Reader::into_inner`.
4. Skippable, empty and truncated frames; unknown content size; window and
   output limits.
5. `reset_session` keeps options and dictionaries; `reset_all` clears them;
   the prefix applies to one frame only.
6. Shared `Arc<DecoderDictionary>` across threads; train + finalize; wrong
   dictionary gives `DictionaryMismatch`.
7. `workers(2)` with and without `mt`.

Plus: every frame produced by the new layer is byte-compared with the
equivalent C-style prelude call and cross-decoded by upstream `zstd`.

## Work order

1. `Error`/`ErrorKind`, `frame::`, options (small, no state).
2. `bulk::` and the convenience functions.
3. `stream::` and then `io::`.
4. `dict::`, after the `Arc<CDict>` change, measured with the existing bench.
5. Tests above, docs, README section, version notes.

## Naming (decided)

Names derive from upstream concepts, not from another crate's API: naming
after another crate would make it harder to audit that each wrapper maps
1-1 onto the upstream functions underneath, which puts the translation at
risk. Each wrapper's doc comment names the prelude functions it calls, and
`FUNCTIONS.md` lists them, so every path from the Rust layer to upstream
stays traceable.

## Open decisions

- **Default frame policy** for `io::Reader`: `Concatenated` (matches the
  `zstd` CLI and the `zstd` crate) is recommended.
- Whether `Error` should also be returned by the C-style prelude helpers
  (no; keep the prelude C-shaped).
