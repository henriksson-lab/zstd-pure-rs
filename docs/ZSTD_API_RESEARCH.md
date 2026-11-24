# Downstream zstd usage to guide a new Rust API

Research date: 2026-11-24.

The new Rust API should cover reusable bulk compression, incremental streaming,
configuration, dictionaries, frame inspection, and dictionary training. These
capabilities recur in actual downstream calls to the original C library. A
small set of Rust types and methods can cover them without reproducing every
upstream function name or legacy initializer.

This is input to a **new API design**, not a checklist of additions to the
existing C-style prelude. The priorities and suggested Rust shapes below are
design recommendations inferred from consumer source. Names are illustrative;
no new API is implemented by this research.

## Scope and evidence

Three parallel investigations covered native applications, language bindings,
and system/archive consumers. The sample contains twelve projects or bindings,
plus Btrfs and Squashfs as examples of kernel consumers. Inventories record
actual calls in selected adapter files, not repository-wide usage counts or
runtime frequency. Binding calls establish supported wrapper capabilities;
they do not measure application demand for every exposed option.

Detailed call inventories and primary source links:

- [Native applications](research/zstd-api/native-consumers.md): ClickHouse,
  PostgreSQL pg_dump, RocksDB, MySQL, and the ClickHouse C++ client. These links
  use moving branches and describe source accessed on the research date.
- [Language bindings](research/zstd-api/bindings.md): zstd-rs v0.13.3,
  python-zstandard 0.23.0, and CPython v3.14.0. Sources use release tags.
- [Systems and archives](research/zstd-api/systems.md): curl 8.11.0,
  libarchive 3.7.7, systemd v256, and Linux v6.12. Sources use release tags.

The release samples are fixed reference points, not claims about latest versions.
RocksDB issue reports are explicitly historical evidence, separate from current
call sites. This is a source survey; adapters were not ported or executed.

## Capabilities to expose

P0 means foundational for the proposed API. P1 means a demonstrated use case
that should have a planned public home. P2 means specialized functionality to
add when a target consumer needs its stronger contract. These are design
priorities, not rankings by measured popularity.

| Priority | Capability | Representative upstream functions actually called | New Rust API direction |
| --- | --- | --- | --- |
| P0 | One-shot compression and decompression | `ZSTD_compress`, `ZSTD_decompress`, `ZSTD_compressBound`, `ZSTD_compressCCtx`, `ZSTD_decompressDCtx`, `ZSTD_compress2` | Allocating convenience helpers plus caller-buffer operations returning bytes written |
| P0 | Reusable state | `ZSTD_createCCtx`, `ZSTD_createDCtx`, `ZSTD_CCtx_reset`, `ZSTD_DCtx_reset` | Owned compressor/decompressor objects; reset session separately from clearing configuration |
| P0 | Incremental compression | `ZSTD_compressStream2`, `ZSTD_compressStream`, `ZSTD_flushStream`, `ZSTD_endStream` | Explicit continue, flush, and finish operations; consumed/produced counts; resumable output draining |
| P0 | Incremental decompression | `ZSTD_decompressStream` | A decoder step with progress and frame completion; preserve unused input; selectable single-frame or concatenated-frame policy |
| P0 | Configuration and limits | `ZSTD_CCtx_setParameter`, `ZSTD_DCtx_setParameter`, `ZSTD_DCtx_setMaxWindowSize`, `ZSTD_CCtx_setPledgedSrcSize` | Validated typed options, decoder window limit, output limits, and optional expected source size |
| P0 | Structured errors | `ZSTD_isError`, `ZSTD_getErrorName`, `ZSTD_getErrorCode` | `Result` with useful error kinds; distinguish errors from normal need-for-input/output states |
| P1 | Reusable dictionaries | `ZSTD_createCDict`, `ZSTD_createDDict`, `ZSTD_CCtx_refCDict`, `ZSTD_DCtx_refDDict`, `ZSTD_CCtx_loadDictionary_advanced` | Owned prepared dictionaries, reusable across operations; distinguish raw bytes from trained dictionary format |
| P1 | Prefix dictionaries | `ZSTD_CCtx_refPrefix`, `ZSTD_DCtx_refPrefix` | A distinct next-frame prefix operation with explicit ownership and scope |
| P1 | Frame and dictionary inspection | `ZSTD_getFrameContentSize`, `ZSTD_findFrameCompressedSize`, `ZSTD_getFrameHeader`, `ZSTD_getDictID_fromFrame`, `ZSTD_getDictID_fromDict` | Typed metadata, optional known size, dictionary ID, and compressed frame extent |
| P1 | Dictionary construction | `ZDICT_trainFromBuffer`, `ZDICT_finalizeDictionary` | Separate training and finalization operations accepting samples/content and options |
| P1 | Parallel compression | `ZSTD_CCtx_setParameter` with `ZSTD_c_nbWorkers` | Explicit worker configuration and unsupported-feature errors |
| P2 | Detailed tuning and introspection | `ZSTD_CCtx_setParametersUsingCCtxParams`, `ZSTD_getCParams`, `ZSTD_sizeof_CCtx`, `ZSTD_getFrameProgression` | Advanced configuration, memory estimates, and progress reporting |
| P2 | Shared execution pools | `ZSTD_createThreadPool`, `ZSTD_CCtx_refThreadPool` | Owned/shared pool handle or lifetime-bound borrow, if needed |
| P2 | Fixed workspace and custom allocation | `ZSTD_estimateCStreamSize_usingCParams`, `ZSTD_initStaticCCtx`, `ZSTD_initStaticDStream`, `ZSTD_createCCtx_advanced` | A separate allocation contract; requires more than exposing similarly named methods |

The consumer evidence behind each row is expanded below and in the linked
inventories. Upstream reference semantics are documented in
[zstd.h v1.5.7](https://github.com/facebook/zstd/blob/v1.5.7/lib/zstd.h) and
[zdict.h v1.5.7](https://github.com/facebook/zstd/blob/v1.5.7/lib/zdict.h).

## What the consumers need

| Consumer | Observed integration | Consequence for the new API |
| --- | --- | --- |
| [ClickHouse server](https://github.com/ClickHouse/ClickHouse/blob/master/src/Compression/CompressionCodecZSTD.cpp) | Pooled contexts, full reset, `compress2`, level/window/LDM settings, context memory accounting | Reuse must be explicit and configuration isolation reliable; expose useful memory accounting for application pools |
| [MySQL network codec](https://github.com/mysql/mysql-server/blob/trunk/mysys/my_compress.cc) | Per-connection contexts, caller-sized buffers, compression bound, exact decoded-size checks | Support repeated independent packets without context allocation per packet; return exact bytes written |
| [ClickHouse C++ client](https://github.com/ClickHouse/clickhouse-cpp/blob/master/clickhouse/base/compressed.cpp) | Simple `compress`/`decompress` and bound checks | Keep the basic API small and easy to call |
| [PostgreSQL pg_dump](https://github.com/postgres/postgres/blob/master/src/bin/pg_dump/compress_zstd.c) | Callback-driven streaming, continue/end directives, repeated finish calls, partial output | Provide incremental primitives beneath `std::io` adapters; finish must be fallible and fully drainable |
| [RocksDB](https://github.com/meta/rocksdb/blob/main/util/compression.cc) | Session reset, streaming compression/decompression, dictionary training and finalization | Preserve configuration during reuse and provide separate training/finalization workflows; see native notes for dictionary and allocator evidence |
| [zstd-rs zstd-safe](https://github.com/gyscos/zstd-rs/blob/v0.13.3/zstd-safe/src/lib.rs) | Bulk and streaming contexts, dictionary/prefix attachment, metadata, advanced pool and block wrappers | A lower-level incremental interface is useful alongside conveniences; specialized wrappers need not all become core API |
| [python-zstandard compressor](https://github.com/indygreg/python-zstandard/blob/0.23.0/c-ext/compressor.c) | Even one-shot compression uses `compressStream2` with end to honor context options; prepared/raw dictionaries and progress queries | Bulk and streaming operations should share the same configuration model |
| [CPython compression.zstd](https://github.com/python/cpython/blob/v3.14.0/Modules/_zstd/decompressor.c) | Output-limited incremental decoding, frame completion, trailing input, reset, dictionaries and prefixes | Expose frame status and consumed bytes; allow decoding to resume after reaching an output limit |
| [curl](https://github.com/curl/curl/blob/curl-8_11_0/lib/content_encoding.c#L683-L758) | Streaming HTTP decoding with fixed output buffers; fresh stream used without explicit init | Ordinary construction should produce a ready decoder; accept fragmented input and output backpressure |
| [libarchive writer](https://github.com/libarchive/libarchive/blob/v3.7.7/libarchive/archive_write_add_filter_zstd.c) and [reader](https://github.com/libarchive/libarchive/blob/v3.7.7/libarchive/archive_read_support_filter_zstd.c) | Repeated end/drain, session reset, worker/window options, concatenated/skippable frame handling | Preserve options across frames and give frame policy a documented meaning |
| [systemd](https://github.com/systemd/systemd/blob/v256/src/basic/compress.c) | Checksum configuration, one-shot and streaming paths, frame-size queries, frame-boundary handling | Inspection and bounded decoding matter beyond file compression; frame completion must be observable |
| [Linux adapters](https://github.com/torvalds/linux/blob/v6.12/lib/zstd/zstd_compress_module.c) | Workspace sizing/static init, custom allocation, parameter selection, dictionaries, streaming | Predictable allocation is a separate specialized capability; kernel-style support is not implied by a general userspace API |

## Contracts to settle before naming methods

### Streaming progress and completion

An incremental operation should report input consumed and output produced, and
make frame completion observable. It must allow small output buffers and
repeated calls that drain buffered output without new input. A remaining-input
hint from the C API should not become a Rust error or a promise of exact bytes
needed. curl, CPython and pg_dump all exercise parts of this contract.

Continue, flush and finish have different meanings. Flush makes pending data
available while keeping the frame open. Finish closes the frame and may require
multiple output buffers. `Write::flush` must have a documented mapping, and
explicit `finish` must return errors; dropping a writer cannot be the only way
to discover a failed trailer write. This is a proposed Rust contract motivated
by the streaming caller loops in the inventories.

### Frame boundaries and unused input

A decoder should support stopping after one frame while leaving subsequent
bytes untouched, as well as an explicit mode for concatenated frames. In
particular, [systemd's loop](https://github.com/systemd/systemd/blob/v256/src/basic/compress.c#L1083-L1087)
relies on observing the completed frame before consuming the next one.
CPython similarly tracks completion and unused input. A high-level reader that
buffers ahead should provide a way to recover buffered trailing data.

Define handling of skippable frames, trailing non-zstd bytes, truncated input,
and empty input. Streaming input exhaustion is not sufficient evidence that a
frame completed. The archive reader and CPython sources make these distinctions
relevant to real adapters.

### Configuration and reuse

Use one configuration model across bulk and streaming operations. Core options
should include compression level, checksum, content-size and dictionary-ID
flags; document what is emitted by default. Distinguish unknown source size
from an empty source. Decoder window limits and total decoded-output limits
serve different purposes and should be separately expressible.

Provide a session reset that retains settings and a way to clear configuration.
RocksDB/libarchive use session-only reset; ClickHouse resets both session and
parameters. Define whether dictionaries persist, how prefixes expire, and how
a failed operation can be reset safely. Avoid accidental state leakage between
pooled users.

Worker options should fail clearly when unsupported. More detailed tuning
(window, LDM, strategy, search parameters) can live in an advanced options
surface. An experimental C parameter number should not automatically become a
permanent Rust API commitment.

### Ownership and memory

Prepared dictionaries should be reusable owned objects, with sharing where
sound. A borrowed dictionary or pool must encode its lifetime or hold shared
ownership. A one-frame prefix should remain distinct from a persistent
dictionary. Copying may be a valid implementation choice, but should not be
advertised as zero-copy.

Keep caller-buffer bulk operations available for packet and database codecs.
Allocating decode helpers need a size/output limit policy: a frame's advertised
content size may be unknown or unsuitable for allocation. Report unknown size
separately from malformed metadata.

Memory usage estimates can help application pools; distinguish estimates from
exact allocator accounting. Fixed-workspace/no-allocation support needs its
own design. [Squashfs](https://github.com/torvalds/linux/blob/v6.12/fs/squashfs/zstd_wrapper.c)
and [Btrfs](https://github.com/torvalds/linux/blob/v6.12/fs/btrfs/zstd.c)
demonstrate that this is a real requirement for some consumers, while the
repository currently requires `std`.

## Suggested public shape

The following is a design outline, not a finalized signature proposal:

- Convenience `compress`/`decompress` functions, including bounded allocating
  decode, and caller-buffer variants such as `compress_into`/`decompress_into`.
- Reusable `Compressor` and `Decompressor` objects configured through typed
  options, returning `Result` and exact output lengths.
- Incremental encoder/decoder primitives with consumed/produced counts,
  frame-completion status and explicit finish/flush behavior; `std::io` adapters
  built on those primitives.
- Prepared compression/decompression dictionary types, explicit raw/trained
  dictionary selection, and next-frame prefix support.
- Frame/dictionary inspection functions and dictionary training/finalization.
- An advanced surface for specialized tuning, memory/progress queries and,
  when required, shared pools or stronger allocation contracts.

Context allocation/free functions can become constructors and `Drop`; multiple
legacy initialization routines can become options plus reset. The new API does
not need one public Rust function for every C spelling. Block compression is
present in zstd-safe's experimental wrappers, but the sampled application
adapters do not establish a need to make block, Huffman, FSE or matcher internals
part of the initial public design.

## Validation scenarios for the eventual API

These are proposed acceptance cases derived from the consumers, not tests run
as part of this survey:

1. Reuse a bulk context across independent packets, checking exact decoded size
   and behavior when the destination is too small.
2. Stream fragmented input through tiny output buffers; drain after input is
   consumed; repeat flush/finish until complete.
3. Decode two concatenated frames with both policies; verify the consumed-input
   position when stopping after the first frame and recover trailing bytes.
4. Exercise skippable, empty and truncated frames, unknown content size and
   decoder window/output limits.
5. Reset a context while retaining options/dictionaries, then reset all settings;
   verify that a prefix applies only to its intended frame.
6. Reuse/share prepared dictionaries, train and finalize dictionaries separately,
   and validate dictionary mismatches.
7. Configure workers with and without parallel-compression support and check
   that unsupported settings are reported.

## Relationship to the current implementation

The sampled C function names are already exported by the working tree's
prelude. That is secondary context, not a reason to preserve its shape in the
new API. The comparison used the working tree, which contained existing edits;
it was not an audit of a released crate.

The existing implementation documents copying for by-reference DDicts and
ignoring custom allocator callbacks. Static initialization places context
headers in workspace but does not establish allocation-free operation for
their growable buffers. These matter when deciding which new contracts can
honestly be offered.

One code-reading lead deserves validation before reusing streaming behavior:
`ZSTD_decompressStream` in `src/decompress/zstd_decompress.rs` resets and
continues when a completed frame has remaining input. This appears inconsistent
with the frame-boundary behavior relied on by systemd. It is not a reproduced
test failure. The new API should specify its boundary contract independently.
