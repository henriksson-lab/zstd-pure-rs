# Native application zstd API research

Research date: 2026-11-24. Purpose: identify capabilities a new Rust API should provide from actual native application workflows. C function inventories are supporting evidence; comparison with the current prelude is secondary implementation context. Sources below are moving branch snapshots accessed on this date, not release guarantees; attempted fixed-tag pages were unavailable. Inventories cover inspected files, not every call in each repository. Prioritize reusable contexts, buffer control, streaming progress/finish, validated options, typed errors, and dictionary workflows.

## ClickHouse server

Actual calls in [`src/Compression/CompressionCodecZSTD.cpp`, master](https://github.com/ClickHouse/ClickHouse/blob/master/src/Compression/CompressionCodecZSTD.cpp): `ZSTD_compressBound`, `ZSTD_createCCtx`, `ZSTD_sizeof_CCtx`, `ZSTD_CCtx_reset`, `ZSTD_CCtx_setParameter`, `ZSTD_compress2`, `ZSTD_isError`, `ZSTD_getErrorName`, `ZSTD_createDCtx`, `ZSTD_decompressDCtx`.

The codec pools contexts, resets with `ZSTD_reset_session_and_parameters`, sets `ZSTD_c_compressionLevel`, and optionally sets `ZSTD_c_enableLongDistanceMatching=1` plus `ZSTD_c_windowLog`. `ZSTD_sizeof_CCtx` controls memory accounting and retention thresholds. Cleanup occurs through context wrappers outside this inspected file.

API consequence: no missing function export here. Prioritize reset isolation, LDM/window-log behavior, repeated context reuse, and error handling. The local `ZSTD_sizeof_CCtx` explicitly returns an approximate Rust allocation footprint; ClickHouse's jemalloc-specific assumption of one C context plus one workspace does not translate directly to multiple Rust allocations. A Rust adaptation needs Rust-aware accounting rather than copying that arithmetic.

## PostgreSQL pg_dump

Actual calls in [`src/bin/pg_dump/compress_zstd.c`, master](https://github.com/postgres/postgres/blob/master/src/bin/pg_dump/compress_zstd.c) ([official source rendering](https://doxygen.postgresql.org/compress__zstd_8c_source.html)): `ZSTD_createCStream`, `ZSTD_CCtx_setParameter`, `ZSTD_compressStream2`, `ZSTD_freeCStream`, `ZSTD_createDStream`, `ZSTD_decompressStream`, `ZSTD_freeDStream`, `ZSTD_CStreamOutSize`, `ZSTD_DStreamInSize`, `ZSTD_DStreamOutSize`, `ZSTD_isError`, `ZSTD_getErrorName`.

It sets `ZSTD_c_compressionLevel` and optionally `ZSTD_c_enableLongDistanceMatching`. Compression uses `ZSTD_e_continue` while writing and loops with `ZSTD_e_end` until the return value is zero on close. Decompression preserves input positions across calls and accommodates small caller output buffers.

API consequence: existing function exports cover these calls. Validate partial consumption, output backpressure, repeated end calls, and lifetime of buffered data across writes. `ZSTD_inBuffer`, `ZSTD_outBuffer`, and `ZSTD_EndDirective` are already public; their Rust ownership/signature differences require adaptation. The inspected current source does not set `ZSTD_c_nbWorkers`; do not infer worker configuration from general PostgreSQL compression documentation.

## RocksDB

Actual calls in [`util/compression.h`, main](https://github.com/meta/rocksdb/blob/main/util/compression.h): `ZSTD_createCCtx`, `ZSTD_createCCtx_advanced`, `ZSTD_freeCCtx`, `ZSTD_createDCtx`, `ZSTD_createDCtx_advanced`, `ZSTD_freeDCtx`, `ZSTD_createCDict`, `ZSTD_freeCDict`, `ZSTD_CCtx_setParameter`, `ZSTD_isError`. Configuration includes compression level and `ZSTD_c_checksumFlag=1`. The advanced creators are selected under a Windows/jemalloc/static-linking conditional.

Actual calls in [`util/compression.cc`, main](https://github.com/meta/rocksdb/blob/main/util/compression.cc), streaming and trainer sections: `ZSTD_compressStream2`, `ZSTD_decompressStream`, `ZSTD_CCtx_reset`, `ZSTD_DCtx_reset`, `ZSTD_isError`, `ZDICT_trainFromBuffer`, `ZDICT_finalizeDictionary`, `ZDICT_isError`. Streaming compression uses `ZSTD_e_end`; resets use `ZSTD_reset_session_only`.

API consequence: all these identifiers are exported, but allocator callbacks are intentionally ignored by the Rust implementation. This matters to the observed advanced-creator branch. Preserve checksum configuration across session-only resets and validate dictionary training/finalization behavior. This is a partial file survey, not a complete current RocksDB codec inventory.

Additional primary evidence: the [RocksDB developer's upstream zstd issue from 2023](https://github.com/facebook/zstd/issues/3711) explicitly reports calls to `ZSTD_compress_usingDict`, `ZSTD_compress_usingCDict`, `ZSTD_decompress_usingDict`, `ZSTD_decompress_usingDDict`; treat this as historical evidence rather than confirmation of the current main branch. A [2025 upstream stabilization request](https://github.com/facebook/zstd/issues/4283) reports long-standing RocksDB use of `ZSTD_createDDict_byReference`. These names are also exported; the local by-reference DDict implementation copies bytes, so its memory/performance contract differs.

## MySQL network packets

Actual calls in [`mysys/my_compress.cc`, trunk](https://github.com/mysql/mysql-server/blob/trunk/mysys/my_compress.cc): `ZSTD_createCCtx`, `ZSTD_freeCCtx`, `ZSTD_createDCtx`, `ZSTD_freeDCtx`, `ZSTD_compressBound`, `ZSTD_compressCCtx`, `ZSTD_decompressDCtx`, `ZSTD_isError`, `ZSTD_getErrorName`.

MySQL lazily creates per-network contexts, compresses each packet with an explicit compression level, and rejects decompression if the returned size differs from the packet's expected output size. It can discard compressed output when it is larger than the original.

API consequence: no missing exports in this file. Reusable context compression and decompression with explicit buffer sizes cover the integration; Rust slices replace C pointer/length pairs. Test independent packet reuse and exact decompressed length checks in a future adapter.

## ClickHouse C++ client

Actual calls in [`clickhouse/base/compressed.cpp`, master](https://github.com/ClickHouse/clickhouse-cpp/blob/master/clickhouse/base/compressed.cpp): `ZSTD_compress`, `ZSTD_decompress`, `ZSTD_compressBound`, `ZSTD_isError`, `ZSTD_getErrorName`. It passes the `ZSTD_fast` integer as compression level to the one-shot compressor.

API consequence: this is a minimal baseline already covered by the public prelude. No block-decoder internal exports are required by this client file.

## Local evidence and recommendations

`src/lib.rs` re-exports all functions above. Relevant parameter values are available through the exported enums, rather than necessarily as bare crate-root names. C consumers cannot directly link this Rust crate solely because names match: signatures and object ownership differ, and a C ABI layer would be separate work.

Local semantic evidence: `src/compress/zstd_compress.rs` documents `ZSTD_sizeof_CCtx` as approximate and `ZSTD_customAllocBox` as using the global allocator; `src/decompress/zstd_ddict.rs` documents copying in `ZSTD_createDDict_byReference` and reporting the by-reference footprint. These are behavior/accounting issues, not absent exports. Do not expose unchecked internals to address them.

## Design priorities for a new Rust API

The evidence supports these capability priorities, independently of current C-shaped exports:

| Priority | New Rust capability | Consumer evidence | Suggested design |
| --- | --- | --- | --- |
| Must have | One-shot encode/decode with caller-owned output buffers and an allocating convenience API | ClickHouse C++ client; MySQL packet codec | Offer `compress_into`/`decompress_into` plus Vec-returning helpers; report bytes written through `Result` |
| Must have | Reusable compressor/decompressor contexts | MySQL lazy per-connection objects; ClickHouse pooled contexts | Own context state in safe reusable objects, support Send where sound, and document reset behavior after both success and failure |
| Must have | Compression options | ClickHouse level, window log and LDM; RocksDB checksum flag | Typed options/builder with validated values and fallible setters; checksum and level are core, LDM/window tuning may be advanced options |
| Must have | Incremental streaming with explicit finish and backpressure | PostgreSQL archiver; RocksDB streaming classes | Expose bytes consumed/written plus progress/end status; provide std::io adapters on top; finish must drain output until complete |
| Must have | Useful errors and exact output length | MySQL rejects wrong output length; every inspected codec checks zstd errors | Typed errors preserving upstream code/name; distinguish malformed/truncated input, unsupported options and destination-too-small; avoid raw size_t error sentinels |
| Important | Prepared dictionaries reusable across many operations | RocksDB CDict construction and historical dictionary codec use | Safe owned dictionary handles; explicit raw-content versus trained-dictionary input; shared handles where sound |
| Important | Dictionary training and finalization | RocksDB actual ZDICT calls | Separate trainer API accepting samples and capacity/options; return trained dictionary bytes; validate sample boundaries |
| Specialized | Borrowed dictionaries | RocksDB by-reference evidence | Optional lifetime-bound or Arc-backed handles with truthful allocation/accounting behavior; do not promise zero-copy while copying |
| Specialized | Memory usage reporting and pool retention controls | ClickHouse sizeof-based accounting/eviction | Approximate owned capacity metrics and application-controlled pooling; avoid promising C allocator layout |
| Specialized | Custom allocator integration | RocksDB conditional advanced creators | Only design if a target Rust consumer needs it; an ignored callback descriptor is not a useful new-API feature |

The application sample supports keeping block/Huffman/FSE internals private. It does not establish absence of specialized users elsewhere. Reset should clearly distinguish keeping options/dictionaries for the next session from clearing all configuration, since both behaviors occur in production source. Context pooling is best enabled through reusable safe types rather than hidden mandatory global pools.
