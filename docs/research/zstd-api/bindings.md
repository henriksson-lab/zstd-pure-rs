# Binding consumers of upstream zstd

Research date: 2026-11-24. These are verified call-site samples from release tags, not an exhaustive symbol census. Local comparison is against the current working tree's `src/lib.rs` prelude. All function names below are already publicly re-exported there; this sample does not establish any additional function that needs exposing.

## Rust zstd-safe in zstd-rs v0.13.3

[Release source](https://github.com/gyscos/zstd-rs/blob/v0.13.3/zstd-safe/src/lib.rs).

Actual `zstd_sys::` calls include:

- Basic/context: `ZSTD_compress`, `ZSTD_compressBound`, `ZSTD_decompress`, `ZSTD_createCCtx`, `ZSTD_freeCCtx`, `ZSTD_createDCtx`, `ZSTD_freeDCtx`, `ZSTD_compressCCtx`, `ZSTD_compress2`, `ZSTD_decompressDCtx`.
- Streaming: `ZSTD_initCStream`, `ZSTD_initDStream`, `ZSTD_compressStream`, `ZSTD_compressStream2`, `ZSTD_flushStream`, `ZSTD_endStream`, `ZSTD_decompressStream`, `ZSTD_CStreamInSize`, `ZSTD_CStreamOutSize`, `ZSTD_DStreamInSize`, `ZSTD_DStreamOutSize`.
- Reuse/dictionaries: `ZSTD_CCtx_reset`, `ZSTD_DCtx_reset`, `ZSTD_CCtx_setParameter`, `ZSTD_DCtx_setParameter`, `ZSTD_CCtx_setPledgedSrcSize`, `ZSTD_CCtx_loadDictionary`, `ZSTD_DCtx_loadDictionary`, `ZSTD_CCtx_refPrefix`, `ZSTD_DCtx_refPrefix`, `ZSTD_CCtx_refCDict`, `ZSTD_DCtx_refDDict`, `ZSTD_compress_usingDict`, `ZSTD_compress_usingCDict`, `ZSTD_decompress_usingDict`, `ZSTD_decompress_usingDDict`.
- Experimental examples: `ZSTD_CCtx_refThreadPool`, `ZSTD_createThreadPool`, `ZSTD_freeThreadPool`, `ZSTD_copyCCtx`, `ZSTD_copyDCtx`, `ZSTD_compressBlock`, `ZSTD_decompressBlock`, `ZSTD_insertBlock`, `ZSTD_createDDict_byReference`.
- Metadata/training examples: `ZSTD_findFrameCompressedSize`, `ZSTD_getFrameContentSize`, `ZSTD_findDecompressedSize`, `ZSTD_getDictID_fromFrame`, `ZSTD_getDictID_fromDict`, `ZDICT_trainFromBuffer`, `ZDICT_getDictID`.

Parameter forwarding includes compression level/window/hash/chain/search/min-match/strategy, content-size/checksum/dict-ID flags, LDM, worker/job/overlap controls; experimental decoding includes format, stable output, checksum ignoring, multiple dictionaries. Thread pools and borrowed dictionaries carry lifetime constraints in this wrapper.

## python-zstandard 0.23.0 C extension

[compressor.c](https://github.com/indygreg/python-zstandard/blob/0.23.0/c-ext/compressor.c) calls `ZSTD_createCCtx`, `ZSTD_freeCCtx`, `ZSTD_createCCtxParams`, `ZSTD_freeCCtxParams`, `ZSTD_CCtx_setParametersUsingCCtxParams`, `ZSTD_CCtx_refCDict`, `ZSTD_CCtx_loadDictionary_advanced`, `ZSTD_getFrameProgression`, `ZSTD_sizeof_CCtx`, `ZSTD_CStreamInSize`, `ZSTD_CStreamOutSize`, `ZSTD_CCtx_reset`, `ZSTD_CCtx_setPledgedSrcSize`, `ZSTD_compressBound`, `ZSTD_compressStream2`, `ZSTD_isError`, `ZSTD_getErrorName`, `ZSTD_maxCLevel`.

`setup_cctx` loads undigested dictionaries with `ZSTD_dlm_byRef` and the dictionary's content type. Constructor options map to compression level, content-size/checksum/dict-ID flags, and `nbWorkers`. Even the one-shot `compress()` method uses `compressStream2(..., ZSTD_e_end)` to honor frame options; merely providing `ZSTD_compress` would not meet this consumer's requirements.

[decompressor.c](https://github.com/indygreg/python-zstandard/blob/0.23.0/c-ext/decompressor.c) verifies context reuse with `ZSTD_DCtx_reset(..., ZSTD_reset_session_only)`, a memory limit through `ZSTD_DCtx_setMaxWindowSize`, `ZSTD_DCtx_setParameter(..., ZSTD_d_format, ...)`, prepared dictionary attachment through `ZSTD_DCtx_refDDict`, and context sizing through `ZSTD_sizeof_DCtx`; allocation/free and stream sizing calls are also present.

## CPython 3.14.0 compression.zstd

[compressor.c](https://github.com/python/cpython/blob/v3.14.0/Modules/_zstd/compressor.c) calls `ZSTD_minCLevel`, `ZSTD_maxCLevel`, `ZSTD_CCtx_setParameter`, `ZSTD_createCDict`, `ZSTD_freeCDict`, `ZSTD_compressBound`, `ZSTD_compressStream2`, `ZSTD_CCtx_reset`, `ZSTD_CCtx_setPledgedSrcSize`, and context allocation/free. Its streaming paths support continue, flush, and end; the MT continue loop depends on input/output progress. This makes partial-buffer and flush-return semantics essential.

[decompressor.c](https://github.com/python/cpython/blob/v3.14.0/Modules/_zstd/decompressor.c) calls `ZSTD_createDDict`, `ZSTD_DCtx_setParameter`, `ZSTD_DCtx_refDDict`, `ZSTD_DCtx_loadDictionary`, `ZSTD_DCtx_refPrefix`, `ZSTD_decompressStream`, `ZSTD_DCtx_reset`, `ZSTD_isError`. The decoder stops at a frame boundary when the return value is zero and preserves unconsumed input. Output limits cause it to resume the same context with a new output buffer.

[_zstdmodule.c](https://github.com/python/cpython/blob/v3.14.0/Modules/_zstd/_zstdmodule.c) calls `ZDICT_trainFromBuffer`, `ZDICT_finalizeDictionary`, `ZDICT_isError`, `ZSTD_findFrameCompressedSize`, `ZSTD_getFrameContentSize`, `ZSTD_getDictID_fromFrame`, `ZSTD_getErrorName`. Finalization passes the requested compression level, notification level zero, and dict ID zero. Dictionary construction also calls `ZSTD_getDictID_fromDict` in [zstddict.c](https://github.com/python/cpython/blob/v3.14.0/Modules/_zstd/zstddict.c).

## Implications for a new Rust API

The strongest design signal is stateful workflows rather than one free function per C symbol:

- Offer reusable bulk encoder/decoder objects plus convenience one-shot functions. Context allocation and reset should normally be internal details, with an explicit reset/reconfigure operation for users who need it.
- Offer `Read`/`Write` streaming adapters and a lower-level incremental interface returning consumed bytes, produced bytes, and frame status. Preserve the distinction between flushing a block and ending a frame; support tiny output buffers and repeated draining without losing input.
- Use encoder/decoder option builders for compression level, frame checksum/content size, dictionary ID, window/memory limits, LDM, and worker settings. Keep experimental tuning separate from the stable configuration contract, since bindings distinguish these too.
- Model prepared encoder and decoder dictionaries as reusable owned objects; allow sharing across contexts. If a borrowed or zero-copy dictionary API is offered, express its lifetime in the type system. Treat a prefix as applying to a specific subsequent frame, separately from a persistent dictionary.
- Offer frame inspection returning explicit known/unknown content size, dictionary ID, and compressed-frame extent. Unknown content size must not become an allocation size or be mistaken for corruption.
- Offer dictionary training and finalization as separate operations. CPython uses both; a trainer-only API would omit a demonstrated workflow.
- Add optional introspection (memory use and compression progress) and advanced shared-pool control only after the basic workflows are solid. The latter needs an owned/shared handle or a lifetime-bound borrow.

These are API design recommendations inferred from inspected consumer control flow; they do not establish that any proposed Rust interface has been implemented or tested.

## Secondary check of the existing C style exports

The evidence supports retaining the existing context, modern streaming, parameter, prepared-dictionary, prefix, frame-inspection, and training exports. It does not support widening visibility of compressor or entropy internals.

Coverage should distinguish names from behavior. The Rust README documents that by-reference DDicts copy and custom allocator callbacks are not invoked. Those are semantic differences, not missing exports. Likewise `ZSTD_CCtx_refThreadPool` is already exported under `std`; its implementation stores a pool address and should be checked for actual shared-pool behavior and ownership before claiming compatibility with zstd-safe's experimental pool wrapper. The external Rust wrapper constrains the pool lifetime; a direct port cannot assume equivalent lifetime checking from its name alone.

Suggested validation priorities inferred from consumer control flow: (1) bounded-output streaming with repeat flush/end calls; (2) reset and dictionary/prefix retention; (3) frame completion and unconsumed-input handling; (4) option forwarding, including worker settings and max decoder window; (5) advanced dictionary and trainer behavior. These are proposed compatibility checks, not failures established by this research.

No actual use of `ZSTD_createCCtxParams_advanced` was established in these inspected samples. It should not be prioritized solely because an internal implementation exists.
