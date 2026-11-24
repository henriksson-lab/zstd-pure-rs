# System and archive consumer research

Surveyed 2026-11-24. Sources are fixed release tags, not a claim about latest releases. Inventories below record calls in the named adapter files, not every use across their repositories. Compared against the working tree's `src/lib.rs::prelude`; all listed C function names are already exported. Safe Rust signatures differ from C, and export presence does not establish behavioral compatibility.

## curl 8.11.0

HTTP content decoding calls `ZSTD_createDStream`, `ZSTD_decompressStream`, `ZSTD_isError`, `ZSTD_freeDStream`. No explicit `ZSTD_initDStream` is used: creation must yield a ready decoder. Each input chunk can require repeated decoder calls with a reusable fixed-size output buffer, including calls after all input has been consumed if output was full. All are stable `zstd.h` functions; no extra export is indicated. A useful compatibility case is fragmented network input with output smaller than a decompressed block.

Source: [curl content_encoding.c at curl-8_11_0, lines 683–758](https://github.com/curl/curl/blob/curl-8_11_0/lib/content_encoding.c#L683-L758).

## libarchive 3.7.7

The writer calls `ZSTD_createCStream`, `ZSTD_freeCStream`, `ZSTD_maxCLevel`, `ZSTD_minCLevel`, `ZSTD_versionNumber`, `ZSTD_cParam_getBounds`, `ZSTD_CStreamOutSize`, `ZSTD_initCStream`, `ZSTD_CCtx_setParameter`, `ZSTD_compressStream`, `ZSTD_endStream`, `ZSTD_CCtx_reset`, `ZSTD_isError`, `ZSTD_getErrorName`. Relevant parameters are `ZSTD_c_nbWorkers`, `ZSTD_c_windowLog`, and `ZSTD_reset_session_only`. It repeatedly ends a frame until the result is zero, then resets while retaining parameters for frame-per-file output. These are stable functions. Rust already exposes the names; worker support requires the `mt` feature. The writer sets the worker parameter without checking that setter's result, so unsupported workers could silently fall back to single-thread operation in an adaptation.

Source: [libarchive zstd writer at v3.7.7](https://github.com/libarchive/libarchive/blob/v3.7.7/libarchive/archive_write_add_filter_zstd.c), especially lines 137, 162, 237–245, 310–317, 342–373 and 425–476.

The reader calls `ZSTD_DStreamOutSize`, `ZSTD_createDStream`, `ZSTD_freeDStream`, `ZSTD_initDStream`, `ZSTD_decompressStream`, `ZSTD_isError`, `ZSTD_getErrorName`. It detects ordinary and skippable frame magic itself, initializes at frame boundaries, and treats nonzero decoder return as an incomplete frame. A compatibility scenario should include concatenated frames, skippable frames, and truncated final frames. All function names are already public and stable.

Source: [libarchive zstd reader at v3.7.7, lines 157–277](https://github.com/libarchive/libarchive/blob/v3.7.7/libarchive/archive_read_support_filter_zstd.c#L157-L277).

## systemd 256

`src/basic/compress.c` dynamically resolves and uses these stable functions: `ZSTD_CCtx_setParameter`, `ZSTD_compress`, `ZSTD_compressStream2`, `ZSTD_createCCtx`, `ZSTD_createDCtx`, `ZSTD_CStreamInSize`, `ZSTD_CStreamOutSize`, `ZSTD_decompressStream`, `ZSTD_DStreamInSize`, `ZSTD_DStreamOutSize`, `ZSTD_freeCCtx`, `ZSTD_freeDCtx`, `ZSTD_getErrorCode`, `ZSTD_getErrorName`, `ZSTD_getFrameContentSize`, `ZSTD_isError`. Free functions are invoked via cleanup wrappers. Actual operations include compression level zero, `ZSTD_c_checksumFlag=1`, stream directives `ZSTD_e_continue`/`ZSTD_e_end`, partial output, and concatenated-frame decoding. Its decompression loop expressly relies on zero return at a frame boundary without consuming subsequent-frame bytes. All names exist in Rust; boundary behavior needs auditing.

Source: [systemd compress.c at v256](https://github.com/systemd/systemd/blob/v256/src/basic/compress.c), notably lines 68–76, 256–278, 385–434, 965–1045 and 1062–1145. The dynamically loaded symbol declarations alone were not treated as execution evidence; operation bodies and cleanup macros were inspected.

## Linux 6.12

These are the kernel's own `zstd_*` adapters calling an in-tree zstd implementation. They are evidence for capabilities, not a request to export Linux's lowercase wrapper names from a userspace crate.

The compression adapter calls `ZSTD_CCtx_reset`, `ZSTD_CCtx_setPledgedSrcSize`, `ZSTD_CCtx_setParameter`, `ZSTD_minCLevel`, `ZSTD_maxCLevel`, `ZSTD_defaultCLevel`, `ZSTD_compressBound`, `ZSTD_getParams`, `ZSTD_getCParams`, `ZSTD_estimateCCtxSize_usingCParams`, `ZSTD_initStaticCCtx`, `ZSTD_createCCtx_advanced`, `ZSTD_freeCCtx`, `ZSTD_createCDict_advanced`, `ZSTD_freeCDict`, `ZSTD_compress2`, `ZSTD_compress_usingCDict`, `ZSTD_estimateCStreamSize_usingCParams`, `ZSTD_initStaticCStream`, `ZSTD_isError`, `ZSTD_compressStream`, `ZSTD_flushStream`, `ZSTD_endStream`. It sets match-search, frame-header and source-size parameters. Kernel source size zero is translated to upstream's `ZSTD_CONTENTSIZE_UNKNOWN`. Dictionary creation uses `ZSTD_dlm_byRef` and `ZSTD_dct_auto` with custom memory.

Source: [Linux compression adapter at v6.12](https://github.com/torvalds/linux/blob/v6.12/lib/zstd/zstd_compress_module.c).

The decompression adapter calls `ZSTD_isError`, `ZSTD_getErrorCode`, `ZSTD_getErrorName`, `ZSTD_estimateDCtxSize`, `ZSTD_createDCtx_advanced`, `ZSTD_freeDCtx`, `ZSTD_createDDict_advanced`, `ZSTD_freeDDict`, `ZSTD_initStaticDCtx`, `ZSTD_decompressDCtx`, `ZSTD_decompress_usingDDict`, `ZSTD_estimateDStreamSize`, `ZSTD_initStaticDStream`, `ZSTD_resetDStream`, `ZSTD_decompressStream`, `ZSTD_findFrameCompressedSize`, `ZSTD_getFrameHeader`. Dictionary creation again requests by-reference loading. Workspace estimation, static initialization, advanced allocators and frame-header inspection belong to upstream's static-linking-only/advanced surface, so stable-only coverage would miss meaningful consumers.

Source: [Linux decompression adapter at v6.12](https://github.com/torvalds/linux/blob/v6.12/lib/zstd/zstd_decompress_module.c).

Actual filesystem demand: Btrfs sizes reusable workspaces using both stream estimates and caps the compression window at log 17. Squashfs allocates an estimated workspace once, initializes a static decoder per block, and cycles page-sized output buffers. These adapters need bounded memory and predictable allocation, not simply a function with an `initStatic` name.

Sources: [Btrfs zstd adapter at v6.12](https://github.com/torvalds/linux/blob/v6.12/fs/btrfs/zstd.c#L23-L38), [Btrfs workspace sizing](https://github.com/torvalds/linux/blob/v6.12/fs/btrfs/zstd.c#L147-L160), [Squashfs zstd adapter](https://github.com/torvalds/linux/blob/v6.12/fs/squashfs/zstd_wrapper.c#L27-L128).

## Design inputs for a new Rust API

The sampled callers motivate the following user-facing contracts independently of the existing C-style exports:

- An incremental decoder should report input consumed, output produced, frame completion and whether more input/output is needed. Preserve unused input at each frame boundary; let the caller explicitly select single-frame versus concatenated-frame decoding. This supports network decoding, archive boundaries, prefix inspection and trailing data.
- A streaming encoder needs explicit continue, flush and finish operations with repeatable draining into small buffers. Finishing is complete only when all buffered output and the frame trailer have been delivered. Expose reset with retained settings for frame-per-file archives.
- Context creation should be ready for ordinary streaming without a separate mandatory init step. Reusable caller buffers should work across invocations without retaining their addresses.
- Provide typed options for compression level, checksum, window limit and workers, plus level/bounds queries. Report unsupported multithreading at configuration time. Feature availability should be visible to callers.
- Offer frame metadata/content-size inspection and structured errors that distinguish insufficient output, allocation failure and malformed/truncated input.
- Treat fixed-workspace, custom-allocation and borrowed dictionary modes as specialized designs with explicit lifetime/allocation contracts. An owned dictionary mode is sufficient for the mainstream archive/network sample, while the Linux adapter demonstrates why claiming no-allocation support requires more than an initializer name.

## Secondary comparison with current exports

No missing export was identified in this sample. Prioritize consumer-shaped integration checks for legacy and modern streams, partial output, fresh contexts without explicit initialization, concatenated/skippable/truncated frames, retained parameters after reset, and `nbWorkers` with/without `mt`.

Concrete boundary audit lead: Rust `ZSTD_decompressStream` at approximately `src/decompress/zstd_decompress.rs:8716` resets and continues when a frame completes with input left. This appears inconsistent with systemd's documented reliance on stopping at the completed frame. This is a code-reading finding, not a reproduced failing test.

Allocation semantics need separate treatment: `ZSTD_initStaticCCtx`/`ZSTD_initStaticDCtx` put Rust context headers in workspace, but contexts contain growable vectors; this does not establish a fully allocation-free workspace implementation. The repository explicitly documents that `ZSTD_customMem` callbacks are stored but never invoked and DDict by-reference requests copy. These differences matter to kernel-style consumers. The crate also requires `std`, so kernel deployment is outside present support even though names match.
