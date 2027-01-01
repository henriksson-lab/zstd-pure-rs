# Differences from Zstandard

- Format: 1
- Upstream: Zstandard 1.6.0 with later security fixes (local branch v1.6.0-sec), commit 04475fa291d5caf2c9f9b13e2786fe2e5dba203c
- Audited: 2027-01-02, unknown number of rounds
- Not covered: converted from `docs/PARITY_STATUS.md` and `README.md`, with spot checks in the code; not every statement there was checked again

Where the port avoids a bug of upstream, the entry is in `UPSTREAM_BUGS.md`.

### ZSTD-D001: Dictionaries, prefixes and earlier input are copied
- Reason: safety
- Output: content
- Upstream: contexts and dictionaries keep pointers to memory of the caller
- Here: they keep copies, or share ownership

This concerns `ZSTD_createDDict_byReference`, `ZSTD_dlm_byRef`, prefixes, and the bufferless and block-level functions. A reference that outlives the call cannot be expressed safely without lifetimes in the API. It costs memory and a copy.

The compressed bytes can only differ where upstream's depend on the place of the buffers: a prefix or dictionary directly before the input, or input that reuses the memory of earlier input. Both decode to the same data.

### ZSTD-D002: Custom allocators are not called
- Reason: safety
- Output: none
- Upstream: `ZSTD_customMem` is used for all allocations
- Here: it is checked and stored, but the normal allocator is used

### ZSTD-D003: Static contexts still allocate
- Reason: safety
- Output: none
- Upstream: `ZSTD_initStatic*` places everything in the workspace of the caller
- Here: the workspace decides whether creation succeeds, but the context and its buffers are allocated separately

About 100 KB stay allocated for each distinct workspace address.

### ZSTD-D004: Flush and end do not resume pending stable input
- Reason: safety
- Output: none
- Upstream: `ZSTD_flushStream` and `ZSTD_endStream` read the buffer of the caller again with `ZSTD_c_stableInBuffer`
- Here: they return `stabilityCondition_notRespected`; the caller ends with `ZSTD_compressStream2` and the same buffer

### ZSTD-D005: Calls that upstream leaves undefined return errors
- Reason: safety
- Output: none
- Upstream: parameters, sequences and call orders that are not allowed are asserted in debug builds only, or not checked
- Here: they return an error

Examples: parameters that fail `ZSTD_checkCParams` when a static dictionary is created, external sequences with impossible offsets or lengths without `ZSTD_c_validateSequences`, bufferless decoding after a failed block, and sample sizes that do not match the buffer in the dictionary trainers. `docs/PARITY_STATUS.md` has the full list.

### ZSTD-D006: Mixing bufferless or block-level calls into a stream abandons the stream
- Reason: safety
- Output: none
- Upstream: the stream can be resumed, with positions that no longer fit its buffers
- Here: the stream is reset on compression, and returns an error on decompression

### ZSTD-D007: A context is not usable after a failed reset
- Reason: safety
- Output: none
- Upstream: the context keeps its stage after the workspace has been freed
- Here: it has to be started again

### ZSTD-D008: Jobs of the multi-threaded compressor are handed out and collected differently
- Reason: performance
- Output: none
- Upstream: long distance matching runs on the workers in turn, and finished blocks of a running job can be flushed
- Here: long distance matching runs on the calling thread, and a job is flushed when it is complete

If parameters are changed during a frame, or a flush stops at a full output buffer, upstream's own frames depend on the timing of the threads. The frames can then differ here too; they are valid in both.

### ZSTD-D009: Thread pools are shared, and a panic in a job is an error
- Reason: api
- Output: none
- Upstream: the caller keeps the pool alive; there is no Rayon pool
- Here: the context shares ownership of the pool, Rayon pools are possible, and a panic in a worker makes the frame fail

### ZSTD-D010: Estimated and reported sizes differ
- Reason: portability
- Output: numeric
- Upstream: `ZSTD_estimate*Size*` and `ZSTD_sizeof_*` describe the C structures
- Here: they describe the Rust ones

The compressed data are not affected.

### ZSTD-D011: Damaged frames can fail with another error, or where upstream decodes them
- Reason: safety
- Output: none
- Upstream: offsets are not compared with the window, and blocks are decoded into a ring buffer or the buffer of the caller
- Here: only the window is kept as history, and blocks are often decoded into a buffer of the context first

Frames with offsets beyond their own window are invalid. Upstream decodes them if its history happens to reach that far. The error codes `corruption_detected` and `dstSize_tooSmall` can be exchanged, and the bytes written before an error can differ.

### ZSTD-D012: Formats v0.1 to v0.7 are not decoded
- Reason: unsupported
- Output: content
- Upstream: optional in the library, and on by default in the program
- Here: these frames are rejected

### ZSTD-D013: The program has fewer functions
- Reason: unsupported
- Output: none
- Upstream: has `-r`, `--output-dir-flat`, `--output-dir-mirror`, `--filelist`, `--patch-from`, `-l`, `--train` and benchmarks, and can write lz4
- Here: these are missing; the trainers are available in the library

### ZSTD-D014: Files in xz and lz4 format are decoded by other programs
- Reason: portability
- Output: none
- Upstream: uses liblzma and liblz4
- Here: runs `xz` and `lz4`, if found in an absolute directory of `PATH`

A frame that follows a `.lzma` stream in the same file fails here, as the end of such a stream cannot be found without decoding it. Messages differ.

### ZSTD-D015: Output files appear only when they are complete
- Reason: safety
- Output: none
- Upstream: an existing output is removed first, and a partial one removed after a failure
- Here: writes a temporary file next to the output, and renames it at the end

A failed run with `-f` therefore leaves the old output in place. Temporary files are also removed on SIGTERM and SIGHUP. If no temporary file can be created, the output is opened directly, as upstream does.

### ZSTD-D016: Special files and closed streams in the program
- Reason: safety
- Output: none
- Upstream: with `--rm`, writes through a symbolic link to a device and then removes the source without asking; fails if standard input or output is closed
- Here: asks or requires `-f`; closed standard streams behave as `/dev/null`

`--sparse` is not applied to standard output and pipes. Messages that cannot be written are dropped.
