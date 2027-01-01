# Bugs in upstream Zstandard

- Format: 1
- Upstream: Zstandard 1.6.0 with later security fixes (local branch v1.6.0-sec), commit 04475fa291d5caf2c9f9b13e2786fe2e5dba203c
- Audited: 2027-01-02, unknown number of rounds
- Not covered: everything that our notes, the history of the port and upstream's later fixes do not point to; `lib/legacy`, assembly and vector code, big-endian systems, `contrib/`, `zlibWrapper/`, the benchmark programs; 32-bit and Windows problems were only read

Collected on 2027-01-02, after the port had been hardened, from our notes, the history of the port, and the differences between the C code and the port. It is thus not the result of a new audit of the whole C code. The list was compiled by an AI model and has not been checked by a person.

Commit 04475fa29 exists only in our copy of upstream's repository. It is v1.6.0 (916e8e70b) plus 25 later commits of upstream; `docs/UPSTREAM_SYNC.md` lists them. Bugs that upstream had fixed by then are not listed, although our audits found some of them independently. Those that upstream fixed afterwards are listed, with the commit.

### ZSTD-B001: ZSTD_compressSequences writes far outside of its literal buffer when a sequence runs past the source
- Type: integer (CWE-191)
- Effect: memory-write
- Trigger: api
- Input: option
- Severity: medium
- Security: possible
- Evidence: sanitizer
- Location: lib/compress/zstd_compress.c:6900 and 6936, ZSTD_transferSequences_noDelim
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: unknown
- Port: fixed

In the mode without block delimiters, a match that is split over blocks can leave a rest shorter than `minMatch` in a block that ends before the match does. The function then moves the end of the block back by `bytesAdjustment`, measured to the end of the literals of the sequence. If these lie in an earlier block, the adjustment is larger than the block, `iend` ends up before `ip`, and the length of the last literals wraps to about 4 GiB in `U32`.

It takes sequences that are longer than the source. They are invalid, and `zstd.h` leaves invalid sequences undefined when `ZSTD_c_validateSequences` is 0. With 1, it promises an error, but the faulty path leaves the loop before `ZSTD_validateSequence` is called, so the promise is not kept. The run with AddressSanitizer in our notes (commit 03e9b94) was without validation; the case with validation is from reading.

Expected: `externalSequences_invalid`. The port returns this (`tests/audit_round9_compress.rs`).

### ZSTD-B002: The sequence compression functions use unprepared state with nbWorkers above 0
- Type: logic (CWE-476)
- Effect: crash
- Trigger: api
- Input: option
- Severity: medium
- Security: no
- Evidence: sanitizer
- Location: lib/compress/zstd_compress.c:7155, ZSTD_compressSequences; lib/compress/zstd_compress.c:8186, ZSTD_compressSequencesAndLiterals
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: unknown
- Port: fixed

`ZSTD_CCtx_init_compressStream2` prepares only the multi-threaded context when `ZSTD_c_nbWorkers` is at least 1 and the source is larger than 512 KB. The sequence functions then go on with the single-threaded state, which has not been set up. On a new context this is a null pointer access, seen on 2027-01-02 with 2 MB of text, its own valid sequences and two workers. On a context that was used before, the state of the previous frame is used; that gave a valid frame in the one case tried, which depends on the earlier parameters being compatible.

`zstd.h` does not say that the combination is unsupported. Expected: an error, or single-threaded compression. The port returns `parameter_unsupported`. `ZSTD_compressSequencesAndLiterals` has the same call and was only read.

### ZSTD-B003: Block-level compression with a dictionary gives undecodable data after a block of 1 to 7 bytes
- Type: logic
- Effect: wrong-result
- Trigger: api
- Input: option
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: lib/compress/zstd_compress.c:4806, ZSTD_compressContinue_internal; lib/compress/zstd_compress_internal.h:1405, ZSTD_window_update
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: unknown
- Port: fixed

After `ZSTD_compressBegin_usingCDict`, a small dictionary is attached, and its matches are only right while it lies directly before the current segment. If a first block of 1 to 7 bytes is followed by a block from another place in memory, the first one is too small to be kept as a separate segment, and the gap it leaves makes every offset into the dictionary too short. Frame compression drops the dictionary in this situation (`ZSTD_checkDictValidity`), but `ZSTD_compressBlock` does not call that function. Only an `assert` in `ZSTD_buildSeqStore` notices it.

Seen on 2027-01-02 with a dictionary of 20,000 bytes, first blocks of 1, 5 and 7 bytes and levels 1, 3, 5, 9, 13 and 19: `ZSTD_decompressBlock` rejected the second block in all 18 cases. With first blocks of 8 or 100 bytes all was well. `ZSTD_compressBlock` is deprecated, but still public. The port drops the dictionary, and passed all 30 cases.

### ZSTD-B004: ZSTD_compressBlock accepts blocks larger than its buffers when the announced size is small
- Type: validation (CWE-787)
- Effect: memory-write
- Trigger: api
- Input: option
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: lib/compress/zstd_compress.c:4867, ZSTD_compressBlock_deprecated
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: unknown
- Port: fixed

`ZSTD_resetCCtx_internal` sizes the literal and sequence buffers by `blockSizeMax`, which is limited by the announced source size (`pledgedSrcSize`). `ZSTD_compressBlock` checks the block against `ZSTD_getBlockSize`, which only takes the window and the maximum block size into account. A block that is larger than announced is thus compressed into buffers that are too small; the announced size is only compared afterwards.

It was found with random calls by `zstd-parity capiseq` (`ZSTD_compressBegin_usingCDict_advanced` with an announced size of 0), where the optimal parser wrote through a null pointer. That other calls write outside of the literal buffer is from reading. Expected: `srcSize_wrong` before compressing, as the port does.

### ZSTD-B005: Concatenating several files into one of the inputs destroys that input
- Type: logic
- Effect: false-success
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: programs/fileio.c:2645, FIO_compressMultipleFilenames; programs/fileio.c:3584, FIO_decompressMultipleFilenames
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: unknown
- Port: fixed

`FIO_openDstFile` refuses an output that is the same file as the source. With several sources and one output, it is called without a source name, so the check is skipped, and the files are not compared later either. With `-f`, the input is removed before it is read.

`zstd -f a b -o a` ended with exit code 0 and the message that two files were compressed, but the result contained only `b`; the data of `a` were gone. `zstd -d -f a.zst b.zst -o a.zst` loses `a.zst` too, but then ends with exit code 1. With one source, `zstd -f b -o b` is refused, as expected. The port refuses in all these cases.

### ZSTD-B006: Memory needed for large tables wraps on 32-bit systems
- Type: integer (CWE-190)
- Effect: memory-write
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: lib/compress/zstd_compress.c:1713 and 1784, ZSTD_sizeof_matchState and ZSTD_estimateCCtxSize_usingCCtxParams_internal; lib/compress/zstd_cwksp.h:461, ZSTD_cwksp_reserve_table
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: unknown
- Port: fixed

Since upstream commit f7219934b, which is included here, each table fits in a 32-bit `size_t`, but the sum is not checked. `hashLog` 29 and `chainLog` 29 are within the limits and need 2 GiB each, together 0 modulo 2^32, so a workspace for little more than the other buffers is allocated. `ZSTD_cwksp_reserve_table` compares `tableEnd + bytes` with the end of the space. That addition wraps too if the workspace lies in the upper half of the address space, and the tables are then accepted although they do not fit. Lower down, the result is a correct `memory_allocation` error.

It requires a 32-bit build, a source size that is unknown or very large, and these options. Nothing was run, as no 32-bit environment was available. The size estimates are wrong for the same reason. The port checks the sums and returns `memory_allocation`.

### ZSTD-B007: Target block size with offsets of 32 MiB or more gives damaged frames on 32-bit systems
- Type: logic
- Effect: wrong-result
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: lib/compress/zstd_compress_superblock.c:176, ZSTD_compressSubBlock_sequences
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: unknown
- Port: fixed

With `ZSTD_c_targetCBlockSize`, whether offsets are written in two parts is decided by `windowLog > 25`. Offsets can be longer than the window if they go into a dictionary, which stays valid as a whole while a part of it is within the window. With a large dictionary and a smaller window, an offset code of 25 or more is then written in one part and does not fit in the 32-bit bit container with the bits that are still there. The regular encoder decides from the offset codes themselves (`ZSTD_seqToCodes`), which is right.

64-bit builds are not affected. The port decides from the offset codes; its test of this fails on 32-bit if the rule above is used (`tests/audit_round8_compress.rs`).

### ZSTD-B008: The legacy dictionary trainer reads past its buffer if the samples contain the guard noise
- Type: memory (CWE-125)
- Effect: memory-read
- Trigger: malformed-file
- Input: user
- Severity: medium
- Security: possible
- Evidence: read
- Location: lib/dictBuilder/zdict.c:137, ZDICT_count; lib/dictBuilder/zdict.c:1129, ZDICT_trainFromBuffer_legacy
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: unknown
- Port: fixed

`ZDICT_count` compares two positions without a limit. It relies on 32 bytes of noise behind the samples to end every comparison. The noise is always the same, so samples that contain the sequence themselves, after the same bytes as at the end of the buffer, are equal up to the end, and the comparison goes on behind it.

Only `ZDICT_trainFromBuffer_legacy` and `zstd --train-legacy` use this function. The port stops at the end of the buffer.

### ZSTD-B009: The fastCover optimizer does not check f before it allocates
- Type: validation (CWE-789)
- Effect: resource-exhaustion
- Trigger: invalid-option
- Input: option
- Severity: low
- Security: no
- Evidence: read
- Location: lib/dictBuilder/fastcover.c:697, ZDICT_optimizeTrainFromBuffer_fastCover
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: unknown
- Port: fixed

`FASTCOVER_checkParameters` limits `f` to 31, but it is called after `FASTCOVER_ctx_init`, which has by then allocated and filled `1 << f` counters of 4 bytes. `f` of 32 to 35 asks for 16 to 128 GiB, and the shift is undefined from 64. `ZDICT_trainFromBuffer_fastCover` checks first. The port returns `parameter_outOfBound`.

### ZSTD-B010: The dictionary optimizers do not end for the largest k
- Type: integer (CWE-835)
- Effect: hang
- Trigger: invalid-option
- Input: option
- Severity: low
- Security: no
- Evidence: read
- Location: lib/dictBuilder/cover.c:1309, ZDICT_optimizeTrainFromBuffer_cover; lib/dictBuilder/fastcover.c:710, ZDICT_optimizeTrainFromBuffer_fastCover
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: unknown
- Port: fixed

The loop `for (k = kMinK; k <= kMaxK; k += kStepSize)` is always true for `k = UINT_MAX`, as `k` wraps to 0. It then tries all values again and again. The port stops when `k` would overflow.

### ZSTD-B011: The size estimates by level do not end for the largest level
- Type: integer (CWE-835)
- Effect: hang
- Trigger: invalid-option
- Input: option
- Severity: low
- Security: no
- Evidence: read
- Location: lib/compress/zstd_compress.c:1852, ZSTD_estimateCCtxSize; lib/compress/zstd_compress.c:1911, ZSTD_estimateCStreamSize
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: unknown
- Port: fixed

The functions go through all levels up to the one given, without limiting it to `ZSTD_maxCLevel()` as compression does. Values far above the maximum take very long, and `INT_MAX` overflows the signed counter, which is undefined and normally an endless loop. The port stops at the maximum level.

### ZSTD-B012: ZSTD_DECOMPRESSION_MARGIN is wrong if the block size is an expression
- Type: logic
- Effect: wrong-result
- Trigger: api
- Input: option
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: lib/zstd.h:1660, ZSTD_DECOMPRESSION_MARGIN
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: unknown
- Port: not-applicable

The divisor `blockSize` has no parentheses in the macro. With `1u << 17` as block size and 1,000,000 bytes, the result is 444,755,345,430 instead of 131,118. Too large a margin wastes memory, or overflows. The port has a function instead of a macro.

### ZSTD-B013: Recursion with -f follows symbolic links in a circle
- Type: resource (CWE-674)
- Effect: hang
- Trigger: option
- Input: user
- Severity: medium
- Security: possible
- Evidence: reproduced
- Location: programs/util.c:1270, UTIL_prepareFileList
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: https://github.com/facebook/zstd/issues/4081; fixed in: development commit f8ebfae68 (2026-12-02), not in a release as of v1.6.0
- Port: not-applicable

With `-r -f`, symbolic links are followed without remembering the directories above. A link to a directory above is followed until the system gives up, after about 40 levels. With one link, each file was processed about 40 times; with three such links in one tree, `zstd -r -f -t` had not ended after 10 seconds, as the number of paths grows exponentially. The port has no `-r`.

### ZSTD-B014: Recursion waits forever for a named pipe
- Type: validation
- Effect: hang
- Trigger: option
- Input: local
- Severity: medium
- Security: possible
- Evidence: reproduced
- Location: programs/util.c:1273, UTIL_prepareFileList
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: unknown; fixed in: development commit 75f39ebe3 (2026-12-04), not in a release as of v1.6.0
- Port: not-applicable

`-r` adds everything that is not a directory to the list of files. Opening a named pipe that nobody writes to blocks, so `zstd -r` on a directory with a pipe does not end. Pipes named on the command line are supported on purpose. The port has no `-r`.

### ZSTD-B015: --output-dir-mirror=/ reads before the start of a string
- Type: memory (CWE-125)
- Effect: memory-read
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: programs/util.c:1424, convertPathnameToDirName; programs/fileio.c:1319, FIO_createFilename_fromOutDir
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: unknown; fixed in: development commit 42aeb1f5b (2026-12-04), not in a release as of v1.6.0
- Port: not-applicable

For a file in the top directory, `convertPathnameToDirName` turns `/file` into an empty string, and `FIO_createFilename_fromOutDir` then reads the character before it. The port does not have the option.

### ZSTD-B016: --output-dir-flat on Windows overwrites files whose names differ only in case
- Type: logic
- Effect: false-success
- Trigger: option
- Input: user
- Severity: medium
- Security: no
- Evidence: read
- Location: programs/fileio.c:1246, FIO_checkFilenameCollisions
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: https://github.com/facebook/zstd/issues/5134; fixed in: development commit 2a83dc5cd (2026-12-15), not in a release as of v1.6.0
- Port: not-applicable

The check for inputs with the same output name compares exactly, and splits paths only at `\`. Windows normally ignores case, and the output name is also split at `/`. Two inputs can thus write the same output, and with `-f --rm` the data of the first are lost, with exit code 0. The port does not have the option.

### ZSTD-B017: zstd -l shows a dictionary ID although the frames differ
- Type: logic
- Effect: wrong-result
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: programs/fileio.c:3715, FIO_analyzeFrames
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: https://github.com/facebook/zstd/issues/4985; fixed in: development commit a0391b6fd (2026-12-14), not in a release as of v1.6.0
- Port: not-applicable

0 means both "no frame yet" and "different IDs". With frames for the dictionaries 1000, 2000 and 1000, `zstd -lv` warned that it shows 0, and then showed 1000. A frame without dictionary followed by one with a dictionary is not noticed at all. The port has no `-l`.

### ZSTD-B018: Frames in old formats fail if their header arrives in pieces
- Type: logic
- Effect: rejects-valid
- Trigger: api
- Input: user
- Severity: medium
- Security: no
- Evidence: read
- Location: lib/decompress/zstd_decompress.c:2240, ZSTD_decompressStream
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: https://github.com/facebook/zstd/issues/4802; fixed in: development commit 8e67f08ca (2026-12-09), not in a release as of v1.6.0
- Port: not-applicable

Frames of zstd v0.1 to v0.7 are only recognized if the current call to `ZSTD_decompressStream` starts with the magic number and at least 5 bytes. If the first call gives 1 to 4 bytes, the frame is rejected. This concerns builds with `ZSTD_LEGACY_SUPPORT`. The port does not decode these formats.

### ZSTD-B019: The help says that -M is in megabytes
- Type: docs
- Effect: cosmetic
- Trigger: option
- Input: option
- Severity: low
- Security: no
- Evidence: read
- Location: programs/zstdcli.c:279, usageAdvanced; programs/README.md:241
- Upstream: found in 04475fa291d5; latest checked: 9943ea1f2693 (2027-01-02); reported: unknown; fixed in: development commit 4903dfb42 (2026-11-30), not in a release as of v1.6.0
- Port: not-applicable

`-M200` sets a limit of 200 bytes, not 200 MB, and decompression then fails. The help of the port does not state a unit.
