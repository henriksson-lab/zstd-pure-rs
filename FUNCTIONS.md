# C → Rust function mapping

One C function ↔ one Rust function, so code-complexity-comparator stays useful. Table is seeded per module and grown as translation proceeds.

**Machine-readable mirror: [`ccc_mapping.toml`](ccc_mapping.toml).** Every pair in this file is also pinned there for `ccc-rs compare --mapping ccc_mapping.toml`, which prevents fingerprint fallback from introducing spurious matches.

Legend: `skel` = skeleton (returns clean error / no-op — no panic), `impl` = implemented, `test` = tested against deep-comparator.

## Module summary (as of current revision)

| Module | Status |
|---|---|
| `common/{bits, mem, error, zstd_common, xxhash, debug, bitstream, entropy_common, fse_decompress, zstd_internal, pool, threading}` | **Impl** (incl. `repStartValue`, `ZSTD_invalidateRepCodes`, the reusable worker-pool backend, and the `std`-backed threading shim) |
| `decompress/{huf_decompress, zstd_decompress_block, zstd_ddict, zstd_decompress}` | **Impl**. Magic-prefix dict entropy tables load via `ZSTD_DCtx_loadDictionary` / `ZSTD_decompress_insertDictionary` / `ZSTD_loadDEntropy`, and DDict full-dict creation exposes the raw content slice while reparsing entropy when attached to a DCtx; the one-shot `ZSTD_decompress_usingDict` stays raw-content only. |
| `compress/{hist, fse_compress, huf_compress, zstd_compress_literals, zstd_compress_sequences, zstd_fast, zstd_double_fast, zstd_lazy, zstd_preSplit, zstd_compress}` | **Impl** (including lazy/hash-chain/row-hash wrappers and the full btlazy2 DUBT path through `updateDUBT` / `insertDUBT1` / `DUBT_find{Best,BetterDict}Match`) |
| `compress/zstd_ldm` | **Impl**. Types, gear-hash rolling, bucket hash table, backward-match helpers, prefix/ext-dict sequence generation, outer driver, skip helpers, blockCompress, and btopt/btultra LDM-candidate handoff are live. |
| `compress/zstd_opt` | **Impl**. Price helpers, rescaleFreqs, hash3, binary-tree match gathering, optLdm wiring, `noDict`/`extDict`/`dictMatchState` optimal parser paths, and `compressBlock_bt{opt,ultra,ultra2}` entries are live. |
| `compress/match_state` | Struct + window helpers **impl**; overflow correction + resolvers + dict/entropy/LDM bridges ported |
| `compress/seq_store` | Struct + offbase helpers + `getSequenceLength` **impl** |
| `compress/zstd_compress_superblock` | **Impl**. `targetCBlockSize` routes through live superblock compression via `ZSTD_compressSuperBlock()`. |
| `compress/zstdmt_compress` | **Impl (worker-thread backend)**. Buffer/seq/CCtx pools, MT stream orchestration, serial LDM/raw-sequence preparation, job queueing, ordered flush, attached thread-pool support, upstream-style round-buffer sizing, pre-dispatch dst-buffer pool handoff, worker-`CCtx` pool round-tripping, completion cleanup, and size/progression APIs are live. |

## lib/common/

### error_private.c / error_private.h → common::error

| C symbol | Rust symbol | Status |
| --- | --- | --- |
| `ERR_getErrorString` | `common::error::ERR_getErrorString` | impl |
| `ERR_getErrorName`  | `common::error::ERR_getErrorName` | impl |
| `ERR_isError`       | `common::error::ERR_isError` | impl |
| `ERR_getErrorCode`  | `common::error::ERR_getErrorCode` | impl |

### zstd_common.c → common::zstd_common

| C symbol | Rust symbol | Status |
| --- | --- | --- |
| `ZSTD_versionNumber` | `common::zstd_common::ZSTD_versionNumber` | impl |
| `ZSTD_versionString` | `common::zstd_common::ZSTD_versionString` | impl |
| `ZSTD_isError`       | `common::zstd_common::ZSTD_isError` | impl |
| `ZSTD_getErrorName`  | `common::zstd_common::ZSTD_getErrorName` | impl |
| `ZSTD_getErrorCode`  | `common::zstd_common::ZSTD_getErrorCode` | impl |

### bits.h → common::bits

| C symbol | Rust symbol | Status |
| --- | --- | --- |
| `ZSTD_countTrailingZeros32` | `common::bits::ZSTD_countTrailingZeros32` | impl |
| `ZSTD_countLeadingZeros32`  | `common::bits::ZSTD_countLeadingZeros32` | impl |
| `ZSTD_countTrailingZeros64` | `common::bits::ZSTD_countTrailingZeros64` | impl |
| `ZSTD_countLeadingZeros64`  | `common::bits::ZSTD_countLeadingZeros64` | impl |
| `ZSTD_highbit32`            | `common::bits::ZSTD_highbit32` | impl |
| `ZSTD_NbCommonBytes`        | `common::bits::ZSTD_NbCommonBytes` | impl |
| `BIT_highbit32`             | `common::bits::BIT_highbit32` | impl |

### bitstream.h → common::bitstream

| C symbol | Rust symbol | Status |
| --- | --- | --- |
| `BIT_initCStream`    | `common::bitstream::BIT_initCStream` | impl |
| `BIT_addBits`        | `common::bitstream::BIT_addBits` | impl |
| `BIT_addBitsFast`    | `common::bitstream::BIT_addBitsFast` | impl |
| `BIT_flushBits`      | `common::bitstream::BIT_flushBits` | impl |
| `BIT_flushBitsFast`  | `common::bitstream::BIT_flushBitsFast` | impl |
| `BIT_closeCStream`   | `common::bitstream::BIT_closeCStream` | impl |
| `BIT_initDStream`    | `common::bitstream::BIT_initDStream` | impl |
| `BIT_lookBits`       | `common::bitstream::BIT_lookBits` | impl |
| `BIT_lookBitsFast`   | `common::bitstream::BIT_lookBitsFast` | impl |
| `BIT_readBits`       | `common::bitstream::BIT_readBits` | impl |
| `BIT_readBitsFast`   | `common::bitstream::BIT_readBitsFast` | impl |
| `BIT_reloadDStream`  | `common::bitstream::BIT_reloadDStream` | impl |
| `BIT_endOfDStream`   | `common::bitstream::BIT_endOfDStream` | impl |

### mem.h → common::mem

| C symbol | Rust symbol | Status |
| --- | --- | --- |
| `MEM_isLittleEndian`   | `common::mem::is_little_endian` | impl |
| `MEM_read16`           | `common::mem::MEM_read16` | impl |
| `MEM_read24`           | `common::mem::MEM_read24` | impl |
| `MEM_read32`           | `common::mem::MEM_read32` | impl |
| `MEM_read64`           | `common::mem::MEM_read64` | impl |
| `MEM_readST`           | `common::mem::MEM_readST` | impl |
| `MEM_write16`          | `common::mem::MEM_write16` | impl |
| `MEM_write32`          | `common::mem::MEM_write32` | impl |
| `MEM_write64`          | `common::mem::MEM_write64` | impl |
| `MEM_readLE16/24/32/64`| `common::mem::MEM_readLE*` | impl |
| `MEM_writeLE16/24/32/64` | `common::mem::MEM_writeLE*` | impl |
| `MEM_readBE32/64` + `MEM_writeBE32/64` | `common::mem::MEM_{read,write}BE*` | impl |

### xxhash.h/.c → common::xxhash
Complete function list deferred; skeleton module only.

### entropy_common.c → common::entropy_common
| C symbol | Rust symbol | Status |
| --- | --- | --- |
| `FSE_versionNumber`        | `common::entropy_common::FSE_versionNumber` | impl |
| `FSE_isError`              | `common::entropy_common::FSE_isError` | impl |
| `FSE_getErrorName`         | `common::entropy_common::FSE_getErrorName` | impl |
| `HUF_isError`              | `common::entropy_common::HUF_isError` | impl |
| `HUF_getErrorName`         | `common::entropy_common::HUF_getErrorName` | impl |
| `FSE_readNCount`           | `common::entropy_common::FSE_readNCount` | impl |
| `FSE_readNCount_bmi2`      | `common::entropy_common::FSE_readNCount_bmi2` | impl |
| `HUF_readStats`            | `common::entropy_common::HUF_readStats` | impl |
| `HUF_readStats_wksp`       | `common::entropy_common::HUF_readStats_wksp` | impl |

### fse_decompress.c → common::fse_decompress
| C symbol | Rust symbol | Status |
| --- | --- | --- |
| `FSE_buildDTable_internal` | `common::fse_decompress::FSE_buildDTable_internal` | impl |
| `FSE_buildDTable_wksp`     | `common::fse_decompress::FSE_buildDTable_wksp` | impl |
| `FSE_buildDTable_raw`      | `common::fse_decompress::FSE_buildDTable_raw` | impl |
| `FSE_buildDTable_rle`      | `common::fse_decompress::FSE_buildDTable_rle` | impl |
| `FSE_decompress_usingDTable` | `common::fse_decompress::FSE_decompress_usingDTable` | impl |
| `FSE_decompress_wksp`      | `common::fse_decompress::FSE_decompress_wksp` | impl |
| `FSE_decompress_wksp_bmi2` | `common::fse_decompress::FSE_decompress_wksp_bmi2` | impl |

### pool.c → common::pool
**Impl.** `POOL_create{,_advanced}`, `POOL_free`, `POOL_sizeof`, `POOL_add`, `POOL_tryAdd`, `POOL_resize`, `POOL_joinJobs`, `ZSTD_createThreadPool`, `ZSTD_freeThreadPool`. Rust-only: `POOL_isSame` (upstream compares `ZSTD_threadPool*` pointers). Backend uses a bounded queue, worker threads, and condition-variable coordination for queue space and idle joins.

### threading.c → common::threading
**Impl.** `ZSTD_pthread_mutex_{init,destroy,lock,unlock}`, `ZSTD_pthread_cond_{init,destroy,wait,signal,broadcast}`, `ZSTD_pthread_create`, `ZSTD_pthread_join`. Implemented as thin `std::sync` / `std::thread` wrappers with focused mutex/cond/thread tests.

### debug.c → common::debug
Debug/trace stubs (no-op in release).

## lib/decompress/

### huf_decompress.c → decompress::huf_decompress
**Impl.** X1 + X2 table paths complete; `HUF_readDTableX{1,2}`, `HUF_decompress{1X,4X}_usingDTable`, `HUF_decompress{1X1,4X1,1X2,4X2}_DCtx_wksp`, `HUF_initRemainingDStream`, `HUF_buildDEltX2U64`, `HUF_nbBitsOfFirstSymbolX2` (upstream S155), and the upstream 4X default/BMI2/fast wrapper names. BMI2/ARM64/asm variants deliberately forward to the scalar path, which is ground truth.

### zstd_decompress_block.c → decompress::zstd_decompress_block
**Impl.** `ZSTD_decodeLiteralsBlock`, `ZSTD_decodeSeqHeaders{,_probe}`, `ZSTD_buildFSETable{,_body,_body_default,_body_bmi2}` + `ZSTD_buildSeqTable{,_rle}`, `ZSTD_decompressSequences{,_default,_bmi2,Long*,SplitLitBuffer*}`, `ZSTD_safecopy`, `ZSTD_execSequence{,End,SplitLitBuffer,EndSplitLitBuffer}`, `ZSTD_getOffsetInfo`, `ZSTD_prefetchMatch`, `ZSTD_dictionaryIsActive`, `ZSTD_assertValidSequence`, `ZSTD_DCtx_get_bmi2`, `ZSTD_decompressBlock_internal` (scalar body path). Prefetch / split-lit-buffer / long-offset variants currently forward to the scalar body where the Rust layout doesn't need separate unsafe hot loops. The seq-exec layer carries an explicit `ext_history: &[u8]` parameter through every wrapper down to `ZSTD_execSequence`, so back-references with `offset > oLitEnd` resolve into the upstream `extDict` virtual layout `[stream_dict ++ historyBuffer ++ dst]`; `ZSTD_decompressBlock_internal` builds the concatenation from `ZSTD_DCtx::{stream_dict, historyBuffer}`.

### zstd_ddict.c → decompress::zstd_ddict
**Impl.** `ZSTD_DDict` + `ZSTD_initDDict_internal`, `ZSTD_createDDict{,_advanced,_byReference}`, `ZSTD_createDDict_advanced_internal` (upstream S37: returns the error code), `ZSTD_freeDDict`, `ZSTD_DDict_dictContent`, `ZSTD_DDict_dictSize`, `ZSTD_getDictID_fromDDict`, `ZSTD_sizeof_DDict`, `ZSTD_loadEntropy_intoDDict`, `ZSTD_copyDDictParameters`. Raw-content dictionaries and magic-prefix `ZSTD_dct_fullDict` dictionaries are accepted; DDict keeps original bytes and reparses HUF/FSE entropy when copied into a DCtx.

### zstd_decompress.c → decompress::zstd_decompress
**Impl.** `ZSTD_getFrameHeader`, `ZSTD_decodeFrameHeader`, `ZSTD_decompressFrame{,_withOpStart}`, `ZSTD_decompressDCtx`, `ZSTD_decompress`, `ZSTD_decompress_using{Dict,DDict}`, `ZSTD_getFrameContentSize`, `ZSTD_findFrame{Compressed,Decompressed}Size`, `ZSTD_findFrameSizeInfo`, `readSkippableFrameSize`, `ZSTD_is{Frame,SkippableFrame}`, `ZSTD_isSkipFrame`, `ZSTD_getDictID_fromFrame`, `ZSTD_getDDict`, `ZSTD_refDictContent`, `ZSTD_DDictHashSet_*`, `ZSTD_{create,free}DDictHashSet`, `ZSTD_DCtx_refDDict` (Rust-only `ZSTD_DCtx_refDDict_internal`: refDDict with NULL, which frees the hash set), `ZSTD_DCtx_resetSession` (S82: the session half of `ZSTD_DCtx_reset`, also called first by the one-shot `ZSTD_decompressDCtx` / `ZSTD_decompress_using{Dict,DDict}`), `ZSTD_DCtx_getFrameDDict` (upstream S46; replaces `ZSTD_DCtx_selectFrameDDict`), `ZSTD_clearDDictSet`, `ZSTD_decompressBlock`, `ZSTD_getBlockSize`. Streaming: `ZSTD_initDStream{,_usingDict}`, `ZSTD_decompressStream`, `ZSTD_resetDStream`, `ZSTD_nextSrcSizeToDecompress{,WithInputSize}`, `ZSTD_DCtx_isOverflow`, `ZSTD_DCtx_updateOversizedDuration`, `ZSTD_DCtx_isOversizedTooLong`, `ZSTD_checkOutBuffer`, `ZSTD_decompressContinueStream`. Since 0.3.0 `ZSTD_decompressStream` is a 1-1 port of the upstream `zdss_*` state machine (one frame per call, hostage byte, single-pass shortcut, upstream hint values); upstream `outBuff` maps to `historyBuffer`; every frame (one-shot through `ZSTD_decompressMultiFrame_internal`, streaming in `zdss_loadHeader`) starts from `ZSTD_getDDict` (or, with a `ZSTD_d_refMultipleDDicts` set, the frame's own DDict from `ZSTD_DCtx_getFrameDDict`) + `ZSTD_decompressBegin_usingDDict` as upstream, the context referencing its dictionary through a shared `ZSTD_DDict` (`ZSTD_DCtx::ddict`). Legacy continue API: `ZSTD_decompressContinue`, `ZSTD_decompressBegin{,_usingDict,_usingDDict}` — multi-block continuation now retains a sliding `ZSTD_DCtx::historyBuffer` (capped at `fParams.windowSize`) so cross-block back-references resolve through the seq-exec layer's `ext_history` plumbing. Parametric: `ZSTD_dParameter`, `ZSTD_DCtx_setParameter`/`getParameter`/`reset` + `ZSTD_DResetDirective`. Memory estimation: `ZSTD_estimateDCtxSize`, `ZSTD_estimateDStreamSize{,_fromFrame}`.

## lib/compress/

### hist.c → compress::hist
**Impl.** `HIST_count_simple`, `HIST_count_parallel_wksp`, `HIST_count{,Fast}{,_wksp}`, `HIST_add`, `HIST_isError`.

### fse_compress.c → compress::fse_compress
**Impl.** `FSE_normalizeCount{,M2}`, `FSE_writeNCount{,_generic}`, `FSE_buildCTable_wksp`, `FSE_buildCTable_rle`, `FSE_optimalTableLog{,_internal}`, `FSE_compressBound`, `FSE_compress_usingCTable{,_generic}`, `FSE_CState_t` + `FSE_initCState{,2}` / `FSE_encodeSymbol` / `FSE_flushCState`, `FSE_bitCost`.

### huf_compress.c → compress::huf_compress
**Impl.** `HUF_buildCTable{,_wksp}` (sort → tree → setMaxHeight → build), `HUF_writeCTable`, `HUF_compress1X/4X_usingCTable`, `HUF_compress{1X,4X}_repeat`, `HUF_compress_internal`. BMI2/ASM variants intentionally skipped.

### zstd_compress_literals.c → compress::zstd_compress_literals
**Impl.** `ZSTD_noCompressLiterals`, `ZSTD_compressRleLiteralsBlock`, `ZSTD_minGain`, `ZSTD_minLiteralsToCompress`, `ZSTD_compressLiterals` (full HUF path + fallbacks).

### zstd_compress_sequences.c → compress::zstd_compress_sequences
**Impl.** `kInverseProbabilityLog256` table, `ZSTD_useLowProbCount`, `ZSTD_entropyCost`, `ZSTD_crossEntropyCost`, `ZSTD_NCountCost`, `ZSTD_fseBitCost`, `ZSTD_selectEncodingType`, `ZSTD_buildCTable`, `ZSTD_encodeSequences{,_body}`. Includes `FSE_repeat` / `ZSTD_DefaultPolicy_e` / strategy constants.

### zstd_compress_superblock.c → compress::zstd_compress_superblock
**Impl.** `ZSTD_compressSuperBlock` and the target-size block splitter path are live for `targetCBlockSize` orchestration.

### zstd_fast.c → compress::zstd_fast
**Impl.** `ZSTD_fillHashTable{,ForCCtx,ForCDict}`, `ZSTD_getLowestPrefixIndex`, `ZSTD_match4Found_branch`, `ZSTD_compressBlock_fast{,_noDict_generic,_with_history}`. Single-cursor simplification of upstream's 4-way pipeline with complementary-insert + immediate-rep-drain + step reset.

### zstd_double_fast.c → compress::zstd_double_fast
**Impl.** `ZSTD_fillDoubleHashTable{,ForCCtx}`, `ZSTD_compressBlock_doubleFast{,_noDict_generic,_with_history}`. Long + short table with refinement + post-match inserts.

### zstd_lazy.c → compress::zstd_lazy
**Impl.** `ZSTD_insertAndFindFirstIndex{,_internal}`, `ZSTD_HcFindBestMatch_{noDict,dictMatchState,extDict}`, `ZSTD_updateDUBT`, `ZSTD_insertDUBT1`, `ZSTD_DUBT_findBestMatch`, `ZSTD_DUBT_findBetterDictMatch`, `ZSTD_BtFindBestMatch`, unified `ZSTD_compressBlock_lazy_noDict_generic{,_search}` with depth=0/1/2 for greedy/lazy/lazy2, row-hash wrappers, dict/ext wrappers, public `ZSTD_compressBlock_{greedy,lazy,lazy2,btlazy2}{,_extDict,_dictMatchState}`, and the cross-block `_with_history` variant. `btlazy2` no longer falls through to `lazy2`; the real DUBT tree path is live, including dict-helper cost-model parity tests.

### zstd_opt.c → compress::zstd_opt
**Impl.** Price helpers implemented: constants (`ZSTD_LITFREQ_ADD`, `ZSTD_MAX_PRICE`, `ZSTD_PREDEF_THRESHOLD`, `BITCOST_ACCURACY`, `BITCOST_MULTIPLIER`, `ZSTD_OPT_NUM`, `ZSTD_OPT_SIZE`, `MaxLit`), `ZSTD_bitWeight`, `ZSTD_fracWeight`, `WEIGHT`, `sum_u32`, `ZSTD_downscaleStats` + `base_directive_e`, `ZSTD_scaleStats`, `ZSTD_readMINMATCH`. Types: `ZSTD_match_t`, `ZSTD_optimal_t`, `ZSTD_OptPrice_e`, `optState_t`. Setup: `ZSTD_compressedLiterals`, `ZSTD_setBasePrices`, `ZSTD_rescaleFreqs` including dictionary entropy seeding (through `ZSTD_freqFromBitCost`, S86). Pricing: `ZSTD_rawLiteralsCost`, `ZSTD_litLengthPrice`, `ZSTD_getMatchPrice`. Stats: `ZSTD_updateStats`. 3-byte hash: `ZSTD_insertAndFindFirstIndexHash3`. optLdm integration: `ZSTD_optLdm_t`, `ZSTD_optLdm_skipRawSeqStoreBytes`, `ZSTD_optLdm_maybeAddMatch`, `ZSTD_opt_getNextMatchAndUpdateSeqStore`, `ZSTD_optLdm_processMatchCandidate`, plus `ZSTD_MatchState_t::ldmSeqStore` seeding for LDM candidates. `compressBlock_bt{opt,ultra,ultra2}` and dict/ext wrappers route through the live optimal parser.

### zstd_ldm.c → compress::zstd_ldm
**Impl.** Types + parameter helpers + rolling gear-hash core + bucket hash table + backward-match helpers + reduceTable/limitTableUpdate implemented. Types: `ZSTD_ParamSwitch_e`, `ldmEntry_t`, `ldmMatchCandidate_t`, `ldmParams_t`, `ldmRollingHashState_t`, `ldmState_t`, `rawSeq`, `RawSeqStore_t`. Params: `ZSTD_ldm_adjustParameters`, `ZSTD_ldm_getTableSize`, `ZSTD_ldm_getMaxNbSeq`. Gear hash: full 256-entry `ZSTD_ldm_gearTab`, `ZSTD_ldm_gear_init`, `ZSTD_ldm_gear_reset`, `ZSTD_ldm_gear_feed`. Bucket hash table: `ZSTD_ldm_getBucket`, `ZSTD_ldm_insertEntry`, `ZSTD_ldm_fillHashTable`. Match utilities: `ZSTD_ldm_countBackwardsMatch`, `ZSTD_ldm_countBackwardsMatch_2segments`, `ZSTD_ldm_reduceTable`, `ZSTD_ldm_limitTableUpdate`, `ZSTD_ldm_fillFastTables`. Sequence generator: `ZSTD_ldm_generateSequences_internal` over prefix and ext-dict histories. Outer driver: `ZSTD_ldm_generateSequences` with chunking, overflow correction, and max-distance enforcement. Skip helpers: `ZSTD_ldm_skipSequences`, `ZSTD_ldm_skipRawSeqStoreBytes`, `maybeSplitSequence`. `ZSTD_ldm_blockCompress` emits raw LDM sequences directly for fast/lazy strategies and exposes them as opt-parser candidates for btopt/btultra via `ldmSeqStore`.

### zstd_preSplit.c → compress::zstd_presplit
**Impl.** `ZSTD_splitBlock` (both `fromBorders` and `byChunks` paths), `hash2`, `Fingerprint` / `FPStats`, `ZSTD_abs64` (upstream S54: was `abs64`), `fpDistance`, `compareFingerprints`, `mergeEvents`.

### zstd_compress.c → compress::zstd_compress
**Impl, 1-1 (since 0.3.0).** The orchestration is ported function by function: `ZSTD_compressStream2` / `ZSTD_compressStream_generic` (zcss stages, `inBuff`/`outBuff`, stable buffers, transparent init), `ZSTD_CCtx_init_compressStream2`, `ZSTD_compress2`, `ZSTD_compressStream2_simpleArgs`, `ZSTD_compressStream` / `ZSTD_flushStream` / `ZSTD_endStream`, `ZSTD_initCStream*`, `ZSTD_resetCStream`, `ZSTD_nextInputSizeHint{,_MTorST}`, `ZSTD_setBufferExpectations`, `ZSTD_checkBufferStability`, `ZSTD_compressContinue{,_internal,_public}`, `ZSTD_compressEnd{,_public}`, `ZSTD_compressBlock{,_deprecated}`, `ZSTD_CCtx_get_bmi2` (BMI2 dispatch hint, `zstd_compress_internal.h`), `ZSTD_compress_frameChunk`, `ZSTD_compressBlock_internal`, `ZSTD_compressBlock_targetCBlockSize{,_body}`, `ZSTD_compressBlock_splitBlock{,_internal}`, `ZSTD_buildSeqStore`, `ZSTD_writeEpilogue`, `ZSTD_compressBegin{,_usingDict{,_deprecated},_advanced{,_internal},_internal,_usingCDict{,_internal,_advanced,_deprecated}}`, `ZSTD_compress{,CCtx,_usingDict,_advanced{,_internal},_usingCDict{,_internal,_advanced}}`, `ZSTD_resetCCtx_{internal,usingCDict,byAttachingCDict,byCopyingCDict}`, `ZSTD_checkDictionaryRepCodes`, `ZSTD_copyCDictTableIntoCCtx`, `ZSTD_compress_insertDictionary`, `ZSTD_loadDictionaryContent`, `ZSTD_loadZstdDictionary`, `ZSTD_initLocalDict`, `ZSTD_clearAllDicts`, `ZSTD_CCtx_{loadDictionary{,_advanced,_byReference},refCDict,refPrefix{,_advanced},reset,setParameter,setCParams,setFParams,setParams,setParametersUsingCCtxParams,setPledgedSrcSize}`, `ZSTD_generateSequences` (sequence collector), `ZSTD_createCDict{,_byReference,_advanced,_advanced2{,_internal}}`, `ZSTD_estimateCDictSize_internal`, `ZSTD_initCDict_internal`, plus the entropy, parameter, estimation and sequence-API functions.

Rust-only helpers (window memory, see `docs/COMPRESS_PORT_PLAN.md`): `ZSTD_src` (upstream's `src`/`srcSize` with the memory it lives in), `ZSTD_winMem_slice`, `ZSTD_blockView_enter` / `_exit` (slices for the match finders), `ZSTD_blockCompressor_window` (dispatch over a view), `ZSTD_retainInput` (copies `ZSTD_compressContinue` input that upstream keeps referencing), `ZSTD_compressBegin_ownDict` / `_movedDict` (dictionary given as a slice or moved into context memory), `ZSTD_CCtx_refCDict_internal` (refCDict with NULL), `ZSTD_writeFrameHeader_params` (upstream's signature), `ZSTD_copyBlockSequences_cctx`, `ZSTD_cctx_overflowCorrectIfNeeded`, `ZSTD_matchState_tableLayoutChanged`, `ZSTD_compressStream_flushStage` (the `zcss_flush` case shared with the fall-through).

### zstdmt_compress.c → compress::zstdmt_compress (feature `mt`)
**Impl (worker-thread backend).** `ZSTDMT_createBufferPool`, `ZSTDMT_createSeqPool`, `ZSTDMT_createCCtxPool`, `ZSTDMT_serialState_*`, `ZSTDMT_createJobsTable`, `ZSTDMT_expandJobsTable`, `ZSTDMT_CCtxParam_setNbWorkers`, `ZSTDMT_getFrameProgression`, overlap/job-size helpers, `ZSTDMT_resize`, `ZSTDMT_setThreadPool`, `ZSTDMT_initCStream_internal`, `ZSTDMT_compressionJob`, `ZSTDMT_createCCtx{,_advanced,_advanced_internal}`, `ZSTDMT_freeCCtx`, `ZSTDMT_waitForPendingJobs` (called on session reset, in `ZSTDMT_freeCCtx` and before `ZSTDMT_resize`), `ZSTDMT_compressStream_generic`, `ZSTDMT_sizeof_CCtx`, `ZSTDMT_toFlushNow`, `ZSTDMT_nextInputSizeHint`, `ZSTDMT_isFrameEnded` (S78: `ZSTD_compressStream2` checks the pledged size before handing input over unless the frame has ended), and `ZSTDMT_getJobInputRange` (S108, `zstdmt_compress.h`: the input-ring range `ZSTDMT_getInputDataInUse` protects, the source for the first job, whose prefix may be an external raw dictionary). Jobs execute on reusable `POOL_ctx` workers, serial-side LDM/raw-sequence preparation is attached to each job before worker handoff, `ZSTDMT_initCStream_internal()` sizes the upstream-style round buffer, `ZSTDMT_createCompressionJob()` takes dst scratch from `bufPool` before dispatch, completed jobs release their dst/seq scratch back into the MT pools, and worker `CCtx` instances are checked out from and returned to `cctxPool` across job execution. Since 0.3.0: jobs are compressed in `4*ZSTD_BLOCKSIZE_MAX` chunks as upstream; the serial LDM step (`ZSTDMT_prepareJobSequences`, upstream's `ZSTDMT_serialState_genSequences`, run when the job is created) works on a window over the round buffer with `ZSTDMT_doesOverlapWindow`; `ZSTDMT_initCStream_internal` takes dictionaries / CDicts as upstream (raw prefix → first job's prefix, other content → internal CDict).

## lib/dictBuilder/

### zdict.c / cover.c / fastcover.c / divsufsort.c → dict_builder::{zdict, cover, fastcover, divsufsort}
**Impl.** The trainers are ported function by function (not yet listed here one by one, and only partly pinned in `ccc_mapping.toml`). Added since the upstream sync: `ZDICT_rankUp` (upstream S160, the rank sort of `ZDICT_tryMerge`, which tracks the slot `ZDICT_insertDictItem` removes).
