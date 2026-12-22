//! Public type definitions from `lib/zdict.h` (the `ZDICT_*` parameter
//! structs). The `zdict.c` functions are translated separately; this
//! module currently holds only the shared types that `cover.rs` /
//! `fastcover.rs` depend on.

#![allow(non_snake_case)]
#![allow(non_camel_case_types)]
#![allow(dead_code)]

pub const ZDICT_DICTSIZE_MIN: usize = 256;
pub const ZDICT_CONTENTSIZE_MIN: usize = 128;

/// Port of `ZDICT_params_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZDICT_params_t {
    /// optimize for a specific zstd compression level; 0 means default
    pub compressionLevel: i32,
    /// Write log to stderr; 0 = none (default) … 4 = debug
    pub notificationLevel: u32,
    /// force dictID value; 0 means auto mode (32-bits random value)
    pub dictID: u32,
}

/// Port of `ZDICT_cover_params_t`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZDICT_cover_params_t {
    pub k: u32,
    pub d: u32,
    pub steps: u32,
    pub nbThreads: u32,
    pub splitPoint: f64,
    pub shrinkDict: u32,
    pub shrinkDictMaxRegression: u32,
    pub zParams: ZDICT_params_t,
}

/// Port of `ZDICT_legacy_params_t`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZDICT_legacy_params_t {
    pub selectivityLevel: u32,
    pub zParams: ZDICT_params_t,
}

/// Port of `ZDICT_fastCover_params_t`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZDICT_fastCover_params_t {
    pub k: u32,
    pub d: u32,
    pub f: u32,
    pub steps: u32,
    pub nbThreads: u32,
    pub splitPoint: f64,
    pub accel: u32,
    pub shrinkDict: u32,
    pub shrinkDictMaxRegression: u32,
    pub zParams: ZDICT_params_t,
}

/* ======================================================================== */
/* Entropy analysis + dictionary finalization (zdict.c)                      */
/* ======================================================================== */

use crate::common::bits::ZSTD_highbit32;
use crate::common::error::{ERR_isError, ErrorCode, ERROR};
use crate::common::mem::MEM_writeLE32;
use crate::common::xxhash::XXH64;
use crate::common::zstd_internal::repStartValue;
use crate::compress::fse_compress::{FSE_normalizeCount, FSE_writeNCount};
use crate::compress::huf_compress::{
    HUF_CElt, HUF_buildCTable_wksp, HUF_writeCTable_wksp, HUF_CTABLE_WORKSPACE_SIZE_U32,
    HUF_WRITE_CTABLE_WORKSPACE_SIZE,
};
use crate::compress::zstd_compress::{
    ZSTD_CCtx, ZSTD_CDict, ZSTD_compressBegin_usingCDict_deprecated, ZSTD_compressBlock_deprecated,
    ZSTD_createCCtx, ZSTD_createCDict_advanced, ZSTD_getParams, ZSTD_parameters, ZSTD_seqToCodes,
};
use crate::decompress::zstd_ddict::{ZSTD_dictContentType_e, ZSTD_dictLoadMethod_e};
use crate::decompress::zstd_decompress::ZSTD_MAGIC_DICTIONARY;
use crate::decompress::zstd_decompress_block::{
    LLFSELog, MLFSELog, MaxLL, MaxML, OffFSELog, ZSTD_BLOCKSIZE_MAX, ZSTD_REP_NUM,
};

const ZSTD_CLEVEL_DEFAULT: i32 = 3;
const MAXREPOFFSET: usize = 1024;
const OFFCODE_MAX: u32 = 30; /* only applicable to first block */

/// Port of `ZDICT_fillNoise`.
fn ZDICT_fillNoise(buffer: &mut [u8], length: usize) {
    let prime1: u32 = 2654435761;
    let prime2: u32 = 2246822519;
    let mut acc: u32 = prime1;
    for p in 0..length {
        acc = acc.wrapping_mul(prime2);
        buffer[p] = (acc >> 21) as u8;
    }
}

/// Port of `EStats_ress_t`.
struct EStats_ress_t {
    dict: Box<ZSTD_CDict>,
    zc: Box<ZSTD_CCtx>,
    workPlace: Vec<u8>, // ZSTD_BLOCKSIZE_MAX
}

/// Port of `ZDICT_countEStats`.
#[allow(clippy::too_many_arguments)]
fn ZDICT_countEStats(
    esr: &mut EStats_ress_t,
    params: &ZSTD_parameters,
    countLit: &mut [u32],
    offsetcodeCount: &mut [u32],
    matchlengthCount: &mut [u32],
    litlengthCount: &mut [u32],
    repOffsets: &mut [u32],
    literalsLeft: &mut u32,
    sequencesLeft: &mut u32,
    src: &[u8],
) -> usize {
    let blockSizeMax = core::cmp::min(ZSTD_BLOCKSIZE_MAX, 1usize << params.cParams.windowLog);
    let mut srcSize = src.len();
    if srcSize > blockSizeMax {
        srcSize = blockSizeMax; /* protection vs large samples */
    }
    let src = &src[..srcSize];
    {
        let errorCode = ZSTD_compressBegin_usingCDict_deprecated(&mut esr.zc, &esr.dict);
        if ERR_isError(errorCode) {
            return errorCode;
        }
    }
    let cSize = ZSTD_compressBlock_deprecated(&mut esr.zc, &mut esr.workPlace, src);
    if ERR_isError(cSize) {
        return cSize;
    }

    if cSize != 0 {
        /* if == 0; block is not compressible */
        let seqStorePtr = match esr.zc.seqStore.as_mut() {
            Some(s) => s,
            None => return 0,
        };
        let nbSeq = seqStorePtr.sequences.len();
        let Some(nextLiterals) = literalsLeft.checked_sub(seqStorePtr.literals.len() as u32) else {
            return ERROR(ErrorCode::DictionaryCreationFailed);
        };
        let Some(nextSequences) = sequencesLeft.checked_sub(nbSeq as u32) else {
            return ERROR(ErrorCode::DictionaryCreationFailed);
        };
        *literalsLeft = nextLiterals;
        *sequencesLeft = nextSequences;

        /* literals stats */
        for &b in &seqStorePtr.literals {
            countLit[b as usize] += 1;
        }

        /* seqStats */
        ZSTD_seqToCodes(seqStorePtr);

        for u in 0..nbSeq {
            offsetcodeCount[seqStorePtr.ofCode[u] as usize] += 1;
        }
        for u in 0..nbSeq {
            matchlengthCount[seqStorePtr.mlCode[u] as usize] += 1;
        }
        for u in 0..nbSeq {
            litlengthCount[seqStorePtr.llCode[u] as usize] += 1;
        }

        if nbSeq >= 2 {
            /* rep offsets */
            let mut offset1 = seqStorePtr.sequences[0]
                .offBase
                .wrapping_sub(ZSTD_REP_NUM as u32);
            let mut offset2 = seqStorePtr.sequences[1]
                .offBase
                .wrapping_sub(ZSTD_REP_NUM as u32);
            if offset1 as usize >= MAXREPOFFSET {
                offset1 = 0;
            }
            if offset2 as usize >= MAXREPOFFSET {
                offset2 = 0;
            }
            let first = &mut repOffsets[offset1 as usize];
            *first = first.wrapping_add(3);
            let second = &mut repOffsets[offset2 as usize];
            *second = second.wrapping_add(1);
        }
    }
    0
}

/// Port of `ZDICT_totalSampleSize`.
fn ZDICT_totalSampleSize(fileSizes: &[usize], nbFiles: u32) -> usize {
    let mut total = 0usize;
    for u in 0..nbFiles as usize {
        total += fileSizes[u];
    }
    total
}

/// Port of `offsetCount_t`.
#[derive(Clone, Copy, Default)]
struct offsetCount_t {
    offset: u32,
    count: u32,
}

/// Port of `ZDICT_insertSortCount`. `table` has `ZSTD_REP_NUM + 1` entries.
fn ZDICT_insertSortCount(table: &mut [offsetCount_t], val: u32, count: u32) {
    table[ZSTD_REP_NUM].offset = val;
    table[ZSTD_REP_NUM].count = count;
    let mut u = ZSTD_REP_NUM;
    while u > 0 {
        if table[u - 1].count >= table[u].count {
            break;
        }
        table.swap(u - 1, u);
        u -= 1;
    }
}

/// Port of `ZDICT_flatLit`.
fn ZDICT_flatLit(countLit: &mut [u32]) {
    for u in 1..256 {
        countLit[u] = 2;
    }
    countLit[0] = 4;
    countLit[253] = 1;
    countLit[254] = 1;
}

/// Port of `ZDICT_analyzeEntropy`. Builds the entropy-table header into
/// `dstBuffer`; returns its size or an error.
#[allow(clippy::too_many_arguments)]
fn ZDICT_analyzeEntropy(
    dstBuffer: &mut [u8],
    mut compressionLevel: i32,
    srcBuffer: &[u8],
    fileSizes: &[usize],
    nbFiles: u32,
    dictBuffer: &[u8],
    dictBufferSize: usize,
) -> usize {
    let mut countLit = [0u32; 256];
    let mut hufTable = [0 as HUF_CElt; 257];
    let mut offcodeCount = [0u32; OFFCODE_MAX as usize + 1];
    let mut offcodeNCount = [0i16; OFFCODE_MAX as usize + 1];
    // Rust: a size whose u32 cast wraps (upstream truncates, and can pass 0
    // to highbit32) is "too large dictionary" below.
    let offcodeMax = match u32::try_from(dictBufferSize + 128 * 1024) {
        Ok(v) => ZSTD_highbit32(v),
        Err(_) => u32::MAX,
    };
    let mut matchLengthCount = [0u32; MaxML as usize + 1];
    let mut matchLengthNCount = [0i16; MaxML as usize + 1];
    let mut litLengthCount = [0u32; MaxLL as usize + 1];
    let mut litLengthNCount = [0i16; MaxLL as usize + 1];
    let mut repOffset = [0u32; MAXREPOFFSET];
    let mut bestRepOffset = [offsetCount_t::default(); ZSTD_REP_NUM + 1];
    let mut huffLog: u32 = 11;
    let mut Offlog: u32 = OffFSELog;
    let mut mlLog: u32 = MLFSELog;
    let mut llLog: u32 = LLFSELog;
    let mut total: u32;
    let mut pos: usize = 0;
    let mut eSize: usize = 0;
    let totalSrcSize = ZDICT_totalSampleSize(fileSizes, nbFiles);
    let averageSampleSize = totalSrcSize / (nbFiles as usize + (nbFiles == 0) as usize);
    let mut wksp = [0u32; HUF_CTABLE_WORKSPACE_SIZE_U32];

    /* init */
    if offcodeMax > OFFCODE_MAX {
        return ERROR(ErrorCode::DictionaryCreationFailed); /* too large dictionary */
    }
    for u in 0..256 {
        countLit[u] = 1; /* any character must be described */
    }
    for u in 0..=offcodeMax as usize {
        offcodeCount[u] = 1;
    }
    for u in 0..=MaxML as usize {
        matchLengthCount[u] = 1;
    }
    for u in 0..=MaxLL as usize {
        litLengthCount[u] = 1;
    }
    repOffset[1] = 1;
    repOffset[4] = 1;
    repOffset[8] = 1;
    if compressionLevel == 0 {
        compressionLevel = ZSTD_CLEVEL_DEFAULT;
    }
    let params = ZSTD_getParams(compressionLevel, averageSampleSize as u64, dictBufferSize);

    let dict = ZSTD_createCDict_advanced(
        dictBuffer,
        ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef,
        ZSTD_dictContentType_e::ZSTD_dct_rawContent,
        params.cParams,
    );
    let zc = ZSTD_createCCtx();
    let mut esr = match (dict, zc) {
        (Some(d), Some(z)) => EStats_ress_t {
            dict: d,
            zc: z,
            workPlace: match super::training_vec(ZSTD_BLOCKSIZE_MAX, 0u8) {
                Ok(workspace) => workspace,
                Err(error) => return error,
            },
        },
        _ => return ERROR(ErrorCode::MemoryAllocation),
    };

    /* collect stats on all samples */
    let mut sample_pos: usize = 0;
    // Keep literal and sequence totals in U32 (upstream would wrap).
    let mut literalsLeft = u32::MAX - countLit.len() as u32;
    let mut sequencesLeft = u32::MAX - (offcodeMax.max(MaxML).max(MaxLL) + 1);
    for u in 0..nbFiles as usize {
        let status = ZDICT_countEStats(
            &mut esr,
            &params,
            &mut countLit,
            &mut offcodeCount,
            &mut matchLengthCount,
            &mut litLengthCount,
            &mut repOffset,
            &mut literalsLeft,
            &mut sequencesLeft,
            &srcBuffer[sample_pos..sample_pos + fileSizes[u]],
        );
        if status == ERROR(ErrorCode::MemoryAllocation)
            || status == ERROR(ErrorCode::DictionaryCreationFailed)
        {
            return status;
        }
        sample_pos += fileSizes[u];
    }

    /* analyze, build stats, starting with literals */
    // HUF_buildTree seeds unbuilt parents with 1<<30; a leaf at or above
    // that is ordered after them, and upstream then merges unbuilt nodes.
    // Totals may exceed it (the root is never compared), single symbols may not.
    if countLit.iter().any(|&c| c >= 1 << 30) {
        return ERROR(ErrorCode::DictionaryCreationFailed);
    }
    {
        let mut maxNbBits = HUF_buildCTable_wksp(&mut hufTable, &countLit, 255, huffLog, &mut wksp);
        if ERR_isError(maxNbBits) {
            return maxNbBits;
        }
        if maxNbBits == 8 {
            /* not compressible : will fail on HUF_writeCTable() */
            ZDICT_flatLit(&mut countLit);
            maxNbBits = HUF_buildCTable_wksp(&mut hufTable, &countLit, 255, huffLog, &mut wksp);
            debug_assert_eq!(maxNbBits, 9);
        }
        huffLog = maxNbBits as u32;
    }

    /* looking for most common first offsets */
    {
        let mut offset = 1u32;
        while (offset as usize) < MAXREPOFFSET {
            ZDICT_insertSortCount(&mut bestRepOffset, offset, repOffset[offset as usize]);
            offset += 1;
        }
    }

    total = 0;
    for u in 0..=offcodeMax as usize {
        total += offcodeCount[u];
    }
    let errorCode = FSE_normalizeCount(
        &mut offcodeNCount,
        Offlog,
        &offcodeCount,
        total as usize,
        offcodeMax,
        1,
    );
    if ERR_isError(errorCode) {
        return errorCode;
    }
    Offlog = errorCode as u32;

    total = 0;
    for u in 0..=MaxML as usize {
        total += matchLengthCount[u];
    }
    let errorCode = FSE_normalizeCount(
        &mut matchLengthNCount,
        mlLog,
        &matchLengthCount,
        total as usize,
        MaxML,
        1,
    );
    if ERR_isError(errorCode) {
        return errorCode;
    }
    mlLog = errorCode as u32;

    total = 0;
    for u in 0..=MaxLL as usize {
        total += litLengthCount[u];
    }
    let errorCode = FSE_normalizeCount(
        &mut litLengthNCount,
        llLog,
        &litLengthCount,
        total as usize,
        MaxLL,
        1,
    );
    if ERR_isError(errorCode) {
        return errorCode;
    }
    llLog = errorCode as u32;

    /* write result to buffer */
    {
        let mut writeWksp = [0u8; HUF_WRITE_CTABLE_WORKSPACE_SIZE + 64];
        let hhSize = HUF_writeCTable_wksp(
            &mut dstBuffer[pos..],
            &hufTable,
            255,
            huffLog,
            &mut writeWksp,
        );
        if ERR_isError(hhSize) {
            return hhSize;
        }
        pos += hhSize;
        eSize += hhSize;
    }
    {
        let ohSize = FSE_writeNCount(&mut dstBuffer[pos..], &offcodeNCount, OFFCODE_MAX, Offlog);
        if ERR_isError(ohSize) {
            return ohSize;
        }
        pos += ohSize;
        eSize += ohSize;
    }
    {
        let mhSize = FSE_writeNCount(&mut dstBuffer[pos..], &matchLengthNCount, MaxML, mlLog);
        if ERR_isError(mhSize) {
            return mhSize;
        }
        pos += mhSize;
        eSize += mhSize;
    }
    {
        let lhSize = FSE_writeNCount(&mut dstBuffer[pos..], &litLengthNCount, MaxLL, llLog);
        if ERR_isError(lhSize) {
            return lhSize;
        }
        pos += lhSize;
        eSize += lhSize;
    }

    if dstBuffer.len() - pos < 12 {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    /* at this stage, we don't use the result of "most common first offset" */
    let _ = &bestRepOffset;
    MEM_writeLE32(&mut dstBuffer[pos..], repStartValue[0]);
    MEM_writeLE32(&mut dstBuffer[pos + 4..], repStartValue[1]);
    MEM_writeLE32(&mut dstBuffer[pos + 8..], repStartValue[2]);
    eSize += 12;

    eSize
}

/// Port of `ZDICT_isError`.
pub fn ZDICT_isError(errorCode: usize) -> u32 {
    ERR_isError(errorCode) as u32
}

/// Port of `ZDICT_getErrorName`.
pub fn ZDICT_getErrorName(errorCode: usize) -> &'static str {
    crate::common::error::ERR_getErrorName(errorCode)
}

/// Port of `ZDICT_getDictID`.
pub fn ZDICT_getDictID(dictBuffer: &[u8]) -> u32 {
    if dictBuffer.len() < 8 {
        return 0;
    }
    if crate::common::mem::MEM_readLE32(dictBuffer) != ZSTD_MAGIC_DICTIONARY {
        return 0;
    }
    crate::common::mem::MEM_readLE32(&dictBuffer[4..])
}

/// Port of `ZDICT_getDictHeaderSize`. Returns the size of the dictionary
/// header (magic + dictID + entropy tables), or an error code.
pub fn ZDICT_getDictHeaderSize(dictBuffer: &[u8]) -> usize {
    use crate::common::mem::MEM_readLE32;
    use crate::compress::zstd_compress::{
        ZSTD_entropyCTables_t, ZSTD_loadCEntropy, ZSTD_reset_compressedBlockState,
    };

    if dictBuffer.len() <= 8 || MEM_readLE32(dictBuffer) != ZSTD_MAGIC_DICTIONARY {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    // C uses a single ZSTD_compressedBlockState_t {rep, entropy}; the Rust
    // crate splits it (and the HUF workspace is internal to ZSTD_loadCEntropy).
    let mut rep = [0u32; 3];
    let Some(mut entropy) = ZSTD_entropyCTables_t::try_new() else {
        return ERROR(ErrorCode::MemoryAllocation);
    };
    ZSTD_reset_compressedBlockState(&mut rep, &mut entropy);
    ZSTD_loadCEntropy(&mut entropy, &mut rep, dictBuffer)
}

/* ------------------------------------------------------------------------ */
/* Legacy dictionary trainer (zdict.c)                                       */
/* ------------------------------------------------------------------------ */

const LLIMIT: usize = 64; /* heuristic */
const MINMATCHLENGTH: usize = 7; /* heuristic */
const MINRATIO: u32 = 4;
const NOISELENGTH: usize = 32;
const DICTLISTSIZE_DEFAULT: u32 = 10000;
pub const ZDICT_MAX_SAMPLES_SIZE: usize = 2000usize << 20;
pub const ZDICT_MIN_SAMPLES_SIZE: usize = ZDICT_CONTENTSIZE_MIN * MINRATIO as usize;

/// Port of `ZDICT_count`. Counts common bytes between `buffer[pIn..]` and
/// `buffer[pMatch..]`. Presumes a noisy guard band after the buffer end.
fn ZDICT_count(buffer: &[u8], mut pIn: usize, mut pMatch: usize) -> usize {
    use crate::common::bits::ZSTD_NbCommonBytes;
    const W: usize = core::mem::size_of::<usize>();
    let pStart = pIn;
    let base = buffer.as_ptr();
    // Upstream relies on the noise guard band to make the suffixes differ
    // before the end, but input with the noise's period defeats that
    // (upstream then reads past the buffer). Word compares while both
    // words are in bounds, then bytes up to the end: the same count
    // whenever upstream stays in bounds.
    while pIn.max(pMatch) + W <= buffer.len() {
        // SAFETY: both `W`-byte loads end within `buffer` (loop condition).
        let diff = unsafe {
            core::ptr::read_unaligned(base.add(pMatch) as *const usize)
                ^ core::ptr::read_unaligned(base.add(pIn) as *const usize)
        };
        if diff != 0 {
            pIn += ZSTD_NbCommonBytes(diff) as usize;
            return pIn - pStart;
        }
        pIn += W;
        pMatch += W;
    }
    while pIn < buffer.len() && pMatch < buffer.len() && buffer[pIn] == buffer[pMatch] {
        pIn += 1;
        pMatch += 1;
    }
    pIn - pStart
}

/// Port of `dictItem`.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct dictItem {
    pos: u32,
    length: u32,
    savings: u32,
}

/// Port of `ZDICT_initDictItem`.
fn ZDICT_initDictItem(d: &mut dictItem) {
    d.pos = 1;
    d.length = 0;
    d.savings = u32::MAX;
}

/// Port of `isIncluded`. (`buffer` end is a noisy guard band.)
fn isIncluded(buffer: &[u8], in_off: usize, into_off: usize, length: usize) -> i32 {
    let mut u = 0;
    while u < length {
        // Rust: running past the end of the buffer counts as a mismatch.
        // The guard band does not always stop the loop (samples can repeat
        // it), and upstream then reads out of bounds.
        match (buffer.get(in_off + u), buffer.get(into_off + u)) {
            (Some(a), Some(b)) if a == b => {}
            _ => break,
        }
        u += 1;
    }
    (u == length) as i32
}

/// Port of `ZDICT_rankUp`. Moves `table[u]` toward the front while its
/// savings exceed its predecessor's. Each entry it passes moves back one
/// slot (index + 1); `*trackedSlot` is updated when it designates one of
/// them. Returns the new slot of the moved entry.
fn ZDICT_rankUp(table: &mut [dictItem], mut u: u32, trackedSlot: &mut u32) -> u32 {
    let elt = table[u as usize];
    let startU = u;
    while (u > 1) && (table[(u - 1) as usize].savings < elt.savings) {
        table[u as usize] = table[(u - 1) as usize];
        u -= 1;
    }
    table[u as usize] = elt;
    if (*trackedSlot >= u) && (*trackedSlot < startU) {
        *trackedSlot += 1;
    }
    u
}

/// Port of `ZDICT_tryMerge`. Checks if `elt` can be merged into the table;
/// returns the destination id, or 0 if not merged. `table[0].pos` is the
/// element count.
///
/// `*eltNbToSkipPtr` is the slot of a table entry to exclude from merging
/// (0: none), usually the entry `elt` was copied from. If the merge moves
/// that entry back one slot (index + 1), `*eltNbToSkipPtr` is updated, so it
/// keeps designating the same entry.
fn ZDICT_tryMerge(
    table: &mut [dictItem],
    elt: dictItem,
    eltNbToSkipPtr: &mut u32,
    buffer: &[u8],
) -> u32 {
    use crate::common::mem::MEM_read64;
    let tableSize = table[0].pos;
    let eltNbToSkip = *eltNbToSkipPtr;
    let eltEnd = elt.pos + elt.length;

    /* tail overlap */
    let mut u = 1u32;
    while u < tableSize {
        if u == eltNbToSkip {
            u += 1;
            continue;
        }
        if (table[u as usize].pos > elt.pos) && (table[u as usize].pos <= eltEnd) {
            /* overlap, existing > new : append */
            let addedLength = table[u as usize].pos - elt.pos;
            table[u as usize].length += addedLength;
            table[u as usize].pos = elt.pos;
            // U32 arithmetic, wrapping as upstream's.
            table[u as usize].savings = table[u as usize]
                .savings
                .wrapping_add(elt.savings.wrapping_mul(addedLength) / elt.length); /* rough */
            table[u as usize].savings = table[u as usize].savings.wrapping_add(elt.length / 8); /* bonus */
            return ZDICT_rankUp(table, u, eltNbToSkipPtr);
        }
        u += 1;
    }

    /* front overlap */
    let mut u = 1u32;
    while u < tableSize {
        if u == eltNbToSkip {
            u += 1;
            continue;
        }
        if (table[u as usize].pos + table[u as usize].length >= elt.pos)
            && (table[u as usize].pos < elt.pos)
        {
            /* overlap, existing < new : append */
            let addedLength =
                eltEnd as i32 - (table[u as usize].pos + table[u as usize].length) as i32;
            table[u as usize].savings = table[u as usize].savings.wrapping_add(elt.length / 8); /* bonus */
            if addedLength > 0 {
                table[u as usize].length += addedLength as u32;
                table[u as usize].savings = table[u as usize]
                    .savings
                    .wrapping_add(elt.savings.wrapping_mul(addedLength as u32) / elt.length);
            }
            return ZDICT_rankUp(table, u, eltNbToSkipPtr);
        }

        if MEM_read64(&buffer[table[u as usize].pos as usize..])
            == MEM_read64(&buffer[(elt.pos + 1) as usize..])
        {
            if isIncluded(
                buffer,
                table[u as usize].pos as usize,
                (elt.pos + 1) as usize,
                table[u as usize].length as usize,
            ) != 0
            {
                // Upstream: `size_t addedLength = MAX(elt.length - table[u].length, 1)`:
                // the U32 difference wraps, and the savings product is a size_t.
                let addedLength =
                    core::cmp::max(elt.length.wrapping_sub(table[u as usize].length), 1) as usize;
                table[u as usize].pos = elt.pos;
                table[u as usize].savings = table[u as usize]
                    .savings
                    .wrapping_add(((elt.savings as usize).wrapping_mul(addedLength) / elt.length as usize) as u32);
                table[u as usize].length = core::cmp::min(elt.length, table[u as usize].length + 1);
                return u;
            }
        }
        u += 1;
    }

    0
}

/// Port of `ZDICT_removeDictItem`. `table[0].pos` stores the element count.
fn ZDICT_removeDictItem(table: &mut [dictItem], id: u32) {
    let max = table[0].pos;
    if id == 0 {
        return; /* protection */
    }
    let mut u = id;
    while u < max - 1 {
        table[u as usize] = table[(u + 1) as usize];
        u += 1;
    }
    table[0].pos -= 1;
}

/// Port of `ZDICT_insertDictItem`.
fn ZDICT_insertDictItem(table: &mut [dictItem], maxSize: u32, elt: dictItem, buffer: &[u8]) {
    /* merge if possible */
    let mut noSkip = 0u32;
    let mut mergeId = ZDICT_tryMerge(table, elt, &mut noSkip, buffer);
    if mergeId != 0 {
        let mut newMerge = 1u32;
        while newMerge != 0 {
            /* table[absorbedId] is merged away, so it must be dropped.
             * ZDICT_tryMerge() updates absorbedId if its rank sort moves that entry. */
            let mut absorbedId = mergeId;
            let absorbed = table[absorbedId as usize];
            newMerge = ZDICT_tryMerge(table, absorbed, &mut absorbedId, buffer);
            if newMerge != 0 {
                let merged = table[newMerge as usize];
                debug_assert!(table[absorbedId as usize] == absorbed);
                ZDICT_removeDictItem(table, absorbedId);
                /* the removal moved every later entry forward one slot */
                if newMerge > absorbedId {
                    newMerge -= 1;
                }
                debug_assert!(table[newMerge as usize] == merged);
                let _ = merged;
            }
            mergeId = newMerge;
        }
        return;
    }

    /* insert */
    {
        let mut nextElt = table[0].pos;
        if nextElt >= maxSize {
            nextElt = maxSize - 1;
        }
        let mut current = nextElt - 1;
        while table[current as usize].savings < elt.savings {
            table[(current + 1) as usize] = table[current as usize];
            current = current.wrapping_sub(1);
        }
        table[(current + 1) as usize] = elt;
        table[0].pos = nextElt + 1;
    }
}

/// Port of `ZDICT_dictSize`.
fn ZDICT_dictSize(dictList: &[dictItem]) -> u32 {
    let mut dictSize = 0u32;
    for u in 1..dictList[0].pos as usize {
        dictSize += dictList[u].length;
    }
    dictSize
}

/// Port of `ZDICT_analyzePos`.
///
/// `suffix0` is the full sentinel-prefixed array: the C `suffix` pointer is
/// `suffix0 + 1`, so the C `suffix[X]` is `suffix0[X+1]` here, and the C
/// `*(suffix+start-1)` (== `*((suffix+start)-1)`) is `suffix0[start]`.
fn ZDICT_analyzePos(
    doneMarks: &mut [u8],
    suffix0: &[i32],
    mut start: u32,
    buffer: &[u8],
    minRatio: u32,
) -> dictItem {
    use crate::common::mem::MEM_read16;
    // suffix[i] (C) == suffix0[i+1]
    let sfx = |i: u32| -> usize { suffix0[(i + 1) as usize] as usize };
    // Rust: upstream's scans below assume the noise guard band ends every
    // match, so they read past the buffer on samples that repeat the noise.
    // Reads beyond the end yield a value unique to that position (never
    // equal to a byte or to each other), which ends those scans; in-bounds
    // results are unchanged.
    let at = |i: usize| -> usize { if i < buffer.len() { buffer[i] as usize } else { 256 + i } };

    let mut lengthList = [0u32; LLIMIT];
    let mut cumulLength = [0u32; LLIMIT];
    let mut savings = [0u32; LLIMIT];
    let b = buffer;
    let mut maxLength: usize = LLIMIT;
    let mut pos: usize = sfx(start);
    let mut end = start;
    let mut solution = dictItem::default();

    /* init */
    doneMarks[pos] = 1;

    /* trivial repetition cases */
    if (MEM_read16(&b[pos..]) == MEM_read16(&b[pos + 2..]))
        || (MEM_read16(&b[pos + 1..]) == MEM_read16(&b[pos + 3..]))
        || (MEM_read16(&b[pos + 2..]) == MEM_read16(&b[pos + 4..]))
    {
        /* skip and mark segment */
        let pattern16 = MEM_read16(&b[pos + 4..]);
        let mut patternEnd = 6usize;
        while pos + patternEnd + 2 <= b.len() && MEM_read16(&b[pos + patternEnd..]) == pattern16 {
            patternEnd += 2;
        }
        if at(pos + patternEnd) == at(pos + patternEnd - 1) {
            patternEnd += 1;
        }
        for u in 1..patternEnd.min(doneMarks.len().saturating_sub(pos)) {
            doneMarks[pos + u] = 1;
        }
        return solution;
    }

    /* look forward */
    {
        let mut length;
        loop {
            end += 1;
            // Rust: the sentinel normally ends the run; samples that
            // repeat the guard noise run past it (upstream reads out of
            // bounds), so stop at the end of the suffix array.
            if end as usize + 1 >= suffix0.len() {
                break;
            }
            length = ZDICT_count(b, pos, sfx(end));
            if length < MINMATCHLENGTH {
                break;
            }
        }
    }

    /* look backward */
    {
        let mut length;
        loop {
            length = ZDICT_count(b, pos, suffix0[start as usize] as usize);
            if length >= MINMATCHLENGTH {
                // Rust: as above, at the start sentinel.
                if start == 0 {
                    break;
                }
                start -= 1;
            }
            if length < MINMATCHLENGTH {
                break;
            }
        }
    }

    /* exit if not found a minimum nb of repetitions */
    if end - start < minRatio {
        for idx in start..end {
            doneMarks[sfx(idx)] = 1;
        }
        return solution;
    }

    {
        let mut refinedStart = start;
        let mut refinedEnd = end;

        let mut mml = MINMATCHLENGTH as u32;
        loop {
            let mut currentChar: usize = 0;
            let mut currentCount: u32 = 0;
            let mut currentID = refinedStart;
            let mut selectedCount: u32 = 0;
            let mut selectedID = currentID;
            for id in refinedStart..refinedEnd {
                if at(sfx(id) + mml as usize) != currentChar {
                    if currentCount > selectedCount {
                        selectedCount = currentCount;
                        selectedID = currentID;
                    }
                    currentID = id;
                    currentChar = at(sfx(id) + mml as usize);
                    currentCount = 0;
                }
                currentCount += 1;
            }
            if currentCount > selectedCount {
                /* for last */
                selectedCount = currentCount;
                selectedID = currentID;
            }

            if selectedCount < minRatio {
                break;
            }
            refinedStart = selectedID;
            refinedEnd = refinedStart + selectedCount;
            mml += 1;
        }

        /* evaluate gain based on new dict */
        start = refinedStart;
        pos = sfx(refinedStart);
        end = start;
        for l in lengthList.iter_mut() {
            *l = 0;
        }

        /* look forward */
        {
            let mut length;
            loop {
                end += 1;
                if end as usize + 1 >= suffix0.len() {
                    break;
                }
                length = ZDICT_count(b, pos, sfx(end));
                if length >= LLIMIT {
                    length = LLIMIT - 1;
                }
                lengthList[length] += 1;
                if length < MINMATCHLENGTH {
                    break;
                }
            }
        }

        /* look backward */
        {
            let mut length = MINMATCHLENGTH;
            while (length >= MINMATCHLENGTH) && (start > 0) {
                length = ZDICT_count(b, pos, suffix0[start as usize] as usize);
                if length >= LLIMIT {
                    length = LLIMIT - 1;
                }
                lengthList[length] += 1;
                if length >= MINMATCHLENGTH {
                    start -= 1;
                }
            }
        }

        /* largest useful length */
        for c in cumulLength.iter_mut() {
            *c = 0;
        }
        cumulLength[maxLength - 1] = lengthList[maxLength - 1];
        for i in (0..=(maxLength - 2)).rev() {
            cumulLength[i] = cumulLength[i + 1] + lengthList[i];
        }

        {
            let mut u = LLIMIT - 1;
            while u >= MINMATCHLENGTH {
                if cumulLength[u] >= minRatio {
                    break;
                }
                u -= 1;
            }
            maxLength = u;
        }

        /* reduce maxLength in case of final into repetitive data */
        {
            let mut l = maxLength as u32;
            let c = at(pos + maxLength - 1);
            while l > 2 && at(pos + l as usize - 2) == c {
                l -= 1;
            }
            maxLength = l as usize;
        }
        if maxLength < MINMATCHLENGTH {
            return solution; /* skip : no long-enough solution */
        }

        /* calculate savings */
        savings[5] = 0;
        for u in MINMATCHLENGTH..=maxLength {
            savings[u] = savings[u - 1].wrapping_add(lengthList[u].wrapping_mul(u as u32 - 3));
        }

        solution.pos = pos as u32;
        solution.length = maxLength as u32;
        solution.savings = savings[maxLength];

        /* mark positions done */
        {
            for id in start..end {
                let testedPos = sfx(id) as u32;
                let length: u32 = if testedPos == pos as u32 {
                    solution.length
                } else {
                    let mut length = ZDICT_count(b, pos, testedPos as usize) as u32;
                    if length > solution.length {
                        length = solution.length;
                    }
                    length
                };
                let pEnd = testedPos + length;
                for p in testedPos..pEnd.min(doneMarks.len() as u32) {
                    doneMarks[p as usize] = 1;
                }
            }
        }
    }

    solution
}

/// Port of `ZDICT_trainBuffer_legacy`. Sorts the buffer with `divsufsort`,
/// then finds repeated patterns via `analyzePos`. `buffer` must end with a
/// noisy guard band. Returns 0 on success or an error code.
fn ZDICT_trainBuffer_legacy(
    dictList: &mut [dictItem],
    dictListSize: u32,
    buffer: &[u8],
    mut bufferSize: usize,
    fileSizes: &[usize],
    mut nbFiles: u32,
    mut minRatio: u32,
) -> usize {
    use crate::dict_builder::divsufsort::divsufsort;

    if minRatio < MINRATIO {
        minRatio = MINRATIO;
    }

    /* limit sample set size (divsufsort limitation) */
    while bufferSize > ZDICT_MAX_SAMPLES_SIZE {
        nbFiles -= 1;
        bufferSize -= fileSizes[nbFiles as usize];
    }

    // suffix0 has a sentinel on either side of the sorted range.
    let mut suffix0 = Vec::new();
    let mut reverseSuffix = Vec::new();
    let mut doneMarks = Vec::new();
    if suffix0.try_reserve_exact(bufferSize + 2).is_err()
        || reverseSuffix.try_reserve_exact(bufferSize).is_err()
        || doneMarks.try_reserve_exact(bufferSize + 16).is_err()
    {
        return ERROR(ErrorCode::MemoryAllocation);
    }
    suffix0.resize(bufferSize + 2, 0i32);
    reverseSuffix.resize(bufferSize, 0u32);
    doneMarks.resize(bufferSize + 16, 0u8);

    /* sort */
    {
        let divResult = divsufsort(
            &buffer[..bufferSize],
            &mut suffix0[1..1 + bufferSize],
            bufferSize as i32,
        );
        if divResult != 0 {
            return ERROR(ErrorCode::Generic);
        }
    }
    suffix0[1 + bufferSize] = bufferSize as i32; /* leads into noise (suffix[bufferSize]) */
    suffix0[0] = bufferSize as i32; /* leads into noise (suffix[-1]) */

    /* build reverse suffix sort */
    for pos in 0..bufferSize {
        reverseSuffix[suffix0[1 + pos] as usize] = pos as u32;
    }
    /* (filePos border tracking is unused at this stage; omitted) */

    /* find patterns */
    {
        let mut cursor: usize = 0;
        while cursor < bufferSize {
            if doneMarks[cursor] != 0 {
                cursor += 1;
                continue;
            }
            let solution = ZDICT_analyzePos(
                &mut doneMarks,
                &suffix0,
                reverseSuffix[cursor],
                buffer,
                minRatio,
            );
            if solution.length == 0 {
                cursor += 1;
                continue;
            }
            ZDICT_insertDictItem(dictList, dictListSize, solution, buffer);
            cursor += solution.length as usize;
        }
    }

    0
}

const g_selectivity_default: u32 = 9;

/// Port of `ZDICT_trainFromBuffer_unsafe_legacy`. `samplesBuffer` must be
/// followed by a noisy guard band.
fn ZDICT_trainFromBuffer_unsafe_legacy(
    dictBuffer: &mut [u8],
    maxDictSize: usize,
    samplesBuffer: &[u8],
    samplesSizes: &[usize],
    nbSamples: u32,
    params: ZDICT_legacy_params_t,
) -> usize {
    let dictListSize = core::cmp::max(
        core::cmp::max(DICTLISTSIZE_DEFAULT, nbSamples),
        (maxDictSize / 16) as u32,
    );
    let dictList = super::training_vec(dictListSize as usize, dictItem::default());
    let selectivity = if params.selectivityLevel == 0 {
        g_selectivity_default
    } else {
        params.selectivityLevel
    };
    let minRep = if selectivity > 30 {
        MINRATIO
    } else {
        nbSamples >> selectivity
    };
    let targetDictSize = maxDictSize;
    let samplesBuffSize = ZDICT_totalSampleSize(samplesSizes, nbSamples);
    let dictSize;

    /* checks */
    let Ok(mut dictList) = dictList else {
        return ERROR(ErrorCode::MemoryAllocation);
    };
    if maxDictSize < ZDICT_DICTSIZE_MIN {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    if samplesBuffSize < ZDICT_MIN_SAMPLES_SIZE {
        return ERROR(ErrorCode::DictionaryCreationFailed);
    }

    /* init */
    ZDICT_initDictItem(&mut dictList[0]);

    /* build dictionary */
    let status = ZDICT_trainBuffer_legacy(
        &mut dictList,
        dictListSize,
        samplesBuffer,
        samplesBuffSize,
        samplesSizes,
        nbSamples,
        minRep,
    );
    if ERR_isError(status) {
        return status;
    }

    /* display best matches: printing dropped, but upstream's bounds check
     * runs only at notificationLevel >= 3 and changes the result. */
    if params.zParams.notificationLevel >= 3 {
        let nb = dictList[0].pos.min(25);
        for item in dictList.iter().take(nb as usize).skip(1) {
            let (pos, length) = (item.pos, item.length);
            if pos as usize > samplesBuffSize
                || pos.wrapping_add(length) as usize > samplesBuffSize
            {
                return ERROR(ErrorCode::Generic); /* should never happen */
            }
        }
    }

    /* create dictionary */
    {
        let mut dictContentSize = ZDICT_dictSize(&dictList);
        if (dictContentSize as usize) < ZDICT_CONTENTSIZE_MIN {
            return ERROR(ErrorCode::DictionaryCreationFailed); /* too small */
        }
        let _ = targetDictSize; /* used only by the omitted warnings */

        /* limit dictionary size */
        {
            let max = dictList[0].pos;
            let mut currentSize: u32 = 0;
            let mut n = 1u32;
            while n < max {
                currentSize += dictList[n as usize].length;
                if currentSize as usize > targetDictSize {
                    currentSize -= dictList[n as usize].length;
                    break;
                }
                n += 1;
            }
            dictList[0].pos = n;
            dictContentSize = currentSize;
        }

        /* build dict content (filled from the back of dictBuffer) */
        {
            let mut ptr = maxDictSize; // BYTE* ptr = dictBuffer + maxDictSize
            for u in 1..dictList[0].pos as usize {
                let l = dictList[u].length as usize;
                ptr -= l;
                if ptr > maxDictSize {
                    return ERROR(ErrorCode::Generic); /* should not happen */
                }
                let src = dictList[u].pos as usize;
                dictBuffer[ptr..ptr + l].copy_from_slice(&samplesBuffer[src..src + l]);
            }
        }

        dictSize = ZDICT_addEntropyTablesFromBuffer_advanced(
            dictBuffer,
            dictContentSize as usize,
            maxDictSize,
            samplesBuffer,
            samplesSizes,
            nbSamples,
            params.zParams,
        );
    }

    dictSize
}

/// Port of `ZDICT_trainFromBuffer_legacy`. Duplicates the samples buffer and
/// appends a noisy guard band before training.
pub fn ZDICT_trainFromBuffer_legacy(
    dictBuffer: &mut [u8],
    dictBufferCapacity: usize,
    samplesBuffer: &[u8],
    samplesSizes: &[usize],
    nbSamples: u32,
    params: ZDICT_legacy_params_t,
) -> usize {
    let sBuffSize = match super::validate_training_buffers(
        dictBuffer, dictBufferCapacity, samplesBuffer, samplesSizes, nbSamples,
    ) {
        Ok(size) => size,
        Err(error) => return error,
    };
    if sBuffSize < ZDICT_MIN_SAMPLES_SIZE {
        return 0; /* not enough content => no dictionary */
    }
    let mut newBuff = match super::training_vec(sBuffSize + NOISELENGTH, 0u8) {
        Ok(buffer) => buffer,
        Err(error) => return error,
    };
    newBuff[..sBuffSize].copy_from_slice(&samplesBuffer[..sBuffSize]);
    ZDICT_fillNoise(&mut newBuff[sBuffSize..], NOISELENGTH); /* guard band */
    ZDICT_trainFromBuffer_unsafe_legacy(
        dictBuffer,
        dictBufferCapacity,
        &newBuff,
        samplesSizes,
        nbSamples,
        params,
    )
}

/// Port of `ZDICT_addEntropyTablesFromBuffer`.
pub fn ZDICT_addEntropyTablesFromBuffer(
    dictBuffer: &mut [u8],
    dictContentSize: usize,
    dictBufferCapacity: usize,
    samplesBuffer: &[u8],
    samplesSizes: &[usize],
    nbSamples: u32,
) -> usize {
    let params = ZDICT_params_t::default();
    ZDICT_addEntropyTablesFromBuffer_advanced(
        dictBuffer,
        dictContentSize,
        dictBufferCapacity,
        samplesBuffer,
        samplesSizes,
        nbSamples,
        params,
    )
}

/// Port of `ZDICT_trainFromBuffer`. The public default trainer: optimizes
/// fastCover with `d=8, steps=4, level=3`.
pub fn ZDICT_trainFromBuffer(
    dictBuffer: &mut [u8],
    dictBufferCapacity: usize,
    samplesBuffer: &[u8],
    samplesSizes: &[usize],
    nbSamples: u32,
) -> usize {
    let mut params = ZDICT_fastCover_params_t::default();
    params.d = 8;
    params.steps = 4;
    /* Default to level 3 */
    params.zParams.compressionLevel = 3;
    crate::dict_builder::fastcover::fastcover_c::ZDICT_optimizeTrainFromBuffer_fastCover(
        dictBuffer,
        dictBufferCapacity,
        samplesBuffer,
        samplesSizes,
        nbSamples,
        &mut params,
    )
}

/// Port of `ZDICT_maxRep`.
fn ZDICT_maxRep(reps: &[u32; ZSTD_REP_NUM]) -> u32 {
    let mut maxRep = reps[0];
    for r in 1..ZSTD_REP_NUM {
        maxRep = core::cmp::max(maxRep, reps[r]);
    }
    maxRep
}

/// Port of `ZDICT_finalizeDictionary`. Wraps `customDictContent` with a
/// dictionary header (magic + dictID), entropy tables, and padding,
/// writing the final dictionary into `dictBuffer`. Returns the dict size.
#[allow(clippy::too_many_arguments)]
pub fn ZDICT_finalizeDictionary(
    dictBuffer: &mut [u8],
    dictBufferCapacity: usize,
    customDictContent: &[u8],
    mut dictContentSize: usize,
    samplesBuffer: &[u8],
    samplesSizes: &[usize],
    nbSamples: u32,
    params: ZDICT_params_t,
) -> usize {
    if let Err(error) = super::validate_training_buffers(
        dictBuffer, dictBufferCapacity, samplesBuffer, samplesSizes, nbSamples,
    ) {
        return error;
    }
    if dictContentSize > customDictContent.len() {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    const HBUFFSIZE: usize = 256;
    let mut header = [0u8; HBUFFSIZE];
    let compressionLevel = if params.compressionLevel == 0 {
        ZSTD_CLEVEL_DEFAULT
    } else {
        params.compressionLevel
    };
    /* The final dictionary content must be at least as large as the largest repcode. */
    let minContentSize = ZDICT_maxRep(&repStartValue) as usize;
    let paddingSize: usize;
    // C `dictContent`: offset of the kept content in `customDictContent`.
    let mut dictContent: usize = 0;

    /* check conditions */
    if dictBufferCapacity < dictContentSize {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    if dictBufferCapacity < ZDICT_DICTSIZE_MIN {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }

    /* dictionary header */
    MEM_writeLE32(&mut header[..], ZSTD_MAGIC_DICTIONARY);
    {
        let randomID = XXH64(&customDictContent[..dictContentSize], 0);
        let compliantID = (randomID % ((1u64 << 31) - 32768)) as u32 + 32768;
        let dictID = if params.dictID != 0 {
            params.dictID
        } else {
            compliantID
        };
        MEM_writeLE32(&mut header[4..], dictID);
    }
    let mut hSize: usize = 8;

    /* entropy tables */
    {
        let eSize = ZDICT_analyzeEntropy(
            &mut header[hSize..],
            compressionLevel,
            samplesBuffer,
            samplesSizes,
            nbSamples,
            &customDictContent[..dictContentSize],
            dictContentSize,
        );
        if ERR_isError(eSize) {
            return eSize;
        }
        hSize += eSize;
    }

    /* Shrink the content size if it doesn't fit in the buffer. */
    if hSize + dictContentSize > dictBufferCapacity {
        let newContentSize = dictBufferCapacity - hSize;
        dictContent += dictContentSize - newContentSize;
        dictContentSize = newContentSize;
    }

    /* Pad the dictionary content with zeros if it is too small. */
    if dictContentSize < minContentSize {
        if hSize + minContentSize > dictBufferCapacity {
            return ERROR(ErrorCode::DstSizeTooSmall);
        }
        paddingSize = minContentSize - dictContentSize;
    } else {
        paddingSize = 0;
    }

    {
        let dictSize = hSize + paddingSize + dictContentSize;

        /* header | padding | content */
        let content_dst = hSize + paddingSize;
        dictBuffer[content_dst..content_dst + dictContentSize]
            .copy_from_slice(&customDictContent[dictContent..dictContent + dictContentSize]);
        dictBuffer[..hSize].copy_from_slice(&header[..hSize]);
        for b in &mut dictBuffer[hSize..hSize + paddingSize] {
            *b = 0;
        }
        dictSize
    }
}

/// Port of `ZDICT_addEntropyTablesFromBuffer_advanced`.
fn ZDICT_addEntropyTablesFromBuffer_advanced(
    dictBuffer: &mut [u8],
    dictContentSize: usize,
    dictBufferCapacity: usize,
    samplesBuffer: &[u8],
    samplesSizes: &[usize],
    nbSamples: u32,
    params: ZDICT_params_t,
) -> usize {
    if let Err(error) = super::validate_training_buffers(
        dictBuffer, dictBufferCapacity, samplesBuffer, samplesSizes, nbSamples,
    ) {
        return error;
    }
    // Rust-only length checks; upstream accepts capacities below
    // ZDICT_DICTSIZE_MIN here, so only the header's 8 bytes are required.
    if dictContentSize > dictBufferCapacity || dictBufferCapacity < 8 {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    let compressionLevel = if params.compressionLevel == 0 {
        ZSTD_CLEVEL_DEFAULT
    } else {
        params.compressionLevel
    };
    let mut hSize: usize = 8;

    /* calculate entropy tables (content currently sits at the buffer end) */
    {
        let content = match super::training_copy(&dictBuffer[dictBufferCapacity - dictContentSize..dictBufferCapacity]) {
            Ok(content) => content,
            Err(error) => return error,
        };
        let eSize = ZDICT_analyzeEntropy(
            &mut dictBuffer[hSize..dictBufferCapacity],
            compressionLevel,
            samplesBuffer,
            samplesSizes,
            nbSamples,
            &content,
            dictContentSize,
        );
        if ERR_isError(eSize) {
            return eSize;
        }
        hSize += eSize;
    }

    /* add dictionary header (after entropy tables) */
    MEM_writeLE32(&mut dictBuffer[..], ZSTD_MAGIC_DICTIONARY);
    {
        let randomID = XXH64(
            &dictBuffer[dictBufferCapacity - dictContentSize..dictBufferCapacity],
            0,
        );
        let compliantID = (randomID % ((1u64 << 31) - 32768)) as u32 + 32768;
        let dictID = if params.dictID != 0 {
            params.dictID
        } else {
            compliantID
        };
        MEM_writeLE32(&mut dictBuffer[4..], dictID);
    }

    if hSize + dictContentSize < dictBufferCapacity {
        dictBuffer.copy_within(
            dictBufferCapacity - dictContentSize..dictBufferCapacity,
            hSize,
        );
    }
    core::cmp::min(dictBufferCapacity, hSize + dictContentSize)
}


#[cfg(test)]
mod tests {
    use super::*;

    /// S160 (upstream `7c1d37c3b`): the reproduction from the commit
    /// message. The fourth item bridges the second and third; the cascading
    /// merge lifts the absorbing entry from slot 3 to slot 1, which moves the
    /// absorbed entry from slot 2 to slot 3. Before the fix the fixpoint
    /// removed slot 2, so the unrelated segment at 1000 was deleted and the
    /// absorbed entry survived as a duplicate.
    #[test]
    fn S160_insertDictItem_keeps_the_slot_of_the_absorbed_entry() {
        // Distinct bytes, so the front-overlap MEM_read64 comparison never matches.
        let mut x = 1u32;
        let buffer: Vec<u8> = (0..2048)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                (x >> 24) as u8
            })
            .collect();
        let mut table = [dictItem::default(); 8];
        ZDICT_initDictItem(&mut table[0]);
        let item = |pos, length, savings| dictItem { pos, length, savings };
        for elt in [item(1000, 10, 200), item(340, 20, 100), item(300, 20, 90), item(320, 30, 60)] {
            ZDICT_insertDictItem(&mut table, 8, elt, &buffer);
        }
        assert_eq!(table[0].pos, 3);
        assert_eq!(table[1], item(300, 60, 238));
        assert_eq!(table[2], item(1000, 10, 200));
    }

    /// `ZDICT_rankUp` moves the tracked slot back one slot when the moved
    /// entry passes it, and leaves it otherwise.
    #[test]
    fn S160_rankUp_tracks_the_passed_slot() {
        let item = |savings| dictItem { pos: savings, length: 1, savings };
        let mut table = [item(0), item(50), item(40), item(30), item(45)];
        let mut tracked = 2;
        assert_eq!(ZDICT_rankUp(&mut table, 4, &mut tracked), 2);
        assert_eq!(tracked, 3);
        assert_eq!(table[3], item(40));
        let mut table = [item(0), item(50), item(40), item(30), item(45)];
        let mut tracked = 1;
        assert_eq!(ZDICT_rankUp(&mut table, 4, &mut tracked), 2);
        assert_eq!(tracked, 1);
    }
}
