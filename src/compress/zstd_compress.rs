//! Translation of `lib/compress/zstd_compress.c`. Top-level compression
//! API and orchestration.

#![allow(non_snake_case)]
#![allow(clippy::default_constructed_unit_structs)]
#![allow(clippy::field_reassign_with_default)]
#![allow(clippy::implicit_saturating_sub)]
#![allow(clippy::needless_late_init)]
#![allow(clippy::needless_return)]
#![allow(clippy::needless_option_as_deref)]
#![allow(clippy::type_complexity)]

use crate::common::bits::ZSTD_highbit32;
use crate::common::error::{ERR_isError, ErrorCode, ERROR};
use crate::common::mem::{
    MEM_32bits, MEM_64bits, MEM_read64, MEM_write64, MEM_writeLE16, MEM_writeLE24, MEM_writeLE32,
    MEM_writeLE64,
};
use crate::compress::fse_compress::{FSE_CTable, FSE_CTABLE_SIZE_U32};
use crate::compress::hist::HIST_countFast_wksp;
use crate::compress::huf_compress::HUF_CElt;
use crate::compress::seq_store::{
    Repcodes_t, SeqStore_t, ZSTD_countSeqStoreLiteralsBytes, ZSTD_countSeqStoreMatchBytes,
    ZSTD_deriveSeqStoreChunkInto, ZSTD_longLengthType_e, ZSTD_seqStore_resolveOffCodes,

};
use crate::compress::zstd_compress_literals::{
    HUF_repeat, ZSTD_compressLiterals, ZSTD_literalsCompressionIsDisabled, ZSTD_minGain,
};
use crate::compress::zstd_compress_sequences::{
    FSE_repeat, ZSTD_DefaultPolicy_e, ZSTD_buildCTable, ZSTD_encodeSequences,
    ZSTD_selectEncodingType,
};
use crate::decompress::zstd_decompress_block::{
    DefaultMaxOff, LLFSELog, LL_defaultNorm, LL_defaultNormLog, MLFSELog, ML_defaultNorm,
    ML_defaultNormLog, MaxLL, MaxML, MaxOff, MaxSeq, OF_defaultNorm, OF_defaultNormLog, OffFSELog,
    SymbolEncodingType_e, ZSTD_blockHeaderSize, LONGNBSEQ, MIN_CBLOCK_SIZE, ZSTD_BLOCKSIZE_MAX,
};





/// Port of `ZSTD_blockSplitCtx` (`zstd_compress_internal.h:463`).
/// Keeps reusable seq-store scratch for recursive block-split
/// estimation plus the final partition table.
#[derive(Debug, Clone)]
pub struct ZSTD_blockSplitCtx {
    pub fullSeqStoreChunk: SeqStore_t,
    pub firstHalfSeqStore: SeqStore_t,
    pub secondHalfSeqStore: SeqStore_t,
    pub currSeqStore: SeqStore_t,
    pub nextSeqStore: SeqStore_t,
    /// Splits, followed by the end of the block.
    pub partitions: [u32; ZSTD_MAX_NB_BLOCK_SPLITS + 1],
    pub entropyMetadata: ZSTD_entropyCTablesMetadata_t,
    pub entropyScratch: ZSTD_entropyScratch,
}

impl Default for ZSTD_blockSplitCtx {
    fn default() -> Self {
        Self::try_new().expect("block splitter workspace allocation")
    }
}

impl ZSTD_blockSplitCtx {
    fn try_new() -> Option<Self> {
        let mk = || SeqStore_t::try_with_capacity(ZSTD_BLOCKSIZE_MAX / 3, ZSTD_BLOCKSIZE_MAX);
        Some(Self {
            fullSeqStoreChunk: mk()?,
            firstHalfSeqStore: mk()?,
            secondHalfSeqStore: mk()?,
            currSeqStore: mk()?,
            nextSeqStore: mk()?,
            partitions: [0; ZSTD_MAX_NB_BLOCK_SPLITS + 1],
            entropyMetadata: ZSTD_entropyCTablesMetadata_t::default(),
            entropyScratch: ZSTD_entropyScratch::try_new()?,
        })
    }
}

/// Upstream `STREAM_ACCUMULATOR_MIN` — lifted here to avoid a circular
/// `zstd_compress_sequences` import when `ZSTD_seqToCodes` checks
/// whether an offCode crosses the long-offset split threshold.
#[inline]
const fn STREAM_ACCUMULATOR_MIN() -> u32 {
    if MEM_32bits() != 0 {
        25
    } else {
        57
    }
}

/// Port of `ZSTD_CCtx_s` (`zstd_compress_internal.h`).
///
/// Field order and names follow upstream. Rust differences:
/// - `blockState` is spread over `ms`, `prevEntropy`/`nextEntropy` and
///   `prev_rep`/`next_rep`; `tmpWorkspace` is `entropyScratch`.
/// - buffers are `Vec`s instead of workspace reservations.
/// - `cdict`, `localDict.cdict` and `winCDict` are shared CDict handles.
/// - `winOwned`, `winCDict` and `winRetainAddr` hold the memory upstream's
///   window pointers keep referencing after a call returns (see
///   `ZSTD_winMem`).
pub struct ZSTD_CCtx {
    pub(crate) stage: ZSTD_compressionStage_e,
    /// == 1 if cParams (except wlog) or compression level changed in
    /// requestedParams; triggers transmission of new params to ZSTDMT.
    pub(crate) cParamsChanged: i32,
    /// == 1 if the CPU supports BMI1 & BMI2, determined once per context
    /// lifetime. Never read this directly: use `ZSTD_CCtx_get_bmi2()`.
    pub(crate) bmi2: i32,
    pub(crate) requestedParams: ZSTD_CCtx_params,
    pub(crate) appliedParams: ZSTD_CCtx_params,
    /// Param storage used by the simple API, not sticky.
    pub(crate) simpleApiParams: ZSTD_CCtx_params,
    pub(crate) dictID: u32,
    pub(crate) dictContentSize: usize,

    pub(crate) blockSizeMax: usize,
    pub(crate) pledgedSrcSizePlusOne: u64,
    pub(crate) consumedSrcSize: u64,
    pub(crate) producedCSize: u64,
    pub(crate) xxhState: crate::common::xxhash::XXH64_state_t,
    pub(crate) customMem: ZSTD_customMem,
    #[cfg(feature = "std")]
    pub(crate) threadPoolRef: Option<crate::common::pool::POOL_ctx>,
    #[cfg(feature = "mt")]
    pub(crate) rayonThreadPoolRef: Option<std::sync::Arc<rayon::ThreadPool>>,
    pub(crate) staticSize: usize,
    pub(crate) isFirstBlock: i32,
    pub(crate) initialized: bool,

    pub(crate) seqStore: Option<SeqStore_t>,
    pub(crate) ldmState: Option<crate::compress::zstd_ldm::ldmState_t>,
    pub(crate) ldmSequences: crate::compress::zstd_ldm::RawSeqStore_t,
    /// Upstream `externSeqStore`.
    pub(crate) externalMatchStore: Option<crate::compress::zstd_ldm::RawSeqStore_t>,
    // blockState
    pub(crate) ms: Option<crate::compress::match_state::ZSTD_MatchState_t>,
    pub(crate) prevEntropy: ZSTD_entropyCTables_t,
    pub(crate) nextEntropy: ZSTD_entropyCTables_t,
    pub(crate) prev_rep: [u32; 3],
    pub(crate) next_rep: [u32; 3],
    /// Upstream `tmpWorkspace`.
    pub(crate) entropyScratch: ZSTD_entropyScratch,

    /// Whether we are streaming or not.
    pub(crate) bufferedPolicy: ZSTD_buffered_policy_e,

    // streaming
    pub(crate) inBuff: Vec<u8>,
    pub(crate) inBuffSize: usize,
    pub(crate) inToCompress: usize,
    pub(crate) inBuffPos: usize,
    pub(crate) inBuffTarget: usize,
    pub(crate) outBuff: Vec<u8>,
    /// Upstream `extSeqBuf`: sequences from an external sequence producer
    /// (`ZSTD_registerSequenceProducer`), reused between blocks.
    pub(crate) extSeqBuf: Vec<ZSTD_Sequence>,
    pub(crate) outBuffSize: usize,
    pub(crate) outBuffContentSize: usize,
    pub(crate) outBuffFlushedSize: usize,
    pub(crate) streamStage: ZSTD_cStreamStage,
    pub(crate) frameEnded: u32,

    // Stable in/out buffer verification
    pub(crate) expectedInBuffer: ZSTD_expectedInBuffer,
    /// Bytes of the stable input buffer reported consumed but not yet
    /// compressed.
    pub(crate) stableIn_notConsumed: usize,
    pub(crate) expectedOutBufferSize: usize,

    // Dictionary
    pub(crate) localDict: ZSTD_localDict,
    pub(crate) cdict: Option<ZSTD_CDict>,
    /// Single-usage dictionary.
    pub(crate) prefixDict: ZSTD_prefixDict,

    // Multi-threading
    #[cfg(feature = "mt")]
    pub(crate) mtctx: Option<Box<crate::compress::zstdmt_compress::ZSTDMT_CCtx>>,
    pub(crate) mtctxSizeHint: usize,

    /// Workspace for the block splitter.
    pub(crate) blockSplitCtx: Option<ZSTD_blockSplitCtx>,

    pub(crate) seqCollector: SeqCollector,
    /// Rust: upstream's `seqCollector.seqStart` (the caller's array); the
    /// sequences are copied out by `ZSTD_generateSequences`.
    pub(crate) seqCollectorOut: Vec<ZSTD_Sequence>,

    // Rust-only: memory behind the window (see `ZSTD_winMem`).
    /// `ZSTD_winMem::Owned(k)`.
    pub(crate) winOwned: [Vec<u8>; 2],
    /// `ZSTD_winMem::CDict`: the CDict whose content the window references.
    pub(crate) winCDict: Option<ZSTD_CDict>,
    /// Address one past the last byte given to `ZSTD_compressContinue`, to
    /// detect adjacent input the way upstream compares pointers (never
    /// dereferenced).
    pub(crate) winRetainAddr: usize,

    /// Rust-only debug counter for `ZSTD_TRACE_BLOCKS`.
    pub(crate) traceBlockIndex: usize,
}

/// Port of `ZSTD_CCtx_get_bmi2` (`zstd_compress_internal.h`). Returns the
/// per-context BMI2 dispatch hint, to be passed to a lower-level
/// BMI2/default selector; read it through this helper, never `cctx.bmi2`
/// directly. Upstream returns 0 when BMI2 is enabled at compile time
/// (`DYNAMIC_BMI2 == 0`); the Rust port always dispatches at run time, and
/// `ZSTD_cpuSupportsBmi2` resolves statically in such builds. Like
/// `ZSTD_DCtx_get_bmi2`, this is not a CPU capability test and does not
/// change the output.
#[inline]
pub(crate) fn ZSTD_CCtx_get_bmi2(cctx: &ZSTD_CCtx) -> i32 {
    cctx.bmi2
}

/// Port of upstream's `expectedInBuffer` (a `ZSTD_inBuffer`): the input
/// buffer seen at the end of the last call, by address (Rust keeps no
/// reference to it).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ZSTD_expectedInBuffer {
    pub(crate) src: usize,
    pub(crate) size: usize,
    pub(crate) pos: usize,
}

/// Port of `ZSTD_localDict`. Rust always owns the bytes (`dictBuffer`;
/// upstream's by-reference `dict` would outlive the borrow).
#[derive(Clone, Default)]
pub(crate) struct ZSTD_localDict {
    pub(crate) dictBuffer: Vec<u8>,
    pub(crate) dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
    pub(crate) cdict: Option<ZSTD_CDict>,
}

/// Port of `ZSTD_prefixDict`. Rust owns a copy of the prefix (upstream
/// references caller memory until the next frame starts).
#[derive(Clone, Default)]
pub(crate) struct ZSTD_prefixDict {
    pub(crate) dict: Vec<u8>,
    pub(crate) dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
}

impl core::fmt::Debug for ZSTD_CCtx {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ZSTD_CCtx")
            .field("stage", &self.stage)
            .field("streamStage", &self.streamStage)
            .field("requestedParams", &self.requestedParams)
            .field("appliedParams", &self.appliedParams)
            .field("consumedSrcSize", &self.consumedSrcSize)
            .field("producedCSize", &self.producedCSize)
            .field("dictContentSize", &self.dictContentSize)
            .field("blockSizeMax", &self.blockSizeMax)
            .field("initialized", &self.initialized)
            .finish()
    }
}

/// Rust-only: copies parameters, dictionaries and the state of a
/// single-threaded frame in progress. A multi-threaded frame in progress is
/// not copied (its jobs stay with the original): the clone's streaming calls
/// return `stage_wrong` until its session is reset.
impl Clone for ZSTD_CCtx {
    fn clone(&self) -> Self {
        Self {
            stage: self.stage,
            cParamsChanged: self.cParamsChanged,
            bmi2: self.bmi2,
            requestedParams: self.requestedParams,
            appliedParams: self.appliedParams,
            simpleApiParams: self.simpleApiParams,
            dictID: self.dictID,
            dictContentSize: self.dictContentSize,
            blockSizeMax: self.blockSizeMax,
            pledgedSrcSizePlusOne: self.pledgedSrcSizePlusOne,
            consumedSrcSize: self.consumedSrcSize,
            producedCSize: self.producedCSize,
            xxhState: self.xxhState.clone(),
            customMem: self.customMem,
            #[cfg(feature = "std")]
            threadPoolRef: self.threadPoolRef.clone(),
            #[cfg(feature = "mt")]
            rayonThreadPoolRef: self.rayonThreadPoolRef.clone(),
            staticSize: self.staticSize,
            isFirstBlock: self.isFirstBlock,
            initialized: self.initialized,
            seqStore: self.seqStore.clone(),
            ldmState: self.ldmState.clone(),
            ldmSequences: self.ldmSequences.clone(),
            externalMatchStore: self.externalMatchStore.clone(),
            ms: self.ms.clone(),
            prevEntropy: self.prevEntropy.clone(),
            nextEntropy: self.nextEntropy.clone(),
            prev_rep: self.prev_rep,
            next_rep: self.next_rep,
            entropyScratch: self.entropyScratch.clone(),
            bufferedPolicy: self.bufferedPolicy,
            inBuff: self.inBuff.clone(),
            inBuffSize: self.inBuffSize,
            inToCompress: self.inToCompress,
            inBuffPos: self.inBuffPos,
            inBuffTarget: self.inBuffTarget,
            outBuff: self.outBuff.clone(),
            extSeqBuf: Vec::new(),
            outBuffSize: self.outBuffSize,
            outBuffContentSize: self.outBuffContentSize,
            outBuffFlushedSize: self.outBuffFlushedSize,
            streamStage: self.streamStage,
            frameEnded: self.frameEnded,
            expectedInBuffer: self.expectedInBuffer,
            stableIn_notConsumed: self.stableIn_notConsumed,
            expectedOutBufferSize: self.expectedOutBufferSize,
            localDict: self.localDict.clone(),
            cdict: self.cdict.clone(),
            prefixDict: self.prefixDict.clone(),
            #[cfg(feature = "mt")]
            mtctx: None,
            mtctxSizeHint: self.mtctxSizeHint,
            blockSplitCtx: self.blockSplitCtx.clone(),
            seqCollector: self.seqCollector,
            seqCollectorOut: self.seqCollectorOut.clone(),
            winOwned: self.winOwned.clone(),
            winCDict: self.winCDict.clone(),
            winRetainAddr: self.winRetainAddr,
            traceBlockIndex: self.traceBlockIndex,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        *self = source.clone();
    }
}

impl Default for ZSTD_CCtx {
    fn default() -> Self {
        Self::try_new().expect("could not allocate a compression context")
    }
}

impl ZSTD_CCtx {
    /// Upstream `ZSTD_initCCtx`: zeroed context, then
    /// `ZSTD_CCtx_reset(cctx, ZSTD_reset_parameters)`.
    fn try_new() -> Option<Self> {
        let mut requestedParams = ZSTD_CCtx_params::default();
        let _ = ZSTD_CCtxParams_reset(&mut requestedParams);
        Some(Self {
            stage: ZSTD_compressionStage_e::ZSTDcs_created,
            cParamsChanged: 0,
            // Upstream `ZSTD_initCCtx`: `cctx->bmi2 = ZSTD_cpuSupportsBmi2()`.
            bmi2: crate::common::zstd_internal::ZSTD_cpuSupportsBmi2(),
            requestedParams,
            appliedParams: ZSTD_CCtx_params::default(),
            simpleApiParams: ZSTD_CCtx_params::default(),
            dictID: 0,
            dictContentSize: 0,
            blockSizeMax: 0,
            pledgedSrcSizePlusOne: 0,
            consumedSrcSize: 0,
            producedCSize: 0,
            xxhState: crate::common::xxhash::XXH64_state_t::default(),
            customMem: ZSTD_customMem::default(),
            #[cfg(feature = "std")]
            threadPoolRef: None,
            #[cfg(feature = "mt")]
            rayonThreadPoolRef: None,
            staticSize: 0,
            isFirstBlock: 1,
            initialized: false,
            seqStore: None,
            ldmState: None,
            ldmSequences: crate::compress::zstd_ldm::RawSeqStore_t::default(),
            externalMatchStore: None,
            ms: None,
            prevEntropy: ZSTD_entropyCTables_t::try_new()?,
            nextEntropy: ZSTD_entropyCTables_t::try_new()?,
            prev_rep: [1, 4, 8],
            next_rep: [1, 4, 8],
            entropyScratch: ZSTD_entropyScratch::try_new()?,
            bufferedPolicy: ZSTD_buffered_policy_e::ZSTDb_not_buffered,
            inBuff: Vec::new(),
            inBuffSize: 0,
            inToCompress: 0,
            inBuffPos: 0,
            inBuffTarget: 0,
            outBuff: Vec::new(),
            extSeqBuf: Vec::new(),
            outBuffSize: 0,
            outBuffContentSize: 0,
            outBuffFlushedSize: 0,
            streamStage: ZSTD_cStreamStage::zcss_init,
            frameEnded: 0,
            expectedInBuffer: ZSTD_expectedInBuffer::default(),
            stableIn_notConsumed: 0,
            expectedOutBufferSize: 0,
            localDict: ZSTD_localDict::default(),
            cdict: None,
            prefixDict: ZSTD_prefixDict::default(),
            #[cfg(feature = "mt")]
            mtctx: None,
            mtctxSizeHint: 0,
            blockSplitCtx: None,
            seqCollector: SeqCollector::default(),
            seqCollectorOut: Vec::new(),
            winOwned: [Vec::new(), Vec::new()],
            winCDict: None,
            winRetainAddr: 0,
            traceBlockIndex: 0,
        })
    }
}

// ===================================================================
// Window memory (Rust representation of upstream's window pointers)
// ===================================================================

/// Rust: upstream's `const void* src, size_t srcSize` on the compression
/// path. `buf` is the whole memory `mem` names and the source is
/// `buf[pos..pos + size]`, so the source's place in its memory (what
/// upstream gets from pointer arithmetic against `window.base`) is known.
/// `dictMem` is the memory `window.dictBase` points into; it is resolved
/// by `ZSTD_compressContinue_internal` after `ZSTD_window_update`.
#[derive(Clone, Copy)]
pub(crate) struct ZSTD_src<'a> {
    pub(crate) mem: crate::compress::match_state::ZSTD_winMem,
    pub(crate) buf: &'a [u8],
    pub(crate) pos: usize,
    pub(crate) size: usize,
    pub(crate) dictMem: &'a [u8],
}

impl<'a> ZSTD_src<'a> {
    /// A source in the caller's input buffer `buf` of the current call.
    pub(crate) fn input(buf: &'a [u8], pos: usize, size: usize) -> Self {
        ZSTD_src {
            mem: crate::compress::match_state::ZSTD_winMem::Input(buf.as_ptr() as usize),
            buf,
            pos,
            size,
            dictMem: &[],
        }
    }

    /// A source in memory named by `mem`.
    pub(crate) fn inMem(
        mem: crate::compress::match_state::ZSTD_winMem,
        buf: &'a [u8],
        pos: usize,
        size: usize,
    ) -> Self {
        ZSTD_src {
            mem,
            buf,
            pos,
            size,
            dictMem: &[],
        }
    }

    /// The source bytes (`src[0..srcSize]`).
    #[inline]
    pub(crate) fn bytes(&self) -> &'a [u8] {
        &self.buf[self.pos..self.pos + self.size]
    }

    /// `src + off`, `size` bytes.
    #[inline]
    pub(crate) fn sub(&self, off: usize, size: usize) -> Self {
        ZSTD_src {
            pos: self.pos + off,
            size,
            ..*self
        }
    }
}

/// Rust-only: resolves a window memory tag to the bytes it names.
/// `src` is the memory of the source being compressed; `None` when the
/// memory is not available in this call.
fn ZSTD_winMem_slice<'a>(
    mem: crate::compress::match_state::ZSTD_winMem,
    src: &ZSTD_src<'a>,
    inBuff: &'a [u8],
    owned: &'a [Vec<u8>; 2],
    winCDict: Option<&'a ZSTD_CDict>,
) -> Option<&'a [u8]> {
    use crate::compress::match_state::ZSTD_winMem;
    if mem == src.mem {
        return Some(src.buf);
    }
    match mem {
        ZSTD_winMem::None => Some(&[]),
        ZSTD_winMem::InBuff => Some(inBuff),
        ZSTD_winMem::Owned(k) => owned.get(k as usize).map(|v| v.as_slice()),
        ZSTD_winMem::CDict => winCDict.map(|c| c.matchState.dictContent.as_slice()),
        ZSTD_winMem::Input(_) => None,
    }
}

/// Rust-only: the block as the match finders see it. Upstream's finders
/// read history through `window.base + index` and `window.dictBase +
/// index`; here they get `window` = prefix memory from index `dictLimit` to
/// the block end, and `dictBase` = extDict memory from `lowLimit` to
/// `dictLimit`, with `ms.window.base_offset`/`dictBase_offset` set to those
/// first indexes while the finder runs (`ZSTD_blockView_enter` /
/// `_exit`). Slicing is where bounds are checked: an inconsistent window
/// is an error instead of an out-of-bounds read.
pub(crate) struct ZSTD_blockView<'a> {
    pub(crate) window: &'a [u8],
    pub(crate) dictBase: &'a [u8],
    pub(crate) istart: usize,
    /// `view offset - real offset` for `base` and `dictBase`.
    baseDelta: u32,
    dictDelta: u32,
}

pub(crate) fn ZSTD_blockView_enter<'a>(
    w: &mut crate::compress::match_state::ZSTD_window_t,
    src: &ZSTD_src<'a>,
) -> Result<ZSTD_blockView<'a>, usize> {
    let blockEnd = src.pos + src.size;
    // `base + dictLimit` as a position in `src.buf`. Indexes are `u32` and
    // positions can be past 4 GiB, so go back from `src.pos` by the
    // distance (which fits) instead of subtracting `base_offset`.
    let prefixPos = src
        .pos
        .wrapping_sub(w.base_offset.wrapping_add(src.pos as u32).wrapping_sub(w.dictLimit) as usize);
    if prefixPos > src.pos || blockEnd > src.buf.len() {
        return Err(ERROR(ErrorCode::Generic));
    }
    let dictBase: &'a [u8] = if w.lowLimit < w.dictLimit {
        let lo = w.lowLimit.wrapping_sub(w.dictBase_offset) as usize;
        let hi = w.dictLimit.wrapping_sub(w.dictBase_offset) as usize;
        if lo > hi || hi > src.dictMem.len() {
            return Err(ERROR(ErrorCode::Generic));
        }
        &src.dictMem[lo..hi]
    } else {
        &[]
    };
    let baseDelta = w.dictLimit.wrapping_sub(w.base_offset);
    let dictDelta = w.lowLimit.wrapping_sub(w.dictBase_offset);
    w.base_offset = w.dictLimit;
    w.dictBase_offset = w.lowLimit;
    Ok(ZSTD_blockView {
        window: &src.buf[prefixPos..blockEnd],
        dictBase,
        istart: src.pos - prefixPos,
        baseDelta,
        dictDelta,
    })
}

pub(crate) fn ZSTD_blockView_exit(
    w: &mut crate::compress::match_state::ZSTD_window_t,
    view: &ZSTD_blockView<'_>,
) {
    // `ZSTD_initStats_ultra` (`base -= srcSize`) and overflow correction
    // move the offsets while the view is active: carry the change back.
    w.base_offset = w.base_offset.wrapping_sub(view.baseDelta);
    w.dictBase_offset = w.dictBase_offset.wrapping_sub(view.dictDelta);
}

/// Rust-only: block-compressor dispatch over a block view (upstream calls
/// the function `ZSTD_selectBlockCompressor` returns).
pub(crate) fn ZSTD_blockCompressor_window(
    ms: &mut crate::compress::match_state::ZSTD_MatchState_t,
    seqStore: &mut SeqStore_t,
    rep: &mut [u32; 3],
    window: &[u8],
    dictBase: &[u8],
    src_pos: usize,
    resolvedUseRowMatchFinder: crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
) -> usize {
    use crate::compress::match_state::ZSTD_matchState_dictMode;
    let dictMode = ZSTD_matchState_dictMode(ms);
    let blockCompressor =
        ZSTD_selectBlockCompressor(ms.cParams.strategy, resolvedUseRowMatchFinder, dictMode);
    blockCompressor(ms, seqStore, rep, window, dictBase, src_pos)
}

// ===================================================================
// Block compression
// ===================================================================

/// Port of `ZSTD_buildSeqStore` (`zstd_compress.c:3288`).
pub(crate) fn ZSTD_buildSeqStore(cctx: &mut ZSTD_CCtx, src: &ZSTD_src<'_>) -> usize {
    use crate::compress::seq_store::{
        ZSTD_resetSeqStore, ZSTD_storeLastLiterals, ZSTD_validateSeqStore,
    };
    use crate::compress::zstd_ldm::{
        ZSTD_ParamSwitch_e, ZSTD_ldm_blockCompress, ZSTD_ldm_generateSequences,
        ZSTD_ldm_skipRawSeqStoreBytes, ZSTD_ldm_skipSequences,
    };
    let srcSize = src.size;
    debug_assert!(srcSize <= ZSTD_BLOCKSIZE_MAX);
    if srcSize < MIN_CBLOCK_SIZE + ZSTD_blockHeaderSize + 1 + 1 {
        if let Some(rawSeqStore) = cctx.externalMatchStore.as_mut() {
            if cctx.appliedParams.cParams.strategy
                >= crate::compress::zstd_compress_sequences::ZSTD_btopt
            {
                ZSTD_ldm_skipRawSeqStoreBytes(rawSeqStore, srcSize);
            } else {
                ZSTD_ldm_skipSequences(rawSeqStore, srcSize, cctx.appliedParams.cParams.minMatch);
            }
        }
        return ZSTD_BuildSeqStore_e::ZSTDbss_noCompress as usize;
    }
    let resolvedUseRowMatchFinder = cctx.appliedParams.useRowMatchFinder;
    let Some(ms) = cctx.ms.as_mut() else {
        return ERROR(ErrorCode::Generic);
    };
    ZSTD_assertEqualCParams(cctx.appliedParams.cParams, ms.cParams);
    let Some(seqStore) = cctx.seqStore.as_mut() else {
        return ERROR(ErrorCode::Generic);
    };
    ZSTD_resetSeqStore(seqStore);
    // required for optimal parser to read stats from dictionary
    if !ZSTD_setEntropySeed_if_needed(ms, &cctx.prevEntropy, cctx.appliedParams.cParams.strategy) {
        return ERROR(ErrorCode::MemoryAllocation);
    }
    // tell the optimal parser how we expect to compress literals
    ms.opt.literalCompressionMode = cctx.appliedParams.literalCompressionMode;
    // Upstream asserts `loadedDictEnd == window.dictLimit` with a
    // dictMatchState; non-contiguous `ZSTD_compressContinue` input after
    // `ZSTD_compressBegin_usingCDict` breaks it (the output still matches).

    // limited update after a very long match
    {
        let curr = ms.window.base_offset.wrapping_add(src.pos as u32);
        if curr > ms.nextToUpdate.wrapping_add(384) {
            ms.nextToUpdate =
                curr.wrapping_sub(192u32.min(curr.wrapping_sub(ms.nextToUpdate).wrapping_sub(384)));
        }
    }

    // select and store sequences
    cctx.next_rep = cctx.prev_rep;
    let view = match ZSTD_blockView_enter(&mut ms.window, src) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let lastLLSize = if let Some(rawSeqStore) =
        cctx.externalMatchStore.as_mut().filter(|s| s.pos < s.size)
    {
        debug_assert!(cctx.appliedParams.ldmEnable == ZSTD_ParamSwitch_e::ZSTD_ps_disable);
        if ZSTD_hasExtSeqProd(&cctx.appliedParams) {
            ZSTD_blockView_exit(&mut ms.window, &view);
            return ERROR(ErrorCode::ParameterCombinationUnsupported);
        }
        // Updates ldmSeqStore.pos
        ZSTD_ldm_blockCompress(
            rawSeqStore,
            ms,
            seqStore,
            &mut cctx.next_rep,
            view.window,
            view.dictBase,
            view.istart,
            cctx.appliedParams.useRowMatchFinder,
        )
    } else if cctx.appliedParams.ldmEnable == ZSTD_ParamSwitch_e::ZSTD_ps_enable {
        if ZSTD_hasExtSeqProd(&cctx.appliedParams) {
            ZSTD_blockView_exit(&mut ms.window, &view);
            return ERROR(ErrorCode::ParameterCombinationUnsupported);
        }
        let ldmParams = cctx.appliedParams.ldmParams;
        let Some(ldmState) = cctx.ldmState.as_mut() else {
            ZSTD_blockView_exit(&mut ms.window, &view);
            return ERROR(ErrorCode::Generic);
        };
        let rawSeqStore = &mut cctx.ldmSequences;
        rawSeqStore.size = 0;
        rawSeqStore.pos = 0;
        rawSeqStore.posInSequence = 0;
        // The LDM window references the same memory as the match state's
        // window (upstream updates both with the same `src`), with its own
        // limits.
        let rc = match ZSTD_blockView_enter(&mut ldmState.window, src) {
            Ok(ldmView) => {
                let rc = ZSTD_ldm_generateSequences(
                    ldmState,
                    rawSeqStore,
                    &ldmParams,
                    ldmView.window,
                    ldmView.dictBase,
                    ldmView.istart,
                    ldmView.window.len(),
                );
                ZSTD_blockView_exit(&mut ldmState.window, &ldmView);
                rc
            }
            Err(e) => e,
        };
        if ERR_isError(rc) {
            ZSTD_blockView_exit(&mut ms.window, &view);
            return rc;
        }
        // Updates ldmSeqStore.pos
        ZSTD_ldm_blockCompress(
            rawSeqStore,
            ms,
            seqStore,
            &mut cctx.next_rep,
            view.window,
            view.dictBase,
            view.istart,
            cctx.appliedParams.useRowMatchFinder,
        )
    } else if let Some(sequenceProducer) = cctx.appliedParams.extSeqProdFunc {
        let srcBytes = src.bytes();
        let capacity = ZSTD_sequenceBound(cctx.blockSizeMax.max(srcSize)).max(1);
        // Upstream's `extSeqBuf` lives in the workspace; the Vec is kept in
        // the context between blocks (taken out while in use).
        let mut extSeqBuf = core::mem::take(&mut cctx.extSeqBuf);
        if extSeqBuf.len() < capacity {
            if extSeqBuf.try_reserve_exact(capacity - extSeqBuf.len()).is_err() {
                ZSTD_blockView_exit(&mut ms.window, &view);
                return ERROR(ErrorCode::MemoryAllocation);
            }
            extSeqBuf.resize(capacity, ZSTD_Sequence::default());
        }
        let extSeqs = &mut extSeqBuf[..capacity];
        let windowSize = 1usize << cctx.appliedParams.cParams.windowLog;
        // The streaming caller temporarily owns buffers taken out of the
        // context. Keep an unwinding callback on the ordinary error path.
        let nbExternalSeqs = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            sequenceProducer(
                cctx.appliedParams.extSeqProdState,
                &mut *extSeqs,
                srcBytes,
                &[], // dict and dictSize, currently not supported
                cctx.appliedParams.compressionLevel,
                windowSize,
            )
        }))
        .unwrap_or(ERROR(ErrorCode::SequenceProducerFailed));
        let nbPostProcessedSeqs =
            ZSTD_postProcessSequenceProducerResult(extSeqs, nbExternalSeqs, srcSize);
        // Return early if there is no error, since we don't need to worry
        // about last literals.
        if !ERR_isError(nbPostProcessedSeqs) {
            ZSTD_blockView_exit(&mut ms.window, &view);
            let extSeqs = &extSeqs[..nbPostProcessedSeqs];
            let mut seqPos = ZSTD_SequencePosition::default();
            let seqLenSum = ZSTD_fastSequenceLengthSum(extSeqs);
            let rc = if seqLenSum > srcSize {
                ERROR(ErrorCode::ExternalSequencesInvalid)
            } else {
                ZSTD_transferSequences_wBlockDelim(
                    cctx,
                    &mut seqPos,
                    extSeqs,
                    srcBytes,
                    srcSize,
                    cctx.appliedParams.searchForExternalRepcodes,
                )
            };
            cctx.extSeqBuf = extSeqBuf;
            if ERR_isError(rc) {
                return rc;
            }
            if let Some(ms) = cctx.ms.as_mut() {
                ms.ldmSeqStore = None;
            }
            return ZSTD_BuildSeqStore_e::ZSTDbss_compress as usize;
        }
        cctx.extSeqBuf = extSeqBuf;
        // Propagate the error if fallback is disabled
        if cctx.appliedParams.enableMatchFinderFallback == 0 {
            ZSTD_blockView_exit(&mut ms.window, &view);
            return nbPostProcessedSeqs;
        }
        // Fallback to software matchfinder
        ms.ldmSeqStore = None;
        ZSTD_blockCompressor_window(
            ms,
            seqStore,
            &mut cctx.next_rep,
            view.window,
            view.dictBase,
            view.istart,
            resolvedUseRowMatchFinder,
        )
    } else {
        // not long range mode and no external matchfinder
        ms.ldmSeqStore = None;
        ZSTD_blockCompressor_window(
            ms,
            seqStore,
            &mut cctx.next_rep,
            view.window,
            view.dictBase,
            view.istart,
            resolvedUseRowMatchFinder,
        )
    };
    ZSTD_blockView_exit(&mut ms.window, &view);
    if ERR_isError(lastLLSize) {
        return lastLLSize;
    }
    if lastLLSize > srcSize {
        return ERROR(ErrorCode::Generic);
    }
    let srcBytes = src.bytes();
    let Some(seqStore) = cctx.seqStore.as_mut() else {
        return ERROR(ErrorCode::Generic);
    };
    ZSTD_storeLastLiterals(seqStore, &srcBytes[srcSize - lastLLSize..]);
    ZSTD_validateSeqStore(seqStore, cctx.appliedParams.cParams.minMatch);
    ZSTD_BuildSeqStore_e::ZSTDbss_compress as usize
}

/// Port of `ZSTD_compressBlock_splitBlock` (`zstd_compress.c:4380`).
pub(crate) fn ZSTD_compressBlock_splitBlock(
    zc: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: &ZSTD_src<'_>,
    lastBlock: u32,
) -> usize {
    debug_assert!(
        zc.appliedParams.postBlockSplitter
            == crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_enable
    );
    let nbSeq;
    {
        let bss = ZSTD_buildSeqStore(zc, src);
        if ERR_isError(bss) {
            return bss;
        }
        if bss == ZSTD_BuildSeqStore_e::ZSTDbss_noCompress as usize {
            if zc.prevEntropy.fse.offcode_repeatMode == FSE_repeat::FSE_repeat_valid {
                zc.prevEntropy.fse.offcode_repeatMode = FSE_repeat::FSE_repeat_check;
            }
            if zc.seqCollector.collectSequences != 0 {
                return ERROR(ErrorCode::SequenceProducerFailed);
            }
            return ZSTD_noCompressBlock(dst, src.bytes(), lastBlock);
        }
        nbSeq = match zc.seqStore.as_ref() {
            Some(seqStore) => seqStore.sequences.len() as u32,
            None => return ERROR(ErrorCode::Generic),
        };
    }
    ZSTD_compressBlock_splitBlock_internal(zc, dst, src.bytes(), lastBlock, nbSeq)
}

/// Port of `ZSTD_compressBlock_internal` (`zstd_compress.c:4402`).
pub(crate) fn ZSTD_compressBlock_internal(
    zc: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: &ZSTD_src<'_>,
    frame: u32,
) -> usize {
    use crate::compress::zstd_compress_sequences::FSE_repeat;
    // An estimated upper bound for the length of an rle block.
    const rleMaxLength: usize = 25;
    let srcBytes = src.bytes();
    let mut cSize;

    'out: {
        {
            let bss = ZSTD_buildSeqStore(zc, src);
            if ERR_isError(bss) {
                return bss;
            }
            if bss == ZSTD_BuildSeqStore_e::ZSTDbss_noCompress as usize {
                if zc.seqCollector.collectSequences != 0 {
                    return ERROR(ErrorCode::SequenceProducerFailed);
                }
                cSize = 0;
                break 'out;
            }
        }

        if ZSTD_traceSeqBlock() == Some(zc.traceBlockIndex) {
            if let (Some(ms), Some(ss)) = (zc.ms.as_ref(), zc.seqStore.as_ref()) {
                eprintln!(
                    "win lowLimit={} dictLimit={} nextSrc={} nextToUpdate={}",
                    ms.window.lowLimit, ms.window.dictLimit, ms.window.nextSrc, ms.nextToUpdate
                );
                ZSTD_traceSequences(zc, ss);
            }
        }
        if zc.seqCollector.collectSequences != 0 {
            let rc = ZSTD_copyBlockSequences_cctx(zc);
            if ERR_isError(rc) {
                return rc;
            }
            ZSTD_blockState_confirmRepcodesAndEntropyTables(zc);
            return 0;
        }

        // encode sequences and literals
        let disableLiteralCompression = ZSTD_literalsCompressionIsDisabled(
            zc.appliedParams.literalCompressionMode,
            zc.appliedParams.cParams.strategy,
            zc.appliedParams.cParams.targetLength,
        ) as i32;
        let bmi2 = ZSTD_CCtx_get_bmi2(zc);
        cSize = {
            let Some(seqStore) = zc.seqStore.as_mut() else {
                return ERROR(ErrorCode::Generic);
            };
            ZSTD_entropyCompressSeqStore_wksp(
                dst,
                seqStore,
                &zc.prevEntropy,
                &mut zc.nextEntropy,
                zc.appliedParams.cParams.strategy,
                disableLiteralCompression,
                src.size,
                bmi2,
                &mut zc.entropyScratch,
            )
        };

        if frame != 0
            && zc.isFirstBlock == 0
            && cSize < rleMaxLength
            && ZSTD_isRLE(srcBytes) != 0
        {
            cSize = 1;
            if dst.is_empty() {
                return ERROR(ErrorCode::DstSizeTooSmall);
            }
            dst[0] = srcBytes[0];
        }
    }

    // out:
    if !ERR_isError(cSize) && cSize > 1 {
        ZSTD_blockState_confirmRepcodesAndEntropyTables(zc);
    }
    // We check that dictionaries have offset codes available for the
    // first block. After the first block, the offcode table might not
    // have large enough codes to represent the offsets in the data.
    if zc.prevEntropy.fse.offcode_repeatMode == FSE_repeat::FSE_repeat_valid {
        zc.prevEntropy.fse.offcode_repeatMode = FSE_repeat::FSE_repeat_check;
    }
    cSize
}

/// Port of `ZSTD_compressBlock_targetCBlockSize_body` (`zstd_compress.c:4471`).
fn ZSTD_compressBlock_targetCBlockSize_body(
    zc: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: &[u8],
    bss: usize,
    lastBlock: u32,
) -> usize {
    if bss == ZSTD_BuildSeqStore_e::ZSTDbss_compress as usize {
        if zc.isFirstBlock == 0
            && zc.seqStore.as_ref().is_some_and(ZSTD_maybeRLE)
            && ZSTD_isRLE(src) != 0
        {
            return ZSTD_rleCompressBlock(dst, src[0], src.len(), lastBlock);
        }
        // Attempt superblock compression.
        {
            let cSize =
                crate::compress::zstd_compress_superblock::ZSTD_compressSuperBlock(
                    zc, dst, src, lastBlock,
                );
            if cSize != ERROR(ErrorCode::DstSizeTooSmall) {
                let maxCSize = src.len()
                    - ZSTD_minGain(src.len(), zc.appliedParams.cParams.strategy);
                if ERR_isError(cSize) {
                    return cSize;
                }
                if cSize != 0 && cSize < maxCSize + ZSTD_blockHeaderSize {
                    ZSTD_blockState_confirmRepcodesAndEntropyTables(zc);
                    return cSize;
                }
            }
        }
    }
    // Superblock compression failed, attempt to emit a single no compress
    // block. The decoder will be able to stream this block since it is
    // uncompressed.
    ZSTD_noCompressBlock(dst, src, lastBlock)
}

/// Port of `ZSTD_compressBlock_targetCBlockSize` (`zstd_compress.c:4530`).
fn ZSTD_compressBlock_targetCBlockSize(
    zc: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: &ZSTD_src<'_>,
    lastBlock: u32,
) -> usize {
    use crate::compress::zstd_compress_sequences::FSE_repeat;
    let bss = ZSTD_buildSeqStore(zc, src);
    if ERR_isError(bss) {
        return bss;
    }
    let cSize = ZSTD_compressBlock_targetCBlockSize_body(zc, dst, src.bytes(), bss, lastBlock);
    if ERR_isError(cSize) {
        return cSize;
    }
    if zc.prevEntropy.fse.offcode_repeatMode == FSE_repeat::FSE_repeat_valid {
        zc.prevEntropy.fse.offcode_repeatMode = FSE_repeat::FSE_repeat_check;
    }
    cSize
}

/// Port of `ZSTD_overflowCorrectIfNeeded` (`zstd_compress.c:4552`) for the
/// CCtx: `ip_idx`/`iend_idx` are upstream's `ip - base` / `iend - base`.
fn ZSTD_cctx_overflowCorrectIfNeeded(cctx: &mut ZSTD_CCtx, ip_idx: u32, iend_idx: u32) {
    let params = &cctx.appliedParams;
    if let Some(ms) = cctx.ms.as_mut() {
        crate::compress::match_state::ZSTD_overflowCorrectIfNeeded(
            ms,
            params.useRowMatchFinder,
            ms.dedicatedDictSearch,
            params.cParams.windowLog,
            params.cParams.chainLog,
            params.cParams.strategy,
            ip_idx,
            iend_idx,
        );
    }
}

/// Port of `ZSTD_compress_frameChunk` (`zstd_compress.c:4615`).
/// Compresses a chunk of data into one or multiple blocks. All blocks are
/// terminated, all input is consumed. The frame header has already been
/// written.
pub(crate) fn ZSTD_compress_frameChunk(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: &ZSTD_src<'_>,
    lastFrameChunk: u32,
) -> usize {
    use crate::common::xxhash::XXH64_update;
    use crate::compress::match_state::{
        ZSTD_matchState_checkDictValidity, ZSTD_matchState_enforceMaxDist,
    };
    let blockSizeMax = cctx.blockSizeMax;
    let mut remaining = src.size;
    let mut ip = 0usize;
    let mut op = 0usize;
    let maxDist: u32 = 1u32 << cctx.appliedParams.cParams.windowLog;
    let mut savings = cctx.consumedSrcSize as i64 - cctx.producedCSize as i64;

    if cctx.appliedParams.fParams.checksumFlag != 0 && src.size != 0 {
        XXH64_update(&mut cctx.xxhState, src.bytes());
    }

    while remaining != 0 {
        let blockSize = ZSTD_optimalBlockSize(
            &src.bytes()[ip..],
            blockSizeMax,
            cctx.appliedParams.preBlockSplitter_level,
            cctx.appliedParams.cParams.strategy,
            savings,
        );
        let lastBlock = lastFrameChunk & ((blockSize == remaining) as u32);
        debug_assert!(blockSize <= remaining);

        if dst.len() - op < ZSTD_blockHeaderSize + MIN_CBLOCK_SIZE + 1 {
            return ERROR(ErrorCode::DstSizeTooSmall);
        }

        let block = src.sub(ip, blockSize);
        {
            let Some(base) = cctx.ms.as_ref().map(|ms| ms.window.base_offset) else {
                return ERROR(ErrorCode::Generic);
            };
            let ip_idx = base.wrapping_add(block.pos as u32);
            ZSTD_cctx_overflowCorrectIfNeeded(cctx, ip_idx, ip_idx.wrapping_add(blockSize as u32));
        }
        {
            let ms = cctx.ms.as_mut().unwrap();
            let ip_idx = ms.window.base_offset.wrapping_add(block.pos as u32);
            ZSTD_matchState_checkDictValidity(ms, ip_idx.wrapping_add(blockSize as u32), maxDist);
            ZSTD_matchState_enforceMaxDist(ms, ip_idx, maxDist);
            // Ensure hash/chain table insertion resumes no sooner than lowlimit
            if ms.nextToUpdate < ms.window.lowLimit {
                ms.nextToUpdate = ms.window.lowLimit;
            }
        }

        let mut trace_c_body_size = None;
        let cSize = if ZSTD_useTargetCBlockSize(&cctx.appliedParams) {
            let cSize =
                ZSTD_compressBlock_targetCBlockSize(cctx, &mut dst[op..], &block, lastBlock);
            if ERR_isError(cSize) {
                return cSize;
            }
            debug_assert!(cSize > 0);
            debug_assert!(cSize <= blockSize + ZSTD_blockHeaderSize);
            cSize
        } else if ZSTD_blockSplitterEnabled(&cctx.appliedParams) {
            let cSize = ZSTD_compressBlock_splitBlock(cctx, &mut dst[op..], &block, lastBlock);
            if ERR_isError(cSize) {
                return cSize;
            }
            debug_assert!(cSize > 0 || cctx.seqCollector.collectSequences == 1);
            cSize
        } else {
            let cSize = ZSTD_compressBlock_internal(
                cctx,
                &mut dst[op + ZSTD_blockHeaderSize..],
                &block,
                1, // frame
            );
            trace_c_body_size = Some(cSize);
            if ERR_isError(cSize) {
                return cSize;
            }
            if cSize == 0 {
                // block is not compressible
                let cSize = ZSTD_noCompressBlock(&mut dst[op..], block.bytes(), lastBlock);
                if ERR_isError(cSize) {
                    return cSize;
                }
                cSize
            } else {
                use crate::decompress::zstd_decompress_block::blockType_e;
                let cBlockHeader = if cSize == 1 {
                    lastBlock
                        .wrapping_add((blockType_e::bt_rle as u32) << 1)
                        .wrapping_add((blockSize as u32) << 3)
                } else {
                    lastBlock
                        .wrapping_add((blockType_e::bt_compressed as u32) << 1)
                        .wrapping_add((cSize as u32) << 3)
                };
                MEM_writeLE24(&mut dst[op..], cBlockHeader);
                cSize + ZSTD_blockHeaderSize
            }
        };
        ZSTD_traceBlock(
            cctx,
            cctx.consumedSrcSize as usize + ip,
            blockSize,
            usize::MAX,
            trace_c_body_size,
            Some(cSize),
        );
        cctx.traceBlockIndex += 1;

        savings += blockSize as i64 - cSize as i64;
        ip += blockSize;
        debug_assert!(remaining >= blockSize);
        remaining -= blockSize;
        op += cSize;
        cctx.isFirstBlock = 0;
    }

    if lastFrameChunk != 0 && op > 0 {
        cctx.stage = ZSTD_compressionStage_e::ZSTDcs_ending;
    }
    op
}

/// Port of `ZSTD_compressContinue_internal` (`zstd_compress.c:4816`).
///
/// Rust: after `ZSTD_window_update` the memory `window.dictBase` points
/// into is resolved here (`ZSTD_winMem_slice`) and passed down with the
/// source.
pub(crate) fn ZSTD_compressContinue_internal(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: ZSTD_src<'_>,
    frame: u32,
    lastFrameChunk: u32,
) -> usize {
    use crate::compress::match_state::ZSTD_window_update;
    let mut fhSize = 0usize;

    if cctx.stage == ZSTD_compressionStage_e::ZSTDcs_created {
        return ERROR(ErrorCode::StageWrong);
    }

    let dst = if frame != 0 && cctx.stage == ZSTD_compressionStage_e::ZSTDcs_init {
        fhSize = ZSTD_writeFrameHeader_params(
            dst,
            &cctx.appliedParams,
            cctx.pledgedSrcSizePlusOne.wrapping_sub(1),
            cctx.dictID,
        );
        if ERR_isError(fhSize) {
            return fhSize;
        }
        debug_assert!(fhSize <= dst.len());
        cctx.stage = ZSTD_compressionStage_e::ZSTDcs_ongoing;
        &mut dst[fhSize..]
    } else {
        dst
    };

    if src.size == 0 {
        return fhSize; // do not generate an empty block if no input
    }

    {
        let Some(ms) = cctx.ms.as_mut() else {
            return ERROR(ErrorCode::StageWrong);
        };
        if !ZSTD_window_update(&mut ms.window, src.mem, src.pos, src.size, ms.forceNonContiguous)
        {
            ms.forceNonContiguous = false;
            ms.nextToUpdate = ms.window.dictLimit;
        }
        // Rust-only (divergence, see docs/PARITY_STATUS.md): the block API
        // never runs `ZSTD_matchState_checkDictValidity`, so after a
        // non-contiguous block an attached CDict stayed in use although
        // the previous segment now sits between it and the prefix (when
        // that segment is too small to be kept as extDict). The
        // dictMatchState matchers assume the dictionary directly precedes
        // the prefix, so every dictionary match got a wrong offset:
        // upstream emits corrupt output there. The dictionary is dropped
        // instead, as frame compression does (`loadedDictEnd` is kept: it
        // also selects the window low).
        if frame == 0 && ms.dictMatchState.is_some() && ms.loadedDictEnd != ms.window.dictLimit {
            ms.dictMatchState = None;
        }
    }
    if cctx.appliedParams.ldmEnable == crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_enable
    {
        if let Some(ldmState) = cctx.ldmState.as_mut() {
            ZSTD_window_update(&mut ldmState.window, src.mem, src.pos, src.size, false);
        }
    }

    if frame == 0 {
        // overflow check and correction for block mode
        let base = cctx.ms.as_ref().map_or(0, |ms| ms.window.base_offset);
        let ip_idx = base.wrapping_add(src.pos as u32);
        ZSTD_cctx_overflowCorrectIfNeeded(cctx, ip_idx, ip_idx.wrapping_add(src.size as u32));
    }

    // Rust: resolve `window.dictBase`.
    let owned = core::mem::take(&mut cctx.winOwned);
    let inBuff = core::mem::take(&mut cctx.inBuff);
    let winCDict = cctx.winCDict.clone();
    let cSize = {
        let dictBase_mem = cctx.ms.as_ref().map_or(
            crate::compress::match_state::ZSTD_winMem::None,
            |ms| ms.window.dictBase_mem,
        );
        let mut src = src;
        src.dictMem =
            ZSTD_winMem_slice(dictBase_mem, &src, &inBuff, &owned, winCDict.as_ref()).unwrap_or(&[]);
        if frame != 0 {
            ZSTD_compress_frameChunk(cctx, dst, &src, lastFrameChunk)
        } else {
            ZSTD_compressBlock_internal(cctx, dst, &src, 0)
        }
    };
    cctx.winOwned = owned;
    if !inBuff.is_empty() || cctx.inBuff.is_empty() {
        cctx.inBuff = inBuff;
    }
    if ERR_isError(cSize) {
        return cSize;
    }
    cctx.consumedSrcSize += src.size as u64;
    cctx.producedCSize += (cSize + fhSize) as u64;
    debug_assert!(
        !(cctx.appliedParams.fParams.contentSizeFlag != 0 && cctx.pledgedSrcSizePlusOne == 0)
    );
    if cctx.pledgedSrcSizePlusOne != 0 && cctx.consumedSrcSize + 1 > cctx.pledgedSrcSizePlusOne {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    cSize + fhSize
}

/// Port of `ZSTD_compressContinue_public` (`zstd_compress.c:4885`).
pub(crate) fn ZSTD_compressContinue_public(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: ZSTD_src<'_>,
) -> usize {
    ZSTD_compressContinue_internal(cctx, dst, src, 1, 0)
}

/// Rust-only part of the public block-level API: upstream keeps
/// referencing the caller's `src` after `ZSTD_compressContinue` returns
/// (as prefix if the next input is adjacent in memory, else as extDict).
/// A safe Rust signature can't keep that borrow, so the input is copied
/// into a context-owned buffer that stands for the caller's memory:
/// appended when `src` starts where the previous input ended (upstream's
/// contiguous case), otherwise into the other buffer, which becomes the
/// new segment. Returns the buffer slot and the position of the copy.
fn ZSTD_retainInput(cctx: &mut ZSTD_CCtx, src: &[u8]) -> Result<(u8, usize), usize> {
    use crate::compress::match_state::ZSTD_winMem;
    let addr = src.as_ptr() as usize;
    if src.is_empty() {
        // Empty input does not move upstream's window: keep the current
        // segment (and the other buffer, which may hold the extDict).
        if let Some(ZSTD_winMem::Owned(k)) = cctx.ms.as_ref().map(|ms| ms.window.base_mem) {
            return Ok((k, cctx.winOwned[k as usize].len()));
        }
    }
    let base_mem = cctx
        .ms
        .as_ref()
        .map_or(ZSTD_winMem::None, |ms| ms.window.base_mem);
    let adjacent = cctx.winRetainAddr != 0 && addr == cctx.winRetainAddr && !src.is_empty();
    let slot = match base_mem {
        ZSTD_winMem::Owned(k) if adjacent => k,
        ZSTD_winMem::Owned(k) => 1 - k,
        _ => 0,
    };
    if !(adjacent && matches!(base_mem, ZSTD_winMem::Owned(k) if k == slot)) {
        let buf = &mut cctx.winOwned[slot as usize];
        if !ZSTD_reserve_buffer(buf, src.len()) {
            return Err(ERROR(ErrorCode::MemoryAllocation));
        }
        buf.clear();
    } else if let Some(ms) = cctx.ms.as_mut() {
        // The window never reads its base memory below `dictLimit` (that
        // part is the extDict, held elsewhere), so the copy can drop it
        // once it is large: keeps memory bounded for long runs of adjacent
        // input. Indexes are unchanged; `base_offset` moves with the data.
        let buf = &mut cctx.winOwned[slot as usize];
        let mut keep_from = ms.window.dictLimit.wrapping_sub(ms.window.base_offset) as usize;
        if let Some(ldm) = cctx.ldmState.as_ref() {
            if ldm.window.base_mem == ms.window.base_mem {
                keep_from = keep_from
                    .min(ldm.window.dictLimit.wrapping_sub(ldm.window.base_offset) as usize);
            }
        }
        let compact = ms.window.dictBase_mem != ms.window.base_mem
            && keep_from <= buf.len()
            && keep_from >= (1 << 20)
            && keep_from >= buf.len() / 2;
        let retained = if compact { buf.len() - keep_from } else { buf.len() };
        let additional = retained.saturating_add(src.len()).saturating_sub(buf.len());
        if buf.try_reserve(additional).is_err() {
            return Err(ERROR(ErrorCode::MemoryAllocation));
        }
        if compact {
            buf.drain(..keep_from);
            ms.window.base_offset = ms.window.base_offset.wrapping_add(keep_from as u32);
            if let Some(ldm) = cctx.ldmState.as_mut() {
                if ldm.window.base_mem == ms.window.base_mem {
                    ldm.window.base_offset = ldm.window.base_offset.wrapping_add(keep_from as u32);
                }
            }
        }
    }
    let pos = cctx.winOwned[slot as usize].len();
    cctx.winOwned[slot as usize].extend_from_slice(src);
    cctx.winRetainAddr = addr.wrapping_add(src.len());
    Ok((slot, pos))
}

/// Port of `ZSTD_compressContinue` (`zstd_compress.c:4893`). Rust: the
/// input is retained in the context (see `ZSTD_retainInput`).
pub fn ZSTD_compressContinue(cctx: &mut ZSTD_CCtx, dst: &mut [u8], src: &[u8]) -> usize {
    use crate::compress::match_state::ZSTD_winMem;
    if cctx.stage == ZSTD_compressionStage_e::ZSTDcs_created {
        return ERROR(ErrorCode::StageWrong);
    }
    if cctx.stage == ZSTD_compressionStage_e::ZSTDcs_init && dst.len() < ZSTD_FRAMEHEADERSIZE_MAX {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    let (slot, pos) = match ZSTD_retainInput(cctx, src) {
        Ok(retained) => retained,
        Err(error) => return error,
    };
    let owned = core::mem::take(&mut cctx.winOwned[slot as usize]);
    let rc = ZSTD_compressContinue_public(
        cctx,
        dst,
        ZSTD_src::inMem(ZSTD_winMem::Owned(slot), &owned, pos, src.len()),
    );
    cctx.winOwned[slot as usize] = owned;
    rc
}

/// Port of `ZSTD_getBlockSize_deprecated` (`zstd_compress.c:4901`).
pub(crate) fn ZSTD_getBlockSize_deprecated(cctx: &ZSTD_CCtx) -> usize {
    let cParams = cctx.appliedParams.cParams;
    cctx.appliedParams.maxBlockSize.min(1usize << cParams.windowLog)
}

/// Port of `ZSTD_getBlockSize` (`zstd_compress.c:4909`).
pub fn ZSTD_getBlockSize(cctx: &ZSTD_CCtx) -> usize {
    ZSTD_getBlockSize_deprecated(cctx)
}

/// Port of `ZSTD_compressBlock_deprecated` (`zstd_compress.c:4915`).
/// Rust: the input is retained in the context (see `ZSTD_retainInput`).
pub(crate) fn ZSTD_compressBlock_deprecated(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: &[u8],
) -> usize {
    use crate::compress::match_state::ZSTD_winMem;
    {
        let blockSizeMax = ZSTD_getBlockSize_deprecated(cctx);
        if src.len() > blockSizeMax {
            return ERROR(ErrorCode::SrcSizeWrong);
        }
    }
    // Rust-only: the sequence store is sized for `cctx.blockSizeMax`, which
    // a small pledged size shrinks below the limit checked above (upstream
    // would overflow its literal buffer).
    if cctx.stage != ZSTD_compressionStage_e::ZSTDcs_created && src.len() > cctx.blockSizeMax {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    if cctx.stage == ZSTD_compressionStage_e::ZSTDcs_created {
        return ERROR(ErrorCode::StageWrong);
    }
    let (slot, pos) = match ZSTD_retainInput(cctx, src) {
        Ok(retained) => retained,
        Err(error) => return error,
    };
    let owned = core::mem::take(&mut cctx.winOwned[slot as usize]);
    let rc = ZSTD_compressContinue_internal(
        cctx,
        dst,
        ZSTD_src::inMem(ZSTD_winMem::Owned(slot), &owned, pos, src.len()),
        0,
        0,
    );
    cctx.winOwned[slot as usize] = owned;
    rc
}

/// Port of `ZSTD_compressBlock` (`zstd_compress.c:4925`).
pub fn ZSTD_compressBlock(cctx: &mut ZSTD_CCtx, dst: &mut [u8], src: &[u8]) -> usize {
    ZSTD_compressBlock_deprecated(cctx, dst, src)
}

// ===================================================================
// Dictionaries attached to the context
// ===================================================================

/// Port of `ZSTD_clearAllDicts` (`zstd_compress.c:162`).
pub(crate) fn ZSTD_clearAllDicts(cctx: &mut ZSTD_CCtx) {
    cctx.localDict = ZSTD_localDict::default();
    cctx.prefixDict = ZSTD_prefixDict::default();
    cctx.cdict = None;
}

/// Port of `ZSTD_initLocalDict` (`zstd_compress.c:1268`).
pub(crate) fn ZSTD_initLocalDict(cctx: &mut ZSTD_CCtx) -> usize {
    use crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e;
    if cctx.localDict.dictBuffer.is_empty() {
        // No local dictionary.
        debug_assert!(cctx.localDict.cdict.is_none());
        return 0;
    }
    if cctx.localDict.cdict.is_some() {
        // Local dictionary already initialized.
        return 0;
    }
    debug_assert!(cctx.cdict.is_none());
    debug_assert!(cctx.prefixDict.dict.is_empty());
    let mut cdictPtr = None;
    let rc = ZSTD_createCDict_advanced2_internal(
        &mut cdictPtr,
        &cctx.localDict.dictBuffer,
        ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef,
        cctx.localDict.dictContentType,
        &cctx.requestedParams,
    );
    if ERR_isError(rc) {
        return rc;
    }
    let cdict = *cdictPtr.unwrap();
    cctx.localDict.cdict = Some(cdict.clone());
    cctx.cdict = Some(cdict);
    0
}

/// Port of `ZSTD_CCtx_loadDictionary_advanced` (`zstd_compress.c:1298`).
/// Rust: the dictionary is always copied (a by-reference load would have to
/// outlive the borrow).
pub fn ZSTD_CCtx_loadDictionary_advanced(
    cctx: &mut ZSTD_CCtx,
    dict: &[u8],
    dictLoadMethod: crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e,
    dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
) -> usize {
    if cctx.streamStage != ZSTD_cStreamStage::zcss_init {
        return ERROR(ErrorCode::StageWrong);
    }
    ZSTD_clearAllDicts(cctx); // erase any previously set dictionary
    if dict.is_empty() {
        return 0; // no dictionary
    }
    if dictLoadMethod == crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy
        && cctx.staticSize != 0
    {
        // static CCtx can't allocate for an internal copy of dictionary
        return ERROR(ErrorCode::MemoryAllocation);
    }
    if !ZSTD_reserve_buffer(&mut cctx.localDict.dictBuffer, dict.len()) {
        return ERROR(ErrorCode::MemoryAllocation);
    }
    cctx.localDict.dictBuffer.extend_from_slice(dict);
    cctx.localDict.dictContentType = dictContentType;
    0
}

/// Port of `ZSTD_CCtx_loadDictionary_byReference` (`zstd_compress.c:1326`).
pub fn ZSTD_CCtx_loadDictionary_byReference(cctx: &mut ZSTD_CCtx, dict: &[u8]) -> usize {
    ZSTD_CCtx_loadDictionary_advanced(
        cctx,
        dict,
        crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef,
        crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_auto,
    )
}

/// Port of `ZSTD_CCtx_loadDictionary` (`zstd_compress.c:1333`).
pub fn ZSTD_CCtx_loadDictionary(cctx: &mut ZSTD_CCtx, dict: &[u8]) -> usize {
    ZSTD_CCtx_loadDictionary_advanced(
        cctx,
        dict,
        crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
        crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_auto,
    )
}

/// Port of `ZSTD_CCtx_refCDict` (`zstd_compress.c:1340`). The context
/// shares the CDict (no copy).
pub fn ZSTD_CCtx_refCDict(cctx: &mut ZSTD_CCtx, cdict: &ZSTD_CDict) -> usize {
    ZSTD_CCtx_refCDict_internal(cctx, Some(cdict))
}

/// Rust: `ZSTD_CCtx_refCDict` with upstream's NULL (`None`), which only
/// clears the dictionaries.
pub(crate) fn ZSTD_CCtx_refCDict_internal(
    cctx: &mut ZSTD_CCtx,
    cdict: Option<&ZSTD_CDict>,
) -> usize {
    if cctx.streamStage != ZSTD_cStreamStage::zcss_init {
        return ERROR(ErrorCode::StageWrong);
    }
    // Free the existing local cdict (if any) to save memory.
    ZSTD_clearAllDicts(cctx);
    cctx.cdict = cdict.cloned();
    0
}

/// Port of `ZSTD_CCtx_refPrefix` (`zstd_compress.c:1357`). Rust: the prefix
/// is copied (upstream references it until the next frame starts).
pub fn ZSTD_CCtx_refPrefix(cctx: &mut ZSTD_CCtx, prefix: &[u8]) -> usize {
    ZSTD_CCtx_refPrefix_advanced(
        cctx,
        prefix,
        crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_rawContent,
    )
}

/// Port of `ZSTD_CCtx_refPrefix_advanced` (`zstd_compress.c:1363`).
pub fn ZSTD_CCtx_refPrefix_advanced(
    cctx: &mut ZSTD_CCtx,
    prefix: &[u8],
    dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
) -> usize {
    if cctx.streamStage != ZSTD_cStreamStage::zcss_init {
        return ERROR(ErrorCode::StageWrong);
    }
    ZSTD_clearAllDicts(cctx);
    if !prefix.is_empty() {
        // Rust: the prefix is copied (upstream references it). With no
        // frame in progress, the window's memory is not read again before
        // the next frame resets the window, so the previous frame's copy
        // (moved into `winOwned[0]` by `ZSTD_compressBegin_movedDict`)
        // takes the new one instead of a fresh allocation per frame.
        let mut buffer = core::mem::take(&mut cctx.prefixDict.dict);
        if cctx.stage == ZSTD_compressionStage_e::ZSTDcs_created
            && cctx.winOwned[0].capacity() > buffer.capacity()
        {
            buffer = core::mem::take(&mut cctx.winOwned[0]);
        }
        buffer.clear();
        if !ZSTD_reserve_buffer(&mut buffer, prefix.len()) {
            return ERROR(ErrorCode::MemoryAllocation);
        }
        buffer.extend_from_slice(prefix);
        cctx.prefixDict.dict = buffer;
        cctx.prefixDict.dictContentType = dictContentType;
    }
    0
}

/// Port of `ZSTD_CCtx_reset` (`zstd_compress.c:1378`).
pub fn ZSTD_CCtx_reset(cctx: &mut ZSTD_CCtx, reset: ZSTD_ResetDirective) -> usize {
    if reset == ZSTD_ResetDirective::ZSTD_reset_session_only
        || reset == ZSTD_ResetDirective::ZSTD_reset_session_and_parameters
    {
        #[cfg(feature = "mt")]
        {
            // jobs of an abandoned frame may still reference the dictionary
            if let Some(mtctx) = cctx.mtctx.as_mut() {
                crate::compress::zstdmt_compress::ZSTDMT_waitForPendingJobs(mtctx);
            }
        }
        cctx.streamStage = ZSTD_cStreamStage::zcss_init;
        cctx.pledgedSrcSizePlusOne = 0;
        cctx.stableIn_notConsumed = 0; // input pending in the abandoned frame
        ZSTD_releaseStaticBuffers(cctx);
    }
    if reset == ZSTD_ResetDirective::ZSTD_reset_parameters
        || reset == ZSTD_ResetDirective::ZSTD_reset_session_and_parameters
    {
        if cctx.streamStage != ZSTD_cStreamStage::zcss_init {
            return ERROR(ErrorCode::StageWrong);
        }
        ZSTD_clearAllDicts(cctx);
        return ZSTD_CCtxParams_reset(&mut cctx.requestedParams);
    }
    0
}

// ===================================================================
// Context reset
// ===================================================================

/// Port of `ZSTD_resetCCtx_internal` (`zstd_compress.c:2124`).
pub fn ZSTD_resetCCtx_internal(
    zc: &mut ZSTD_CCtx,
    params: &ZSTD_CCtx_params,
    pledgedSrcSize: u64,
    loadedDictSize: usize,
    crp: ZSTD_compResetPolicy_e,
    zbuff: ZSTD_buffered_policy_e,
) -> usize {
    use crate::compress::match_state::{ZSTD_dictTooBig, ZSTD_indexTooCloseToMax};
    use crate::compress::zstd_ldm::ZSTD_ParamSwitch_e;
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;

    debug_assert!(!ERR_isError(ZSTD_checkCParams(params.cParams)));
    if pledgedSrcSize == crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_ERROR {
        // pledgedSrcSize of 2^64-2 is not allowed
        return ERROR(ErrorCode::ParameterOutOfBound);
    }
    zc.isFirstBlock = 1;
    zc.traceBlockIndex = 0;
    // Rust: a reset abandons any stream in progress (its buffers are
    // reallocated below); stream initialization sets `zcss_load` after
    // this. Upstream leaves the stage, and a later `ZSTD_compressStream2`
    // resumes with stale positions into the new buffers.
    zc.streamStage = ZSTD_cStreamStage::zcss_init;

    // Set applied params early so we can modify them for LDM.
    zc.appliedParams = *params;
    // Upstream asserts these are resolved; Rust resolves them here so
    // callers passing unresolved params get the defaults instead of a
    // zero block size (no-ops for resolved params).
    {
        use crate::compress::match_state::{
            ZSTD_resolveBlockSplitterMode, ZSTD_resolveEnableLdm, ZSTD_resolveMaxBlockSize,
            ZSTD_resolveRowMatchFinderMode,
        };
        let p = &mut zc.appliedParams;
        p.useRowMatchFinder = ZSTD_resolveRowMatchFinderMode(p.useRowMatchFinder, &p.cParams);
        p.postBlockSplitter = ZSTD_resolveBlockSplitterMode(p.postBlockSplitter, &p.cParams);
        p.ldmEnable = ZSTD_resolveEnableLdm(p.ldmEnable, &p.cParams);
        p.ldmParams.enableLdm = p.ldmEnable;
        p.maxBlockSize = ZSTD_resolveMaxBlockSize(p.maxBlockSize);
        // Rust: the row matcher's hashLog limit from
        // `ZSTD_adjustCParams_internal`, for parameters that skipped it
        // (`ZSTD_compressBegin_advanced`, `ZSTD_compress_advanced`).
        // Upstream shifts by more than 32 bits there.
        if crate::compress::match_state::ZSTD_rowMatchFinderUsed(
            p.cParams.strategy,
            p.useRowMatchFinder,
        ) {
            let rowLog = p.cParams.searchLog.clamp(4, 6);
            let maxHashLog = 32 - crate::compress::zstd_lazy::ZSTD_ROW_HASH_TAG_BITS + rowLog;
            p.cParams.hashLog = p.cParams.hashLog.min(maxHashLog);
        }
    }
    if zc.appliedParams.ldmEnable == ZSTD_ParamSwitch_e::ZSTD_ps_enable {
        // Adjust long distance matching parameters
        let cParams = zc.appliedParams.cParams;
        crate::compress::zstd_ldm::ZSTD_ldm_adjustParameters(
            &mut zc.appliedParams.ldmParams,
            &cParams,
        );
    }
    let params = zc.appliedParams;

    let windowSize = 1usize.max((1u64 << params.cParams.windowLog).min(pledgedSrcSize) as usize);
    let blockSize = params.maxBlockSize.min(windowSize);
    let maxNbSeq = ZSTD_maxNbSeq(blockSize, params.cParams.minMatch, ZSTD_hasExtSeqProd(&params));
    let buffOutSize = if zbuff == ZSTD_buffered_policy_e::ZSTDb_buffered
        && params.outBufferMode == ZSTD_bufferMode_e::ZSTD_bm_buffered
    {
        ZSTD_compressBound(blockSize) + 1
    } else {
        0
    };
    let buffInSize = if zbuff == ZSTD_buffered_policy_e::ZSTDb_buffered
        && params.inBufferMode == ZSTD_bufferMode_e::ZSTD_bm_buffered
    {
        windowSize + blockSize
    } else {
        0
    };
    let maxNbLdmSeq =
        crate::compress::zstd_ldm::ZSTD_ldm_getMaxNbSeq(params.ldmParams, blockSize);

    let indexTooClose = zc
        .ms
        .as_ref()
        .is_some_and(|ms| ZSTD_indexTooCloseToMax(&ms.window));
    let dictTooBig = ZSTD_dictTooBig(loadedDictSize);
    let mut needsIndexReset = if indexTooClose || dictTooBig || !zc.initialized {
        ZSTD_indexResetPolicy_e::ZSTDirp_reset
    } else {
        ZSTD_indexResetPolicy_e::ZSTDirp_continue
    };

    let neededSpace = ZSTD_estimateCCtxSize_usingCCtxParams_internal(
        &params.cParams,
        &params.ldmParams,
        zc.staticSize != 0,
        params.useRowMatchFinder,
        buffInSize,
        buffOutSize,
        pledgedSrcSize,
        ZSTD_hasExtSeqProd(&params),
        params.maxBlockSize,
    );
    // Rust: `appliedParams` was already overwritten above, so a failed
    // reset leaves it out of step with the tables; mark the context
    // uninitialized so no compression runs on it until a successful reset.
    if ERR_isError(neededSpace) {
        zc.stage = ZSTD_compressionStage_e::ZSTDcs_created;
        return neededSpace;
    }
    if zc.staticSize != 0 && zc.staticSize < neededSpace {
        // static cctx : no resize
        zc.stage = ZSTD_compressionStage_e::ZSTDcs_created;
        return ERROR(ErrorCode::MemoryAllocation);
    }
    // Rust: upstream allocates one workspace and fails with
    // memory_allocation when that malloc fails; reserve the buffers here so
    // a failed allocation returns the same error instead of aborting.
    if !ZSTD_growZeroed(&mut zc.inBuff, buffInSize) || !ZSTD_growZeroed(&mut zc.outBuff, buffOutSize)
    {
        zc.stage = ZSTD_compressionStage_e::ZSTDcs_created;
        return ERROR(ErrorCode::MemoryAllocation);
    }
    // Rust: tables are `Vec`s; a table that must grow is reallocated,
    // which upstream does by resizing the workspace and resetting indexes.
    if let Some(ms) = zc.ms.as_ref() {
        if ZSTD_matchState_tableLayoutChanged(ms, &params) {
            needsIndexReset = ZSTD_indexResetPolicy_e::ZSTDirp_reset;
        }
    }

    // init params
    let ms = zc
        .ms
        .get_or_insert_with(|| crate::compress::match_state::ZSTD_MatchState_t::without_tables(params.cParams));
    ms.cParams = params.cParams;
    ms.prefetchCDictTables = params.prefetchCDictTables == ZSTD_ParamSwitch_e::ZSTD_ps_enable;
    zc.pledgedSrcSizePlusOne = pledgedSrcSize.wrapping_add(1);
    zc.consumedSrcSize = 0;
    zc.producedCSize = 0;
    if pledgedSrcSize == ZSTD_CONTENTSIZE_UNKNOWN {
        zc.appliedParams.fParams.contentSizeFlag = 0;
    }
    zc.blockSizeMax = blockSize;

    crate::common::xxhash::XXH64_reset(&mut zc.xxhState, 0);
    zc.stage = ZSTD_compressionStage_e::ZSTDcs_init;
    zc.dictID = 0;
    zc.dictContentSize = 0;

    ZSTD_reset_compressedBlockState(&mut zc.prev_rep, &mut zc.prevEntropy);

    let rc = ZSTD_reset_matchState(
        ms,
        &params.cParams,
        params.useRowMatchFinder,
        crp,
        needsIndexReset,
        ZSTD_resetTarget_e::ZSTD_resetTarget_CCtx,
    );
    if ERR_isError(rc) {
        zc.stage = ZSTD_compressionStage_e::ZSTDcs_created;
        return rc;
    }
    // Rust: a reset window no longer references any memory.
    zc.winCDict = None;
    zc.winRetainAddr = 0;

    match zc.seqStore.as_mut() {
        Some(store) if store.maxNbSeq >= maxNbSeq && store.maxNbLit >= blockSize
            && store.sequences.capacity() >= maxNbSeq
            && store.llCode.capacity() >= maxNbSeq
            && store.mlCode.capacity() >= maxNbSeq
            && store.ofCode.capacity() >= maxNbSeq => {
            store.reset();
            // Upstream sets the limit on every reset; external sequences
            // are validated against it.
            store.maxNbSeq = maxNbSeq;
        }
        _ => {
            let Some(store) = SeqStore_t::try_with_capacity(maxNbSeq.max(1), blockSize.max(1)) else {
                zc.stage = ZSTD_compressionStage_e::ZSTDcs_created;
                return ERROR(ErrorCode::MemoryAllocation);
            };
            zc.seqStore = Some(store);
        }
    }

    // ldm hash table
    if params.ldmEnable == ZSTD_ParamSwitch_e::ZSTD_ps_enable {
        let ldmHSize = 1usize << params.ldmParams.hashLog;
        let numBuckets = 1usize << (params.ldmParams.hashLog - params.ldmParams.bucketSizeLog);
        match zc.ldmState.as_mut() {
            Some(ldmState)
                if ldmState.hashTable.len() == ldmHSize
                    && ldmState.bucketOffsets.len() == numBuckets =>
            {
                ldmState
                    .hashTable
                    .fill(crate::compress::zstd_ldm::ldmEntry_t::default());
                ldmState.bucketOffsets.fill(0);
            }
            _ => {
                let Some(state) = crate::compress::zstd_ldm::ldmState_t::try_new(&params.ldmParams) else {
                    zc.stage = ZSTD_compressionStage_e::ZSTDcs_created;
                    return ERROR(ErrorCode::MemoryAllocation);
                };
                zc.ldmState = Some(state);
            }
        }
        if let Some(ldmState) = zc.ldmState.as_mut() {
            crate::compress::match_state::ZSTD_window_init(&mut ldmState.window);
            ldmState.loadedDictEnd = 0;
        }
        if zc.ldmSequences.capacity < maxNbLdmSeq.max(1) {
            let Some(store) = crate::compress::zstd_ldm::RawSeqStore_t::try_with_capacity(maxNbLdmSeq.max(1)) else {
                zc.stage = ZSTD_compressionStage_e::ZSTDcs_created;
                return ERROR(ErrorCode::MemoryAllocation);
            };
            zc.ldmSequences = store;
        } else {
            zc.ldmSequences.size = 0;
            zc.ldmSequences.pos = 0;
            zc.ldmSequences.posInSequence = 0;
        }
    }

    // buffers
    zc.bufferedPolicy = zbuff;
    // Rust: the buffers keep their longest length (`ZSTD_growZeroed`
    // above); `inBuffSize` / `outBuffSize` are the sizes in use, so a
    // frame with smaller buffers doesn't make the next one zero-fill them
    // again.
    zc.inBuffSize = buffInSize;
    zc.outBuffSize = buffOutSize;

    // sequences storage
    ZSTD_referenceExternalSequences(zc, None);

    zc.initialized = true;
    0
}

/// Rust-only: true when `params` need tables of a different size than
/// `ms` has (upstream then resizes its workspace and resets indexes).
fn ZSTD_matchState_tableLayoutChanged(
    ms: &crate::compress::match_state::ZSTD_MatchState_t,
    params: &ZSTD_CCtx_params,
) -> bool {
    use crate::compress::match_state::{ZSTD_allocateChainTable, ZSTD_rowMatchFinderUsed};
    let cParams = &params.cParams;
    let chainSize = if ZSTD_allocateChainTable(cParams.strategy, params.useRowMatchFinder, 0) {
        1usize << cParams.chainLog
    } else {
        0
    };
    let hashSize = 1usize << cParams.hashLog;
    let hashLog3 = if cParams.minMatch == 3 {
        ZSTD_HASHLOG3_MAX.min(cParams.windowLog)
    } else {
        0
    };
    let hash3Size = if hashLog3 != 0 { 1usize << hashLog3 } else { 0 };
    let tagTableSize = if ZSTD_rowMatchFinderUsed(cParams.strategy, params.useRowMatchFinder) {
        hashSize
    } else {
        0
    };
    ms.hashTable.len() < hashSize
        || ms.hashTable3.len() < hash3Size
        || ms.chainTable.len() < chainSize
        || ms.tagTable.len() < tagTableSize
}

/// Port of `ZSTD_invalidateRepCodes` (`zstd_compress.c:2318`).
pub fn ZSTD_invalidateRepCodes(cctx: &mut ZSTD_CCtx) {
    cctx.prev_rep = [0; 3];
    debug_assert!(!cctx
        .ms
        .as_ref()
        .is_some_and(|ms| crate::compress::match_state::ZSTD_window_hasExtDict(&ms.window)));
}

/// Port of `ZSTD_checkDictionaryRepCodes` (`zstd_compress.c:2375`).
/// Checks against the addressable content, which may be smaller than the
/// full dictionary when only a suffix is loaded.
fn ZSTD_checkDictionaryRepCodes(
    rep: &[u32; crate::compress::seq_store::ZSTD_REP_NUM],
    dictContentSize: usize,
) -> usize {
    for &r in rep.iter() {
        if r == 0 || r as usize > dictContentSize {
            return ERROR(ErrorCode::DictionaryCorrupted);
        }
    }
    0
}

/// Port of `ZSTD_resetCCtx_byAttachingCDict` (`zstd_compress.c:2349`).
pub fn ZSTD_resetCCtx_byAttachingCDict(
    cctx: &mut ZSTD_CCtx,
    cdict: &ZSTD_CDict,
    mut params: ZSTD_CCtx_params,
    pledgedSrcSize: u64,
    zbuff: ZSTD_buffered_policy_e,
) -> usize {
    {
        let mut adjusted_cdict_cParams = cdict.matchState.cParams;
        let windowLog = params.cParams.windowLog;
        debug_assert!(windowLog != 0);
        // Resize working context table params for input only, since the
        // dict has its own tables.
        if cdict.matchState.dedicatedDictSearch != 0 {
            ZSTD_dedicatedDictSearch_revertCParams(&mut adjusted_cdict_cParams);
        }
        params.cParams = ZSTD_adjustCParams_internal(
            adjusted_cdict_cParams,
            pledgedSrcSize,
            cdict.dictContent.len() as u64,
            ZSTD_CParamMode_e::ZSTD_cpm_attachDict,
            params.useRowMatchFinder,
        );
        params.cParams.windowLog = windowLog;
        params.useRowMatchFinder = cdict.useRowMatchFinder; // cdict overrides
        let rc = ZSTD_resetCCtx_internal(
            cctx,
            &params,
            pledgedSrcSize,
            0,
            ZSTD_compResetPolicy_e::ZSTDcrp_makeClean,
            zbuff,
        );
        if ERR_isError(rc) {
            return rc;
        }
        debug_assert_eq!(
            cctx.appliedParams.cParams.strategy,
            adjusted_cdict_cParams.strategy
        );
    }

    {
        let cdictEnd = cdict.matchState.window.nextSrc;
        let cdictLen = cdictEnd.wrapping_sub(cdict.matchState.window.dictLimit);
        if cdictLen != 0 {
            // Enforce the dictMatchState block compressors' repcode bounds
            // before allowing them to search this dictionary.
            let rc = ZSTD_checkDictionaryRepCodes(&cdict.rep, cdictLen as usize);
            if ERR_isError(rc) {
                return rc;
            }
            let ms = cctx.ms.as_mut().unwrap();
            ms.dictMatchState = Some(cdict.matchState.clone());
            // prep working match state so dict matches never have negative
            // indices when they are translated to the working context's
            // index space.
            if ms.window.dictLimit < cdictEnd {
                // nextSrc = base + cdictEnd
                ms.window.nextSrc = cdictEnd;
                crate::compress::match_state::ZSTD_window_clear(&mut ms.window);
            }
            // loadedDictEnd is expressed within the referential of the
            // active context
            ms.loadedDictEnd = ms.window.dictLimit;
        }
    }

    cctx.dictID = cdict.dictID;
    cctx.dictContentSize = cdict.dictContent.len();

    // copy block state
    cctx.prevEntropy.copy_from(&cdict.entropy);
    cctx.prev_rep = cdict.rep;
    0
}

/// Port of `ZSTD_copyCDictTableIntoCCtx` (`zstd_compress.c:2409`).
fn ZSTD_copyCDictTableIntoCCtx(
    dst: &mut [u32],
    src: &[u32],
    tableSize: usize,
    cParams: &crate::compress::match_state::ZSTD_compressionParameters,
) {
    use crate::compress::match_state::{ZSTD_CDictIndicesAreTagged, ZSTD_SHORT_CACHE_TAG_BITS};
    if ZSTD_CDictIndicesAreTagged(cParams) {
        // Remove tags from the CDict table if they are present.
        for i in 0..tableSize {
            dst[i] = src[i] >> ZSTD_SHORT_CACHE_TAG_BITS;
        }
    } else {
        dst[..tableSize].copy_from_slice(&src[..tableSize]);
    }
}

/// Port of `ZSTD_resetCCtx_byCopyingCDict` (`zstd_compress.c:2426`).
/// Rust: the copied window references the CDict's content; the context
/// keeps the CDict alive in `winCDict` (upstream requires the caller to).
pub fn ZSTD_resetCCtx_byCopyingCDict(
    cctx: &mut ZSTD_CCtx,
    cdict: &ZSTD_CDict,
    mut params: ZSTD_CCtx_params,
    pledgedSrcSize: u64,
    zbuff: ZSTD_buffered_policy_e,
) -> usize {
    use crate::compress::match_state::{ZSTD_allocateChainTable, ZSTD_rowMatchFinderUsed};
    let cdict_cParams = cdict.matchState.cParams;
    debug_assert!(cdict.matchState.dedicatedDictSearch == 0);

    {
        let windowLog = params.cParams.windowLog;
        debug_assert!(windowLog != 0);
        // Copy only compression parameters related to tables.
        params.cParams = cdict_cParams;
        params.cParams.windowLog = windowLog;
        params.useRowMatchFinder = cdict.useRowMatchFinder;
        let rc = ZSTD_resetCCtx_internal(
            cctx,
            &params,
            pledgedSrcSize,
            0,
            ZSTD_compResetPolicy_e::ZSTDcrp_leaveDirty,
            zbuff,
        );
        if ERR_isError(rc) {
            return rc;
        }
        debug_assert_eq!(cctx.appliedParams.cParams.strategy, cdict_cParams.strategy);
        debug_assert_eq!(cctx.appliedParams.cParams.hashLog, cdict_cParams.hashLog);
        debug_assert_eq!(cctx.appliedParams.cParams.chainLog, cdict_cParams.chainLog);
    }

    let appliedStrategy = cctx.appliedParams.cParams.strategy;
    let appliedRow = cctx.appliedParams.useRowMatchFinder;
    let ms = cctx.ms.as_mut().unwrap();
    let cdms = &*cdict.matchState;
    // copy tables
    {
        let chainSize = if ZSTD_allocateChainTable(cdict_cParams.strategy, cdict.useRowMatchFinder, 0)
        {
            1usize << cdict_cParams.chainLog
        } else {
            0
        };
        let hSize = 1usize << cdict_cParams.hashLog;
        ZSTD_copyCDictTableIntoCCtx(&mut ms.hashTable, &cdms.hashTable, hSize, &cdict_cParams);
        // Do not copy cdict's chainTable if cctx has parameters such that
        // it would not use chainTable
        if ZSTD_allocateChainTable(appliedStrategy, appliedRow, 0) {
            ZSTD_copyCDictTableIntoCCtx(
                &mut ms.chainTable,
                &cdms.chainTable,
                chainSize,
                &cdict_cParams,
            );
        }
        // copy tag table
        if ZSTD_rowMatchFinderUsed(cdict_cParams.strategy, cdict.useRowMatchFinder) {
            let tagTableSize = hSize;
            ms.tagTable[..tagTableSize].copy_from_slice(&cdms.tagTable[..tagTableSize]);
            ms.hashSalt = cdms.hashSalt;
        }
    }
    // Zero the hashTable3, since the cdict never fills it
    let h3Size = if ms.hashLog3 > 0 { 1usize << ms.hashLog3 } else { 0 };
    let h3Size = h3Size.min(ms.hashTable3.len());
    ms.hashTable3[..h3Size].fill(0);
    // The tables in use now hold the CDict's (small) indexes; entries past
    // them hold the earlier frames' and go stale with the window reset
    // below (upstream: `ZSTD_cwksp_mark_tables_clean`, and clean before
    // the next frame uses them).
    crate::compress::match_state::ZSTD_matchState_markTablesValid(ms, appliedRow);

    // copy dictionary offsets
    ms.window = cdms.window;
    ms.nextToUpdate = cdms.nextToUpdate;
    ms.loadedDictEnd = cdms.loadedDictEnd;
    cctx.winCDict = Some(cdict.clone());

    cctx.dictID = cdict.dictID;
    cctx.dictContentSize = cdict.dictContent.len();

    // copy block state
    cctx.prevEntropy.copy_from(&cdict.entropy);
    cctx.prev_rep = cdict.rep;
    0
}

/// Port of `ZSTD_resetCCtx_usingCDict` (`zstd_compress.c:2508`). Chooses
/// between copying the dictionary context into the working context and
/// referencing it in place.
pub fn ZSTD_resetCCtx_usingCDict(
    cctx: &mut ZSTD_CCtx,
    cdict: &ZSTD_CDict,
    params: &ZSTD_CCtx_params,
    pledgedSrcSize: u64,
    zbuff: ZSTD_buffered_policy_e,
) -> usize {
    if ZSTD_shouldAttachDict(cdict, params, pledgedSrcSize) {
        ZSTD_resetCCtx_byAttachingCDict(cctx, cdict, *params, pledgedSrcSize, zbuff)
    } else {
        ZSTD_resetCCtx_byCopyingCDict(cctx, cdict, *params, pledgedSrcSize, zbuff)
    }
}

// ===================================================================
// Dictionary loading
// ===================================================================

/// Port of `ZSTD_loadDictionaryContent` (`zstd_compress.c:4926`). `src` is
/// the dictionary content in its memory (upstream's `src` pointer).
pub(crate) fn ZSTD_loadDictionaryContent(
    ms: &mut crate::compress::match_state::ZSTD_MatchState_t,
    ls: Option<&mut crate::compress::zstd_ldm::ldmState_t>,
    params: &ZSTD_CCtx_params,
    src: &ZSTD_src<'_>,
    dtlm: crate::compress::zstd_fast::ZSTD_dictTableLoadMethod_e,
    tfp: crate::compress::zstd_fast::ZSTD_tableFillPurpose_e,
) -> usize {
    use crate::compress::match_state::{
        ZSTD_CDictIndicesAreTagged, ZSTD_window_update, ZSTD_CURRENT_MAX,
        ZSTD_SHORT_CACHE_TAG_BITS, ZSTD_WINDOW_START_INDEX,
    };
    use crate::compress::zstd_compress_sequences::{
        ZSTD_btlazy2, ZSTD_btopt, ZSTD_btultra, ZSTD_btultra2, ZSTD_dfast, ZSTD_fast, ZSTD_greedy,
        ZSTD_lazy, ZSTD_lazy2,
    };
    use crate::compress::zstd_fast::HASH_READ_SIZE;
    use crate::compress::zstd_ldm::{ZSTD_ParamSwitch_e, ZSTD_ldm_fillHashTable};

    let mut src = *src;
    let loadLdmDict =
        params.ldmParams.enableLdm == ZSTD_ParamSwitch_e::ZSTD_ps_enable && ls.is_some();

    // Assert that the ms params match the params we're being given
    ZSTD_assertEqualCParams(params.cParams, ms.cParams);

    {
        // Ensure large dictionaries can't cause index overflow
        let mut maxDictSize = (ZSTD_CURRENT_MAX - ZSTD_WINDOW_START_INDEX) as usize;
        let CDictTaggedIndices = ZSTD_CDictIndicesAreTagged(&params.cParams);
        if CDictTaggedIndices
            && tfp == crate::compress::zstd_fast::ZSTD_tableFillPurpose_e::ZSTD_tfp_forCDict
        {
            let shortCacheMaxDictSize =
                (1usize << (32 - ZSTD_SHORT_CACHE_TAG_BITS)) - ZSTD_WINDOW_START_INDEX as usize;
            maxDictSize = maxDictSize.min(shortCacheMaxDictSize);
            debug_assert!(!loadLdmDict);
        }
        // If the dictionary is too large, only load the suffix of the
        // dictionary.
        if src.size > maxDictSize {
            src = src.sub(src.size - maxDictSize, maxDictSize);
        }
    }

    ZSTD_window_update(&mut ms.window, src.mem, src.pos, src.size, false);

    if let Some(ls) = ls.filter(|_| loadLdmDict) {
        // Load the entire dict into LDM matchfinders.
        ZSTD_window_update(&mut ls.window, src.mem, src.pos, src.size, false);
        let iend_idx = ls.window.base_offset.wrapping_add((src.pos + src.size) as u32);
        ls.loadedDictEnd = if params.forceWindow != 0 { 0 } else { iend_idx };
        let ip_idx = ls.window.base_offset.wrapping_add(src.pos as u32);
        ZSTD_ldm_fillHashTable(ls, src.bytes(), ip_idx, &params.ldmParams);
    }

    // If the dict is larger than we can reasonably index in our tables,
    // only load the suffix.
    {
        let maxDictSize = 1usize
            << (params.cParams.hashLog + 3)
                .max(params.cParams.chainLog + 1)
                .min(31);
        if src.size > maxDictSize {
            src = src.sub(src.size - maxDictSize, maxDictSize);
        }
    }

    let ip_idx = ms.window.base_offset.wrapping_add(src.pos as u32);
    let iend_idx = ms.window.base_offset.wrapping_add((src.pos + src.size) as u32);
    ms.nextToUpdate = ip_idx;
    ms.loadedDictEnd = if params.forceWindow != 0 { 0 } else { iend_idx };
    ms.forceNonContiguous = params.deterministicRefPrefix != 0;

    if src.size <= HASH_READ_SIZE {
        return 0;
    }

    crate::compress::match_state::ZSTD_overflowCorrectIfNeeded(
        ms,
        params.useRowMatchFinder,
        ms.dedicatedDictSearch,
        params.cParams.windowLog,
        params.cParams.chainLog,
        params.cParams.strategy,
        ip_idx,
        iend_idx,
    );

    // Rust: the table fills read the dictionary through the window; give
    // them a view whose first byte is the (possibly truncated) dictionary
    // start, as for the block compressors.
    let realBase = ms.window.base_offset;
    let viewBase = realBase.wrapping_add(src.pos as u32);
    let dict = src.bytes();
    ms.window.base_offset = viewBase;
    let endForInsert = src.size - HASH_READ_SIZE;
    let rc = match params.cParams.strategy {
        s if s == ZSTD_fast => {
            crate::compress::zstd_fast::ZSTD_fillHashTable(ms, dict, dtlm, tfp);
            0
        }
        s if s == ZSTD_dfast => {
            crate::compress::zstd_double_fast::ZSTD_fillDoubleHashTable(ms, dict, dtlm, tfp);
            0
        }
        s if s == ZSTD_greedy || s == ZSTD_lazy || s == ZSTD_lazy2 => {
            debug_assert!(src.size >= HASH_READ_SIZE);
            if ms.dedicatedDictSearch != 0 {
                crate::compress::zstd_lazy::ZSTD_dedicatedDictSearch_lazy_loadDictionary(
                    ms,
                    dict,
                    viewBase.wrapping_add(endForInsert as u32) as usize,
                )
            } else {
                if params.useRowMatchFinder == ZSTD_ParamSwitch_e::ZSTD_ps_enable {
                    ms.tagTable.fill(0);
                    crate::compress::zstd_lazy::ZSTD_row_update(ms, endForInsert, dict);
                } else {
                    crate::compress::zstd_lazy::ZSTD_insertAndFindFirstIndex(ms, dict, endForInsert);
                }
                0
            }
        }
        s if s == ZSTD_btlazy2 || s == ZSTD_btopt || s == ZSTD_btultra || s == ZSTD_btultra2 => {
            debug_assert!(src.size >= HASH_READ_SIZE);
            crate::compress::zstd_opt::ZSTD_updateTree(
                ms,
                dict,
                viewBase.wrapping_add(endForInsert as u32),
                src.size,
            );
            0
        }
        _ => ERROR(ErrorCode::ParameterUnsupported),
    };
    ms.window.base_offset = realBase;
    if ERR_isError(rc) {
        return rc;
    }
    // `iend - base`, after a possible overflow correction moved `base`.
    ms.nextToUpdate = realBase.wrapping_add((src.pos + src.size) as u32);
    0
}

/// Port of `ZSTD_loadZstdDictionary` (`zstd_compress.c:5185`). `dict` is
/// the whole dictionary in its memory. Returns 0 on success, or an error
/// code; on success, the dictionary's ID is written into `dictIDPtr`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ZSTD_loadZstdDictionary(
    entropy: &mut ZSTD_entropyCTables_t,
    rep: &mut [u32; 3],
    ms: &mut crate::compress::match_state::ZSTD_MatchState_t,
    params: &ZSTD_CCtx_params,
    dict: &ZSTD_src<'_>,
    dtlm: crate::compress::zstd_fast::ZSTD_dictTableLoadMethod_e,
    tfp: crate::compress::zstd_fast::ZSTD_tableFillPurpose_e,
    dictIDPtr: &mut u32,
) -> usize {
    use crate::common::mem::MEM_readLE32;
    use crate::decompress::zstd_decompress::ZSTD_MAGICNUMBER_DICTIONARY;
    let bytes = dict.bytes();
    debug_assert!(dict.size >= 8);
    debug_assert_eq!(MEM_readLE32(bytes), ZSTD_MAGICNUMBER_DICTIONARY);

    let dictID: u32 = if params.fParams.noDictIDFlag != 0 {
        0
    } else {
        MEM_readLE32(&bytes[4..])
    };
    let eSize = ZSTD_loadCEntropy(entropy, rep, bytes);
    if ERR_isError(eSize) {
        return eSize;
    }
    {
        let dictContentSize = dict.size - eSize;
        let rc = ZSTD_loadDictionaryContent(
            ms,
            None,
            params,
            &dict.sub(eSize, dictContentSize),
            dtlm,
            tfp,
        );
        if ERR_isError(rc) {
            return rc;
        }
    }
    if tfp == crate::compress::zstd_fast::ZSTD_tableFillPurpose_e::ZSTD_tfp_forCDict {
        // The matchfinder may retain only a suffix of a large dictionary.
        // In particular, short-cache CDicts retain at most (1 << 24) - 2
        // bytes. Recheck the repcodes against the actual window so that
        // dictMatchState searches cannot underflow their match indices.
        debug_assert!(ms.window.nextSrc >= ms.window.lowLimit);
        let loadedDictSize = ms.window.nextSrc.wrapping_sub(ms.window.lowLimit);
        let rc = ZSTD_checkDictionaryRepCodes(rep, loadedDictSize as usize);
        if ERR_isError(rc) {
            return rc;
        }
    }
    *dictIDPtr = dictID;
    0
}

/// Port of `ZSTD_compress_insertDictionary` (`zstd_compress.c:5218`).
/// Returns 0 on success, or an error code. `dictIDPtr` is always written:
/// with the dictionary's ID on success, or 0 if there is no ID (or on
/// error). The ID is not the return value because values close to
/// `usize::MAX` read as error codes, which would reject valid 32-bit
/// dictIDs on 32-bit targets.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ZSTD_compress_insertDictionary(
    entropy: &mut ZSTD_entropyCTables_t,
    rep: &mut [u32; 3],
    ms: &mut crate::compress::match_state::ZSTD_MatchState_t,
    ls: Option<&mut crate::compress::zstd_ldm::ldmState_t>,
    params: &ZSTD_CCtx_params,
    dict: Option<&ZSTD_src<'_>>,
    dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
    dtlm: crate::compress::zstd_fast::ZSTD_dictTableLoadMethod_e,
    tfp: crate::compress::zstd_fast::ZSTD_tableFillPurpose_e,
    dictIDPtr: &mut u32,
) -> usize {
    use crate::common::mem::MEM_readLE32;
    use crate::decompress::zstd_ddict::ZSTD_dictContentType_e;
    use crate::decompress::zstd_decompress::ZSTD_MAGICNUMBER_DICTIONARY;
    *dictIDPtr = 0;
    let Some(dict) = dict.filter(|d| d.size >= 8) else {
        if dictContentType == ZSTD_dictContentType_e::ZSTD_dct_fullDict {
            return ERROR(ErrorCode::DictionaryWrong);
        }
        return 0;
    };

    ZSTD_reset_compressedBlockState(rep, entropy);

    // dict restricted modes
    if dictContentType == ZSTD_dictContentType_e::ZSTD_dct_rawContent {
        return ZSTD_loadDictionaryContent(ms, ls, params, dict, dtlm, tfp);
    }

    if MEM_readLE32(dict.bytes()) != ZSTD_MAGICNUMBER_DICTIONARY {
        if dictContentType == ZSTD_dictContentType_e::ZSTD_dct_auto {
            return ZSTD_loadDictionaryContent(ms, ls, params, dict, dtlm, tfp);
        }
        if dictContentType == ZSTD_dictContentType_e::ZSTD_dct_fullDict {
            return ERROR(ErrorCode::DictionaryWrong);
        }
        debug_assert!(false); // impossible
    }

    // dict as full zstd dictionary
    ZSTD_loadZstdDictionary(entropy, rep, ms, params, dict, dtlm, tfp, dictIDPtr)
}

// ===================================================================
// Begin
// ===================================================================

/// Port of `ZSTD_compressBegin_internal` (`zstd_compress.c:5262`).
/// Either `dict` or `cdict` (or none) is set, never both. `dict` is the
/// dictionary in its memory (Rust: a context-owned copy, see
/// `ZSTD_compressBegin_ownDict`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ZSTD_compressBegin_internal(
    cctx: &mut ZSTD_CCtx,
    dict: Option<&ZSTD_src<'_>>,
    dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
    dtlm: crate::compress::zstd_fast::ZSTD_dictTableLoadMethod_e,
    cdict: Option<&ZSTD_CDict>,
    params: &ZSTD_CCtx_params,
    pledgedSrcSize: u64,
    zbuff: ZSTD_buffered_policy_e,
) -> usize {
    use crate::compress::match_state::ZSTD_winMem;
    use crate::compress::zstd_fast::ZSTD_tableFillPurpose_e;
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    let dictContentSize = match cdict {
        Some(c) => c.dictContent.len(),
        None => dict.map_or(0, |d| d.size),
    };
    // params are supposed to be fully validated at this point
    debug_assert!(!ERR_isError(ZSTD_checkCParams(params.cParams)));
    debug_assert!(!(dict.is_some() && cdict.is_some()));
    if let Some(cdict) = cdict {
        if !cdict.dictContent.is_empty()
            && (pledgedSrcSize < ZSTD_USE_CDICT_PARAMS_SRCSIZE_CUTOFF
                || pledgedSrcSize
                    < cdict.dictContent.len() as u64 * ZSTD_USE_CDICT_PARAMS_DICTSIZE_MULTIPLIER
                || pledgedSrcSize == ZSTD_CONTENTSIZE_UNKNOWN
                || cdict.compressionLevel == 0)
            && params.attachDictPref != ZSTD_dictAttachPref_e::ZSTD_dictForceLoad
        {
            return ZSTD_resetCCtx_usingCDict(cctx, cdict, params, pledgedSrcSize, zbuff);
        }
    }

    if let Some(cdict) = cdict {
        if !ZSTD_reserve_buffer(&mut cctx.winOwned[0], cdict.dictContent.len()) {
            return ERROR(ErrorCode::MemoryAllocation);
        }
    }
    let rc = ZSTD_resetCCtx_internal(
        cctx,
        params,
        pledgedSrcSize,
        dictContentSize,
        ZSTD_compResetPolicy_e::ZSTDcrp_makeClean,
        zbuff,
    );
    if ERR_isError(rc) {
        return rc;
    }
    let applied = cctx.appliedParams;
    let mut dictID: u32 = 0;
    let dictStatus = if let Some(cdict) = cdict {
        // Rust: upstream loads `cdict->dictContent` (the whole dictionary)
        // from the CDict's memory. The context keeps its own copy of it as
        // the window memory.
        cctx.winOwned[0].clear();
        cctx.winOwned[0].extend_from_slice(&cdict.dictContent);
        let owned = core::mem::take(&mut cctx.winOwned[0]);
        let d = ZSTD_src::inMem(ZSTD_winMem::Owned(0), &owned, 0, owned.len());
        let r = ZSTD_compress_insertDictionary(
            &mut cctx.prevEntropy,
            &mut cctx.prev_rep,
            cctx.ms.as_mut().unwrap(),
            cctx.ldmState.as_mut(),
            &applied,
            Some(&d),
            cdict.dictContentType,
            dtlm,
            ZSTD_tableFillPurpose_e::ZSTD_tfp_forCCtx,
            &mut dictID,
        );
        cctx.winOwned[0] = owned;
        r
    } else {
        ZSTD_compress_insertDictionary(
            &mut cctx.prevEntropy,
            &mut cctx.prev_rep,
            cctx.ms.as_mut().unwrap(),
            cctx.ldmState.as_mut(),
            &applied,
            dict,
            dictContentType,
            dtlm,
            ZSTD_tableFillPurpose_e::ZSTD_tfp_forCCtx,
            &mut dictID,
        )
    };
    if ERR_isError(dictStatus) {
        return dictStatus;
    }
    cctx.dictID = dictID;
    cctx.dictContentSize = dictContentSize;
    0
}

/// Rust-only: runs `ZSTD_compressBegin_internal` with a dictionary given as
/// a caller slice. Upstream references the caller's memory for as long as
/// the window does; Rust copies it into a context-owned buffer
/// (`ZSTD_winMem::Owned(0)`), which the window then references.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ZSTD_compressBegin_ownDict(
    cctx: &mut ZSTD_CCtx,
    dict: &[u8],
    dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
    dtlm: crate::compress::zstd_fast::ZSTD_dictTableLoadMethod_e,
    cdict: Option<&ZSTD_CDict>,
    params: &ZSTD_CCtx_params,
    pledgedSrcSize: u64,
    zbuff: ZSTD_buffered_policy_e,
) -> usize {
    if !ZSTD_reserve_buffer(&mut cctx.winOwned[0], dict.len()) {
        return ERROR(ErrorCode::MemoryAllocation);
    }
    let mut owned = core::mem::take(&mut cctx.winOwned[0]);
    owned.clear();
    owned.extend_from_slice(dict);
    ZSTD_compressBegin_movedDict(
        cctx,
        owned,
        dictContentType,
        dtlm,
        cdict,
        params,
        pledgedSrcSize,
        zbuff,
    )
}

/// Rust-only: `ZSTD_compressBegin_internal` with a dictionary the context
/// takes ownership of (moved into `ZSTD_winMem::Owned(0)`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ZSTD_compressBegin_movedDict(
    cctx: &mut ZSTD_CCtx,
    dict: Vec<u8>,
    dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
    dtlm: crate::compress::zstd_fast::ZSTD_dictTableLoadMethod_e,
    cdict: Option<&ZSTD_CDict>,
    params: &ZSTD_CCtx_params,
    pledgedSrcSize: u64,
    zbuff: ZSTD_buffered_policy_e,
) -> usize {
    use crate::compress::match_state::ZSTD_winMem;
    let src = ZSTD_src::inMem(ZSTD_winMem::Owned(0), &dict, 0, dict.len());
    let rc = ZSTD_compressBegin_internal(
        cctx,
        if dict.is_empty() { None } else { Some(&src) },
        dictContentType,
        dtlm,
        cdict,
        params,
        pledgedSrcSize,
        zbuff,
    );
    if !dict.is_empty() {
        cctx.winOwned[0] = dict;
    }
    rc
}

/// Port of `ZSTD_compressBegin_advanced_internal` (`zstd_compress.c:5310`).
/// `dict` is the dictionary in its memory (upstream's pointer); callers
/// with a plain slice use `ZSTD_compressBegin_ownDict`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ZSTD_compressBegin_advanced_internal(
    cctx: &mut ZSTD_CCtx,
    dict: Option<&ZSTD_src<'_>>,
    dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
    dtlm: crate::compress::zstd_fast::ZSTD_dictTableLoadMethod_e,
    cdict: Option<&ZSTD_CDict>,
    params: &ZSTD_CCtx_params,
    pledgedSrcSize: u64,
) -> usize {
    // compression parameters verification and optimization
    let rc = ZSTD_checkCParams(params.cParams);
    if ERR_isError(rc) {
        return rc;
    }
    ZSTD_compressBegin_internal(
        cctx,
        dict,
        dictContentType,
        dtlm,
        cdict,
        params,
        pledgedSrcSize,
        ZSTD_buffered_policy_e::ZSTDb_not_buffered,
    )
}

/// Port of `ZSTD_compressBegin_advanced` (`zstd_compress.c:5329`).
pub fn ZSTD_compressBegin_advanced(
    cctx: &mut ZSTD_CCtx,
    dict: &[u8],
    params: ZSTD_parameters,
    pledgedSrcSize: u64,
) -> usize {
    let mut cctxParams = ZSTD_CCtx_params::default();
    ZSTD_CCtxParams_init_internal(&mut cctxParams, &params, ZSTD_NO_CLEVEL);
    let rc = ZSTD_checkCParams(cctxParams.cParams);
    if ERR_isError(rc) {
        return rc;
    }
    // Rust: the caller's dictionary is copied (see ZSTD_compressBegin_ownDict).
    ZSTD_compressBegin_ownDict(
        cctx,
        dict,
        crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_auto,
        crate::compress::zstd_fast::ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast,
        None,
        &cctxParams,
        pledgedSrcSize,
        ZSTD_buffered_policy_e::ZSTDb_not_buffered,
    )
}

/// Port of `ZSTD_compressBegin_usingDict_deprecated` (`zstd_compress.c:5342`).
pub(crate) fn ZSTD_compressBegin_usingDict_deprecated(
    cctx: &mut ZSTD_CCtx,
    dict: &[u8],
    compressionLevel: i32,
) -> usize {
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    let mut cctxParams = ZSTD_CCtx_params::default();
    {
        let params = ZSTD_getParams_internal(
            compressionLevel,
            ZSTD_CONTENTSIZE_UNKNOWN,
            dict.len(),
            ZSTD_CParamMode_e::ZSTD_cpm_noAttachDict,
        );
        ZSTD_CCtxParams_init_internal(
            &mut cctxParams,
            &params,
            if compressionLevel == 0 {
                ZSTD_CLEVEL_DEFAULT
            } else {
                compressionLevel
            },
        );
    }
    ZSTD_compressBegin_ownDict(
        cctx,
        dict,
        crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_auto,
        crate::compress::zstd_fast::ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast,
        None,
        &cctxParams,
        ZSTD_CONTENTSIZE_UNKNOWN,
        ZSTD_buffered_policy_e::ZSTDb_not_buffered,
    )
}

/// Port of `ZSTD_compressBegin_usingDict` (`zstd_compress.c:5355`).
pub fn ZSTD_compressBegin_usingDict(
    cctx: &mut ZSTD_CCtx,
    dict: &[u8],
    compressionLevel: i32,
) -> usize {
    ZSTD_compressBegin_usingDict_deprecated(cctx, dict, compressionLevel)
}

/// Port of `ZSTD_compressBegin` (`zstd_compress.c:5361`).
pub fn ZSTD_compressBegin(cctx: &mut ZSTD_CCtx, compressionLevel: i32) -> usize {
    ZSTD_compressBegin_usingDict_deprecated(cctx, &[], compressionLevel)
}

// ===================================================================
// End
// ===================================================================

/// Port of `ZSTD_writeEpilogue` (`zstd_compress.c:5368`). Ends a frame.
pub fn ZSTD_writeEpilogue(cctx: &mut ZSTD_CCtx, dst: &mut [u8]) -> usize {
    use crate::common::mem::MEM_writeLE32;
    use crate::common::xxhash::XXH64_digest;
    use crate::decompress::zstd_decompress_block::blockType_e;

    if cctx.stage == ZSTD_compressionStage_e::ZSTDcs_created {
        return ERROR(ErrorCode::StageWrong);
    }
    let mut op = 0usize;

    // special case : empty frame
    if cctx.stage == ZSTD_compressionStage_e::ZSTDcs_init {
        let fhSize = ZSTD_writeFrameHeader_params(dst, &cctx.appliedParams, 0, 0);
        if ERR_isError(fhSize) {
            return fhSize;
        }
        op += fhSize;
        cctx.stage = ZSTD_compressionStage_e::ZSTDcs_ongoing;
    }

    if cctx.stage != ZSTD_compressionStage_e::ZSTDcs_ending {
        // write one last empty block, make it the "last" block
        let cBlockHeader24: u32 = 1 + ((blockType_e::bt_raw as u32) << 1);
        if dst.len() - op < 3 {
            return ERROR(ErrorCode::DstSizeTooSmall);
        }
        MEM_writeLE24(&mut dst[op..], cBlockHeader24);
        op += ZSTD_blockHeaderSize;
    }

    if cctx.appliedParams.fParams.checksumFlag != 0 {
        let checksum = XXH64_digest(&cctx.xxhState) as u32;
        if dst.len() - op < 4 {
            return ERROR(ErrorCode::DstSizeTooSmall);
        }
        MEM_writeLE32(&mut dst[op..], checksum);
        op += 4;
    }

    cctx.stage = ZSTD_compressionStage_e::ZSTDcs_created; // return to "created but no init" status
    op
}

/// Rust: `ZSTD_writeFrameHeader` with upstream's signature (params carry
/// the format).
pub(crate) fn ZSTD_writeFrameHeader_params(
    dst: &mut [u8],
    params: &ZSTD_CCtx_params,
    pledgedSrcSize: u64,
    dictID: u32,
) -> usize {
    ZSTD_writeFrameHeader_advanced(
        dst,
        &params.fParams,
        params.cParams.windowLog,
        pledgedSrcSize,
        dictID,
        params.format,
    )
}

/// Port of `ZSTD_compressEnd_public` (`zstd_compress.c:5431`).
pub(crate) fn ZSTD_compressEnd_public(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: ZSTD_src<'_>,
) -> usize {
    let cSize = ZSTD_compressContinue_internal(cctx, dst, src, 1, 1);
    if ERR_isError(cSize) {
        return cSize;
    }
    let endResult = ZSTD_writeEpilogue(cctx, &mut dst[cSize..]);
    if ERR_isError(endResult) {
        return endResult;
    }
    debug_assert!(
        !(cctx.appliedParams.fParams.contentSizeFlag != 0 && cctx.pledgedSrcSizePlusOne == 0)
    );
    if cctx.pledgedSrcSizePlusOne != 0 && cctx.pledgedSrcSizePlusOne != cctx.consumedSrcSize + 1 {
        // control src size
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    ZSTD_CCtx_trace(cctx, endResult);
    ZSTD_releaseStaticBuffers(cctx);
    cSize + endResult
}

/// Rust-only: a static context (`ZSTD_initStaticCCtx`) lives in a heap
/// allocation that is only freed when the same workspace is initialized
/// again (see `common::static_ctx`), so between frames it gives back its
/// tables and buffers: a caller that frees the workspace then leaves only
/// the context itself behind, as upstream leaves nothing. The next frame
/// allocates them again, as for a new context.
fn ZSTD_releaseStaticBuffers(cctx: &mut ZSTD_CCtx) {
    if cctx.staticSize == 0 || cctx.stage != ZSTD_compressionStage_e::ZSTDcs_created {
        return;
    }
    // As a new context: the next frame starts with a fresh match state and
    // a full index reset.
    cctx.ms = None;
    cctx.initialized = false;
    cctx.seqStore = None;
    cctx.extSeqBuf = Vec::new();
    cctx.ldmState = None;
    cctx.ldmSequences = crate::compress::zstd_ldm::RawSeqStore_t::default();
    if cctx.streamStage == ZSTD_cStreamStage::zcss_init {
        cctx.inBuff = Vec::new();
        cctx.outBuff = Vec::new();
    }
}

/// Port of `ZSTD_compressEnd` (`zstd_compress.c:5457`). Rust: the input is
/// retained in the context when it continues the previous input in memory
/// (see `ZSTD_retainInput`).
pub fn ZSTD_compressEnd(cctx: &mut ZSTD_CCtx, dst: &mut [u8], src: &[u8]) -> usize {
    use crate::compress::match_state::ZSTD_winMem;
    if cctx.stage == ZSTD_compressionStage_e::ZSTDcs_created {
        return ERROR(ErrorCode::StageWrong);
    }
    if cctx.stage == ZSTD_compressionStage_e::ZSTDcs_init && dst.len() < ZSTD_FRAMEHEADERSIZE_MAX {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    let (slot, pos) = match ZSTD_retainInput(cctx, src) {
        Ok(retained) => retained,
        Err(error) => return error,
    };
    let owned = core::mem::take(&mut cctx.winOwned[slot as usize]);
    let rc = ZSTD_compressEnd_public(
        cctx,
        dst,
        ZSTD_src::inMem(ZSTD_winMem::Owned(slot), &owned, pos, src.len()),
    );
    cctx.winOwned[slot as usize] = owned;
    // The frame is over: a static context also gives back the input it
    // retained (see `ZSTD_releaseStaticBuffers`).
    if cctx.staticSize != 0 && cctx.stage == ZSTD_compressionStage_e::ZSTDcs_created {
        cctx.winOwned = [Vec::new(), Vec::new()];
    }
    rc
}

/// Port of `ZSTD_compress_advanced` (`zstd_compress.c:5464`).
pub fn ZSTD_compress_advanced(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: &[u8],
    dict: &[u8],
    params: ZSTD_parameters,
) -> usize {
    let rc = ZSTD_checkCParams(params.cParams);
    if ERR_isError(rc) {
        return rc;
    }
    let mut simpleApiParams = ZSTD_CCtx_params::default();
    ZSTD_CCtxParams_init_internal(&mut simpleApiParams, &params, ZSTD_NO_CLEVEL);
    cctx.simpleApiParams = simpleApiParams;
    ZSTD_compress_advanced_internal(cctx, dst, src, dict, &simpleApiParams)
}

/// Port of `ZSTD_compress_advanced_internal` (`zstd_compress.c:5481`).
pub fn ZSTD_compress_advanced_internal(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: &[u8],
    dict: &[u8],
    params: &ZSTD_CCtx_params,
) -> usize {
    // S174: a one-shot call starts and ends with a clean streaming session.
    ZSTD_CCtx_reset(cctx, ZSTD_ResetDirective::ZSTD_reset_session_only);
    let mut cSize = ZSTD_compressBegin_ownDict(
        cctx,
        dict,
        crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_auto,
        crate::compress::zstd_fast::ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast,
        None,
        params,
        src.len() as u64,
        ZSTD_buffered_policy_e::ZSTDb_not_buffered,
    );
    if !ERR_isError(cSize) {
        cSize = ZSTD_compressEnd_public(cctx, dst, ZSTD_src::input(src, 0, src.len()));
    }
    cctx.pledgedSrcSizePlusOne = 0;
    cSize
}

/// Port of `ZSTD_compress_usingDict` (`zstd_compress.c:5496`).
pub fn ZSTD_compress_usingDict(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: &[u8],
    dict: &[u8],
    compressionLevel: i32,
) -> usize {
    {
        let params = ZSTD_getParams_internal(
            compressionLevel,
            src.len() as u64,
            dict.len(),
            ZSTD_CParamMode_e::ZSTD_cpm_noAttachDict,
        );
        debug_assert!(params.fParams.contentSizeFlag == 1);
        let mut simpleApiParams = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init_internal(
            &mut simpleApiParams,
            &params,
            if compressionLevel == 0 {
                ZSTD_CLEVEL_DEFAULT
            } else {
                compressionLevel
            },
        );
        cctx.simpleApiParams = simpleApiParams;
    }
    let simpleApiParams = cctx.simpleApiParams;
    ZSTD_compress_advanced_internal(cctx, dst, src, dict, &simpleApiParams)
}

/// Port of `ZSTD_compressCCtx` (`zstd_compress.c:5512`).
pub fn ZSTD_compressCCtx(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: &[u8],
    compressionLevel: i32,
) -> usize {
    ZSTD_compress_usingDict(cctx, dst, src, &[], compressionLevel)
}

/// Port of `ZSTD_compress` (`zstd_compress.c:5521`).
pub fn ZSTD_compress(dst: &mut [u8], src: &[u8], compressionLevel: i32) -> usize {
    let Some(mut cctx) = ZSTD_CCtx::try_new() else {
        return ERROR(ErrorCode::MemoryAllocation);
    };
    ZSTD_compressCCtx(&mut cctx, dst, src, compressionLevel)
}

/// Port of `ZSTD_compressBegin_usingCDict_internal` (`zstd_compress.c:5847`).
pub(crate) fn ZSTD_compressBegin_usingCDict_internal(
    cctx: &mut ZSTD_CCtx,
    cdict: &ZSTD_CDict,
    fParams: ZSTD_FrameParameters,
    pledgedSrcSize: u64,
) -> usize {
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    let mut cctxParams = ZSTD_CCtx_params::default();
    // Initialize the cctxParams from the cdict
    {
        let params = ZSTD_parameters {
            fParams,
            cParams: if pledgedSrcSize < ZSTD_USE_CDICT_PARAMS_SRCSIZE_CUTOFF
                || pledgedSrcSize
                    < cdict.dictContent.len() as u64 * ZSTD_USE_CDICT_PARAMS_DICTSIZE_MULTIPLIER
                || pledgedSrcSize == ZSTD_CONTENTSIZE_UNKNOWN
                || cdict.compressionLevel == 0
            {
                ZSTD_getCParamsFromCDict(cdict)
            } else {
                ZSTD_getCParams(
                    cdict.compressionLevel,
                    pledgedSrcSize,
                    cdict.dictContent.len(),
                )
            },
        };
        ZSTD_CCtxParams_init_internal(&mut cctxParams, &params, cdict.compressionLevel);
    }
    // Increase window log to fit the entire dictionary and source if the
    // source size is known. Limit the increase to 19, which is the window
    // log for compression level 1 with the largest source size.
    if pledgedSrcSize != ZSTD_CONTENTSIZE_UNKNOWN {
        let limitedSrcSize = pledgedSrcSize.min(1u64 << 19) as u32;
        let limitedSrcLog = if limitedSrcSize > 1 {
            ZSTD_highbit32(limitedSrcSize - 1) + 1
        } else {
            1
        };
        cctxParams.cParams.windowLog = cctxParams.cParams.windowLog.max(limitedSrcLog);
    }
    ZSTD_compressBegin_internal(
        cctx,
        None,
        crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_auto,
        crate::compress::zstd_fast::ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast,
        Some(cdict),
        &cctxParams,
        pledgedSrcSize,
        ZSTD_buffered_policy_e::ZSTDb_not_buffered,
    )
}

/// Port of `ZSTD_compressBegin_usingCDict_advanced` (`zstd_compress.c:5888`).
pub fn ZSTD_compressBegin_usingCDict_advanced(
    cctx: &mut ZSTD_CCtx,
    cdict: &ZSTD_CDict,
    fParams: ZSTD_FrameParameters,
    pledgedSrcSize: u64,
) -> usize {
    ZSTD_compressBegin_usingCDict_internal(cctx, cdict, fParams, pledgedSrcSize)
}

/// Port of `ZSTD_compressBegin_usingCDict_deprecated` (`zstd_compress.c:5897`).
pub(crate) fn ZSTD_compressBegin_usingCDict_deprecated(
    cctx: &mut ZSTD_CCtx,
    cdict: &ZSTD_CDict,
) -> usize {
    let fParams = ZSTD_FrameParameters {
        contentSizeFlag: 0,
        checksumFlag: 0,
        noDictIDFlag: 0,
    };
    ZSTD_compressBegin_usingCDict_internal(
        cctx,
        cdict,
        fParams,
        crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN,
    )
}

/// Port of `ZSTD_compressBegin_usingCDict` (`zstd_compress.c:5903`).
pub fn ZSTD_compressBegin_usingCDict(cctx: &mut ZSTD_CCtx, cdict: &ZSTD_CDict) -> usize {
    ZSTD_compressBegin_usingCDict_deprecated(cctx, cdict)
}

/// Port of `ZSTD_compress_usingCDict_internal` (`zstd_compress.c:5911`).
fn ZSTD_compress_usingCDict_internal(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: &[u8],
    cdict: &ZSTD_CDict,
    fParams: ZSTD_FrameParameters,
) -> usize {
    // S174: a one-shot call starts and ends with a clean streaming session.
    ZSTD_CCtx_reset(cctx, ZSTD_ResetDirective::ZSTD_reset_session_only);
    let mut cSize = ZSTD_compressBegin_usingCDict_internal(cctx, cdict, fParams, src.len() as u64);
    if !ERR_isError(cSize) {
        cSize = ZSTD_compressEnd_public(cctx, dst, ZSTD_src::input(src, 0, src.len()));
    }
    cctx.pledgedSrcSizePlusOne = 0;
    cSize
}

/// Port of `ZSTD_compress_usingCDict_advanced` (`zstd_compress.c:5924`).
pub fn ZSTD_compress_usingCDict_advanced(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: &[u8],
    cdict: &ZSTD_CDict,
    fParams: ZSTD_FrameParameters,
) -> usize {
    ZSTD_compress_usingCDict_internal(cctx, dst, src, cdict, fParams)
}

/// Port of `ZSTD_compress_usingCDict` (`zstd_compress.c:5937`).
pub fn ZSTD_compress_usingCDict(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: &[u8],
    cdict: &ZSTD_CDict,
) -> usize {
    let fParams = ZSTD_FrameParameters {
        contentSizeFlag: 1,
        checksumFlag: 0,
        noDictIDFlag: 0,
    };
    ZSTD_compress_usingCDict_internal(cctx, dst, src, cdict, fParams)
}

// ===================================================================
// Streaming
// ===================================================================

/// Port of `ZSTD_resetCStream` (`zstd_compress.c:5992`). `pss == 0` means
/// "unknown".
pub fn ZSTD_resetCStream(zcs: &mut ZSTD_CCtx, pss: u64) -> usize {
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    let pledgedSrcSize = if pss == 0 { ZSTD_CONTENTSIZE_UNKNOWN } else { pss };
    let rc = ZSTD_CCtx_reset(zcs, ZSTD_ResetDirective::ZSTD_reset_session_only);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_CCtx_setPledgedSrcSize(zcs, pledgedSrcSize);
    if ERR_isError(rc) {
        return rc;
    }
    0
}

/// Port of `ZSTD_initCStream_internal` (`zstd_compress.c:6012`).
pub fn ZSTD_initCStream_internal(
    zcs: &mut ZSTD_CCtx,
    dict: &[u8],
    cdict: Option<&ZSTD_CDict>,
    params: &ZSTD_CCtx_params,
    pledgedSrcSize: u64,
) -> usize {
    let rc = ZSTD_CCtx_reset(zcs, ZSTD_ResetDirective::ZSTD_reset_session_only);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_CCtx_setPledgedSrcSize(zcs, pledgedSrcSize);
    if ERR_isError(rc) {
        return rc;
    }
    debug_assert!(!ERR_isError(ZSTD_checkCParams(params.cParams)));
    zcs.requestedParams = *params;
    debug_assert!(!(!dict.is_empty() && cdict.is_some()));
    if !dict.is_empty() {
        let rc = ZSTD_CCtx_loadDictionary(zcs, dict);
        if ERR_isError(rc) {
            return rc;
        }
    } else {
        // Dictionary is cleared if !cdict
        let rc = ZSTD_CCtx_refCDict_internal(zcs, cdict);
        if ERR_isError(rc) {
            return rc;
        }
    }
    0
}

/// Port of `ZSTD_initCStream_usingCDict_advanced` (`zstd_compress.c:6034`).
pub fn ZSTD_initCStream_usingCDict_advanced(
    zcs: &mut ZSTD_CCtx,
    cdict: &ZSTD_CDict,
    fParams: ZSTD_FrameParameters,
    pledgedSrcSize: u64,
) -> usize {
    let rc = ZSTD_CCtx_reset(zcs, ZSTD_ResetDirective::ZSTD_reset_session_only);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_CCtx_setPledgedSrcSize(zcs, pledgedSrcSize);
    if ERR_isError(rc) {
        return rc;
    }
    zcs.requestedParams.fParams = fParams;
    ZSTD_CCtx_refCDict(zcs, cdict)
}

/// Port of `ZSTD_initCStream_usingCDict` (`zstd_compress.c:6048`).
pub fn ZSTD_initCStream_usingCDict(zcs: &mut ZSTD_CCtx, cdict: &ZSTD_CDict) -> usize {
    let rc = ZSTD_CCtx_reset(zcs, ZSTD_ResetDirective::ZSTD_reset_session_only);
    if ERR_isError(rc) {
        return rc;
    }
    ZSTD_CCtx_refCDict(zcs, cdict)
}

/// Port of `ZSTD_initCStream_advanced` (`zstd_compress.c:6061`).
pub fn ZSTD_initCStream_advanced(
    zcs: &mut ZSTD_CCtx,
    dict: &[u8],
    params: ZSTD_parameters,
    pss: u64,
) -> usize {
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    // for compatibility with older programs relying on this behavior.
    let pledgedSrcSize = if pss == 0 && params.fParams.contentSizeFlag == 0 {
        ZSTD_CONTENTSIZE_UNKNOWN
    } else {
        pss
    };
    let rc = ZSTD_CCtx_reset(zcs, ZSTD_ResetDirective::ZSTD_reset_session_only);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_CCtx_setPledgedSrcSize(zcs, pledgedSrcSize);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_checkCParams(params.cParams);
    if ERR_isError(rc) {
        return rc;
    }
    let _ = ZSTD_CCtxParams_setZstdParams(&mut zcs.requestedParams, &params);
    ZSTD_CCtx_loadDictionary(zcs, dict)
}

/// Port of `ZSTD_initCStream_usingDict` (`zstd_compress.c:6082`).
pub fn ZSTD_initCStream_usingDict(
    zcs: &mut ZSTD_CCtx,
    dict: &[u8],
    compressionLevel: i32,
) -> usize {
    let rc = ZSTD_CCtx_reset(zcs, ZSTD_ResetDirective::ZSTD_reset_session_only);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_CCtx_setParameter(zcs, ZSTD_cParameter::ZSTD_c_compressionLevel, compressionLevel);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_CCtx_loadDictionary(zcs, dict);
    if ERR_isError(rc) {
        return rc;
    }
    0
}

/// Port of `ZSTD_initCStream_srcSize` (`zstd_compress.c:6091`). `pss == 0`
/// means "unknown".
pub fn ZSTD_initCStream_srcSize(zcs: &mut ZSTD_CCtx, compressionLevel: i32, pss: u64) -> usize {
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    let pledgedSrcSize = if pss == 0 { ZSTD_CONTENTSIZE_UNKNOWN } else { pss };
    let rc = ZSTD_CCtx_reset(zcs, ZSTD_ResetDirective::ZSTD_reset_session_only);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_CCtx_refCDict_internal(zcs, None);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_CCtx_setParameter(zcs, ZSTD_cParameter::ZSTD_c_compressionLevel, compressionLevel);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_CCtx_setPledgedSrcSize(zcs, pledgedSrcSize);
    if ERR_isError(rc) {
        return rc;
    }
    0
}

/// Port of `ZSTD_initCStream` (`zstd_compress.c:6107`).
pub fn ZSTD_initCStream(zcs: &mut ZSTD_CCtx, compressionLevel: i32) -> usize {
    let rc = ZSTD_CCtx_reset(zcs, ZSTD_ResetDirective::ZSTD_reset_session_only);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_CCtx_refCDict_internal(zcs, None);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_CCtx_setParameter(zcs, ZSTD_cParameter::ZSTD_c_compressionLevel, compressionLevel);
    if ERR_isError(rc) {
        return rc;
    }
    0
}

/// Port of `ZSTD_nextInputSizeHint` (`zstd_compress.c:6118`).
pub(crate) fn ZSTD_nextInputSizeHint(cctx: &ZSTD_CCtx) -> usize {
    if cctx.appliedParams.inBufferMode == ZSTD_bufferMode_e::ZSTD_bm_stable {
        // Wraps as upstream's when the pending input exceeds a block size
        // applied by an earlier frame.
        return cctx.blockSizeMax.wrapping_sub(cctx.stableIn_notConsumed);
    }
    debug_assert!(cctx.appliedParams.inBufferMode == ZSTD_bufferMode_e::ZSTD_bm_buffered);
    let mut hintInSize = cctx.inBuffTarget - cctx.inBuffPos;
    if hintInSize == 0 {
        hintInSize = cctx.blockSizeMax;
    }
    hintInSize
}

/// Port of `ZSTD_compressStream_generic` (`zstd_compress.c:6127`). Internal
/// function for all `*compressStream*()` variants; returns a hint size for
/// the next input to complete the ongoing block.
///
/// Rust: `ZSTD_outBuffer`/`ZSTD_inBuffer` are `(slice, pos)` pairs. The
/// input is window memory `ZSTD_winMem::Input` (stable input buffers are
/// re-supplied by the caller on every call).
pub(crate) fn ZSTD_compressStream_generic(
    zcs: &mut ZSTD_CCtx,
    output: &mut [u8],
    output_pos: &mut usize,
    input: &[u8],
    input_pos: &mut usize,
    flushMode: ZSTD_EndDirective,
) -> usize {
    use crate::compress::match_state::ZSTD_winMem;
    let iend = input.len();
    let mut ip = *input_pos;
    let oend = output.len();
    let mut op = *output_pos;
    let mut someMoreWork = true;

    // check expectations
    if zcs.appliedParams.inBufferMode == ZSTD_bufferMode_e::ZSTD_bm_stable {
        // Upstream asserts this; Rust refuses (the bytes said to be
        // consumed must be in the buffer the caller passed).
        if *input_pos < zcs.stableIn_notConsumed {
            return ERROR(ErrorCode::StabilityConditionNotRespected);
        }
        // Upstream rewinds the caller's position here, so an error below
        // leaves it at the first byte not compressed yet.
        *input_pos -= zcs.stableIn_notConsumed;
        ip -= zcs.stableIn_notConsumed;
        zcs.stableIn_notConsumed = 0;
    }
    debug_assert!(*input_pos <= input.len());
    debug_assert!(*output_pos <= output.len());

    while someMoreWork {
        match zcs.streamStage {
            ZSTD_cStreamStage::zcss_init => {
                // call ZSTD_initCStream() first!
                return ERROR(ErrorCode::InitMissing);
            }
            ZSTD_cStreamStage::zcss_load => {
                if flushMode == ZSTD_EndDirective::ZSTD_e_end
                    && (oend - op >= ZSTD_compressBound(iend - ip)
                        || zcs.appliedParams.outBufferMode == ZSTD_bufferMode_e::ZSTD_bm_stable)
                    && zcs.inBuffPos == 0
                {
                    // shortcut to compression pass directly into output buffer
                    let cSize = ZSTD_compressEnd_public(
                        zcs,
                        &mut output[op..],
                        ZSTD_src::input(input, ip, iend - ip),
                    );
                    if ERR_isError(cSize) {
                        return cSize;
                    }
                    ip = iend;
                    op += cSize;
                    zcs.frameEnded = 1;
                    ZSTD_CCtx_reset(zcs, ZSTD_ResetDirective::ZSTD_reset_session_only);
                    someMoreWork = false;
                    continue;
                }
                // complete loading into inBuffer in buffered mode
                if zcs.appliedParams.inBufferMode == ZSTD_bufferMode_e::ZSTD_bm_buffered {
                    let toLoad = zcs.inBuffTarget - zcs.inBuffPos;
                    let loaded = crate::common::zstd_internal::ZSTD_limitCopy(
                        &mut zcs.inBuff[zcs.inBuffPos..zcs.inBuffPos + toLoad],
                        &input[ip..iend],
                    );
                    zcs.inBuffPos += loaded;
                    ip += loaded;
                    if flushMode == ZSTD_EndDirective::ZSTD_e_continue
                        && zcs.inBuffPos < zcs.inBuffTarget
                    {
                        // not enough input to fill full block : stop here
                        someMoreWork = false;
                        continue;
                    }
                    if flushMode == ZSTD_EndDirective::ZSTD_e_flush
                        && zcs.inBuffPos == zcs.inToCompress
                    {
                        // empty
                        someMoreWork = false;
                        continue;
                    }
                } else {
                    debug_assert!(
                        zcs.appliedParams.inBufferMode == ZSTD_bufferMode_e::ZSTD_bm_stable
                    );
                    if flushMode == ZSTD_EndDirective::ZSTD_e_continue
                        && iend - ip < zcs.blockSizeMax
                    {
                        // can't compress a full block : stop here
                        zcs.stableIn_notConsumed = iend - ip;
                        ip = iend; // pretend to have consumed input
                        someMoreWork = false;
                        continue;
                    }
                    if flushMode == ZSTD_EndDirective::ZSTD_e_flush && ip == iend {
                        // empty
                        someMoreWork = false;
                        continue;
                    }
                }
                // compress current block (note : this stage cannot be stopped in the middle)
                {
                    let inputBuffered =
                        zcs.appliedParams.inBufferMode == ZSTD_bufferMode_e::ZSTD_bm_buffered;
                    let mut oSize = oend - op;
                    let iSize = if inputBuffered {
                        zcs.inBuffPos - zcs.inToCompress
                    } else {
                        (iend - ip).min(zcs.blockSizeMax)
                    };
                    let toOutput = oSize >= ZSTD_compressBound(iSize)
                        || zcs.appliedParams.outBufferMode == ZSTD_bufferMode_e::ZSTD_bm_stable;
                    // Rust: `cDst` is `op` (output) or `zcs.outBuff` (taken
                    // out of the context while compressing into it).
                    let mut outBuff = if toOutput {
                        Vec::new()
                    } else {
                        oSize = zcs.outBuffSize;
                        core::mem::take(&mut zcs.outBuff)
                    };
                    let cSize;
                    {
                        let cDst: &mut [u8] = if toOutput {
                            &mut output[op..]
                        } else {
                            &mut outBuff[..oSize]
                        };
                        if inputBuffered {
                            let lastBlock = (flushMode == ZSTD_EndDirective::ZSTD_e_end) && ip == iend;
                            let inBuff = core::mem::take(&mut zcs.inBuff);
                            let src =
                                ZSTD_src::inMem(ZSTD_winMem::InBuff, &inBuff, zcs.inToCompress, iSize);
                            cSize = if lastBlock {
                                ZSTD_compressEnd_public(zcs, cDst, src)
                            } else {
                                ZSTD_compressContinue_public(zcs, cDst, src)
                            };
                            zcs.inBuff = inBuff;
                            if ERR_isError(cSize) {
                                if !toOutput {
                                    zcs.outBuff = outBuff;
                                }
                                return cSize;
                            }
                            zcs.frameEnded = lastBlock as u32;
                            // prepare next block
                            zcs.inBuffTarget = zcs.inBuffPos + zcs.blockSizeMax;
                            if zcs.inBuffTarget > zcs.inBuffSize {
                                zcs.inBuffPos = 0;
                                zcs.inBuffTarget = zcs.blockSizeMax;
                            }
                            if !lastBlock {
                                debug_assert!(zcs.inBuffTarget <= zcs.inBuffSize);
                            }
                            zcs.inToCompress = zcs.inBuffPos;
                        } else {
                            // !inputBuffered, hence ZSTD_bm_stable
                            let lastBlock = (flushMode == ZSTD_EndDirective::ZSTD_e_end)
                                && ip + iSize == iend;
                            let src = ZSTD_src::input(input, ip, iSize);
                            cSize = if lastBlock {
                                ZSTD_compressEnd_public(zcs, cDst, src)
                            } else {
                                ZSTD_compressContinue_public(zcs, cDst, src)
                            };
                            // Consume the input prior to error checking to
                            // mirror buffered mode.
                            ip += iSize;
                            if ERR_isError(cSize) {
                                if !toOutput {
                                    zcs.outBuff = outBuff;
                                }
                                return cSize;
                            }
                            zcs.frameEnded = lastBlock as u32;
                            if lastBlock {
                                debug_assert!(ip == iend);
                            }
                        }
                    }
                    if toOutput {
                        // no need to flush
                        op += cSize;
                        if zcs.frameEnded != 0 {
                            someMoreWork = false;
                            ZSTD_CCtx_reset(zcs, ZSTD_ResetDirective::ZSTD_reset_session_only);
                        }
                        continue;
                    }
                    zcs.outBuff = outBuff;
                    zcs.outBuffContentSize = cSize;
                    zcs.outBuffFlushedSize = 0;
                    zcs.streamStage = ZSTD_cStreamStage::zcss_flush; // pass-through to flush stage
                }
                // fall through
                someMoreWork = ZSTD_compressStream_flushStage(zcs, output, &mut op);
            }
            ZSTD_cStreamStage::zcss_flush => {
                someMoreWork = ZSTD_compressStream_flushStage(zcs, output, &mut op);
            }
        }
    }

    *input_pos = ip;
    *output_pos = op;
    if zcs.frameEnded != 0 {
        return 0;
    }
    ZSTD_nextInputSizeHint(zcs)
}

/// Rust: the `zcss_flush` case of `ZSTD_compressStream_generic`, shared by
/// the fall-through from `zcss_load`. Returns `someMoreWork`.
fn ZSTD_compressStream_flushStage(zcs: &mut ZSTD_CCtx, output: &mut [u8], op: &mut usize) -> bool {
    debug_assert!(zcs.appliedParams.outBufferMode == ZSTD_bufferMode_e::ZSTD_bm_buffered);
    let toFlush = zcs.outBuffContentSize - zcs.outBuffFlushedSize;
    let flushed = crate::common::zstd_internal::ZSTD_limitCopy(
        &mut output[*op..],
        &zcs.outBuff[zcs.outBuffFlushedSize..zcs.outBuffFlushedSize + toFlush],
    );
    *op += flushed;
    zcs.outBuffFlushedSize += flushed;
    if toFlush != flushed {
        // flush not fully completed, presumably because dst is too small
        debug_assert!(*op == output.len());
        return false;
    }
    zcs.outBuffContentSize = 0;
    zcs.outBuffFlushedSize = 0;
    if zcs.frameEnded != 0 {
        ZSTD_CCtx_reset(zcs, ZSTD_ResetDirective::ZSTD_reset_session_only);
        return false;
    }
    zcs.streamStage = ZSTD_cStreamStage::zcss_load;
    true
}


/// Port of `ZSTD_nextInputSizeHint_MTorST` (`zstd_compress.c:6315`).
pub(crate) fn ZSTD_nextInputSizeHint_MTorST(cctx: &ZSTD_CCtx) -> usize {
    #[cfg(feature = "mt")]
    if cctx.appliedParams.nbWorkers >= 1 {
        if let Some(mtctx) = cctx.mtctx.as_ref() {
            return crate::compress::zstdmt_compress::ZSTDMT_nextInputSizeHint(mtctx);
        }
    }
    ZSTD_nextInputSizeHint(cctx)
}

/// Port of `ZSTD_compressStream` (`zstd_compress.c:6327`).
pub fn ZSTD_compressStream(
    zcs: &mut ZSTD_CCtx,
    output: &mut [u8],
    output_pos: &mut usize,
    input: &[u8],
    input_pos: &mut usize,
) -> usize {
    let rc = ZSTD_compressStream2(
        zcs,
        output,
        output_pos,
        input,
        input_pos,
        ZSTD_EndDirective::ZSTD_e_continue,
    );
    if ERR_isError(rc) {
        return rc;
    }
    ZSTD_nextInputSizeHint_MTorST(zcs)
}

/// Port of `ZSTD_setBufferExpectations` (`zstd_compress.c:6336`). After a
/// compression call, records the expected input/output buffer; checked at
/// the start of the next call.
fn ZSTD_setBufferExpectations(
    cctx: &mut ZSTD_CCtx,
    output: &[u8],
    output_pos: usize,
    input: Option<(&[u8], usize)>,
) {
    if cctx.appliedParams.inBufferMode == ZSTD_bufferMode_e::ZSTD_bm_stable {
        if let Some((input, pos)) = input {
            cctx.expectedInBuffer = ZSTD_expectedInBuffer {
                src: input.as_ptr() as usize,
                size: input.len(),
                pos,
            };
        }
    }
    if cctx.appliedParams.outBufferMode == ZSTD_bufferMode_e::ZSTD_bm_stable {
        cctx.expectedOutBufferSize = output.len() - output_pos;
    }
}

/// Port of `ZSTD_checkBufferStability` (`zstd_compress.c:6351`).
fn ZSTD_checkBufferStability(
    cctx: &ZSTD_CCtx,
    output: &[u8],
    output_pos: usize,
    input: Option<(&[u8], usize)>,
) -> usize {
    if cctx.appliedParams.inBufferMode == ZSTD_bufferMode_e::ZSTD_bm_stable {
        if let Some((input, pos)) = input {
            let expect = cctx.expectedInBuffer;
            if expect.src != input.as_ptr() as usize || expect.pos != pos {
                return ERROR(ErrorCode::StabilityConditionNotRespected);
            }
        }
    }
    if cctx.appliedParams.outBufferMode == ZSTD_bufferMode_e::ZSTD_bm_stable {
        let outBufferSize = output.len() - output_pos;
        if cctx.expectedOutBufferSize != outBufferSize {
            return ERROR(ErrorCode::StabilityConditionNotRespected);
        }
    }
    0
}

/// Port of `ZSTD_CCtx_init_compressStream2` (`zstd_compress.c:6373`). If
/// `endOp == ZSTD_e_end`, `inSize` becomes pledgedSrcSize.
pub(crate) fn ZSTD_CCtx_init_compressStream2(
    cctx: &mut ZSTD_CCtx,
    endOp: ZSTD_EndDirective,
    inSize: usize,
) -> usize {
    use crate::compress::match_state::{
        ZSTD_resolveBlockSplitterMode, ZSTD_resolveEnableLdm, ZSTD_resolveExternalRepcodeSearch,
        ZSTD_resolveExternalSequenceValidation, ZSTD_resolveMaxBlockSize,
        ZSTD_resolveRowMatchFinderMode,
    };
    let mut params = cctx.requestedParams;
    let rc = ZSTD_initLocalDict(cctx); // Init the local dict if present.
    if ERR_isError(rc) {
        return rc;
    }
    let prefixDict = core::mem::take(&mut cctx.prefixDict); // single usage
    debug_assert!(prefixDict.dict.is_empty() || cctx.cdict.is_none()); // only one can be set
    let cdict = cctx.cdict.clone();
    if let Some(cdict) = cdict.as_ref() {
        if cctx.localDict.cdict.is_none() {
            // Let the cdict's compression level take priority over the
            // requested params. But do not take the cdict's compression
            // level if the "cdict" is actually a localDict generated from
            // ZSTD_initLocalDict().
            params.compressionLevel = cdict.compressionLevel;
        }
    }
    if endOp == ZSTD_EndDirective::ZSTD_e_end {
        // auto-determine pledgedSrcSize (U64 wraps as upstream's does)
        cctx.pledgedSrcSizePlusOne = (inSize as u64).wrapping_add(1);
    }

    {
        let dictSize = if !prefixDict.dict.is_empty() {
            prefixDict.dict.len()
        } else {
            cdict.as_ref().map_or(0, |c| c.dictContent.len())
        };
        let mode = ZSTD_getCParamMode(
            cdict.as_ref(),
            &params,
            cctx.pledgedSrcSizePlusOne.wrapping_sub(1),
        );
        params.cParams = ZSTD_getCParamsFromCCtxParams(
            &params,
            cctx.pledgedSrcSizePlusOne.wrapping_sub(1),
            dictSize,
            mode,
        );
    }

    params.postBlockSplitter =
        ZSTD_resolveBlockSplitterMode(params.postBlockSplitter, &params.cParams);
    params.ldmEnable = ZSTD_resolveEnableLdm(params.ldmEnable, &params.cParams);
    params.ldmParams.enableLdm = params.ldmEnable;
    params.useRowMatchFinder =
        ZSTD_resolveRowMatchFinderMode(params.useRowMatchFinder, &params.cParams);
    params.validateSequences = ZSTD_resolveExternalSequenceValidation(params.validateSequences);
    params.maxBlockSize = ZSTD_resolveMaxBlockSize(params.maxBlockSize);
    params.searchForExternalRepcodes = ZSTD_resolveExternalRepcodeSearch(
        params.searchForExternalRepcodes,
        params.compressionLevel,
    );

    #[cfg(feature = "mt")]
    {
        // If external matchfinder is enabled, make sure to fail before
        // checking job size (for consistency)
        if ZSTD_hasExtSeqProd(&params) && params.nbWorkers >= 1 {
            return ERROR(ErrorCode::ParameterCombinationUnsupported);
        }
        if cctx.pledgedSrcSizePlusOne.wrapping_sub(1)
            <= crate::compress::zstdmt_compress::ZSTDMT_JOBSIZE_MIN as u64
        {
            params.nbWorkers = 0; // do not invoke multi-threading when src size is too small
        }
        if params.nbWorkers > 0 {
            use crate::compress::zstdmt_compress::{
                ZSTDMT_createCCtx_advanced_internal, ZSTDMT_initCStream_internal,
            };
            // mt context creation
            if cctx.mtctx.is_none() {
                let Some(mtctx) = ZSTDMT_createCCtx_advanced_internal(
                    params.nbWorkers as u32,
                    ZSTD_customMem::default(),
                    cctx.threadPoolRef.as_ref(),
                    cctx.rayonThreadPoolRef.as_ref(),
                ) else {
                    return ERROR(ErrorCode::MemoryAllocation);
                };
                cctx.mtctx = Some(mtctx);
            }
            // mt compression
            let rc = ZSTDMT_initCStream_internal(
                cctx.mtctx.as_mut().unwrap(),
                &prefixDict.dict,
                prefixDict.dictContentType,
                cdict.as_ref(),
                params,
                cctx.pledgedSrcSizePlusOne.wrapping_sub(1),
            );
            if ERR_isError(rc) {
                return rc;
            }
            cctx.dictID = cdict.as_ref().map_or(0, |cdict| cdict.dictID);
            cctx.dictContentSize = match cdict.as_ref() {
                Some(cdict) => cdict.dictContent.len(),
                None => prefixDict.dict.len(),
            };
            cctx.consumedSrcSize = 0;
            cctx.producedCSize = 0;
            cctx.streamStage = ZSTD_cStreamStage::zcss_load;
            cctx.appliedParams = params;
            return 0;
        }
    }
    #[cfg(not(feature = "mt"))]
    {
        params.nbWorkers = 0;
    }

    {
        let pledgedSrcSize = cctx.pledgedSrcSizePlusOne.wrapping_sub(1);
        debug_assert!(!ERR_isError(ZSTD_checkCParams(params.cParams)));
        let rc = ZSTD_compressBegin_movedDict(
            cctx,
            prefixDict.dict,
            prefixDict.dictContentType,
            crate::compress::zstd_fast::ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast,
            cdict.as_ref(),
            &params,
            pledgedSrcSize,
            ZSTD_buffered_policy_e::ZSTDb_buffered,
        );
        if ERR_isError(rc) {
            return rc;
        }
        debug_assert!(cctx.appliedParams.nbWorkers == 0);
        cctx.inToCompress = 0;
        cctx.inBuffPos = 0;
        if cctx.appliedParams.inBufferMode == ZSTD_bufferMode_e::ZSTD_bm_buffered {
            // for small input: avoid automatic flush on reaching end of
            // block, since it would require to add a 3-bytes null block to
            // end frame
            cctx.inBuffTarget =
                cctx.blockSizeMax + (cctx.blockSizeMax as u64 == pledgedSrcSize) as usize;
        } else {
            cctx.inBuffTarget = 0;
        }
        cctx.outBuffContentSize = 0;
        cctx.outBuffFlushedSize = 0;
        cctx.streamStage = ZSTD_cStreamStage::zcss_load;
        cctx.frameEnded = 0;
    }
    0
}

/// Port of `ZSTD_compressStream2` (`zstd_compress.c:6471`). Returns a
/// minimum amount of data remaining to be flushed from internal buffers.
///
/// Rust: takes the output and input as `(slice, pos)` (upstream's
/// `ZSTD_outBuffer`/`ZSTD_inBuffer`).
pub fn ZSTD_compressStream2(
    cctx: &mut ZSTD_CCtx,
    output: &mut [u8],
    output_pos: &mut usize,
    input: &[u8],
    input_pos: &mut usize,
    endOp: ZSTD_EndDirective,
) -> usize {
    ZSTD_compressStream2_internal(cctx, output, output_pos, input, input_pos, endOp, true)
}

fn ZSTD_compressStream2_internal(
    cctx: &mut ZSTD_CCtx,
    output: &mut [u8],
    output_pos: &mut usize,
    input: &[u8],
    input_pos: &mut usize,
    endOp: ZSTD_EndDirective,
    inputProvided: bool,
) -> usize {
    use crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX;
    // check conditions
    if *output_pos > output.len() {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    if *input_pos > input.len() {
        return ERROR(ErrorCode::SrcSizeWrong);
    }

    // transparent initialization stage
    if cctx.streamStage == ZSTD_cStreamStage::zcss_init {
        let inputSize = input.len() - *input_pos; // no obligation to start from pos==0
        let totalInputSize = inputSize + cctx.stableIn_notConsumed;
        if cctx.stableIn_notConsumed != 0 {
            // not the first time: check stable source guarantees, including
            // when this call starts compression
            if cctx.requestedParams.inBufferMode != ZSTD_bufferMode_e::ZSTD_bm_stable {
                // disabled while input is pending
                return ERROR(ErrorCode::StabilityConditionNotRespected);
            }
            if input.as_ptr() as usize != cctx.expectedInBuffer.src {
                return ERROR(ErrorCode::StabilityConditionNotRespected);
            }
            if *input_pos != cctx.expectedInBuffer.size {
                return ERROR(ErrorCode::StabilityConditionNotRespected);
            }
        }
        if cctx.requestedParams.inBufferMode == ZSTD_bufferMode_e::ZSTD_bm_stable // input is presumed stable, across invocations
            && endOp == ZSTD_EndDirective::ZSTD_e_continue // no flush requested, more input to come
            && totalInputSize < ZSTD_BLOCKSIZE_MAX
        // not even reached one block yet
        {
            // pretend input was consumed, to give a sense forward progress
            *input_pos = input.len();
            // save stable inBuffer, for later control, and flush/end
            cctx.expectedInBuffer = ZSTD_expectedInBuffer {
                src: input.as_ptr() as usize,
                size: input.len(),
                pos: *input_pos,
            };
            // but actually input wasn't consumed, so keep track of position
            // from where compression shall resume
            cctx.stableIn_notConsumed += inputSize;
            // don't initialize yet, wait for the first block of flush()
            // order, for better parameters adaptation
            return crate::decompress::zstd_decompress::ZSTD_FRAMEHEADERSIZE_MIN(cctx.requestedParams.format); // at least some header to produce
        }
        let rc = ZSTD_CCtx_init_compressStream2(cctx, endOp, totalInputSize);
        if ERR_isError(rc) {
            return rc;
        }
        // Set initial buffer expectations now that we've initialized
        ZSTD_setBufferExpectations(cctx, output, *output_pos, Some((input, *input_pos)));
    }
    // end of transparent initialization stage

    let rc = ZSTD_checkBufferStability(
        cctx, output, *output_pos, inputProvided.then_some((input, *input_pos)),
    );
    if ERR_isError(rc) {
        return rc;
    }
    // compression stage
    #[cfg(feature = "mt")]
    if cctx.appliedParams.nbWorkers > 0 {
        use crate::compress::zstdmt_compress::{
            ZSTDMT_compressStream_generic, ZSTDMT_isFrameEnded,
            ZSTDMT_updateCParams_whileCompressing,
        };
        // Rust: a clone of a context in the middle of a multi-threaded frame
        // has no MT context (the jobs belong to the original), so it cannot
        // continue the frame; the caller has to reset the session.
        if cctx.mtctx.is_none() {
            return ERROR(ErrorCode::StageWrong);
        }
        let mut flushMin;
        // control src size before handing input to workers :
        // once a job is posted, its output can no longer be withheld.
        // Once the frame is ended, remaining input belongs to the next frame.
        if cctx.pledgedSrcSizePlusOne != 0
            && cctx.mtctx.as_ref().map_or(0, |m| ZSTDMT_isFrameEnded(m)) == 0
        {
            let srcSizeIfAllConsumed = cctx
                .consumedSrcSize
                .wrapping_add(cctx.stableIn_notConsumed as u64)
                .wrapping_add((input.len() - *input_pos) as u64);
            if srcSizeIfAllConsumed.wrapping_add(1) > cctx.pledgedSrcSizePlusOne
                || (endOp == ZSTD_EndDirective::ZSTD_e_end
                    && srcSizeIfAllConsumed.wrapping_add(1) != cctx.pledgedSrcSizePlusOne)
            {
                return ERROR(ErrorCode::SrcSizeWrong);
            }
        }
        if cctx.cParamsChanged != 0 {
            let requested = cctx.requestedParams;
            if let Some(mtctx) = cctx.mtctx.as_mut() {
                ZSTDMT_updateCParams_whileCompressing(mtctx, &requested);
            }
            cctx.cParamsChanged = 0;
        }
        if cctx.stableIn_notConsumed != 0 {
            debug_assert!(cctx.appliedParams.inBufferMode == ZSTD_bufferMode_e::ZSTD_bm_stable);
            // some early data was skipped - make it available for consumption
            if *input_pos < cctx.stableIn_notConsumed {
                return ERROR(ErrorCode::StabilityConditionNotRespected);
            }
            *input_pos -= cctx.stableIn_notConsumed;
            cctx.stableIn_notConsumed = 0;
        }
        loop {
            let ipos = *input_pos;
            let opos = *output_pos;
            flushMin = ZSTDMT_compressStream_generic(
                cctx.mtctx.as_mut().unwrap(),
                output,
                output_pos,
                input,
                input_pos,
                endOp,
            );
            cctx.consumedSrcSize += (*input_pos - ipos) as u64;
            cctx.producedCSize += (*output_pos - opos) as u64;
            if ERR_isError(flushMin) || (endOp == ZSTD_EndDirective::ZSTD_e_end && flushMin == 0) {
                // compression completed
                if flushMin == 0 {
                    // src size was controlled before handing input to workers
                    debug_assert!(
                        cctx.pledgedSrcSizePlusOne == 0
                            || cctx.pledgedSrcSizePlusOne == cctx.consumedSrcSize + 1
                    );
                    ZSTD_CCtx_trace(cctx, 0);
                }
                ZSTD_CCtx_reset(cctx, ZSTD_ResetDirective::ZSTD_reset_session_only);
            }
            if ERR_isError(flushMin) {
                return flushMin;
            }

            if endOp == ZSTD_EndDirective::ZSTD_e_continue {
                // We only require some progress with ZSTD_e_continue, not
                // maximal progress. We're done if we've consumed or produced
                // any bytes, or either buffer is full.
                if *input_pos != ipos
                    || *output_pos != opos
                    || *input_pos == input.len()
                    || *output_pos == output.len()
                {
                    break;
                }
            } else {
                // We require maximal progress. We're done when the flush is
                // complete or the output buffer is full.
                if flushMin == 0 || *output_pos == output.len() {
                    break;
                }
            }
        }
        ZSTD_setBufferExpectations(
            cctx, output, *output_pos, inputProvided.then_some((input, *input_pos)),
        );
        return flushMin;
    }
    let rc = ZSTD_compressStream_generic(cctx, output, output_pos, input, input_pos, endOp);
    if ERR_isError(rc) {
        return rc;
    }
    ZSTD_setBufferExpectations(
        cctx, output, *output_pos, inputProvided.then_some((input, *input_pos)),
    );
    cctx.outBuffContentSize - cctx.outBuffFlushedSize // remaining to flush
}

/// Port of `ZSTD_compressStream2_simpleArgs` (`zstd_compress.c:6570`).
pub fn ZSTD_compressStream2_simpleArgs(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    dst_pos: &mut usize,
    src: &[u8],
    src_pos: &mut usize,
    end_op: ZSTD_EndDirective,
) -> usize {
    ZSTD_compressStream2(cctx, dst, dst_pos, src, src_pos, end_op)
}

/// Port of `ZSTD_compress2` (`zstd_compress.c:6592`).
pub fn ZSTD_compress2(cctx: &mut ZSTD_CCtx, dst: &mut [u8], src: &[u8]) -> usize {
    let originalInBufferMode = cctx.requestedParams.inBufferMode;
    let originalOutBufferMode = cctx.requestedParams.outBufferMode;
    ZSTD_CCtx_reset(cctx, ZSTD_ResetDirective::ZSTD_reset_session_only);
    // Enable stable input/output buffers.
    cctx.requestedParams.inBufferMode = ZSTD_bufferMode_e::ZSTD_bm_stable;
    cctx.requestedParams.outBufferMode = ZSTD_bufferMode_e::ZSTD_bm_stable;
    let mut oPos = 0usize;
    let mut iPos = 0usize;
    let result = ZSTD_compressStream2_simpleArgs(
        cctx,
        dst,
        &mut oPos,
        src,
        &mut iPos,
        ZSTD_EndDirective::ZSTD_e_end,
    );
    // Reset to the original values.
    cctx.requestedParams.inBufferMode = originalInBufferMode;
    cctx.requestedParams.outBufferMode = originalOutBufferMode;

    if ERR_isError(result) {
        return result;
    }
    if result != 0 {
        // compression not completed, due to lack of output space
        debug_assert!(oPos == dst.len());
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    debug_assert!(iPos == src.len()); // all input is expected consumed
    oPos
}

/// Port of `inBuffer_forEndFlush` (`zstd_compress.c:8166`).
///
/// Rust divergence: upstream re-reads the stable input buffer recorded by
/// the last call (`expectedInBuffer`), also while input is pending before
/// the frame's parameters are applied. Rust keeps no reference to it, so
/// flush/end without input are only possible when no stable input is
/// pending; otherwise the caller must use `ZSTD_compressStream2` with the
/// same input buffer.
fn ZSTD_compressStream_withoutInput(
    zcs: &mut ZSTD_CCtx,
    output: &mut [u8],
    output_pos: &mut usize,
    endOp: ZSTD_EndDirective,
) -> usize {
    let stable = zcs.streamStage != ZSTD_cStreamStage::zcss_init
        && zcs.appliedParams.inBufferMode == ZSTD_bufferMode_e::ZSTD_bm_stable;
    if zcs.stableIn_notConsumed != 0
        || (stable && endOp == ZSTD_EndDirective::ZSTD_e_end
            && zcs.expectedInBuffer.pos != zcs.expectedInBuffer.size)
    {
        return ERROR(ErrorCode::StabilityConditionNotRespected);
    }
    let mut input_pos = 0;
    let rc = ZSTD_compressStream2_internal(zcs, output, output_pos, &[], &mut input_pos, endOp, false);
    if !ERR_isError(rc) && stable && endOp == ZSTD_EndDirective::ZSTD_e_flush {
        // Upstream flush limits its input descriptor to the consumed prefix.
        zcs.expectedInBuffer.size = zcs.expectedInBuffer.pos;
    }
    rc
}

/// Port of `ZSTD_flushStream` (`zstd_compress.c:8174`). Returns the amount
/// of data remaining to flush.
pub fn ZSTD_flushStream(zcs: &mut ZSTD_CCtx, output: &mut [u8], output_pos: &mut usize) -> usize {
    ZSTD_compressStream_withoutInput(zcs, output, output_pos, ZSTD_EndDirective::ZSTD_e_flush)
}

/// Port of `ZSTD_endStream` (`zstd_compress.c:8181`).
pub fn ZSTD_endStream(zcs: &mut ZSTD_CCtx, output: &mut [u8], output_pos: &mut usize) -> usize {
    use crate::decompress::zstd_decompress_block::ZSTD_blockHeaderSize;
    let remainingToFlush =
        ZSTD_compressStream_withoutInput(zcs, output, output_pos, ZSTD_EndDirective::ZSTD_e_end);
    if ERR_isError(remainingToFlush) {
        return remainingToFlush;
    }
    if zcs.appliedParams.nbWorkers > 0 {
        return remainingToFlush; // minimal estimation
    }
    // single thread mode : attempt to calculate remaining to flush more precisely
    let lastBlockSize = if zcs.frameEnded != 0 {
        0
    } else {
        ZSTD_blockHeaderSize
    };
    let checksumSize = if zcs.frameEnded != 0 {
        0
    } else {
        zcs.appliedParams.fParams.checksumFlag as usize * 4
    };
    remainingToFlush + lastBlockSize + checksumSize
}

/// Port of `ZSTD_LLcode`. Maps a literal length to its FSE-table
/// symbol code. For `litLength <= 63` we index a 64-entry lookup table;
/// for larger values we use `highbit32 + 19`.
#[inline]
pub fn ZSTD_LLcode(litLength: u32) -> u32 {
    const LL_CODE: [u8; 64] = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20,
        20, 20, 20, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 22, 23, 23, 23, 23, 23, 23, 23, 23,
        24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24,
    ];
    const LL_DELTA: u32 = 19;
    if litLength > 63 {
        ZSTD_highbit32(litLength) + LL_DELTA
    } else {
        LL_CODE[litLength as usize] as u32
    }
}

/// Port of `ZSTD_MLcode`. `mlBase` = matchLength - MINMATCH.
#[inline]
pub fn ZSTD_MLcode(mlBase: u32) -> u32 {
    const ML_CODE: [u8; 128] = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        25, 26, 27, 28, 29, 30, 31, 32, 32, 33, 33, 34, 34, 35, 35, 36, 36, 36, 36, 37, 37, 37, 37,
        38, 38, 38, 38, 38, 38, 38, 38, 39, 39, 39, 39, 39, 39, 39, 39, 40, 40, 40, 40, 40, 40, 40,
        40, 40, 40, 40, 40, 40, 40, 40, 40, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41,
        41, 41, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42,
        42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42,
    ];
    const ML_DELTA: u32 = 36;
    if mlBase > 127 {
        ZSTD_highbit32(mlBase) + ML_DELTA
    } else {
        ML_CODE[mlBase as usize] as u32
    }
}

/// Port of `ZSTD_seqToCodes`. Converts the SeqStore's sequences into
/// the three per-sequence code tables (llCode / ofCode / mlCode) in
/// place. Sets `MaxLL` / `MaxML` at the `longLengthPos` when the
/// store flagged a long-length overflow. Returns 1 if any offCode
/// crosses the 32-bit long-offset threshold (always 0 on 64-bit
/// targets, matching upstream's assert).
pub fn ZSTD_seqToCodes(seqStore: &mut SeqStore_t) -> i32 {
    let nbSeq = seqStore.sequences.len();
    seqStore.llCode.resize(nbSeq, 0);
    seqStore.ofCode.resize(nbSeq, 0);
    seqStore.mlCode.resize(nbSeq, 0);

    let mut longOffsets = 0i32;
    // Iterate the four arrays together (no bounds check per store).
    let codes = seqStore
        .llCode
        .iter_mut()
        .zip(seqStore.ofCode.iter_mut())
        .zip(seqStore.mlCode.iter_mut());
    for (seq, ((llCode, ofCodeOut), mlCode)) in seqStore.sequences.iter().zip(codes) {
        // `| 1` changes nothing for `offBase >= 1` and keeps the code <= 31
        // (MaxOff) for any value: `ZSTD_encodeSequences` relies on that.
        let ofCode = ZSTD_highbit32(seq.offBase | 1);
        *llCode = ZSTD_LLcode(seq.litLength as u32) as u8;
        *ofCodeOut = ofCode as u8;
        *mlCode = ZSTD_MLcode(seq.mlBase as u32) as u8;
        debug_assert!(!(MEM_64bits() != 0 && ofCode >= STREAM_ACCUMULATOR_MIN()));
        if MEM_32bits() != 0 && ofCode >= STREAM_ACCUMULATOR_MIN() {
            longOffsets = 1;
        }
    }
    if seqStore.longLengthType != ZSTD_longLengthType_e::ZSTD_llt_none {
        // Rust-only guard below; chunks clear an out-of-range marker (S98).
        debug_assert!((seqStore.longLengthPos as usize) < nbSeq);
    }
    if seqStore.longLengthType == ZSTD_longLengthType_e::ZSTD_llt_literalLength {
        if (seqStore.longLengthPos as usize) < nbSeq {
            seqStore.llCode[seqStore.longLengthPos as usize] = MaxLL as u8;
        }
    }
    if seqStore.longLengthType == ZSTD_longLengthType_e::ZSTD_llt_matchLength {
        if (seqStore.longLengthPos as usize) < nbSeq {
            seqStore.mlCode[seqStore.longLengthPos as usize] = MaxML as u8;
        }
    }
    longOffsets
}

/// Port of `ZSTD_createCCtx`. Returns an empty context — all heap
/// allocations happen lazily on the first `ZSTD_compressCCtx` call.
pub fn ZSTD_createCCtx() -> Option<Box<ZSTD_CCtx>> {
    ZSTD_createCCtx_advanced(ZSTD_customMem::default())
}

/// Port of `ZSTD_freeCCtx`. Drop the context; Rust's `Box` handles
/// deallocation. Returns 0 (upstream returns 0 on success).
pub fn ZSTD_freeCCtx(cctx: Option<Box<ZSTD_CCtx>>) -> usize {
    if let Some(cctx) = cctx {
        let customMem = cctx.customMem;
        ZSTD_customFreeBox(cctx, customMem);
    }
    0
}

/// Port of `ZSTD_bounds`. Returned by `ZSTD_cParam_getBounds` /
/// `ZSTD_dParam_getBounds`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZSTD_bounds {
    /// Error code (0 = success).
    pub error: usize,
    /// Lower bound (inclusive).
    pub lowerBound: i32,
    /// Upper bound (inclusive).
    pub upperBound: i32,
}

/// Port of `ZSTD_cParam_getBounds`. Returns the valid range for a
/// compression parameter.
pub fn ZSTD_cParam_getBounds(param: ZSTD_cParameter) -> ZSTD_bounds {
    let mut bounds = ZSTD_bounds {
        error: 0,
        lowerBound: 0,
        upperBound: 0,
    };

    match param {
        ZSTD_cParameter::ZSTD_c_compressionLevel => {
            bounds.lowerBound = ZSTD_minCLevel();
            bounds.upperBound = ZSTD_maxCLevel();
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_windowLog => {
            bounds.lowerBound = ZSTD_WINDOWLOG_MIN as i32;
            bounds.upperBound = ZSTD_WINDOWLOG_MAX() as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_hashLog => {
            bounds.lowerBound = crate::compress::zstd_ldm::ZSTD_HASHLOG_MIN as i32;
            bounds.upperBound = crate::compress::zstd_ldm::ZSTD_HASHLOG_MAX as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_chainLog => {
            bounds.lowerBound = ZSTD_CHAINLOG_MIN as i32;
            bounds.upperBound = ZSTD_CHAINLOG_MAX() as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_searchLog => {
            bounds.lowerBound = ZSTD_SEARCHLOG_MIN as i32;
            bounds.upperBound = ZSTD_SEARCHLOG_MAX() as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_minMatch => {
            bounds.lowerBound = ZSTD_MINMATCH_MIN as i32;
            bounds.upperBound = ZSTD_MINMATCH_MAX as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_targetLength => {
            bounds.lowerBound = ZSTD_TARGETLENGTH_MIN as i32;
            bounds.upperBound = ZSTD_TARGETLENGTH_MAX as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_strategy => {
            bounds.lowerBound = ZSTD_STRATEGY_MIN as i32;
            bounds.upperBound = ZSTD_STRATEGY_MAX as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_targetCBlockSize => {
            bounds.lowerBound = ZSTD_TARGETCBLOCKSIZE_MIN as i32;
            bounds.upperBound = ZSTD_TARGETCBLOCKSIZE_MAX as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_enableLongDistanceMatching
        | ZSTD_cParameter::ZSTD_c_literalCompressionMode
        | ZSTD_cParameter::ZSTD_c_splitAfterSequences
        | ZSTD_cParameter::ZSTD_c_useRowMatchFinder
        | ZSTD_cParameter::ZSTD_c_prefetchCDictTables
        | ZSTD_cParameter::ZSTD_c_repcodeResolution => {
            use crate::compress::zstd_ldm::ZSTD_ParamSwitch_e;
            bounds.lowerBound = ZSTD_ParamSwitch_e::ZSTD_ps_auto as i32;
            bounds.upperBound = ZSTD_ParamSwitch_e::ZSTD_ps_disable as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_ldmHashLog => {
            bounds.lowerBound = ZSTD_LDM_HASHLOG_MIN as i32;
            bounds.upperBound = ZSTD_LDM_HASHLOG_MAX as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_ldmMinMatch => {
            bounds.lowerBound = ZSTD_LDM_MINMATCH_MIN as i32;
            bounds.upperBound = ZSTD_LDM_MINMATCH_MAX as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_ldmBucketSizeLog => {
            bounds.lowerBound = ZSTD_LDM_BUCKETSIZELOG_MIN as i32;
            bounds.upperBound = crate::compress::zstd_ldm::ZSTD_LDM_BUCKETSIZELOG_MAX as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_ldmHashRateLog => {
            bounds.lowerBound = ZSTD_LDM_HASHRATELOG_MIN as i32;
            bounds.upperBound = ZSTD_LDM_HASHRATELOG_MAX() as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_checksumFlag => {
            bounds.lowerBound = 0;
            bounds.upperBound = 1;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_contentSizeFlag => {
            bounds.lowerBound = 0;
            bounds.upperBound = 1;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_dictIDFlag => {
            bounds.lowerBound = 0;
            bounds.upperBound = 1;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_format => {
            use crate::decompress::zstd_decompress::ZSTD_format_e;
            bounds.lowerBound = ZSTD_format_e::ZSTD_f_zstd1 as i32;
            bounds.upperBound = ZSTD_format_e::ZSTD_f_zstd1_magicless as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_nbWorkers => {
            bounds.lowerBound = 0;
            bounds.upperBound = {
                #[cfg(feature = "mt")]
                {
                    crate::compress::zstdmt_compress::ZSTDMT_NBWORKERS_MAX as i32
                }
                #[cfg(not(feature = "mt"))]
                {
                    0
                }
            };
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_rsyncable
        | ZSTD_cParameter::ZSTD_c_forceMaxWindow
        | ZSTD_cParameter::ZSTD_c_enableDedicatedDictSearch
        | ZSTD_cParameter::ZSTD_c_deterministicRefPrefix
        | ZSTD_cParameter::ZSTD_c_validateSequences
        | ZSTD_cParameter::ZSTD_c_enableSeqProducerFallback => {
            bounds.lowerBound = 0;
            bounds.upperBound = 1;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_forceAttachDict => {
            bounds.lowerBound = ZSTD_dictAttachPref_e::ZSTD_dictDefaultAttach as i32;
            bounds.upperBound = ZSTD_dictAttachPref_e::ZSTD_dictForceLoad as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_stableInBuffer | ZSTD_cParameter::ZSTD_c_stableOutBuffer => {
            bounds.lowerBound = ZSTD_bufferMode_e::ZSTD_bm_buffered as i32;
            bounds.upperBound = ZSTD_bufferMode_e::ZSTD_bm_stable as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_blockDelimiters => {
            bounds.lowerBound = ZSTD_SequenceFormat_e::ZSTD_sf_noBlockDelimiters as i32;
            bounds.upperBound = ZSTD_SequenceFormat_e::ZSTD_sf_explicitBlockDelimiters as i32;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_blockSplitterLevel => {
            bounds.lowerBound = 0;
            bounds.upperBound = 6;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_jobSize => {
            bounds.lowerBound = 0;
            bounds.upperBound = {
                #[cfg(feature = "mt")]
                {
                    crate::compress::zstdmt_compress::ZSTDMT_JOBSIZE_MAX as i32
                }
                #[cfg(not(feature = "mt"))]
                {
                    0
                }
            };
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_overlapLog => {
            bounds.lowerBound = 0;
            bounds.upperBound = {
                #[cfg(feature = "mt")]
                {
                    9
                }
                #[cfg(not(feature = "mt"))]
                {
                    0
                }
            };
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_srcSizeHint => {
            bounds.lowerBound = ZSTD_SRCSIZEHINT_MIN;
            bounds.upperBound = ZSTD_SRCSIZEHINT_MAX;
            return bounds;
        }
        ZSTD_cParameter::ZSTD_c_maxBlockSize => {
            bounds.lowerBound = ZSTD_BLOCKSIZE_MAX_MIN as i32;
            bounds.upperBound = ZSTD_BLOCKSIZE_MAX as i32;
            return bounds;
        }
    }
}

/// Port of `ZSTD_WINDOWLOG_MAX`. Compile-time constant in upstream
/// via `sizeof(size_t) == 4 ? 30 : 31`. Rust port follows suit.
pub const fn ZSTD_WINDOWLOG_MAX() -> u32 {
    if crate::common::mem::MEM_32bits() != 0 {
        30
    } else {
        31
    }
}

/// Re-export of `crate::decompress::zstd_decompress::ZSTD_WINDOWLOG_ABSOLUTEMIN`
/// — same upstream constant, previously duplicated on both sides.
pub use crate::decompress::zstd_decompress::ZSTD_WINDOWLOG_ABSOLUTEMIN;

/// Upstream `ZSTD_WINDOWLOG_MIN` (`zstd.h:1266`). Minimum windowLog
/// accepted by `ZSTD_c_windowLog` — below this the compressor rejects
/// the param.
pub const ZSTD_WINDOWLOG_MIN: u32 = 10;

/// Upstream `ZSTD_CHAINLOG_MAX_32` / `ZSTD_CHAINLOG_MAX_64`
/// (`zstd.h:1269-1270`). Max chain-table log, differs by target
/// width.
pub const ZSTD_CHAINLOG_MAX_32: u32 = 29;
pub const ZSTD_CHAINLOG_MAX_64: u32 = 30;

/// Upstream `ZSTD_CHAINLOG_MAX`. Resolved at runtime against the
/// current pointer width.
pub const fn ZSTD_CHAINLOG_MAX() -> u32 {
    if crate::common::mem::MEM_32bits() != 0 {
        ZSTD_CHAINLOG_MAX_32
    } else {
        ZSTD_CHAINLOG_MAX_64
    }
}

/// Upstream `ZSTD_CHAINLOG_MIN` (= `ZSTD_HASHLOG_MIN`).
pub const ZSTD_CHAINLOG_MIN: u32 = 6;

/// Upstream `ZSTD_SEARCHLOG_MAX` — `windowLogMax - 1`.
pub const fn ZSTD_SEARCHLOG_MAX() -> u32 {
    ZSTD_WINDOWLOG_MAX() - 1
}

/// Upstream `ZSTD_SEARCHLOG_MIN`.
pub const ZSTD_SEARCHLOG_MIN: u32 = 1;

/// Upstream `ZSTD_MINMATCH_MIN` / `ZSTD_MINMATCH_MAX` (`zstd.h:1275-76`).
pub const ZSTD_MINMATCH_MIN: u32 = 3;
pub const ZSTD_MINMATCH_MAX: u32 = 7;

/// Upstream `ZSTD_TARGETLENGTH_MIN` / `ZSTD_TARGETLENGTH_MAX`
/// (`zstd.h:1277-78`).
pub const ZSTD_TARGETLENGTH_MIN: u32 = 0;
pub const ZSTD_TARGETLENGTH_MAX: u32 =
    crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX as u32;

/// Upstream `ZSTD_STRATEGY_MIN` / `MAX` (`zstd.h:1279-80`).
pub const ZSTD_STRATEGY_MIN: u32 = 1; // ZSTD_fast
pub const ZSTD_STRATEGY_MAX: u32 = 9; // ZSTD_btultra2

/// Upstream `ZSTD_BLOCKSIZE_MAX_MIN` (`zstd.h:1281`). Smallest valid
/// `maxBlockSize` param — below this, `ZSTD_compressBound` becomes
/// inaccurate.
pub const ZSTD_BLOCKSIZE_MAX_MIN: usize = 1 << 10;

/// Upstream `ZSTD_OVERLAPLOG_MIN` / `MAX` (`zstd.h:1284-85`). Controls
/// the LDM `overlapLog` param — overlap size between MT worker jobs.
pub const ZSTD_OVERLAPLOG_MIN: u32 = 0;
pub const ZSTD_OVERLAPLOG_MAX: u32 = 9;

/// Upstream `ZSTD_LDM_HASHLOG_MIN` / `MAX` (`zstd.h`). The minimum is
/// `ZSTD_HASHLOG_MIN`. The maximum is `ZSTD_HASHLOG_MAX_64` on 64-bit and
/// `ZSTD_LDM_HASHLOG_MAX_32` on 32-bit (S185): `(1 << 29) *
/// sizeof(ldmEntry_t)` does not fit in a 32-bit `size_t`.
pub const ZSTD_LDM_HASHLOG_MIN: u32 = 6; // ZSTD_HASHLOG_MIN
pub const ZSTD_LDM_HASHLOG_MAX_32: u32 = 28;
pub const ZSTD_LDM_HASHLOG_MAX: u32 = if crate::common::mem::MEM_32bits() != 0 {
    ZSTD_LDM_HASHLOG_MAX_32
} else {
    crate::compress::zstd_ldm::ZSTD_HASHLOG_MAX_64
};

/// Upstream `ZSTD_LDM_MINMATCH_MIN` / `MAX` (`zstd.h:1297-98`).
pub const ZSTD_LDM_MINMATCH_MIN: u32 = 4;
pub const ZSTD_LDM_MINMATCH_MAX: u32 = 4096;

/// Upstream `ZSTD_LDM_BUCKETSIZELOG_MIN` (`zstd.h:1299`).
pub const ZSTD_LDM_BUCKETSIZELOG_MIN: u32 = 1;

/// Upstream `ZSTD_LDM_HASHRATELOG_MIN` / `MAX` (`zstd.h:1301-02`).
pub const ZSTD_LDM_HASHRATELOG_MIN: u32 = 0;
pub const fn ZSTD_LDM_HASHRATELOG_MAX() -> u32 {
    use crate::compress::zstd_ldm::ZSTD_HASHLOG_MIN;
    ZSTD_WINDOWLOG_MAX() - ZSTD_HASHLOG_MIN
}

/// Upstream `ZSTD_TARGETCBLOCKSIZE_MIN` / `MAX` (`zstd.h:1305-06`).
/// Target per-block compressed size for the block splitter; 1340
/// fits an Ethernet/wifi/4G transport frame.
pub const ZSTD_TARGETCBLOCKSIZE_MIN: u32 = 1340;
pub const ZSTD_TARGETCBLOCKSIZE_MAX: u32 =
    crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX as u32;

/// Port of `cmpgtz_any_s8`.
///
/// Upstream uses SVE predicates; the Rust scalar fallback answers the
/// same question for a plain byte slice.
pub fn cmpgtz_any_s8(bytes: &[i8]) -> i32 {
    bytes.iter().any(|&b| b > 0) as i32
}

/// Upstream `ZSTD_SRCSIZEHINT_MIN` / `MAX` (`zstd.h:1307-08`).
pub const ZSTD_SRCSIZEHINT_MIN: i32 = 0;
pub const ZSTD_SRCSIZEHINT_MAX: i32 = i32::MAX;

/// Port of `ZSTD_cycleLog`. The btlazy2 family stores 2 chains per
/// `chainLog` entry (left + right), so its effective cycle length is
/// `chainLog - 1`. Other strategies use the full chainLog.
#[inline]
pub fn ZSTD_cycleLog(hashLog: u32, strat: u32) -> u32 {
    // ZSTD_btlazy2 = 6.
    let btScale: u32 = if strat >= 6 { 1 } else { 0 };
    hashLog - btScale
}

/// Port of `ZSTD_checkCParams`. Validates every cParam field against
/// the upstream-documented bounds. Returns 0 on success, or a zstd
/// error code when any field is out of range. Like upstream, every
/// field is checked through `ZSTD_cParam_getBounds()`.
pub fn ZSTD_checkCParams(
    cParams: crate::compress::match_state::ZSTD_compressionParameters,
) -> usize {
    use crate::common::error::{ErrorCode, ERROR};

    let check_bound = |param: ZSTD_cParameter, value: i32| -> usize {
        let bounds = ZSTD_cParam_getBounds(param);
        if ERR_isError(bounds.error) {
            return bounds.error;
        }
        if value < bounds.lowerBound || value > bounds.upperBound {
            return ERROR(ErrorCode::ParameterOutOfBound);
        }
        0
    };

    let rc = check_bound(ZSTD_cParameter::ZSTD_c_windowLog, cParams.windowLog as i32);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = check_bound(ZSTD_cParameter::ZSTD_c_chainLog, cParams.chainLog as i32);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = check_bound(ZSTD_cParameter::ZSTD_c_hashLog, cParams.hashLog as i32);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = check_bound(ZSTD_cParameter::ZSTD_c_searchLog, cParams.searchLog as i32);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = check_bound(ZSTD_cParameter::ZSTD_c_minMatch, cParams.minMatch as i32);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = check_bound(
        ZSTD_cParameter::ZSTD_c_targetLength,
        cParams.targetLength as i32,
    );
    if ERR_isError(rc) {
        return rc;
    }
    let rc = check_bound(ZSTD_cParameter::ZSTD_c_strategy, cParams.strategy as i32);
    if ERR_isError(rc) {
        return rc;
    }
    0
}

/// Port of `ZSTD_clampCParams`. Clamps each compression field through
/// the same `ZSTD_cParam_getBounds()` ranges that
/// `ZSTD_checkCParams()` validates against.
fn ZSTD_clampCParams(
    mut cPar: crate::compress::match_state::ZSTD_compressionParameters,
) -> crate::compress::match_state::ZSTD_compressionParameters {
    fn clamp_field(param: ZSTD_cParameter, value: &mut u32) {
        let mut signed = *value as i32;
        let rc = ZSTD_cParam_clampBounds(param, &mut signed);
        debug_assert!(!ERR_isError(rc));
        *value = signed as u32;
    }

    clamp_field(ZSTD_cParameter::ZSTD_c_windowLog, &mut cPar.windowLog);
    clamp_field(ZSTD_cParameter::ZSTD_c_chainLog, &mut cPar.chainLog);
    clamp_field(ZSTD_cParameter::ZSTD_c_hashLog, &mut cPar.hashLog);
    clamp_field(ZSTD_cParameter::ZSTD_c_searchLog, &mut cPar.searchLog);
    clamp_field(ZSTD_cParameter::ZSTD_c_minMatch, &mut cPar.minMatch);
    clamp_field(ZSTD_cParameter::ZSTD_c_targetLength, &mut cPar.targetLength);
    clamp_field(ZSTD_cParameter::ZSTD_c_strategy, &mut cPar.strategy);
    cPar
}

/// Port of `ZSTD_adjustCParams`. Public wrapper around
/// `ZSTD_adjustCParams_internal`. Upstream first clamps the cParams
/// via `ZSTD_clampCParams`; the Rust port now does the same through
/// the shared bounds table instead of hand-coded per-field limits.
pub fn ZSTD_adjustCParams(
    cPar: crate::compress::match_state::ZSTD_compressionParameters,
    srcSize: u64,
    dictSize: u64,
) -> crate::compress::match_state::ZSTD_compressionParameters {
    use crate::compress::zstd_ldm::ZSTD_ParamSwitch_e;
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;

    let cPar = ZSTD_clampCParams(cPar);
    // Upstream treats 0 as "unknown" here, not as an empty source.
    let srcSize = if srcSize == 0 { ZSTD_CONTENTSIZE_UNKNOWN } else { srcSize };
    ZSTD_adjustCParams_internal(
        cPar,
        srcSize,
        dictSize,
        ZSTD_CParamMode_e::ZSTD_cpm_unknown,
        ZSTD_ParamSwitch_e::ZSTD_ps_auto,
    )
}

/// Port of `ZSTD_adjustCParams_internal`. Shrinks windowLog / hashLog
/// / chainLog so they're right-sized for the actual data volume —
/// big caps waste allocation time on tiny inputs, and the hash
/// family can't span more than 32 bits of state total.
///
/// Upstream's `ZSTD_EXCLUDE_*` compile-time strategy-cascade block is
/// skipped here; we never define those exclusion macros.
pub fn ZSTD_adjustCParams_internal(
    mut cPar: crate::compress::match_state::ZSTD_compressionParameters,
    mut srcSize: u64,
    mut dictSize: u64,
    mode: ZSTD_CParamMode_e,
    mut useRowMatchFinder: crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
) -> crate::compress::match_state::ZSTD_compressionParameters {
    use crate::common::bits::ZSTD_highbit32;
    use crate::compress::match_state::{ZSTD_CDictIndicesAreTagged, ZSTD_SHORT_CACHE_TAG_BITS};
    use crate::compress::zstd_ldm::{ZSTD_ParamSwitch_e, ZSTD_HASHLOG_MIN};
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;

    const MIN_SRC_SIZE: u64 = 513; // (1<<9) + 1
    let max_wlog = ZSTD_WINDOWLOG_MAX();
    let maxWindowResize: u64 = 1u64 << (max_wlog - 1);

    match mode {
        ZSTD_CParamMode_e::ZSTD_cpm_unknown | ZSTD_CParamMode_e::ZSTD_cpm_noAttachDict => {}
        ZSTD_CParamMode_e::ZSTD_cpm_createCDict => {
            if dictSize != 0 && srcSize == ZSTD_CONTENTSIZE_UNKNOWN {
                srcSize = MIN_SRC_SIZE;
            }
        }
        ZSTD_CParamMode_e::ZSTD_cpm_attachDict => {
            dictSize = 0;
        }
    }

    // Resize windowLog if total input fits comfortably.
    if srcSize <= maxWindowResize && dictSize <= maxWindowResize {
        let tSize = srcSize.wrapping_add(dictSize) as u32;
        let hashSizeMin: u32 = 1u32 << ZSTD_HASHLOG_MIN;
        let srcLog = if tSize < hashSizeMin {
            ZSTD_HASHLOG_MIN
        } else {
            ZSTD_highbit32(tSize - 1) + 1
        };
        if cPar.windowLog > srcLog {
            cPar.windowLog = srcLog;
        }
    }

    if srcSize != ZSTD_CONTENTSIZE_UNKNOWN {
        let dictAndWindowLog = ZSTD_dictAndWindowLog(cPar.windowLog, srcSize, dictSize);
        let cycleLog = ZSTD_cycleLog(cPar.chainLog, cPar.strategy);
        if cPar.hashLog > dictAndWindowLog + 1 {
            cPar.hashLog = dictAndWindowLog + 1;
        }
        if cycleLog > dictAndWindowLog {
            cPar.chainLog -= cycleLog - dictAndWindowLog;
        }
    }

    if cPar.windowLog < ZSTD_WINDOWLOG_ABSOLUTEMIN {
        cPar.windowLog = ZSTD_WINDOWLOG_ABSOLUTEMIN;
    }

    // Tag-bit budget: fast/dfast CDicts pack an 8-bit tag into
    // hashTable entries, so hashLog + chainLog must leave 8 bits free.
    if mode == ZSTD_CParamMode_e::ZSTD_cpm_createCDict && ZSTD_CDictIndicesAreTagged(&cPar) {
        let maxShortCacheHashLog = 32 - ZSTD_SHORT_CACHE_TAG_BITS;
        if cPar.hashLog > maxShortCacheHashLog {
            cPar.hashLog = maxShortCacheHashLog;
        }
        if cPar.chainLog > maxShortCacheHashLog {
            cPar.chainLog = maxShortCacheHashLog;
        }
    }

    // Row match finder default: conservatively assume enabled so we
    // shrink hashLog preemptively.
    if useRowMatchFinder == ZSTD_ParamSwitch_e::ZSTD_ps_auto {
        useRowMatchFinder = ZSTD_ParamSwitch_e::ZSTD_ps_enable;
    }
    /* We can't hash more than 32-bits in total. So that means that we require:
     * (hashLog - rowLog + 8) <= 32
     */
    if crate::compress::match_state::ZSTD_rowMatchFinderUsed(cPar.strategy, useRowMatchFinder) {
        let rowLog = cPar.searchLog.clamp(4, 6);
        let maxRowHashLog = 32 - crate::compress::zstd_lazy::ZSTD_ROW_HASH_TAG_BITS;
        let maxHashLog = maxRowHashLog + rowLog;
        // Upstream asserts `hashLog >= rowLog`; only invalid parameters
        // (hashLog below ZSTD_HASHLOG_MIN) break it, and those are
        // rejected by `ZSTD_checkCParams` before tables are built.
        if cPar.hashLog > maxHashLog {
            cPar.hashLog = maxHashLog;
        }
    }

    cPar
}

/// Port of `ZSTD_dictAndWindowLog`. Picks the smallest windowLog
/// that covers both the dict and the (known) src, capped at
/// `ZSTD_WINDOWLOG_MAX`. No-op when there's no dict.
pub fn ZSTD_dictAndWindowLog(windowLog: u32, srcSize: u64, dictSize: u64) -> u32 {
    if dictSize == 0 {
        return windowLog;
    }
    let max_wlog = ZSTD_WINDOWLOG_MAX();
    debug_assert!(windowLog <= max_wlog);
    let maxWindowSize: u64 = 1u64 << max_wlog;
    let windowSize: u64 = 1u64 << windowLog;
    // U64 arithmetic wraps as upstream's does.
    let dictAndWindowSize = dictSize.wrapping_add(windowSize);
    if windowSize >= dictSize.wrapping_add(srcSize) {
        windowLog
    } else if dictAndWindowSize >= maxWindowSize {
        max_wlog
    } else {
        // highbit32((u32)(dictAndWindowSize - 1)) + 1
        crate::common::bits::ZSTD_highbit32((dictAndWindowSize.wrapping_sub(1)) as u32) + 1
    }
}

/// Port of `ZSTD_cParam_clampBounds`. Clamps `*value` into the param's
/// valid range, returning 0 on success or a zstd error code on
/// `ZSTD_cParam_getBounds` failure.
pub fn ZSTD_cParam_clampBounds(cParam: ZSTD_cParameter, value: &mut i32) -> usize {
    let bounds = ZSTD_cParam_getBounds(cParam);
    if crate::common::error::ERR_isError(bounds.error) {
        return bounds.error;
    }
    if *value < bounds.lowerBound {
        *value = bounds.lowerBound;
    }
    if *value > bounds.upperBound {
        *value = bounds.upperBound;
    }
    0
}

/// Port of `ZSTD_maxNbSeq`. Upper bound on the number of sequences a
/// block of `blockSize` bytes can emit, given `minMatch` and whether
/// an external sequence producer is active.
#[inline]
pub fn ZSTD_maxNbSeq(blockSize: usize, minMatch: u32, useSequenceProducer: bool) -> usize {
    let divider = if minMatch == 3 || useSequenceProducer {
        3
    } else {
        4
    };
    blockSize / divider
}

/// Port of `ZSTD_CParamMode_e`. Tells cParam selection helpers how to
/// weigh `dictSize` vs. `srcSize` when picking a row from the default
/// cParam tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZSTD_CParamMode_e {
    /// Regular or extDict compression — both sizes count.
    #[default]
    ZSTD_cpm_noAttachDict = 0,
    /// dictMatchState / dedicatedDictSearch — only srcSize counts.
    ZSTD_cpm_attachDict = 1,
    /// Creating a CDict — both sizes count (like noAttachDict).
    ZSTD_cpm_createCDict = 2,
    /// Public `getCParams` / `getParams` / `adjustParams` — treat as
    /// legacy (both sizes count).
    ZSTD_cpm_unknown = 3,
}

/// Port of `ZSTD_getCParamRowSize`. Combines `srcSizeHint` and
/// `dictSize` into a single "effective size" used to pick a tableID
/// for the default-cParams lookup.
///
/// `attachDict` mode disables `dictSize` accumulation since the dict
/// is attached rather than copied into the stream.
pub fn ZSTD_getCParamRowSize(srcSizeHint: u64, dictSize: usize, mode: ZSTD_CParamMode_e) -> u64 {
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    let effectiveDictSize = if mode == ZSTD_CParamMode_e::ZSTD_cpm_attachDict {
        0
    } else {
        dictSize
    };
    let unknown = srcSizeHint == ZSTD_CONTENTSIZE_UNKNOWN;
    let addedSize: u64 = if unknown && effectiveDictSize > 0 {
        500
    } else {
        0
    };
    if unknown && effectiveDictSize == 0 {
        ZSTD_CONTENTSIZE_UNKNOWN
    } else {
        // Upstream relies on U64 wrap when `srcSizeHint ==
        // ZSTD_CONTENTSIZE_UNKNOWN` and `dictSize > 0`; reproduce
        // with `wrapping_add` so rSize ends up as a tiny value
        // (→ smallest tableID), matching upstream's behavior exactly.
        srcSizeHint
            .wrapping_add(effectiveDictSize as u64)
            .wrapping_add(addedSize)
    }
}

/// Upstream `ZSTD_LAZY_DDSS_BUCKET_LOG`. DDSS hash bucket holds
/// `2^LOG` entries rather than a single index, letting the DDS search
/// scan more candidates per probe.
pub const ZSTD_LAZY_DDSS_BUCKET_LOG: u32 = 2;

/// Port of `ZSTD_dedicatedDictSearch_getCParams` (`zstd_compress.c:8204`).
/// Produces cParams for a CDict being created with the Dedicated
/// Dictionary Search strategy: derives baseline cParams via
/// `ZSTD_getCParams` (cpm_createCDict mode is folded into our
/// `ZSTD_getCParams` via its dictSize handling), then inflates
/// `hashLog` by `ZSTD_LAZY_DDSS_BUCKET_LOG` for lazy-family
/// strategies (greedy/lazy/lazy2). Fast/dfast and bt-family
/// strategies pass through unchanged.
pub fn ZSTD_dedicatedDictSearch_getCParams(
    compressionLevel: i32,
    dictSize: usize,
) -> crate::compress::match_state::ZSTD_compressionParameters {
    use crate::compress::zstd_compress_sequences::{ZSTD_greedy, ZSTD_lazy, ZSTD_lazy2};
    let mut cParams =
        ZSTD_getCParams_internal(compressionLevel, 0, dictSize, ZSTD_CParamMode_e::ZSTD_cpm_createCDict);
    if cParams.strategy == ZSTD_greedy
        || cParams.strategy == ZSTD_lazy
        || cParams.strategy == ZSTD_lazy2
    {
        cParams.hashLog += ZSTD_LAZY_DDSS_BUCKET_LOG;
    }
    cParams
}

/// Port of `ZSTD_dedicatedDictSearch_revertCParams`. After DDSS has
/// artificially inflated `hashLog` for bucket expansion, reverse the
/// adjustment so the baseline cParams are suitable for a plain search.
pub fn ZSTD_dedicatedDictSearch_revertCParams(
    cParams: &mut crate::compress::match_state::ZSTD_compressionParameters,
) {
    // Only the lazy family (3..=5) applies the DDSS bucket inflation.
    if (3..=5).contains(&cParams.strategy) {
        use crate::compress::zstd_ldm::ZSTD_HASHLOG_MIN;
        cParams.hashLog = cParams
            .hashLog
            .saturating_sub(ZSTD_LAZY_DDSS_BUCKET_LOG)
            .max(ZSTD_HASHLOG_MIN);
    }
}

/// Port of `ZSTD_dedicatedDictSearch_isSupported`. True when cParams
/// allow the "dedicated dictionary search" optimization — a lazy-
/// family strategy with a hashLog bigger than chainLog and chainLog
/// capped at 24.
#[inline]
pub fn ZSTD_dedicatedDictSearch_isSupported(
    cParams: &crate::compress::match_state::ZSTD_compressionParameters,
) -> bool {
    // ZSTD_greedy = 3, ZSTD_lazy2 = 5.
    (3..=5).contains(&cParams.strategy)
        && cParams.hashLog > cParams.chainLog
        && cParams.chainLog <= 24
}

/// Port of `ZSTD_cParam_withinBounds`. True when `value` lies inside
/// the parameter's valid range. Returns false on any error bound
/// (unknown param) so callers can use this as a `validate-or-reject`
/// gate.
#[inline]
pub fn ZSTD_cParam_withinBounds(cParam: ZSTD_cParameter, value: i32) -> bool {
    let bounds = ZSTD_cParam_getBounds(cParam);
    if crate::common::error::ERR_isError(bounds.error) {
        return false;
    }
    value >= bounds.lowerBound && value <= bounds.upperBound
}

/// Port of `ZSTD_CStream`. In upstream this is `typedef ZSTD_CCtx
/// ZSTD_CStream` — one struct for both one-shot and streaming. Rust
/// type alias matches.
pub type ZSTD_CStream = ZSTD_CCtx;


/// Port of `ZSTD_createCStream`. Alias for `ZSTD_createCCtx`.
pub fn ZSTD_createCStream() -> Option<Box<ZSTD_CStream>> {
    ZSTD_createCCtx()
}

/// Port of `ZSTD_freeCStream`. Alias for `ZSTD_freeCCtx`.
pub fn ZSTD_freeCStream(zcs: Option<Box<ZSTD_CStream>>) -> usize {
    ZSTD_freeCCtx(zcs)
}

/// Rust: `cctx->streamStage == zcss_init`.
fn cctx_is_in_init_stage(cctx: &ZSTD_CCtx) -> bool {
    cctx.streamStage == ZSTD_cStreamStage::zcss_init
}










/// Port of `ZSTD_BlockCompressor_f` (`zstd_compress_internal.h:580`).
/// Function-pointer type for a single-block match-finder — takes
/// match state, seq store, repcode array, source bytes, and returns
/// the bytes processed (or an error).
///
/// Rust: upstream's `src`/`srcSize` pointer into window memory becomes
/// `(window, dictBase, istart)`: `window` is the memory `ms.window.base`
/// points into, ending at the block end (`window[0]` has index
/// `base_offset`), the block is `window[istart..]`, and `dictBase` is the
/// memory `ms.window.dictBase` points into (`dictBase[0]` has index
/// `dictBase_offset`).
pub type ZSTD_BlockCompressor_f = fn(
    ms: &mut crate::compress::match_state::ZSTD_MatchState_t,
    seqStore: &mut SeqStore_t,
    rep: &mut [u32; crate::compress::seq_store::ZSTD_REP_NUM],
    window: &[u8],
    dictBase: &[u8],
    istart: usize,
) -> usize;

/// Port of `ZSTD_selectBlockCompressor` (`zstd_compress.c:3093`).
/// Picks the match-finder entry point for a given
/// (strategy × dictMode × useRowMatchFinder) tuple. Greedy/lazy/lazy2
/// dispatch directly to their row-hash wrappers when row mode is
/// enabled; other strategies ignore `useRowMatchFinder`, matching
/// upstream's strategy matrix.
///
/// Strategy 0 is treated as "fast" per upstream's table-slot default.
pub fn ZSTD_selectBlockCompressor(
    strat: u32,
    useRowMatchFinder: crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
    dictMode: crate::compress::match_state::ZSTD_dictMode_e,
) -> ZSTD_BlockCompressor_f {
    use crate::compress::match_state::{ZSTD_dictMode_e, ZSTD_rowMatchFinderUsed};
    use crate::compress::zstd_compress_sequences::{
        ZSTD_btlazy2, ZSTD_btopt, ZSTD_btultra, ZSTD_btultra2, ZSTD_dfast, ZSTD_fast, ZSTD_greedy,
        ZSTD_lazy, ZSTD_lazy2,
    };
    use crate::compress::zstd_double_fast::{
        ZSTD_compressBlock_doubleFast, ZSTD_compressBlock_doubleFast_dictMatchState,
        ZSTD_compressBlock_doubleFast_extDict,
    };
    use crate::compress::zstd_fast::{
        ZSTD_compressBlock_fast, ZSTD_compressBlock_fast_dictMatchState,
        ZSTD_compressBlock_fast_extDict,
    };
    use crate::compress::zstd_lazy::{
        ZSTD_compressBlock_btlazy2, ZSTD_compressBlock_btlazy2_dictMatchState,
        ZSTD_compressBlock_btlazy2_extDict, ZSTD_compressBlock_greedy,
        ZSTD_compressBlock_greedy_dedicatedDictSearch,
        ZSTD_compressBlock_greedy_dedicatedDictSearch_row,
        ZSTD_compressBlock_greedy_dictMatchState, ZSTD_compressBlock_greedy_dictMatchState_row,
        ZSTD_compressBlock_greedy_extDict, ZSTD_compressBlock_greedy_extDict_row,
        ZSTD_compressBlock_greedy_row, ZSTD_compressBlock_lazy, ZSTD_compressBlock_lazy2,
        ZSTD_compressBlock_lazy2_dedicatedDictSearch,
        ZSTD_compressBlock_lazy2_dedicatedDictSearch_row, ZSTD_compressBlock_lazy2_dictMatchState,
        ZSTD_compressBlock_lazy2_dictMatchState_row, ZSTD_compressBlock_lazy2_extDict,
        ZSTD_compressBlock_lazy2_extDict_row, ZSTD_compressBlock_lazy2_row,
        ZSTD_compressBlock_lazy_dedicatedDictSearch,
        ZSTD_compressBlock_lazy_dedicatedDictSearch_row, ZSTD_compressBlock_lazy_dictMatchState,
        ZSTD_compressBlock_lazy_dictMatchState_row, ZSTD_compressBlock_lazy_extDict,
        ZSTD_compressBlock_lazy_extDict_row, ZSTD_compressBlock_lazy_row,
    };
    use crate::compress::zstd_opt::{
        ZSTD_compressBlock_btopt, ZSTD_compressBlock_btopt_dictMatchState,
        ZSTD_compressBlock_btopt_extDict, ZSTD_compressBlock_btultra, ZSTD_compressBlock_btultra2,
        ZSTD_compressBlock_btultra_dictMatchState, ZSTD_compressBlock_btultra_extDict,
    };

    let useRow = ZSTD_rowMatchFinderUsed(strat, useRowMatchFinder);
    // Strategy 0 defaults to "fast" (upstream table slot 0).
    let effective_strat = if strat == 0 { ZSTD_fast } else { strat };

    // Row-hash matchers only exist for greedy/lazy/lazy2; other
    // strategies are unaffected by `useRowMatchFinder`.
    if useRow
        && (effective_strat == ZSTD_greedy
            || effective_strat == ZSTD_lazy
            || effective_strat == ZSTD_lazy2)
    {
        return match dictMode {
            ZSTD_dictMode_e::ZSTD_noDict => match effective_strat {
                s if s == ZSTD_greedy => ZSTD_compressBlock_greedy_row,
                s if s == ZSTD_lazy => ZSTD_compressBlock_lazy_row,
                _ => ZSTD_compressBlock_lazy2_row,
            },
            ZSTD_dictMode_e::ZSTD_extDict => match effective_strat {
                s if s == ZSTD_greedy => ZSTD_compressBlock_greedy_extDict_row,
                s if s == ZSTD_lazy => ZSTD_compressBlock_lazy_extDict_row,
                _ => ZSTD_compressBlock_lazy2_extDict_row,
            },
            ZSTD_dictMode_e::ZSTD_dictMatchState => match effective_strat {
                s if s == ZSTD_greedy => ZSTD_compressBlock_greedy_dictMatchState_row,
                s if s == ZSTD_lazy => ZSTD_compressBlock_lazy_dictMatchState_row,
                _ => ZSTD_compressBlock_lazy2_dictMatchState_row,
            },
            ZSTD_dictMode_e::ZSTD_dedicatedDictSearch => match effective_strat {
                s if s == ZSTD_greedy => ZSTD_compressBlock_greedy_dedicatedDictSearch_row,
                s if s == ZSTD_lazy => ZSTD_compressBlock_lazy_dedicatedDictSearch_row,
                _ => ZSTD_compressBlock_lazy2_dedicatedDictSearch_row,
            },
        };
    }

    match dictMode {
        ZSTD_dictMode_e::ZSTD_noDict => match effective_strat {
            s if s == ZSTD_fast => ZSTD_compressBlock_fast,
            s if s == ZSTD_dfast => ZSTD_compressBlock_doubleFast,
            s if s == ZSTD_greedy => ZSTD_compressBlock_greedy,
            s if s == ZSTD_lazy => ZSTD_compressBlock_lazy,
            s if s == ZSTD_lazy2 => ZSTD_compressBlock_lazy2,
            s if s == ZSTD_btlazy2 => ZSTD_compressBlock_btlazy2,
            s if s == ZSTD_btopt => ZSTD_compressBlock_btopt,
            s if s == ZSTD_btultra => ZSTD_compressBlock_btultra,
            s if s == ZSTD_btultra2 => ZSTD_compressBlock_btultra2,
            _ => panic!(
                "unsupported noDict block compressor strategy {}",
                effective_strat
            ),
        },
        ZSTD_dictMode_e::ZSTD_extDict => match effective_strat {
            s if s == ZSTD_fast => ZSTD_compressBlock_fast_extDict,
            s if s == ZSTD_dfast => ZSTD_compressBlock_doubleFast_extDict,
            s if s == ZSTD_greedy => ZSTD_compressBlock_greedy_extDict,
            s if s == ZSTD_lazy => ZSTD_compressBlock_lazy_extDict,
            s if s == ZSTD_lazy2 => ZSTD_compressBlock_lazy2_extDict,
            s if s == ZSTD_btlazy2 => ZSTD_compressBlock_btlazy2_extDict,
            s if s == ZSTD_btopt => ZSTD_compressBlock_btopt_extDict,
            s if s == ZSTD_btultra => ZSTD_compressBlock_btultra_extDict,
            s if s == ZSTD_btultra2 => ZSTD_compressBlock_btultra_extDict,
            _ => panic!(
                "unsupported extDict block compressor strategy {}",
                effective_strat
            ),
        },
        ZSTD_dictMode_e::ZSTD_dictMatchState => match effective_strat {
            s if s == ZSTD_fast => ZSTD_compressBlock_fast_dictMatchState,
            s if s == ZSTD_dfast => ZSTD_compressBlock_doubleFast_dictMatchState,
            s if s == ZSTD_greedy => ZSTD_compressBlock_greedy_dictMatchState,
            s if s == ZSTD_lazy => ZSTD_compressBlock_lazy_dictMatchState,
            s if s == ZSTD_lazy2 => ZSTD_compressBlock_lazy2_dictMatchState,
            s if s == ZSTD_btlazy2 => ZSTD_compressBlock_btlazy2_dictMatchState,
            s if s == ZSTD_btopt => ZSTD_compressBlock_btopt_dictMatchState,
            s if s == ZSTD_btultra => ZSTD_compressBlock_btultra_dictMatchState,
            s if s == ZSTD_btultra2 => ZSTD_compressBlock_btultra_dictMatchState,
            _ => panic!(
                "unsupported dictMatchState block compressor strategy {}",
                effective_strat
            ),
        },
        ZSTD_dictMode_e::ZSTD_dedicatedDictSearch => match effective_strat {
            s if s == ZSTD_greedy => ZSTD_compressBlock_greedy_dedicatedDictSearch,
            s if s == ZSTD_lazy => ZSTD_compressBlock_lazy_dedicatedDictSearch,
            s if s == ZSTD_lazy2 => ZSTD_compressBlock_lazy2_dedicatedDictSearch,
            _ => panic!(
                "unsupported dedicatedDictSearch block compressor strategy {}",
                effective_strat
            ),
        },
    }
}

/// Upstream `MIN_SEQUENCES_BLOCK_SPLITTING` (`zstd_compress.c:4204`).
/// Minimum seq count before the block splitter considers bisecting.
pub const MIN_SEQUENCES_BLOCK_SPLITTING: usize = 300;

/// Upstream `ZSTD_MAX_NB_BLOCK_SPLITS` (`zstd_compress_internal.h:460`).
/// Absolute cap on how many splits the block splitter can produce
/// within a single block.
pub const ZSTD_MAX_NB_BLOCK_SPLITS: usize = 196;


/// Port of `ZSTD_optimalBlockSize` (`zstd_compress.c:4576`). Picks the
/// next block size for the outer compressor loop. Full blocks can be
/// pre-split at a content-shift boundary when savings justify it.
pub fn ZSTD_optimalBlockSize(
    src: &[u8],
    blockSizeMax: usize,
    mut splitLevel: i32,
    strat: u32,
    savings: i64,
) -> usize {
    use crate::compress::zstd_presplit::ZSTD_splitBlock;

    const FULL_BLOCK: usize = 128 << 10;
    // Match upstream's `splitLevels` table from `zstd_compress.c:4579`.
    // (Note: a previous workaround forced `[0; 10]` (fromBorders for all
    // strategies) thinking byChunks corrupted output. Bisection showed
    // the actual bug is a separate L5+ greedy/lazy corruption that
    // triggers on specific content past ~80 MB silesia and fires
    // regardless of splitter choice.)
    const SPLIT_LEVELS: [i32; 10] = [0, 0, 1, 2, 2, 3, 3, 4, 4, 4];

    if src.len() < FULL_BLOCK || blockSizeMax < FULL_BLOCK {
        return src.len().min(blockSizeMax);
    }
    if savings < 3 {
        return FULL_BLOCK;
    }
    if splitLevel == 1 {
        return FULL_BLOCK;
    }
    if splitLevel == 0 {
        splitLevel = SPLIT_LEVELS[strat as usize];
    } else {
        debug_assert!((2..=6).contains(&splitLevel));
        splitLevel -= 2;
    }
    ZSTD_splitBlock(&src[..FULL_BLOCK], splitLevel)
}




// Debug trace switches, read once per process (they were read on every
// block, taking the environment lock).
fn ZSTD_traceBlocksEnabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("ZSTD_TRACE_BLOCKS").is_some())
}

fn ZSTD_traceSeqBlock() -> Option<usize> {
    static BLOCK: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *BLOCK.get_or_init(|| {
        std::env::var("ZSTD_TRACE_SEQ_BLOCK")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
    })
}

fn ZSTD_seqStoreTraceHash(seqStore: &SeqStore_t) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    let mut mix = |v: u64| {
        hash ^= v;
        hash = hash.wrapping_mul(0x100000001b3);
    };
    mix(seqStore.sequences.len() as u64);
    mix(seqStore.literals.len() as u64);
    mix(seqStore.longLengthPos as u64);
    mix(seqStore.longLengthType as u64);
    for seq in &seqStore.sequences {
        mix(seq.litLength as u64);
        mix(seq.mlBase as u64);
        mix(seq.offBase as u64);
    }
    for &lit in &seqStore.literals {
        mix(lit as u64);
    }
    hash
}

fn ZSTD_traceSequences(cctx: &ZSTD_CCtx, seqStore: &SeqStore_t) {
    if ZSTD_traceSeqBlock() != Some(cctx.traceBlockIndex) {
        return;
    }
    for (i, seq) in seqStore.sequences.iter().enumerate() {
        eprintln!(
            "zstd-rs-seq block={} index={} lit={} mlBase={} offBase={}",
            cctx.traceBlockIndex, i, seq.litLength, seq.mlBase, seq.offBase
        );
    }
}

fn ZSTD_traceBlock(
    cctx: &ZSTD_CCtx,
    abs_src_pos: usize,
    block_size: usize,
    block_result: usize,
    c_body_size: Option<usize>,
    final_block_size: Option<usize>,
) {
    if !ZSTD_traceBlocksEnabled() {
        return;
    }
    let seqStore = cctx.seqStore.as_ref();
    let (nb_seq, nb_lit, seq_hash, long_ty, long_pos) = if let Some(seqStore) = seqStore {
        (
            seqStore.sequences.len(),
            seqStore.literals.len(),
            ZSTD_seqStoreTraceHash(seqStore),
            seqStore.longLengthType as u32,
            seqStore.longLengthPos,
        )
    } else {
        (0, 0, 0, 0, 0)
    };
    let (base, dict_limit, low_limit, next_src, next_to_update) = if let Some(ms) = cctx.ms.as_ref()
    {
        (
            ms.window.base_offset,
            ms.window.dictLimit,
            ms.window.lowLimit,
            ms.window.nextSrc,
            ms.nextToUpdate,
        )
    } else {
        (0, 0, 0, 0, 0)
    };
    eprintln!(
        "zstd-rs-block index={} abs_src_pos={} block_size={} strategy={} minMatch={} row={:?} targetCBlock={} splitter={} bss={} c_body={:?} c_block={:?} rep_prev={:?} rep_next={:?} base={} dictLimit={} lowLimit={} nextSrc={} nextToUpdate={} nb_seq={} nb_lit={} long_ty={} long_pos={} seq_hash={:016x}",
        cctx.traceBlockIndex,
        abs_src_pos,
        block_size,
        cctx.appliedParams.cParams.strategy,
        cctx.appliedParams.cParams.minMatch,
        cctx.appliedParams.useRowMatchFinder,
        ZSTD_useTargetCBlockSize(&cctx.appliedParams) as u32,
        ZSTD_blockSplitterEnabled(&cctx.appliedParams) as u32,
        block_result,
        c_body_size,
        final_block_size,
        cctx.prev_rep,
        cctx.next_rep,
        base,
        dict_limit,
        low_limit,
        next_src,
        next_to_update,
        nb_seq,
        nb_lit,
        long_ty,
        long_pos,
        seq_hash,
    );
    if let Some(seqStore) = seqStore {
        ZSTD_traceSequences(cctx, seqStore);
    }
}











/// Port of `ZSTD_loadCEntropy` (`zstd_compress.c:5085`). Parses the
/// entropy-tables section of a zstd-format dictionary into the
/// caller's entropy tables + `rep[]`. Starts reading at `dict[8..]`
/// (skipping magic + dictID, which the caller has already validated).
///
/// Layout: HUF CTable → FSE OF table → FSE ML table → FSE LL table
/// → 3 × 4-byte rep values. Returns total bytes consumed, or a
/// `DictionaryCorrupted` error on any parse failure.
///
/// Sets `repeatMode` for each table based on `ZSTD_dictNCountRepeat` —
/// tables with every symbol present become `FSE_repeat_valid`;
/// tables with zero-weights become `FSE_repeat_check`. HUF similarly
/// becomes `HUF_repeat_valid` only if no zero-weight symbols AND the
/// full 255-symbol alphabet is present.
pub fn ZSTD_loadCEntropy(
    entropy: &mut ZSTD_entropyCTables_t,
    rep: &mut [u32; 3],
    dict: &[u8],
) -> usize {
    use crate::common::error::{ERR_isError, ErrorCode, ERROR};
    use crate::common::mem::MEM_readLE32;
    use crate::compress::fse_compress::FSE_buildCTable_wksp;
    use crate::compress::huf_compress::{HUF_readCTable, HUF_WORKSPACE_SIZE};
    use crate::compress::zstd_compress_literals::HUF_repeat;
    use crate::compress::zstd_compress_sequences::{FSE_repeat, ZSTD_dictNCountRepeat};
    use crate::decompress::zstd_decompress_block::{
        LLFSELog, MLFSELog, MaxLL, MaxML, MaxOff, OffFSELog,
    };

    if dict.len() < 8 {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    let mut pos = 8usize; // skip magic + dictID
    let mut workspace = [0u8; HUF_WORKSPACE_SIZE];

    // --- HUF literals CTable ---
    entropy.huf.repeatMode = HUF_repeat::HUF_repeat_check;
    let mut maxSymbolValue: u32 = 255;
    let mut hasZeroWeights: u32 = 1;
    let hufHeaderSize = HUF_readCTable(
        &mut entropy.huf.CTable,
        &mut maxSymbolValue,
        &dict[pos..],
        &mut hasZeroWeights,
    );
    if ERR_isError(hufHeaderSize) {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    if hasZeroWeights == 0 && maxSymbolValue == 255 {
        entropy.huf.repeatMode = HUF_repeat::HUF_repeat_valid;
    }
    pos += hufHeaderSize;

    // A dictionary can have a table with codes longer than HUF_TABLELOG_MAX,
    // which is not valid in a frame, so frames must not reuse it.
    if crate::compress::huf_compress::HUF_readCTableHeader(&entropy.huf.CTable).tableLog as u32
        > crate::decompress::huf_decompress::HUF_TABLELOG_MAX
    {
        entropy.huf.repeatMode = HUF_repeat::HUF_repeat_none;
    }

    // --- FSE offset table ---
    let mut offcodeNCount = [0i16; (MaxOff + 1) as usize];
    let mut offcodeMaxValue: u32 = MaxOff;
    let mut offcodeLog: u32 = 0;
    let offcodeHeaderSize = crate::common::entropy_common::FSE_readNCount(
        &mut offcodeNCount,
        &mut offcodeMaxValue,
        &mut offcodeLog,
        &dict[pos..],
    );
    if ERR_isError(offcodeHeaderSize) || offcodeLog > OffFSELog {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    let rc = FSE_buildCTable_wksp(
        &mut entropy.fse.offcodeCTable,
        &offcodeNCount,
        MaxOff,
        offcodeLog,
        &mut workspace,
    );
    if ERR_isError(rc) {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    pos += offcodeHeaderSize;

    // --- FSE match-length table ---
    let mut mlNCount = [0i16; (MaxML + 1) as usize];
    let mut mlMaxValue: u32 = MaxML;
    let mut mlLog: u32 = 0;
    let mlHeaderSize = crate::common::entropy_common::FSE_readNCount(
        &mut mlNCount,
        &mut mlMaxValue,
        &mut mlLog,
        &dict[pos..],
    );
    if ERR_isError(mlHeaderSize) || mlLog > MLFSELog {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    // The optimal parser reads every symbol's cost, including absent ones.
    // FSE_readNCount() zero-fills the omitted normalized counts.
    let rc = FSE_buildCTable_wksp(
        &mut entropy.fse.matchlengthCTable,
        &mlNCount,
        MaxML,
        mlLog,
        &mut workspace,
    );
    if ERR_isError(rc) {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    entropy.fse.matchlength_repeatMode = ZSTD_dictNCountRepeat(&mlNCount, mlMaxValue, MaxML);
    pos += mlHeaderSize;

    // --- FSE literal-length table ---
    let mut llNCount = [0i16; (MaxLL + 1) as usize];
    let mut llMaxValue: u32 = MaxLL;
    let mut llLog: u32 = 0;
    let llHeaderSize = crate::common::entropy_common::FSE_readNCount(
        &mut llNCount,
        &mut llMaxValue,
        &mut llLog,
        &dict[pos..],
    );
    if ERR_isError(llHeaderSize) || llLog > LLFSELog {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    // As above, initialize costs for the full symbol range.
    let rc = FSE_buildCTable_wksp(
        &mut entropy.fse.litlengthCTable,
        &llNCount,
        MaxLL,
        llLog,
        &mut workspace,
    );
    if ERR_isError(rc) {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    entropy.fse.litlength_repeatMode = ZSTD_dictNCountRepeat(&llNCount, llMaxValue, MaxLL);
    pos += llHeaderSize;

    // --- 3 × 4-byte rep values ---
    if pos + 12 > dict.len() {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    rep[0] = MEM_readLE32(&dict[pos..pos + 4]);
    rep[1] = MEM_readLE32(&dict[pos + 4..pos + 8]);
    rep[2] = MEM_readLE32(&dict[pos + 8..pos + 12]);
    pos += 12;

    // --- Validate ---
    let dictContentSize = dict.len() - pos;
    let offcodeMax = if dictContentSize as u64 <= u32::MAX as u64 - 128 * 1024 {
        let maxOffset = (dictContentSize as u32).wrapping_add(128 * 1024);
        crate::common::bits::ZSTD_highbit32(maxOffset)
    } else {
        MaxOff
    };
    entropy.fse.offcode_repeatMode =
        ZSTD_dictNCountRepeat(&offcodeNCount, offcodeMaxValue, offcodeMax.min(MaxOff));

    // The format permits nonzero repcodes up to the full content size.
    {
        let rc = ZSTD_checkDictionaryRepCodes(rep, dictContentSize);
        if ERR_isError(rc) {
            return rc;
        }
    }

    let _ = FSE_repeat::FSE_repeat_valid; // type anchor
    let _ = ErrorCode::DictionaryCorrupted;
    pos
}







/// Port of `ZSTD_CCtx_refThreadPool`. Wires an external thread pool
/// into the compressor. The context retains shared ownership of the workers.
/// `ZSTD_c_nbWorkers` does not change the number of threads of such a pool,
/// and after a change of pool the context no longer uses its previous one.
#[cfg(feature = "std")]
#[inline]
pub fn ZSTD_CCtx_refThreadPool(
    cctx: &mut ZSTD_CCtx,
    pool: Option<&crate::common::pool::POOL_ctx>,
) -> usize {
    // Upstream (zstd_compress.c:1356) stage-gates thread-pool binding
    // the same way as the dict-family setters. Attaching a pool mid-
    // stream is undefined in upstream and could race with an active
    // worker dispatch once MT support lands. Gate now so the contract
    // is consistent across the CCtx API surface.
    if !cctx_is_in_init_stage(cctx) {
        return ERROR(ErrorCode::StageWrong);
    }
    #[cfg(feature = "mt")]
    {
        // Rust: a Rayon pool counts as the previous pool too.
        if !crate::common::pool::POOL_isSame(pool, cctx.threadPoolRef.as_ref())
            || cctx.rayonThreadPoolRef.is_some()
        {
            // The MT context, created by the first multi-threaded frame and
            // then reused, runs its jobs on the pool it was created with:
            // without this, the next frames would still use the previous
            // pool. No job is running: the stage is zcss_init, and
            // ZSTDMT_freeCCtx() waits for pending jobs.
            crate::compress::zstdmt_compress::ZSTDMT_freeCCtx(cctx.mtctx.take());
        }
        cctx.rayonThreadPoolRef = None;
    }
    cctx.threadPoolRef = pool.cloned();
    cctx.mtctxSizeHint = pool.map_or(0, crate::common::pool::POOL_sizeof);
    0
}

/// Attaches an external rayon thread pool for multi-threaded compression.
///
/// The context clones the shared handle so the pool remains alive for all jobs.
/// Passing `None` clears the attachment. Unlike the old borrowed-pool interface,
/// this safe API does not require the caller to enforce a hidden lifetime.
#[cfg(feature = "mt")]
#[inline]
pub fn ZSTD_CCtx_refRayonThreadPool(
    cctx: &mut ZSTD_CCtx,
    pool: Option<&std::sync::Arc<rayon::ThreadPool>>,
) -> usize {
    if !cctx_is_in_init_stage(cctx) {
        return ERROR(ErrorCode::StageWrong);
    }
    cctx.rayonThreadPoolRef = pool.cloned();
    if pool.is_some() {
        cctx.threadPoolRef = None;
    }
    if let Some(mtctx) = cctx.mtctx.as_mut() {
        crate::compress::zstdmt_compress::ZSTDMT_setRayonThreadPool(mtctx, pool);
    }
    cctx.mtctxSizeHint = if pool.is_some() {
        core::mem::size_of::<rayon::ThreadPool>()
    } else if cctx.threadPoolRef.is_none() {
        0
    } else {
        cctx.mtctxSizeHint
    };
    0
}





/// Port of `ZSTD_minCLevel`. Returns the minimum valid (most
/// negative) level supported. Upstream: `-ZSTD_TARGETLENGTH_MAX` = -131072.
pub fn ZSTD_minCLevel() -> i32 {
    -(ZSTD_TARGETLENGTH_MAX as i32)
}

/// Port of `ZSTD_maxCLevel`. Returns `ZSTD_MAX_CLEVEL = 22`.
pub fn ZSTD_maxCLevel() -> i32 {
    ZSTD_MAX_CLEVEL
}

/// Port of `ZSTD_defaultCLevel`. Upstream default is 3.
pub fn ZSTD_defaultCLevel() -> i32 {
    ZSTD_CLEVEL_DEFAULT
}

/// Port of `ZSTD_CStreamInSize`. Suggested input-buffer size for
/// streaming compression — upstream returns `ZSTD_BLOCKSIZE_MAX`.
pub fn ZSTD_CStreamInSize() -> usize {
    crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX
}

/// Port of `ZSTD_CStreamOutSize`. Suggested output-buffer size —
/// `ZSTD_compressBound(ZSTD_BLOCKSIZE_MAX) + header/trailer margin`.
pub fn ZSTD_CStreamOutSize() -> usize {
    // Upstream (zstd_compress.c:5980):
    //   ZSTD_compressBound(ZSTD_BLOCKSIZE_MAX) + ZSTD_blockHeaderSize + 4
    // — the 4 bytes cover the optional XXH64 checksum trailer.
    // Previously used `ZSTD_FRAMEHEADERSIZE_MAX` (18) which over-
    // estimated the stream-end margin by 15 bytes.
    use crate::decompress::zstd_decompress_block::{ZSTD_blockHeaderSize, ZSTD_BLOCKSIZE_MAX};
    ZSTD_compressBound(ZSTD_BLOCKSIZE_MAX) + ZSTD_blockHeaderSize + 4
}

/// Upstream `ZSTD_MAX_CLEVEL` — maximum supported positive level.
pub const ZSTD_MAX_CLEVEL: i32 = 22;

/// Upstream `ZSTD_NO_CLEVEL` sentinel — used by advanced-init paths
/// to say "params did not come from a compression level".
pub const ZSTD_NO_CLEVEL: i32 = 0;

/// Upstream `ZSTD_CLEVEL_DEFAULT`.
pub const ZSTD_CLEVEL_DEFAULT: i32 = 3;

/// `(windowLog, chainLog, hashLog, searchLog, minMatch, targetLength,
/// strategy)` — one row of upstream's `ZSTD_defaultCParameters` table.
pub type CParamRow = (u32, u32, u32, u32, u32, u32, u32);

/// Port of upstream's `ZSTD_defaultCParameters[4][23]` table from
/// `lib/compress/clevels.h`. Indexed by `[tableID][row]` where
/// `tableID` is 0 (>256 KB src), 1 (≤256 KB), 2 (≤128 KB), or 3
/// (≤16 KB) and `row` is the compression level (row 0 is baseline
/// for negative levels).
pub const ZSTD_DEFAULT_CPARAMS: [[CParamRow; 23]; 4] = [
    // tableID 0 — "default" (> 256 KB)
    [
        (19, 12, 13, 1, 6, 1, 1), // base for negative
        (19, 13, 14, 1, 7, 0, 1),
        (20, 15, 16, 1, 6, 0, 1),
        (21, 16, 17, 1, 5, 0, 2),
        (21, 18, 18, 1, 5, 0, 2),
        (21, 18, 19, 3, 5, 2, 3),
        (21, 18, 19, 3, 5, 4, 4),
        (21, 19, 20, 4, 5, 8, 4),
        (21, 19, 20, 4, 5, 16, 5),
        (22, 20, 21, 4, 5, 16, 5),
        (22, 21, 22, 5, 5, 16, 5),
        (22, 21, 22, 6, 5, 16, 5),
        (22, 22, 23, 6, 5, 32, 5),
        (22, 22, 22, 4, 5, 32, 6),
        (22, 22, 23, 5, 5, 32, 6),
        (22, 23, 23, 6, 5, 32, 6),
        (22, 22, 22, 5, 5, 48, 7),
        (23, 23, 22, 5, 4, 64, 7),
        (23, 23, 22, 6, 3, 64, 8),
        (23, 24, 22, 7, 3, 256, 9),
        (25, 25, 23, 7, 3, 256, 9),
        (26, 26, 24, 7, 3, 512, 9),
        (27, 27, 25, 9, 3, 999, 9),
    ],
    // tableID 1 — ≤ 256 KB
    [
        (18, 12, 13, 1, 5, 1, 1),
        (18, 13, 14, 1, 6, 0, 1),
        (18, 14, 14, 1, 5, 0, 2),
        (18, 16, 16, 1, 4, 0, 2),
        (18, 16, 17, 3, 5, 2, 3),
        (18, 17, 18, 5, 5, 2, 3),
        (18, 18, 19, 3, 5, 4, 4),
        (18, 18, 19, 4, 4, 4, 4),
        (18, 18, 19, 4, 4, 8, 5),
        (18, 18, 19, 5, 4, 8, 5),
        (18, 18, 19, 6, 4, 8, 5),
        (18, 18, 19, 5, 4, 12, 6),
        (18, 19, 19, 7, 4, 12, 6),
        (18, 18, 19, 4, 4, 16, 7),
        (18, 18, 19, 4, 3, 32, 7),
        (18, 18, 19, 6, 3, 128, 7),
        (18, 19, 19, 6, 3, 128, 8),
        (18, 19, 19, 8, 3, 256, 8),
        (18, 19, 19, 6, 3, 128, 9),
        (18, 19, 19, 8, 3, 256, 9),
        (18, 19, 19, 10, 3, 512, 9),
        (18, 19, 19, 12, 3, 512, 9),
        (18, 19, 19, 13, 3, 999, 9),
    ],
    // tableID 2 — ≤ 128 KB
    [
        (17, 12, 12, 1, 5, 1, 1),
        (17, 12, 13, 1, 6, 0, 1),
        (17, 13, 15, 1, 5, 0, 1),
        (17, 15, 16, 2, 5, 0, 2),
        (17, 17, 17, 2, 4, 0, 2),
        (17, 16, 17, 3, 4, 2, 3),
        (17, 16, 17, 3, 4, 4, 4),
        (17, 16, 17, 3, 4, 8, 5),
        (17, 16, 17, 4, 4, 8, 5),
        (17, 16, 17, 5, 4, 8, 5),
        (17, 16, 17, 6, 4, 8, 5),
        (17, 17, 17, 5, 4, 8, 6),
        (17, 18, 17, 7, 4, 12, 6),
        (17, 18, 17, 3, 4, 12, 7),
        (17, 18, 17, 4, 3, 32, 7),
        (17, 18, 17, 6, 3, 256, 7),
        (17, 18, 17, 6, 3, 128, 8),
        (17, 18, 17, 8, 3, 256, 8),
        (17, 18, 17, 10, 3, 512, 8),
        (17, 18, 17, 5, 3, 256, 9),
        (17, 18, 17, 7, 3, 512, 9),
        (17, 18, 17, 9, 3, 512, 9),
        (17, 18, 17, 11, 3, 999, 9),
    ],
    // tableID 3 — ≤ 16 KB
    [
        (14, 12, 13, 1, 5, 1, 1),
        (14, 14, 15, 1, 5, 0, 1),
        (14, 14, 15, 1, 4, 0, 1),
        (14, 14, 15, 2, 4, 0, 2),
        (14, 14, 14, 4, 4, 2, 3),
        (14, 14, 14, 3, 4, 4, 4),
        (14, 14, 14, 4, 4, 8, 5),
        (14, 14, 14, 6, 4, 8, 5),
        (14, 14, 14, 8, 4, 8, 5),
        (14, 15, 14, 5, 4, 8, 6),
        (14, 15, 14, 9, 4, 8, 6),
        (14, 15, 14, 3, 4, 12, 7),
        (14, 15, 14, 4, 3, 24, 7),
        (14, 15, 14, 5, 3, 32, 8),
        (14, 15, 15, 6, 3, 64, 8),
        (14, 15, 15, 7, 3, 256, 8),
        (14, 15, 15, 5, 3, 48, 9),
        (14, 15, 15, 6, 3, 128, 9),
        (14, 15, 15, 7, 3, 256, 9),
        (14, 15, 15, 8, 3, 256, 9),
        (14, 15, 15, 8, 3, 512, 9),
        (14, 15, 15, 9, 3, 512, 9),
        (14, 15, 15, 10, 3, 999, 9),
    ],
];

/// Port of `ZSTD_getCParams_internal` (`zstd_compress.c:8286`).
/// Returns baseline cParams for a (level, srcSizeHint, dictSize,
/// mode) combination, then funnels through
/// `ZSTD_adjustCParams_internal` for final clamping. Picks the
/// tableID row via `ZSTD_getCParamRowSize`.
pub fn ZSTD_getCParams_internal(
    compressionLevel: i32,
    srcSizeHint: u64,
    dictSize: usize,
    mode: ZSTD_CParamMode_e,
) -> crate::compress::match_state::ZSTD_compressionParameters {
    use crate::compress::zstd_ldm::ZSTD_ParamSwitch_e;
    let rSize = ZSTD_getCParamRowSize(srcSizeHint, dictSize, mode);
    let tableID: usize = (rSize <= 256 * 1024) as usize
        + (rSize <= 128 * 1024) as usize
        + (rSize <= 16 * 1024) as usize;

    let row = if compressionLevel == 0 {
        ZSTD_CLEVEL_DEFAULT as usize
    } else if compressionLevel < 0 {
        0
    } else if compressionLevel > ZSTD_MAX_CLEVEL {
        ZSTD_MAX_CLEVEL as usize
    } else {
        compressionLevel as usize
    };

    let (wl, cl, hl, sl, mm, tl, strat) = ZSTD_DEFAULT_CPARAMS[tableID][row];
    let mut cp = crate::compress::match_state::ZSTD_compressionParameters {
        windowLog: wl,
        chainLog: cl,
        hashLog: hl,
        searchLog: sl,
        minMatch: mm,
        targetLength: tl,
        strategy: strat,
    };
    if compressionLevel < 0 {
        let clampedCompressionLevel = ZSTD_minCLevel().max(compressionLevel);
        cp.targetLength = (-clampedCompressionLevel) as u32;
    }
    ZSTD_adjustCParams_internal(
        cp,
        srcSizeHint,
        dictSize as u64,
        mode,
        ZSTD_ParamSwitch_e::ZSTD_ps_auto,
    )
}

/// Port of `ZSTD_getCParams` (`zstd_compress.c:8314`). Public wrapper
/// of `ZSTD_getCParams_internal` with `mode = ZSTD_cpm_unknown`.
/// `srcSizeHint == 0` maps to `ZSTD_CONTENTSIZE_UNKNOWN` per upstream.
pub fn ZSTD_getCParams(
    compressionLevel: i32,
    srcSizeHint: u64,
    dictSize: usize,
) -> crate::compress::match_state::ZSTD_compressionParameters {
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    let effective_hint = if srcSizeHint == 0 {
        ZSTD_CONTENTSIZE_UNKNOWN
    } else {
        srcSizeHint
    };
    ZSTD_getCParams_internal(
        compressionLevel,
        effective_hint,
        dictSize,
        ZSTD_CParamMode_e::ZSTD_cpm_unknown,
    )
}

/// Port of `ZSTD_cParameter` — the parameter id enum for the
/// parametric `ZSTD_CCtx_setParameter` / `ZSTD_CCtx_getParameter`
/// API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ZSTD_cParameter {
    ZSTD_c_compressionLevel = 100,
    ZSTD_c_windowLog = 101,
    ZSTD_c_hashLog = 102,
    ZSTD_c_chainLog = 103,
    ZSTD_c_searchLog = 104,
    ZSTD_c_minMatch = 105,
    ZSTD_c_targetLength = 106,
    ZSTD_c_strategy = 107,
    ZSTD_c_targetCBlockSize = 130,
    ZSTD_c_enableLongDistanceMatching = 160,
    ZSTD_c_ldmHashLog = 161,
    ZSTD_c_ldmMinMatch = 162,
    ZSTD_c_ldmBucketSizeLog = 163,
    ZSTD_c_ldmHashRateLog = 164,
    ZSTD_c_checksumFlag = 201,
    ZSTD_c_contentSizeFlag = 200,
    /// `ZSTD_c_dictIDFlag`: emit dictID into the frame header when
    /// applicable (default: 1).
    ZSTD_c_dictIDFlag = 202,
    /// Upstream `ZSTD_c_format` = `ZSTD_c_experimentalParam2` = 10
    /// (`zstd.h:523, 2050`). Toggles between `ZSTD_f_zstd1` (default)
    /// and `ZSTD_f_zstd1_magicless`. Sibling of decoder-side
    /// `ZSTD_d_format` (= `ZSTD_d_experimentalParam1` = 1000).
    ZSTD_c_format = 10,
    /// Number of compression workers. Zero selects single-threaded
    /// compression. Nonzero values require the `mt` feature.
    ZSTD_c_nbWorkers = 400,
    ZSTD_c_jobSize = 401,
    ZSTD_c_overlapLog = 402,
    ZSTD_c_rsyncable = 500,
    ZSTD_c_forceMaxWindow = 1000,
    ZSTD_c_forceAttachDict = 1001,
    ZSTD_c_literalCompressionMode = 1002,
    ZSTD_c_srcSizeHint = 1004,
    ZSTD_c_enableDedicatedDictSearch = 1005,
    /// Upstream `ZSTD_c_stableInBuffer` = `ZSTD_c_experimentalParam9` = 1006.
    ZSTD_c_stableInBuffer = 1006,
    /// Upstream `ZSTD_c_stableOutBuffer` = `ZSTD_c_experimentalParam10` = 1007.
    ZSTD_c_stableOutBuffer = 1007,
    ZSTD_c_blockDelimiters = 1008,
    ZSTD_c_validateSequences = 1009,
    ZSTD_c_splitAfterSequences = 1010,
    ZSTD_c_useRowMatchFinder = 1011,
    ZSTD_c_deterministicRefPrefix = 1012,
    ZSTD_c_prefetchCDictTables = 1013,
    /// Upstream `ZSTD_c_enableSeqProducerFallback` = `ZSTD_c_experimentalParam17` = 1014.
    ZSTD_c_enableSeqProducerFallback = 1014,
    ZSTD_c_maxBlockSize = 1015,
    ZSTD_c_repcodeResolution = 1016,
    /// Upstream `ZSTD_c_blockSplitterLevel` = `ZSTD_c_experimentalParam20` = 1017.
    ZSTD_c_blockSplitterLevel = 1017,
}

#[inline]
fn ZSTD_cParam_acceptsDefaultZero(param: ZSTD_cParameter) -> bool {
    matches!(
        param,
        ZSTD_cParameter::ZSTD_c_windowLog
            | ZSTD_cParameter::ZSTD_c_hashLog
            | ZSTD_cParameter::ZSTD_c_chainLog
            | ZSTD_cParameter::ZSTD_c_searchLog
            | ZSTD_cParameter::ZSTD_c_minMatch
            | ZSTD_cParameter::ZSTD_c_targetLength
            | ZSTD_cParameter::ZSTD_c_strategy
            | ZSTD_cParameter::ZSTD_c_ldmHashLog
            | ZSTD_cParameter::ZSTD_c_ldmMinMatch
            | ZSTD_cParameter::ZSTD_c_ldmBucketSizeLog
            | ZSTD_cParameter::ZSTD_c_ldmHashRateLog
            | ZSTD_cParameter::ZSTD_c_targetCBlockSize
            | ZSTD_cParameter::ZSTD_c_srcSizeHint
            | ZSTD_cParameter::ZSTD_c_maxBlockSize
    )
}

#[inline]
fn ZSTD_validateCParamSetterValue(param: ZSTD_cParameter, value: i32) -> usize {
    if value == 0 && ZSTD_cParam_acceptsDefaultZero(param) {
        return 0;
    }
    let bounds = ZSTD_cParam_getBounds(param);
    if ERR_isError(bounds.error) {
        return bounds.error;
    }
    if value < bounds.lowerBound || value > bounds.upperBound {
        return ERROR(ErrorCode::ParameterOutOfBound);
    }
    0
}

/// Port of `ZSTD_CCtx_setParameter`. Stashes the value on the CCtx
/// for subsequent calls. For `compressionLevel`, behavior matches
/// `ZSTD_initCStream(level)`. For the frame flags, the next
/// compression call honors them.
pub fn ZSTD_CCtx_setParameter(cctx: &mut ZSTD_CCtx, param: ZSTD_cParameter, value: i32) -> usize {
    if cctx.streamStage != ZSTD_cStreamStage::zcss_init {
        if ZSTD_isUpdateAuthorized(param) {
            cctx.cParamsChanged = 1;
        } else {
            return ERROR(ErrorCode::StageWrong);
        }
    }
    if param == ZSTD_cParameter::ZSTD_c_nbWorkers && value != 0 && cctx.staticSize != 0 {
        // MT not compatible with static alloc
        return ERROR(ErrorCode::ParameterUnsupported);
    }
    ZSTD_CCtxParams_setParameter(&mut cctx.requestedParams, param, value)
}

/// Port of `ZSTD_CCtx_getParameter`. Reads a previously-set parameter.
pub fn ZSTD_CCtx_getParameter(cctx: &ZSTD_CCtx, param: ZSTD_cParameter, value: &mut i32) -> usize {
    ZSTD_CCtxParams_getParameter(&cctx.requestedParams, param, value)
}


/// Port of `ZSTD_ResetDirective` (`zstd.h:589`). Upstream fixes the
/// discriminants at 1/2/3 — not the Rust default 0/1/2. FFI callers
/// passing the numeric values directly rely on this.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ZSTD_ResetDirective {
    ZSTD_reset_session_only = 1,
    ZSTD_reset_parameters = 2,
    ZSTD_reset_session_and_parameters = 3,
}

/// Port of `ZSTD_estimateCCtxSize_usingCParams`. Returns a
/// conservative upper bound on the heap memory needed to compress
/// with the given cParams. Accounts for the hash table
/// (`1<<hashLog` u32s), chain table (`1<<chainLog` u32s), seq store
/// (~block-size worth of literals + sequences), and entropy tables
/// (~32 KB). This is an estimate — real allocation is done lazily
/// via `Vec`, and Rust's allocator may round up.
#[allow(clippy::too_many_arguments)]
fn ZSTD_estimateCCtxSize_usingCCtxParams_internal(
    cParams: &crate::compress::match_state::ZSTD_compressionParameters,
    ldmParams: &crate::compress::zstd_ldm::ldmParams_t,
    isStatic: bool,
    useRowMatchFinder: crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
    buffInSize: usize,
    buffOutSize: usize,
    pledgedSrcSize: u64,
    useSequenceProducer: bool,
    maxBlockSize: usize,
) -> usize {
    use crate::common::zstd_internal::WILDCOPY_OVERLENGTH;
    use crate::compress::zstd_cwksp::{ZSTD_cwksp_aligned64_alloc_size, ZSTD_cwksp_alloc_size};
    use crate::compress::zstd_ldm::ZSTD_ParamSwitch_e;

    // BOUNDED(1, 1 << windowLog, pledgedSrcSize)
    let windowSize = (1u64 << cParams.windowLog).min(pledgedSrcSize).max(1) as usize;
    let blockSize = crate::compress::match_state::ZSTD_resolveMaxBlockSize(maxBlockSize).min(windowSize);
    let maxNbSeq = ZSTD_maxNbSeq(blockSize, cParams.minMatch, useSequenceProducer);
    let tokenSpace = ZSTD_cwksp_alloc_size(WILDCOPY_OVERLENGTH + blockSize)
        + ZSTD_cwksp_aligned64_alloc_size(
            maxNbSeq * core::mem::size_of::<crate::compress::seq_store::SeqDef>(),
        )
        + 3 * ZSTD_cwksp_alloc_size(maxNbSeq * core::mem::size_of::<u8>());
    let tmpWorkSpace = ZSTD_cwksp_alloc_size(ZSTD_TMP_WORKSPACE_SIZE);
    // Rust: `ZSTD_compressedBlockState_t` is `{ entropy, rep[3] }`.
    let blockStateSpace = 2 * ZSTD_cwksp_alloc_size(
        core::mem::size_of::<[u32; 3]>() + core::mem::size_of::<ZSTD_entropyCTables_t>(),
    );
    let matchStateSize = ZSTD_sizeof_matchState(cParams, useRowMatchFinder, false, true);

    let ldmSpace = crate::compress::zstd_ldm::ZSTD_ldm_getTableSize(*ldmParams);
    if ERR_isError(matchStateSize) {
        return matchStateSize;
    }
    if ERR_isError(ldmSpace) {
        return ldmSpace;
    }
    let maxNbLdmSeq = crate::compress::zstd_ldm::ZSTD_ldm_getMaxNbSeq(*ldmParams, blockSize);
    let ldmSeqSpace = if ldmParams.enableLdm == ZSTD_ParamSwitch_e::ZSTD_ps_enable {
        ZSTD_cwksp_aligned64_alloc_size(
            maxNbLdmSeq * core::mem::size_of::<crate::compress::zstd_ldm::rawSeq>(),
        )
    } else {
        0
    };

    let bufferSpace = ZSTD_cwksp_alloc_size(buffInSize) + ZSTD_cwksp_alloc_size(buffOutSize);

    let cctxSpace = if isStatic {
        ZSTD_cwksp_alloc_size(core::mem::size_of::<ZSTD_CCtx>())
    } else {
        0
    };

    let maxNbExternalSeq = ZSTD_sequenceBound(blockSize);
    let externalSeqSpace = if useSequenceProducer {
        ZSTD_cwksp_aligned64_alloc_size(maxNbExternalSeq * core::mem::size_of::<ZSTD_Sequence>())
    } else {
        0
    };

    let components = [
        cctxSpace,
        tmpWorkSpace,
        blockStateSpace,
        ldmSpace,
        ldmSeqSpace,
        matchStateSize,
        tokenSpace,
        bufferSpace,
        externalSeqSpace,
    ];
    match components.into_iter().try_fold(0usize, usize::checked_add) {
        Some(size) if !ERR_isError(size) => size,
        _ => ERROR(ErrorCode::MemoryAllocation),
    }
}

pub(crate) const ZSTD_COMPRESS_SEQUENCES_WORKSPACE_SIZE: usize =
    core::mem::size_of::<u32>() * (MaxSeq as usize + 2);
pub(crate) const ZSTD_ENTROPY_WORKSPACE_SIZE: usize =
    crate::compress::huf_compress::HUF_WORKSPACE_SIZE + ZSTD_COMPRESS_SEQUENCES_WORKSPACE_SIZE;
const ZSTD_SEQ_ENCODE_WORKSPACE_SIZE: usize = 16 * 1024;
const ZSTD_SLIPBLOCK_WORKSPACESIZE: usize = 8208;
const ZSTD_TMP_WORKSPACE_SIZE: usize = if ZSTD_ENTROPY_WORKSPACE_SIZE > ZSTD_SLIPBLOCK_WORKSPACESIZE
{
    ZSTD_ENTROPY_WORKSPACE_SIZE
} else {
    ZSTD_SLIPBLOCK_WORKSPACESIZE
};

#[derive(Debug, Clone)]
pub struct ZSTD_entropyScratch {
    pub blockWorkspaceU32: Vec<u32>,
    pub entropyWorkspace: Vec<u8>,
    pub hufCount: Vec<u32>,
    pub hufHistWorkspace: Vec<u32>,
    pub hufBuildWorkspace: Vec<u32>,
    pub hufWriteWorkspace: Vec<u8>,
    pub seqCountWorkspace: Vec<u32>,
    pub seqEntropyWorkspace: Vec<u8>,
    pub seqHistWorkspace: Vec<u32>,
}

impl Default for ZSTD_entropyScratch {
    fn default() -> Self {
        Self::try_new().expect("could not allocate compression entropy workspace")
    }
}

impl ZSTD_entropyScratch {
    fn try_new() -> Option<Self> {
        use crate::common::try_filled_vec;
        use crate::compress::hist::HIST_WKSP_SIZE_U32;
        use crate::compress::huf_compress::{
            HUF_CTABLE_WORKSPACE_SIZE_U32, HUF_WRITE_CTABLE_WORKSPACE_SIZE,
        };
        let countWorkspaceSize = HIST_WKSP_SIZE_U32.max(MaxSeq as usize + 1);
        Some(Self {
            blockWorkspaceU32: try_filled_vec(countWorkspaceSize, 0)?,
            entropyWorkspace: try_filled_vec(ZSTD_ENTROPY_WORKSPACE_SIZE, 0)?,
            hufCount: try_filled_vec(256, 0)?,
            hufHistWorkspace: try_filled_vec(HIST_WKSP_SIZE_U32, 0)?,
            hufBuildWorkspace: try_filled_vec(HUF_CTABLE_WORKSPACE_SIZE_U32, 0)?,
            hufWriteWorkspace: try_filled_vec(HUF_WRITE_CTABLE_WORKSPACE_SIZE, 0)?,
            seqCountWorkspace: try_filled_vec(countWorkspaceSize, 0)?,
            seqEntropyWorkspace: try_filled_vec(ZSTD_SEQ_ENCODE_WORKSPACE_SIZE, 0)?,
            seqHistWorkspace: try_filled_vec(1024, 0)?,
        })
    }
}

#[inline]
fn ZSTD_static_compressedBlockState_size() -> usize {
    fn align_up(size: usize, align: usize) -> usize {
        (size + align - 1) & !(align - 1)
    }

    let huf_size = align_up(
        257 * core::mem::size_of::<HUF_CElt>() + core::mem::size_of::<u32>(),
        core::mem::align_of::<usize>(),
    );
    let fse_size = (FSE_CTABLE_SIZE_U32(OffFSELog, MaxOff)
        + FSE_CTABLE_SIZE_U32(MLFSELog, MaxML)
        + FSE_CTABLE_SIZE_U32(LLFSELog, MaxLL))
        * core::mem::size_of::<FSE_CTable>()
        + 3 * core::mem::size_of::<u32>();
    align_up(
        huf_size + fse_size + 3 * core::mem::size_of::<u32>(),
        core::mem::align_of::<usize>(),
    )
}

#[inline]
fn ZSTD_minStaticCCtxSize() -> usize {
    core::mem::size_of::<ZSTD_CCtx>()
        + ZSTD_TMP_WORKSPACE_SIZE
        + 2 * ZSTD_static_compressedBlockState_size()
}

/// Port of `ZSTD_estimateCCtxSize_usingCCtxParams` (`zstd_compress.c:1770`).
pub fn ZSTD_estimateCCtxSize_usingCCtxParams(params: &ZSTD_CCtx_params) -> usize {
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    let cParams = ZSTD_getCParamsFromCCtxParams(
        params,
        ZSTD_CONTENTSIZE_UNKNOWN,
        0,
        ZSTD_CParamMode_e::ZSTD_cpm_noAttachDict,
    );
    // Rust: invalid parameters are an error (upstream asserts).
    let rc = ZSTD_checkCParams(cParams);
    if ERR_isError(rc) {
        return rc;
    }
    // Upstream leaves `auto` unresolved here (LDM is then not counted).
    let mut ldmParams = params.ldmParams;
    let useRowMatchFinder = crate::compress::match_state::ZSTD_resolveRowMatchFinderMode(
        params.useRowMatchFinder,
        &cParams,
    );

    if params.nbWorkers > 0 {
        // Estimate CCtx size is supported for single-threaded compression only.
        return ERROR(ErrorCode::Generic);
    }
    if ldmParams.enableLdm == crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_enable {
        crate::compress::zstd_ldm::ZSTD_ldm_adjustParameters(&mut ldmParams, &cParams);
    }
    // estimateCCtxSize is for one-shot compression. So no buffers should
    // be needed.
    ZSTD_estimateCCtxSize_usingCCtxParams_internal(
        &cParams,
        &ldmParams,
        true,
        useRowMatchFinder,
        0,
        0,
        ZSTD_CONTENTSIZE_UNKNOWN,
        ZSTD_hasExtSeqProd(params),
        params.maxBlockSize,
    )
}

/// Port of `ZSTD_estimateCCtxSize_usingCParams` (`zstd_compress.c:1789`).
pub fn ZSTD_estimateCCtxSize_usingCParams(
    cParams: crate::compress::match_state::ZSTD_compressionParameters,
) -> usize {
    use crate::compress::zstd_ldm::ZSTD_ParamSwitch_e;
    // Rust: invalid parameters are an error (upstream asserts).
    let rc = ZSTD_checkCParams(cParams);
    if ERR_isError(rc) {
        return rc;
    }
    let mut initialParams = ZSTD_makeCCtxParamsFromCParams(cParams);
    if crate::compress::match_state::ZSTD_rowMatchFinderSupported(cParams.strategy) {
        // Pick bigger of not using and using row-based matchfinder for greedy and lazy strategies
        initialParams.useRowMatchFinder = ZSTD_ParamSwitch_e::ZSTD_ps_disable;
        let noRowCCtxSize = ZSTD_estimateCCtxSize_usingCCtxParams(&initialParams);
        initialParams.useRowMatchFinder = ZSTD_ParamSwitch_e::ZSTD_ps_enable;
        let rowCCtxSize = ZSTD_estimateCCtxSize_usingCCtxParams(&initialParams);
        noRowCCtxSize.max(rowCCtxSize)
    } else {
        ZSTD_estimateCCtxSize_usingCCtxParams(&initialParams)
    }
}

/// Port of `ZSTD_estimateCCtxSize_internal` (`zstd_compress.c:1806`).
fn ZSTD_estimateCCtxSize_internal(compressionLevel: i32) -> usize {
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    let srcSizeTiers = [16u64 * 1024, 128 * 1024, 256 * 1024, ZSTD_CONTENTSIZE_UNKNOWN];
    let mut largestSize = 0usize;
    for tier in srcSizeTiers {
        // Choose the set of cParams for a given level across all srcSizes that give the largest cctxSize
        let cParams = ZSTD_getCParams_internal(
            compressionLevel,
            tier,
            0,
            ZSTD_CParamMode_e::ZSTD_cpm_noAttachDict,
        );
        largestSize = largestSize.max(ZSTD_estimateCCtxSize_usingCParams(cParams));
    }
    largestSize
}

/// Port of `ZSTD_estimateCCtxSize` (`zstd_compress.c:1819`).
pub fn ZSTD_estimateCCtxSize(compressionLevel: i32) -> usize {
    let mut memBudget = 0usize;
    // Rust: levels above the maximum use its parameters, so stop there
    // (upstream's `level++` loop overflows for INT_MAX).
    for level in compressionLevel.min(1)..=compressionLevel.min(ZSTD_MAX_CLEVEL) {
        // Ensure monotonically increasing memory usage as compression level increases
        let newMB = ZSTD_estimateCCtxSize_internal(level);
        if newMB > memBudget {
            memBudget = newMB;
        }
    }
    memBudget
}

/// Port of `ZSTD_estimateCStreamSize_usingCCtxParams` (`zstd_compress.c:1831`).
pub fn ZSTD_estimateCStreamSize_usingCCtxParams(params: &ZSTD_CCtx_params) -> usize {
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    if params.nbWorkers > 0 {
        // Estimate CCtx size is supported for single-threaded compression only.
        return ERROR(ErrorCode::Generic);
    }
    let cParams = ZSTD_getCParamsFromCCtxParams(
        params,
        ZSTD_CONTENTSIZE_UNKNOWN,
        0,
        ZSTD_CParamMode_e::ZSTD_cpm_noAttachDict,
    );
    // Rust: invalid parameters are an error (upstream asserts).
    let rc = ZSTD_checkCParams(cParams);
    if ERR_isError(rc) {
        return rc;
    }
    // Upstream leaves `auto` unresolved here (LDM is then not counted).
    let mut ldmParams = params.ldmParams;
    let blockSize = crate::compress::match_state::ZSTD_resolveMaxBlockSize(params.maxBlockSize)
        .min(1usize << cParams.windowLog);
    let inBuffSize = if params.inBufferMode == ZSTD_bufferMode_e::ZSTD_bm_buffered {
        (1usize << cParams.windowLog) + blockSize
    } else {
        0
    };
    let outBuffSize = if params.outBufferMode == ZSTD_bufferMode_e::ZSTD_bm_buffered {
        ZSTD_compressBound(blockSize) + 1
    } else {
        0
    };
    // Upstream resolves from the raw `params->cParams` here (strategy 0
    // when only a level is set), unlike the CCtx estimate.
    let useRowMatchFinder = crate::compress::match_state::ZSTD_resolveRowMatchFinderMode(
        params.useRowMatchFinder,
        &params.cParams,
    );

    if ldmParams.enableLdm == crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_enable {
        crate::compress::zstd_ldm::ZSTD_ldm_adjustParameters(&mut ldmParams, &cParams);
    }
    ZSTD_estimateCCtxSize_usingCCtxParams_internal(
        &cParams,
        &ldmParams,
        true,
        useRowMatchFinder,
        inBuffSize,
        outBuffSize,
        ZSTD_CONTENTSIZE_UNKNOWN,
        ZSTD_hasExtSeqProd(params),
        params.maxBlockSize,
    )
}

/// Port of `ZSTD_estimateCStreamSize_usingCParams` (`zstd_compress.c:1855`).
pub fn ZSTD_estimateCStreamSize_usingCParams(
    cParams: crate::compress::match_state::ZSTD_compressionParameters,
) -> usize {
    use crate::compress::zstd_ldm::ZSTD_ParamSwitch_e;
    // Rust: invalid parameters are an error (upstream asserts).
    let rc = ZSTD_checkCParams(cParams);
    if ERR_isError(rc) {
        return rc;
    }
    let mut initialParams = ZSTD_makeCCtxParamsFromCParams(cParams);
    if crate::compress::match_state::ZSTD_rowMatchFinderSupported(cParams.strategy) {
        // Pick bigger of not using and using row-based matchfinder for greedy and lazy strategies
        initialParams.useRowMatchFinder = ZSTD_ParamSwitch_e::ZSTD_ps_disable;
        let noRowCCtxSize = ZSTD_estimateCStreamSize_usingCCtxParams(&initialParams);
        initialParams.useRowMatchFinder = ZSTD_ParamSwitch_e::ZSTD_ps_enable;
        let rowCCtxSize = ZSTD_estimateCStreamSize_usingCCtxParams(&initialParams);
        noRowCCtxSize.max(rowCCtxSize)
    } else {
        ZSTD_estimateCStreamSize_usingCCtxParams(&initialParams)
    }
}

/// Port of `ZSTD_estimateCStreamSize_internal` (`zstd_compress.c:1872`).
fn ZSTD_estimateCStreamSize_internal(compressionLevel: i32) -> usize {
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    let cParams = ZSTD_getCParams_internal(
        compressionLevel,
        ZSTD_CONTENTSIZE_UNKNOWN,
        0,
        ZSTD_CParamMode_e::ZSTD_cpm_noAttachDict,
    );
    ZSTD_estimateCStreamSize_usingCParams(cParams)
}

/// Port of `ZSTD_estimateCStreamSize` (`zstd_compress.c:1878`).
pub fn ZSTD_estimateCStreamSize(compressionLevel: i32) -> usize {
    let mut memBudget = 0usize;
    // Rust: levels above the maximum use its parameters, so stop there
    // (upstream's `level++` loop overflows for INT_MAX).
    for level in compressionLevel.min(1)..=compressionLevel.min(ZSTD_MAX_CLEVEL) {
        let newMB = ZSTD_estimateCStreamSize_internal(level);
        if newMB > memBudget {
            memBudget = newMB;
        }
    }
    memBudget
}

std::thread_local! {
    static ZSTD_COMPRESS_CCTX: std::cell::RefCell<Option<Box<ZSTD_CCtx>>> =
        const { std::cell::RefCell::new(None) };
}



/// Port of `ZSTD_CDict`. Pre-digested compression dictionary. In
/// upstream, this caches a `ZSTD_MatchState_t` plus entropy / repcode
/// seeds so successive `ZSTD_compress_usingCDict` calls can attach or
/// copy the prebuilt dictionary state instead of rescanning the input
/// bytes from scratch.
/// Shared handle to a digested compression dictionary.
///
/// Upstream's CCtx keeps a `const ZSTD_CDict*`. `ZSTD_CCtx_refCDict` takes a
/// `&ZSTD_CDict` with no lifetime tie to the CCtx, so the CCtx holds a clone
/// of this handle instead. Cloning bumps a reference count rather than copying
/// the dictionary, match-state tables and entropy tables. Reads go through
/// `Deref`; writes (only during creation) use copy-on-write.
#[derive(Debug, Clone)]
pub struct ZSTD_CDict(std::sync::Arc<ZSTD_CDict_s>);

impl core::ops::Deref for ZSTD_CDict {
    type Target = ZSTD_CDict_s;
    #[inline]
    fn deref(&self) -> &ZSTD_CDict_s {
        &self.0
    }
}

impl core::ops::DerefMut for ZSTD_CDict {
    #[inline]
    fn deref_mut(&mut self) -> &mut ZSTD_CDict_s {
        std::sync::Arc::make_mut(&mut self.0)
    }
}

impl From<ZSTD_CDict_s> for ZSTD_CDict {
    fn from(inner: ZSTD_CDict_s) -> Self {
        Self(std::sync::Arc::new(inner))
    }
}

/// Upstream `struct ZSTD_CDict_s`: the dictionary data behind a
/// [`ZSTD_CDict`] handle.
#[derive(Debug, Clone)]
pub struct ZSTD_CDict_s {
    pub(crate) dictContent: Vec<u8>,
    pub(crate) dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
    pub(crate) compressionLevel: i32,
    /// Parsed dictID (0 for raw-content dicts / any dict without the
    /// `ZSTD_MAGIC_DICTIONARY` prefix).
    pub(crate) dictID: u32,
    /// cParams derived from level + dictSize at creation time.
    /// Mirrors upstream's `cdict->matchState.cParams` — exposed via
    /// `ZSTD_getCParamsFromCDict` so callers can inspect the CDict's
    /// strategy without re-deriving from the level.
    pub(crate) cParams: crate::compress::match_state::ZSTD_compressionParameters,
    /// Resolved row-matchfinder mode captured at CDict creation.
    pub(crate) useRowMatchFinder: crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
    /// Cached entropy tables parsed from a zstd-format dictionary.
    pub(crate) entropy: ZSTD_entropyCTables_t,
    /// Cached repcode history parsed from a zstd-format dictionary.
    pub(crate) rep: [u32; 3],
    /// Upstream `matchState.dedicatedDictSearch`.
    pub(crate) dedicatedDictSearch: i32,
    /// Cached match-state tables seeded from the dictionary content.
    /// These back both the attach-CDict path (`dictMatchState`) and
    /// the copy-CDict path that clones pre-filled tables into the
    /// working CCtx.
    pub(crate) matchState: std::sync::Arc<crate::compress::match_state::ZSTD_MatchState_t>,
    /// Upstream custom allocator bundle requested for this CDict.
    pub(crate) customMem: ZSTD_customMem,
}

/// Port of `ZSTD_createCDict` (`zstd_compress.c:5707`).
pub fn ZSTD_createCDict(dict: &[u8], compressionLevel: i32) -> Option<Box<ZSTD_CDict>> {
    use crate::decompress::zstd_ddict::{ZSTD_dictContentType_e, ZSTD_dictLoadMethod_e};
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    let cParams = ZSTD_getCParams_internal(
        compressionLevel,
        ZSTD_CONTENTSIZE_UNKNOWN,
        dict.len(),
        ZSTD_CParamMode_e::ZSTD_cpm_createCDict,
    );
    let mut cdict = ZSTD_createCDict_advanced(
        dict,
        ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
        ZSTD_dictContentType_e::ZSTD_dct_auto,
        cParams,
    )?;
    cdict.compressionLevel = if compressionLevel == 0 {
        ZSTD_CLEVEL_DEFAULT
    } else {
        compressionLevel
    };
    Some(cdict)
}

/// Port of `ZSTD_getDictID_fromCDict`. Reads the dictID parsed at
/// CDict creation time — 0 for raw-content dicts.
#[inline]
pub fn ZSTD_getDictID_fromCDict(cdict: &ZSTD_CDict) -> u32 {
    cdict.dictID
}

/// Port of `ZSTD_createCDict_byReference` (`zstd_compress.c:5718`). Rust:
/// the CDict still owns a copy (a borrow would need a lifetime on the
/// CDict).
pub fn ZSTD_createCDict_byReference(dict: &[u8], compressionLevel: i32) -> Option<Box<ZSTD_CDict>> {
    use crate::decompress::zstd_ddict::{ZSTD_dictContentType_e, ZSTD_dictLoadMethod_e};
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    let cParams = ZSTD_getCParams_internal(
        compressionLevel,
        ZSTD_CONTENTSIZE_UNKNOWN,
        dict.len(),
        ZSTD_CParamMode_e::ZSTD_cpm_createCDict,
    );
    let mut cdict = ZSTD_createCDict_advanced(
        dict,
        ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef,
        ZSTD_dictContentType_e::ZSTD_dct_auto,
        cParams,
    )?;
    cdict.compressionLevel = if compressionLevel == 0 {
        ZSTD_CLEVEL_DEFAULT
    } else {
        compressionLevel
    };
    Some(cdict)
}

/// Port of `ZSTD_createCDict_advanced` (`zstd_compress.c:5662`).
pub fn ZSTD_createCDict_advanced(
    dict: &[u8],
    dictLoadMethod: crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e,
    dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
    cParams: crate::compress::match_state::ZSTD_compressionParameters,
) -> Option<Box<ZSTD_CDict>> {
    let mut cctxParams = ZSTD_CCtx_params::default();
    let _ = ZSTD_CCtxParams_init(&mut cctxParams, 0);
    cctxParams.cParams = cParams;
    ZSTD_createCDict_advanced2(dict, dictLoadMethod, dictContentType, &cctxParams)
}

/// Upstream `ZSTD_USE_CDICT_PARAMS_SRCSIZE_CUTOFF` (`zstd_compress.c:5256`).
/// Threshold below which `ZSTD_compressBegin_usingCDict_*` uses the
/// CDict's cParams verbatim instead of re-deriving from level+size.
pub const ZSTD_USE_CDICT_PARAMS_SRCSIZE_CUTOFF: u64 = 128 * 1024;

/// Upstream `ZSTD_USE_CDICT_PARAMS_DICTSIZE_MULTIPLIER` (`zstd_compress.c:5257`).
/// Keeps CDict's cParams when `pledgedSrcSize < dictSize * MULTIPLIER`.
pub const ZSTD_USE_CDICT_PARAMS_DICTSIZE_MULTIPLIER: u64 = 6;

/// Upstream `attachDictSizeCutoffs` (`zstd_compress.c:2320`).
/// Per-strategy cutoff: below this source size, upstream prefers to
/// attach the CDict's match state in place; above, it prefers to
/// copy. Indexed by strategy 1..=9 (index 0 is unused).
pub const attachDictSizeCutoffs: [usize; 10] = [
    8 * 1024,  // unused (strategy = 0)
    8 * 1024,  // ZSTD_fast
    16 * 1024, // ZSTD_dfast
    32 * 1024, // ZSTD_greedy
    32 * 1024, // ZSTD_lazy
    32 * 1024, // ZSTD_lazy2
    32 * 1024, // ZSTD_btlazy2
    32 * 1024, // ZSTD_btopt
    8 * 1024,  // ZSTD_btultra
    8 * 1024,  // ZSTD_btultra2
];

/// Port of `ZSTD_getCParamMode` (`zstd_compress.c:5983`). Returns
/// `cpm_attachDict` when a CDict is present and
/// `ZSTD_shouldAttachDict` would attach it; otherwise `cpm_noAttachDict`.
/// Used by `ZSTD_compressBegin_*` to pick the right cParam-derivation
/// table row.
pub fn ZSTD_getCParamMode(
    cdict: Option<&ZSTD_CDict>,
    params: &ZSTD_CCtx_params,
    pledgedSrcSize: u64,
) -> ZSTD_CParamMode_e {
    match cdict {
        Some(c) if ZSTD_shouldAttachDict(c, params, pledgedSrcSize) => {
            ZSTD_CParamMode_e::ZSTD_cpm_attachDict
        }
        _ => ZSTD_CParamMode_e::ZSTD_cpm_noAttachDict,
    }
}

/// Port of `ZSTD_compressionStage_e` (`zstd_compress_internal.h:46`).
/// Lifecycle stage of a CCtx: `created` → `init` (post-begin) →
/// `ongoing` (after first block) → `ending` (epilogue pending).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZSTD_compressionStage_e {
    #[default]
    ZSTDcs_created = 0,
    ZSTDcs_init = 1,
    ZSTDcs_ongoing = 2,
    ZSTDcs_ending = 3,
}

/// Port of `ZSTD_cStreamStage` (`zstd_compress_internal.h:47`). CStream
/// ingest sub-stage: `init` → `load` (consuming caller input) →
/// `flush` (draining output to caller).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZSTD_cStreamStage {
    #[default]
    zcss_init = 0,
    zcss_load = 1,
    zcss_flush = 2,
}

/// Port of `ZSTD_buffered_policy_e` (`zstd_compress_internal.h`). Tells
/// `ZSTD_resetCCtx_internal` whether to allocate the streaming
/// in/out buffers or skip them (one-shot compression).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZSTD_buffered_policy_e {
    #[default]
    ZSTDb_not_buffered = 0,
    ZSTDb_buffered = 1,
}

/// Port of upstream `ZSTD_bufferMode_e` (`zstd_internal.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZSTD_bufferMode_e {
    #[default]
    ZSTD_bm_buffered = 0,
    ZSTD_bm_stable = 1,
}

/// Port of `ZSTD_copyBlockSequences` (`zstd_compress.c:3453`). After
/// the match finder has populated `seqStore`, this function translates
/// the internal `SeqDef[]` representation (offBase + optional long-
/// length flag) into caller-visible `ZSTD_Sequence[]` entries and
/// appends them to `outSeqs[seqIndex..]`. Also appends a final
/// `{ll=lastLiterals, ml=0, off=0, rep=0}` block-delimiter entry.
///
/// `prevRepcodes` is the repcode history *before* this block; it's
/// walked forward as each sequence is emitted to resolve
/// repcode-flavored offBases to raw offsets.
///
/// Returns `0` on success or a zstd error when `outSeqs` is too small.
pub fn ZSTD_copyBlockSequences(
    seqCollector: &mut SeqCollector,
    outSeqs: &mut [ZSTD_Sequence],
    seqStore: &SeqStore_t,
    prevRepcodes: &[u32; crate::compress::seq_store::ZSTD_REP_NUM],
) -> usize {
    use crate::common::error::{ErrorCode, ERROR};
    use crate::compress::seq_store::{
        Repcodes_t, ZSTD_longLengthType_e, ZSTD_updateRep, MINMATCH, OFFBASE_IS_REPCODE,
        OFFBASE_TO_OFFSET, OFFBASE_TO_REPCODE,
    };
    let nbInSequences = seqStore.sequences.len();
    let nbInLiterals = seqStore.literals.len();
    let nbOutSequences = nbInSequences + 1;
    let dst_start = seqCollector.seqIndex;
    if nbOutSequences > seqCollector.maxSequences.saturating_sub(dst_start) {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }

    let mut repcodes = Repcodes_t { rep: *prevRepcodes };
    let mut nbOutLiterals: u32 = 0;
    for i in 0..nbInSequences {
        let inSeq = seqStore.sequences[i];
        let out = &mut outSeqs[dst_start + i];
        out.litLength = inSeq.litLength as u32;
        out.matchLength = (inSeq.mlBase as u32).wrapping_add(MINMATCH);
        out.rep = 0;

        if i as u32 == seqStore.longLengthPos {
            match seqStore.longLengthType {
                ZSTD_longLengthType_e::ZSTD_llt_literalLength => out.litLength += 0x10000,
                ZSTD_longLengthType_e::ZSTD_llt_matchLength => out.matchLength += 0x10000,
                ZSTD_longLengthType_e::ZSTD_llt_none => {}
            }
        }

        let rawOffset = if OFFBASE_IS_REPCODE(inSeq.offBase) {
            let repcode = OFFBASE_TO_REPCODE(inSeq.offBase);
            out.rep = repcode;
            if out.litLength != 0 {
                repcodes.rep[(repcode - 1) as usize]
            } else if repcode == 3 {
                repcodes.rep[0].wrapping_sub(1) // U32 wrap as upstream
            } else {
                repcodes.rep[repcode as usize]
            }
        } else {
            OFFBASE_TO_OFFSET(inSeq.offBase)
        };
        out.offset = rawOffset;

        ZSTD_updateRep(
            &mut repcodes.rep,
            inSeq.offBase,
            (inSeq.litLength == 0) as u32,
        );

        nbOutLiterals += out.litLength;
    }

    // Block delimiter: trailing literals with ml=0, off=0.
    let lastLLSize = (nbInLiterals as u32).saturating_sub(nbOutLiterals);
    let tail = &mut outSeqs[dst_start + nbInSequences];
    tail.litLength = lastLLSize;
    tail.matchLength = 0;
    tail.offset = 0;
    tail.rep = 0;

    seqCollector.seqIndex += nbOutSequences;
    0
}

/// Rust-only helper: mirrors `ZSTD_copyBlockSequences` for the
/// superblock/targetCBlockSize path, which subdivides a single block's
/// `seqStore` into multiple sub-block delimiter entries.
fn ZSTD_copySuperBlockSequences(
    seqCollector: &mut SeqCollector,
    outSeqs: &mut [ZSTD_Sequence],
    seqStore: &SeqStore_t,
    prevRepcodes: &[u32; crate::compress::seq_store::ZSTD_REP_NUM],
    prevEntropy: &ZSTD_entropyCTables_t,
    nextEntropy: &mut ZSTD_entropyCTables_t,
    appliedParams: &ZSTD_CCtx_params,
    scratch: &mut ZSTD_entropyScratch,
) -> usize {
    use crate::compress::seq_store::{ZSTD_deriveSeqStoreChunk, ZSTD_updateRep};
    use crate::compress::zstd_compress_superblock::{
        sizeBlockSequences, ZSTD_estimateSubBlockSize,
    };
    const BYTESCALE: usize = 256;

    let nbSeqs = seqStore.sequences.len();
    if nbSeqs == 0 {
        return ZSTD_copyBlockSequences(seqCollector, outSeqs, seqStore, prevRepcodes);
    }

    let mut entropyMetadata = ZSTD_entropyCTablesMetadata_t::default();
    let rc = ZSTD_buildBlockEntropyStats(
        &mut ZSTD_deriveSeqStoreChunk(seqStore, 0, nbSeqs),
        prevEntropy,
        nextEntropy,
        appliedParams,
        &mut entropyMetadata,
        scratch,
    );
    if ERR_isError(rc) {
        return rc;
    }

    let mut currentRepcodes = *prevRepcodes;
    let mut sp = 0usize;
    let minTarget = ZSTD_TARGETCBLOCKSIZE_MIN as usize;
    let targetCBlockSize = minTarget.max(appliedParams.targetCBlockSize);
    let writeLitEntropy = (entropyMetadata.hufMetadata.hType
        == crate::decompress::zstd_decompress_block::SymbolEncodingType_e::set_compressed)
        as i32;
    let writeSeqEntropy = 1i32;

    let ebs = ZSTD_estimateSubBlockSize(
        &seqStore.literals,
        &seqStore.ofCode,
        &seqStore.llCode,
        &seqStore.mlCode,
        nbSeqs,
        nextEntropy,
        &entropyMetadata,
        &mut scratch.hufCount,
        &mut scratch.seqCountWorkspace,
        &mut scratch.blockWorkspaceU32,
        writeLitEntropy != 0,
        writeSeqEntropy != 0,
    );
    let avgLitCost = if !seqStore.literals.is_empty() {
        (ebs.estLitSize * BYTESCALE) / seqStore.literals.len()
    } else {
        BYTESCALE
    };
    let avgSeqCost = ((ebs.estBlockSize - ebs.estLitSize) * BYTESCALE) / nbSeqs;
    let nbSubBlocks = ((ebs.estBlockSize + (targetCBlockSize / 2)) / targetCBlockSize).max(1);
    let avgBlockBudget = (ebs.estBlockSize * BYTESCALE) / nbSubBlocks;

    for n in 0..(nbSubBlocks.saturating_sub(1)) {
        let seqCount = sizeBlockSequences(
            &seqStore.sequences[sp..],
            seqStore.sequences.len() - sp,
            avgBlockBudget,
            avgLitCost,
            avgSeqCost,
            (n == 0) as i32,
        );
        if sp + seqCount == seqStore.sequences.len() || seqCount == 0 {
            break;
        }

        let chunk = ZSTD_deriveSeqStoreChunk(seqStore, sp, sp + seqCount);
        let rc = ZSTD_copyBlockSequences(seqCollector, outSeqs, &chunk, &currentRepcodes);
        if ERR_isError(rc) {
            return rc;
        }

        for seqIdx in sp..sp + seqCount {
            let ll0 = (seqStore.sequences[seqIdx].litLength == 0) as u32;
            ZSTD_updateRep(
                &mut currentRepcodes,
                seqStore.sequences[seqIdx].offBase,
                ll0,
            );
        }
        sp += seqCount;
    }

    let chunk = ZSTD_deriveSeqStoreChunk(seqStore, sp, seqStore.sequences.len());
    ZSTD_copyBlockSequences(seqCollector, outSeqs, &chunk, &currentRepcodes)
}

/// Port of `ZSTD_inBuffer` (`zstd.h:701`). Public-API cursor struct
/// used by the streaming compression / decompression APIs — the
/// caller hands the compressor a buffer and the compressor advances
/// `pos` to reflect how much it consumed.
///
/// Rust-native streaming ports (`ZSTD_compressStream` etc.) accept
/// slices directly, but this struct is exposed so callers porting
/// C code can keep their idiom.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZSTD_inBuffer<'a> {
    pub src: Option<&'a [u8]>,
    pub size: usize,
    pub pos: usize,
}

/// Port of `ZSTD_outBuffer` (`zstd.h:707`). Symmetric with
/// `ZSTD_inBuffer` for the output side.
#[derive(Debug, Default)]
pub struct ZSTD_outBuffer<'a> {
    pub dst: Option<&'a mut [u8]>,
    pub size: usize,
    pub pos: usize,
}

/// Rust-port equivalent of upstream `ZSTD_sequenceProducer_F`
/// (`zstd.h:2931`). The callback emits a block-local parse into
/// `outSeqs` and returns the number of populated entries.
///
/// `sequenceProducerState` remains the upstream-style opaque user
/// pointer slot, represented here as a `usize`.
/// An unwinding panic is treated as `SequenceProducerFailed`, with
/// software match-finder fallback when enabled.
pub type ZSTD_sequenceProducer_F = fn(
    sequenceProducerState: usize,
    outSeqs: &mut [ZSTD_Sequence],
    src: &[u8],
    dict: &[u8],
    compressionLevel: i32,
    windowSize: usize,
) -> usize;

/// Port of `ZSTD_postProcessSequenceProducerResult` (`zstd_compress.c:3198`).
/// Validates sequences returned by an external sequence producer
/// (`ZSTD_registerSequenceProducer` API) and appends a block-delimiter
/// sentinel if the caller didn't already emit one. Returns the new
/// sequence count, or a zstd error on invalid input.
///
/// Contract:
///   - `nbExternalSeqs == 0 && srcSize > 0` ⇒ producer failed.
///   - `nbExternalSeqs > outSeqs.len()` ⇒ producer overshot capacity.
///   - `srcSize == 0` ⇒ write a single zero-delimiter, return 1.
///   - Otherwise append `{0, 0, 0, 0}` if the tail sequence isn't
///     already a delimiter.
pub fn ZSTD_postProcessSequenceProducerResult(
    outSeqs: &mut [ZSTD_Sequence],
    nbExternalSeqs: usize,
    srcSize: usize,
) -> usize {
    use crate::common::error::{ErrorCode, ERROR};
    let outSeqsCapacity = outSeqs.len();
    if nbExternalSeqs > outSeqsCapacity {
        return ERROR(ErrorCode::SequenceProducerFailed);
    }
    if nbExternalSeqs == 0 && srcSize > 0 {
        return ERROR(ErrorCode::SequenceProducerFailed);
    }
    if srcSize == 0 {
        if outSeqsCapacity == 0 {
            return ERROR(ErrorCode::DstSizeTooSmall);
        }
        outSeqs[0] = ZSTD_Sequence::default();
        return 1;
    }
    let lastSeq = outSeqs[nbExternalSeqs - 1];
    if lastSeq.offset == 0 && lastSeq.matchLength == 0 {
        return nbExternalSeqs;
    }
    if nbExternalSeqs == outSeqsCapacity {
        return ERROR(ErrorCode::SequenceProducerFailed);
    }
    outSeqs[nbExternalSeqs] = ZSTD_Sequence::default();
    nbExternalSeqs + 1
}

/// Port of `SeqCollector` (`zstd_compress_internal.h:355`). Toggles a
/// shadow-collection mode on the compressor: when `collectSequences`
/// is set, the block-compress path emits discovered sequences into
/// the caller's `outSeqs` buffer instead of (or in addition to)
/// serializing them. Used by `ZSTD_generateSequences`.
///
/// Rust-port note: upstream stores `ZSTD_Sequence*` directly — our
/// port defers the slice until the call site via an index range into
/// a separate `outSeqs` buffer the caller owns.
#[derive(Debug, Clone, Copy, Default)]
pub struct SeqCollector {
    /// Non-zero when `ZSTD_compressBlock_internal` should divert
    /// match-finder output into the caller's `outSeqs` slice.
    pub collectSequences: i32,
    /// How many sequences have been written so far.
    pub seqIndex: usize,
    /// Max count the caller's buffer can hold.
    pub maxSequences: usize,
}

/// Port of `ZSTD_SequencePosition` (`zstd_compress_internal.h:1517`).
/// Cursor tracking for caller-supplied `ZSTD_Sequence` arrays —
/// `(idx, posInSequence, posInSrc)` identifies where the next block
/// boundary starts when transferring sequences across block splits.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZSTD_SequencePosition {
    /// Index in the caller's `ZSTD_Sequence[]`.
    pub idx: u32,
    /// Byte position within sequence `idx` — nonzero when a sequence
    /// straddles a block boundary and was partly consumed by the
    /// previous block. The sum of its lengths may exceed `u32`.
    pub posInSequence: u64,
    /// Running count of source bytes consumed by sequences so far.
    pub posInSrc: usize,
}

/// Port of `blockSize_explicitDelimiter` (`zstd_compress.c:6920`).
/// Walks a caller-supplied `ZSTD_Sequence[]` starting at `seqPos.idx`
/// summing litLength + matchLength until it hits a delimiter entry
/// (`offset == 0`). Returns the total uncompressed bytes the next
/// block will cover, or a zstd error if the sequence array ends
/// before a delimiter, or a delimiter carries a non-zero matchLength.
pub fn blockSize_explicitDelimiter(
    inSeqs: &[ZSTD_Sequence],
    seqPos: ZSTD_SequencePosition,
) -> usize {
    use crate::common::error::{ErrorCode, ERROR};
    let mut spos = seqPos.idx as usize;
    let mut blockSize: u64 = 0;
    let mut end = false;
    while spos < inSeqs.len() {
        let seq = inSeqs[spos];
        end = seq.offset == 0;
        blockSize += u64::from(seq.litLength) + u64::from(seq.matchLength);
        // sequences incorrectly define a too large block
        if blockSize > ZSTD_BLOCKSIZE_MAX as u64 {
            return ERROR(ErrorCode::ExternalSequencesInvalid);
        }
        if end {
            if seq.matchLength != 0 {
                return ERROR(ErrorCode::ExternalSequencesInvalid);
            }
            break;
        }
        spos += 1;
    }
    if !end {
        return ERROR(ErrorCode::ExternalSequencesInvalid);
    }
    blockSize as usize
}

/// Port of `determine_blockSize` (`zstd_compress.c:6942`). Dispatches
/// on `ZSTD_SequenceFormat_e`: for `noBlockDelimiters` returns
/// `min(remaining, blockSize)` (a "target" size), for
/// `explicitBlockDelimiters` returns the explicit-delimiter sum,
/// validating against `blockSize` and `remaining` upper bounds.
pub fn determine_blockSize(
    mode: ZSTD_SequenceFormat_e,
    blockSize: usize,
    remaining: usize,
    inSeqs: &[ZSTD_Sequence],
    seqPos: ZSTD_SequencePosition,
) -> usize {
    use crate::common::error::{ERR_isError, ErrorCode, ERROR};
    if mode == ZSTD_SequenceFormat_e::ZSTD_sf_noBlockDelimiters {
        return remaining.min(blockSize);
    }
    let explicit = blockSize_explicitDelimiter(inSeqs, seqPos);
    if ERR_isError(explicit) {
        return explicit;
    }
    if explicit > blockSize {
        return ERROR(ErrorCode::ExternalSequencesInvalid);
    }
    if explicit > remaining {
        return ERROR(ErrorCode::ExternalSequencesInvalid);
    }
    explicit
}

/// Port of `ZSTD_SequenceFormat_e` (`zstd.h:1581`). Tells the
/// caller-supplied-sequences path whether block boundaries are
/// explicit `{0,0,X,0}` delimiters or implicit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZSTD_SequenceFormat_e {
    #[default]
    ZSTD_sf_noBlockDelimiters = 0,
    ZSTD_sf_explicitBlockDelimiters = 1,
}

/// Port of `ZSTD_sizeof_matchState` (`zstd_compress.c:1669`). Byte
/// count needed to hold the hash + chain + hashLog3 tables plus
/// optional opt-parser scratch when the strategy is `btopt`+. Used
/// by `ZSTD_estimateCDictSize_advanced` and
/// `ZSTD_estimateCCtxSize_*`.
///
/// Our port skips the cwksp alignment wrappers (our tables are
/// `Vec<u32>` and take only the raw element count × 4 bytes) and the
/// `slackSpace` reserve (an ASAN-redzone allowance), and keeps the
/// lazy row-tag table + opt-parser tables as their byte counts.
pub fn ZSTD_sizeof_matchState(
    cParams: &crate::compress::match_state::ZSTD_compressionParameters,
    useRowMatchFinder: crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
    enableDedicatedDictSearch: bool,
    forCCtx: bool,
) -> usize {
    use crate::compress::match_state::{ZSTD_allocateChainTable, ZSTD_rowMatchFinderUsed};
    use crate::compress::zstd_compress_sequences::ZSTD_btopt;

    let chainSize = if ZSTD_allocateChainTable(
        cParams.strategy,
        useRowMatchFinder,
        (enableDedicatedDictSearch && !forCCtx) as u32,
    ) {
        1usize << cParams.chainLog
    } else {
        0
    };
    let hSize: usize = 1 << cParams.hashLog;
    let hashLog3 = if forCCtx && cParams.minMatch == 3 {
        ZSTD_HASHLOG3_MAX.min(cParams.windowLog)
    } else {
        0
    };
    let h3Size: usize = if hashLog3 != 0 { 1 << hashLog3 } else { 0 };
    let Some(tableSpace) = (chainSize + hSize + h3Size).checked_mul(core::mem::size_of::<u32>())
    else {
        return ERROR(ErrorCode::MemoryAllocation);
    };

    let optPotentialSpace = {
        use crate::compress::zstd_cwksp::ZSTD_cwksp_aligned64_alloc_size as a64;
        use crate::compress::zstd_opt::{ZSTD_match_t, ZSTD_optimal_t};
        let u32s = core::mem::size_of::<u32>();
        a64((MaxML + 1) as usize * u32s)
            + a64((MaxLL + 1) as usize * u32s)
            + a64((MaxOff + 1) as usize * u32s)
            + a64((1usize << Litbits) * u32s)
            + a64(ZSTD_OPT_SIZE * core::mem::size_of::<ZSTD_match_t>())
            + a64(ZSTD_OPT_SIZE * core::mem::size_of::<ZSTD_optimal_t>())
    };
    let lazyAdditionalSpace = if ZSTD_rowMatchFinderUsed(cParams.strategy, useRowMatchFinder) {
        crate::compress::zstd_cwksp::ZSTD_cwksp_aligned64_alloc_size(hSize)
    } else {
        0
    };
    let optSpace = if forCCtx && cParams.strategy >= ZSTD_btopt {
        optPotentialSpace
    } else {
        0
    };
    let slackSpace = crate::compress::zstd_cwksp::ZSTD_cwksp_slack_space_required();

    match tableSpace.checked_add(optSpace + slackSpace + lazyAdditionalSpace) {
        Some(size) if !ERR_isError(size) => size,
        _ => ERROR(ErrorCode::MemoryAllocation),
    }
}

/// Upstream `ZSTD_HASHLOG3_MAX` (`zstd_compress_internal.h`). Max
/// log size of the auxiliary 3-byte hash table used when `minMatch=3`.
pub const ZSTD_HASHLOG3_MAX: u32 = 17;

/// Re-export of `zstd_opt::ZSTD_OPT_SIZE` — the canonical
/// `ZSTD_OPT_NUM + 3` match-table capacity for the optimal parser's
/// forward-DP candidate buffer. Previously duplicated here as
/// `1 << 12`, dropping the +3 margin that upstream requires.
pub use crate::compress::zstd_opt::ZSTD_OPT_SIZE;

/// Upstream `Litbits`. Log2 of the literal alphabet size (256 symbols
/// = 8 bits).
pub const Litbits: u32 = 8;

/// Port of `ZSTD_compResetPolicy_e` (`zstd_compress.c:1974`). Tells
/// `ZSTD_reset_matchState` whether to scrub the hash/chain tables
/// (`makeClean`) or leave them with whatever stale entries the
/// previous frame left behind (`leaveDirty`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZSTD_compResetPolicy_e {
    #[default]
    ZSTDcrp_makeClean = 0,
    ZSTDcrp_leaveDirty = 1,
}

/// Port of `ZSTD_indexResetPolicy_e` (`zstd_compress.c:1984`).
/// Controls whether the window's `nextSrc` index continues from where
/// the previous block left off (`continue`) or resets to the sentinel
/// start (`reset`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZSTD_indexResetPolicy_e {
    #[default]
    ZSTDirp_continue = 0,
    ZSTDirp_reset = 1,
}

/// Port of `ZSTD_resetTarget_e` (`zstd_compress.c:1989`). Disambiguates
/// `ZSTD_reset_matchState`'s client — a CDict being constructed vs.
/// an active CCtx being re-initialized.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZSTD_resetTarget_e {
    ZSTD_resetTarget_CDict = 0,
    #[default]
    ZSTD_resetTarget_CCtx = 1,
}

/// Rust-only: makes room for `size` elements without aborting when the
/// allocation fails (upstream's workspace malloc returns NULL instead).
/// Rust-only: grows `buffer` to at least `size` zero bytes, failing
/// instead of aborting when the allocation fails. A buffer that must be
/// reallocated gets zeroed memory from the allocator (calloc), which the
/// OS backs only as it is written, like upstream's malloc'd buffers;
/// writing the zeros (`resize`) would make a whole window resident at
/// once, whatever the input size.
pub(crate) fn ZSTD_growZeroed(buffer: &mut Vec<u8>, size: usize) -> bool {
    if size <= buffer.len() {
        return true;
    }
    if size <= buffer.capacity() {
        buffer.resize(size, 0);
        return true;
    }
    let Ok(layout) = std::alloc::Layout::array::<u8>(size) else {
        return false;
    };
    // SAFETY: `layout` has a non-zero size (`size > buffer.len() >= 0`).
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        return false;
    }
    // SAFETY: `ptr` was allocated by the global allocator with the layout
    // of `size` bytes, all initialized (zeroed); the Vec takes ownership.
    let mut grown = unsafe { Vec::from_raw_parts(ptr, size, size) };
    grown[..buffer.len()].copy_from_slice(buffer);
    *buffer = grown;
    true
}

fn ZSTD_reserve_buffer<T>(buffer: &mut Vec<T>, size: usize) -> bool {
    buffer.try_reserve_exact(size.saturating_sub(buffer.len())).is_ok()
}

/// Port of `ZSTD_reset_matchState` (`zstd_compress.c:2011`).
/// Re-sizes and clears the match-state tables for a fresh CCtx or
/// CDict initialization while preserving the Rust port's owned-`Vec`
/// storage model.
pub fn ZSTD_reset_matchState(
    ms: &mut crate::compress::match_state::ZSTD_MatchState_t,
    cParams: &crate::compress::match_state::ZSTD_compressionParameters,
    useRowMatchFinder: crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
    crp: ZSTD_compResetPolicy_e,
    forceResetIndex: ZSTD_indexResetPolicy_e,
    forWho: ZSTD_resetTarget_e,
) -> usize {
    use crate::compress::match_state::{
        ZSTD_advanceHashSalt, ZSTD_allocateChainTable, ZSTD_invalidateMatchState,
        ZSTD_rowMatchFinderUsed, ZSTD_window_init,
    };

    let dedicated = if forWho == ZSTD_resetTarget_e::ZSTD_resetTarget_CDict {
        ms.dedicatedDictSearch
    } else {
        0
    };
    let chainSize = if ZSTD_allocateChainTable(cParams.strategy, useRowMatchFinder, dedicated) {
        1usize << cParams.chainLog
    } else {
        0
    };
    let hashSize = 1usize << cParams.hashLog;
    let hashLog3 = if forWho == ZSTD_resetTarget_e::ZSTD_resetTarget_CCtx && cParams.minMatch == 3 {
        ZSTD_HASHLOG3_MAX.min(cParams.windowLog)
    } else {
        0
    };
    let hash3Size = if hashLog3 != 0 { 1usize << hashLog3 } else { 0 };
    let rowLog = cParams.searchLog.clamp(4, 6);
    let useRow = ZSTD_rowMatchFinderUsed(cParams.strategy, useRowMatchFinder);
    let rowHashLog = if useRow {
        cParams.hashLog.saturating_sub(rowLog)
    } else {
        0
    };
    let tagTableSize = if useRow { hashSize } else { 0 };

    // Rust: the tables are separate `Vec`s; fail as upstream's workspace
    // allocation does before changing any state.
    if !ZSTD_reserve_buffer(&mut ms.hashTable, hashSize)
        || !ZSTD_reserve_buffer(&mut ms.chainTable, chainSize)
        || !ZSTD_reserve_buffer(&mut ms.hashTable3, hash3Size)
        || !ZSTD_reserve_buffer(&mut ms.tagTable, tagTableSize)
    {
        return ERROR(ErrorCode::MemoryAllocation);
    }

    if forceResetIndex == ZSTD_indexResetPolicy_e::ZSTDirp_reset {
        ZSTD_window_init(&mut ms.window);
    }

    ms.hashLog3 = hashLog3;
    ZSTD_invalidateMatchState(ms);

    ms.cParams = *cParams;
    ms.rowHashLog = rowHashLog;
    // The tables only grow (upstream keeps its workspace): a table longer
    // than its size here keeps the rest, which `tableValidLen` tracks.
    // Growing past the length is what upstream does by reallocating its
    // workspace, which also resets the indexes (`ZSTD_resetCCtx_internal`).
    let sizes = [hashSize, chainSize, hash3Size, tagTableSize];
    // Grows `table` to `size`; returns where its known-zero tail starts
    // (`size` if none). A table grown from empty comes from a zeroed
    // allocation (calloc), whose pages the OS supplies zeroed as they are
    // first touched, so a new context (or a static one after
    // `ZSTD_releaseStaticBuffers`) doesn't pay a memset of whole tables
    // that a small frame barely touches.
    fn grow<T: Copy + Default>(table: &mut Vec<T>, size: usize) -> usize {
        if table.len() >= size {
            return size;
        }
        let zero_from = table.len();
        if table.is_empty() {
            *table = vec![T::default(); size];
        } else {
            table.resize(size, T::default());
        }
        zero_from
    }
    let zero_from = [
        grow(&mut ms.hashTable, hashSize),
        grow(&mut ms.chainTable, chainSize),
        grow(&mut ms.hashTable3, hash3Size),
        grow(&mut ms.tagTable, tagTableSize),
    ];

    // Upstream marks the tables dirty only when the indexes are reset
    // (`ZSTD_cwksp_mark_tables_dirty`); `ZSTD_cwksp_clean_tables` then
    // zeroes only the dirty region, so tables that continue their indexes
    // are not cleared: `ZSTD_invalidateMatchState` above moves the window
    // past every index they hold, so the match finders reject those
    // entries. Here a table that grows is zero-filled by `grow` above,
    // and an index reset clears the rest (with `ZSTDcrp_leaveDirty` too;
    // the caller overwrites them then). Clearing them for every frame cost
    // a full-table memset per frame and per MT job.
    let _ = crp;
    fn clear<T: Copy + Default>(table: &mut [T], from: usize, to: usize, zero_from: usize) {
        let to = to.min(zero_from);
        if to > from {
            table[from..to].fill(T::default());
        }
    }
    if forceResetIndex == ZSTD_indexResetPolicy_e::ZSTDirp_reset {
        clear(&mut ms.hashTable, 0, hashSize, zero_from[0]);
        clear(&mut ms.chainTable, 0, chainSize, zero_from[1]);
        clear(&mut ms.hashTable3, 0, hash3Size, zero_from[2]);
        clear(&mut ms.tagTable, 0, tagTableSize, zero_from[3]);
        ms.tableValidLen = sizes;
    } else {
        // Clear what is stale in the part now in use.
        let valid = ms.tableValidLen;
        clear(&mut ms.hashTable, valid[0], hashSize, zero_from[0]);
        clear(&mut ms.chainTable, valid[1], chainSize, zero_from[1]);
        clear(&mut ms.hashTable3, valid[2], hash3Size, zero_from[2]);
        clear(&mut ms.tagTable, valid[3], tagTableSize, zero_from[3]);
        for (v, size) in ms.tableValidLen.iter_mut().zip(sizes) {
            *v = (*v).max(size);
        }
        if useRow && forWho != ZSTD_resetTarget_e::ZSTD_resetTarget_CCtx {
            // Upstream always clears a CDict's (unsalted) tag table; a
            // CCtx's is initialized once (`ZSTD_cwksp_reserve_aligned_init_once`).
            clear(&mut ms.tagTable, 0, tagTableSize, zero_from[3]);
        }
    }

    if useRow {
        if forWho == ZSTD_resetTarget_e::ZSTD_resetTarget_CCtx {
            ZSTD_advanceHashSalt(ms);
        } else {
            ms.hashSalt = 0;
        }
    } else {
        ms.hashSalt = 0;
    }
    0
}


/// Port of `ZSTD_BuildSeqStore_e` (`zstd_compress.c:3286`). Reports
/// whether `ZSTD_buildSeqStore` wants the caller to emit a compressed
/// block (`ZSTDbss_compress`) or fall through to a raw/rle block
/// (`ZSTDbss_noCompress` — e.g. when the input is tiny or the match
/// finder found nothing worth emitting).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZSTD_BuildSeqStore_e {
    ZSTDbss_compress = 0,
    ZSTDbss_noCompress = 1,
}






#[inline]
fn ZSTD_setEntropySeed_if_needed(
    ms: &mut crate::compress::match_state::ZSTD_MatchState_t,
    prevEntropy: &ZSTD_entropyCTables_t,
    strategy: u32,
) -> bool {
    if strategy >= crate::compress::zstd_compress_sequences::ZSTD_btopt {
        if ms.entropySeed.is_none() {
            let Some(seed) = ZSTD_entropyCTables_t::try_new() else {
                return false;
            };
            ms.entropySeed = Some(seed);
        }
        ms.entropySeed.as_mut().unwrap().copy_from(prevEntropy);
    } else {
        ms.entropySeed = None;
    }
    true
}

/// Port of `ZSTD_shouldAttachDict` (`zstd_compress.c:2333`). Decides
/// whether the CDict's pre-digested match state should be attached
/// in place (cheap reuse) versus copied into the CCtx (better for
/// large inputs). Returns true when: the pledged source size fits
/// within the strategy-specific cutoff, or the size is unknown. DDSS
/// CDicts always attach.
pub fn ZSTD_shouldAttachDict(
    cdict: &ZSTD_CDict,
    params: &ZSTD_CCtx_params,
    pledgedSrcSize: u64,
) -> bool {
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    let strategy = cdict.matchState.cParams.strategy as usize;
    let cutoff = attachDictSizeCutoffs
        .get(strategy)
        .copied()
        .unwrap_or(attachDictSizeCutoffs[1]);
    cdict.matchState.dedicatedDictSearch != 0
        || ((pledgedSrcSize <= cutoff as u64
            || pledgedSrcSize == ZSTD_CONTENTSIZE_UNKNOWN
            || params.attachDictPref == ZSTD_dictAttachPref_e::ZSTD_dictForceAttach)
            && params.attachDictPref != ZSTD_dictAttachPref_e::ZSTD_dictForceCopy
            && params.forceWindow == 0)
}




/// Port of `ZSTD_referenceExternalSequences` (`zstd_compress.c:4804`).
/// Stores a copied raw-sequence stream on the CCtx so subsequent
/// `ZSTD_buildSeqStore()` calls can consume it block-by-block.
#[inline]
pub fn ZSTD_referenceExternalSequences(
    cctx: &mut ZSTD_CCtx,
    seq: Option<&[crate::compress::zstd_ldm::rawSeq]>,
) -> usize {
    debug_assert!(
        cctx.stage == ZSTD_compressionStage_e::ZSTDcs_init
            || cctx.stage == ZSTD_compressionStage_e::ZSTDcs_created
    );
    let Some(seqs) = seq else {
        cctx.externalMatchStore = None;
        return 0;
    };
    let mut store = crate::compress::zstd_ldm::RawSeqStore_t::default();
    if !ZSTD_reserve_buffer(&mut store.seq, seqs.len()) {
        return ERROR(ErrorCode::MemoryAllocation);
    }
    store.seq.extend_from_slice(seqs);
    store.size = seqs.len();
    store.capacity = seqs.len();
    cctx.externalMatchStore = Some(store);
    0
}



/// Port of `ZSTD_initCDict_internal` (`zstd_compress.c:5575`).
pub fn ZSTD_initCDict_internal(
    cdict: &mut ZSTD_CDict,
    dictBuffer: &[u8],
    _dictLoadMethod: crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e,
    dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
    mut params: ZSTD_CCtx_params,
) -> usize {
    use crate::compress::match_state::ZSTD_winMem;
    use crate::compress::zstd_fast::{ZSTD_dictTableLoadMethod_e, ZSTD_tableFillPurpose_e};

    // Soundness divergence: upstream only asserts. The matchers index the
    // CDict's tables (and, once copied, the CCtx's) by these parameters,
    // so out-of-range values must not get this far.
    {
        let rc = ZSTD_checkCParams(params.cParams);
        if ERR_isError(rc) {
            return rc;
        }
    }
    // One copy-on-write access up front, so the field borrows below are disjoint.
    let cdict: &mut ZSTD_CDict_s = cdict;
    cdict.cParams = params.cParams;
    cdict.useRowMatchFinder = params.useRowMatchFinder;
    cdict.dedicatedDictSearch = params.enableDedicatedDictSearch;
    let cdict_ms = std::sync::Arc::make_mut(&mut cdict.matchState);
    cdict_ms.cParams = params.cParams;
    cdict_ms.dedicatedDictSearch = params.enableDedicatedDictSearch as u32;
    // Rust: always copied (a by-reference dictionary would outlive the
    // borrow). The CDict's window memory (`ZSTD_winMem::CDict`) is
    // `matchState.dictContent`.
    if !ZSTD_reserve_buffer(&mut cdict.dictContent, dictBuffer.len())
        || !ZSTD_reserve_buffer(&mut cdict_ms.dictContent, dictBuffer.len())
    {
        return ERROR(ErrorCode::MemoryAllocation);
    }
    cdict.dictContent.clear();
    cdict.dictContent.extend_from_slice(dictBuffer);
    cdict.dictContentType = dictContentType;
    cdict_ms.dictContent.clear();
    cdict_ms.dictContent.extend_from_slice(dictBuffer);

    // Reset the state to no dictionary
    ZSTD_reset_compressedBlockState(&mut cdict.rep, &mut cdict.entropy);
    let rc = ZSTD_reset_matchState(
        cdict_ms,
        &params.cParams,
        params.useRowMatchFinder,
        ZSTD_compResetPolicy_e::ZSTDcrp_makeClean,
        ZSTD_indexResetPolicy_e::ZSTDirp_reset,
        ZSTD_resetTarget_e::ZSTD_resetTarget_CDict,
    );
    if ERR_isError(rc) {
        return rc;
    }
    // (Maybe) load the dictionary. Skips loading the dictionary if it is
    // < 8 bytes.
    {
        params.compressionLevel = ZSTD_CLEVEL_DEFAULT;
        params.fParams.contentSizeFlag = 1;
        let content = core::mem::take(&mut cdict_ms.dictContent);
        let dict = ZSTD_src::inMem(ZSTD_winMem::CDict, &content, 0, content.len());
        let mut dictID: u32 = 0;
        let dictStatus = ZSTD_compress_insertDictionary(
            &mut cdict.entropy,
            &mut cdict.rep,
            cdict_ms,
            None,
            &params,
            Some(&dict),
            dictContentType,
            ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_full,
            ZSTD_tableFillPurpose_e::ZSTD_tfp_forCDict,
            &mut dictID,
        );
        cdict_ms.dictContent = content;
        if ERR_isError(dictStatus) {
            return dictStatus;
        }
        cdict.dictID = dictID;
    }
    0
}

/// Port of `ZSTD_createCDict_advanced_internal` (`zstd_compress.c:5629`).
pub fn ZSTD_createCDict_advanced_internal(
    _dictSize: usize,
    _dictLoadMethod: crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e,
    cParams: crate::compress::match_state::ZSTD_compressionParameters,
    useRowMatchFinder: crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
    _enableDedicatedDictSearch: i32,
    customMem: ZSTD_customMem,
) -> Option<Box<ZSTD_CDict>> {
    if !ZSTD_customMem_validate(customMem) {
        return None;
    }
    ZSTD_customAllocBox(
        ZSTD_CDict::from(ZSTD_CDict_s {
            dictContent: Vec::new(),
            dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_auto,
            compressionLevel: ZSTD_NO_CLEVEL,
            dictID: 0,
            cParams,
            useRowMatchFinder,
            entropy: ZSTD_entropyCTables_t::try_new()?,
            rep: ZSTD_REP_START_VALUE,
            dedicatedDictSearch: _enableDedicatedDictSearch,
            matchState: {
                let mut ms = crate::compress::match_state::ZSTD_MatchState_t::without_tables(cParams);
                ms.dedicatedDictSearch = _enableDedicatedDictSearch as u32;
                std::sync::Arc::new(ms)
            },
            customMem,
        }),
        customMem,
    )
}

/// Port of `ZSTD_getCParamsFromCDict` (`zstd_compress.c:5828`). Returns
/// the cParams the CDict was created with. Used by
/// `ZSTD_compressBegin_usingCDict_*` to seed the CCtx with the CDict's
/// strategy before any compression begins.
#[inline]
pub fn ZSTD_getCParamsFromCDict(
    cdict: &ZSTD_CDict,
) -> crate::compress::match_state::ZSTD_compressionParameters {
    cdict.cParams
}

/// Port of `ZSTD_freeCDict`. Drops the Box; returns 0.
pub fn ZSTD_freeCDict(_cdict: Option<Box<ZSTD_CDict>>) -> usize {
    if let Some(cdict) = _cdict {
        let customMem = cdict.customMem;
        ZSTD_customFreeBox(cdict, customMem);
    }
    0
}

/// Port of `ZSTD_createCDict_advanced2_internal` (`zstd_compress.c:5737`).
/// Preserves initialization errors for internal callers. The public
/// constructors retain their pointer-or-NULL API. On failure, `*cdictPtr`
/// remains `None`. Rust: the custom allocator is `cctxParams.customMem`.
fn ZSTD_createCDict_advanced2_internal(
    cdictPtr: &mut Option<Box<ZSTD_CDict>>,
    dict: &[u8],
    dictLoadMethod: crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e,
    dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
    originalCctxParams: &ZSTD_CCtx_params,
) -> usize {
    let mut cctxParams = *originalCctxParams;
    *cdictPtr = None;
    if !ZSTD_customMem_validate(cctxParams.customMem) {
        return ERROR(ErrorCode::ParameterCombinationUnsupported);
    }
    let mut cParams = if cctxParams.enableDedicatedDictSearch != 0 {
        let mut cp = ZSTD_dedicatedDictSearch_getCParams(cctxParams.compressionLevel, dict.len());
        ZSTD_overrideCParams(&mut cp, &cctxParams.cParams);
        cp
    } else {
        use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
        ZSTD_getCParamsFromCCtxParams(
            &cctxParams,
            ZSTD_CONTENTSIZE_UNKNOWN,
            dict.len(),
            ZSTD_CParamMode_e::ZSTD_cpm_createCDict,
        )
    };

    if !ZSTD_dedicatedDictSearch_isSupported(&cParams) {
        cctxParams.enableDedicatedDictSearch = 0;
        use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
        cParams = ZSTD_getCParamsFromCCtxParams(
            &cctxParams,
            ZSTD_CONTENTSIZE_UNKNOWN,
            dict.len(),
            ZSTD_CParamMode_e::ZSTD_cpm_createCDict,
        );
    }

    cctxParams.cParams = cParams;
    use crate::compress::match_state::ZSTD_resolveRowMatchFinderMode;
    cctxParams.useRowMatchFinder =
        ZSTD_resolveRowMatchFinderMode(cctxParams.useRowMatchFinder, &cParams);
    let Some(mut cdict) = ZSTD_createCDict_advanced_internal(
        dict.len(),
        dictLoadMethod,
        cctxParams.cParams,
        cctxParams.useRowMatchFinder,
        cctxParams.enableDedicatedDictSearch,
        cctxParams.customMem,
    ) else {
        return ERROR(ErrorCode::MemoryAllocation);
    };
    // Upstream leaves `compressionLevel` at ZSTD_NO_CLEVEL here ("advanced
    // API usage"), which makes ZSTD_compressBegin_internal use the CDict's
    // tables for any source size.
    {
        let err = ZSTD_initCDict_internal(
            &mut cdict,
            dict,
            dictLoadMethod,
            dictContentType,
            cctxParams,
        );
        if ERR_isError(err) {
            ZSTD_freeCDict(Some(cdict));
            return err;
        }
    }
    *cdictPtr = Some(cdict);
    0
}

/// Port of `ZSTD_createCDict_advanced2` (`zstd_compress.c:5795`). Full
/// variant: accepts explicit load method, content type, and an
/// originating `ZSTD_CCtx_params` whose `enableDedicatedDictSearch`
/// flag picks between plain and DDSS cParams.
pub fn ZSTD_createCDict_advanced2(
    dict: &[u8],
    dictLoadMethod: crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e,
    dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
    originalCctxParams: &ZSTD_CCtx_params,
) -> Option<Box<ZSTD_CDict>> {
    let mut cdict = None;
    let err = ZSTD_createCDict_advanced2_internal(
        &mut cdict,
        dict,
        dictLoadMethod,
        dictContentType,
        originalCctxParams,
    );
    if ERR_isError(err) {
        return None;
    }
    cdict
}

/// Port of `ZSTD_estimateCDictSize_internal` (`zstd_compress.c:5598`).
/// Returns the CDict workspace size, or an error if the dictionary copy
/// would overflow while rounding or adding the workspace overhead. All
/// by-copy CDict sizing paths use this calculation. Rust: the sizes are the
/// port's own (no cwksp redzones), and a sum in the error-code range is an
/// error too.
fn ZSTD_estimateCDictSize_internal(
    dictSize: usize,
    matchStateSize: usize,
    dictLoadMethod: crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e,
) -> usize {
    use crate::compress::huf_compress::HUF_WORKSPACE_SIZE;
    use crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e;
    if ERR_isError(matchStateSize) {
        return matchStateSize;
    }
    let Some(baseSize) = matchStateSize
        .checked_add(core::mem::size_of::<ZSTD_CDict_s>() + HUF_WORKSPACE_SIZE)
        .filter(|&size| !ERR_isError(size))
    else {
        return ERROR(ErrorCode::MemoryAllocation);
    };
    if dictLoadMethod == ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef {
        return baseSize;
    }
    let Some(alignedDictSize) = dictSize.checked_next_multiple_of(core::mem::size_of::<usize>()) else {
        return ERROR(ErrorCode::MemoryAllocation); // CDict size overflow
    };
    match baseSize.checked_add(alignedDictSize) {
        Some(size) if !ERR_isError(size) => size,
        _ => ERROR(ErrorCode::MemoryAllocation), // CDict workspace size overflow
    }
}

/// Port of `ZSTD_estimateCDictSize_advanced`. Upstream sums the
/// workspace needed for the CDict struct, HUF scratch, a sized match
/// state, and optionally an owned dictionary copy. Returns an error code
/// if `dictSize` is too large.
pub fn ZSTD_estimateCDictSize_advanced(
    dictSize: usize,
    cParams: crate::compress::match_state::ZSTD_compressionParameters,
    dictLoadMethod: crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e,
) -> usize {
    use crate::compress::match_state::ZSTD_resolveRowMatchFinderMode;
    // Rust: invalid parameters are an error (upstream asserts).
    let rc = ZSTD_checkCParams(cParams);
    if ERR_isError(rc) {
        return rc;
    }
    let useRowMatchFinder = ZSTD_resolveRowMatchFinderMode(
        crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_auto,
        &cParams,
    );
    // enableDedicatedDictSearch == 1 ensures that CDict estimation will not
    // be too small in case we are using DDS with row-hash.
    ZSTD_estimateCDictSize_internal(
        dictSize,
        ZSTD_sizeof_matchState(&cParams, useRowMatchFinder, true, false),
        dictLoadMethod,
    )
}

/// Port of `ZSTD_estimateCDictSize`. Wrapper: picks cParams for
/// `(level, dictSize)` in create-CDict mode, then calls the advanced
/// variant.
pub fn ZSTD_estimateCDictSize(dictSize: usize, compressionLevel: i32) -> usize {
    use crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e;
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    let cParams = ZSTD_getCParams_internal(
        compressionLevel,
        ZSTD_CONTENTSIZE_UNKNOWN,
        dictSize,
        ZSTD_CParamMode_e::ZSTD_cpm_createCDict,
    );
    ZSTD_estimateCDictSize_advanced(dictSize, cParams, ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy)
}

/// Rust-only helper: sums the heap allocations of a match state.
/// An attached CDict's match state is counted with its owning dictionary.
fn ZSTD_sizeof_matchState_allocated(ms: &crate::compress::match_state::ZSTD_MatchState_t) -> usize {
    let mut sz = 0;
    sz += ms.dictContent.capacity();
    sz += ms.hashTable.capacity() * core::mem::size_of::<u32>();
    sz += ms.hashTable3.capacity() * core::mem::size_of::<u32>();
    sz += ms.tagTable.capacity();
    sz += ms.chainTable.capacity() * core::mem::size_of::<u32>();
    sz += ZSTD_sizeof_optState_allocated(&ms.opt);
    if let Some(ls) = ms.ldmSeqStore.as_ref() {
        sz += ZSTD_sizeof_rawSeqStore_allocated(ls);
    }
    if let Some(entropy) = ms.entropySeed.as_ref() {
        sz += ZSTD_sizeof_entropyCTables_allocated(entropy);
    }
    sz
}

fn ZSTD_sizeof_optState_allocated(opt: &crate::compress::zstd_opt::optState_t) -> usize {
    opt.matchTable.capacity()
            * core::mem::size_of::<crate::compress::zstd_opt::ZSTD_match_t>()
        + opt.priceTable.capacity()
            * core::mem::size_of::<crate::compress::zstd_opt::ZSTD_optimal_t>()
}

fn ZSTD_sizeof_seqStore_allocated(ss: &SeqStore_t) -> usize {
    ss.literals.capacity()
        + ss.sequences.capacity() * core::mem::size_of::<crate::compress::seq_store::SeqDef>()
        + ss.llCode.capacity()
        + ss.mlCode.capacity()
        + ss.ofCode.capacity()
}

fn ZSTD_sizeof_rawSeqStore_allocated(ss: &crate::compress::zstd_ldm::RawSeqStore_t) -> usize {
    ss.seq.capacity() * core::mem::size_of::<crate::compress::zstd_ldm::rawSeq>()
}

pub(crate) fn ZSTD_sizeof_ldmState_allocated(st: &crate::compress::zstd_ldm::ldmState_t) -> usize {
    st.hashTable.capacity() * core::mem::size_of::<crate::compress::zstd_ldm::ldmEntry_t>()
        + st.bucketOffsets.capacity()
}

fn ZSTD_sizeof_fseCTables_allocated(fse: &ZSTD_fseCTables_t) -> usize {
    (fse.offcodeCTable.capacity()
        + fse.matchlengthCTable.capacity()
        + fse.litlengthCTable.capacity())
        * core::mem::size_of::<FSE_CTable>()
}

fn ZSTD_sizeof_entropyCTables_allocated(entropy: &ZSTD_entropyCTables_t) -> usize {
    entropy.huf.CTable.capacity() * core::mem::size_of::<HUF_CElt>()
        + ZSTD_sizeof_fseCTables_allocated(&entropy.fse)
}

fn ZSTD_sizeof_entropyScratch_allocated(scratch: &ZSTD_entropyScratch) -> usize {
    let words = scratch.blockWorkspaceU32.capacity()
        + scratch.hufCount.capacity()
        + scratch.hufHistWorkspace.capacity()
        + scratch.hufBuildWorkspace.capacity()
        + scratch.seqCountWorkspace.capacity()
        + scratch.seqHistWorkspace.capacity();
    words * core::mem::size_of::<u32>()
        + scratch.entropyWorkspace.capacity()
        + scratch.hufWriteWorkspace.capacity()
        + scratch.seqEntropyWorkspace.capacity()
}

fn ZSTD_sizeof_blockSplitCtx_allocated(ctx: &ZSTD_blockSplitCtx) -> usize {
    ZSTD_sizeof_seqStore_allocated(&ctx.fullSeqStoreChunk)
        + ZSTD_sizeof_seqStore_allocated(&ctx.firstHalfSeqStore)
        + ZSTD_sizeof_seqStore_allocated(&ctx.secondHalfSeqStore)
        + ZSTD_sizeof_seqStore_allocated(&ctx.currSeqStore)
        + ZSTD_sizeof_seqStore_allocated(&ctx.nextSeqStore)
        + ZSTD_sizeof_entropyScratch_allocated(&ctx.entropyScratch)
}

fn ZSTD_sizeof_CDict_allocated(cdict: &ZSTD_CDict) -> usize {
    cdict.dictContent.capacity()
        + ZSTD_sizeof_entropyCTables_allocated(&cdict.entropy)
        + core::mem::size_of::<crate::compress::match_state::ZSTD_MatchState_t>()
        + ZSTD_sizeof_matchState_allocated(&cdict.matchState)
}

/// Port of `ZSTD_sizeof_CDict`. Reports the currently allocated CDict
/// object plus its owned dictionary bytes and seeded match-state
/// tables.
pub fn ZSTD_sizeof_CDict(cdict: &ZSTD_CDict) -> usize {
    core::mem::size_of::<ZSTD_CDict_s>() + ZSTD_sizeof_CDict_allocated(cdict)
}

/// Port of `ZSTD_sizeof_mtctx`. Before MT initialization, report the
/// footprint of any pool already attached to the context.
#[inline]
pub fn ZSTD_sizeof_mtctx(cctx: &ZSTD_CCtx) -> usize {
    #[cfg(feature = "mt")]
    if let Some(mtctx) = cctx.mtctx.as_ref() {
        return crate::compress::zstdmt_compress::ZSTDMT_sizeof_CCtx(mtctx);
    }
    cctx.mtctxSizeHint
}

/// Port of `ZSTD_sizeof_CCtx` (`zstd_compress.c:214`). Rust: the
/// workspace is the sum of the allocated buffers.
pub fn ZSTD_sizeof_CCtx(cctx: &ZSTD_CCtx) -> usize {
    let mut sz = core::mem::size_of::<ZSTD_CCtx>();
    if let Some(ms) = cctx.ms.as_ref() {
        sz += ZSTD_sizeof_matchState_allocated(ms);
    }
    if let Some(ss) = cctx.seqStore.as_ref() {
        sz += ZSTD_sizeof_seqStore_allocated(ss);
    }
    sz += ZSTD_sizeof_entropyCTables_allocated(&cctx.prevEntropy);
    sz += ZSTD_sizeof_entropyCTables_allocated(&cctx.nextEntropy);
    sz += ZSTD_sizeof_entropyScratch_allocated(&cctx.entropyScratch);
    if let Some(ctx) = cctx.blockSplitCtx.as_ref() {
        sz += ZSTD_sizeof_blockSplitCtx_allocated(ctx);
    }
    if let Some(es) = cctx.externalMatchStore.as_ref() {
        sz += ZSTD_sizeof_rawSeqStore_allocated(es);
    }
    if let Some(st) = cctx.ldmState.as_ref() {
        sz += ZSTD_sizeof_ldmState_allocated(st);
    }
    sz += ZSTD_sizeof_rawSeqStore_allocated(&cctx.ldmSequences);
    sz += cctx.inBuff.capacity();
    sz += cctx.extSeqBuf.capacity() * core::mem::size_of::<ZSTD_Sequence>();
    sz += cctx.outBuff.capacity();
    sz += cctx.winOwned[0].capacity() + cctx.winOwned[1].capacity();
    sz += cctx.prefixDict.dict.capacity();
    sz += cctx.seqCollectorOut.capacity() * core::mem::size_of::<ZSTD_Sequence>();
    // ZSTD_sizeof_localDict
    sz += cctx.localDict.dictBuffer.capacity();
    if let Some(cdict) = cctx.localDict.cdict.as_ref() {
        sz += ZSTD_sizeof_CDict(cdict);
    }
    sz += ZSTD_sizeof_mtctx(cctx);
    sz
}

/// Port of `ZSTD_sizeof_CStream`. Alias for `ZSTD_sizeof_CCtx`.
pub fn ZSTD_sizeof_CStream(zcs: &ZSTD_CStream) -> usize {
    ZSTD_sizeof_CCtx(zcs)
}







/// Port of upstream's `ZSTD_MAX_INPUT_SIZE` (see `lib/zstd.h`).
///
/// Values beyond this are not supported by `ZSTD_compressBound` and
/// the helper returns an error code. Exact constants match upstream's
/// 32- vs. 64-bit limits.
pub const ZSTD_MAX_INPUT_SIZE: usize = if core::mem::size_of::<usize>() == 8 {
    0xFF00FF00FF00FF00u64 as usize
} else {
    0xFF00FF00
};

/// Port of the `ZSTD_COMPRESSBOUND` macro. Returns 0 when `srcSize >=
/// ZSTD_MAX_INPUT_SIZE` (i.e. the caller's input would blow the
/// upper-bound formula).
#[inline]
pub const fn ZSTD_COMPRESSBOUND(srcSize: usize) -> usize {
    if srcSize >= ZSTD_MAX_INPUT_SIZE {
        0
    } else {
        let block_margin = if srcSize < (128 << 10) {
            ((128 << 10) - srcSize) >> 11
        } else {
            0
        };
        srcSize + (srcSize >> 8) + block_margin
    }
}

/// Port of `ZSTD_compressBound`. The returned value is the maximum
/// possible size of the output buffer that a one-pass compression of
/// `srcSize` bytes can produce. Returns an error code (see
/// `ERR_isError`) when `srcSize` exceeds `ZSTD_MAX_INPUT_SIZE`.
pub fn ZSTD_compressBound(srcSize: usize) -> usize {
    let r = ZSTD_COMPRESSBOUND(srcSize);
    if r == 0 {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::SrcSizeWrong);
    }
    r
}

/// Port of `ZSTD_fseCTables_t`. Three owned FSE CTables + their
/// repeat-modes. Sized identically to upstream (computed from the
/// FSELog constants + max-symbol ceilings of each stream).
#[derive(Debug, Clone)]
pub struct ZSTD_fseCTables_t {
    pub offcodeCTable: Vec<FSE_CTable>,
    pub matchlengthCTable: Vec<FSE_CTable>,
    pub litlengthCTable: Vec<FSE_CTable>,
    pub offcode_repeatMode: FSE_repeat,
    pub matchlength_repeatMode: FSE_repeat,
    pub litlength_repeatMode: FSE_repeat,
}

impl Default for ZSTD_fseCTables_t {
    fn default() -> Self {
        Self::try_new().expect("could not allocate compression FSE tables")
    }
}

impl ZSTD_fseCTables_t {
    fn try_new() -> Option<Self> {
        use crate::common::try_filled_vec;
        Some(Self {
            offcodeCTable: try_filled_vec(FSE_CTABLE_SIZE_U32(OffFSELog, MaxOff), 0)?,
            matchlengthCTable: try_filled_vec(FSE_CTABLE_SIZE_U32(MLFSELog, MaxML), 0)?,
            litlengthCTable: try_filled_vec(FSE_CTABLE_SIZE_U32(LLFSELog, MaxLL), 0)?,
            offcode_repeatMode: FSE_repeat::FSE_repeat_none,
            matchlength_repeatMode: FSE_repeat::FSE_repeat_none,
            litlength_repeatMode: FSE_repeat::FSE_repeat_none,
        })
    }

    fn copy_from(&mut self, source: &Self) {
        self.offcodeCTable.copy_from_slice(&source.offcodeCTable);
        self.matchlengthCTable.copy_from_slice(&source.matchlengthCTable);
        self.litlengthCTable.copy_from_slice(&source.litlengthCTable);
        self.offcode_repeatMode = source.offcode_repeatMode;
        self.matchlength_repeatMode = source.matchlength_repeatMode;
        self.litlength_repeatMode = source.litlength_repeatMode;
    }
}

/// Upstream `ZSTD_MAX_HUF_HEADER_SIZE` (`zstd_internal.h:115`).
/// 128 = header (≤1 byte) + ≤127 byte Huffman tree description.
pub const ZSTD_MAX_HUF_HEADER_SIZE: usize = 128;

/// Upstream `ZSTD_MAX_FSE_HEADERS_SIZE` (`zstd_internal.h:117`).
/// Tight bound on serialized FSE-table bytes for LL + ML + OF
/// streams combined, rounded up to a byte.
pub const ZSTD_MAX_FSE_HEADERS_SIZE: usize = {
    use crate::decompress::zstd_decompress_block::{MaxLL, MaxML, MaxOff};
    const LLFSELog: usize = 9;
    const MLFSELog: usize = 9;
    const OffFSELog: usize = 8;
    ((MaxML as usize + 1) * MLFSELog
        + (MaxLL as usize + 1) * LLFSELog
        + (MaxOff as usize + 1) * OffFSELog)
        .div_ceil(8)
};

/// Port of `ZSTD_hufCTablesMetadata_t` (`zstd_compress_internal.h:154`).
/// Populated by `ZSTD_buildBlockEntropyStats_literals`. Carries the
/// chosen literals-block type + serialized HUF tree description.
#[derive(Debug, Clone, Copy)]
pub struct ZSTD_hufCTablesMetadata_t {
    pub hType: SymbolEncodingType_e,
    pub hufDesBuffer: [u8; ZSTD_MAX_HUF_HEADER_SIZE],
    pub hufDesSize: usize,
}

impl Default for ZSTD_hufCTablesMetadata_t {
    fn default() -> Self {
        Self {
            hType: SymbolEncodingType_e::default(),
            hufDesBuffer: [0u8; ZSTD_MAX_HUF_HEADER_SIZE],
            hufDesSize: 0,
        }
    }
}

/// Port of `ZSTD_fseCTablesMetadata_t` (`zstd_compress_internal.h:165`).
/// Populated by `ZSTD_buildBlockEntropyStats_sequences`. Holds
/// per-symbol encoding modes for LL/OF/ML + serialized FSE tables.
#[derive(Debug, Clone, Copy)]
pub struct ZSTD_fseCTablesMetadata_t {
    pub llType: SymbolEncodingType_e,
    pub ofType: SymbolEncodingType_e,
    pub mlType: SymbolEncodingType_e,
    pub fseTablesBuffer: [u8; ZSTD_MAX_FSE_HEADERS_SIZE],
    pub fseTablesSize: usize,
    /// Carries upstream's 1.3.4 accounting hack — see
    /// `ZSTD_entropyCompressSeqStore_internal` for context.
    pub lastCountSize: usize,
}

impl Default for ZSTD_fseCTablesMetadata_t {
    fn default() -> Self {
        Self {
            llType: SymbolEncodingType_e::default(),
            ofType: SymbolEncodingType_e::default(),
            mlType: SymbolEncodingType_e::default(),
            fseTablesBuffer: [0u8; ZSTD_MAX_FSE_HEADERS_SIZE],
            fseTablesSize: 0,
            lastCountSize: 0,
        }
    }
}

/// Port of `ZSTD_entropyCTablesMetadata_t` (`zstd_compress_internal.h:174`).
/// Bundles HUF + FSE metadata together.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZSTD_entropyCTablesMetadata_t {
    pub hufMetadata: ZSTD_hufCTablesMetadata_t,
    pub fseMetadata: ZSTD_fseCTablesMetadata_t,
}

/// Port of `ZSTD_symbolEncodingTypeStats_t` — the return type of
/// `ZSTD_buildSequencesStatistics`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZSTD_symbolEncodingTypeStats_t {
    pub LLtype: SymbolEncodingType_e,
    pub Offtype: SymbolEncodingType_e,
    pub MLtype: SymbolEncodingType_e,
    /// Bytes written into the caller-supplied `dst` (NCount headers +
    /// RLE-symbol byte, summed across the 3 streams). On error, holds
    /// the zstd error code instead.
    pub size: usize,
    /// Size of the **last** NCount written, or 0 if none used a
    /// `set_compressed` encoding (upstream's "1.3.4 bug" accounting).
    pub lastCountSize: usize,
    pub longOffsets: i32,
}

/// Port of `ZSTD_estimateBlockSize_literal` (`zstd_compress.c:3853`).
/// Given a literals buffer + HUF state + block-metadata, returns the
/// byte count the encoder would emit for the literals block.
///
/// Dispatches on `hufMetadata.hType`:
///   - `set_basic` → raw bytes, size = litSize
///   - `set_rle` → 1 byte
///   - `set_compressed` / `set_repeat` → histogram + HUF estimate +
///     optional tree description bytes + optional 6-byte jump table
///     for the 4-stream case.
pub fn ZSTD_estimateBlockSize_literal(
    literals: &[u8],
    huf: &ZSTD_hufCTables_t,
    hufMetadata: &ZSTD_hufCTablesMetadata_t,
    count: &mut [u32],
    workspace: &mut [u32],
    writeEntropy: bool,
) -> usize {
    use crate::compress::hist::HIST_count_wksp;
    use crate::compress::huf_compress::{HUF_estimateCompressedSize, HUF_SYMBOLVALUE_MAX};
    use crate::decompress::zstd_decompress_block::SymbolEncodingType_e;

    let litSize = literals.len();
    let literalSectionHeaderSize = 3 + (litSize >= 1024) as usize + (litSize >= 16 * 1024) as usize;
    let singleStream = litSize < 256;

    match hufMetadata.hType {
        SymbolEncodingType_e::set_basic => litSize,
        SymbolEncodingType_e::set_rle => 1,
        SymbolEncodingType_e::set_compressed | SymbolEncodingType_e::set_repeat => {
            let mut maxSymbolValue = HUF_SYMBOLVALUE_MAX;
            let count_len = maxSymbolValue as usize + 1;
            if count.len() < count_len {
                return litSize;
            }
            let count = &mut count[..count_len];
            count.fill(0);
            let largest = HIST_count_wksp(count, &mut maxSymbolValue, literals, workspace);
            if crate::common::error::ERR_isError(largest) {
                return litSize;
            }
            let mut cLitSizeEstimate =
                HUF_estimateCompressedSize(&huf.CTable, count, maxSymbolValue);
            if writeEntropy {
                cLitSizeEstimate += hufMetadata.hufDesSize;
            }
            if !singleStream {
                cLitSizeEstimate += 6;
            }
            cLitSizeEstimate + literalSectionHeaderSize
        }
    }
}

/// Port of `ZSTD_estimateBlockSize_symbolType` (`zstd_compress.c:3880`).
/// Estimates the byte size of one of the three FSE-compressed code
/// streams (of / ml / ll). Dispatches on the encoding mode:
///   - `set_basic` → cross-entropy against default distribution
///   - `set_rle` → 0 extra bits (1 symbol byte in the header)
///   - `set_compressed` / `set_repeat` → FSE cost using the table
///
/// Adds the per-symbol extra-bits cost from `additionalBits`, or
/// treats the code itself as the bit count when `additionalBits` is
/// `None` (offset streams).
pub fn ZSTD_estimateBlockSize_symbolType(
    encType: crate::decompress::zstd_decompress_block::SymbolEncodingType_e,
    codeTable: &[u8],
    maxCode: u32,
    fseCTable: &[crate::compress::fse_compress::FSE_CTable],
    additionalBits: Option<&[u8]>,
    defaultNorm: &[i16],
    defaultNormLog: u32,
    count: &mut [u32],
    workspace: &mut [u32],
) -> usize {
    use crate::compress::hist::HIST_countFast_wksp;
    use crate::compress::zstd_compress_sequences::{ZSTD_crossEntropyCost, ZSTD_fseBitCost};
    use crate::decompress::zstd_decompress_block::SymbolEncodingType_e;

    let nbSeq = codeTable.len();
    let mut max = maxCode;
    let count_len = maxCode as usize + 1;
    if count.len() < count_len {
        return nbSeq * 10;
    }
    let count = &mut count[..count_len];
    count.fill(0);
    let _ = HIST_countFast_wksp(count, &mut max, codeTable, workspace);

    let mut cSymbolTypeSizeEstimateInBits: usize = match encType {
        SymbolEncodingType_e::set_basic => {
            ZSTD_crossEntropyCost(defaultNorm, defaultNormLog, count, max)
        }
        SymbolEncodingType_e::set_rle => 0,
        SymbolEncodingType_e::set_compressed | SymbolEncodingType_e::set_repeat => {
            ZSTD_fseBitCost(fseCTable, count, max)
        }
    };
    if crate::common::error::ERR_isError(cSymbolTypeSizeEstimateInBits) {
        return nbSeq * 10;
    }
    for &c in codeTable {
        if let Some(bits) = additionalBits {
            cSymbolTypeSizeEstimateInBits += bits[c as usize] as usize;
        } else {
            cSymbolTypeSizeEstimateInBits += c as usize;
        }
    }
    cSymbolTypeSizeEstimateInBits >> 3
}

/// Port of `ZSTD_estimateBlockSize_sequences` (`zstd_compress.c:3918`).
/// Estimates the byte size of the full sequences section: fixed-size
/// header (1-4 bytes) + per-stream estimates for OF/LL/ML + optional
/// serialized FSE tables.
pub fn ZSTD_estimateBlockSize_sequences(
    ofCodeTable: &[u8],
    llCodeTable: &[u8],
    mlCodeTable: &[u8],
    nbSeq: usize,
    fseTables: &ZSTD_fseCTables_t,
    fseMetadata: &ZSTD_fseCTablesMetadata_t,
    countWorkspace: &mut [u32],
    workspace: &mut [u32],
    writeEntropy: bool,
) -> usize {
    use crate::decompress::zstd_decompress_block::{
        DefaultMaxOff, LL_bits, LL_defaultNorm, LL_defaultNormLog, ML_bits, ML_defaultNorm,
        ML_defaultNormLog, MaxLL, MaxML, MaxOff, OF_defaultNorm, OF_defaultNormLog,
    };

    const LONGNBSEQ: usize = 0x7F00;
    let seqHeaderSize = 1 + 1 + (nbSeq >= 128) as usize + (nbSeq >= LONGNBSEQ) as usize;

    let mut total: usize = 0;
    total += ZSTD_estimateBlockSize_symbolType(
        fseMetadata.ofType,
        ofCodeTable,
        MaxOff,
        &fseTables.offcodeCTable,
        None,
        &OF_defaultNorm,
        OF_defaultNormLog,
        countWorkspace,
        workspace,
    );
    total += ZSTD_estimateBlockSize_symbolType(
        fseMetadata.llType,
        llCodeTable,
        MaxLL,
        &fseTables.litlengthCTable,
        Some(&LL_bits),
        &LL_defaultNorm,
        LL_defaultNormLog,
        countWorkspace,
        workspace,
    );
    total += ZSTD_estimateBlockSize_symbolType(
        fseMetadata.mlType,
        mlCodeTable,
        MaxML,
        &fseTables.matchlengthCTable,
        Some(&ML_bits),
        &ML_defaultNorm,
        ML_defaultNormLog,
        countWorkspace,
        workspace,
    );
    let _ = DefaultMaxOff;
    if writeEntropy {
        total += fseMetadata.fseTablesSize;
    }
    total + seqHeaderSize
}

/// Port of `ZSTD_estimateBlockSize` (`zstd_compress.c:3947`). Combines
/// literal + sequences estimates + the 3-byte block header into a
/// full compressed-block size estimate.
pub fn ZSTD_estimateBlockSize(
    literals: &[u8],
    ofCodeTable: &[u8],
    llCodeTable: &[u8],
    mlCodeTable: &[u8],
    nbSeq: usize,
    entropy: &ZSTD_entropyCTables_t,
    entropyMetadata: &ZSTD_entropyCTablesMetadata_t,
    countWorkspace: &mut [u32],
    literalCountWorkspace: &mut [u32],
    workspace: &mut [u32],
    writeLitEntropy: bool,
    writeSeqEntropy: bool,
) -> usize {
    use crate::decompress::zstd_decompress_block::ZSTD_blockHeaderSize;
    let literalsSize = ZSTD_estimateBlockSize_literal(
        literals,
        &entropy.huf,
        &entropyMetadata.hufMetadata,
        literalCountWorkspace,
        workspace,
        writeLitEntropy,
    );
    let seqSize = ZSTD_estimateBlockSize_sequences(
        ofCodeTable,
        llCodeTable,
        mlCodeTable,
        nbSeq,
        &entropy.fse,
        &entropyMetadata.fseMetadata,
        countWorkspace,
        workspace,
        writeSeqEntropy,
    );
    literalsSize + seqSize + ZSTD_blockHeaderSize
}

/// Port of `ZSTD_buildEntropyStatisticsAndEstimateSubBlockSize`
/// (`zstd_compress.c:3972`). Builds fresh entropy metadata for the
/// provided `seqStore`, then immediately feeds it into
/// `ZSTD_estimateBlockSize`.
///
/// Upstream stores the metadata in `zc->blockSplitCtx.entropyMetadata`
/// and carves two workspaces out of `tmpWorkspace`. The Rust port
/// does carry `blockSplitCtx`, but this helper still computes the
/// entropy metadata locally and uses owned scratch buffers for the
/// already-ported histogram / FSE builders.
pub fn ZSTD_buildEntropyStatisticsAndEstimateSubBlockSize(
    seqStore: &mut SeqStore_t,
    zc: &mut ZSTD_CCtx,
) -> usize {
    let blockSplitCtx = zc
        .blockSplitCtx
        .get_or_insert_with(ZSTD_blockSplitCtx::default);
    blockSplitCtx.entropyMetadata = ZSTD_entropyCTablesMetadata_t::default();
    let rc = ZSTD_buildBlockEntropyStats(
        seqStore,
        &zc.prevEntropy,
        &mut zc.nextEntropy,
        &zc.appliedParams,
        &mut blockSplitCtx.entropyMetadata,
        &mut blockSplitCtx.entropyScratch,
    );
    if ERR_isError(rc) {
        return rc;
    }
    let entropyMetadata = &blockSplitCtx.entropyMetadata;
    ZSTD_estimateBlockSize(
        &seqStore.literals,
        &seqStore.ofCode,
        &seqStore.llCode,
        &seqStore.mlCode,
        seqStore.sequences.len(),
        &zc.nextEntropy,
        entropyMetadata,
        &mut blockSplitCtx.entropyScratch.seqCountWorkspace,
        &mut blockSplitCtx.entropyScratch.hufCount,
        &mut blockSplitCtx.entropyScratch.blockWorkspaceU32,
        entropyMetadata.hufMetadata.hType == SymbolEncodingType_e::set_compressed,
        true,
    )
}

#[derive(Debug)]
struct seqStoreSplits<'a> {
    splitLocations: &'a mut [u32; ZSTD_MAX_NB_BLOCK_SPLITS + 1],
    idx: usize,
}

// Rust-only ownership adapter. Replacing with empty vectors preserves the
// original store's reusable allocations without allocating temporary scratch.
fn ZSTD_takeSplitSeqStore(store: &mut SeqStore_t) -> SeqStore_t {
    core::mem::replace(
        store,
        SeqStore_t {
            sequences: Vec::new(),
            literals: Vec::new(),
            llCode: Vec::new(),
            mlCode: Vec::new(),
            ofCode: Vec::new(),
            maxNbSeq: 0,
            maxNbLit: 0,
            longLengthType: ZSTD_longLengthType_e::ZSTD_llt_none,
            longLengthPos: 0,
        },
    )
}

/// Port of `ZSTD_deriveBlockSplitsHelper` (`zstd_compress.c:4218`).
///
/// The number of splits is capped by `ZSTD_MAX_NB_BLOCK_SPLITS`. A 128 KiB
/// block containing many 3-byte matches can have enough sequences for more
/// splits than this limit allows; the budget is rechecked after the left
/// recursion and `partitions` keeps one extra slot for the end of the block.
fn ZSTD_deriveBlockSplitsHelper(
    splits: &mut seqStoreSplits<'_>,
    startIdx: usize,
    endIdx: usize,
    zc: &mut ZSTD_CCtx,
    origSeqStore: &SeqStore_t,
) {
    let midIdx = (startIdx + endIdx) / 2;

    if endIdx - startIdx < MIN_SEQUENCES_BLOCK_SPLITTING || splits.idx >= ZSTD_MAX_NB_BLOCK_SPLITS {
        return;
    }

    zc.blockSplitCtx
        .get_or_insert_with(ZSTD_blockSplitCtx::default);
    // These stores normally live inside zc. Move them out while passing
    // zc to the estimator: a mutable reference to the whole context must
    // not coexist with references to its inline SeqStore_t fields.
    let (mut fullSeqStoreChunk, mut firstHalfSeqStore, mut secondHalfSeqStore) = {
        let ctx = zc.blockSplitCtx.as_mut().unwrap();
        (
            ZSTD_takeSplitSeqStore(&mut ctx.fullSeqStoreChunk),
            ZSTD_takeSplitSeqStore(&mut ctx.firstHalfSeqStore),
            ZSTD_takeSplitSeqStore(&mut ctx.secondHalfSeqStore),
        )
    };
    ZSTD_deriveSeqStoreChunkInto(&mut fullSeqStoreChunk, origSeqStore, startIdx, endIdx);
    ZSTD_deriveSeqStoreChunkInto(&mut firstHalfSeqStore, origSeqStore, startIdx, midIdx);
    ZSTD_deriveSeqStoreChunkInto(&mut secondHalfSeqStore, origSeqStore, midIdx, endIdx);
    let estimatedOriginalSize =
        ZSTD_buildEntropyStatisticsAndEstimateSubBlockSize(&mut fullSeqStoreChunk, zc);
    let estimatedFirstHalfSize =
        ZSTD_buildEntropyStatisticsAndEstimateSubBlockSize(&mut firstHalfSeqStore, zc);
    let estimatedSecondHalfSize =
        ZSTD_buildEntropyStatisticsAndEstimateSubBlockSize(&mut secondHalfSeqStore, zc);
    {
        let ctx = zc.blockSplitCtx.as_mut().unwrap();
        ctx.fullSeqStoreChunk = fullSeqStoreChunk;
        ctx.firstHalfSeqStore = firstHalfSeqStore;
        ctx.secondHalfSeqStore = secondHalfSeqStore;
    }
    if ERR_isError(estimatedOriginalSize)
        || ERR_isError(estimatedFirstHalfSize)
        || ERR_isError(estimatedSecondHalfSize)
    {
        return;
    }
    if estimatedFirstHalfSize + estimatedSecondHalfSize < estimatedOriginalSize {
        ZSTD_deriveBlockSplitsHelper(splits, startIdx, midIdx, zc, origSeqStore);
        if splits.idx >= ZSTD_MAX_NB_BLOCK_SPLITS {
            return;
        }
        splits.splitLocations[splits.idx] = midIdx as u32;
        splits.idx += 1;
        ZSTD_deriveBlockSplitsHelper(splits, midIdx, endIdx, zc, origSeqStore);
    }
}

/// Port of `ZSTD_deriveBlockSplits` (`zstd_compress.c:4264`).
pub fn ZSTD_deriveBlockSplits(zc: &mut ZSTD_CCtx, nbSeq: u32) -> usize {
    let mut partitions = [0u32; ZSTD_MAX_NB_BLOCK_SPLITS + 1];
    if nbSeq <= 4 {
        return 0;
    }
    zc.blockSplitCtx
        .get_or_insert_with(ZSTD_blockSplitCtx::default);
    // The recursion mutably borrows zc, so its source store must be
    // independently owned rather than referenced through the same context.
    let origSeqStore = match zc.seqStore.take() {
        Some(seqStore) => seqStore,
        None => return 0,
    };
    let idx = {
        let mut splits = seqStoreSplits {
            splitLocations: &mut partitions,
            idx: 0,
        };
        ZSTD_deriveBlockSplitsHelper(&mut splits, 0, nbSeq as usize, zc, &origSeqStore);
        debug_assert!(splits.idx <= ZSTD_MAX_NB_BLOCK_SPLITS);
        splits.splitLocations[splits.idx] = nbSeq;
        splits.idx
    };
    zc.seqStore = Some(origSeqStore);
    zc.blockSplitCtx
        .get_or_insert_with(ZSTD_blockSplitCtx::default)
        .partitions = partitions;
    idx
}

/// Port of `ZSTD_compressSeqStore_singleBlock`
/// (`zstd_compress.c:4130`).
#[allow(clippy::too_many_arguments)]
pub fn ZSTD_compressSeqStore_singleBlock(
    zc: &mut ZSTD_CCtx,
    seqStore: &mut SeqStore_t,
    dRep: &mut Repcodes_t,
    cRep: &mut Repcodes_t,
    dst: &mut [u8],
    src: &[u8],
    lastBlock: u32,
    isPartition: u32,
) -> usize {
    const RLE_MAX_LENGTH: usize = 25;

    let dRepOriginal = *dRep;
    if isPartition != 0 {
        ZSTD_seqStore_resolveOffCodes(dRep, cRep, seqStore, seqStore.sequences.len() as u32);
    }
    if dst.len() < ZSTD_blockHeaderSize {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }

    let disableLiteralCompression = ZSTD_literalsCompressionIsDisabled(
        zc.appliedParams.literalCompressionMode,
        zc.appliedParams.cParams.strategy,
        zc.appliedParams.cParams.targetLength,
    ) as i32;
    let bmi2 = ZSTD_CCtx_get_bmi2(zc);
    let mut cSeqsSize = ZSTD_entropyCompressSeqStore_wksp(
        &mut dst[ZSTD_blockHeaderSize..],
        seqStore,
        &zc.prevEntropy,
        &mut zc.nextEntropy,
        zc.appliedParams.cParams.strategy,
        disableLiteralCompression,
        src.len(),
        bmi2,
        &mut zc.entropyScratch,
    );
    if ERR_isError(cSeqsSize) {
        return cSeqsSize;
    }

    if zc.isFirstBlock == 0 && cSeqsSize < RLE_MAX_LENGTH && ZSTD_isRLE(src) != 0 {
        cSeqsSize = 1;
    }

    // Sequence collection not supported when block splitting
    if zc.seqCollector.collectSequences != 0 {
        let rc = ZSTD_copyBlockSequences(
            &mut zc.seqCollector,
            &mut zc.seqCollectorOut,
            seqStore,
            &dRepOriginal.rep,
        );
        if ERR_isError(rc) {
            return rc;
        }
        ZSTD_blockState_confirmRepcodesAndEntropyTables(zc);
        return 0;
    }

    let cSize = if cSeqsSize == 0 {
        let cSize = ZSTD_noCompressBlock(dst, src, lastBlock);
        if ERR_isError(cSize) {
            return cSize;
        }
        *dRep = dRepOriginal;
        cSize
    } else if cSeqsSize == 1 {
        if src.is_empty() {
            return ERROR(ErrorCode::Generic);
        }
        let cSize = ZSTD_rleCompressBlock(dst, src[0], src.len(), lastBlock);
        if ERR_isError(cSize) {
            return cSize;
        }
        *dRep = dRepOriginal;
        cSize
    } else {
        ZSTD_blockState_confirmRepcodesAndEntropyTables(zc);
        let cBlockHeader = lastBlock
            .wrapping_add(
                (crate::decompress::zstd_decompress_block::blockType_e::bt_compressed as u32) << 1,
            )
            .wrapping_add((cSeqsSize as u32) << 3);
        MEM_writeLE24(dst, cBlockHeader);
        ZSTD_blockHeaderSize + cSeqsSize
    };

    if zc.prevEntropy.fse.offcode_repeatMode == FSE_repeat::FSE_repeat_valid {
        zc.prevEntropy.fse.offcode_repeatMode = FSE_repeat::FSE_repeat_check;
    }
    cSize
}

/// Port of `ZSTD_compressBlock_splitBlock_internal`
/// (`zstd_compress.c:4281`).
pub fn ZSTD_compressBlock_splitBlock_internal(
    zc: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: &[u8],
    lastBlock: u32,
    nbSeq: u32,
) -> usize {
    if zc.blockSplitCtx.is_none() {
        let Some(workspace) = ZSTD_blockSplitCtx::try_new() else {
            return ERROR(ErrorCode::MemoryAllocation);
        };
        zc.blockSplitCtx = Some(workspace);
    }
    let mut cSize = 0usize;
    let mut ip = 0usize;
    let mut op = 0usize;
    let mut srcBytesTotal = 0usize;
    let partitions;
    let numSplits = ZSTD_deriveBlockSplits(zc, nbSeq);
    partitions = zc
        .blockSplitCtx
        .as_ref()
        .map(|ctx| ctx.partitions)
        .unwrap_or([0; ZSTD_MAX_NB_BLOCK_SPLITS + 1]);
    let mut dRep = Repcodes_t { rep: zc.prev_rep };
    let mut cRep = Repcodes_t { rep: zc.prev_rep };

    let origSeqStore = match zc.seqStore.take() {
        Some(seqStore) => seqStore,
        None => return ERROR(ErrorCode::Generic),
    };
    let (mut currSeqStore, mut nextSeqStore) = {
        let ctx = zc.blockSplitCtx.as_mut().unwrap();
        (
            ZSTD_takeSplitSeqStore(&mut ctx.currSeqStore),
            ZSTD_takeSplitSeqStore(&mut ctx.nextSeqStore),
        )
    };
    // Keep early errors inside this closure, then restore every moved
    // store before returning. No raw pointers or overlapping borrows of
    // zc and its fields are needed for partition compression.
    let result = (|| {
        if numSplits == 0 {
            ZSTD_deriveSeqStoreChunkInto(&mut currSeqStore, &origSeqStore, 0, nbSeq as usize);
            return ZSTD_compressSeqStore_singleBlock(
                zc,
                &mut currSeqStore,
                &mut dRep,
                &mut cRep,
                dst,
                src,
                lastBlock,
                0,
            );
        }

        ZSTD_deriveSeqStoreChunkInto(
            &mut currSeqStore,
            &origSeqStore,
            0,
            partitions[0] as usize,
        );

        for i in 0..=numSplits {
            let lastPartition = (i == numSplits) as u32;
            let mut lastBlockEntireSrc = 0u32;
            let mut srcBytes = ZSTD_countSeqStoreLiteralsBytes(&currSeqStore)
                + ZSTD_countSeqStoreMatchBytes(&currSeqStore);

            srcBytesTotal += srcBytes;
            if lastPartition != 0 {
                srcBytes += src.len().saturating_sub(srcBytesTotal);
                lastBlockEntireSrc = lastBlock;
            } else {
                ZSTD_deriveSeqStoreChunkInto(
                    &mut nextSeqStore,
                    &origSeqStore,
                    partitions[i] as usize,
                    partitions[i + 1] as usize,
                );
            }

            let cSizeChunk = ZSTD_compressSeqStore_singleBlock(
                zc,
                &mut currSeqStore,
                &mut dRep,
                &mut cRep,
                &mut dst[op..],
                &src[ip..ip + srcBytes],
                lastBlockEntireSrc,
                1,
            );
            if ERR_isError(cSizeChunk) {
                return cSizeChunk;
            }
            ip += srcBytes;
            op += cSizeChunk;
            cSize += cSizeChunk;
            if lastPartition == 0 {
                core::mem::swap(&mut currSeqStore, &mut nextSeqStore);
            }
        }

        zc.prev_rep = dRep.rep;
        cSize
    })();
    zc.seqStore = Some(origSeqStore);
    let ctx = zc.blockSplitCtx.as_mut().unwrap();
    ctx.currSeqStore = currSeqStore;
    ctx.nextSeqStore = nextSeqStore;
    result
}



/// Port of `ZSTD_buildBlockEntropyStats_literals`
/// (`zstd_compress.c:3657`). Builds / selects the literals entropy
/// mode for a block and fills `hufMetadata`.
#[allow(clippy::too_many_arguments)]
pub fn ZSTD_buildBlockEntropyStats_literals(
    src: &[u8],
    prevHuf: &ZSTD_hufCTables_t,
    nextHuf: &mut ZSTD_hufCTables_t,
    hufMetadata: &mut ZSTD_hufCTablesMetadata_t,
    literalsCompressionIsDisabled: bool,
    count: &mut [u32],
    histWksp: &mut [u32],
    hufBuildWksp: &mut [u32],
    hufWriteWksp: &mut [u8],
    hufFlags: i32,
) -> usize {
    use crate::compress::hist::HIST_count_wksp;
    use crate::compress::huf_compress::{
        HUF_buildCTable_wksp, HUF_estimateCompressedSize, HUF_optimalTableLog_internal,
        HUF_validateCTable, HUF_writeCTable_wksp, HUF_SYMBOLVALUE_MAX,
    };
    use crate::compress::zstd_compress_literals::{HUF_repeat, LitHufLog};

    const COMPRESS_LITERALS_SIZE_MIN: usize = 63;

    let srcSize = src.len();
    let mut maxSymbolValue = HUF_SYMBOLVALUE_MAX;
    let mut huffLog = LitHufLog;
    let mut repeat = prevHuf.repeatMode;
    count.fill(0);
    histWksp.fill(0);

    nextHuf.copy_from(prevHuf);

    if literalsCompressionIsDisabled {
        hufMetadata.hType = SymbolEncodingType_e::set_basic;
        return 0;
    }

    let minLitSize = if prevHuf.repeatMode == HUF_repeat::HUF_repeat_valid {
        6
    } else {
        COMPRESS_LITERALS_SIZE_MIN
    };
    if srcSize <= minLitSize {
        hufMetadata.hType = SymbolEncodingType_e::set_basic;
        return 0;
    }

    let largest = HIST_count_wksp(count, &mut maxSymbolValue, src, histWksp);
    if ERR_isError(largest) {
        return largest;
    }
    if largest == srcSize {
        hufMetadata.hType = SymbolEncodingType_e::set_rle;
        return 0;
    }
    if largest <= (srcSize >> 7) + 4 {
        hufMetadata.hType = SymbolEncodingType_e::set_basic;
        return 0;
    }

    if repeat == HUF_repeat::HUF_repeat_check
        && !HUF_validateCTable(&prevHuf.CTable, count, maxSymbolValue)
    {
        repeat = HUF_repeat::HUF_repeat_none;
    }

    nextHuf.CTable.fill(0);
    huffLog = HUF_optimalTableLog_internal(
        huffLog,
        srcSize,
        maxSymbolValue,
        &mut nextHuf.CTable,
        count,
        hufFlags,
    );
    let maxBits = HUF_buildCTable_wksp(
        &mut nextHuf.CTable,
        count,
        maxSymbolValue,
        huffLog,
        hufBuildWksp,
    );
    if ERR_isError(maxBits) {
        return maxBits;
    }
    huffLog = maxBits as u32;

    let newCSize = HUF_estimateCompressedSize(&nextHuf.CTable, count, maxSymbolValue);
    let hSize = HUF_writeCTable_wksp(
        &mut hufMetadata.hufDesBuffer,
        &nextHuf.CTable,
        maxSymbolValue,
        huffLog,
        hufWriteWksp,
    );
    if ERR_isError(hSize) {
        return hSize;
    }

    if repeat != HUF_repeat::HUF_repeat_none {
        let oldCSize = HUF_estimateCompressedSize(&prevHuf.CTable, count, maxSymbolValue);
        if oldCSize < srcSize && (oldCSize <= hSize + newCSize || hSize + 12 >= srcSize) {
            nextHuf.copy_from(prevHuf);
            hufMetadata.hType = SymbolEncodingType_e::set_repeat;
            return 0;
        }
    }
    if newCSize + hSize >= srcSize {
        nextHuf.copy_from(prevHuf);
        hufMetadata.hType = SymbolEncodingType_e::set_basic;
        return 0;
    }

    hufMetadata.hType = SymbolEncodingType_e::set_compressed;
    nextHuf.repeatMode = HUF_repeat::HUF_repeat_check;
    hufMetadata.hufDesSize = hSize;
    hSize
}

/// Port of `ZSTD_buildDummySequencesStatistics` (`zstd_compress.c:3767`).
/// Fast-path that skips `ZSTD_buildSequencesStatistics` when the block
/// has no sequences — emits `set_basic` for all three streams and
/// clears `nextEntropy` repeatModes so the next block must re-emit
/// fresh tables. Zero output bytes because default tables are
/// implicit in the zstd format.
pub fn ZSTD_buildDummySequencesStatistics(
    nextEntropy: &mut ZSTD_fseCTables_t,
) -> ZSTD_symbolEncodingTypeStats_t {
    use crate::compress::zstd_compress_sequences::FSE_repeat;
    nextEntropy.litlength_repeatMode = FSE_repeat::FSE_repeat_none;
    nextEntropy.offcode_repeatMode = FSE_repeat::FSE_repeat_none;
    nextEntropy.matchlength_repeatMode = FSE_repeat::FSE_repeat_none;
    ZSTD_symbolEncodingTypeStats_t {
        LLtype: SymbolEncodingType_e::set_basic,
        Offtype: SymbolEncodingType_e::set_basic,
        MLtype: SymbolEncodingType_e::set_basic,
        size: 0,
        lastCountSize: 0,
        longOffsets: 0,
    }
}

/// Port of `ZSTD_buildBlockEntropyStats_sequences`
/// (`zstd_compress.c:3786`).
pub fn ZSTD_buildBlockEntropyStats_sequences(
    seqStorePtr: &mut SeqStore_t,
    prevEntropy: &ZSTD_fseCTables_t,
    nextEntropy: &mut ZSTD_fseCTables_t,
    cctxParams: &ZSTD_CCtx_params,
    fseMetadata: &mut ZSTD_fseCTablesMetadata_t,
    workspace_u32: &mut [u32],
    entropyWorkspace: &mut [u8],
    histWorkspace: &mut [u32],
) -> usize {
    let strategy = cctxParams.cParams.strategy;
    let nbSeq = seqStorePtr.sequences.len();
    let stats = if nbSeq != 0 {
        ZSTD_buildSequencesStatistics_wksp(
            seqStorePtr,
            nbSeq,
            prevEntropy,
            nextEntropy,
            &mut fseMetadata.fseTablesBuffer,
            strategy,
            workspace_u32,
            entropyWorkspace,
            histWorkspace,
        )
    } else {
        ZSTD_buildDummySequencesStatistics(nextEntropy)
    };
    if ERR_isError(stats.size) {
        return stats.size;
    }
    fseMetadata.llType = stats.LLtype;
    fseMetadata.ofType = stats.Offtype;
    fseMetadata.mlType = stats.MLtype;
    fseMetadata.lastCountSize = stats.lastCountSize;
    fseMetadata.fseTablesSize = stats.size;
    stats.size
}

/// Port of `ZSTD_buildBlockEntropyStats`
/// (`zstd_compress.c:3822`).
pub fn ZSTD_buildBlockEntropyStats(
    seqStorePtr: &mut SeqStore_t,
    prevEntropy: &ZSTD_entropyCTables_t,
    nextEntropy: &mut ZSTD_entropyCTables_t,
    cctxParams: &ZSTD_CCtx_params,
    entropyMetadata: &mut ZSTD_entropyCTablesMetadata_t,
    scratch: &mut ZSTD_entropyScratch,
) -> usize {
    use crate::compress::zstd_compress_literals::ZSTD_literalsCompressionIsDisabled;
    use crate::compress::zstd_compress_sequences::ZSTD_btultra;
    use crate::decompress::huf_decompress::HUF_flags_optimalDepth;

    let huf_useOptDepth = cctxParams.cParams.strategy >= ZSTD_btultra;
    let hufFlags = if huf_useOptDepth {
        HUF_flags_optimalDepth
    } else {
        0
    };

    let hufDesSize = ZSTD_buildBlockEntropyStats_literals(
        &seqStorePtr.literals,
        &prevEntropy.huf,
        &mut nextEntropy.huf,
        &mut entropyMetadata.hufMetadata,
        ZSTD_literalsCompressionIsDisabled(
            cctxParams.literalCompressionMode,
            cctxParams.cParams.strategy,
            cctxParams.cParams.targetLength,
        ),
        &mut scratch.hufCount,
        &mut scratch.hufHistWorkspace,
        &mut scratch.hufBuildWorkspace,
        &mut scratch.hufWriteWorkspace,
        hufFlags,
    );
    if ERR_isError(hufDesSize) {
        return hufDesSize;
    }
    entropyMetadata.hufMetadata.hufDesSize = hufDesSize;

    let fseTableSize = ZSTD_buildBlockEntropyStats_sequences(
        seqStorePtr,
        &prevEntropy.fse,
        &mut nextEntropy.fse,
        cctxParams,
        &mut entropyMetadata.fseMetadata,
        &mut scratch.blockWorkspaceU32,
        &mut scratch.entropyWorkspace,
        &mut scratch.seqHistWorkspace,
    );
    if ERR_isError(fseTableSize) {
        return fseTableSize;
    }
    entropyMetadata.fseMetadata.fseTablesSize = fseTableSize;
    0
}

/// Port of `ZSTD_buildSequencesStatistics`. Runs histogram →
/// `ZSTD_selectEncodingType` → `ZSTD_buildCTable` for each of the
/// three sequence streams (LL → Off → ML), writing NCount headers /
/// RLE bytes into `dst` and populating `nextEntropy`'s CTables +
/// repeat-modes in place. `countWorkspace` is the histogram target
/// (≥ MaxSeq+1 u32s); `entropyWorkspace` is the FSE-build workspace
/// bytes (sized per upstream's ENTROPY_WORKSPACE_SIZE).
///
/// Rust signature note: upstream takes `prevEntropy` as a `const*`;
/// we take `&ZSTD_fseCTables_t` and reuse by-value clones of the
/// repeatModes (they're `Copy`-able enums).
#[allow(clippy::too_many_arguments)]
pub fn ZSTD_buildSequencesStatistics_wksp(
    seqStore: &mut SeqStore_t,
    nbSeq: usize,
    prevEntropy: &ZSTD_fseCTables_t,
    nextEntropy: &mut ZSTD_fseCTables_t,
    dst: &mut [u8],
    strategy: u32,
    countWorkspace: &mut [u32],
    entropyWorkspace: &mut [u8],
    histWorkspace: &mut [u32],
) -> ZSTD_symbolEncodingTypeStats_t {
    let longOffsets = ZSTD_seqToCodes(seqStore);
    ZSTD_buildSequencesStatistics_wksp_precomputed_codes(
        seqStore,
        nbSeq,
        longOffsets,
        prevEntropy,
        nextEntropy,
        dst,
        strategy,
        countWorkspace,
        entropyWorkspace,
        histWorkspace,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn ZSTD_buildSequencesStatistics_wksp_precomputed_codes(
    seqStore: &mut SeqStore_t,
    nbSeq: usize,
    longOffsets: i32,
    prevEntropy: &ZSTD_fseCTables_t,
    nextEntropy: &mut ZSTD_fseCTables_t,
    dst: &mut [u8],
    strategy: u32,
    countWorkspace: &mut [u32],
    entropyWorkspace: &mut [u8],
    histWorkspace: &mut [u32],
) -> ZSTD_symbolEncodingTypeStats_t {
    let mut stats = ZSTD_symbolEncodingTypeStats_t {
        longOffsets,
        ..Default::default()
    };
    debug_assert!(nbSeq != 0);

    histWorkspace.fill(0);
    let mut op = 0usize;

    // --- Literal Lengths ---
    {
        let mut max = MaxLL;
        let mostFrequent = HIST_countFast_wksp(
            countWorkspace,
            &mut max,
            &seqStore.llCode[..nbSeq],
            histWorkspace,
        );
        nextEntropy.litlength_repeatMode = prevEntropy.litlength_repeatMode;
        stats.LLtype = ZSTD_selectEncodingType(
            &mut nextEntropy.litlength_repeatMode,
            countWorkspace,
            max,
            mostFrequent,
            nbSeq,
            LLFSELog,
            &prevEntropy.litlengthCTable,
            &LL_defaultNorm,
            LL_defaultNormLog,
            ZSTD_DefaultPolicy_e::ZSTD_defaultAllowed,
            strategy,
        );
        let countSize = ZSTD_buildCTable(
            &mut dst[op..],
            &mut nextEntropy.litlengthCTable,
            LLFSELog,
            stats.LLtype,
            countWorkspace,
            max,
            &seqStore.llCode[..nbSeq],
            nbSeq,
            &LL_defaultNorm,
            LL_defaultNormLog,
            MaxLL,
            &prevEntropy.litlengthCTable,
            prevEntropy.litlengthCTable.len() * 4,
            entropyWorkspace,
        );
        if ERR_isError(countSize) {
            stats.size = countSize;
            return stats;
        }
        if stats.LLtype == SymbolEncodingType_e::set_compressed {
            stats.lastCountSize = countSize;
        }
        op += countSize;
    }

    // --- Offsets ---
    {
        let mut max = MaxOff;
        let mostFrequent = HIST_countFast_wksp(
            countWorkspace,
            &mut max,
            &seqStore.ofCode[..nbSeq],
            histWorkspace,
        );
        let defaultPolicy = if max <= DefaultMaxOff {
            ZSTD_DefaultPolicy_e::ZSTD_defaultAllowed
        } else {
            ZSTD_DefaultPolicy_e::ZSTD_defaultDisallowed
        };
        nextEntropy.offcode_repeatMode = prevEntropy.offcode_repeatMode;
        stats.Offtype = ZSTD_selectEncodingType(
            &mut nextEntropy.offcode_repeatMode,
            countWorkspace,
            max,
            mostFrequent,
            nbSeq,
            OffFSELog,
            &prevEntropy.offcodeCTable,
            &OF_defaultNorm,
            OF_defaultNormLog,
            defaultPolicy,
            strategy,
        );
        let countSize = ZSTD_buildCTable(
            &mut dst[op..],
            &mut nextEntropy.offcodeCTable,
            OffFSELog,
            stats.Offtype,
            countWorkspace,
            max,
            &seqStore.ofCode[..nbSeq],
            nbSeq,
            &OF_defaultNorm,
            OF_defaultNormLog,
            DefaultMaxOff,
            &prevEntropy.offcodeCTable,
            prevEntropy.offcodeCTable.len() * 4,
            entropyWorkspace,
        );
        if ERR_isError(countSize) {
            stats.size = countSize;
            return stats;
        }
        if stats.Offtype == SymbolEncodingType_e::set_compressed {
            stats.lastCountSize = countSize;
        }
        op += countSize;
    }

    // --- Match Lengths ---
    {
        let mut max = MaxML;
        let mostFrequent = HIST_countFast_wksp(
            countWorkspace,
            &mut max,
            &seqStore.mlCode[..nbSeq],
            histWorkspace,
        );
        nextEntropy.matchlength_repeatMode = prevEntropy.matchlength_repeatMode;
        stats.MLtype = ZSTD_selectEncodingType(
            &mut nextEntropy.matchlength_repeatMode,
            countWorkspace,
            max,
            mostFrequent,
            nbSeq,
            MLFSELog,
            &prevEntropy.matchlengthCTable,
            &ML_defaultNorm,
            ML_defaultNormLog,
            ZSTD_DefaultPolicy_e::ZSTD_defaultAllowed,
            strategy,
        );
        let countSize = ZSTD_buildCTable(
            &mut dst[op..],
            &mut nextEntropy.matchlengthCTable,
            MLFSELog,
            stats.MLtype,
            countWorkspace,
            max,
            &seqStore.mlCode[..nbSeq],
            nbSeq,
            &ML_defaultNorm,
            ML_defaultNormLog,
            MaxML,
            &prevEntropy.matchlengthCTable,
            prevEntropy.matchlengthCTable.len() * 4,
            entropyWorkspace,
        );
        if ERR_isError(countSize) {
            stats.size = countSize;
            return stats;
        }
        if stats.MLtype == SymbolEncodingType_e::set_compressed {
            stats.lastCountSize = countSize;
        }
        op += countSize;
    }

    stats.size = op;
    stats
}

#[allow(clippy::too_many_arguments)]
pub fn ZSTD_buildSequencesStatistics(
    seqStore: &mut SeqStore_t,
    nbSeq: usize,
    prevEntropy: &ZSTD_fseCTables_t,
    nextEntropy: &mut ZSTD_fseCTables_t,
    dst: &mut [u8],
    strategy: u32,
    countWorkspace: &mut [u32],
    entropyWorkspace: &mut [u8],
) -> ZSTD_symbolEncodingTypeStats_t {
    let mut histWorkspace = [0u32; 1024];
    ZSTD_buildSequencesStatistics_wksp(
        seqStore,
        nbSeq,
        prevEntropy,
        nextEntropy,
        dst,
        strategy,
        countWorkspace,
        entropyWorkspace,
        &mut histWorkspace,
    )
}

/// Port of `ZSTD_hufCTables_t`. Literal-Huffman CTable + its repeat
/// mode. Sized for a 255-symbol alphabet (upstream
/// `HUF_CTABLE_SIZE_ST(255) = 257`).
#[derive(Debug, Clone)]
pub struct ZSTD_hufCTables_t {
    pub CTable: Vec<HUF_CElt>,
    pub repeatMode: HUF_repeat,
}

impl Default for ZSTD_hufCTables_t {
    fn default() -> Self {
        Self::try_new().expect("could not allocate a compression Huffman table")
    }
}

impl ZSTD_hufCTables_t {
    fn try_new() -> Option<Self> {
        Some(Self {
            CTable: crate::common::try_filled_vec(257, HUF_CElt::default())?,
            repeatMode: HUF_repeat::HUF_repeat_none,
        })
    }

    pub(crate) fn copy_from(&mut self, source: &Self) {
        self.CTable.copy_from_slice(&source.CTable);
        self.repeatMode = source.repeatMode;
    }
}

/// Port of `ZSTD_entropyCTables_t`.
#[derive(Debug, Clone, Default)]
pub struct ZSTD_entropyCTables_t {
    pub huf: ZSTD_hufCTables_t,
    pub fse: ZSTD_fseCTables_t,
}

impl ZSTD_entropyCTables_t {
    pub(crate) fn try_new() -> Option<Self> {
        Some(Self {
            huf: ZSTD_hufCTables_t::try_new()?,
            fse: ZSTD_fseCTables_t::try_new()?,
        })
    }

    fn copy_from(&mut self, source: &Self) {
        self.huf.copy_from(&source.huf);
        self.fse.copy_from(&source.fse);
    }
}

const SUSPECT_UNCOMPRESSIBLE_LITERAL_RATIO: usize = 20;

/// Port of `ZSTD_entropyCompressSeqStore_internal`. Emits a full
/// compressed block body:
///   1. Literal section via `ZSTD_compressLiterals`
///   2. Sequence-count header (1/2/3 bytes)
///   3. 3 CTables + NCount headers via `ZSTD_buildSequencesStatistics`
///   4. FSE-coded sequence stream via `ZSTD_encodeSequences`
///
/// Returns total bytes written, or `0` if the caller should fall back
/// to an uncompressed block (upstream's "1.3.4 bug" avoidance), or a
/// zstd error code.
///
/// Rust signature note: upstream takes `literals: *const void` pointing
/// at the seq-store's literal buffer. We take the full `SeqStore_t`
/// (which owns `literals`) + the `disableLiteralCompression` flag that
/// upstream computes from `cctxParams`.
#[allow(clippy::too_many_arguments)]
pub fn ZSTD_entropyCompressSeqStore_internal_wksp(
    dst: &mut [u8],
    seqStore: &mut SeqStore_t,
    prevEntropy: &ZSTD_entropyCTables_t,
    nextEntropy: &mut ZSTD_entropyCTables_t,
    strategy: u32,
    disableLiteralCompression: i32,
    bmi2: i32,
    countWorkspace: &mut [u32],
    entropyWorkspace: &mut [u8],
    histWorkspace: &mut [u32],
) -> usize {
    ZSTD_entropyCompressSeqStore_internal_wksp_precomputed_codes(
        dst,
        seqStore,
        prevEntropy,
        nextEntropy,
        strategy,
        disableLiteralCompression,
        bmi2,
        None,
        None,
        countWorkspace,
        entropyWorkspace,
        histWorkspace,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn ZSTD_entropyCompressSeqStore_internal_wksp_precomputed_codes(
    dst: &mut [u8],
    seqStore: &mut SeqStore_t,
    prevEntropy: &ZSTD_entropyCTables_t,
    nextEntropy: &mut ZSTD_entropyCTables_t,
    strategy: u32,
    disableLiteralCompression: i32,
    bmi2: i32,
    precomputedLongOffsets: Option<i32>,
    externalLiterals: Option<&[u8]>,
    countWorkspace: &mut [u32],
    entropyWorkspace: &mut [u8],
    histWorkspace: &mut [u32],
) -> usize {
    let nbSeq = seqStore.sequences.len();
    let literals = externalLiterals.unwrap_or(&seqStore.literals);
    let litSize = literals.len();
    let dstCapacity = dst.len();
    let mut op = 0usize;

    // --- 1. Compress literals ---
    let suspectUncompressible =
        if nbSeq == 0 || litSize / nbSeq >= SUSPECT_UNCOMPRESSIBLE_LITERAL_RATIO {
            1
        } else {
            0
        };
    // Upstream passes both `prevHuf` and `nextHuf` to
    // `ZSTD_compressLiterals()`, and that helper starts by copying the
    // full previous HUF state into `nextHuf`. We need the same state
    // here so repeat/check mode validates and possibly reuses the
    // previous table, not a stale table already sitting in `nextEntropy`.
    nextEntropy.huf.copy_from(&prevEntropy.huf);
    let cSize = ZSTD_compressLiterals(
        &mut dst[op..],
        literals,
        disableLiteralCompression,
        strategy,
        Some(&mut nextEntropy.huf.CTable),
        Some(&mut nextEntropy.huf.repeatMode),
        suspectUncompressible,
        bmi2,
    );
    if ERR_isError(cSize) {
        return cSize;
    }
    op += cSize;

    // --- 2. Sequence-count header (1/2/3 bytes) ---
    if dstCapacity - op < 3 + 1 {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    if nbSeq < 128 {
        dst[op] = nbSeq as u8;
        op += 1;
    } else if (nbSeq as i32) < LONGNBSEQ {
        dst[op] = ((nbSeq >> 8) + 0x80) as u8;
        dst[op + 1] = nbSeq as u8;
        op += 2;
    } else {
        dst[op] = 0xFF;
        MEM_writeLE16(&mut dst[op + 1..], (nbSeq as i32 - LONGNBSEQ) as u16);
        op += 3;
    }

    if nbSeq == 0 {
        // Carry prev tables over (upstream: memcpy(&next.fse, &prev.fse)).
        nextEntropy.fse.copy_from(&prevEntropy.fse);
        return op;
    }

    // --- 3. Sequence statistics (NCount headers + CTables) ---
    let seqHead_pos = op;
    op += 1;
    let stats = if let Some(longOffsets) = precomputedLongOffsets {
        ZSTD_buildSequencesStatistics_wksp_precomputed_codes(
            seqStore,
            nbSeq,
            longOffsets,
            &prevEntropy.fse,
            &mut nextEntropy.fse,
            &mut dst[op..],
            strategy,
            countWorkspace,
            entropyWorkspace,
            histWorkspace,
        )
    } else {
        ZSTD_buildSequencesStatistics_wksp(
            seqStore,
            nbSeq,
            &prevEntropy.fse,
            &mut nextEntropy.fse,
            &mut dst[op..],
            strategy,
            countWorkspace,
            entropyWorkspace,
            histWorkspace,
        )
    };
    if ERR_isError(stats.size) {
        return stats.size;
    }
    let seqHeadByte =
        ((stats.LLtype as u8) << 6) | ((stats.Offtype as u8) << 4) | ((stats.MLtype as u8) << 2);
    dst[seqHead_pos] = seqHeadByte;
    op += stats.size;

    // --- 4. FSE-coded sequence bit-stream ---
    let bitstreamSize = ZSTD_encodeSequences(
        &mut dst[op..],
        &nextEntropy.fse.matchlengthCTable,
        &seqStore.mlCode[..nbSeq],
        &nextEntropy.fse.offcodeCTable,
        &seqStore.ofCode[..nbSeq],
        &nextEntropy.fse.litlengthCTable,
        &seqStore.llCode[..nbSeq],
        &seqStore.sequences[..nbSeq],
        nbSeq,
        stats.longOffsets,
        bmi2,
    );
    if ERR_isError(bitstreamSize) {
        return bitstreamSize;
    }
    op += bitstreamSize;

    // Upstream 1.3.4-bug avoidance: if the last NCount was 2 bytes and
    // the bitstream is 1 byte (total 3), emit uncompressed instead.
    if stats.lastCountSize != 0 && (stats.lastCountSize + bitstreamSize) < 4 {
        return 0;
    }
    op
}

pub fn ZSTD_entropyCompressSeqStore_internal(
    dst: &mut [u8],
    seqStore: &mut SeqStore_t,
    prevEntropy: &ZSTD_entropyCTables_t,
    nextEntropy: &mut ZSTD_entropyCTables_t,
    strategy: u32,
    disableLiteralCompression: i32,
    bmi2: i32,
) -> usize {
    let Some(mut scratch) = ZSTD_entropyScratch::try_new() else {
        return ERROR(ErrorCode::MemoryAllocation);
    };
    ZSTD_entropyCompressSeqStore_internal_wksp(
        dst,
        seqStore,
        prevEntropy,
        nextEntropy,
        strategy,
        disableLiteralCompression,
        bmi2,
        &mut scratch.seqCountWorkspace,
        &mut scratch.seqEntropyWorkspace,
        &mut scratch.seqHistWorkspace,
    )
}

/// Port of `ZSTD_entropyCompressSeqStore_wExtLitBuffer` + the
/// `ZSTD_entropyCompressSeqStore` wrapper — checks the ratio-vs-raw
/// gate via `ZSTD_minGain` and falls back to "emit uncompressed"
/// (return 0) when the compressed payload doesn't beat the source by
/// the strategy-driven threshold.
pub fn ZSTD_entropyCompressSeqStore(
    dst: &mut [u8],
    seqStore: &mut SeqStore_t,
    prevEntropy: &ZSTD_entropyCTables_t,
    nextEntropy: &mut ZSTD_entropyCTables_t,
    strategy: u32,
    disableLiteralCompression: i32,
    blockSize: usize,
    bmi2: i32,
) -> usize {
    let Some(mut scratch) = ZSTD_entropyScratch::try_new() else {
        return ERROR(ErrorCode::MemoryAllocation);
    };
    ZSTD_entropyCompressSeqStore_wksp(
        dst,
        seqStore,
        prevEntropy,
        nextEntropy,
        strategy,
        disableLiteralCompression,
        blockSize,
        bmi2,
        &mut scratch,
    )
}

pub fn ZSTD_entropyCompressSeqStore_wksp(
    dst: &mut [u8],
    seqStore: &mut SeqStore_t,
    prevEntropy: &ZSTD_entropyCTables_t,
    nextEntropy: &mut ZSTD_entropyCTables_t,
    strategy: u32,
    disableLiteralCompression: i32,
    blockSize: usize,
    bmi2: i32,
    scratch: &mut ZSTD_entropyScratch,
) -> usize {
    ZSTD_entropyCompressSeqStore_wksp_precomputed_codes(
        dst,
        seqStore,
        prevEntropy,
        nextEntropy,
        strategy,
        disableLiteralCompression,
        blockSize,
        bmi2,
        None,
        scratch,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn ZSTD_entropyCompressSeqStore_wksp_precomputed_codes(
    dst: &mut [u8],
    seqStore: &mut SeqStore_t,
    prevEntropy: &ZSTD_entropyCTables_t,
    nextEntropy: &mut ZSTD_entropyCTables_t,
    strategy: u32,
    disableLiteralCompression: i32,
    blockSize: usize,
    bmi2: i32,
    precomputedLongOffsets: Option<i32>,
    scratch: &mut ZSTD_entropyScratch,
) -> usize {
    let dstCapacity = dst.len();
    let cSize = ZSTD_entropyCompressSeqStore_internal_wksp_precomputed_codes(
        dst,
        seqStore,
        prevEntropy,
        nextEntropy,
        strategy,
        disableLiteralCompression,
        bmi2,
        precomputedLongOffsets,
        None,
        &mut scratch.seqCountWorkspace,
        &mut scratch.seqEntropyWorkspace,
        &mut scratch.seqHistWorkspace,
    );
    if cSize == 0 {
        return 0;
    }
    // If internal ran out of space but a raw block would fit, fall back.
    if cSize == ERROR(ErrorCode::DstSizeTooSmall) && blockSize <= dstCapacity {
        return 0;
    }
    if ERR_isError(cSize) {
        return cSize;
    }
    let minGain = ZSTD_minGain(blockSize, strategy);
    let maxCSize = blockSize.saturating_sub(minGain);
    if cSize >= maxCSize {
        return 0; // not compressible enough
    }
    debug_assert!(cSize < ZSTD_BLOCKSIZE_MAX);
    cSize
}

/// Port of `ZSTD_noCompressBlock`. Writes a 3-byte block header
/// signalling a raw (uncompressed) block, then copies `src` verbatim.
/// `lastBlock` is the last-block bit (0 or 1). Returns the total
/// number of bytes written (header + payload) or an error code.
pub fn ZSTD_noCompressBlock(dst: &mut [u8], src: &[u8], lastBlock: u32) -> usize {
    use crate::decompress::zstd_decompress_block::{blockType_e, ZSTD_blockHeaderSize};
    let cBlockHeader24 = lastBlock
        .wrapping_add((blockType_e::bt_raw as u32) << 1)
        .wrapping_add((src.len() as u32) << 3);
    if src.len() + ZSTD_blockHeaderSize > dst.len() {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    MEM_writeLE24(dst, cBlockHeader24);
    dst[ZSTD_blockHeaderSize..ZSTD_blockHeaderSize + src.len()].copy_from_slice(src);
    ZSTD_blockHeaderSize + src.len()
}

/// Port of `ZSTD_rleCompressBlock`. Writes a 3-byte block header + 1
/// RLE symbol byte (total 4 bytes).
pub fn ZSTD_rleCompressBlock(dst: &mut [u8], rleByte: u8, srcSize: usize, lastBlock: u32) -> usize {
    use crate::decompress::zstd_decompress_block::blockType_e;
    let cBlockHeader = lastBlock
        .wrapping_add((blockType_e::bt_rle as u32) << 1)
        .wrapping_add((srcSize as u32) << 3);
    if dst.len() < 4 {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    MEM_writeLE24(dst, cBlockHeader);
    dst[3] = rleByte;
    4
}









/// Port of `ZSTD_CCtxParams_setZstdParams` (zstd_compress.c:423).
/// Copies a `ZSTD_parameters` bundle into a `ZSTD_CCtx_params`
/// struct. Upstream asserts cParams validity; we match that contract
/// by calling `ZSTD_checkCParams` and propagating any error as a
/// return value (upstream's `assert` relies on callers having already
/// validated). Sets `compressionLevel` to `ZSTD_NO_CLEVEL` per
/// upstream, since cParams are assumed fully defined.
pub fn ZSTD_CCtxParams_setZstdParams(
    cctxParams: &mut ZSTD_CCtx_params,
    params: &ZSTD_parameters,
) -> usize {
    let rc = ZSTD_checkCParams(params.cParams);
    if ERR_isError(rc) {
        return rc;
    }
    cctxParams.cParams = params.cParams;
    cctxParams.fParams = params.fParams;
    cctxParams.compressionLevel = ZSTD_NO_CLEVEL;
    0
}

/// Port of `BlockSummary` (zstd_compress_internal.h:1528).
/// Summary of a single block's sequence list — returned by
/// `ZSTD_get1BlockSummary` so the ZSTD_compressSequences driver can
/// size the output block's header before emitting bytes.
#[derive(Debug, Clone, Copy, Default)]
pub struct BlockSummary {
    pub nbSequences: usize,
    pub blockSize: usize,
    pub litSize: usize,
}

/// Port of `ZSTD_get1BlockSummary` (zstd_compress.c:7919).
/// Totals caller-supplied lengths through the end-of-block delimiter.
pub fn ZSTD_get1BlockSummary(seqs: &[ZSTD_Sequence]) -> BlockSummary {
    let mut litSize = 0u32;
    let mut blockSize = 0u32;
    for (n, seq) in seqs.iter().enumerate() {
        let Some(nextLitSize) = litSize.checked_add(seq.litLength) else {
            break;
        };
        let Some(nextBlockSize) = blockSize
            .checked_add(seq.litLength)
            .and_then(|size| size.checked_add(seq.matchLength))
        else {
            break;
        };
        if seq.matchLength == 0 {
            // Conversion also validates that the delimiter's offset is zero.
            return BlockSummary {
                nbSequences: n + 1,
                blockSize: nextBlockSize as usize,
                litSize: nextLitSize as usize,
            };
        }
        litSize = nextLitSize;
        blockSize = nextBlockSize;
    }
    BlockSummary {
        nbSequences: ERROR(ErrorCode::ExternalSequencesInvalid),
        ..BlockSummary::default()
    }
}

/// Port of `ZSTD_initCCtx` (zstd_compress.c:110). Upstream zeros the
/// whole struct and applies default parameters via
/// `ZSTD_CCtx_reset(_parameters)`. Our port's CCtx is already
/// default-constructed via `ZSTD_CCtx::default()`; this helper simply
/// resets the struct to defaults while preserving the requested
/// `customMem` bundle on the live CCtx.
pub fn ZSTD_initCCtx(cctx: &mut ZSTD_CCtx, _customMem: ZSTD_customMem) {
    let preservedCustomMem = if ZSTD_customMem_isNull(_customMem) {
        cctx.customMem
    } else {
        _customMem
    };
    *cctx = ZSTD_CCtx::default();
    cctx.customMem = preservedCustomMem;
    cctx.requestedParams.customMem = preservedCustomMem;
    cctx.appliedParams.customMem = preservedCustomMem;
    let _ = ZSTD_CCtx_reset(cctx, ZSTD_ResetDirective::ZSTD_reset_parameters);
}

/// Port of `ZSTD_useTargetCBlockSize` (zstd_compress.c:2749). True
/// when `targetCBlockSize != 0` — enables the superblock compressor.
#[inline]
pub fn ZSTD_useTargetCBlockSize(cctxParams: &ZSTD_CCtx_params) -> bool {
    cctxParams.targetCBlockSize != 0
}

/// Port of `ZSTD_blockSplitterEnabled` (zstd_compress.c:2760). True
/// when `postBlockSplitter` is explicitly enabled. Upstream asserts
/// `postBlockSplitter != ZSTD_ps_auto` here; `ps_auto` resolves via
/// `ZSTD_resolveBlockSplitterMode` before this is called.
#[inline]
pub fn ZSTD_blockSplitterEnabled(cctxParams: &ZSTD_CCtx_params) -> bool {
    cctxParams.postBlockSplitter == crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_enable
}

/// Port of `ZSTD_isUpdateAuthorized` (zstd_compress.c:674). Returns
/// true if a given `ZSTD_cParameter` is safe to update mid-session
/// (i.e. after `compressStream` has started), false if changing it
/// would require resetting the CCtx.
#[inline]
pub fn ZSTD_isUpdateAuthorized(param: ZSTD_cParameter) -> bool {
    match param {
        ZSTD_cParameter::ZSTD_c_compressionLevel
        | ZSTD_cParameter::ZSTD_c_hashLog
        | ZSTD_cParameter::ZSTD_c_chainLog
        | ZSTD_cParameter::ZSTD_c_searchLog
        | ZSTD_cParameter::ZSTD_c_minMatch
        | ZSTD_cParameter::ZSTD_c_targetLength
        | ZSTD_cParameter::ZSTD_c_strategy
        | ZSTD_cParameter::ZSTD_c_blockSplitterLevel => true,

        ZSTD_cParameter::ZSTD_c_format
        | ZSTD_cParameter::ZSTD_c_windowLog
        | ZSTD_cParameter::ZSTD_c_contentSizeFlag
        | ZSTD_cParameter::ZSTD_c_checksumFlag
        | ZSTD_cParameter::ZSTD_c_dictIDFlag
        | ZSTD_cParameter::ZSTD_c_forceMaxWindow
        | ZSTD_cParameter::ZSTD_c_nbWorkers
        | ZSTD_cParameter::ZSTD_c_jobSize
        | ZSTD_cParameter::ZSTD_c_overlapLog
        | ZSTD_cParameter::ZSTD_c_rsyncable
        | ZSTD_cParameter::ZSTD_c_enableDedicatedDictSearch
        | ZSTD_cParameter::ZSTD_c_enableLongDistanceMatching
        | ZSTD_cParameter::ZSTD_c_ldmHashLog
        | ZSTD_cParameter::ZSTD_c_ldmMinMatch
        | ZSTD_cParameter::ZSTD_c_ldmBucketSizeLog
        | ZSTD_cParameter::ZSTD_c_ldmHashRateLog
        | ZSTD_cParameter::ZSTD_c_forceAttachDict
        | ZSTD_cParameter::ZSTD_c_literalCompressionMode
        | ZSTD_cParameter::ZSTD_c_targetCBlockSize
        | ZSTD_cParameter::ZSTD_c_srcSizeHint
        | ZSTD_cParameter::ZSTD_c_stableInBuffer
        | ZSTD_cParameter::ZSTD_c_stableOutBuffer
        | ZSTD_cParameter::ZSTD_c_blockDelimiters
        | ZSTD_cParameter::ZSTD_c_validateSequences
        | ZSTD_cParameter::ZSTD_c_splitAfterSequences
        | ZSTD_cParameter::ZSTD_c_useRowMatchFinder
        | ZSTD_cParameter::ZSTD_c_deterministicRefPrefix
        | ZSTD_cParameter::ZSTD_c_prefetchCDictTables
        | ZSTD_cParameter::ZSTD_c_enableSeqProducerFallback
        | ZSTD_cParameter::ZSTD_c_maxBlockSize
        | ZSTD_cParameter::ZSTD_c_repcodeResolution => false,
    }
}

/// Port of `ZSTD_freeCCtxContent` (`zstd_compress.c:178`).
pub fn ZSTD_freeCCtxContent(cctx: &mut ZSTD_CCtx) {
    #[cfg(feature = "mt")]
    {
        // pending jobs may use the dictionary
        crate::compress::zstdmt_compress::ZSTDMT_freeCCtx(cctx.mtctx.take());
    }
    ZSTD_clearAllDicts(cctx);
    // ZSTD_cwksp_free
    cctx.ms = None;
    cctx.seqStore = None;
    cctx.inBuff = Vec::new();
    cctx.outBuff = Vec::new();
    cctx.winOwned = [Vec::new(), Vec::new()];
    cctx.winCDict = None;
}

/// Port of `ZSTD_CCtx_trace` (`zstd_compress.c:5407`). Tracing is not
/// compiled in (upstream `ZSTD_TRACE == 0`).
#[inline]
pub fn ZSTD_CCtx_trace(_cctx: &mut ZSTD_CCtx, _extraCSize: usize) {}

/// Port of `ZSTD_hasExtSeqProd` (zstd_compress_internal.h:1613).
/// Upstream returns true iff the CCtxParams struct carries an
/// external sequence producer callback.
#[inline]
pub fn ZSTD_hasExtSeqProd(params: &ZSTD_CCtx_params) -> bool {
    params.extSeqProdFunc.is_some()
}

/// Port of `ZSTD_getSeqStore` (zstd_compress.c:230). Returns the
/// CCtx's seq store, if it's been allocated. Upstream always has a
/// `seqStore` field; our port defers allocation so the caller may
/// see `None` on a freshly-created CCtx before the first compression
/// call seeds it.
#[inline]
pub fn ZSTD_getSeqStore(ctx: &ZSTD_CCtx) -> Option<&crate::compress::seq_store::SeqStore_t> {
    ctx.seqStore.as_ref()
}

/// Port of `ZSTD_maybeRLE`. Heuristic used by the block-splitter:
/// a block with very few sequences and very few literals is a
/// candidate for the `bt_rle` path. Upstream (zstd_compress.c:3622)
/// returns true when `nbSeqs < 4 && nbLits < 10`.
pub fn ZSTD_maybeRLE(seqStore: &crate::compress::seq_store::SeqStore_t) -> bool {
    seqStore.sequences.len() < 4 && seqStore.literals.len() < 10
}

/// Port of `ZSTD_isRLE`. Returns `1` iff every byte of `src` equals
/// `src[0]`. Upstream uses a size_t-strided unrolled loop; the Rust
/// port uses `Iterator::all` which the compiler auto-vectorizes.
pub fn ZSTD_isRLE(src: &[u8]) -> i32 {
    if src.is_empty() {
        return 1;
    }
    let first = src[0];
    if src.iter().all(|&b| b == first) {
        1
    } else {
        0
    }
}

/// Port of `ZSTD_FrameParameters`. Controls frame-header optionals:
/// content-size, dictID-inclusion, and XXH64 checksum trailer.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZSTD_FrameParameters {
    /// Emit the content size when known. `ZSTD_getParams` and initialized
    /// compression contexts enable this flag. The derived `Default` for
    /// this struct sets all three flags to zero.
    pub contentSizeFlag: u32,
    /// Emit an XXH64 checksum trailer.
    pub checksumFlag: u32,
    /// Suppress dictID in the header (upstream default: 0 = include).
    pub noDictIDFlag: u32,
}

/// Upstream `ZSTD_FRAMEHEADERSIZE_MAX` — worst-case header size.
pub const ZSTD_FRAMEHEADERSIZE_MAX: usize = 18;

/// Port of `ZSTD_forceIgnoreChecksum_e`. Controls
/// `ZSTD_d_forceIgnoreChecksum` — whether the decompressor validates
/// the XXH64 trailer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ZSTD_forceIgnoreChecksum_e {
    #[default]
    ZSTD_d_validateChecksum = 0,
    ZSTD_d_ignoreChecksum = 1,
}

/// Port of `ZSTD_refMultipleDDicts_e`. Controls
/// `ZSTD_d_refMultipleDDicts`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ZSTD_refMultipleDDicts_e {
    #[default]
    ZSTD_rmd_refSingleDDict = 0,
    ZSTD_rmd_refMultipleDDicts = 1,
}

/// Port of `ZSTD_dictAttachPref_e`. Dictionary attach/copy/load
/// preference — normally driven by an internal heuristic.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ZSTD_dictAttachPref_e {
    #[default]
    ZSTD_dictDefaultAttach = 0,
    ZSTD_dictForceAttach = 1,
    ZSTD_dictForceCopy = 2,
    ZSTD_dictForceLoad = 3,
}

/// Port of `ZSTD_literalCompressionMode_e`. Deprecated in upstream in
/// favor of `ZSTD_ParamSwitch_e` — kept for API parity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ZSTD_literalCompressionMode_e {
    #[default]
    ZSTD_lcm_auto = 0,
    ZSTD_lcm_huffman = 1,
    ZSTD_lcm_uncompressed = 2,
}

/// Tracks input and output progress during streaming compression.
/// Multithreaded compression also reports the next job ID and the
/// number of jobs with unconsumed input. Both fields are zero in
/// single-threaded mode.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZSTD_frameProgression {
    pub ingested: u64,
    pub consumed: u64,
    pub produced: u64,
    pub flushed: u64,
    pub currentJobID: u32,
    pub nbActiveWorkers: u32,
}

/// Port of `ZSTD_getFrameProgression` (`zstd_compress.c:1985`).
pub fn ZSTD_getFrameProgression(cctx: &ZSTD_CCtx) -> ZSTD_frameProgression {
    #[cfg(feature = "mt")]
    if cctx.appliedParams.nbWorkers > 0 {
        if let Some(mtctx) = cctx.mtctx.as_ref() {
            return crate::compress::zstdmt_compress::ZSTDMT_getFrameProgression(mtctx);
        }
    }
    // Upstream: `cctx->inBuff == NULL` without input buffering.
    let buffered = if cctx.inBuffSize == 0 {
        0
    } else {
        cctx.inBuffPos - cctx.inToCompress
    };
    // Upstream asserts `buffered <= ZSTD_BLOCKSIZE_MAX`, which a stream
    // that failed with `srcSize_wrong` after buffering a full block can
    // exceed by one byte.
    ZSTD_frameProgression {
        ingested: cctx.consumedSrcSize + buffered as u64,
        consumed: cctx.consumedSrcSize,
        produced: cctx.producedCSize,
        flushed: cctx.producedCSize, // simplified; some data might still be left within streaming output buffer
        currentJobID: 0,
        nbActiveWorkers: 0,
    }
}


/// Port of `ZSTD_writeSkippableFrame`. Writes a skippable frame header
/// (magic + userData) followed by `src`. `magicVariant` is the low
/// nibble tag — must fit in 4 bits.
///
/// Returns total bytes written (header + payload) or an error code
/// for dst-too-small / src-too-large / variant-out-of-range.
pub fn ZSTD_writeSkippableFrame(dst: &mut [u8], src: &[u8], magicVariant: u32) -> usize {
    use crate::common::error::{ErrorCode, ERROR};
    use crate::decompress::zstd_decompress::{
        ZSTD_MAGIC_SKIPPABLE_START, ZSTD_SKIPPABLEHEADERSIZE,
    };
    if dst.len() < src.len() + ZSTD_SKIPPABLEHEADERSIZE {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    if src.len() > u32::MAX as usize {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    if magicVariant > 15 {
        return ERROR(ErrorCode::ParameterOutOfBound);
    }
    MEM_writeLE32(&mut dst[..4], ZSTD_MAGIC_SKIPPABLE_START + magicVariant);
    MEM_writeLE32(&mut dst[4..8], src.len() as u32);
    dst[ZSTD_SKIPPABLEHEADERSIZE..ZSTD_SKIPPABLEHEADERSIZE + src.len()].copy_from_slice(src);
    src.len() + ZSTD_SKIPPABLEHEADERSIZE
}

/// Port of `ZSTD_Sequence`. Advanced-API sequence entry used by
/// `ZSTD_generateSequences` / `ZSTD_compressSequences`. A
/// `(0, 0, 0, _)` tuple marks a block boundary.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZSTD_Sequence {
    pub offset: u32,
    pub litLength: u32,
    pub matchLength: u32,
    /// Repcode slot id (0..=3). When non-zero, `offset` represents
    /// the corresponding rep — see upstream `zstd.h` for the exact
    /// litLength-dependent lookup rules.
    pub rep: u32,
}

/// Port of `convertSequences_noRepcodes` scalar fallback
/// (`zstd_compress.c:7674`). Transcodes a `ZSTD_Sequence[]` stream
/// into the lower-level `SeqDef[]` — applying `OFFSET_TO_OFFBASE` and
/// subtracting `MINMATCH` from each match length. Returns a "long
/// length" index sentinel: 0 for none, `n+1` for a match-length
/// overflow at position n, or `n+nbSequences+1` for a litLength
/// overflow. `rep` field on input is ignored (noRepcodes contract).
pub fn convertSequences_noRepcodes(
    dstSeqs: &mut [crate::compress::seq_store::SeqDef],
    inSeqs: &[ZSTD_Sequence],
) -> usize {
    use crate::compress::seq_store::{MINMATCH, OFFSET_TO_OFFBASE};
    let nbSequences = inSeqs.len();
    debug_assert!(dstSeqs.len() >= nbSequences);
    let mut longLen: usize = 0;
    for n in 0..nbSequences {
        dstSeqs[n].offBase = OFFSET_TO_OFFBASE(inSeqs[n].offset);
        dstSeqs[n].litLength = inSeqs[n].litLength as u16;
        dstSeqs[n].mlBase = (inSeqs[n].matchLength - MINMATCH) as u16;
        if inSeqs[n].matchLength > 65535 + MINMATCH {
            debug_assert_eq!(longLen, 0);
            longLen = n + 1;
        }
        if inSeqs[n].litLength > 65535 {
            debug_assert_eq!(longLen, 0);
            longLen = n + nbSequences + 1;
        }
    }
    longLen
}

fn ZSTD_getOrCreateSeqStore(slot: &mut Option<SeqStore_t>) -> Option<&mut SeqStore_t> {
    if slot.is_none() {
        *slot = Some(SeqStore_t::try_with_capacity(
            ZSTD_BLOCKSIZE_MAX / 3,
            ZSTD_BLOCKSIZE_MAX,
        )?);
    }
    slot.as_mut()
}

/// Port of `ZSTD_convertBlockSequences`. Converts one externally
/// supplied block of public `ZSTD_Sequence` records into the internal
/// `SeqStore_t` representation, updating the outgoing rep history in
/// `cctx.next_rep`.
///
/// Preconditions mirror upstream:
///   - `nbSequences >= 1`
///   - the last sequence is an explicit block delimiter
///     (`matchLength == 0 && offset == 0`)
///
/// Returns `0` on success or `ExternalSequencesInvalid` on malformed
/// input / insufficient seqStore capacity.
pub fn ZSTD_convertBlockSequences(
    cctx: &mut ZSTD_CCtx,
    inSeqs: &[ZSTD_Sequence],
    repcodeResolution: bool,
) -> usize {
    use crate::compress::seq_store::{
        Repcodes_t, ZSTD_longLengthType_e, ZSTD_storeSeqOnly, ZSTD_updateRep, MINMATCH,
    };

    const MAX_LENGTH_FIELD: u32 = (1 << 17) - 1;

    let nbSequences = inSeqs.len();
    if nbSequences == 0 {
        return ERROR(ErrorCode::ExternalSequencesInvalid);
    }

    let Some(seqStore) = ZSTD_getOrCreateSeqStore(&mut cctx.seqStore) else {
        return ERROR(ErrorCode::MemoryAllocation);
    };

    if nbSequences >= seqStore.maxNbSeq {
        return ERROR(ErrorCode::ExternalSequencesInvalid);
    }
    seqStore.reset();

    if inSeqs[nbSequences - 1].matchLength != 0 || inSeqs[nbSequences - 1].offset != 0 {
        return ERROR(ErrorCode::ExternalSequencesInvalid);
    }

    let mut updatedRepcodes = Repcodes_t { rep: cctx.prev_rep };

    // Rust: upstream asserts the rest of this (offsets that fit, at most
    // one length beyond the 16-bit fields per block); Rust reports it.
    let mut nbLongLengths = 0usize;
    for seq in &inSeqs[..nbSequences - 1] {
        if seq.matchLength != 0 && seq.offset == 0 {
            return ERROR(ErrorCode::ExternalSequencesInvalid);
        }
        if seq.matchLength < MINMATCH
            || seq.matchLength - MINMATCH > MAX_LENGTH_FIELD
            || seq.litLength > MAX_LENGTH_FIELD
            || !ZSTD_externalOffsetFits(seq.offset)
        {
            return ERROR(ErrorCode::ExternalSequencesInvalid);
        }
        nbLongLengths += (seq.matchLength > 65535 + MINMATCH) as usize;
        nbLongLengths += (seq.litLength > 65535) as usize;
    }
    if nbLongLengths > 1 {
        return ERROR(ErrorCode::ExternalSequencesInvalid);
    }

    if !repcodeResolution {
        seqStore.sequences.resize(
            nbSequences - 1,
            crate::compress::seq_store::SeqDef::default(),
        );
        let longl =
            convertSequences_noRepcodes(&mut seqStore.sequences, &inSeqs[..nbSequences - 1]);
        if longl != 0 {
            debug_assert_eq!(
                seqStore.longLengthType,
                ZSTD_longLengthType_e::ZSTD_llt_none
            );
            if longl < nbSequences {
                seqStore.longLengthType = ZSTD_longLengthType_e::ZSTD_llt_matchLength;
                seqStore.longLengthPos = (longl - 1) as u32;
            } else {
                debug_assert!(longl <= 2 * (nbSequences - 1));
                seqStore.longLengthType = ZSTD_longLengthType_e::ZSTD_llt_literalLength;
                seqStore.longLengthPos = (longl - (nbSequences - 1) - 1) as u32;
            }
        }
    } else {
        for seq in &inSeqs[..nbSequences - 1] {
            let litLength = seq.litLength;
            let matchLength = seq.matchLength;
            let ll0 = (litLength == 0) as u32;
            let offBase = ZSTD_finalizeOffBase(seq.offset, &updatedRepcodes.rep, ll0);
            ZSTD_storeSeqOnly(seqStore, litLength as usize, offBase, matchLength as usize);
            ZSTD_updateRep(&mut updatedRepcodes.rep, offBase, ll0);
        }
    }

    if !repcodeResolution && nbSequences > 1 {
        let rep = &mut updatedRepcodes.rep;
        if nbSequences >= 4 {
            let lastSeqIdx = nbSequences - 2;
            rep[2] = inSeqs[lastSeqIdx - 2].offset;
            rep[1] = inSeqs[lastSeqIdx - 1].offset;
            rep[0] = inSeqs[lastSeqIdx].offset;
        } else if nbSequences == 3 {
            rep[2] = rep[0];
            rep[1] = inSeqs[0].offset;
            rep[0] = inSeqs[1].offset;
        } else {
            debug_assert_eq!(nbSequences, 2);
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = inSeqs[0].offset;
        }
    }

    cctx.next_rep = updatedRepcodes.rep;
    0
}

/// Port of `ZSTD_transferSequences_wBlockDelim` (`zstd_compress.c:6669`).
/// Scans an external `ZSTD_Sequence` array, storing each sequence into the
/// CCtx seqStore until it hits a block delimiter (which also carries the
/// block's last literals). `blockSize` must equal the sum of sequence
/// lengths. Returns `blockSize` on success or a ZSTD error code.
fn ZSTD_transferSequences_wBlockDelim(
    cctx: &mut ZSTD_CCtx,
    seqPos: &mut ZSTD_SequencePosition,
    inSeqs: &[ZSTD_Sequence],
    src: &[u8],
    blockSize: usize,
    externalRepSearch: crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
) -> usize {
    use crate::compress::seq_store::{
        Repcodes_t, ZSTD_storeLastLiterals, ZSTD_storeSeq, ZSTD_updateRep, MINMATCH,
        OFFSET_TO_OFFBASE,
    };
    use crate::compress::zstd_ldm::ZSTD_ParamSwitch_e;

    let mut idx = seqPos.idx as usize;
    let startIdx = idx;
    let mut ip = 0usize;
    let iend = blockSize;
    let mut updatedRepcodes = Repcodes_t { rep: cctx.prev_rep };
    // Upstream's choice, bug for bug: a raw prefix has already been
    // consumed (cleared) by `ZSTD_CCtx_init_compressStream2`, so offsets
    // into it fail validation.
    let dictSize = if let Some(cdict) = cctx.cdict.as_ref() {
        cdict.dictContent.len()
    } else {
        cctx.prefixDict.dict.len()
    };
    let Some(seqStore) = ZSTD_getOrCreateSeqStore(&mut cctx.seqStore) else {
        return ERROR(ErrorCode::MemoryAllocation);
    };

    while idx < inSeqs.len() && (inSeqs[idx].matchLength != 0 || inSeqs[idx].offset != 0) {
        let litLength = inSeqs[idx].litLength as usize;
        let matchLength = inSeqs[idx].matchLength as usize;
        if matchLength != 0 && inSeqs[idx].offset == 0 {
            return ERROR(ErrorCode::ExternalSequencesInvalid);
        }
        // Rust: a zero match length with a non-zero offset is neither a
        // sequence nor a delimiter (upstream asserts `matchLength >=
        // MINMATCH` in `ZSTD_storeSeq`).
        if matchLength < MINMATCH as usize || !ZSTD_externalOffsetFits(inSeqs[idx].offset) {
            return ERROR(ErrorCode::ExternalSequencesInvalid);
        }
        let available = iend.min(src.len()) - ip;
        if litLength > available || matchLength > available - litLength {
            return ERROR(ErrorCode::ExternalSequencesInvalid);
        }
        if cctx.appliedParams.validateSequences != 0 {
            let posInSrc = seqPos.posInSrc + litLength + matchLength;
            let rc = ZSTD_validateSequence(
                inSeqs[idx].offset,
                matchLength as u32,
                cctx.appliedParams.cParams.minMatch,
                posInSrc,
                cctx.appliedParams.cParams.windowLog,
                dictSize,
                ZSTD_hasExtSeqProd(&cctx.appliedParams),
            );
            if ERR_isError(rc) {
                return rc;
            }
        }
        let offBase = if externalRepSearch == ZSTD_ParamSwitch_e::ZSTD_ps_disable {
            OFFSET_TO_OFFBASE(inSeqs[idx].offset)
        } else {
            let ll0 = (litLength == 0) as u32;
            let offBase = ZSTD_finalizeOffBase(inSeqs[idx].offset, &updatedRepcodes.rep, ll0);
            ZSTD_updateRep(&mut updatedRepcodes.rep, offBase, ll0);
            offBase
        };
        if idx - seqPos.idx as usize >= seqStore.maxNbSeq {
            return ERROR(ErrorCode::ExternalSequencesInvalid);
        }
        ZSTD_storeSeq(seqStore, litLength, &src[ip..], offBase, matchLength);
        ip += litLength + matchLength;
        seqPos.posInSrc += litLength + matchLength;
        idx += 1;
    }

    if idx == inSeqs.len() {
        return ERROR(ErrorCode::ExternalSequencesInvalid);
    }

    if externalRepSearch == ZSTD_ParamSwitch_e::ZSTD_ps_disable && idx != startIdx {
        let rep = &mut updatedRepcodes.rep;
        let lastSeqIdx = idx - 1;
        if lastSeqIdx >= startIdx + 2 {
            rep[2] = inSeqs[lastSeqIdx - 2].offset;
            rep[1] = inSeqs[lastSeqIdx - 1].offset;
            rep[0] = inSeqs[lastSeqIdx].offset;
        } else if lastSeqIdx == startIdx + 1 {
            rep[2] = rep[0];
            rep[1] = inSeqs[lastSeqIdx - 1].offset;
            rep[0] = inSeqs[lastSeqIdx].offset;
        } else {
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = inSeqs[lastSeqIdx].offset;
        }
    }

    cctx.next_rep = updatedRepcodes.rep;
    if inSeqs[idx].litLength != 0 {
        let lastLL = inSeqs[idx].litLength as usize;
        if lastLL != iend - ip || lastLL > src.len() - ip {
            return ERROR(ErrorCode::ExternalSequencesInvalid);
        }
        ZSTD_storeLastLiterals(seqStore, &src[ip..ip + lastLL]);
        seqPos.posInSrc += lastLL;
        ip += lastLL;
    }
    if ip != iend {
        return ERROR(ErrorCode::ExternalSequencesInvalid);
    }
    seqPos.idx = (idx as u32).wrapping_add(1);
    blockSize
}

/// Port of `ZSTD_transferSequences_noDelim` (`zstd_compress.c:6769`).
/// No-delimiter mode: scans `blockSize` bytes of `src` worth of sequences,
/// splitting the trailing sequence if needed (with min-match guard) to
/// avoid producing a sub-minMatch tail match. Returns the number of bytes
/// consumed from `src` (≤ `blockSize`), or a ZSTD error code.
fn ZSTD_transferSequences_noDelim(
    cctx: &mut ZSTD_CCtx,
    seqPos: &mut ZSTD_SequencePosition,
    inSeqs: &[ZSTD_Sequence],
    src: &[u8],
    blockSize: usize,
    _externalRepSearch: crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
) -> usize {
    use crate::compress::seq_store::{
        Repcodes_t, ZSTD_storeLastLiterals, ZSTD_storeSeq, ZSTD_updateRep, MINMATCH,
    };

    let mut idx = seqPos.idx as usize;
    let mut startPosInSequence = seqPos.posInSequence;
    let mut endPosInSequence = seqPos.posInSequence + blockSize as u64;
    let mut ip = 0usize;
    let mut iend = blockSize;
    let mut updatedRepcodes = Repcodes_t { rep: cctx.prev_rep };
    // Upstream's choice, bug for bug: a raw prefix has already been
    // consumed (cleared) by `ZSTD_CCtx_init_compressStream2`, so offsets
    // into it fail validation.
    let dictSize = if let Some(cdict) = cctx.cdict.as_ref() {
        cdict.dictContent.len()
    } else {
        cctx.prefixDict.dict.len()
    };
    let Some(seqStore) = ZSTD_getOrCreateSeqStore(&mut cctx.seqStore) else {
        return ERROR(ErrorCode::MemoryAllocation);
    };
    let mut bytesAdjustment = 0u32;
    let mut finalMatchSplit = false;

    while endPosInSequence != 0 && idx < inSeqs.len() && !finalMatchSplit {
        let currSeq = inSeqs[idx];
        let mut litLength = currSeq.litLength;
        let mut matchLength = currSeq.matchLength;
        let sequenceLength = u64::from(litLength) + u64::from(matchLength);
        let rawOffset = currSeq.offset;

        if endPosInSequence >= sequenceLength {
            if startPosInSequence >= u64::from(litLength) {
                startPosInSequence -= u64::from(litLength);
                litLength = 0;
                matchLength = matchLength.wrapping_sub(startPosInSequence as u32);
            } else {
                litLength = litLength.wrapping_sub(startPosInSequence as u32);
            }
            endPosInSequence -= sequenceLength;
            startPosInSequence = 0;
        } else if endPosInSequence > u64::from(litLength) {
            litLength = if startPosInSequence >= u64::from(litLength) {
                0
            } else {
                litLength.wrapping_sub(startPosInSequence as u32)
            };
            let mut firstHalfMatchLength =
                ((endPosInSequence - startPosInSequence) as u32).wrapping_sub(litLength);
            if matchLength as usize > blockSize
                && firstHalfMatchLength >= cctx.appliedParams.cParams.minMatch
            {
                let secondHalfMatchLength = (sequenceLength - endPosInSequence) as u32;
                if secondHalfMatchLength < cctx.appliedParams.cParams.minMatch {
                    let adjust = cctx
                        .appliedParams
                        .cParams
                        .minMatch
                        .wrapping_sub(secondHalfMatchLength);
                    endPosInSequence = endPosInSequence.wrapping_sub(u64::from(adjust));
                    bytesAdjustment = adjust;
                    firstHalfMatchLength = firstHalfMatchLength.wrapping_sub(adjust);
                }
                matchLength = firstHalfMatchLength;
                finalMatchSplit = true;
            } else {
                bytesAdjustment = endPosInSequence.wrapping_sub(u64::from(currSeq.litLength)) as u32;
                endPosInSequence = u64::from(currSeq.litLength);
                break;
            }
        } else {
            break;
        }
        // The sequence now fits in this block, so its lengths can be added in u32.
        debug_assert!(u64::from(litLength) + u64::from(matchLength) <= blockSize as u64);

        if matchLength != 0 && rawOffset == 0 {
            return ERROR(ErrorCode::ExternalSequencesInvalid);
        }
        if !ZSTD_externalOffsetFits(rawOffset) {
            return ERROR(ErrorCode::ExternalSequencesInvalid);
        }
        if matchLength == 0 {
            return ERROR(ErrorCode::ExternalSequencesInvalid);
        }
        if matchLength < MINMATCH {
            return ERROR(ErrorCode::ExternalSequencesInvalid);
        }
        let litLengthU = litLength as usize;
        let matchLengthU = matchLength as usize;
        if u64::from(litLength) + u64::from(matchLength) > (src.len().min(blockSize) - ip) as u64 {
            return ERROR(ErrorCode::ExternalSequencesInvalid);
        }
        if cctx.appliedParams.validateSequences != 0 {
            let posInSrc = seqPos.posInSrc + litLengthU + matchLengthU;
            let rc = ZSTD_validateSequence(
                rawOffset,
                matchLength,
                cctx.appliedParams.cParams.minMatch,
                posInSrc,
                cctx.appliedParams.cParams.windowLog,
                dictSize,
                ZSTD_hasExtSeqProd(&cctx.appliedParams),
            );
            if ERR_isError(rc) {
                return rc;
            }
        }
        // Check if this offset can be represented with a repcode
        let ll0 = (litLength == 0) as u32;
        let offBase = ZSTD_finalizeOffBase(rawOffset, &updatedRepcodes.rep, ll0);
        ZSTD_updateRep(&mut updatedRepcodes.rep, offBase, ll0);
        if idx - seqPos.idx as usize >= seqStore.maxNbSeq {
            return ERROR(ErrorCode::ExternalSequencesInvalid);
        }
        ZSTD_storeSeq(seqStore, litLengthU, &src[ip..], offBase, matchLengthU);
        ip += litLengthU + matchLengthU;
        seqPos.posInSrc += litLengthU + matchLengthU;
        if !finalMatchSplit {
            idx += 1;
        }
    }

    seqPos.idx = idx as u32;
    seqPos.posInSequence = endPosInSequence;
    cctx.next_rep = updatedRepcodes.rep;

    // Rust: an adjustment past the start of the block (the rest of a match
    // shorter than minMatch, after an earlier split) is an invalid sequence
    // set; upstream's end pointer wraps and it copies ~4 GiB of literals.
    let Some(adjustedEnd) = iend.checked_sub(bytesAdjustment as usize) else {
        return ERROR(ErrorCode::ExternalSequencesInvalid);
    };
    iend = adjustedEnd;
    if ip > iend || iend > src.len() {
        return ERROR(ErrorCode::ExternalSequencesInvalid);
    }
    if ip != iend {
        ZSTD_storeLastLiterals(seqStore, &src[ip..iend]);
        seqPos.posInSrc += iend - ip;
    }
    iend
}

/// Port of `ZSTD_selectSequenceCopier` (`zstd_compress.c:6905`). Picks the
/// `wBlockDelim` vs `noDelim` sequence-transfer function based on the
/// caller-selected `ZSTD_SequenceFormat_e`.
fn ZSTD_selectSequenceCopier(
    mode: ZSTD_SequenceFormat_e,
) -> fn(
    &mut ZSTD_CCtx,
    &mut ZSTD_SequencePosition,
    &[ZSTD_Sequence],
    &[u8],
    usize,
    crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
) -> usize {
    match mode {
        ZSTD_SequenceFormat_e::ZSTD_sf_explicitBlockDelimiters => {
            ZSTD_transferSequences_wBlockDelim
        }
        ZSTD_SequenceFormat_e::ZSTD_sf_noBlockDelimiters => ZSTD_transferSequences_noDelim,
    }
}

/// Port of `ZSTD_compressSequences_internal` (`zstd_compress.c:6968`).
/// Compresses every caller-supplied sequence block-by-block, emitting raw /
/// RLE / compressed block bodies and their headers into `dst`. Returns the
/// cumulative compressed size or a ZSTD error code.
fn ZSTD_compressSequences_internal(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    inSeqs: &[ZSTD_Sequence],
    src: &[u8],
) -> usize {
    let mut cSize = 0usize;
    let mut remaining = src.len();
    let mut seqPos = ZSTD_SequencePosition::default();
    let mut ip = 0usize;
    let mut op = 0usize;
    let sequenceCopier = ZSTD_selectSequenceCopier(cctx.appliedParams.blockDelimiters);

    if remaining == 0 {
        if dst.len() < core::mem::size_of::<u32>() {
            return ERROR(ErrorCode::DstSizeTooSmall);
        }
        MEM_writeLE32(&mut dst[op..], 1);
        op += ZSTD_blockHeaderSize;
        cSize += ZSTD_blockHeaderSize;
    }

    while remaining != 0 {
        let targetBlockSize = determine_blockSize(
            cctx.appliedParams.blockDelimiters,
            cctx.blockSizeMax,
            remaining,
            inSeqs,
            seqPos,
        );
        if ERR_isError(targetBlockSize) {
            return targetBlockSize;
        }
        let lastBlock = (targetBlockSize == remaining) as u32;
        let Some(seqStore) = ZSTD_getOrCreateSeqStore(&mut cctx.seqStore) else {
            return ERROR(ErrorCode::MemoryAllocation);
        };
        seqStore.reset();
        let blockSize = sequenceCopier(
            cctx,
            &mut seqPos,
            inSeqs,
            &src[ip..ip + targetBlockSize],
            targetBlockSize,
            cctx.appliedParams.searchForExternalRepcodes,
        );
        if ERR_isError(blockSize) {
            return blockSize;
        }

        if blockSize < MIN_CBLOCK_SIZE + ZSTD_blockHeaderSize + 2 {
            let cBlockSize =
                ZSTD_noCompressBlock(&mut dst[op..], &src[ip..ip + blockSize], lastBlock);
            if ERR_isError(cBlockSize) {
                return cBlockSize;
            }
            cSize += cBlockSize;
            op += cBlockSize;
            ip += blockSize;
            remaining -= blockSize;
            continue;
        }

        if dst.len() - op < ZSTD_blockHeaderSize {
            return ERROR(ErrorCode::DstSizeTooSmall);
        }
        let bmi2 = ZSTD_CCtx_get_bmi2(cctx);
        let compressedSeqsSize = {
            let seqStore = cctx.seqStore.as_mut().unwrap();
            let disableLiteralCompression = ZSTD_literalsCompressionIsDisabled(
                cctx.appliedParams.literalCompressionMode,
                cctx.appliedParams.cParams.strategy,
                cctx.appliedParams.cParams.targetLength,
            ) as i32;
            ZSTD_entropyCompressSeqStore_wksp(
                &mut dst[op + ZSTD_blockHeaderSize..],
                seqStore,
                &cctx.prevEntropy,
                &mut cctx.nextEntropy,
                cctx.appliedParams.cParams.strategy,
                disableLiteralCompression,
                blockSize,
                bmi2,
                &mut cctx.entropyScratch,
            )
        };
        if ERR_isError(compressedSeqsSize) {
            return compressedSeqsSize;
        }

        let compressedSeqsSize = if cctx.isFirstBlock == 0
            && ZSTD_maybeRLE(cctx.seqStore.as_ref().unwrap())
            && ZSTD_isRLE(&src[ip..ip + blockSize]) != 0
        {
            1
        } else {
            compressedSeqsSize
        };

        let cBlockSize = if compressedSeqsSize == 0 {
            ZSTD_noCompressBlock(&mut dst[op..], &src[ip..ip + blockSize], lastBlock)
        } else if compressedSeqsSize == 1 {
            ZSTD_rleCompressBlock(&mut dst[op..], src[ip], blockSize, lastBlock)
        } else {
            ZSTD_blockState_confirmRepcodesAndEntropyTables(cctx);
            if cctx.prevEntropy.fse.offcode_repeatMode == FSE_repeat::FSE_repeat_valid {
                cctx.prevEntropy.fse.offcode_repeatMode = FSE_repeat::FSE_repeat_check;
            }
            let cBlockHeader = lastBlock
                .wrapping_add(
                    (crate::decompress::zstd_decompress_block::blockType_e::bt_compressed as u32)
                        << 1,
                )
                .wrapping_add((compressedSeqsSize as u32) << 3);
            MEM_writeLE24(&mut dst[op..], cBlockHeader);
            ZSTD_blockHeaderSize + compressedSeqsSize
        };
        if ERR_isError(cBlockSize) {
            return cBlockSize;
        }
        cSize += cBlockSize;

        // Upstream stops after a block flagged last even when the sequence
        // copier consumed less than `remaining` (no-delimiter mode with a
        // sequence that runs past the end of `src`).
        if lastBlock != 0 {
            break;
        }
        op += cBlockSize;
        ip += blockSize;
        remaining -= blockSize;
        cctx.isFirstBlock = 0;
    }

    cSize
}

/// Port of `ZSTD_compressSequences`. Compresses a caller-provided
/// sequence stream into a frame in `dst`.
pub fn ZSTD_compressSequences(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    sequences: &[ZSTD_Sequence],
    src: &[u8],
) -> usize {
    use crate::common::xxhash::{XXH64_digest, XXH64_update};

    let mut op = 0usize;
    let mut cSize = 0usize;
    let rc = ZSTD_CCtx_init_compressStream2(cctx, ZSTD_EndDirective::ZSTD_e_end, src.len());
    if ERR_isError(rc) {
        return rc;
    }
    // Rust: inputs above the multi-threading threshold make
    // `ZSTD_CCtx_init_compressStream2` set up the MT context, which the
    // sequence compressor below does not use; upstream then compresses
    // with single-threaded state that was never reset and emits a corrupt
    // frame.
    #[cfg(feature = "mt")]
    if cctx.appliedParams.nbWorkers > 0 {
        ZSTD_CCtx_reset(cctx, ZSTD_ResetDirective::ZSTD_reset_session_only);
        return ERROR(ErrorCode::ParameterUnsupported);
    }

    let frameHeaderSize = ZSTD_writeFrameHeader_advanced(
        &mut dst[op..],
        &cctx.appliedParams.fParams,
        cctx.appliedParams.cParams.windowLog,
        src.len() as u64,
        cctx.dictID,
        cctx.appliedParams.format,
    );
    if ERR_isError(frameHeaderSize) {
        return frameHeaderSize;
    }
    op += frameHeaderSize;
    cSize += frameHeaderSize;

    if cctx.appliedParams.fParams.checksumFlag != 0 && !src.is_empty() {
        XXH64_update(&mut cctx.xxhState, src);
    }

    let cBlocksSize = ZSTD_compressSequences_internal(cctx, &mut dst[op..], sequences, src);
    if ERR_isError(cBlocksSize) {
        return cBlocksSize;
    }
    op += cBlocksSize;
    cSize += cBlocksSize;

    if cctx.appliedParams.fParams.checksumFlag != 0 {
        if dst.len() - op < 4 {
            return ERROR(ErrorCode::DstSizeTooSmall);
        }
        MEM_writeLE32(&mut dst[op..], XXH64_digest(&cctx.xxhState) as u32);
        cSize += 4;
    }
    cSize
}

/// Port of `ZSTD_mergeBlockDelimiters`. Filters block-boundary
/// sentinels (offset=0, matchLength=0) out of a sequence array,
/// rolling their `litLength` onto the next real sequence. Returns
/// the new trimmed length.
pub fn ZSTD_mergeBlockDelimiters(sequences: &mut [ZSTD_Sequence]) -> usize {
    let seqsSize = sequences.len();
    let mut out = 0usize;
    for input in 0..seqsSize {
        if sequences[input].offset == 0 && sequences[input].matchLength == 0 {
            if input != seqsSize - 1 {
                let carry = sequences[input].litLength;
                // U32 wraps as upstream's does.
                sequences[input + 1].litLength =
                    sequences[input + 1].litLength.wrapping_add(carry);
            }
        } else {
            sequences[out] = sequences[input];
            out += 1;
        }
    }
    out
}

/// Port of `ZSTD_generateSequences` (`zstd_compress.c:3550`).
///
/// Rust: the collector writes into a context-owned buffer that is copied to
/// `outSeqs` at the end, and collection is switched off again afterwards
/// (upstream leaves the context collecting into the caller's array).
pub fn ZSTD_generateSequences(
    zc: &mut ZSTD_CCtx,
    outSeqs: &mut [ZSTD_Sequence],
    src: &[u8],
) -> usize {
    let dstCapacity = ZSTD_compressBound(src.len());
    {
        let mut targetCBlockSize = 0i32;
        let rc = ZSTD_CCtx_getParameter(
            zc,
            ZSTD_cParameter::ZSTD_c_targetCBlockSize,
            &mut targetCBlockSize,
        );
        if ERR_isError(rc) {
            return rc;
        }
        if targetCBlockSize != 0 {
            return ERROR(ErrorCode::ParameterUnsupported);
        }
    }
    {
        let mut nbWorkers = 0i32;
        let rc = ZSTD_CCtx_getParameter(zc, ZSTD_cParameter::ZSTD_c_nbWorkers, &mut nbWorkers);
        if ERR_isError(rc) {
            return rc;
        }
        if nbWorkers != 0 {
            return ERROR(ErrorCode::ParameterUnsupported);
        }
    }

    let max_sequences = outSeqs.len().min(ZSTD_sequenceBound(src.len()));
    let mut dst = Vec::new();
    let mut collected = Vec::new();
    if dst.try_reserve_exact(dstCapacity).is_err()
        || collected.try_reserve_exact(max_sequences).is_err()
    {
        return ERROR(ErrorCode::MemoryAllocation);
    }
    dst.resize(dstCapacity, 0);
    collected.resize(max_sequences, ZSTD_Sequence::default());
    zc.seqCollector = SeqCollector {
        collectSequences: 1,
        seqIndex: 0,
        maxSequences: max_sequences,
    };
    zc.seqCollectorOut = collected;

    let ret = ZSTD_compress2(zc, &mut dst, src);
    let seqIndex = zc.seqCollector.seqIndex;
    outSeqs[..seqIndex].copy_from_slice(&zc.seqCollectorOut[..seqIndex]);
    zc.seqCollector = SeqCollector::default();
    zc.seqCollectorOut = Vec::new();
    if ERR_isError(ret) {
        return ret;
    }
    debug_assert!(seqIndex <= ZSTD_sequenceBound(src.len()));
    seqIndex
}

/// Rust: `ZSTD_copyBlockSequences(&zc->seqCollector, ZSTD_getSeqStore(zc),
/// zc->blockState.prevCBlock->rep)` on the context's collector.
fn ZSTD_copyBlockSequences_cctx(zc: &mut ZSTD_CCtx) -> usize {
    let Some(seqStore) = zc.seqStore.as_ref() else {
        return ERROR(ErrorCode::Generic);
    };
    ZSTD_copyBlockSequences(
        &mut zc.seqCollector,
        &mut zc.seqCollectorOut,
        seqStore,
        &zc.prev_rep,
    )
}


/// Port of `ZSTD_overrideCParams`. For each non-zero field in
/// `overrides`, write it into `cParams`. Used to apply caller-
/// supplied cParam overrides on top of level-derived defaults.
pub fn ZSTD_overrideCParams(
    cParams: &mut crate::compress::match_state::ZSTD_compressionParameters,
    overrides: &crate::compress::match_state::ZSTD_compressionParameters,
) {
    if overrides.windowLog != 0 {
        cParams.windowLog = overrides.windowLog;
    }
    if overrides.hashLog != 0 {
        cParams.hashLog = overrides.hashLog;
    }
    if overrides.chainLog != 0 {
        cParams.chainLog = overrides.chainLog;
    }
    if overrides.searchLog != 0 {
        cParams.searchLog = overrides.searchLog;
    }
    if overrides.minMatch != 0 {
        cParams.minMatch = overrides.minMatch;
    }
    if overrides.targetLength != 0 {
        cParams.targetLength = overrides.targetLength;
    }
    if overrides.strategy != 0 {
        cParams.strategy = overrides.strategy;
    }
}

/// Port of `ZSTD_assertEqualCParams`. Debug-only sanity check — panics
/// in debug builds if every cParams field doesn't match.
#[inline]
pub fn ZSTD_assertEqualCParams(
    a: crate::compress::match_state::ZSTD_compressionParameters,
    b: crate::compress::match_state::ZSTD_compressionParameters,
) {
    debug_assert_eq!(a.windowLog, b.windowLog);
    debug_assert_eq!(a.chainLog, b.chainLog);
    debug_assert_eq!(a.hashLog, b.hashLog);
    debug_assert_eq!(a.searchLog, b.searchLog);
    debug_assert_eq!(a.minMatch, b.minMatch);
    debug_assert_eq!(a.targetLength, b.targetLength);
    debug_assert_eq!(a.strategy, b.strategy);
}

/// Port of `ZSTD_fastSequenceLengthSum`. Sums `litLength +
/// matchLength` over a `ZSTD_Sequence` array — used by upstream to
/// compute total input bytes the sequence stream describes.
/// Upstream's simd-friendly no-early-exit variant; we mirror the
/// shape for code-complexity-comparator.
///
/// Rust: the sums saturate (upstream's `size_t` sums can wrap on 32-bit
/// targets, which would let an oversized sequence set pass the
/// `seqLenSum > srcSize` check).
pub fn ZSTD_fastSequenceLengthSum(seqs: &[ZSTD_Sequence]) -> usize {
    let mut lit = 0usize;
    let mut ml = 0usize;
    for s in seqs {
        lit = lit.saturating_add(s.litLength as usize);
        ml = ml.saturating_add(s.matchLength as usize);
    }
    lit.saturating_add(ml)
}

/// Port of `ZSTD_safecopyLiterals` (`zstd_compress_internal.h:706`).
/// Copies `src[..iend]` into `dst` without assuming the caller can
/// read past `ilimit_w`, mirroring upstream's "wildcopy until the safe
/// boundary, then byte-copy the tail" contract.
pub fn ZSTD_safecopyLiterals(dst: &mut [u8], src: &[u8], iend: usize, ilimit_w: usize) -> usize {
    debug_assert!(iend > ilimit_w);
    let mut copied = 0usize;
    if copied <= ilimit_w {
        let n = ilimit_w - copied;
        zstd_safecopy_copy16(dst, copied, src, copied);
        if 16 < n {
            let mut wild_op = copied + 16;
            let mut wild_ip = copied + 16;
            let wild_oend = copied + n;
            while wild_op < wild_oend {
                zstd_safecopy_copy16(dst, wild_op, src, wild_ip);
                wild_op += 16;
                wild_ip += 16;
                zstd_safecopy_copy16(dst, wild_op, src, wild_ip);
                wild_op += 16;
                wild_ip += 16;
            }
        }
        copied += n;
    }
    while copied < iend {
        dst[copied] = src[copied];
        copied += 1;
    }
    copied
}

#[inline]
fn zstd_safecopy_copy16(dst: &mut [u8], op: usize, src: &[u8], ip: usize) {
    let a = MEM_read64(&src[ip..ip + 8]);
    let b = MEM_read64(&src[ip + 8..ip + 16]);
    MEM_write64(&mut dst[op..op + 8], a);
    MEM_write64(&mut dst[op + 8..op + 16], b);
}

/// Port of `ZSTD_validateSequence`. Checks that a sequence's raw offset
/// (as given in `ZSTD_Sequence`, before conversion to offBase) is
/// non-zero and within the effective window + dict bound, and that its
/// match length clears the configured `minMatch` floor.
///
/// Returns `0` on success or an `externalSequences_invalid` error.
pub fn ZSTD_validateSequence(
    rawOffset: u32,
    matchLength: u32,
    minMatch: u32,
    posInSrc: usize,
    windowLog: u32,
    dictSize: usize,
    useSequenceProducer: bool,
) -> usize {
    let windowSize: usize = 1usize << windowLog;
    // Once we've decoded more than `windowSize` bytes, we can't
    // reference anything further back than that. Before that, dict
    // bytes are also reachable.
    let maxValidOffset =
        u32::MAX as usize - crate::decompress::zstd_decompress_block::ZSTD_REP_NUM;
    let offsetBound = if posInSrc > windowSize {
        windowSize
    } else {
        posInSrc.saturating_add(dictSize).min(maxValidOffset)
    };
    let matchLenLowerBound = if minMatch == 3 || useSequenceProducer {
        3
    } else {
        4
    };
    if rawOffset == 0 || rawOffset as usize > offsetBound {
        return ERROR(ErrorCode::ExternalSequencesInvalid);
    }
    if matchLength < matchLenLowerBound {
        return ERROR(ErrorCode::ExternalSequencesInvalid);
    }
    0
}

/// Rust-only: whether an external sequence's raw offset can be encoded.
/// `OFFSET_TO_OFFBASE` adds `ZSTD_REP_NUM`, so larger offsets wrap into
/// the repcode range (upstream then indexes `rep` out of bounds).
#[inline]
fn ZSTD_externalOffsetFits(offset: u32) -> bool {
    offset <= u32::MAX - crate::decompress::zstd_decompress_block::ZSTD_REP_NUM as u32
}

/// Port of `ZSTD_finalizeOffBase`. Given a raw offset value, the
/// current repcode history, and the litLength-zero flag, returns the
/// offBase sumtype code to store — collapsing to `REPCODE1/2/3` when
/// the offset matches the corresponding `rep[]` slot.
pub fn ZSTD_finalizeOffBase(
    rawOffset: u32,
    rep: &[u32; crate::decompress::zstd_decompress_block::ZSTD_REP_NUM],
    ll0: u32,
) -> u32 {
    use crate::compress::seq_store::{OFFSET_TO_OFFBASE, REPCODE_TO_OFFBASE};
    if ll0 == 0 && rawOffset == rep[0] {
        return REPCODE_TO_OFFBASE(1);
    }
    if rawOffset == rep[1] {
        return REPCODE_TO_OFFBASE(2 - ll0);
    }
    if rawOffset == rep[2] {
        return REPCODE_TO_OFFBASE(3 - ll0);
    }
    if ll0 != 0 && rawOffset == rep[0].saturating_sub(1) && rawOffset != 0 {
        return REPCODE_TO_OFFBASE(3);
    }
    OFFSET_TO_OFFBASE(rawOffset)
}

/// Port of `ZSTD_sequenceBound`. Upper bound on the number of
/// `ZSTD_Sequence` entries an `srcSize`-byte input can emit —
/// `(srcSize / MINMATCH_MIN) + 1 + (srcSize / BLOCKSIZE_MAX_MIN) + 1`.
#[inline]
pub fn ZSTD_sequenceBound(srcSize: usize) -> usize {
    const ZSTD_MINMATCH_MIN: usize = 3;
    const ZSTD_BLOCKSIZE_MAX_MIN: usize = 1 << 10;
    let maxNbSeq = (srcSize / ZSTD_MINMATCH_MIN) + 1;
    let maxNbDelims = (srcSize / ZSTD_BLOCKSIZE_MAX_MIN) + 1;
    maxNbSeq + maxNbDelims
}

/// Returns the bytes ready to flush from the oldest multithreaded job.
/// Single-threaded compression always returns zero here. To finish a
/// frame, call `ZSTD_endStream` with output space until it returns zero,
/// checking for errors after each call.
#[inline]
pub fn ZSTD_toFlushNow(cctx: &ZSTD_CCtx) -> usize {
    #[cfg(feature = "mt")]
    if cctx.appliedParams.nbWorkers > 0 {
        if let Some(mtctx) = cctx.mtctx.as_ref() {
            return crate::compress::zstdmt_compress::ZSTDMT_toFlushNow(mtctx);
        }
    }
    let _ = cctx;
    0 // over-simplification; could also check if context is currently running in optimal mode
}

/// Compression settings, including long-distance matching and worker
/// parameters. Use `ZSTD_createCCtxParams` or `ZSTD_CCtxParams_init`
/// to apply the library defaults, including the content size flag.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZSTD_CCtx_params {
    pub(crate) compressionLevel: i32,
    pub(crate) cParams: crate::compress::match_state::ZSTD_compressionParameters,
    pub(crate) fParams: ZSTD_FrameParameters,
    /// Upstream `params.format`. Matches `ZSTD_CCtx.format`. Only
    /// `CCtxParams_setParameter` / `_getParameter` consult this slot;
    /// the compressor path reads from `cctx.format`.
    pub(crate) format: crate::decompress::zstd_decompress::ZSTD_format_e,
    /// `ZSTD_c_useRowMatchFinder` — picks the row-hash matcher family.
    pub(crate) useRowMatchFinder: crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
    /// `ZSTD_c_useBlockSplitter` — controls the post-compress
    /// block-splitter pass.
    pub(crate) postBlockSplitter: crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
    /// Upstream `preBlockSplitter_level`. Controls the cheaper
    /// content-shift splitter that runs before sequence production.
    /// 0 = auto, 1 = disable, 2..=6 = increasing CPU budget.
    pub(crate) preBlockSplitter_level: i32,
    /// `ZSTD_c_enableLongDistanceMatching` — turns on the LDM
    /// long-distance matcher.
    pub(crate) ldmEnable: crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
    /// `ZSTD_c_validateSequences` — 1 to validate caller-supplied
    /// sequences; 0 to trust them.
    pub(crate) validateSequences: i32,
    /// `ZSTD_c_maxBlockSize` — upper bound on block size in bytes;
    /// 0 means "default to `ZSTD_BLOCKSIZE_MAX`".
    pub(crate) maxBlockSize: usize,
    /// `ZSTD_c_searchForExternalRepcodes` — auto / enable / disable.
    pub(crate) searchForExternalRepcodes: crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
    /// `ZSTD_c_targetCBlockSize` — when nonzero, aim for this compressed
    /// block size (in bytes). Enables the superblock compressor path.
    pub(crate) targetCBlockSize: usize,
    /// `ZSTD_c_attachDictPref` — controls attach-vs-copy behavior for
    /// CDicts. Default is `ZSTD_dictDefaultAttach` (auto).
    pub(crate) attachDictPref: ZSTD_dictAttachPref_e,
    /// `ZSTD_c_forceMaxWindow` — when set, the compressor forces its
    /// window size to the frame's windowLog rather than shrinking to
    /// the actual content size.
    pub(crate) forceWindow: i32,
    /// `ZSTD_c_srcSizeHint` — advisory source size passed to
    /// `ZSTD_getCParams_internal` when the exact pledged size is
    /// unknown.
    pub(crate) srcSizeHint: i32,
    /// `ZSTD_c_stableInBuffer` — whether the caller guarantees the
    /// input buffer pointer/consumed prefix remains stable across
    /// streaming calls.
    pub(crate) inBufferMode: ZSTD_bufferMode_e,
    /// `ZSTD_c_stableOutBuffer` — whether the caller guarantees the
    /// remaining output capacity never grows across streaming calls.
    pub(crate) outBufferMode: ZSTD_bufferMode_e,
    /// `ZSTD_c_blockDelimiters` — picks between implicit and explicit
    /// block delimiters in caller-supplied sequence mode.
    pub(crate) blockDelimiters: ZSTD_SequenceFormat_e,
    /// `ZSTD_c_literalCompressionMode` — auto / force-on / force-off
    /// for HUF literal compression. Upstream deprecated; kept for
    /// API parity.
    pub(crate) literalCompressionMode: crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
    /// Requested number of compression workers with the `mt` feature.
    pub(crate) nbWorkers: i32,
    /// `ZSTD_c_enableDedicatedDictSearch` — opt-in to DDSS hash
    /// inflation when building a CDict.
    pub(crate) enableDedicatedDictSearch: i32,
    /// `ZSTD_c_deterministicRefPrefix` — forces the `refPrefix` path
    /// to use the same window-setup rules regardless of frame state.
    pub(crate) deterministicRefPrefix: i32,
    /// `ZSTD_c_prefetchCDictTables` — auto / enable / disable prefetch
    /// policy for attached CDict tables.
    pub(crate) prefetchCDictTables: crate::compress::zstd_ldm::ZSTD_ParamSwitch_e,
    /// Upstream `overlapLog` for MT job overlap sizing.
    pub(crate) overlapLog: i32,
    /// Upstream `jobSize` for MT section sizing.
    pub(crate) jobSize: usize,
    /// Upstream `rsyncable` toggle for synchronization-point splitting.
    pub(crate) rsyncable: i32,
    /// Upstream embedded LDM parameter bundle used by MT.
    pub(crate) ldmParams: crate::compress::zstd_ldm::ldmParams_t,
    /// Upstream external sequence producer opaque state pointer.
    pub(crate) extSeqProdState: usize,
    /// Upstream external sequence producer callback.
    pub(crate) extSeqProdFunc: Option<ZSTD_sequenceProducer_F>,
    /// Upstream `enableMatchFinderFallback` / `ZSTD_c_enableSeqProducerFallback`.
    /// When nonzero, an external sequence producer error falls back to the
    /// internal matchfinder on a block-by-block basis.
    pub(crate) enableMatchFinderFallback: i32,
    /// Upstream custom allocator bundle.
    pub(crate) customMem: ZSTD_customMem,
}

/// Port of `ZSTD_createCCtxParams`. Allocates + initializes with the
/// default level. Returns `None` only on allocation failure.
pub fn ZSTD_createCCtxParams() -> Option<Box<ZSTD_CCtx_params>> {
    let mut p = ZSTD_customAllocBox(ZSTD_CCtx_params::default(), ZSTD_customMem::default())?;
    ZSTD_CCtxParams_init(&mut p, ZSTD_CLEVEL_DEFAULT);
    Some(p)
}

/// Port of `ZSTD_createCCtxParams_advanced`.
pub fn ZSTD_createCCtxParams_advanced(customMem: ZSTD_customMem) -> Option<Box<ZSTD_CCtx_params>> {
    if !ZSTD_customMem_validate(customMem) {
        return None;
    }
    let mut p = ZSTD_customAllocBox(ZSTD_CCtx_params::default(), customMem)?;
    ZSTD_CCtxParams_init(&mut p, ZSTD_CLEVEL_DEFAULT);
    p.customMem = customMem;
    Some(p)
}

/// Port of `ZSTD_freeCCtxParams`. Drops the Box.
#[inline]
pub fn ZSTD_freeCCtxParams(_params: Option<Box<ZSTD_CCtx_params>>) -> usize {
    if let Some(params) = _params {
        let customMem = params.customMem;
        ZSTD_customFreeBox(params, customMem);
    }
    0
}

/// Port of `ZSTD_CCtxParams_reset`. Reinitialize to default level.
#[inline]
pub fn ZSTD_CCtxParams_reset(params: &mut ZSTD_CCtx_params) -> usize {
    ZSTD_CCtxParams_init(params, ZSTD_CLEVEL_DEFAULT)
}

/// Port of `ZSTD_CCtxParams_init`. Zeros the struct, sets the level,
/// and turns on `contentSizeFlag` (upstream default).
pub fn ZSTD_CCtxParams_init(params: &mut ZSTD_CCtx_params, compressionLevel: i32) -> usize {
    let customMem = params.customMem;
    *params = ZSTD_CCtx_params::default();
    params.customMem = customMem;
    params.compressionLevel = compressionLevel;
    params.fParams.contentSizeFlag = 1;
    0
}

/// Port of upstream's `repStartValue` (`zstd_internal.h:65`). The
/// canonical initial repcode history at frame start — also the value
/// that `ZSTD_reset_compressedBlockState` restores.
pub const ZSTD_REP_START_VALUE: [u32; 3] = [1, 4, 8];

/// Rust-only helper: decodes the `pledgedSrcSizePlusOne` slot into the
/// effective pledged source size, mapping `0` to `ZSTD_CONTENTSIZE_UNKNOWN`.
#[inline]
fn ZSTD_getPledgedSrcSize(cctx: &ZSTD_CCtx) -> u64 {
    if cctx.pledgedSrcSizePlusOne == 0 {
        crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN
    } else {
        cctx.pledgedSrcSizePlusOne - 1
    }
}

/// Port of `ZSTD_reset_compressedBlockState` (`zstd_compress.c:1942`).
/// Restores the upstream-default repcode history and marks every
/// entropy table's repeatMode as `none` so the next block must
/// re-emit fresh tables rather than reusing stale ones.
///
/// Our CCtx carries `prev_rep` + `prevEntropy` directly (no shadowed
/// `next` fields to rotate), so this helper operates on those.
/// Caller should also reset `next_rep` + `nextEntropy` if they're
/// about to start a fresh frame.
pub fn ZSTD_reset_compressedBlockState(rep: &mut [u32; 3], entropy: &mut ZSTD_entropyCTables_t) {
    *rep = ZSTD_REP_START_VALUE;
    entropy.huf.repeatMode = crate::compress::zstd_compress_literals::HUF_repeat::HUF_repeat_none;
    entropy.fse.offcode_repeatMode =
        crate::compress::zstd_compress_sequences::FSE_repeat::FSE_repeat_none;
    entropy.fse.matchlength_repeatMode =
        crate::compress::zstd_compress_sequences::FSE_repeat::FSE_repeat_none;
    entropy.fse.litlength_repeatMode =
        crate::compress::zstd_compress_sequences::FSE_repeat::FSE_repeat_none;
}

/// Port of `writeBlockHeader` (`zstd_compress.c:3638`). Writes the
/// 3-byte little-endian block header. `cSize == 1` signals an RLE
/// block (`blockSize` carries the uncompressed length); otherwise
/// signals a compressed block (`cSize` carries the compressed length).
/// `lastBlock` is a bool encoded as 0/1 in the LSB.
#[inline]
pub fn writeBlockHeader(op: &mut [u8], cSize: usize, blockSize: usize, lastBlock: u32) {
    use crate::common::mem::MEM_writeLE24;
    use crate::decompress::zstd_decompress_block::blockType_e;
    let cBlockHeader: u32 = if cSize == 1 {
        lastBlock
            .wrapping_add((blockType_e::bt_rle as u32) << 1)
            .wrapping_add((blockSize as u32) << 3)
    } else {
        lastBlock
            .wrapping_add((blockType_e::bt_compressed as u32) << 1)
            .wrapping_add((cSize as u32) << 3)
    };
    MEM_writeLE24(op, cBlockHeader);
}

/// Port of `ZSTD_blockState_confirmRepcodesAndEntropyTables`
/// (`zstd_compress.c:3630`). After a block is accepted upstream
/// swaps the `prev`/`next` pointers so the newly-emitted entropy
/// tables and repcodes become the baseline for the next block. Our
/// CCtx owns `prev_*` + `next_*` directly (not as pointers), so we
/// swap the contents with `std::mem::swap`.
pub fn ZSTD_blockState_confirmRepcodesAndEntropyTables(cctx: &mut ZSTD_CCtx) {
    core::mem::swap(&mut cctx.prev_rep, &mut cctx.next_rep);
    core::mem::swap(&mut cctx.prevEntropy, &mut cctx.nextEntropy);
}


/// Port of `ZSTD_getCParamsFromCCtxParams` (`zstd_compress.c:1653`).
/// Derives the effective `ZSTD_compressionParameters` from a params
/// struct + srcSizeHint + dictSize + mode. Flow:
///   1. If srcSizeHint is UNKNOWN and `params.srcSizeHint > 0`, use
///      that stored hint (v0.1 doesn't carry `srcSizeHint` on our
///      params struct, so this branch is inert).
///   2. Pick baseline cParams via `ZSTD_getCParams`.
///   3. Upstream widens windowLog to `ZSTD_LDM_DEFAULT_WINDOW_LOG`
///      when LDM is enabled.
///   4. Apply `ZSTD_overrideCParams` to fold in any explicitly-set
///      fields from `params.cParams`.
///   5. Final `ZSTD_adjustCParams_internal` clamp against window /
///      dict / source constraints.
pub fn ZSTD_getCParamsFromCCtxParams(
    CCtxParams: &ZSTD_CCtx_params,
    srcSizeHint: u64,
    dictSize: usize,
    mode: ZSTD_CParamMode_e,
) -> crate::compress::match_state::ZSTD_compressionParameters {
    use crate::compress::zstd_ldm::{ZSTD_ParamSwitch_e, ZSTD_LDM_DEFAULT_WINDOW_LOG};
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    // Upstream: if srcSizeHint is UNKNOWN and params.srcSizeHint > 0,
    // use the stored hint.
    let effective_srcSizeHint =
        if srcSizeHint == ZSTD_CONTENTSIZE_UNKNOWN && CCtxParams.srcSizeHint > 0 {
            CCtxParams.srcSizeHint as u64
        } else {
            srcSizeHint
        };
    let mut cParams = ZSTD_getCParams_internal(
        CCtxParams.compressionLevel,
        effective_srcSizeHint,
        dictSize,
        mode,
    );
    // LDM widens windowLog when enabled.
    if CCtxParams.ldmParams.enableLdm == ZSTD_ParamSwitch_e::ZSTD_ps_enable {
        cParams.windowLog = ZSTD_LDM_DEFAULT_WINDOW_LOG;
    }
    ZSTD_overrideCParams(&mut cParams, &CCtxParams.cParams);
    ZSTD_adjustCParams_internal(
        cParams,
        effective_srcSizeHint,
        dictSize as u64,
        mode,
        CCtxParams.useRowMatchFinder,
    )
}

/// Port of `ZSTD_makeCCtxParamsFromCParams` (`zstd_compress.c:319`).
/// Produces a `ZSTD_CCtx_params` struct seeded with the default level
/// but overriding `cParams` to the caller-supplied value. The
/// resolver calls (`ZSTD_resolveEnableLdm`, `ZSTD_resolveBlockSplitterMode`,
/// …) mirror upstream's advanced-parameter normalization.
pub fn ZSTD_makeCCtxParamsFromCParams(
    cParams: crate::compress::match_state::ZSTD_compressionParameters,
) -> ZSTD_CCtx_params {
    use crate::compress::match_state::{
        ZSTD_resolveBlockSplitterMode, ZSTD_resolveEnableLdm, ZSTD_resolveExternalRepcodeSearch,
        ZSTD_resolveExternalSequenceValidation, ZSTD_resolveMaxBlockSize,
        ZSTD_resolveRowMatchFinderMode,
    };
    use crate::compress::zstd_ldm::ZSTD_ParamSwitch_e;

    let mut cctxParams = ZSTD_CCtx_params::default();
    ZSTD_CCtxParams_init(&mut cctxParams, ZSTD_CLEVEL_DEFAULT);
    cctxParams.cParams = cParams;

    cctxParams.ldmParams.enableLdm =
        ZSTD_resolveEnableLdm(cctxParams.ldmParams.enableLdm, &cParams);
    cctxParams.ldmEnable = cctxParams.ldmParams.enableLdm;
    cctxParams.postBlockSplitter =
        ZSTD_resolveBlockSplitterMode(ZSTD_ParamSwitch_e::ZSTD_ps_auto, &cParams);
    cctxParams.useRowMatchFinder =
        ZSTD_resolveRowMatchFinderMode(ZSTD_ParamSwitch_e::ZSTD_ps_auto, &cParams);
    cctxParams.validateSequences = ZSTD_resolveExternalSequenceValidation(0);
    cctxParams.maxBlockSize = ZSTD_resolveMaxBlockSize(0);
    cctxParams.searchForExternalRepcodes = ZSTD_resolveExternalRepcodeSearch(
        ZSTD_ParamSwitch_e::ZSTD_ps_auto,
        cctxParams.compressionLevel,
    );

    debug_assert!(!crate::common::error::ERR_isError(ZSTD_checkCParams(
        cParams
    )));
    cctxParams
}

/// Port of `ZSTD_CCtxParams_init_internal` (`zstd_compress.c:388`).
/// Zeroes the params, installs the caller's cParams / fParams, sets
/// `compressionLevel`, and folds auto-resolvable policy knobs through
/// their resolvers (`ZSTD_resolveRowMatchFinderMode`,
/// `ZSTD_resolveBlockSplitterMode`, `ZSTD_resolveEnableLdm`,
/// `ZSTD_resolveExternalSequenceValidation`, `ZSTD_resolveMaxBlockSize`,
/// `ZSTD_resolveExternalRepcodeSearch`).
pub fn ZSTD_CCtxParams_init_internal(
    cctxParams: &mut ZSTD_CCtx_params,
    zstdParams: &ZSTD_parameters,
    compressionLevel: i32,
) {
    // Upstream asserts valid cParams here; callers that take them from the
    // public API (`ZSTD_compressBegin_advanced`, the estimates) check
    // them themselves and return the error.
    use crate::compress::match_state::{
        ZSTD_resolveBlockSplitterMode, ZSTD_resolveEnableLdm, ZSTD_resolveExternalRepcodeSearch,
        ZSTD_resolveExternalSequenceValidation, ZSTD_resolveMaxBlockSize,
        ZSTD_resolveRowMatchFinderMode,
    };
    use crate::compress::zstd_ldm::ZSTD_ParamSwitch_e;

    *cctxParams = ZSTD_CCtx_params::default();
    cctxParams.compressionLevel = compressionLevel;
    cctxParams.cParams = zstdParams.cParams;
    cctxParams.fParams = zstdParams.fParams;
    cctxParams.useRowMatchFinder =
        ZSTD_resolveRowMatchFinderMode(ZSTD_ParamSwitch_e::ZSTD_ps_auto, &zstdParams.cParams);
    cctxParams.postBlockSplitter =
        ZSTD_resolveBlockSplitterMode(ZSTD_ParamSwitch_e::ZSTD_ps_auto, &zstdParams.cParams);
    cctxParams.ldmParams.enableLdm =
        ZSTD_resolveEnableLdm(cctxParams.ldmParams.enableLdm, &zstdParams.cParams);
    cctxParams.ldmEnable = cctxParams.ldmParams.enableLdm;
    cctxParams.validateSequences = ZSTD_resolveExternalSequenceValidation(0);
    cctxParams.maxBlockSize = ZSTD_resolveMaxBlockSize(0);
    cctxParams.searchForExternalRepcodes =
        ZSTD_resolveExternalRepcodeSearch(ZSTD_ParamSwitch_e::ZSTD_ps_auto, compressionLevel);
}

/// Port of `ZSTD_CCtxParams_init_advanced`. Seeds from a full
/// `ZSTD_parameters` struct after a bounds check.
pub fn ZSTD_CCtxParams_init_advanced(
    params: &mut ZSTD_CCtx_params,
    zstdParams: ZSTD_parameters,
) -> usize {
    let rc = ZSTD_checkCParams(zstdParams.cParams);
    if ERR_isError(rc) {
        return rc;
    }
    ZSTD_CCtxParams_init_internal(params, &zstdParams, ZSTD_NO_CLEVEL);
    0
}

/// Port of `ZSTD_CCtxParams_setParameter`. Thin forwarder — mirrors
/// the `ZSTD_CCtx_setParameter` shape but writes into the caller's
/// standalone params struct rather than a CCtx.
pub fn ZSTD_CCtxParams_setParameter(
    params: &mut ZSTD_CCtx_params,
    param: ZSTD_cParameter,
    value: i32,
) -> usize {
    match param {
        ZSTD_cParameter::ZSTD_c_compressionLevel => {
            // Upstream clamps via `ZSTD_cParam_clampBounds` + maps 0
            // to `ZSTD_CLEVEL_DEFAULT`. Mirror here so CCtxParams-
            // level callers see the same readback as CCtx-level ones.
            let mut clamped = value;
            let rc =
                ZSTD_cParam_clampBounds(ZSTD_cParameter::ZSTD_c_compressionLevel, &mut clamped);
            if ERR_isError(rc) {
                return rc;
            }
            params.compressionLevel = if clamped == 0 {
                ZSTD_CLEVEL_DEFAULT
            } else {
                clamped
            };
            if params.compressionLevel >= 0 {
                params.compressionLevel as usize
            } else {
                0
            }
        }
        ZSTD_cParameter::ZSTD_c_windowLog
        | ZSTD_cParameter::ZSTD_c_hashLog
        | ZSTD_cParameter::ZSTD_c_chainLog
        | ZSTD_cParameter::ZSTD_c_searchLog
        | ZSTD_cParameter::ZSTD_c_minMatch
        | ZSTD_cParameter::ZSTD_c_targetLength
        | ZSTD_cParameter::ZSTD_c_strategy => {
            let rc = ZSTD_validateCParamSetterValue(param, value);
            if ERR_isError(rc) {
                return rc;
            }
            match param {
                ZSTD_cParameter::ZSTD_c_windowLog => params.cParams.windowLog = value as u32,
                ZSTD_cParameter::ZSTD_c_hashLog => params.cParams.hashLog = value as u32,
                ZSTD_cParameter::ZSTD_c_chainLog => params.cParams.chainLog = value as u32,
                ZSTD_cParameter::ZSTD_c_searchLog => params.cParams.searchLog = value as u32,
                ZSTD_cParameter::ZSTD_c_minMatch => params.cParams.minMatch = value as u32,
                ZSTD_cParameter::ZSTD_c_targetLength => params.cParams.targetLength = value as u32,
                ZSTD_cParameter::ZSTD_c_strategy => params.cParams.strategy = value as u32,
                _ => unreachable!(),
            }
            value as usize
        }
        ZSTD_cParameter::ZSTD_c_enableLongDistanceMatching => {
            let rc = ZSTD_validateCParamSetterValue(param, value);
            if ERR_isError(rc) {
                return rc;
            }
            params.ldmEnable = match value {
                1 => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_enable,
                2 => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_disable,
                _ => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_auto,
            };
            params.ldmParams.enableLdm = params.ldmEnable;
            params.ldmEnable as usize
        }
        ZSTD_cParameter::ZSTD_c_ldmHashLog
        | ZSTD_cParameter::ZSTD_c_ldmMinMatch
        | ZSTD_cParameter::ZSTD_c_ldmBucketSizeLog
        | ZSTD_cParameter::ZSTD_c_ldmHashRateLog => {
            let rc = ZSTD_validateCParamSetterValue(param, value);
            if ERR_isError(rc) {
                return rc;
            }
            match param {
                ZSTD_cParameter::ZSTD_c_ldmHashLog => params.ldmParams.hashLog = value as u32,
                ZSTD_cParameter::ZSTD_c_ldmMinMatch => {
                    params.ldmParams.minMatchLength = value as u32
                }
                ZSTD_cParameter::ZSTD_c_ldmBucketSizeLog => {
                    params.ldmParams.bucketSizeLog = value as u32
                }
                ZSTD_cParameter::ZSTD_c_ldmHashRateLog => {
                    params.ldmParams.hashRateLog = value as u32
                }
                _ => unreachable!(),
            }
            value as usize
        }
        ZSTD_cParameter::ZSTD_c_targetCBlockSize => {
            let mut adjusted = value;
            if adjusted != 0 && adjusted < ZSTD_TARGETCBLOCKSIZE_MIN as i32 {
                adjusted = ZSTD_TARGETCBLOCKSIZE_MIN as i32;
            }
            let rc = ZSTD_validateCParamSetterValue(param, adjusted);
            if ERR_isError(rc) {
                return rc;
            }
            params.targetCBlockSize = adjusted as usize;
            params.targetCBlockSize
        }
        ZSTD_cParameter::ZSTD_c_stableInBuffer => {
            let bounds = ZSTD_cParam_getBounds(ZSTD_cParameter::ZSTD_c_stableInBuffer);
            if value < bounds.lowerBound || value > bounds.upperBound {
                return ERROR(ErrorCode::ParameterOutOfBound);
            }
            params.inBufferMode = if value == ZSTD_bufferMode_e::ZSTD_bm_stable as i32 {
                ZSTD_bufferMode_e::ZSTD_bm_stable
            } else {
                ZSTD_bufferMode_e::ZSTD_bm_buffered
            };
            params.inBufferMode as usize
        }
        ZSTD_cParameter::ZSTD_c_stableOutBuffer => {
            let bounds = ZSTD_cParam_getBounds(ZSTD_cParameter::ZSTD_c_stableOutBuffer);
            if value < bounds.lowerBound || value > bounds.upperBound {
                return ERROR(ErrorCode::ParameterOutOfBound);
            }
            params.outBufferMode = if value == ZSTD_bufferMode_e::ZSTD_bm_stable as i32 {
                ZSTD_bufferMode_e::ZSTD_bm_stable
            } else {
                ZSTD_bufferMode_e::ZSTD_bm_buffered
            };
            params.outBufferMode as usize
        }
        ZSTD_cParameter::ZSTD_c_rsyncable => {
            #[cfg(not(feature = "mt"))]
            {
                if value != 0 {
                    return ERROR(ErrorCode::ParameterUnsupported);
                }
                return 0;
            }
            #[cfg(feature = "mt")]
            {
                // Upstream clamps with the overlapLog bounds.
                let mut value = value;
                let rc = ZSTD_cParam_clampBounds(ZSTD_cParameter::ZSTD_c_overlapLog, &mut value);
                if ERR_isError(rc) {
                    return rc;
                }
                params.rsyncable = value;
                params.rsyncable as usize
            }
        }
        ZSTD_cParameter::ZSTD_c_enableSeqProducerFallback => {
            let bounds = ZSTD_cParam_getBounds(ZSTD_cParameter::ZSTD_c_enableSeqProducerFallback);
            if value < bounds.lowerBound || value > bounds.upperBound {
                return ERROR(ErrorCode::ParameterOutOfBound);
            }
            params.enableMatchFinderFallback = value;
            params.enableMatchFinderFallback as usize
        }
        ZSTD_cParameter::ZSTD_c_blockSplitterLevel => {
            let bounds = ZSTD_cParam_getBounds(ZSTD_cParameter::ZSTD_c_blockSplitterLevel);
            if value < bounds.lowerBound || value > bounds.upperBound {
                return ERROR(ErrorCode::ParameterOutOfBound);
            }
            params.preBlockSplitter_level = value;
            params.preBlockSplitter_level as usize
        }
        ZSTD_cParameter::ZSTD_c_forceMaxWindow => {
            params.forceWindow = (value != 0) as i32;
            params.forceWindow as usize
        }
        ZSTD_cParameter::ZSTD_c_forceAttachDict => {
            let rc = ZSTD_validateCParamSetterValue(param, value);
            if ERR_isError(rc) {
                return rc;
            }
            params.attachDictPref = match value {
                1 => ZSTD_dictAttachPref_e::ZSTD_dictForceAttach,
                2 => ZSTD_dictAttachPref_e::ZSTD_dictForceCopy,
                3 => ZSTD_dictAttachPref_e::ZSTD_dictForceLoad,
                _ => ZSTD_dictAttachPref_e::ZSTD_dictDefaultAttach,
            };
            params.attachDictPref as usize
        }
        ZSTD_cParameter::ZSTD_c_literalCompressionMode => {
            let rc = ZSTD_validateCParamSetterValue(param, value);
            if ERR_isError(rc) {
                return rc;
            }
            params.literalCompressionMode = match value {
                1 => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_enable,
                2 => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_disable,
                _ => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_auto,
            };
            params.literalCompressionMode as usize
        }
        ZSTD_cParameter::ZSTD_c_srcSizeHint => {
            let rc = ZSTD_validateCParamSetterValue(param, value);
            if ERR_isError(rc) {
                return rc;
            }
            params.srcSizeHint = value;
            params.srcSizeHint as usize
        }
        ZSTD_cParameter::ZSTD_c_enableDedicatedDictSearch => {
            params.enableDedicatedDictSearch = (value != 0) as i32;
            params.enableDedicatedDictSearch as usize
        }
        ZSTD_cParameter::ZSTD_c_blockDelimiters => {
            let rc = ZSTD_validateCParamSetterValue(param, value);
            if ERR_isError(rc) {
                return rc;
            }
            params.blockDelimiters = match value {
                1 => ZSTD_SequenceFormat_e::ZSTD_sf_explicitBlockDelimiters,
                _ => ZSTD_SequenceFormat_e::ZSTD_sf_noBlockDelimiters,
            };
            params.blockDelimiters as usize
        }
        ZSTD_cParameter::ZSTD_c_validateSequences => {
            let rc = ZSTD_validateCParamSetterValue(param, value);
            if ERR_isError(rc) {
                return rc;
            }
            params.validateSequences = value;
            params.validateSequences as usize
        }
        ZSTD_cParameter::ZSTD_c_splitAfterSequences => {
            let rc = ZSTD_validateCParamSetterValue(param, value);
            if ERR_isError(rc) {
                return rc;
            }
            params.postBlockSplitter = match value {
                1 => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_enable,
                2 => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_disable,
                _ => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_auto,
            };
            params.postBlockSplitter as usize
        }
        ZSTD_cParameter::ZSTD_c_useRowMatchFinder => {
            let rc = ZSTD_validateCParamSetterValue(param, value);
            if ERR_isError(rc) {
                return rc;
            }
            params.useRowMatchFinder = match value {
                1 => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_enable,
                2 => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_disable,
                _ => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_auto,
            };
            params.useRowMatchFinder as usize
        }
        ZSTD_cParameter::ZSTD_c_deterministicRefPrefix => {
            let rc = ZSTD_validateCParamSetterValue(param, value);
            if ERR_isError(rc) {
                return rc;
            }
            params.deterministicRefPrefix = (value != 0) as i32;
            params.deterministicRefPrefix as usize
        }
        ZSTD_cParameter::ZSTD_c_prefetchCDictTables => {
            let rc = ZSTD_validateCParamSetterValue(param, value);
            if ERR_isError(rc) {
                return rc;
            }
            params.prefetchCDictTables = match value {
                1 => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_enable,
                2 => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_disable,
                _ => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_auto,
            };
            params.prefetchCDictTables as usize
        }
        ZSTD_cParameter::ZSTD_c_maxBlockSize => {
            let rc = ZSTD_validateCParamSetterValue(param, value);
            if ERR_isError(rc) {
                return rc;
            }
            params.maxBlockSize = value as usize;
            params.maxBlockSize
        }
        ZSTD_cParameter::ZSTD_c_repcodeResolution => {
            let rc = ZSTD_validateCParamSetterValue(param, value);
            if ERR_isError(rc) {
                return rc;
            }
            params.searchForExternalRepcodes = match value {
                1 => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_enable,
                2 => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_disable,
                _ => crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_auto,
            };
            params.searchForExternalRepcodes as usize
        }
        ZSTD_cParameter::ZSTD_c_checksumFlag => {
            params.fParams.checksumFlag = (value != 0) as u32;
            params.fParams.checksumFlag as usize
        }
        ZSTD_cParameter::ZSTD_c_contentSizeFlag => {
            params.fParams.contentSizeFlag = (value != 0) as u32;
            params.fParams.contentSizeFlag as usize
        }
        ZSTD_cParameter::ZSTD_c_dictIDFlag => {
            // Upstream stores noDictIDFlag, inverted — we mirror.
            params.fParams.noDictIDFlag = if value != 0 { 0 } else { 1 };
            if params.fParams.noDictIDFlag != 0 {
                0
            } else {
                1
            }
        }
        ZSTD_cParameter::ZSTD_c_format => {
            let bounds = ZSTD_cParam_getBounds(ZSTD_cParameter::ZSTD_c_format);
            if value < bounds.lowerBound || value > bounds.upperBound {
                return ERROR(ErrorCode::ParameterOutOfBound);
            }
            params.format = match value {
                v if v
                    == crate::decompress::zstd_decompress::ZSTD_format_e::ZSTD_f_zstd1_magicless
                        as i32 =>
                {
                    crate::decompress::zstd_decompress::ZSTD_format_e::ZSTD_f_zstd1_magicless
                }
                _ => crate::decompress::zstd_decompress::ZSTD_format_e::ZSTD_f_zstd1,
            };
            params.format as usize
        }
        ZSTD_cParameter::ZSTD_c_nbWorkers => {
            #[cfg(not(feature = "mt"))]
            {
                if value != 0 {
                    return ERROR(ErrorCode::ParameterUnsupported);
                }
                params.nbWorkers = 0;
                return 0;
            }
            #[cfg(feature = "mt")]
            {
                let mut value = value;
                let rc = ZSTD_cParam_clampBounds(param, &mut value);
                if ERR_isError(rc) {
                    return rc;
                }
                params.nbWorkers = value;
                params.nbWorkers as usize
            }
        }
        ZSTD_cParameter::ZSTD_c_jobSize => {
            #[cfg(not(feature = "mt"))]
            {
                if value != 0 {
                    return ERROR(ErrorCode::ParameterUnsupported);
                }
                return 0;
            }
            #[cfg(feature = "mt")]
            {
                let mut adjusted = value;
                if adjusted != 0
                    && adjusted < crate::compress::zstdmt_compress::ZSTDMT_JOBSIZE_MIN as i32
                {
                    adjusted = crate::compress::zstdmt_compress::ZSTDMT_JOBSIZE_MIN as i32;
                }
                let rc = ZSTD_cParam_clampBounds(param, &mut adjusted);
                if ERR_isError(rc) {
                    return rc;
                }
                params.jobSize = adjusted as usize;
                params.jobSize
            }
        }
        ZSTD_cParameter::ZSTD_c_overlapLog => {
            #[cfg(not(feature = "mt"))]
            {
                if value != 0 {
                    return ERROR(ErrorCode::ParameterUnsupported);
                }
                return 0;
            }
            #[cfg(feature = "mt")]
            {
                let mut value = value;
                let rc = ZSTD_cParam_clampBounds(ZSTD_cParameter::ZSTD_c_overlapLog, &mut value);
                if ERR_isError(rc) {
                    return rc;
                }
                params.overlapLog = value;
                params.overlapLog as usize
            }
        }
    }
}

/// Port of `ZSTD_CCtxParams_getParameter`. Symmetric getter.
pub fn ZSTD_CCtxParams_getParameter(
    params: &ZSTD_CCtx_params,
    param: ZSTD_cParameter,
    value: &mut i32,
) -> usize {
    *value = match param {
        ZSTD_cParameter::ZSTD_c_compressionLevel => params.compressionLevel,
        ZSTD_cParameter::ZSTD_c_windowLog => params.cParams.windowLog as i32,
        ZSTD_cParameter::ZSTD_c_hashLog => params.cParams.hashLog as i32,
        ZSTD_cParameter::ZSTD_c_chainLog => params.cParams.chainLog as i32,
        ZSTD_cParameter::ZSTD_c_searchLog => params.cParams.searchLog as i32,
        ZSTD_cParameter::ZSTD_c_minMatch => params.cParams.minMatch as i32,
        ZSTD_cParameter::ZSTD_c_targetLength => params.cParams.targetLength as i32,
        ZSTD_cParameter::ZSTD_c_strategy => params.cParams.strategy as i32,
        ZSTD_cParameter::ZSTD_c_targetCBlockSize => params.targetCBlockSize as i32,
        ZSTD_cParameter::ZSTD_c_enableLongDistanceMatching => params.ldmParams.enableLdm as i32,
        ZSTD_cParameter::ZSTD_c_ldmHashLog => params.ldmParams.hashLog as i32,
        ZSTD_cParameter::ZSTD_c_ldmMinMatch => params.ldmParams.minMatchLength as i32,
        ZSTD_cParameter::ZSTD_c_ldmBucketSizeLog => params.ldmParams.bucketSizeLog as i32,
        ZSTD_cParameter::ZSTD_c_ldmHashRateLog => params.ldmParams.hashRateLog as i32,
        ZSTD_cParameter::ZSTD_c_stableInBuffer => params.inBufferMode as i32,
        ZSTD_cParameter::ZSTD_c_stableOutBuffer => params.outBufferMode as i32,
        ZSTD_cParameter::ZSTD_c_rsyncable => {
            #[cfg(not(feature = "mt"))]
            {
                return ERROR(ErrorCode::ParameterUnsupported);
            }
            #[cfg(feature = "mt")]
            {
                params.rsyncable
            }
        }
        ZSTD_cParameter::ZSTD_c_forceMaxWindow => params.forceWindow,
        ZSTD_cParameter::ZSTD_c_forceAttachDict => params.attachDictPref as i32,
        ZSTD_cParameter::ZSTD_c_literalCompressionMode => params.literalCompressionMode as i32,
        ZSTD_cParameter::ZSTD_c_srcSizeHint => params.srcSizeHint,
        ZSTD_cParameter::ZSTD_c_enableDedicatedDictSearch => params.enableDedicatedDictSearch,
        ZSTD_cParameter::ZSTD_c_blockDelimiters => params.blockDelimiters as i32,
        ZSTD_cParameter::ZSTD_c_validateSequences => params.validateSequences,
        ZSTD_cParameter::ZSTD_c_splitAfterSequences => params.postBlockSplitter as i32,
        ZSTD_cParameter::ZSTD_c_useRowMatchFinder => params.useRowMatchFinder as i32,
        ZSTD_cParameter::ZSTD_c_deterministicRefPrefix => params.deterministicRefPrefix,
        ZSTD_cParameter::ZSTD_c_prefetchCDictTables => params.prefetchCDictTables as i32,
        ZSTD_cParameter::ZSTD_c_enableSeqProducerFallback => params.enableMatchFinderFallback,
        ZSTD_cParameter::ZSTD_c_maxBlockSize => params.maxBlockSize as i32,
        ZSTD_cParameter::ZSTD_c_repcodeResolution => params.searchForExternalRepcodes as i32,
        ZSTD_cParameter::ZSTD_c_blockSplitterLevel => params.preBlockSplitter_level,
        ZSTD_cParameter::ZSTD_c_checksumFlag => params.fParams.checksumFlag as i32,
        ZSTD_cParameter::ZSTD_c_contentSizeFlag => params.fParams.contentSizeFlag as i32,
        ZSTD_cParameter::ZSTD_c_format => params.format as i32,
        ZSTD_cParameter::ZSTD_c_nbWorkers => params.nbWorkers,
        ZSTD_cParameter::ZSTD_c_jobSize => {
            #[cfg(not(feature = "mt"))]
            {
                return ERROR(ErrorCode::ParameterUnsupported);
            }
            #[cfg(feature = "mt")]
            {
                params.jobSize as i32
            }
        }
        ZSTD_cParameter::ZSTD_c_overlapLog => {
            #[cfg(not(feature = "mt"))]
            {
                return ERROR(ErrorCode::ParameterUnsupported);
            }
            #[cfg(feature = "mt")]
            {
                params.overlapLog
            }
        }
        ZSTD_cParameter::ZSTD_c_dictIDFlag => {
            if params.fParams.noDictIDFlag != 0 {
                0
            } else {
                1
            }
        }
    };
    0
}

/// Port of `ZSTD_parameters`. Bundles the active `cParams` and
/// `fParams` — returned by the public `ZSTD_getParams` entry point so
/// callers can seed a CCtx with one struct.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZSTD_parameters {
    pub cParams: crate::compress::match_state::ZSTD_compressionParameters,
    pub fParams: ZSTD_FrameParameters,
}

/// Port of `ZSTD_getParams_internal` (`zstd_compress.c:8324`). Picks
/// baseline cParams via `ZSTD_getCParams_internal` (mode-aware) and
/// pairs them with upstream's default fParams.
pub fn ZSTD_getParams_internal(
    compressionLevel: i32,
    srcSizeHint: u64,
    dictSize: usize,
    mode: ZSTD_CParamMode_e,
) -> ZSTD_parameters {
    ZSTD_parameters {
        cParams: ZSTD_getCParams_internal(compressionLevel, srcSizeHint, dictSize, mode),
        fParams: ZSTD_FrameParameters {
            contentSizeFlag: 1,
            checksumFlag: 0,
            noDictIDFlag: 0,
        },
    }
}

/// Port of `ZSTD_getParams`. Convenience wrapper:
/// `srcSizeHint == 0` → UNKNOWN, mode = `ZSTD_cpm_unknown`.
pub fn ZSTD_getParams(compressionLevel: i32, srcSizeHint: u64, dictSize: usize) -> ZSTD_parameters {
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;
    let effective = if srcSizeHint == 0 {
        ZSTD_CONTENTSIZE_UNKNOWN
    } else {
        srcSizeHint
    };
    ZSTD_getParams_internal(
        compressionLevel,
        effective,
        dictSize,
        ZSTD_CParamMode_e::ZSTD_cpm_unknown,
    )
}

/// Port of `ZSTD_writeFrameHeader`. Emits the 4-byte magic number
/// followed by the frame header descriptor byte, optional window
/// descriptor, optional dictID, and optional frame content size — per
/// the Zstandard format spec.
///
/// Rust signature note: upstream takes `ZSTD_CCtx_params*`; we accept
/// the raw knobs (windowLog, frame params, dictID) since the larger
/// params struct hasn't landed yet.
pub fn ZSTD_writeFrameHeader(
    dst: &mut [u8],
    fParams: &ZSTD_FrameParameters,
    windowLog: u32,
    pledgedSrcSize: u64,
    dictID: u32,
) -> usize {
    ZSTD_writeFrameHeader_advanced(
        dst,
        fParams,
        windowLog,
        pledgedSrcSize,
        dictID,
        crate::decompress::zstd_decompress::ZSTD_format_e::ZSTD_f_zstd1,
    )
}

/// Port of upstream's format-aware `ZSTD_writeFrameHeader`
/// (`zstd_compress.c:4719`). When `format == ZSTD_f_zstd1_magicless` the
/// 4-byte magic prefix is elided — the rest of the header layout
/// (FHD, windowLog, dictID, FCS) is identical. Callers that don't
/// need magicless frames should use the plain `ZSTD_writeFrameHeader`
/// wrapper. Decoder side honors the symmetric `dctx.format` via
/// `ZSTD_DCtx_setFormat`.
#[allow(clippy::too_many_arguments)]
pub fn ZSTD_writeFrameHeader_advanced(
    dst: &mut [u8],
    fParams: &ZSTD_FrameParameters,
    windowLog: u32,
    pledgedSrcSize: u64,
    dictID: u32,
    format: crate::decompress::zstd_decompress::ZSTD_format_e,
) -> usize {
    use crate::decompress::zstd_decompress::{ZSTD_format_e, ZSTD_MAGICNUMBER};
    if dst.len() < ZSTD_FRAMEHEADERSIZE_MAX {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    let dictIDSizeCodeLength = ((dictID > 0) as u32)
        .wrapping_add((dictID >= 256) as u32)
        .wrapping_add((dictID >= 65536) as u32);
    let dictIDSizeCode = if fParams.noDictIDFlag != 0 {
        0
    } else {
        dictIDSizeCodeLength
    };
    let checksumFlag = (fParams.checksumFlag > 0) as u32;
    let windowSize: u32 = 1u32 << windowLog;
    let singleSegment =
        (fParams.contentSizeFlag != 0 && windowSize as u64 >= pledgedSrcSize) as u32;
    let windowLogByte: u8 =
        ((windowLog - crate::decompress::zstd_decompress::ZSTD_WINDOWLOG_ABSOLUTEMIN) << 3) as u8;
    let fcsCode: u32 = if fParams.contentSizeFlag != 0 {
        ((pledgedSrcSize >= 256) as u32)
            .wrapping_add((pledgedSrcSize >= 65536 + 256) as u32)
            .wrapping_add((pledgedSrcSize >= 0xFFFFFFFFu64) as u32)
    } else {
        0
    };
    let frameHeaderDescriptorByte: u8 =
        (dictIDSizeCode + (checksumFlag << 2) + (singleSegment << 5) + (fcsCode << 6)) as u8;

    let mut pos = 0usize;
    if format == ZSTD_format_e::ZSTD_f_zstd1 {
        MEM_writeLE32(dst, ZSTD_MAGICNUMBER);
        pos = 4;
    }
    dst[pos] = frameHeaderDescriptorByte;
    pos += 1;
    if singleSegment == 0 {
        dst[pos] = windowLogByte;
        pos += 1;
    }
    match dictIDSizeCode {
        0 => {}
        1 => {
            dst[pos] = dictID as u8;
            pos += 1;
        }
        2 => {
            MEM_writeLE16(&mut dst[pos..], dictID as u16);
            pos += 2;
        }
        _ => {
            MEM_writeLE32(&mut dst[pos..], dictID);
            pos += 4;
        }
    }
    match fcsCode {
        0 => {
            if singleSegment != 0 {
                dst[pos] = pledgedSrcSize as u8;
                pos += 1;
            }
        }
        1 => {
            MEM_writeLE16(&mut dst[pos..], (pledgedSrcSize - 256) as u16);
            pos += 2;
        }
        2 => {
            MEM_writeLE32(&mut dst[pos..], pledgedSrcSize as u32);
            pos += 4;
        }
        _ => {
            MEM_writeLE64(&mut dst[pos..], pledgedSrcSize);
            pos += 8;
        }
    }
    pos
}

/// Port of `ZSTD_writeLastEmptyBlock`. 3-byte header with lastBlock=1,
/// blockType=bt_raw, size=0 — used when a frame needs an explicit
/// end-of-frame marker (e.g. after the final compressed block was
/// emitted without `lastBlock=1`, or for an empty source).
pub fn ZSTD_writeLastEmptyBlock(dst: &mut [u8]) -> usize {
    use crate::decompress::zstd_decompress_block::{blockType_e, ZSTD_blockHeaderSize};
    if dst.len() < ZSTD_blockHeaderSize {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    let cBlockHeader24 = 1u32.wrapping_add((blockType_e::bt_raw as u32) << 1);
    MEM_writeLE24(dst, cBlockHeader24);
    ZSTD_blockHeaderSize
}






/// Port of `ZSTD_EndDirective`. Tells `ZSTD_compressStream2` whether
/// the current call should flush / end the frame / just continue
/// buffering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ZSTD_EndDirective {
    ZSTD_e_continue = 0,
    ZSTD_e_flush = 1,
    ZSTD_e_end = 2,
}




pub type ZSTD_allocFunction = fn(opaque: usize, size: usize) -> *mut core::ffi::c_void;
pub type ZSTD_freeFunction = fn(opaque: usize, address: *mut core::ffi::c_void);

/// Port of `ZSTD_customMem`. Upstream passes `alloc`/`free` function
/// pointers plus an opaque pointer. The Rust port preserves that
/// descriptor and threads it through advanced creator surfaces, but
/// top-level object allocation for `Box<T>`-returning APIs still uses
/// Rust's global allocator.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZSTD_customMem {
    pub customAlloc: Option<ZSTD_allocFunction>,
    pub customFree: Option<ZSTD_freeFunction>,
    pub opaque: usize,
}

impl PartialEq for ZSTD_customMem {
    fn eq(&self, other: &Self) -> bool {
        self.opaque == other.opaque
            && match (self.customAlloc, other.customAlloc) {
                (Some(a), Some(b)) => core::ptr::fn_addr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
            && match (self.customFree, other.customFree) {
                (Some(a), Some(b)) => core::ptr::fn_addr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }
}

impl Eq for ZSTD_customMem {}

/// Port of `ZSTD_customMem_isNull` — true iff the caller passed the
/// all-zeros sentinel (no custom alloc/free, zero opaque) signalling
/// "use the default allocator".
#[inline]
pub fn ZSTD_customMem_isNull(customMem: ZSTD_customMem) -> bool {
    customMem.customAlloc.is_none() && customMem.customFree.is_none() && customMem.opaque == 0
}

/// Rust-only helper: enforces upstream's invariant that `customAlloc` and
/// `customFree` are either both set or both null — rejects half-configured
/// allocator bundles.
#[inline]
pub(crate) fn ZSTD_customMem_validate(customMem: ZSTD_customMem) -> bool {
    matches!(
        (
            customMem.customAlloc.is_some(),
            customMem.customFree.is_some()
        ),
        (false, false) | (true, true)
    )
}

/// Rust divergence (soundness): upstream allocates the context with
/// `customAlloc`. Here the context is returned as an ordinary `Box`, which
/// callers may drop directly, and the allocator callbacks are safe `fn`s whose
/// result could not be trusted. Handing custom memory to `Box::from_raw` was
/// therefore unsound, so `customMem` is validated and stored but the
/// allocation always uses the global allocator. Internal buffers already did.
pub(crate) fn ZSTD_customAllocBox<T>(value: T, _customMem: ZSTD_customMem) -> Option<Box<T>> {
    crate::common::try_box(value)
}

/// Counterpart of [`ZSTD_customAllocBox`]: the box came from the global
/// allocator, so dropping it is the matching free.
pub(crate) fn ZSTD_customFreeBox<T>(value: Box<T>, _customMem: ZSTD_customMem) {
    drop(value);
}

/// Port of `ZSTD_createCCtx_advanced`.
pub fn ZSTD_createCCtx_advanced(customMem: ZSTD_customMem) -> Option<Box<ZSTD_CCtx>> {
    if !ZSTD_customMem_validate(customMem) {
        return None;
    }
    let mut cctx = ZSTD_customAllocBox(ZSTD_CCtx::try_new()?, customMem)?;
    cctx.customMem = customMem;
    cctx.requestedParams.customMem = customMem;
    cctx.appliedParams.customMem = customMem;
    Some(cctx)
}

/// Port of `ZSTD_createCStream_advanced`.
pub fn ZSTD_createCStream_advanced(customMem: ZSTD_customMem) -> Option<Box<ZSTD_CStream>> {
    ZSTD_createCCtx_advanced(customMem)
}

/// Checks the workspace alignment and minimum size, then uses its length
/// as the compression context's memory budget. The workspace stays untouched.
///
/// Each successful call allocates a separate context on the heap. This
/// allocation is never freed, even after the workspace borrow ends.
pub fn ZSTD_initStaticCCtx(workspace: &mut [u8]) -> Option<&mut ZSTD_CCtx> {
    use core::mem::align_of;

    if (workspace.as_mut_ptr() as usize) & (align_of::<ZSTD_CCtx>().max(8) - 1) != 0 {
        return None;
    }
    if workspace.len() < ZSTD_minStaticCCtxSize() {
        return None;
    }

    // Soundness divergence: the context is not constructed inside the
    // caller's bytes. A typed write there would leave padding bytes
    // uninitialized for safe code to read as `u8` once the borrow ends.
    // The workspace still gates creation and sizes the context, which is
    // dropped when the same workspace is initialized again.
    let mut cctx = ZSTD_createCCtx()?;
    cctx.staticSize = workspace.len();
    // Upstream zeroes the context and doesn't set the default parameters
    // (`ZSTD_CCtxParams_reset`), so a static context starts at level 0
    // (the default level) without the content size flag.
    cctx.requestedParams = ZSTD_CCtx_params::default();
    Some(crate::common::static_ctx::ZSTD_staticObject(workspace, cctx))
}

/// Port of `ZSTD_initStaticCStream`. Alias for `ZSTD_initStaticCCtx`.
pub fn ZSTD_initStaticCStream(workspace: &mut [u8]) -> Option<&mut ZSTD_CStream> {
    ZSTD_initStaticCCtx(workspace)
}

/// Port of `ZSTD_initStaticCDict`. Checks the caller's workspace capacity
/// and initializes the dictionary through the normal CDict builder path.
pub fn ZSTD_initStaticCDict<'a>(
    workspace: &'a mut [u8],
    dict: &[u8],
    dictLoadMethod: crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e,
    dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
    cParams: crate::compress::match_state::ZSTD_compressionParameters,
) -> Option<&'a mut ZSTD_CDict> {
    use crate::compress::match_state::ZSTD_resolveRowMatchFinderMode;
    use crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e;
    use core::mem::align_of;

    if (workspace.as_mut_ptr() as usize) & (align_of::<ZSTD_CDict>().max(8) - 1) != 0 {
        return None;
    }
    // Rust: reject before leaking the allocation (upstream only asserts,
    // in `ZSTD_initCDict_internal`).
    if ERR_isError(ZSTD_checkCParams(cParams)) {
        return None;
    }

    let mut params = ZSTD_CCtx_params::default();
    ZSTD_CCtxParams_init(&mut params, ZSTD_NO_CLEVEL);
    params.cParams = cParams;
    params.useRowMatchFinder =
        ZSTD_resolveRowMatchFinderMode(params.useRowMatchFinder, &params.cParams);
    // Rust: the table-size limits `ZSTD_adjustCParams_internal` applies to
    // other CDicts (upstream skips them here, then shifts by more than 32
    // bits in the tagged fast/dfast tables, or overflows the context's
    // smaller row-matcher tables when the CDict is copied in).
    {
        use crate::compress::match_state::{ZSTD_CDictIndicesAreTagged, ZSTD_SHORT_CACHE_TAG_BITS};
        let c = &mut params.cParams;
        if ZSTD_CDictIndicesAreTagged(c) {
            let maxShortCacheHashLog = 32 - ZSTD_SHORT_CACHE_TAG_BITS;
            c.hashLog = c.hashLog.min(maxShortCacheHashLog);
            c.chainLog = c.chainLog.min(maxShortCacheHashLog);
        }
        if crate::compress::match_state::ZSTD_rowMatchFinderUsed(c.strategy, params.useRowMatchFinder) {
            let rowLog = c.searchLog.clamp(4, 6);
            let maxHashLog = 32 - crate::compress::zstd_lazy::ZSTD_ROW_HASH_TAG_BITS + rowLog;
            c.hashLog = c.hashLog.min(maxHashLog);
        }
    }

    // Size check follows the caller's load method, as upstream; storage
    // below always copies (the dictionary outlives the `dict` borrow).
    // enableDedicatedDictSearch == 1 ensures the match state is not too
    // small in case this CDict will be used for DDS + row hash.
    let matchStateSize = ZSTD_sizeof_matchState(
        &params.cParams,
        ZSTD_resolveRowMatchFinderMode(
            crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_auto,
            &params.cParams,
        ),
        true,
        false,
    );
    let neededSize = ZSTD_estimateCDictSize_internal(dict.len(), matchStateSize, dictLoadMethod);
    if ERR_isError(neededSize) || workspace.len() < neededSize {
        return None;
    }

    // Soundness divergence, as in `ZSTD_initStaticCCtx`: the dictionary
    // lives in a leaked allocation rather than in the caller's bytes.
    let mut cdict = ZSTD_createCDict_advanced_internal(
        dict.len(),
        ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
        params.cParams,
        params.useRowMatchFinder,
        params.enableDedicatedDictSearch,
        params.customMem,
    )?;
    let rc = ZSTD_initCDict_internal(
        &mut cdict,
        dict,
        ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
        dictContentType,
        params,
    );
    if ERR_isError(rc) {
        return None;
    }
    Some(crate::common::static_ctx::ZSTD_staticObject(workspace, cdict))
}

/// Port of `ZSTD_CCtx_setCParams` (`zstd_compress.c:1176`). Only updates
/// if all parameters are valid.
pub fn ZSTD_CCtx_setCParams(
    cctx: &mut ZSTD_CCtx,
    cparams: crate::compress::match_state::ZSTD_compressionParameters,
) -> usize {
    let rc = ZSTD_checkCParams(cparams);
    if ERR_isError(rc) {
        return rc;
    }
    for (param, value) in [
        (ZSTD_cParameter::ZSTD_c_windowLog, cparams.windowLog),
        (ZSTD_cParameter::ZSTD_c_chainLog, cparams.chainLog),
        (ZSTD_cParameter::ZSTD_c_hashLog, cparams.hashLog),
        (ZSTD_cParameter::ZSTD_c_searchLog, cparams.searchLog),
        (ZSTD_cParameter::ZSTD_c_minMatch, cparams.minMatch),
        (ZSTD_cParameter::ZSTD_c_targetLength, cparams.targetLength),
        (ZSTD_cParameter::ZSTD_c_strategy, cparams.strategy),
    ] {
        let rc = ZSTD_CCtx_setParameter(cctx, param, value as i32);
        if ERR_isError(rc) {
            return rc;
        }
    }
    0
}

/// Port of `ZSTD_CCtx_setParams`. Applies a full `ZSTD_parameters`
/// bundle: cParams check first, then fParams via `setFParams`, then
/// the cParams themselves. Matches the upstream ordering so a
/// mid-frame stage error doesn't leave the CCtx half-updated.
pub fn ZSTD_CCtx_setParams(cctx: &mut ZSTD_CCtx, params: ZSTD_parameters) -> usize {
    let rc = ZSTD_checkCParams(params.cParams);
    if ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_CCtx_setFParams(cctx, params.fParams);
    if ERR_isError(rc) {
        return rc;
    }
    ZSTD_CCtx_setCParams(cctx, params.cParams)
}

/// Sibling of `ZSTD_DCtx_setFormat` on the compressor side. Flips the
/// CCtx between `ZSTD_f_zstd1` (default, magic-prefixed frames) and
/// `ZSTD_f_zstd1_magicless` (no 4-byte magic prefix). The stream
/// compressor's `endStream` path (and `ZSTD_compress2`, which routes
/// through the streaming compressor) threads this through
/// `ZSTD_compressFrame_fast_advanced` / `_with_prefix_advanced` so
/// emitted frames — dict-less and dict-bearing alike — respect the
/// setting. `ZSTD_compress` / `ZSTD_compress_usingDict` stay on the
/// zstd1 format since they don't accept a cctx-scoped format knob.
pub fn ZSTD_CCtx_setFormat(
    cctx: &mut ZSTD_CCtx,
    format: crate::decompress::zstd_decompress::ZSTD_format_e,
) -> usize {
    // Sibling of `ZSTD_DCtx_setFormat`. Upstream routes through
    // `ZSTD_CCtx_setParameter(ZSTD_c_format, value)` so bounds
    // checking + enum casting lives in one spot.
    ZSTD_CCtx_setParameter(cctx, ZSTD_cParameter::ZSTD_c_format, format as i32)
}

/// Port of `ZSTD_CCtx_setParametersUsingCCtxParams` (`zstd_compress.c:1160`).
pub fn ZSTD_CCtx_setParametersUsingCCtxParams(
    cctx: &mut ZSTD_CCtx,
    params: &ZSTD_CCtx_params,
) -> usize {
    if cctx.streamStage != ZSTD_cStreamStage::zcss_init {
        return ERROR(ErrorCode::StageWrong);
    }
    if cctx.cdict.is_some() {
        // Can't override parameters with cdict attached (some must be
        // inherited from the cdict).
        return ERROR(ErrorCode::StageWrong);
    }
    cctx.requestedParams = *params;
    0
}

/// Port of `ZSTD_CCtx_setFParams` (`zstd_compress.c:1192`).
pub fn ZSTD_CCtx_setFParams(cctx: &mut ZSTD_CCtx, fparams: ZSTD_FrameParameters) -> usize {
    let rc = ZSTD_CCtx_setParameter(
        cctx,
        ZSTD_cParameter::ZSTD_c_contentSizeFlag,
        (fparams.contentSizeFlag != 0) as i32,
    );
    if ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_CCtx_setParameter(
        cctx,
        ZSTD_cParameter::ZSTD_c_checksumFlag,
        (fparams.checksumFlag != 0) as i32,
    );
    if ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_CCtx_setParameter(
        cctx,
        ZSTD_cParameter::ZSTD_c_dictIDFlag,
        (fparams.noDictIDFlag == 0) as i32,
    );
    if ERR_isError(rc) {
        return rc;
    }
    0
}








/// Port of `ZSTD_CCtx_setPledgedSrcSize` (`zstd_compress.c:1214`).
///
/// Note: 2^64-2 (`ZSTD_CONTENTSIZE_ERROR`) is not a size, and is rejected
/// with an error. It is reserved in the Frame_Content_Size field, like
/// `ZSTD_CONTENTSIZE_UNKNOWN`.
pub fn ZSTD_CCtx_setPledgedSrcSize(cctx: &mut ZSTD_CCtx, pledgedSrcSize: u64) -> usize {
    if cctx.streamStage != ZSTD_cStreamStage::zcss_init {
        return ERROR(ErrorCode::StageWrong);
    }
    /* ZSTD_CONTENTSIZE_ERROR is not a size: it is not a valid Frame_Content_Size */
    if pledgedSrcSize == crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_ERROR {
        // pledgedSrcSize of 2^64-2 is not allowed
        return ERROR(ErrorCode::ParameterOutOfBound);
    }
    cctx.pledgedSrcSizePlusOne = pledgedSrcSize.wrapping_add(1);
    0
}























/// Port of `ZSTD_registerSequenceProducer` (`zstd_compress.c:8346`).
/// Stores the opaque callback/state pair on `requestedParams`.
pub fn ZSTD_registerSequenceProducer(
    zc: &mut ZSTD_CCtx,
    extSeqProdState: usize,
    extSeqProdFunc: Option<ZSTD_sequenceProducer_F>,
) {
    ZSTD_CCtxParams_registerSequenceProducer(
        &mut zc.requestedParams,
        extSeqProdState,
        extSeqProdFunc,
    );
}

/// Port of `ZSTD_CCtxParams_registerSequenceProducer`
/// (`zstd_compress.c:8357`). Stores the opaque callback/state pair for
/// later init-time propagation through `requestedParams`/`appliedParams`.
pub fn ZSTD_CCtxParams_registerSequenceProducer(
    params: &mut ZSTD_CCtx_params,
    extSeqProdState: usize,
    extSeqProdFunc: Option<ZSTD_sequenceProducer_F>,
) {
    if extSeqProdFunc.is_some() {
        params.extSeqProdState = extSeqProdState;
        params.extSeqProdFunc = extSeqProdFunc;
    } else {
        params.extSeqProdState = 0;
        params.extSeqProdFunc = None;
    }
}









/// Port of `ZSTD_compressSequencesAndLiterals_internal` (`zstd_compress.c:8005`).
/// Block-by-block compresses caller-supplied `(inSeqs, literals)` into `dst`.
/// Unlike the `_internal` sequence-only path, the original source is not
/// available — so the function cannot fall back to raw / RLE blocks and
/// errors with `cannotProduce_uncompressedBlock` if entropy compression
/// fails.
fn ZSTD_compressSequencesAndLiterals_internal(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    inSeqs: &[ZSTD_Sequence],
    literals: &[u8],
    srcSize: usize,
) -> usize {
    let mut remaining = srcSize;
    let mut cSize = 0usize;
    let mut op = 0usize;
    let mut seqs = inSeqs;
    let mut lits = literals;
    let repcodeResolution = cctx.appliedParams.searchForExternalRepcodes
        == crate::compress::zstd_ldm::ZSTD_ParamSwitch_e::ZSTD_ps_enable;

    if seqs.is_empty() {
        return ERROR(ErrorCode::ExternalSequencesInvalid);
    }
    if seqs.len() == 1 && seqs[0].litLength == 0 {
        if dst.len() < ZSTD_blockHeaderSize {
            return ERROR(ErrorCode::DstSizeTooSmall);
        }
        MEM_writeLE24(&mut dst[op..], 1);
        op += ZSTD_blockHeaderSize;
        cSize += ZSTD_blockHeaderSize;
    }

    while !seqs.is_empty() {
        let block = ZSTD_get1BlockSummary(seqs);
        if ERR_isError(block.nbSequences) {
            return block.nbSequences;
        }
        let lastBlock = (block.nbSequences == seqs.len()) as u32;
        if block.litSize > lits.len() {
            return ERROR(ErrorCode::ExternalSequencesInvalid);
        }
        if block.blockSize > cctx.blockSizeMax {
            return ERROR(ErrorCode::ExternalSequencesInvalid);
        }
        let block_literals = &lits[..block.litSize];
        let Some(seqStore) = ZSTD_getOrCreateSeqStore(&mut cctx.seqStore) else {
            return ERROR(ErrorCode::MemoryAllocation);
        };
        seqStore.reset();

        let conversionStatus =
            ZSTD_convertBlockSequences(cctx, &seqs[..block.nbSequences], repcodeResolution);
        if ERR_isError(conversionStatus) {
            return conversionStatus;
        }
        seqs = &seqs[block.nbSequences..];
        lits = &lits[block_literals.len()..];
        remaining = remaining.wrapping_sub(block.blockSize);

        if dst.len() - op < ZSTD_blockHeaderSize {
            return ERROR(ErrorCode::DstSizeTooSmall);
        }
        let bmi2 = ZSTD_CCtx_get_bmi2(cctx);
        let compressedSeqsSize = {
            let seqStore = cctx.seqStore.as_mut().unwrap();
            let disableLiteralCompression = ZSTD_literalsCompressionIsDisabled(
                cctx.appliedParams.literalCompressionMode,
                cctx.appliedParams.cParams.strategy,
                cctx.appliedParams.cParams.targetLength,
            ) as i32;
            ZSTD_entropyCompressSeqStore_internal_wksp_precomputed_codes(
                &mut dst[op + ZSTD_blockHeaderSize..],
                seqStore,
                &cctx.prevEntropy,
                &mut cctx.nextEntropy,
                cctx.appliedParams.cParams.strategy,
                disableLiteralCompression,
                bmi2,
                None,
                Some(block_literals),
                &mut cctx.entropyScratch.seqCountWorkspace,
                &mut cctx.entropyScratch.seqEntropyWorkspace,
                &mut cctx.entropyScratch.seqHistWorkspace,
            )
        };
        if ERR_isError(compressedSeqsSize) {
            return compressedSeqsSize;
        }
        let compressedSeqsSize = if compressedSeqsSize > cctx.blockSizeMax {
            0
        } else {
            compressedSeqsSize
        };
        if compressedSeqsSize == 0 {
            return ERROR(ErrorCode::CannotProduceUncompressedBlock);
        }

        ZSTD_blockState_confirmRepcodesAndEntropyTables(cctx);
        if cctx.prevEntropy.fse.offcode_repeatMode == FSE_repeat::FSE_repeat_valid {
            cctx.prevEntropy.fse.offcode_repeatMode = FSE_repeat::FSE_repeat_check;
        }
        let cBlockHeader = lastBlock
            .wrapping_add(
                (crate::decompress::zstd_decompress_block::blockType_e::bt_compressed as u32) << 1,
            )
            .wrapping_add((compressedSeqsSize as u32) << 3);
        MEM_writeLE24(&mut dst[op..], cBlockHeader);
        let cBlockSize = ZSTD_blockHeaderSize + compressedSeqsSize;
        cSize += cBlockSize;
        op += cBlockSize;
        cctx.isFirstBlock = 0;

        if lastBlock != 0 {
            break;
        }
    }

    if !lits.is_empty() {
        return ERROR(ErrorCode::ExternalSequencesInvalid);
    }
    if remaining != 0 {
        return ERROR(ErrorCode::ExternalSequencesInvalid);
    }
    cSize
}

/// Port of `ZSTD_compressSequencesAndLiterals` (`zstd_compress.c:8112`).
/// Compresses an externally-prepared `(inSeqs, literals)` pair into a
/// complete zstd frame. Requires explicit block delimiters and disables
/// sequence validation; rejects with an error otherwise. `litCapacity`
/// must be at least 8 bytes larger than `literals.len()`, matching the
/// upstream C API check. Each block must regenerate at most
/// `ZSTD_BLOCKSIZE_MAX` bytes (less with a smaller window or
/// `ZSTD_c_maxBlockSize`); a larger block generates an error.
pub fn ZSTD_compressSequencesAndLiterals(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    inSeqs: &[ZSTD_Sequence],
    literals: &[u8],
    litCapacity: usize,
    decompressedSize: usize,
) -> usize {
    let mut op = 0usize;
    let mut cSize = 0usize;

    // Upstream reads up to 8 bytes past the literals (wildcopy); the Rust
    // port reads only `literals`, but keeps upstream's capacity contract.
    if litCapacity < literals.len() || litCapacity - literals.len() < 8 {
        return ERROR(ErrorCode::WorkSpaceTooSmall);
    }
    let rc = ZSTD_CCtx_init_compressStream2(cctx, ZSTD_EndDirective::ZSTD_e_end, decompressedSize);
    if ERR_isError(rc) {
        return rc;
    }
    // Rust: inputs above the multi-threading threshold make
    // `ZSTD_CCtx_init_compressStream2` set up the MT context, which the
    // sequence compressor below does not use; upstream then compresses
    // with single-threaded state that was never reset and emits a corrupt
    // frame.
    #[cfg(feature = "mt")]
    if cctx.appliedParams.nbWorkers > 0 {
        ZSTD_CCtx_reset(cctx, ZSTD_ResetDirective::ZSTD_reset_session_only);
        return ERROR(ErrorCode::ParameterUnsupported);
    }
    if cctx.appliedParams.blockDelimiters == ZSTD_SequenceFormat_e::ZSTD_sf_noBlockDelimiters {
        return ERROR(ErrorCode::FrameParameterUnsupported);
    }
    if cctx.appliedParams.validateSequences != 0 {
        return ERROR(ErrorCode::ParameterUnsupported);
    }
    if cctx.appliedParams.fParams.checksumFlag != 0 {
        return ERROR(ErrorCode::FrameParameterUnsupported);
    }

    let frameHeaderSize = ZSTD_writeFrameHeader_advanced(
        &mut dst[op..],
        &cctx.appliedParams.fParams,
        cctx.appliedParams.cParams.windowLog,
        decompressedSize as u64,
        cctx.dictID,
        cctx.appliedParams.format,
    );
    if ERR_isError(frameHeaderSize) {
        return frameHeaderSize;
    }
    op += frameHeaderSize;
    cSize += frameHeaderSize;

    let cBlocksSize = ZSTD_compressSequencesAndLiterals_internal(
        cctx,
        &mut dst[op..],
        inSeqs,
        literals,
        decompressedSize,
    );
    if ERR_isError(cBlocksSize) {
        return cBlocksSize;
    }
    cSize + cBlocksSize
}

#[cfg(test)]
mod local_streaming_static_tests {
    use super::*;

    // The input is mapped zeros that are never read.
    #[cfg(all(unix, target_pointer_width = "64", not(miri)))]
    #[test]
    fn block_view_past_4GiB() {
        let (pos, size, history) = ((1usize << 32) + 5000, 300usize, 4000u32);
        let buf = vec![0u8; pos + size];
        // overflow correction has moved the base: `base + 50_000` is the block
        let mut w = crate::compress::match_state::ZSTD_window_t {
            base_offset: 50_000u32.wrapping_sub(pos as u32),
            dictLimit: 50_000 - history,
            lowLimit: 50_000 - history,
            ..Default::default()
        };
        let before = w;
        let view = ZSTD_blockView_enter(&mut w, &ZSTD_src::input(&buf, pos, size)).unwrap();
        assert_eq!(view.istart, history as usize);
        assert_eq!(view.window.len(), history as usize + size);
        assert_eq!(view.window.as_ptr(), buf[pos - history as usize..].as_ptr());
        ZSTD_blockView_exit(&mut w, &view);
        assert_eq!(w.base_offset, before.base_offset);
    }

    #[test]
    fn compress_stream_returns_next_input_size_hint() {
        let mut cctx = ZSTD_CCtx::default();
        assert_eq!(ZSTD_initCStream(&mut cctx, 1), 0);

        let input = b"small streaming payload";
        let mut input_pos = 0usize;
        let mut output = [];
        let mut output_pos = 0usize;
        let hint = ZSTD_compressStream(
            &mut cctx,
            &mut output,
            &mut output_pos,
            input,
            &mut input_pos,
        );

        assert_eq!(input_pos, input.len());
        assert_eq!(output_pos, 0);
        assert_eq!(hint, ZSTD_nextInputSizeHint_MTorST(&cctx));
        assert!(!ERR_isError(hint));
    }

    #[test]
    fn init_static_cctx_rejects_exact_struct_size_workspace() {
        let cctx_size = core::mem::size_of::<ZSTD_CCtx>();
        let mut workspace = vec![0u8; cctx_size + 8];
        let base = workspace.as_mut_ptr() as usize;
        let offset = (8 - (base & 7)) & 7;
        let exact = &mut workspace[offset..offset + cctx_size];

        assert!(ZSTD_initStaticCCtx(exact).is_none());
    }

    #[test]
    fn init_static_cctx_rejects_workspace_below_static_header_reserve() {
        let cctx_size = core::mem::size_of::<ZSTD_CCtx>();
        let min_static = ZSTD_minStaticCCtxSize();
        let workspace_len = min_static - 1;
        let mut workspace = vec![0u64; workspace_len.div_ceil(core::mem::size_of::<u64>())];
        let bytes_len = workspace.len() * core::mem::size_of::<u64>();
        // SAFETY: test-only byte view of a live `Vec<u64>` of exactly
        // `bytes_len` bytes; u8 has no alignment or validity requirement and
        // `workspace` is not used again while the view lives.
        let bytes_all = unsafe {
            core::slice::from_raw_parts_mut(workspace.as_mut_ptr() as *mut u8, bytes_len)
        };
        let bytes = &mut bytes_all[..workspace_len];

        assert!(bytes.len() > cctx_size);
        assert!(bytes.len() < min_static);
        assert!(ZSTD_initStaticCCtx(bytes).is_none());
    }

    #[test]
    fn init_static_cctx_accepts_workspace_with_static_header_reserve() {
        let workspace_len = ZSTD_minStaticCCtxSize();
        let mut workspace = vec![0u64; workspace_len.div_ceil(core::mem::size_of::<u64>())];
        let bytes_len = workspace.len() * core::mem::size_of::<u64>();
        // SAFETY: test-only byte view of a live `Vec<u64>` of exactly
        // `bytes_len` bytes; u8 has no alignment or validity requirement and
        // `workspace` is not used again while the view lives.
        let bytes_all = unsafe {
            core::slice::from_raw_parts_mut(workspace.as_mut_ptr() as *mut u8, bytes_len)
        };
        let bytes = &mut bytes_all[..workspace_len];

        let cctx = ZSTD_initStaticCCtx(bytes).expect("static cctx with static reserve");
        assert_eq!(cctx.staticSize, workspace_len);
    }

    #[test]
    fn static_cctx_load_dictionary_by_copy_rejects_internal_allocation() {
        use crate::decompress::zstd_ddict::{ZSTD_dictContentType_e, ZSTD_dictLoadMethod_e};

        let workspace_len = ZSTD_minStaticCCtxSize();
        let mut workspace = vec![0u64; workspace_len.div_ceil(core::mem::size_of::<u64>())];
        let bytes_len = workspace.len() * core::mem::size_of::<u64>();
        // SAFETY: test-only byte view of a live `Vec<u64>` of exactly
        // `bytes_len` bytes; u8 has no alignment or validity requirement and
        // `workspace` is not used again while the view lives.
        let bytes_all = unsafe {
            core::slice::from_raw_parts_mut(workspace.as_mut_ptr() as *mut u8, bytes_len)
        };
        let bytes = &mut bytes_all[..workspace_len];
        let cctx = ZSTD_initStaticCCtx(bytes).expect("static cctx");

        let dict = b"non-empty dictionary bytes";
        let by_copy = ZSTD_CCtx_loadDictionary_advanced(
            cctx,
            dict,
            ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
            ZSTD_dictContentType_e::ZSTD_dct_auto,
        );
        assert_eq!(by_copy, ERROR(ErrorCode::MemoryAllocation));

        let by_ref = ZSTD_CCtx_loadDictionary_advanced(
            cctx,
            dict,
            ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef,
            ZSTD_dictContentType_e::ZSTD_dct_auto,
        );
        assert_eq!(by_ref, 0);
    }

    #[test]
    fn init_static_cctx_rejects_bad_alignment() {
        let min_static = ZSTD_minStaticCCtxSize();
        let mut workspace = vec![0u8; min_static + 16];
        let base = workspace.as_mut_ptr() as usize;
        let aligned_offset = (8 - (base & 7)) & 7;
        let misaligned_offset = if aligned_offset == 0 { 1 } else { 0 };
        let misaligned = &mut workspace[misaligned_offset..misaligned_offset + min_static];

        assert_ne!((misaligned.as_mut_ptr() as usize) & 7, 0);
        assert!(ZSTD_initStaticCCtx(misaligned).is_none());
    }

    #[test]
    fn compress_sequences_and_literals_requires_literal_capacity_margin() {
        let mut cctx = ZSTD_CCtx::default();
        cctx.requestedParams.blockDelimiters =
            ZSTD_SequenceFormat_e::ZSTD_sf_explicitBlockDelimiters;
        let seqs = [ZSTD_Sequence {
            offset: 0,
            litLength: 1,
            matchLength: 0,
            rep: 0,
        }];
        let literals = b"x";
        let mut dst = vec![0u8; 128];

        let rc = ZSTD_compressSequencesAndLiterals(
            &mut cctx,
            &mut dst,
            &seqs,
            literals,
            literals.len(),
            literals.len(),
        );
        assert_eq!(rc, ERROR(ErrorCode::WorkSpaceTooSmall));

        let rc = ZSTD_compressSequencesAndLiterals(
            &mut cctx,
            &mut dst,
            &seqs,
            literals,
            literals.len() + 8,
            literals.len(),
        );
        assert_ne!(rc, ERROR(ErrorCode::WorkSpaceTooSmall));
    }

    #[test]
    fn compress_sequences_and_literals_internal_overlong_block_total_checked_last() {
        let mut cctx = ZSTD_CCtx::default();
        let seqs = [ZSTD_Sequence {
            offset: 0,
            litLength: 2,
            matchLength: 0,
            rep: 0,
        }];
        let literals = b"xx";
        let mut dst = vec![0u8; 128];
        // The 2-byte block passes the block-size check (upstream S26), but
        // its compressed form does not fit.
        cctx.blockSizeMax = 2;

        let rc =
            ZSTD_compressSequencesAndLiterals_internal(&mut cctx, &mut dst, &seqs, literals, 1);

        // As upstream: the block total is compared with srcSize only after
        // the blocks; here the block fails first.
        assert_eq!(rc, ERROR(ErrorCode::CannotProduceUncompressedBlock));
    }

    /// S186/S187: `ZSTD_validateSequence` takes the raw offset, rejects a
    /// zero offset, and caps the dictionary bound at `u32::MAX - 3`.
    #[test]
    fn S187_validate_sequence_rejects_zero_offset_and_caps_the_bound() {
        let bad = ERROR(ErrorCode::ExternalSequencesInvalid);
        // Before S186 the offBase of a repcode (1) passed at posInSrc 0.
        assert_eq!(ZSTD_validateSequence(1, 3, 3, 0, 10, 0, false), bad);
        assert_eq!(ZSTD_validateSequence(0, 3, 3, 0, 10, 0, false), bad);
        assert_eq!(ZSTD_validateSequence(0, 3, 3, 100, 10, 0, false), bad);
        assert_eq!(ZSTD_validateSequence(100, 3, 3, 100, 10, 0, false), 0);
        assert_eq!(ZSTD_validateSequence(101, 3, 3, 100, 10, 0, false), bad);
        // Past the window, the window size is the bound.
        assert_eq!(ZSTD_validateSequence(1024, 3, 3, 2000, 10, 0, false), 0);
        assert_eq!(ZSTD_validateSequence(1025, 3, 3, 2000, 10, 1 << 20, false), bad);
        // A dictionary bound beyond u32 is capped at u32::MAX - ZSTD_REP_NUM.
        let huge = u32::MAX as usize;
        assert_eq!(ZSTD_validateSequence(0xFFFF_FFFC, 3, 3, 10, 31, huge, false), 0);
        for off in [0xFFFF_FFFDu32, 0xFFFF_FFFE, 0xFFFF_FFFF] {
            assert_eq!(ZSTD_validateSequence(off, 3, 3, 10, 31, huge, false), bad);
        }
    }

    #[test]
    fn ldm_cparams_derivation_uses_embedded_ldm_enable() {
        use crate::compress::zstd_ldm::{ZSTD_ParamSwitch_e, ZSTD_LDM_DEFAULT_WINDOW_LOG};
        use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;

        let mut params = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init(&mut params, 1);
        params.ldmParams.enableLdm = ZSTD_ParamSwitch_e::ZSTD_ps_enable;

        let cparams = ZSTD_getCParamsFromCCtxParams(
            &params,
            ZSTD_CONTENTSIZE_UNKNOWN,
            0,
            ZSTD_CParamMode_e::ZSTD_cpm_unknown,
        );

        assert_eq!(cparams.windowLog, ZSTD_LDM_DEFAULT_WINDOW_LOG);
    }

    #[test]
    fn cctx_set_parameter_returns_upstream_set_values() {
        let mut cctx = ZSTD_CCtx::default();
        assert_eq!(
            ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, 0),
            ZSTD_CLEVEL_DEFAULT as usize
        );
        assert_eq!(
            ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, -5),
            0
        );
        assert_eq!(
            ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_stableInBuffer, 1),
            1
        );
        assert_eq!(
            ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_targetCBlockSize, 1),
            ZSTD_TARGETCBLOCKSIZE_MIN as usize
        );
        assert_eq!(
            ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_forceAttachDict, 3),
            3
        );
    }

    #[test]
    fn cctx_params_set_parameter_returns_upstream_set_values() {
        let mut params = ZSTD_CCtx_params::default();
        assert_eq!(
            ZSTD_CCtxParams_setParameter(
                &mut params,
                ZSTD_cParameter::ZSTD_c_compressionLevel,
                9999,
            ),
            ZSTD_maxCLevel() as usize
        );
        assert_eq!(
            ZSTD_CCtxParams_setParameter(&mut params, ZSTD_cParameter::ZSTD_c_checksumFlag, 1),
            1
        );
        assert_eq!(
            ZSTD_CCtxParams_setParameter(&mut params, ZSTD_cParameter::ZSTD_c_dictIDFlag, 0),
            0
        );
        assert_eq!(
            ZSTD_CCtxParams_setParameter(
                &mut params,
                ZSTD_cParameter::ZSTD_c_enableLongDistanceMatching,
                2,
            ),
            2
        );
    }

    #[cfg(not(feature = "mt"))]
    #[test]
    fn non_mt_nbworkers_setter_returns_parameter_unsupported() {
        use crate::common::error::ERR_getErrorCode;

        let mut cctx = ZSTD_CCtx::default();
        let rc = ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_nbWorkers, 1);
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::ParameterUnsupported);

        let mut params = ZSTD_CCtx_params::default();
        let rc = ZSTD_CCtxParams_setParameter(&mut params, ZSTD_cParameter::ZSTD_c_nbWorkers, 1);
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::ParameterUnsupported);
    }

    #[test]
    fn flush_stream_emits_staged_input_as_non_final_blocks() {
        use crate::decompress::zstd_decompress::ZSTD_decompress;

        let first = b"flush should emit this staged input ".repeat(32);
        let second = b"and end should append the final tail ".repeat(19);
        let mut expected = Vec::new();
        expected.extend_from_slice(&first);
        expected.extend_from_slice(&second);

        let mut cctx = ZSTD_CCtx::default();
        assert_eq!(ZSTD_initCStream(&mut cctx, 1), 0);

        let mut dst = vec![0u8; ZSTD_compressBound(expected.len()).max(128)];
        let mut dp = 0usize;
        let mut ip = 0usize;
        let rc = ZSTD_compressStream(&mut cctx, &mut dst, &mut dp, &first, &mut ip);
        assert!(!ERR_isError(rc), "compressStream errored: {rc:#x}");
        assert_eq!(ip, first.len());
        assert_eq!(dp, 0);

        let rc = ZSTD_flushStream(&mut cctx, &mut dst, &mut dp);
        assert!(!ERR_isError(rc), "flushStream errored: {rc:#x}");
        assert_eq!(rc, 0);
        assert!(dp > 0, "flushStream must emit staged frame bytes");

        let mut ip2 = 0usize;
        let rc = ZSTD_compressStream(&mut cctx, &mut dst, &mut dp, &second, &mut ip2);
        assert!(!ERR_isError(rc), "second compressStream errored: {rc:#x}");
        assert_eq!(ip2, second.len());
        loop {
            let rc = ZSTD_endStream(&mut cctx, &mut dst, &mut dp);
            assert!(!ERR_isError(rc), "endStream errored: {rc:#x}");
            if rc == 0 {
                break;
            }
            if dp == dst.len() {
                dst.resize(dst.len() * 2, 0);
            }
        }

        let mut decoded = vec![0u8; expected.len()];
        let d = ZSTD_decompress(&mut decoded, &dst[..dp]);
        assert_eq!(d, expected.len());
        assert_eq!(decoded, expected);
    }

    #[test]
    fn pledged_unflushed_stream_matches_one_shot_last_block_flag() {
        let mut src = Vec::new();
        for i in 0..8192u32 {
            src.extend_from_slice(b"pledged stream parity payload ");
            src.extend_from_slice(&i.to_le_bytes());
            src.extend_from_slice(b" repeated enough to span several blocks\n");
        }

        let mut one_shot_ctx = ZSTD_CCtx::default();
        let rc = ZSTD_CCtx_setParameter(
            &mut one_shot_ctx,
            ZSTD_cParameter::ZSTD_c_compressionLevel,
            1,
        );
        assert!(!ERR_isError(rc));
        let rc = ZSTD_CCtx_setParameter(&mut one_shot_ctx, ZSTD_cParameter::ZSTD_c_checksumFlag, 0);
        assert!(!ERR_isError(rc));
        let rc = ZSTD_CCtx_setParameter(
            &mut one_shot_ctx,
            ZSTD_cParameter::ZSTD_c_contentSizeFlag,
            1,
        );
        assert!(!ERR_isError(rc));
        let mut one_shot = vec![0u8; ZSTD_compressBound(src.len())];
        let one_shot_size = ZSTD_compress2(&mut one_shot_ctx, &mut one_shot, &src);
        assert!(!ERR_isError(one_shot_size));
        one_shot.truncate(one_shot_size);

        let mut stream_ctx = ZSTD_CCtx::default();
        assert_eq!(ZSTD_initCStream(&mut stream_ctx, 1), 0);
        let rc = ZSTD_CCtx_setParameter(&mut stream_ctx, ZSTD_cParameter::ZSTD_c_checksumFlag, 0);
        assert!(!ERR_isError(rc));
        let rc =
            ZSTD_CCtx_setParameter(&mut stream_ctx, ZSTD_cParameter::ZSTD_c_contentSizeFlag, 1);
        assert!(!ERR_isError(rc));
        let rc = ZSTD_CCtx_setPledgedSrcSize(&mut stream_ctx, src.len() as u64);
        assert!(!ERR_isError(rc));

        let mut streamed = vec![0u8; ZSTD_compressBound(src.len())];
        let mut dp = 0usize;
        for chunk in src.chunks(97_123) {
            let mut ip = 0usize;
            let rc = ZSTD_compressStream(&mut stream_ctx, &mut streamed, &mut dp, chunk, &mut ip);
            assert!(!ERR_isError(rc), "compressStream errored: {rc:#x}");
            assert_eq!(ip, chunk.len());
        }
        loop {
            let rc = ZSTD_endStream(&mut stream_ctx, &mut streamed, &mut dp);
            assert!(!ERR_isError(rc), "endStream errored: {rc:#x}");
            if rc == 0 {
                break;
            }
            if dp == streamed.len() {
                streamed.resize(streamed.len() * 2, 0);
            }
        }
        streamed.truncate(dp);

        assert_eq!(streamed, one_shot);
    }

    #[test]
    fn unpledged_multi_call_stream_omits_frame_content_size() {
        use crate::decompress::zstd_decompress::{
            ZSTD_decompress, ZSTD_getFrameContentSize, ZSTD_CONTENTSIZE_UNKNOWN,
        };

        let first = b"unpledged first chunk ".repeat(17);
        let second = b"unpledged second chunk ".repeat(23);
        let mut expected = Vec::new();
        expected.extend_from_slice(&first);
        expected.extend_from_slice(&second);

        let mut cctx = ZSTD_CCtx::default();
        assert_eq!(ZSTD_initCStream(&mut cctx, 1), 0);

        let mut dst = vec![0u8; ZSTD_compressBound(expected.len()).max(128)];
        let mut dp = 0usize;
        let mut ip = 0usize;
        let rc = ZSTD_compressStream(&mut cctx, &mut dst, &mut dp, &first, &mut ip);
        assert!(!ERR_isError(rc), "first compressStream errored: {rc:#x}");
        let mut ip2 = 0usize;
        let rc = ZSTD_compressStream(&mut cctx, &mut dst, &mut dp, &second, &mut ip2);
        assert!(!ERR_isError(rc), "second compressStream errored: {rc:#x}");
        loop {
            let rc = ZSTD_endStream(&mut cctx, &mut dst, &mut dp);
            assert!(!ERR_isError(rc), "endStream errored: {rc:#x}");
            if rc == 0 {
                break;
            }
            if dp == dst.len() {
                dst.resize(dst.len() * 2, 0);
            }
        }

        assert_eq!(
            ZSTD_getFrameContentSize(&dst[..dp]),
            ZSTD_CONTENTSIZE_UNKNOWN
        );
        let mut decoded = vec![0u8; expected.len()];
        let d = ZSTD_decompress(&mut decoded, &dst[..dp]);
        assert_eq!(d, expected.len());
        assert_eq!(decoded, expected);
    }

}

#[cfg(test)]
#[path = "zstd_compress_tests.rs"]
mod tests;
