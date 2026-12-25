//! Translation of `lib/compress/zstdmt_compress.c`. Multi-threaded
//! compression. Behind the `mt` feature.
//!
//! The current port executes jobs on a reusable worker pool and keeps
//! the serial orchestration state that upstream uses to prepare work
//! for those workers. Job creation, buffer-pool handoff, worker CCtx
//! reuse, round-buffer sizing, and completion cleanup follow the
//! upstream lifecycle shape.

#![allow(clippy::field_reassign_with_default)]

use crate::common::bits::ZSTD_highbit32;
use crate::common::pool::{
    POOL_add, POOL_ctx, POOL_free, POOL_resize, POOL_sizeof, POOL_tryAdd, ZSTD_createThreadPool,
};
use crate::common::xxhash::XXH64_state_t;
use crate::compress::zstd_compress::ZSTD_customMem_validate;
use crate::compress::zstd_compress::ZSTD_WINDOWLOG_MAX;
use crate::compress::zstd_compress::{
    ZSTD_CCtx, ZSTD_CCtxParams_init, ZSTD_CCtx_params, ZSTD_CCtx_trace, ZSTD_CParamMode_e,
    ZSTD_EndDirective, ZSTD_compressBegin_advanced_internal, ZSTD_compressBound,
    ZSTD_compressContinue_public, ZSTD_compressEnd_public, ZSTD_createCCtx_advanced,
    ZSTD_customMem, ZSTD_cycleLog, ZSTD_frameProgression, ZSTD_getCParamsFromCCtxParams,
    ZSTD_invalidateRepCodes, ZSTD_sizeof_CCtx,
    ZSTD_writeLastEmptyBlock, ZSTD_CLEVEL_DEFAULT,
};
use crate::compress::zstd_hashes::{
    ZSTD_rollingHash_append, ZSTD_rollingHash_compute, ZSTD_rollingHash_primePower,
    ZSTD_rollingHash_rotate,
};
use crate::compress::zstd_ldm::{
    ldmParams_t, ldmState_t, rawSeq, RawSeqStore_t, ZSTD_ParamSwitch_e, ZSTD_ldm_adjustParameters,
    ZSTD_ldm_fillHashTable, ZSTD_ldm_generateSequences, ZSTD_ldm_getMaxNbSeq,
};
use crate::decompress::zstd_ddict::ZSTD_dictContentType_e;
use crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX;
use core::marker::PhantomData;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

#[cfg(target_pointer_width = "32")]
pub const ZSTDMT_JOBLOG_MAX: u32 = 28;
#[cfg(not(target_pointer_width = "32"))]
pub const ZSTDMT_JOBLOG_MAX: u32 = 30;
#[cfg(target_pointer_width = "32")]
pub const ZSTDMT_NBWORKERS_MAX: u32 = 64;
#[cfg(not(target_pointer_width = "32"))]
pub const ZSTDMT_NBWORKERS_MAX: u32 = 256;
pub const ZSTDMT_JOBSIZE_MIN: usize = 512 * 1024;
pub const ZSTDMT_JOBSIZE_MAX: usize = 1 << ZSTDMT_JOBLOG_MAX;
pub const RSYNC_LENGTH: usize = 32;
pub const RSYNC_MIN_BLOCK_SIZE: usize = ZSTD_BLOCKSIZE_MAX;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Range {
    pub start: usize,
    pub size: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SyncPoint {
    pub toLoad: usize,
    pub flush: i32,
}

// The `Range`/`Buffer` fields below are raw address views into buffers
// owned by the MT context; `range_as_slice` dereferences them. They are
// private so only this module (which maintains their lifetime invariant)
// can create or change them.
#[derive(Debug, Clone, Default)]
pub struct InBuff_t {
    prefix: Range,
    prefixInRoundBuffer: bool,
    buffer: Buffer,
    pub filled: usize,
}

#[derive(Debug, Clone, Default)]
pub struct RoundBuff_t {
    buffer: Buffer,
    pub capacity: usize,
    pub pos: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RSyncState_t {
    pub hash: u64,
    pub hitMask: u64,
    pub primePower: u64,
}

#[derive(Debug, Clone, Default)]
pub struct SerialState {
    pub nextJobID: u32,
    pub params: ZSTD_CCtx_params,
    pub ldmState: Option<ldmState_t>,
    /// Rust: copy of the raw-content dictionary the LDM window starts
    /// with (upstream keeps a pointer to the caller's dictionary). Window
    /// memory tag `ZSTDMT_SERIAL_DICT_MEM`.
    pub ldmDict: Vec<u8>,
}

/// Window memory tag of `SerialState::ldmDict`.
const ZSTDMT_SERIAL_DICT_MEM: crate::compress::match_state::ZSTD_winMem =
    crate::compress::match_state::ZSTD_winMem::Owned(0);

#[derive(Debug, Clone, Default)]
pub struct ZSTDMT_jobDescription {
    pub consumed: usize,
    pub cSize: usize,
    pub dstBuff: Buffer,
    srcBuff: Buffer,
    prefix: Range,
    // Both ranges share the round buffer. The worker keeps this after dispatch
    // detaches the source buffer from its copy of the job.
    prefixInRoundBuffer: bool,
    src: Range,
    pub jobID: u32,
    pub firstJob: u32,
    pub lastJob: u32,
    pub dstFlushed: usize,
    pub frameChecksumNeeded: u32,
    pub params: ZSTD_CCtx_params,
    /// Set for the first job only.
    pub cdict: Option<crate::compress::zstd_compress::ZSTD_CDict>,
    pub fullFrameSize: u64,
    pub rawSeqStore: RawSeqStore_t,
}

impl ZSTDMT_jobDescription {
    fn has_contiguous_prefix(&self) -> bool {
        self.prefixInRoundBuffer && self.prefix.end() == self.src.start
    }
}

impl Buffer {
    #[inline]
    fn from_vec(data: Vec<u8>) -> Self {
        Self {
            data,
            view: Range::default(),
        }
    }

    fn try_grow(&mut self, size: usize) -> bool {
        crate::compress::zstd_compress::ZSTD_growZeroed(&mut self.data, size)
    }

    #[inline]
    fn borrowed(start: usize, size: usize) -> Self {
        Self {
            data: Vec::new(),
            view: Range { start, size },
        }
    }

    #[inline]
    fn is_borrowed(&self) -> bool {
        self.view.start != 0 || self.view.size != 0
    }

    #[inline]
    pub fn start(&self) -> usize {
        if self.is_borrowed() {
            self.view.start
        } else {
            self.data.as_ptr() as usize
        }
    }
}

impl Range {
    #[inline]
    pub fn end(&self) -> usize {
        self.start + self.size
    }
}

/// Pointer-view adapter for upstream MT `Range { start, size }`
/// buffers. Returns an empty slice when `range.size == 0`.
///
/// # Safety
///
/// When `range.size != 0`, `range.start..range.end()` must be readable
/// bytes of one live allocation (in practice the round buffer, the raw
/// prefix dictionary `prefixDict`, or a job's owned `srcBuff`), and those
/// bytes must not be written for the lifetime `'a` the caller picks. In
/// the MT context this holds from the moment a range is created until the
/// job that uses it is joined (`ZSTDMT_joinPendingJob`): the owners are
/// only freed, reallocated or rewritten after `ZSTDMT_waitForAllJobsCompleted`
/// or, for round-buffer space, once `ZSTDMT_getInputDataInUse` no longer
/// protects it.
#[inline]
unsafe fn range_as_slice<'a>(range: Range) -> &'a [u8] {
    if range.size == 0 {
        &[]
    } else {
        // SAFETY: the caller guarantees the range is live and unwritten for
        // `'a` (see `# Safety`); `size != 0` so `start` is non-null.
        unsafe { core::slice::from_raw_parts(range.start as *const u8, range.size) }
    }
}

#[inline]
fn ZSTDMT_inBuffFilledSlice(mtctx: &ZSTDMT_CCtx) -> &[u8] {
    let filled = mtctx.inBuff.filled.min(mtctx.inBuff.buffer.capacity());
    if filled == 0 {
        &[]
    } else if mtctx.inBuff.buffer.is_borrowed() {
        // SAFETY: a borrowed `inBuff.buffer` is only created by
        // `ZSTDMT_tryGetInputRange`, as a window of the current round buffer
        // that lies inside `roundBuff.capacity <= roundBuff.buffer.data.len()`.
        // `filled <= capacity()` (the view size). The round buffer is only
        // replaced in `ZSTDMT_initCStream_internal`/`ZSTDMT_freeCCtx`, which
        // first reset `inBuff.buffer`. The bytes belong to the input being
        // gathered, so no job reads or writes them yet, and `&mtctx` keeps
        // the main thread from writing them while the slice lives.
        unsafe {
            range_as_slice(Range {
                start: mtctx.inBuff.buffer.start(),
                size: filled,
            })
        }
    } else {
        &mtctx.inBuff.buffer.data[..filled]
    }
}

#[inline]
fn ZSTDMT_roundBufferOffset(roundBuff: &RoundBuff_t, start: usize, size: usize) -> Option<usize> {
    let base = roundBuff.buffer.start();
    let end = start.checked_add(size)?;
    let rel = start.checked_sub(base)?;
    if end <= base.checked_add(roundBuff.buffer.data.len())? {
        Some(rel)
    } else {
        None
    }
}

fn ZSTDMT_copyToInputBuffer(mtctx: &mut ZSTDMT_CCtx, src: &[u8]) -> bool {
    let filled = mtctx.inBuff.filled;
    if mtctx.inBuff.buffer.is_borrowed() {
        let Some(offset) = ZSTDMT_roundBufferOffset(
            &mtctx.roundBuff,
            mtctx.inBuff.buffer.start(),
            filled + src.len(),
        ) else {
            return false;
        };
        let dst_start = offset + filled;
        let dst_end = dst_start + src.len();
        let data = &mut mtctx.roundBuff.buffer.data;
        assert!(dst_start <= dst_end && dst_end <= data.len());
        // SAFETY: the range is in bounds (checked above) and `src` is a
        // caller slice, not part of the round buffer. Writing through
        // `Vec::as_mut_ptr` avoids a `&mut [u8]` over the whole buffer,
        // which would conflict with workers reading other parts of it.
        // No worker reads these bytes: they lie inside `inBuff.buffer`
        // (`to_load <= targetSectionSize - filled`, the view's size), which
        // `ZSTDMT_tryGetInputRange` checked against
        // `ZSTDMT_getInputDataInUse` and which no job references yet.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), data.as_mut_ptr().add(dst_start), src.len());
        }
    } else {
        if mtctx.inBuff.buffer.data.len() < filled + src.len() {
            mtctx.inBuff.buffer.data.resize(filled + src.len(), 0);
        }
        mtctx.inBuff.buffer.data[filled..filled + src.len()].copy_from_slice(src);
    }
    true
}

pub struct ZSTDMT_CCtx {
    _priv: PhantomData<()>,
    jobs: Vec<ZSTDMT_jobDescription>,
    pub threadPool: Option<Box<POOL_ctx>>,
    pub threadPoolRef: Option<POOL_ctx>,
    pub rayonThreadPoolRef: Option<std::sync::Arc<rayon::ThreadPool>>,
    jobReceivers: Vec<Option<Mutex<ZSTDMT_jobCompletion>>>,
    pub bufPool: Option<Box<ZSTDMT_bufferPool>>,
    pub cctxPool: Option<Box<ZSTDMT_CCtxPool>>,
    pub seqPool: Option<Box<ZSTDMT_seqPool>>,
    pub params: ZSTD_CCtx_params,
    pub targetSectionSize: usize,
    pub targetPrefixSize: usize,
    pub jobReady: u32,
    inBuff: InBuff_t,
    roundBuff: RoundBuff_t,
    pub serial: SerialState,
    pub rsync: RSyncState_t,
    pub jobIDMask: u32,
    pub doneJobID: u32,
    pub nextJobID: u32,
    pub frameEnded: u32,
    pub allJobsCompleted: u32,
    pub frameContentSize: u64,
    pub consumed: u64,
    pub produced: u64,
    pub xxhState: XXH64_state_t,
    pub cMem: ZSTD_customMem,
    pub cdictLocal: Option<crate::compress::zstd_compress::ZSTD_CDict>,
    pub cdict: Option<crate::compress::zstd_compress::ZSTD_CDict>,
    /// Rust: copy of a raw-content dictionary used as the first job's
    /// prefix (`inBuff.prefix` points into it; upstream points at the
    /// caller's dictionary, which must outlive the frame).
    prefixDict: Vec<u8>,
}

// Jobs borrow the round buffer. Join them before any fields are dropped, even
// when callers use ordinary Drop instead of the C-style free function.
impl Drop for ZSTDMT_CCtx {
    fn drop(&mut self) {
        ZSTDMT_waitForAllJobsCompleted(self);
    }
}

impl Default for ZSTDMT_CCtx {
    fn default() -> Self {
        Self {
            _priv: PhantomData,
            jobs: Vec::new(),
            threadPool: None,
            threadPoolRef: None,
            rayonThreadPoolRef: None,
            jobReceivers: Vec::new(),
            bufPool: None,
            cctxPool: None,
            seqPool: None,
            params: ZSTD_CCtx_params::default(),
            targetSectionSize: ZSTD_BLOCKSIZE_MAX,
            targetPrefixSize: 0,
            jobReady: 0,
            inBuff: InBuff_t::default(),
            roundBuff: RoundBuff_t::default(),
            serial: SerialState::default(),
            rsync: RSyncState_t::default(),
            jobIDMask: 0,
            doneJobID: 0,
            nextJobID: 0,
            frameEnded: 0,
            allJobsCompleted: 1,
            frameContentSize: 0,
            consumed: 0,
            produced: 0,
            xxhState: XXH64_state_t::default(),
            cMem: ZSTD_customMem::default(),
            cdictLocal: None,
            cdict: None,
            prefixDict: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Buffer {
    pub data: Vec<u8>,
    view: Range,
}

impl Buffer {
    #[inline]
    pub fn capacity(&self) -> usize {
        if self.is_borrowed() {
            self.view.size
        } else {
            self.data.len()
        }
    }
}

#[derive(Debug, Clone)]
pub struct ZSTDMT_bufferPool {
    pub bufferSize: usize,
    pub totalBuffers: usize,
    pub buffers: Vec<Buffer>,
    pub _cMem: ZSTD_customMem,
}

pub struct ZSTDMT_seqPool {
    sequenceCapacity: usize,
    totalBuffers: usize,
    buffers: Vec<Vec<rawSeq>>,
}

#[inline]
fn ZSTDMT_bufPoolMaxNbBuffers(nbWorkers: u32) -> u32 {
    2 * nbWorkers + 3
}

#[inline]
fn ZSTDMT_seqPoolMaxNbBuffers(nbWorkers: u32) -> u32 {
    nbWorkers
}

#[derive(Debug)]
pub struct ZSTDMT_CCtxPool {
    pub totalCCtx: usize,
    pub cctxs: Vec<Box<ZSTD_CCtx>>,
    pub _cMem: ZSTD_customMem,
}

/// Port of `GetCurrentClockTimeMicroseconds`.
///
/// Upstream uses `times(2)` / `_SC_CLK_TCK` and returns a monotonic-ish
/// process clock in microseconds for mutex-wait diagnostics. Rust's
/// `Instant` gives us the same practical property for the debug-only
/// timing callsites that will eventually use this helper.
pub fn GetCurrentClockTimeMicroseconds() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_micros() as u64
}

/// Port of `ZSTDMT_freeBufferPool`.
pub fn ZSTDMT_freeBufferPool(bufPool: Option<Box<ZSTDMT_bufferPool>>) {
    if let Some(mut bufPool) = bufPool {
        bufPool.buffers.clear();
        bufPool.buffers.shrink_to(0);
        bufPool.bufferSize = 0;
        bufPool.totalBuffers = 0;
    }
}

/// Port of `ZSTDMT_createBufferPool`.
pub fn ZSTDMT_createBufferPool(
    maxNbBuffers: u32,
    cMem: ZSTD_customMem,
) -> Option<Box<ZSTDMT_bufferPool>> {
    let mut buffers = Vec::new();
    buffers.try_reserve_exact(maxNbBuffers as usize).ok()?;
    crate::common::try_box(ZSTDMT_bufferPool {
        bufferSize: 64 * 1024,
        totalBuffers: maxNbBuffers as usize,
        buffers,
        _cMem: cMem,
    })
}

/// Port of `ZSTDMT_sizeof_bufferPool`.
pub fn ZSTDMT_sizeof_bufferPool(bufPool: &ZSTDMT_bufferPool) -> usize {
    core::mem::size_of::<ZSTDMT_bufferPool>()
        + bufPool.totalBuffers * core::mem::size_of::<Buffer>()
        + bufPool.buffers.iter().map(Buffer::capacity).sum::<usize>()
}

/// Port of `ZSTDMT_setBufferSize`.
pub fn ZSTDMT_setBufferSize(bufPool: &mut ZSTDMT_bufferPool, bSize: usize) {
    bufPool.bufferSize = bSize;
}

/// Port of `ZSTDMT_expandBufferPool`.
pub fn ZSTDMT_expandBufferPool(
    pool: &mut ZSTDMT_bufferPool,
    maxNbBuffers: u32,
) -> bool {
    let max = maxNbBuffers as usize;
    if max > pool.totalBuffers {
        if pool.buffers.try_reserve_exact(max - pool.buffers.len()).is_err() {
            return false;
        }
        pool.totalBuffers = max;
    }
    true
}

/// Port of `ZSTDMT_getBuffer`.
pub fn ZSTDMT_getBuffer(bufPool: &mut ZSTDMT_bufferPool) -> Option<Buffer> {
    let bSize = bufPool.bufferSize;
    if let Some(buf) = bufPool.buffers.pop() {
        let availBufferSize = buf.capacity();
        if availBufferSize >= bSize && (availBufferSize >> 3) <= bSize {
            return Some(buf);
        }
    }
    let mut buffer = Buffer::default();
    buffer.try_grow(bSize).then_some(buffer)
}

/// Port of `ZSTDMT_resizeBuffer`. (Unused by the MT pipeline, kept as a
/// 1:1 port.)
///
/// # Safety
///
/// If `buffer` is a borrowed view (`Buffer::borrowed`), the memory it
/// views must still be live and not written during the call (see
/// `range_as_slice`). Owned buffers have no requirement.
pub unsafe fn ZSTDMT_resizeBuffer(bufPool: &ZSTDMT_bufferPool, mut buffer: Buffer) -> Buffer {
    if buffer.is_borrowed() {
        let mut resized = vec![0; bufPool.bufferSize];
        let to_copy = buffer.capacity().min(resized.len());
        if to_copy != 0 {
            // SAFETY: forwarded from this function's contract.
            let view = unsafe { range_as_slice(buffer.view) };
            resized[..to_copy].copy_from_slice(&view[..to_copy]);
        }
        return Buffer::from_vec(resized);
    }
    if buffer.capacity() < bufPool.bufferSize {
        buffer.data.resize(bufPool.bufferSize, 0);
    }
    buffer
}

/// Port of `ZSTDMT_releaseBuffer`.
pub fn ZSTDMT_releaseBuffer(bufPool: &mut ZSTDMT_bufferPool, buf: Buffer) {
    if buf.is_borrowed() || buf.capacity() == 0 {
        return;
    }
    if bufPool.buffers.len() < bufPool.totalBuffers {
        bufPool.buffers.push(buf);
    }
}

/// Port of `ZSTDMT_sizeof_seqPool`.
pub fn ZSTDMT_sizeof_seqPool(seqPool: &ZSTDMT_seqPool) -> usize {
    core::mem::size_of::<ZSTDMT_seqPool>()
        + seqPool.buffers.capacity() * core::mem::size_of::<Vec<rawSeq>>()
        + seqPool.buffers.iter().map(|seq| seq.capacity() * core::mem::size_of::<rawSeq>()).sum::<usize>()
}

/// Port of `ZSTDMT_getSeq`.
pub fn ZSTDMT_getSeq(seqPool: Option<&mut ZSTDMT_seqPool>, capacity: usize) -> Option<RawSeqStore_t> {
    let Some(pool) = seqPool.filter(|pool| pool.sequenceCapacity != 0) else {
        return RawSeqStore_t::try_with_capacity(capacity);
    };
    let required = pool.sequenceCapacity.max(capacity);
    let mut seq = pool.buffers.pop()
        .filter(|seq| seq.capacity() >= required && (seq.capacity() >> 3) <= required)
        .unwrap_or_default();
    seq.try_reserve_exact(required).ok()?;
    seq.resize(required, rawSeq::default());
    Some(RawSeqStore_t { seq, capacity: required, ..RawSeqStore_t::default() })
}

/// Port of `ZSTDMT_releaseSeq`.
pub fn ZSTDMT_releaseSeq(seqPool: &mut ZSTDMT_seqPool, mut store: RawSeqStore_t) {
    if store.seq.capacity() != 0 && seqPool.buffers.len() < seqPool.totalBuffers {
        store.seq.clear();
        seqPool.buffers.push(store.seq);
    }
}

/// Port of `ZSTDMT_setNbSeq`.
pub fn ZSTDMT_setNbSeq(seqPool: &mut ZSTDMT_seqPool, nbSeq: usize) {
    seqPool.sequenceCapacity = nbSeq;
}

/// Port of `ZSTDMT_createSeqPool`.
pub fn ZSTDMT_createSeqPool(nbWorkers: u32, _cMem: ZSTD_customMem) -> Option<Box<ZSTDMT_seqPool>> {
    let totalBuffers = ZSTDMT_seqPoolMaxNbBuffers(nbWorkers) as usize;
    let mut buffers = Vec::new();
    buffers.try_reserve_exact(totalBuffers).ok()?;
    crate::common::try_box(ZSTDMT_seqPool { sequenceCapacity: 0, totalBuffers, buffers })
}

/// Port of `ZSTDMT_freeSeqPool`.
pub fn ZSTDMT_freeSeqPool(_seqPool: Option<Box<ZSTDMT_seqPool>>) {}

/// Port of `ZSTDMT_expandSeqPool`.
pub fn ZSTDMT_expandSeqPool(
    pool: &mut ZSTDMT_seqPool,
    nbWorkers: u32,
) -> bool {
    let max = ZSTDMT_seqPoolMaxNbBuffers(nbWorkers) as usize;
    if max > pool.totalBuffers {
        if pool.buffers.try_reserve_exact(max - pool.buffers.len()).is_err() {
            return false;
        }
        pool.totalBuffers = max;
    }
    true
}

/// Port of `ZSTDMT_freeCCtxPool`.
pub fn ZSTDMT_freeCCtxPool(pool: Option<Box<ZSTDMT_CCtxPool>>) {
    if let Some(mut pool) = pool {
        pool.cctxs.clear();
        pool.cctxs.shrink_to(0);
        pool.totalCCtx = 0;
    }
}

/// Port of `ZSTDMT_createCCtxPool`.
pub fn ZSTDMT_createCCtxPool(nbWorkers: i32, cMem: ZSTD_customMem) -> Option<Box<ZSTDMT_CCtxPool>> {
    if nbWorkers <= 0 {
        return None;
    }
    let mut cctxs = Vec::new();
    cctxs.try_reserve_exact(nbWorkers as usize).ok()?;
    if let Some(cctx) = ZSTD_createCCtx_advanced(cMem) {
        cctxs.push(cctx);
    } else {
        return None;
    }
    crate::common::try_box(ZSTDMT_CCtxPool {
        totalCCtx: nbWorkers as usize,
        cctxs,
        _cMem: cMem,
    })
}

/// Port of `ZSTDMT_expandCCtxPool`.
pub fn ZSTDMT_expandCCtxPool(
    pool: &mut ZSTDMT_CCtxPool,
    nbWorkers: i32,
) -> bool {
    let max = nbWorkers.max(0) as usize;
    if max > pool.totalCCtx {
        if pool.cctxs.try_reserve_exact(max - pool.cctxs.len()).is_err() {
            return false;
        }
        pool.totalCCtx = max;
    }
    true
}

/// Port of `ZSTDMT_sizeof_CCtxPool`.
pub fn ZSTDMT_sizeof_CCtxPool(cctxPool: &ZSTDMT_CCtxPool) -> usize {
    core::mem::size_of::<ZSTDMT_CCtxPool>()
        + cctxPool.totalCCtx * core::mem::size_of::<Box<ZSTD_CCtx>>()
        + cctxPool
            .cctxs
            .iter()
            .map(|c| ZSTD_sizeof_CCtx(c))
            .sum::<usize>()
}

/// Port of `ZSTDMT_getCCtx`.
pub fn ZSTDMT_getCCtx(cctxPool: &mut ZSTDMT_CCtxPool) -> Option<Box<ZSTD_CCtx>> {
    if let Some(cctx) = cctxPool.cctxs.pop() {
        Some(cctx)
    } else {
        ZSTD_createCCtx_advanced(cctxPool._cMem)
    }
}

/// Port of `ZSTDMT_releaseCCtx`.
pub fn ZSTDMT_releaseCCtx(pool: &mut ZSTDMT_CCtxPool, cctx: Option<Box<ZSTD_CCtx>>) {
    if let Some(cctx) = cctx {
        if pool.cctxs.len() < pool.totalCCtx {
            pool.cctxs.push(cctx);
        }
    }
}

/// Port of `ZSTDMT_serialState_reset`.
pub fn ZSTDMT_serialState_reset(
    serialState: &mut SerialState,
    seqPool: &mut ZSTDMT_seqPool,
    mut params: ZSTD_CCtx_params,
    jobSize: usize,
    dict: &[u8],
    dictContentType: ZSTD_dictContentType_e,
) -> i32 {
    serialState.ldmDict.clear();
    if params.ldmParams.enableLdm == ZSTD_ParamSwitch_e::ZSTD_ps_enable {
        ZSTD_ldm_adjustParameters(&mut params.ldmParams, &params.cParams);
        ZSTDMT_setNbSeq(seqPool, ZSTD_ldm_getMaxNbSeq(params.ldmParams, jobSize));
        let state = match serialState.ldmState.as_mut() {
            Some(state) => {
                if state.try_reset(&params.ldmParams).is_none() {
                    return 1;
                }
                state
            }
            None => {
                let Some(state) = ldmState_t::try_new(&params.ldmParams) else {
                    return 1;
                };
                serialState.ldmState.insert(state)
            }
        };
        crate::compress::match_state::ZSTD_window_init(&mut state.window);
        if !dict.is_empty() && dictContentType == ZSTD_dictContentType_e::ZSTD_dct_rawContent {
            // Rust: the window references a copy (upstream: the caller's
            // dictionary).
            if serialState.ldmDict.try_reserve_exact(dict.len()).is_err() {
                return 1;
            }
            serialState.ldmDict.extend_from_slice(dict);
            crate::compress::match_state::ZSTD_window_update(
                &mut state.window,
                ZSTDMT_SERIAL_DICT_MEM,
                0,
                dict.len(),
                false,
            );
            let base = state.window.base_offset;
            ZSTD_ldm_fillHashTable(state, dict, base, &params.ldmParams);
            // dictEnd - window.base
            state.loadedDictEnd = if params.forceWindow != 0 { 0 } else { state.window.nextSrc };
        }
    } else {
        params.ldmParams = ldmParams_t::default();
        ZSTDMT_setNbSeq(seqPool, 0);
    }
    serialState.nextJobID = 0;
    params.jobSize = jobSize;
    serialState.params = params;
    0
}

/// Port of `ZSTDMT_serialState_init`.
pub fn ZSTDMT_serialState_init(serialState: &mut SerialState) -> i32 {
    *serialState = SerialState::default();
    0
}

/// Port of `ZSTDMT_serialState_free`.
pub fn ZSTDMT_serialState_free(serialState: &mut SerialState) {
    serialState.nextJobID = 0;
    serialState.params = ZSTD_CCtx_params::default();
    serialState.ldmState = None;
}

/// Serial-state step used by the upstream `ZSTDMT_serialState_genSequences`
/// flow after this file has prepared (or intentionally skipped)
/// external sequences.
fn ZSTDMT_serialState_noteSequencesFinished(
    serialState: &mut SerialState,
    _seqStore: &mut RawSeqStore_t,
    _src: Range,
    jobID: u32,
) {
    if serialState.nextJobID == jobID {
        serialState.nextJobID = serialState.nextJobID.wrapping_add(1);
    } else if serialState.nextJobID < jobID {
        serialState.nextJobID = jobID.wrapping_add(1);
    }
}

/// Port of `ZSTDMT_serialState_applySequences`.
pub fn ZSTDMT_serialState_applySequences(
    serialState: &SerialState,
    jobCCtx: &mut ZSTD_CCtx,
    seqStore: &mut RawSeqStore_t,
) {
    if seqStore.size > 0 {
        debug_assert!(serialState.params.ldmParams.enableLdm == ZSTD_ParamSwitch_e::ZSTD_ps_enable);
        jobCCtx.externalMatchStore = Some(core::mem::take(seqStore));
    }
}

/// Port of `ZSTDMT_serialState_ensureFinished`.
pub fn ZSTDMT_serialState_ensureFinished(serialState: &mut SerialState, jobID: u32, cSize: usize) {
    if crate::common::error::ERR_isError(cSize) && serialState.nextJobID <= jobID {
        serialState.nextJobID = jobID + 1;
    }
}

/// Port of `ZSTDMT_freeJobsTable`.
pub fn ZSTDMT_freeJobsTable(
    jobTable: &mut Vec<ZSTDMT_jobDescription>,
    _nbJobs: u32,
    _cMem: ZSTD_customMem,
) {
    jobTable.clear();
}

/// Port of `ZSTDMT_createJobsTable`.
pub fn ZSTDMT_createJobsTable(
    nbJobsPtr: &mut u32,
    _cMem: ZSTD_customMem,
) -> Option<Vec<ZSTDMT_jobDescription>> {
    let nbJobsLog2 = u32::BITS - nbJobsPtr.leading_zeros();
    let nbJobs = 1u32.checked_shl(nbJobsLog2)?;
    let mut jobs = Vec::new();
    jobs.try_reserve_exact(nbJobs as usize).ok()?;
    jobs.resize_with(nbJobs as usize, ZSTDMT_jobDescription::default);
    *nbJobsPtr = nbJobs;
    Some(jobs)
}

/// Port of `ZSTDMT_expandJobsTable`.
pub fn ZSTDMT_expandJobsTable(mtctx: &mut ZSTDMT_CCtx, nbWorkers: u32) -> usize {
    use crate::common::error::{ErrorCode, ERROR};
    let Some(mut nbJobs) = nbWorkers.checked_add(2) else {
        return ERROR(ErrorCode::MemoryAllocation);
    };
    if nbJobs > mtctx.jobIDMask + 1 {
        let Some(jobs) = ZSTDMT_createJobsTable(&mut nbJobs, mtctx.cMem) else {
            return ERROR(ErrorCode::MemoryAllocation);
        };
        if mtctx.jobReceivers.try_reserve_exact(jobs.len().saturating_sub(mtctx.jobReceivers.len())).is_err() {
            return ERROR(ErrorCode::MemoryAllocation);
        }
        // Running jobs read the round buffer and prefix through raw ranges;
        // join them before their receivers are discarded, or nothing waits
        // for them before those buffers are reused or freed.
        ZSTDMT_waitForAllJobsCompleted(mtctx);
        mtctx.jobs = jobs;
        mtctx.jobReady = 0;
        mtctx.jobReceivers.clear();
        mtctx.jobReceivers.resize_with(mtctx.jobs.len(), || None);
        mtctx.jobIDMask = nbJobs.saturating_sub(1);
    }
    0
}

/// Port of `ZSTDMT_CCtxParam_setNbWorkers`.
pub fn ZSTDMT_CCtxParam_setNbWorkers(params: &mut ZSTD_CCtx_params, nbWorkers: u32) -> usize {
    let nbWorkers = nbWorkers.min(ZSTDMT_NBWORKERS_MAX);
    params.nbWorkers = nbWorkers as i32;
    params.overlapLog = 6;
    params.jobSize = 0;
    nbWorkers as usize
}

/// Port of `ZSTDMT_getFrameProgression`.
pub fn ZSTDMT_getFrameProgression(mtctx: &ZSTDMT_CCtx) -> ZSTD_frameProgression {
    use crate::common::error::ERR_isError;

    let mut fps = ZSTD_frameProgression {
        ingested: mtctx.consumed + mtctx.inBuff.filled as u64,
        consumed: mtctx.consumed,
        produced: mtctx.produced,
        flushed: mtctx.produced,
        currentJobID: mtctx.nextJobID,
        nbActiveWorkers: 0,
    };
    debug_assert!(mtctx.jobReady <= 1);
    let lastJobNb = mtctx.nextJobID + mtctx.jobReady;
    for jobNb in mtctx.doneJobID..lastJobNb {
        let wJobID = (jobNb & mtctx.jobIDMask) as usize;
        if let Some(jobPtr) = mtctx.jobs.get(wJobID) {
            let (consumed, c_size) = ZSTDMT_jobProgress(mtctx, wJobID, jobPtr);
            let produced = if ERR_isError(c_size) {
                0
            } else {
                c_size
            };
            let flushed = if ERR_isError(c_size) {
                0
            } else {
                debug_assert!(jobPtr.dstFlushed <= produced);
                jobPtr.dstFlushed
            };
            fps.ingested += jobPtr.src.size as u64;
            fps.consumed += consumed as u64;
            fps.produced += produced as u64;
            fps.flushed += flushed as u64;
            fps.nbActiveWorkers += (consumed < jobPtr.src.size) as u32;
        }
    }
    fps
}

/// Port of `ZSTDMT_computeTargetJobLog`.
pub fn ZSTDMT_computeTargetJobLog(params: &ZSTD_CCtx_params) -> u32 {
    let jobLog = if params.ldmParams.enableLdm == ZSTD_ParamSwitch_e::ZSTD_ps_enable {
        core::cmp::max(
            21,
            ZSTD_cycleLog(params.cParams.chainLog, params.cParams.strategy) + 3,
        )
    } else {
        core::cmp::max(20, params.cParams.windowLog + 2)
    };
    core::cmp::min(jobLog, ZSTDMT_JOBLOG_MAX)
}

/// Port of `ZSTDMT_overlapLog_default`.
pub fn ZSTDMT_overlapLog_default(strat: u32) -> i32 {
    match strat {
        9 => 9,
        7 | 8 => 8,
        5 | 6 => 7,
        _ => 6,
    }
}

/// Port of `ZSTDMT_overlapLog`.
pub fn ZSTDMT_overlapLog(ovlog: i32, strat: u32) -> i32 {
    debug_assert!((0..=9).contains(&ovlog));
    if ovlog == 0 {
        ZSTDMT_overlapLog_default(strat)
    } else {
        ovlog
    }
}

/// Port of `ZSTDMT_computeOverlapSize`.
pub fn ZSTDMT_computeOverlapSize(params: &ZSTD_CCtx_params) -> usize {
    let overlapRLog = 9 - ZSTDMT_overlapLog(params.overlapLog, params.cParams.strategy);
    let mut ovLog = if overlapRLog >= 8 {
        0
    } else {
        params.cParams.windowLog as i32 - overlapRLog
    };
    if params.ldmParams.enableLdm == ZSTD_ParamSwitch_e::ZSTD_ps_enable {
        ovLog = core::cmp::min(
            params.cParams.windowLog,
            ZSTDMT_computeTargetJobLog(params) - 2,
        ) as i32
            - overlapRLog;
    }
    if ovLog <= 0 {
        0
    } else {
        1usize << ovLog.min(ZSTD_WINDOWLOG_MAX() as i32)
    }
}

/// Port of `ZSTDMT_releaseAllJobResources`.
pub fn ZSTDMT_releaseAllJobResources(mtctx: &mut ZSTDMT_CCtx) {
    ZSTDMT_waitForAllJobsCompleted(mtctx);
    for job in &mut mtctx.jobs {
        if let Some(bufPool) = mtctx.bufPool.as_mut() {
            ZSTDMT_releaseBuffer(bufPool, core::mem::take(&mut job.dstBuff));
        }
        if let Some(seqPool) = mtctx.seqPool.as_mut() {
            ZSTDMT_releaseSeq(seqPool, core::mem::take(&mut job.rawSeqStore));
        }
        *job = ZSTDMT_jobDescription::default();
    }
    mtctx.jobReceivers.clear();
    mtctx.jobReady = 0;
    mtctx.inBuff.buffer = Buffer::default();
    mtctx.inBuff.filled = 0;
    mtctx.allJobsCompleted = 1;
}

/// Port of `ZSTDMT_waitForAllJobsCompleted`.
pub fn ZSTDMT_waitForAllJobsCompleted(mtctx: &mut ZSTDMT_CCtx) {
    for jobID in mtctx.doneJobID..mtctx.nextJobID {
        let wJobID = (jobID & mtctx.jobIDMask) as usize;
        let _ = ZSTDMT_joinPendingJob(mtctx, wJobID);
    }
    mtctx.doneJobID = mtctx.nextJobID;
}

/// Port of `ZSTDMT_waitForPendingJobs`. Waits for the jobs of an
/// unfinished frame, then releases their resources. Does nothing if the
/// last frame was completed.
pub fn ZSTDMT_waitForPendingJobs(mtctx: &mut ZSTDMT_CCtx) {
    if mtctx.allJobsCompleted == 0 {
        // previous compression not correctly finished
        ZSTDMT_waitForAllJobsCompleted(mtctx);
        ZSTDMT_releaseAllJobResources(mtctx); // Will set allJobsCompleted to 1
    }
}

/// Port of the MT thread-pool attachment path. Binds an
/// shared `POOL_ctx` to the MT context, freeing any
/// previously-owned pool. Passing `None` falls back to lazily creating
/// an internal pool sized to `params.nbWorkers`.
pub fn ZSTDMT_setThreadPool(mtctx: &mut ZSTDMT_CCtx, pool: Option<&POOL_ctx>) {
    mtctx.rayonThreadPoolRef = None;
    if let Some(pool) = pool {
        POOL_free(mtctx.threadPool.take());
        mtctx.threadPoolRef = Some(pool.clone());
    } else {
        mtctx.threadPoolRef = None;
    }
}

/// Rust-only helper: routes MT job dispatch through a shared Rayon
/// thread pool instead of the in-house `POOL_ctx`. Mutually exclusive
/// with `ZSTDMT_setThreadPool`.
pub fn ZSTDMT_setRayonThreadPool(mtctx: &mut ZSTDMT_CCtx, pool: Option<&std::sync::Arc<rayon::ThreadPool>>) {
    if let Some(pool) = pool {
        POOL_free(mtctx.threadPool.take());
        mtctx.threadPoolRef = None;
        mtctx.rayonThreadPoolRef = Some(pool.clone());
    } else {
        mtctx.rayonThreadPoolRef = None;
    }
}

struct ZSTDMT_queuedJob {
    job: ZSTDMT_jobDescription,
    cctx: Box<ZSTD_CCtx>,
    tx: mpsc::Sender<ZSTDMT_completedJob>,
}

struct ZSTDMT_completedJob {
    job: ZSTDMT_jobDescription,
    cctx: Box<ZSTD_CCtx>,
}

struct ZSTDMT_jobCompletion {
    rx: Receiver<ZSTDMT_completedJob>,
    // Both progress queries can observe the result before the next flush.
    // Keep it here so either join path still receives the job exactly once.
    completed: Option<ZSTDMT_completedJob>,
}

fn ZSTDMT_jobProgress(
    mtctx: &ZSTDMT_CCtx,
    jobIndex: usize,
    job: &ZSTDMT_jobDescription,
) -> (usize, usize) {
    if let Some(Some(slot)) = mtctx.jobReceivers.get(jobIndex) {
        let mut completion = slot.lock().expect("MT completion mutex");
        if completion.completed.is_none() {
            completion.completed = completion.rx.try_recv().ok();
        }
        if let Some(completed) = completion.completed.as_ref() {
            return (completed.job.consumed, completed.job.cSize);
        }
    }
    (job.consumed, job.cSize)
}

// The queued job crosses threads type-erased (as a `usize`/`*mut c_void`
// through `POOL_add` or a rayon closure), which bypasses the compiler's
// `Send` check. Assert it here, so a non-`Send` field (an `Rc`, a raw
// pointer, ...) added to a job or a CCtx fails to compile instead of
// becoming a data race.
const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<ZSTDMT_queuedJob>();
    assert_send::<ZSTDMT_completedJob>();
};

/// Serial LDM generation step corresponding to upstream
/// `ZSTDMT_serialState_genSequences`. When LDM is disabled, only
/// advances `serial.nextJobID`; otherwise runs LDM over the serial
/// window and parks the `rawSeqStore` on the job slot. Runs on the
/// calling thread when the job is created, in job order.
fn ZSTDMT_prepareJobSequences(mtctx: &mut ZSTDMT_CCtx, wJobID: usize) -> usize {
    let Some(job) = mtctx.jobs.get(wJobID) else {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::Generic);
    };
    let src_range = job.src;
    let job_id = job.jobID;

    let serial_params = mtctx.serial.params;
    if serial_params.ldmParams.enableLdm != ZSTD_ParamSwitch_e::ZSTD_ps_enable {
        let mut seq_store = RawSeqStore_t::default();
        ZSTDMT_serialState_noteSequencesFinished(
            &mut mtctx.serial,
            &mut seq_store,
            src_range,
            job_id,
        );
        if let Some(job) = mtctx.jobs.get_mut(wJobID) {
            job.rawSeqStore = seq_store;
        }
        return 0;
    }

    let ldmParams: ldmParams_t = serial_params.ldmParams;
    let required_capacity = ZSTD_ldm_getMaxNbSeq(ldmParams, src_range.size).max(1);

    let Some(mut rawSeqStore) = ZSTDMT_getSeq(mtctx.seqPool.as_deref_mut(), required_capacity)
    else {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::MemoryAllocation);
    };
    rawSeqStore.capacity = required_capacity;

    // Upstream: `ZSTD_window_update(&ldmState.window, src.start, src.size, 0)`
    // then `ZSTD_ldm_generateSequences` over that window. Job input lives
    // in the round buffer, so the LDM window spans it (prefix and, after
    // the buffer wraps, extDict), not only this job's overlap.
    // An empty (final) job: upstream's window update and sequence
    // generation are no-ops for a zero-size source. Its `start` may not
    // point into the round buffer, so skip them rather than locating it.
    if src_range.size == 0 {
        ZSTDMT_serialState_noteSequencesFinished(
            &mut mtctx.serial,
            &mut rawSeqStore,
            src_range,
            job_id,
        );
        if let Some(job) = mtctx.jobs.get_mut(wJobID) {
            job.rawSeqStore = rawSeqStore;
        }
        return 0;
    }
    let roundStart = mtctx.roundBuff.buffer.start();
    let round: &[u8] = &mtctx.roundBuff.buffer.data;
    let Some(pos) = src_range
        .start
        .checked_sub(roundStart)
        .filter(|&pos| pos + src_range.size <= round.len())
    else {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::Generic);
    };
    let Some(ldmState) = mtctx.serial.ldmState.as_mut() else {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::MemoryAllocation);
    };
    let mem = crate::compress::match_state::ZSTD_winMem::Input(roundStart);
    crate::compress::match_state::ZSTD_window_update(
        &mut ldmState.window,
        mem,
        pos,
        src_range.size,
        false,
    );
    let src = crate::compress::zstd_compress::ZSTD_src {
        mem,
        buf: round,
        pos,
        size: src_range.size,
        dictMem: if ldmState.window.dictBase_mem == mem {
            round
        } else if ldmState.window.dictBase_mem == ZSTDMT_SERIAL_DICT_MEM {
            &mtctx.serial.ldmDict
        } else {
            &[]
        },
    };
    let rc = match crate::compress::zstd_compress::ZSTD_blockView_enter(&mut ldmState.window, &src) {
        Ok(view) => {
            let rc = ZSTD_ldm_generateSequences(
                ldmState,
                &mut rawSeqStore,
                &ldmParams,
                view.window,
                view.dictBase,
                view.istart,
                view.window.len(),
            );
            crate::compress::zstd_compress::ZSTD_blockView_exit(&mut ldmState.window, &view);
            rc
        }
        Err(e) => e,
    };
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    ZSTDMT_serialState_noteSequencesFinished(
        &mut mtctx.serial,
        &mut rawSeqStore,
        src_range,
        job_id,
    );
    if let Some(job) = mtctx.jobs.get_mut(wJobID) {
        job.rawSeqStore = rawSeqStore;
    }
    0
}

/// Rust-only helper: queues job `wJobID` onto either the in-house
/// `POOL_ctx` or the borrowed Rayon pool. Pulls a worker CCtx from the
/// pool, wires a oneshot `mpsc` channel for completion, and stores the
/// receiver in `jobReceivers[wJobID]`.
fn ZSTDMT_spawnCompressionJob(
    mtctx: &mut ZSTDMT_CCtx,
    wJobID: usize,
    block: bool,
) -> Result<bool, usize> {
    use crate::common::error::{ErrorCode, ERROR};

    /// Rust-only helper: thunk used as `POOL_function` for a queued job.
    /// Reconstructs the boxed `ZSTDMT_queuedJob`, runs the upstream
    /// `ZSTDMT_compressionJob` body, then ships the result back through
    /// the channel. Nested here so the only callers are the two dispatch
    /// paths below, which pass a pointer from `Box::into_raw` exactly once.
    fn ZSTDMT_runQueuedJob(opaque: *mut core::ffi::c_void) {
        // SAFETY: `opaque` is the `Box::into_raw` pointer of a
        // `ZSTDMT_queuedJob` created in `ZSTDMT_spawnCompressionJob`; the pool
        // (or rayon closure) runs each queued task exactly once, so ownership
        // is reclaimed exactly once. A task rejected by `POOL_tryAdd` is never
        // run (the caller reclaims it instead).
        let queued = unsafe { Box::from_raw(opaque as *mut ZSTDMT_queuedJob) };
        let mut job = queued.job;
        let mut cctx = queued.cctx;
        #[cfg(test)]
        if job.fullFrameSize == tests::R10_PANIC_PLEDGE && job.jobID == 1 {
            panic!("round 10: injected worker panic");
        }
        // SAFETY: the job's ranges were built by `ZSTDMT_createCompressionJob`
        // over the round buffer / `prefixDict` / the slot's `srcBuff` of a
        // live MT context, which keeps them alive and unwritten until this
        // job is joined (the join waits for the `send` below).
        unsafe { ZSTDMT_compressionJob(&mut job, &mut cctx) };
        if let Some(store) = cctx.externalMatchStore.take() {
            job.rawSeqStore = store;
        }
        let _ = queued.tx.send(ZSTDMT_completedJob { job, cctx });
    }

    let pool = mtctx.threadPool.as_deref().or(mtctx.threadPoolRef.as_ref());
    if wJobID >= mtctx.jobs.len() || (pool.is_none() && mtctx.rayonThreadPoolRef.is_none()) {
        return Err(ERROR(ErrorCode::Generic));
    }
    let cctx = if let Some(pool) = mtctx.cctxPool.as_mut() {
        ZSTDMT_getCCtx(pool)
    } else {
        ZSTD_createCCtx_advanced(mtctx.cMem)
    };
    let cctx = cctx.ok_or(ERROR(ErrorCode::MemoryAllocation))?;
    let (tx, rx) = mpsc::channel();
    let Some(mut queued) = crate::common::try_box(ZSTDMT_queuedJob {
        job: ZSTDMT_jobDescription::default(),
        cctx,
        tx,
    }) else {
        return Err(ERROR(ErrorCode::MemoryAllocation));
    };
    // Detach both large buffers before cloning the table entry so neither
    // is memcpy'd into the worker's job — the original `.cloned()` deep-
    // copied a `ZSTD_compressBound(targetSectionSize)`-sized `dstBuff`
    // plus (in the owned path) an equally large `srcBuff`, per job.
    //
    //  - `dstBuff` is MOVED to the worker: it writes its output there and
    //    returns it via the channel, and `ZSTDMT_joinPendingJob` overwrites
    //    this slot with the returned job, so the table's `dstBuff` is never
    //    read between spawn and join.
    //  - `rawSeqStore` is also moved, since only the worker consumes it.
    //  - `srcBuff` is detached only to skip the copy, then RESTORED to the
    //    table at its original heap address (a Vec move does not realloc).
    //    The worker reads `job.src` / `job.prefix` by raw pointer (see
    //    `ZSTDMT_compressionJob`), never `job.srcBuff.data`, so its own
    //    `srcBuff` can stay empty. The table must keep `srcBuff` alive and
    //    unmoved because `job.src.start` and the *next* job's prefix
    //    (`mtctx.inBuff.prefix`) point into it; freeing it early is a
    //    use-after-free that yields non-deterministic output. Restoring it
    //    reproduces the exact lifetime the previous `.cloned()` gave.
    let slot = &mut mtctx.jobs[wJobID];
    let srcBuff = core::mem::take(&mut slot.srcBuff);
    let dstBuff = core::mem::take(&mut slot.dstBuff);
    let rawSeqStore = core::mem::take(&mut slot.rawSeqStore);
    let mut job = slot.clone();
    slot.srcBuff = srcBuff;
    job.dstBuff = dstBuff;
    job.rawSeqStore = rawSeqStore;
    if mtctx.jobReceivers.len() <= wJobID {
        mtctx.jobReceivers.resize_with(wJobID + 1, || None);
    }
    // A live receiver means a job may still be running on this slot.
    assert!(
        mtctx.jobReceivers[wJobID].is_none(),
        "MT job slot reused before its job was joined"
    );
    queued.job = job;
    let queued_ptr = Box::into_raw(queued) as *mut core::ffi::c_void;
    if let Some(pool) = mtctx.rayonThreadPoolRef.as_ref() {
        let queued_addr = queued_ptr as usize;
        // A panic escaping a rayon `spawn` aborts the process; contain it
        // so the job reports a failure (its completion sender is dropped
        // while unwinding) like it does on the native pool.
        let run = move || {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                ZSTDMT_runQueuedJob(queued_addr as *mut core::ffi::c_void)
            }));
        };
        if pool.current_thread_index().is_some() {
            // Called from a thread of this pool (e.g. inside
            // `pool.install`): the joins below block that thread, which
            // can leave no thread to run the job. Run it here instead;
            // jobs are independent, so the output is the same.
            run();
        } else {
            pool.spawn(run);
        }
    } else {
        let pool = pool.expect("pool checked above");
        if block {
            POOL_add(pool, ZSTDMT_runQueuedJob, queued_ptr);
        } else if POOL_tryAdd(pool, ZSTDMT_runQueuedJob, queued_ptr) == 0 {
            // SAFETY: the pool rejected the task, so it never took ownership.
            let queued = unsafe { Box::from_raw(queued_ptr.cast::<ZSTDMT_queuedJob>()) };
            slot.dstBuff = queued.job.dstBuff;
            slot.rawSeqStore = queued.job.rawSeqStore;
            if let Some(pool) = mtctx.cctxPool.as_mut() {
                ZSTDMT_releaseCCtx(pool, Some(queued.cctx));
            }
            return Ok(false);
        }
    }
    mtctx.jobReceivers[wJobID] = Some(Mutex::new(ZSTDMT_jobCompletion {
        rx,
        completed: None,
    }));
    Ok(true)
}

/// Rust-only helper: waits for a job's completion. On a thread of the
/// rayon pool the job was queued on, blocking could hold the thread the
/// job needs (all of the pool's threads, with one thread): run the pool's
/// pending work there while waiting instead (audit round 10; the dispatch
/// side runs jobs inline on such a thread, see `ZSTDMT_spawnCompressionJob`).
fn ZSTDMT_recvCompletion(
    rayonPool: Option<&std::sync::Arc<rayon::ThreadPool>>,
    rx: &Receiver<ZSTDMT_completedJob>,
) -> Result<ZSTDMT_completedJob, mpsc::RecvError> {
    if !rayonPool.is_some_and(|pool| pool.current_thread_index().is_some()) {
        return rx.recv();
    }
    loop {
        match rx.try_recv() {
            Ok(completed) => return Ok(completed),
            Err(TryRecvError::Disconnected) => return Err(mpsc::RecvError),
            Err(TryRecvError::Empty) => {}
        }
        if rayon::yield_now() != Some(rayon::Yield::Executed) {
            // Nothing queued: the job runs on another thread of the pool.
            match rx.recv_timeout(std::time::Duration::from_millis(1)) {
                Ok(completed) => return Ok(completed),
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(mpsc::RecvError),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
        }
    }
}

/// Rust-only helper: blocks on the completion channel for job
/// `wJobID`, copies the completed `ZSTDMT_jobDescription` back into
/// the job table, and returns the worker CCtx to the CCtx pool.
fn ZSTDMT_joinPendingJob(mtctx: &mut ZSTDMT_CCtx, wJobID: usize) -> usize {
    let Some(slot) = mtctx.jobReceivers.get_mut(wJobID) else {
        return 0;
    };
    let Some(completion) = slot.take() else {
        return 0;
    };
    let completion = completion.into_inner().expect("MT completion mutex");
    let rayonPool = mtctx.rayonThreadPoolRef.as_ref();
    let result = completion
        .completed
        .map_or_else(|| ZSTDMT_recvCompletion(rayonPool, &completion.rx), Ok);
    match result {
        Ok(completed) => {
            if mtctx.jobs.len() <= wJobID {
                mtctx
                    .jobs
                    .resize(wJobID + 1, ZSTDMT_jobDescription::default());
            }
            mtctx.jobs[wJobID] = completed.job;
            if let Some(pool) = mtctx.cctxPool.as_mut() {
                ZSTDMT_releaseCCtx(pool, Some(completed.cctx));
            }
            0
        }
        Err(_) => crate::common::error::ERROR(crate::common::error::ErrorCode::Generic),
    }
}

/// Rust-only helper: non-blocking variant of `ZSTDMT_joinPendingJob`.
/// Returns 0 if the worker is still running, the completed job state
/// if ready, or an error on channel disconnect.
fn ZSTDMT_tryJoinFinishedJob(mtctx: &mut ZSTDMT_CCtx, wJobID: usize) -> usize {
    let Some(slot) = mtctx.jobReceivers.get_mut(wJobID) else {
        return 0;
    };
    let Some(completion) = slot.as_mut() else {
        return 0;
    };
    let completion = completion.get_mut().expect("MT completion mutex");
    let result = completion.completed.take().map_or_else(|| completion.rx.try_recv(), Ok);
    match result {
        Ok(completed) => {
            slot.take();
            if mtctx.jobs.len() <= wJobID {
                mtctx
                    .jobs
                    .resize(wJobID + 1, ZSTDMT_jobDescription::default());
            }
            mtctx.jobs[wJobID] = completed.job;
            if let Some(pool) = mtctx.cctxPool.as_mut() {
                ZSTDMT_releaseCCtx(pool, Some(completed.cctx));
            }
            0
        }
        Err(TryRecvError::Empty) => 0,
        Err(TryRecvError::Disconnected) => {
            slot.take();
            crate::common::error::ERROR(crate::common::error::ErrorCode::Generic)
        }
    }
}

/// Port of `ZSTDMT_resize`.
pub fn ZSTDMT_resize(mtctx: &mut ZSTDMT_CCtx, nbWorkers: u32) -> usize {
    use crate::common::error::{ErrorCode, ERROR};

    // A pool provided by the application (`threadPoolRef`, or a Rayon
    // pool) keeps its size; only the context's own pool is resized.
    if let Some(pool) = mtctx.threadPool.as_deref() {
        if POOL_resize(pool, nbWorkers as usize) != 0 {
            return ERROR(ErrorCode::MemoryAllocation);
        }
    }
    let jobs_error = ZSTDMT_expandJobsTable(mtctx, nbWorkers);
    if crate::common::error::ERR_isError(jobs_error) {
        return jobs_error;
    }
    if !mtctx.bufPool.as_mut().is_some_and(|pool| {
        ZSTDMT_expandBufferPool(pool, ZSTDMT_bufPoolMaxNbBuffers(nbWorkers))
    }) || !mtctx.cctxPool.as_mut().is_some_and(|pool| {
        ZSTDMT_expandCCtxPool(pool, nbWorkers as i32)
    }) || !mtctx.seqPool.as_mut().is_some_and(|pool| {
        ZSTDMT_expandSeqPool(pool, nbWorkers)
    }) {
        return ERROR(ErrorCode::MemoryAllocation);
    }
    ZSTDMT_CCtxParam_setNbWorkers(&mut mtctx.params, nbWorkers);
    0
}

/// Port of `ZSTDMT_updateCParams_whileCompressing`.
pub fn ZSTDMT_updateCParams_whileCompressing(
    mtctx: &mut ZSTDMT_CCtx,
    cctxParams: &ZSTD_CCtx_params,
) {
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;

    let saved_wlog = mtctx.params.cParams.windowLog;
    let mut cParams = ZSTD_getCParamsFromCCtxParams(
        cctxParams,
        ZSTD_CONTENTSIZE_UNKNOWN,
        0,
        ZSTD_CParamMode_e::ZSTD_cpm_noAttachDict,
    );
    mtctx.params.compressionLevel = cctxParams.compressionLevel;
    cParams.windowLog = saved_wlog;
    mtctx.params.cParams = cParams;
}

/// Port of `ZSTDMT_isOverlapped`.
pub fn ZSTDMT_isOverlapped(buffer: &Buffer, range: Range) -> i32 {
    let bufferStart = buffer.start();
    let bufferEnd = bufferStart + buffer.capacity();
    if range.start == 0 || bufferStart == 0 || range.size == 0 || buffer.capacity() == 0 {
        return 0;
    }
    ((bufferStart < range.end()) && (range.start < bufferEnd)) as i32
}

/// Port of `ZSTDMT_getJobInputRange` (zstdmt_compress.h, upstream S108):
/// selects the oldest input-ring range used by an unfinished job. The first
/// job's prefix may be an external raw dictionary (`ZSTD_CCtx_refPrefix`),
/// which does not protect its source in the ring. Later prefixes are in the
/// ring, immediately before the source, so protecting them also protects it.
#[inline]
pub fn ZSTDMT_getJobInputRange(prefix: Range, src: Range, firstJob: u32) -> Range {
    if firstJob != 0 || prefix.size == 0 {
        src
    } else {
        prefix
    }
}

/// Port of `ZSTDMT_getInputDataInUse`: returns the oldest input-ring range
/// used by a job that is not yet complete. Protecting this range prevents
/// ring reuse from reaching the job's source.
pub fn ZSTDMT_getInputDataInUse(mtctx: &ZSTDMT_CCtx) -> Range {
    let roundBuffCapacity = mtctx.roundBuff.capacity;
    let nbJobs1stRoundMin = if mtctx.targetSectionSize == 0 {
        0
    } else {
        roundBuffCapacity / mtctx.targetSectionSize
    };
    if mtctx.nextJobID < nbJobs1stRoundMin as u32 {
        return Range::default();
    }

    for jobID in mtctx.doneJobID..mtctx.nextJobID {
        let wJobID = (jobID & mtctx.jobIDMask) as usize;
        if let Some(job) = mtctx.jobs.get(wJobID) {
            if job.consumed < job.src.size {
                let range = ZSTDMT_getJobInputRange(job.prefix, job.src, job.firstJob);
                // Job source in multiple segments not supported yet
                debug_assert!(range.start <= job.src.start);
                // Rust-only guard: a later job's prefix is always the part
                // of the round buffer right before its source (both set by
                // `ZSTDMT_createCompressionJob`). Should that ever not hold,
                // protect the source itself, as workers read it in place.
                if range != job.src && !job.has_contiguous_prefix() {
                    debug_assert!(false, "later job's prefix is not in the round buffer");
                    return job.src;
                }
                return range;
            }
        }
    }
    Range::default()
}

/// Port of `ZSTDMT_doesOverlapWindow`. Window memory is named by tag;
/// only the round buffer (`roundStart`) can overlap an input section.
pub fn ZSTDMT_doesOverlapWindow(
    buffer: &Buffer,
    window: &crate::compress::match_state::ZSTD_window_t,
    roundStart: usize,
) -> i32 {
    let mem = crate::compress::match_state::ZSTD_winMem::Input(roundStart);
    let extDict = if window.dictBase_mem == mem {
        Range {
            start: roundStart
                .wrapping_add(window.lowLimit.wrapping_sub(window.dictBase_offset) as usize),
            size: window.dictLimit.wrapping_sub(window.lowLimit) as usize,
        }
    } else {
        Range::default()
    };
    let prefix = if window.base_mem == mem {
        Range {
            start: roundStart
                .wrapping_add(window.dictLimit.wrapping_sub(window.base_offset) as usize),
            size: window.nextSrc.wrapping_sub(window.dictLimit) as usize,
        }
    } else {
        Range::default()
    };
    (ZSTDMT_isOverlapped(buffer, extDict) != 0 || ZSTDMT_isOverlapped(buffer, prefix) != 0) as i32
}

/// Port of `ZSTDMT_waitForLdmComplete`. Upstream waits until the serial
/// LDM step of the jobs in flight has moved its window past `buffer`.
/// Here that step runs when each job is created, so it is already done:
/// the window is final and does not overlap (the round buffer is sized
/// for the LDM window, as upstream).
pub fn ZSTDMT_waitForLdmComplete(mtctx: &mut ZSTDMT_CCtx, buffer: &Buffer) {
    if mtctx.params.ldmParams.enableLdm == ZSTD_ParamSwitch_e::ZSTD_ps_enable {
        if let Some(ldmState) = mtctx.serial.ldmState.as_ref() {
            debug_assert_eq!(
                ZSTDMT_doesOverlapWindow(buffer, &ldmState.window, mtctx.roundBuff.buffer.start()),
                0
            );
        }
    }
}

/// Port of `ZSTDMT_tryGetInputRange`.
pub fn ZSTDMT_tryGetInputRange(mtctx: &mut ZSTDMT_CCtx) -> i32 {
    let spaceNeeded = mtctx.targetSectionSize;
    if spaceNeeded == 0 || mtctx.roundBuff.buffer.capacity() < spaceNeeded {
        return 0;
    }
    let roundStart = mtctx.roundBuff.buffer.start();
    let spaceLeft = mtctx.roundBuff.capacity.saturating_sub(mtctx.roundBuff.pos);

    if spaceLeft < spaceNeeded {
        let prefix = mtctx.inBuff.prefix;
        if prefix.size > mtctx.roundBuff.capacity.saturating_sub(spaceNeeded) {
            return 0;
        }

        let prefixDst = Buffer::borrowed(roundStart, prefix.size);
        if ZSTDMT_isOverlapped(&prefixDst, ZSTDMT_getInputDataInUse(mtctx)) != 0 {
            return 0;
        }
        ZSTDMT_waitForLdmComplete(mtctx, &prefixDst);

        if prefix.size != 0 {
            // Writes go through `Vec::as_mut_ptr` rather than a `&mut [u8]`
            // over the whole round buffer, which would conflict with
            // workers still reading other parts of it (as in
            // `ZSTDMT_copyToInputBuffer`).
            let srcOffset = if mtctx.inBuff.prefixInRoundBuffer {
                ZSTDMT_roundBufferOffset(&mtctx.roundBuff, prefix.start, prefix.size)
            } else {
                None
            };
            let data = &mut mtctx.roundBuff.buffer.data;
            assert!(prefix.size <= data.len());
            if let Some(srcOffset) = srcOffset {
                assert!(srcOffset + prefix.size <= data.len());
                // SAFETY: both ranges are in bounds (checked above);
                // `ptr::copy` allows them to overlap. The destination
                // `[0, prefix.size)` does not overlap the oldest data still in
                // use (`ZSTDMT_isOverlapped` check above); everything newer
                // lies after it, so no worker reads the written bytes. Workers
                // may read the source bytes concurrently: read/read only.
                unsafe {
                    let p = data.as_mut_ptr();
                    core::ptr::copy(p.add(srcOffset), p, prefix.size);
                }
            } else {
                // SAFETY: a prefix outside the round buffer is the
                // `prefixDict` copy (or, should the offset lookup fail, a
                // range of the live round buffer itself); both stay live
                // until the next `ZSTDMT_initCStream_internal`, which waits
                // for all jobs first. The destination has room for it
                // (asserted above) and is not in use by workers (overlap check
                // above); `ptr::copy` allows any overlap.
                unsafe {
                    core::ptr::copy(
                        prefix.start as *const u8,
                        data.as_mut_ptr(),
                        prefix.size,
                    );
                }
            }
        }
        mtctx.inBuff.prefix = Range {
            start: roundStart,
            size: prefix.size,
        };
        mtctx.inBuff.prefixInRoundBuffer = true;
        mtctx.roundBuff.pos = prefix.size;
    }

    let start = mtctx.roundBuff.pos;
    if mtctx.roundBuff.capacity.saturating_sub(start) < spaceNeeded {
        return 0;
    }
    let buffer = Buffer::borrowed(roundStart + start, spaceNeeded);
    if ZSTDMT_isOverlapped(&buffer, ZSTDMT_getInputDataInUse(mtctx)) != 0 {
        return 0;
    }
    ZSTDMT_waitForLdmComplete(mtctx, &buffer);
    mtctx.inBuff.buffer = buffer;
    mtctx.inBuff.filled = 0;
    1
}

/// Port of `findSynchronizationPoint`.
pub fn findSynchronizationPoint(mtctx: &ZSTDMT_CCtx, input: &[u8], input_pos: usize) -> SyncPoint {
    let istart = &input[input_pos..];
    let primePower = mtctx.rsync.primePower;
    let hitMask = mtctx.rsync.hitMask;
    let mut syncPoint = SyncPoint {
        toLoad: core::cmp::min(
            input.len().saturating_sub(input_pos),
            mtctx.targetSectionSize.saturating_sub(mtctx.inBuff.filled),
        ),
        flush: 0,
    };
    if mtctx.params.rsyncable == 0 {
        return syncPoint;
    }
    if mtctx.inBuff.filled + input.len().saturating_sub(input_pos) < RSYNC_MIN_BLOCK_SIZE {
        return syncPoint;
    }
    if mtctx.inBuff.filled + syncPoint.toLoad < RSYNC_LENGTH {
        return syncPoint;
    }

    let buffered = ZSTDMT_inBuffFilledSlice(mtctx);
    let (mut pos, mut hash, prev): (usize, u64, &[u8]) =
        if mtctx.inBuff.filled < RSYNC_MIN_BLOCK_SIZE {
            let pos = RSYNC_MIN_BLOCK_SIZE - mtctx.inBuff.filled;
            if pos >= syncPoint.toLoad {
                return syncPoint;
            }
            if pos >= RSYNC_LENGTH {
                let prev = &istart[pos - RSYNC_LENGTH..pos];
                (pos, ZSTD_rollingHash_compute(prev), prev)
            } else {
                debug_assert!(mtctx.inBuff.filled >= RSYNC_LENGTH);
                let prev = &buffered[mtctx.inBuff.filled - RSYNC_LENGTH..mtctx.inBuff.filled];
                let mut hash = ZSTD_rollingHash_compute(&prev[pos..]);
                hash = ZSTD_rollingHash_append(hash, &istart[..pos]);
                (pos, hash, prev)
            }
        } else {
            debug_assert!(mtctx.inBuff.filled >= RSYNC_MIN_BLOCK_SIZE);
            let prev = &buffered[mtctx.inBuff.filled - RSYNC_LENGTH..mtctx.inBuff.filled];
            let hash = ZSTD_rollingHash_compute(prev);
            if (hash & hitMask) == hitMask {
                syncPoint.toLoad = 0;
                syncPoint.flush = 1;
                return syncPoint;
            }
            (0, hash, prev)
        };

    while pos < syncPoint.toLoad {
        let toRemove = if pos < RSYNC_LENGTH {
            prev[pos]
        } else {
            istart[pos - RSYNC_LENGTH]
        };
        hash = ZSTD_rollingHash_rotate(hash, toRemove, istart[pos], primePower);
        if (hash & hitMask) == hitMask {
            syncPoint.toLoad = pos + 1;
            syncPoint.flush = 1;
            break;
        }
        pos += 1;
    }
    syncPoint
}

/// Port of `ZSTDMT_writeLastEmptyBlock`.
pub fn ZSTDMT_writeLastEmptyBlock(job: &mut ZSTDMT_jobDescription) {
    if !job.dstBuff.try_grow(crate::decompress::zstd_decompress_block::ZSTD_blockHeaderSize) {
        job.cSize = crate::common::error::ERROR(crate::common::error::ErrorCode::MemoryAllocation);
        return;
    }
    job.cSize = ZSTD_writeLastEmptyBlock(&mut job.dstBuff.data);
}

/// Port of `ZSTDMT_createCompressionJob`.
pub fn ZSTDMT_createCompressionJob(
    mtctx: &mut ZSTDMT_CCtx,
    srcSize: usize,
    endOp: ZSTD_EndDirective,
) -> usize {
    use crate::common::error::{ERR_isError, ErrorCode, ERROR};
    debug_assert_eq!(mtctx.jobReady, 0);
    // Job IDs also delimit the jobs to join before freeing the ring.
    // Reject overflow before dispatch, while every worker is still tracked.
    if mtctx.nextJobID == u32::MAX {
        return ERROR(ErrorCode::FrameIndexTooLarge);
    }
    if srcSize != mtctx.inBuff.filled || srcSize > mtctx.inBuff.buffer.capacity() {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    if mtctx.nextJobID - mtctx.doneJobID > mtctx.jobIDMask {
        return 0;
    }
    let mut dst = if let Some(bufPool) = mtctx.bufPool.as_mut() {
        let Some(buffer) = ZSTDMT_getBuffer(bufPool) else {
            return ERROR(ErrorCode::MemoryAllocation);
        };
        buffer
    } else {
        Buffer::default()
    };
    if !dst.try_grow(ZSTD_compressBound(srcSize.max(1))) {
        return ERROR(ErrorCode::MemoryAllocation);
    }
    let endFrame = endOp == ZSTD_EndDirective::ZSTD_e_end;
    let jobID = (mtctx.nextJobID & mtctx.jobIDMask) as usize;
    if mtctx.jobs.len() <= jobID {
        mtctx
            .jobs
            .resize(jobID + 1, ZSTDMT_jobDescription::default());
    }
    {
        let job = &mut mtctx.jobs[jobID];
        let srcBuff = core::mem::take(&mut mtctx.inBuff.buffer);
        let srcStart = srcBuff.start();
        job.src = Range {
            start: srcStart,
            size: srcSize,
        };
        job.prefixInRoundBuffer = mtctx.inBuff.prefixInRoundBuffer && srcBuff.is_borrowed();
        job.srcBuff = srcBuff;
        job.prefix = mtctx.inBuff.prefix;
        job.consumed = 0;
        job.cSize = 0;
        job.jobID = mtctx.nextJobID;
        job.firstJob = (mtctx.nextJobID == 0) as u32;
        job.lastJob = endFrame as u32;
        job.dstFlushed = 0;
        job.params = mtctx.params;
        job.cdict = if mtctx.nextJobID == 0 { mtctx.cdict.clone() } else { None };
        job.fullFrameSize = mtctx.frameContentSize;
        job.frameChecksumNeeded =
            (mtctx.params.fParams.checksumFlag != 0 && endFrame && mtctx.nextJobID > 0) as u32;
        if mtctx.params.fParams.checksumFlag != 0 && srcSize != 0 {
            // SAFETY: `job.src` is the view of `srcBuff` just moved into the
            // job slot (a window of the live round buffer, or the slot's own
            // `srcBuff.data`); `filled == srcSize <= capacity`. The job is not
            // dispatched yet, so nothing writes these bytes during the hash.
            let src = unsafe { range_as_slice(job.src) };
            crate::common::xxhash::XXH64_update(&mut mtctx.xxhState, src);
        }
        job.dstBuff = dst;
        if srcSize == 0 && mtctx.nextJobID > 0 && endFrame {
            ZSTDMT_writeLastEmptyBlock(job);
            job.consumed = job.src.size;
        }
    }
    mtctx.roundBuff.pos += srcSize;
    mtctx.inBuff.filled = 0;
    if !endFrame {
        let newPrefixSize = srcSize.min(mtctx.targetPrefixSize);
        let start = mtctx.jobs[jobID].src.start + srcSize.saturating_sub(newPrefixSize);
        mtctx.inBuff.prefix = Range {
            start,
            size: newPrefixSize,
        };
        mtctx.inBuff.prefixInRoundBuffer = mtctx.jobs[jobID].srcBuff.is_borrowed();
    } else {
        mtctx.inBuff.prefix = Range::default();
        mtctx.inBuff.prefixInRoundBuffer = false;
        mtctx.frameEnded = 1;
        if mtctx.nextJobID == 0 {
            mtctx.params.fParams.checksumFlag = 0;
        }
    }
    let rc = ZSTDMT_prepareJobSequences(mtctx, jobID);
    if !ERR_isError(rc) {
        mtctx.jobReady = 1;
    }
    rc
}

/// Port of `ZSTDMT_flushProduced`.
pub fn ZSTDMT_flushProduced(
    mtctx: &mut ZSTDMT_CCtx,
    output: &mut [u8],
    output_pos: &mut usize,
    _blockToFlush: u32,
    end: ZSTD_EndDirective,
) -> usize {
    use crate::common::error::ERR_isError;

    if mtctx.doneJobID < mtctx.nextJobID {
        let wJobID = (mtctx.doneJobID & mtctx.jobIDMask) as usize;
        let join = if _blockToFlush != 0 {
            ZSTDMT_joinPendingJob(mtctx, wJobID)
        } else {
            ZSTDMT_tryJoinFinishedJob(mtctx, wJobID)
        };
        if ERR_isError(join) {
            ZSTDMT_waitForAllJobsCompleted(mtctx);
            ZSTDMT_releaseAllJobResources(mtctx);
            return join;
        }
        let mut job_completed = false;
        let (src_size, mut c_size);

        if let Some(job) = mtctx.jobs.get_mut(wJobID) {
            if mtctx
                .jobReceivers
                .get(wJobID)
                .and_then(|slot| slot.as_ref())
                .is_some()
            {
                return 1;
            }
            let c_result = job.cSize;
            if ERR_isError(c_result) {
                ZSTDMT_waitForAllJobsCompleted(mtctx);
                ZSTDMT_releaseAllJobResources(mtctx);
                return c_result;
            }

            c_size = c_result;
            if job.frameChecksumNeeded != 0 {
                use crate::common::mem::MEM_writeLE32;
                use crate::common::xxhash::XXH64_digest;

                if job.dstBuff.data.len() < c_size + 4 {
                    job.dstBuff.data.resize(c_size + 4, 0);
                }
                MEM_writeLE32(
                    &mut job.dstBuff.data[c_size..],
                    XXH64_digest(&mtctx.xxhState) as u32,
                );
                job.cSize += 4;
                job.frameChecksumNeeded = 0;
                c_size = job.cSize;
            }
            src_size = job.src.size;
            let toFlush = core::cmp::min(
                c_size.saturating_sub(job.dstFlushed),
                output.len().saturating_sub(*output_pos),
            );
            if toFlush > 0 && !job.dstBuff.data.is_empty() {
                output[*output_pos..*output_pos + toFlush]
                    .copy_from_slice(&job.dstBuff.data[job.dstFlushed..job.dstFlushed + toFlush]);
                *output_pos += toFlush;
                job.dstFlushed += toFlush;
            }
            if job.consumed == src_size && job.dstFlushed == c_size {
                job_completed = true;
            }
            if c_size > job.dstFlushed {
                return c_size - job.dstFlushed;
            }
            if src_size > job.consumed {
                return 1;
            }
        } else {
            return 0;
        }

        if job_completed {
            if let Some(job) = mtctx.jobs.get_mut(wJobID) {
                let dst = core::mem::take(&mut job.dstBuff);
                if let Some(bufPool) = mtctx.bufPool.as_mut() {
                    ZSTDMT_releaseBuffer(bufPool, dst);
                }
                if let Some(seqPool) = mtctx.seqPool.as_mut() {
                    let rawSeqStore = core::mem::take(&mut job.rawSeqStore);
                    ZSTDMT_releaseSeq(seqPool, rawSeqStore);
                }
                job.cSize = 0;
            }
            mtctx.consumed += src_size as u64;
            mtctx.produced += c_size as u64;
            mtctx.doneJobID += 1;
        }
    }
    if mtctx.doneJobID < mtctx.nextJobID {
        return 1;
    }
    if mtctx.jobReady != 0 {
        return 1;
    }
    if mtctx.inBuff.filled > 0 {
        return 1;
    }
    mtctx.allJobsCompleted = mtctx.frameEnded;
    if end == ZSTD_EndDirective::ZSTD_e_end {
        (mtctx.frameEnded == 0) as usize
    } else {
        0
    }
}

/// Port of `ZSTDMT_createCCtx_advanced_internal`.
pub fn ZSTDMT_createCCtx_advanced_internal(
    mut nbWorkers: u32,
    cMem: ZSTD_customMem,
    threadPool: Option<&POOL_ctx>,
    rayonThreadPool: Option<&std::sync::Arc<rayon::ThreadPool>>,
) -> Option<Box<ZSTDMT_CCtx>> {
    if nbWorkers < 1 {
        return None;
    }
    nbWorkers = nbWorkers.min(ZSTDMT_NBWORKERS_MAX);
    if !ZSTD_customMem_validate(cMem) {
        return None;
    }
    let mut nbJobs = nbWorkers + 2;
    let jobs = ZSTDMT_createJobsTable(&mut nbJobs, cMem)?;
    let mut mtctx = crate::common::try_box(ZSTDMT_CCtx::default())?;
    mtctx.params.nbWorkers = nbWorkers as i32;
    mtctx.cMem = cMem;
    mtctx.threadPoolRef = threadPool.cloned();
    mtctx.rayonThreadPoolRef = rayonThreadPool.cloned();
    if threadPool.is_none() && rayonThreadPool.is_none() {
        mtctx.threadPool = Some(ZSTD_createThreadPool(nbWorkers as usize)?);
    }
    mtctx.jobReceivers.try_reserve_exact(jobs.len()).ok()?;
    mtctx.jobReceivers.resize_with(jobs.len(), || None);
    mtctx.jobs = jobs;
    mtctx.jobIDMask = nbJobs - 1;
    mtctx.bufPool = ZSTDMT_createBufferPool(ZSTDMT_bufPoolMaxNbBuffers(nbWorkers), cMem);
    mtctx.cctxPool = ZSTDMT_createCCtxPool(nbWorkers as i32, cMem);
    mtctx.seqPool = ZSTDMT_createSeqPool(nbWorkers, cMem);
    if mtctx.bufPool.is_none() || mtctx.cctxPool.is_none() || mtctx.seqPool.is_none() {
        return None;
    }
    Some(mtctx)
}

/// Port of `ZSTDMT_initCStream_internal`.
pub fn ZSTDMT_initCStream_internal(
    mtctx: &mut ZSTDMT_CCtx,
    dict: &[u8],
    dictContentType: ZSTD_dictContentType_e,
    cdict: Option<&crate::compress::zstd_compress::ZSTD_CDict>,
    mut params: ZSTD_CCtx_params,
    pledgedSrcSize: u64,
) -> usize {
    use crate::common::error::{ERR_isError, ErrorCode, ERROR};
    // params supposed partially fully validated at this point (upstream
    // asserts it). Rust: callers that bypass ZSTD_CCtx_init_compressStream2
    // (transparent init, internal tests) may pass unresolved cParams.
    if params.cParams.windowLog == 0 {
        params.cParams = ZSTD_getCParamsFromCCtxParams(
            &params,
            pledgedSrcSize,
            0,
            ZSTD_CParamMode_e::ZSTD_cpm_noAttachDict,
        );
    }
    debug_assert!(dict.is_empty() || cdict.is_none()); // either dict or cdict, not both

    // init
    ZSTDMT_waitForPendingJobs(mtctx); // before resizing the pools they use
    if params.nbWorkers != mtctx.params.nbWorkers {
        let resize_error = ZSTDMT_resize(mtctx, params.nbWorkers as u32);
        if ERR_isError(resize_error) {
            return resize_error;
        }
    }
    if mtctx.threadPool.is_none() && mtctx.threadPoolRef.is_none() && mtctx.rayonThreadPoolRef.is_none() {
        let Some(pool) = ZSTD_createThreadPool(params.nbWorkers as usize) else {
            return ERROR(ErrorCode::MemoryAllocation);
        };
        mtctx.threadPool = Some(pool);
    }
    if params.jobSize != 0 {
        params.jobSize = params.jobSize.clamp(ZSTDMT_JOBSIZE_MIN, ZSTDMT_JOBSIZE_MAX);
    }
    mtctx.params = params;
    mtctx.frameContentSize = pledgedSrcSize;
    mtctx.targetPrefixSize = ZSTDMT_computeOverlapSize(&mtctx.params);
    mtctx.targetSectionSize = if mtctx.params.jobSize == 0 {
        1usize << ZSTDMT_computeTargetJobLog(&mtctx.params)
    } else {
        mtctx.params.jobSize
    };
    if mtctx.params.rsyncable != 0 {
        let jobSizeKB = (mtctx.targetSectionSize >> 10)
            .max(1)
            .min(u32::MAX as usize) as u32;
        let rsyncBits = ZSTD_highbit32(jobSizeKB) + 10;
        mtctx.rsync.hash = 0;
        mtctx.rsync.hitMask = if rsyncBits >= 64 {
            u64::MAX
        } else {
            (1u64 << rsyncBits) - 1
        };
        mtctx.rsync.primePower = ZSTD_rollingHash_primePower(RSYNC_LENGTH as u32);
    } else {
        mtctx.rsync = RSyncState_t::default();
    }
    if mtctx.targetSectionSize < mtctx.targetPrefixSize {
        mtctx.targetSectionSize = mtctx.targetPrefixSize;
    }
    if let Some(bufPool) = mtctx.bufPool.as_mut() {
        ZSTDMT_setBufferSize(
            bufPool,
            crate::compress::zstd_compress::ZSTD_compressBound(mtctx.targetSectionSize),
        );
    }
    let windowSize = if mtctx.params.ldmParams.enableLdm == ZSTD_ParamSwitch_e::ZSTD_ps_enable {
        1usize << mtctx.params.cParams.windowLog
    } else {
        0
    };
    let nbSlackBuffers = 2 + usize::from(mtctx.targetPrefixSize > 0);
    let slackSize = mtctx.targetSectionSize as u64 * nbSlackBuffers as u64;
    // Compute the total size, and always have enough slack
    let nbWorkers = mtctx.params.nbWorkers.max(1) as u64;
    let sectionsSize = mtctx.targetSectionSize as u64 * nbWorkers;
    let capacity64 = (windowSize as u64).max(sectionsSize) + slackSize;
    // The totals are computed in 64 bits because on 32-bit builds they can
    // exceed the range of size_t. They would wrap, and the round buffer
    // would be too small (or not allocated at all). Reject such sizes instead.
    let roundBuffCapacity = capacity64 as usize;
    if roundBuffCapacity as u64 != capacity64 {
        return ERROR(ErrorCode::MemoryAllocation); // round buffer size overflow
    }
    if mtctx.roundBuff.capacity < roundBuffCapacity {
        // All previous jobs have joined. Release their round buffer
        // before reserving its replacement, as upstream does.
        mtctx.roundBuff.buffer = Buffer::default();
        mtctx.roundBuff.capacity = 0;
        if !mtctx.roundBuff.buffer.try_grow(roundBuffCapacity) {
            return crate::common::error::ERROR(crate::common::error::ErrorCode::MemoryAllocation);
        }
        mtctx.roundBuff.capacity = roundBuffCapacity;
    }
    mtctx.jobReady = 0;
    mtctx.doneJobID = 0;
    mtctx.nextJobID = 0;
    mtctx.frameEnded = 0;
    mtctx.allJobsCompleted = 0;
    mtctx.consumed = 0;
    mtctx.produced = 0;
    crate::common::xxhash::XXH64_reset(&mut mtctx.xxhState, 0);
    // Upstream resets the input buffer here too (zstdmt_compress.c:1357).
    // A borrowed view must not survive the round-buffer reallocation above.
    mtctx.inBuff.buffer = Buffer::default();
    mtctx.inBuff.filled = 0;
    mtctx.inBuff.prefix = Range::default();
    mtctx.inBuff.prefixInRoundBuffer = false;
    mtctx.roundBuff.pos = 0;

    // update dictionary
    mtctx.cdictLocal = None;
    mtctx.cdict = None;
    mtctx.prefixDict.clear();
    if !dict.is_empty() {
        if dictContentType == ZSTD_dictContentType_e::ZSTD_dct_rawContent {
            if mtctx.prefixDict.try_reserve_exact(dict.len()).is_err() {
                return crate::common::error::ERROR(crate::common::error::ErrorCode::MemoryAllocation);
            }
            mtctx.prefixDict.extend_from_slice(dict);
            mtctx.inBuff.prefix = Range {
                start: mtctx.prefixDict.as_ptr() as usize,
                size: dict.len(),
            };
        } else {
            // note : a loadPrefix becomes an internal CDict (by reference
            // upstream; Rust CDicts hold their own copy)
            let Some(cdictLocal) = crate::compress::zstd_compress::ZSTD_createCDict_advanced(
                dict,
                crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef,
                dictContentType,
                params.cParams,
            ) else {
                return crate::common::error::ERROR(crate::common::error::ErrorCode::MemoryAllocation);
            };
            mtctx.cdictLocal = Some(*cdictLocal);
            mtctx.cdict = mtctx.cdictLocal.clone();
        }
    } else {
        mtctx.cdict = cdict.cloned();
    }

    if let Some(seqPool) = mtctx.seqPool.as_mut() {
        if ZSTDMT_serialState_reset(
            &mut mtctx.serial,
            seqPool,
            mtctx.params,
            mtctx.targetSectionSize,
            dict,
            dictContentType,
        ) != 0
        {
            return crate::common::error::ERROR(crate::common::error::ErrorCode::MemoryAllocation);
        }
    } else {
        mtctx.serial = SerialState {
            nextJobID: 0,
            params: mtctx.params,
            ldmState: None,
            ldmDict: Vec::new(),
        };
    }
    0
}

/// Port of `ZSTDMT_compressionJob`.
///
/// # Safety
///
/// `job.src` and `job.prefix` must be readable, live ranges (see
/// `range_as_slice`) that nobody writes until this call returns. Jobs
/// built by `ZSTDMT_createCompressionJob` satisfy this until they are
/// joined; a stale clone of a job whose MT context has since moved on
/// does not.
pub unsafe fn ZSTDMT_compressionJob(job: &mut ZSTDMT_jobDescription, cctx: &mut Box<ZSTD_CCtx>) {
    use crate::common::error::{ErrorCode, ERROR};
    // The worker's copy is only published on return. Like upstream, a
    // finished job accounts for its input even when compression failed.
    job.consumed = job.src.size;
    let mut jobParams = job.params;
    if job.jobID != 0 {
        jobParams.fParams.checksumFlag = 0;
    }
    jobParams.ldmEnable = ZSTD_ParamSwitch_e::ZSTD_ps_disable;
    jobParams.ldmParams.enableLdm = ZSTD_ParamSwitch_e::ZSTD_ps_disable;
    jobParams.nbWorkers = 0;
    jobParams.extSeqProdState = 0;
    jobParams.extSeqProdFunc = None;
    // Upstream sets forceMaxWindow (and clears deterministicRefPrefix)
    // only when no CDict is used; a first job with a CDict keeps the
    // caller's forceMaxWindow.
    if job.cdict.is_none() {
        jobParams.forceWindow = (job.firstJob == 0) as i32;
        if job.firstJob == 0 {
            jobParams.deterministicRefPrefix = 0;
        }
    }

    if job.lastJob != 0 && job.src.size == 0 && job.jobID > 0 {
        ZSTDMT_writeLastEmptyBlock(job);
        return;
    }

    let bound = ZSTD_compressBound(job.src.size.max(1));
    if !job.dstBuff.try_grow(bound) {
        job.cSize = ERROR(ErrorCode::MemoryAllocation);
        return;
    }

    // Upstream passes `job->prefix.start` and `job->src.start`, which are
    // adjacent in the round buffer, so the window sees one contiguous
    // segment (prefix, then input). Rust: give both as one buffer
    // (window memory `ZSTD_winMem::Input`); `range_as_slice` ranges point
    // into buffers owned by the MT context.
    let adjacent = job.prefix.size == 0 || job.has_contiguous_prefix();
    // Not adjacent (the first job's prefix is a raw-content dictionary):
    // compress the input alone, with the prefix as a separate (copied)
    // dictionary; the window then holds it as extDict, as upstream's.
    // SAFETY (both arms): by this function's contract `job.src` and
    // `job.prefix` are live and unwritten until it returns. In the adjacent
    // case the prefix ends exactly where the source starts inside the round
    // buffer (`has_contiguous_prefix`), so `prefix.start..src.end()` is one
    // live range of the same allocation.
    let (mem, prefixSize) = if adjacent {
        (
            unsafe {
                range_as_slice(Range {
                    start: if job.prefix.size != 0 {
                        job.prefix.start
                    } else {
                        job.src.start
                    },
                    size: job.prefix.size + job.src.size,
                })
            },
            job.prefix.size,
        )
    } else {
        (unsafe { range_as_slice(job.src) }, 0)
    };
    let srcSize = job.src.size;

    let pledgedSrcSize = if job.firstJob != 0 {
        job.fullFrameSize
    } else {
        job.src.size as u64
    };
    let prefixSrc = crate::compress::zstd_compress::ZSTD_src::input(mem, 0, prefixSize);
    let initError = if let Some(cdict) = job.cdict.clone() {
        debug_assert!(job.firstJob != 0); // only allowed for first job
        ZSTD_compressBegin_advanced_internal(
            cctx,
            None,
            ZSTD_dictContentType_e::ZSTD_dct_auto,
            crate::compress::zstd_fast::ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast,
            Some(&cdict),
            &jobParams,
            job.fullFrameSize,
        )
    } else if adjacent {
        ZSTD_compressBegin_advanced_internal(
            cctx,
            if prefixSize != 0 { Some(&prefixSrc) } else { None },
            ZSTD_dictContentType_e::ZSTD_dct_rawContent,
            crate::compress::zstd_fast::ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast,
            None,
            &jobParams,
            pledgedSrcSize,
        )
    } else {
        crate::compress::zstd_compress::ZSTD_compressBegin_ownDict(
            cctx,
            // SAFETY: `job.prefix` is live and unwritten for this call (the
            // function's contract); here it is the `prefixDict` copy.
            unsafe { range_as_slice(job.prefix) },
            ZSTD_dictContentType_e::ZSTD_dct_rawContent,
            crate::compress::zstd_fast::ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast,
            None,
            &jobParams,
            pledgedSrcSize,
            crate::compress::zstd_compress::ZSTD_buffered_policy_e::ZSTDb_not_buffered,
        )
    };
    if crate::common::error::ERR_isError(initError) {
        job.cSize = initError;
        return;
    }

    // The current MT shim handles pre-generated raw sequences and
    // disables in-worker LDM itself. Keep the worker CCtx aligned
    // with that model even if begin/reset helpers preserved caller-
    // level advanced knobs.
    cctx.requestedParams.ldmEnable = ZSTD_ParamSwitch_e::ZSTD_ps_disable;
    cctx.appliedParams.ldmEnable = ZSTD_ParamSwitch_e::ZSTD_ps_disable;
    cctx.requestedParams.ldmParams.enableLdm = ZSTD_ParamSwitch_e::ZSTD_ps_disable;
    cctx.appliedParams.ldmParams.enableLdm = ZSTD_ParamSwitch_e::ZSTD_ps_disable;
    cctx.requestedParams.extSeqProdState = 0;
    cctx.appliedParams.extSeqProdState = 0;
    cctx.requestedParams.extSeqProdFunc = None;
    cctx.appliedParams.extSeqProdFunc = None;

    ZSTDMT_serialState_applySequences(
        &SerialState {
            nextJobID: job.jobID + 1,
            params: job.params,
            ldmState: None,
            ldmDict: Vec::new(),
        },
        cctx,
        &mut job.rawSeqStore,
    );

    let op = 0usize;
    if job.firstJob == 0 {
        let hSize = ZSTD_compressContinue_public(
            cctx,
            &mut job.dstBuff.data[op..],
            crate::compress::zstd_compress::ZSTD_src::input(mem, prefixSize, 0),
        );
        if crate::common::error::ERR_isError(hSize) {
            job.cSize = hSize;
            return;
        }
        ZSTD_invalidateRepCodes(cctx);
    }

    // Compress the entire job by smaller chunks, as upstream (chunk
    // boundaries steer block splitting).
    let chunkSize = 4 * crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX;
    let nbChunks = srcSize.div_ceil(chunkSize);
    let mut ip = prefixSize;
    let mut op = op;
    for _chunkNb in 1..nbChunks {
        let cSize = ZSTD_compressContinue_public(
            cctx,
            &mut job.dstBuff.data[op..],
            crate::compress::zstd_compress::ZSTD_src::input(mem, ip, chunkSize),
        );
        if crate::common::error::ERR_isError(cSize) {
            job.cSize = cSize;
            return;
        }
        ip += chunkSize;
        op += cSize;
        job.cSize += cSize;
    }
    let mut cSize = 0;
    if nbChunks > 0 || job.lastJob != 0 {
        let lastBlockSize1 = srcSize & (chunkSize - 1);
        let lastBlockSize = if lastBlockSize1 == 0 && srcSize >= chunkSize {
            chunkSize
        } else {
            lastBlockSize1
        };
        cSize = if job.lastJob != 0 {
            ZSTD_compressEnd_public(
                cctx,
                &mut job.dstBuff.data[op..],
                crate::compress::zstd_compress::ZSTD_src::input(mem, ip, lastBlockSize),
            )
        } else {
            ZSTD_compressContinue_public(
                cctx,
                &mut job.dstBuff.data[op..],
                crate::compress::zstd_compress::ZSTD_src::input(mem, ip, lastBlockSize),
            )
        };
        if crate::common::error::ERR_isError(cSize) {
            job.cSize = cSize;
            return;
        }
    }

    ZSTD_CCtx_trace(cctx, 0);
    job.cSize += cSize;
}

/// Port of `ZSTDMT_createCCtx`. Allocates the MT context header and
/// its owned job/pool scaffolding.
pub fn ZSTDMT_createCCtx(nbWorkers: u32) -> Option<Box<ZSTDMT_CCtx>> {
    ZSTDMT_createCCtx_advanced_internal(nbWorkers, ZSTD_customMem::default(), None, None)
}

/// Port of `ZSTDMT_createCCtx_advanced`. The upstream internal helper
/// also accepts an optional external thread-pool pointer; the current
/// Rust port owns its worker threads internally and therefore only
/// exposes the public `(nbWorkers, customMem)` surface.
pub fn ZSTDMT_createCCtx_advanced(
    nbWorkers: u32,
    cMem: ZSTD_customMem,
) -> Option<Box<ZSTDMT_CCtx>> {
    ZSTDMT_createCCtx_advanced_internal(nbWorkers, cMem, None, None)
}

/// Port of `ZSTDMT_freeCCtx`. Drops the Box; returns 0.
pub fn ZSTDMT_freeCCtx(mtctx: Option<Box<ZSTDMT_CCtx>>) -> usize {
    let Some(mut mtctx) = mtctx else {
        return 0;
    };
    ZSTDMT_waitForPendingJobs(&mut mtctx); // a shared pool is not stopped below
    POOL_free(mtctx.threadPool.take()); // stop and free worker threads (own pool only)
    ZSTDMT_releaseAllJobResources(&mut mtctx); // release job resources into pools first
    let nbJobs = mtctx.jobIDMask + 1;
    ZSTDMT_freeJobsTable(&mut mtctx.jobs, nbJobs, mtctx.cMem);
    ZSTDMT_freeBufferPool(mtctx.bufPool.take());
    ZSTDMT_freeCCtxPool(mtctx.cctxPool.take());
    ZSTDMT_freeSeqPool(mtctx.seqPool.take());
    mtctx.threadPoolRef = None;
    mtctx.rayonThreadPoolRef = None;
    ZSTDMT_serialState_free(&mut mtctx.serial);
    mtctx.roundBuff.buffer = Buffer::default();
    mtctx.roundBuff.capacity = 0;
    mtctx.roundBuff.pos = 0;
    0
}

/// Port of `ZSTDMT_isFrameEnded`: 1 once the last job of the current frame
/// is created; remaining input then belongs to the next frame.
#[inline]
pub fn ZSTDMT_isFrameEnded(mtctx: &ZSTDMT_CCtx) -> u32 {
    mtctx.frameEnded
}

/// Port of `ZSTDMT_compressStream_generic`. Jobs are dispatched onto
/// background worker threads and flushed in-order through the
/// existing MT context/job buffering state machine.
pub fn ZSTDMT_compressStream_generic(
    mtctx: &mut ZSTDMT_CCtx,
    output: &mut [u8],
    output_pos: &mut usize,
    input: &[u8],
    input_pos: &mut usize,
    end_op: crate::compress::zstd_compress::ZSTD_EndDirective,
) -> usize {
    use crate::common::error::{ERR_isError, ErrorCode, ERROR};
    use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;

    if *output_pos > output.len() || *input_pos > input.len() {
        return ERROR(ErrorCode::Generic);
    }
    if mtctx.frameEnded != 0 && end_op == ZSTD_EndDirective::ZSTD_e_continue {
        return ERROR(ErrorCode::StageWrong);
    }

    if mtctx.params.cParams.windowLog == 0 {
        let mut params = mtctx.params;
        ZSTD_CCtxParams_init(&mut params, ZSTD_CLEVEL_DEFAULT);
        params.nbWorkers = params.nbWorkers.max(1);
        let init = ZSTDMT_initCStream_internal(
            mtctx,
            &[],
            ZSTD_dictContentType_e::ZSTD_dct_auto,
            None,
            params,
            ZSTD_CONTENTSIZE_UNKNOWN,
        );
        if ERR_isError(init) {
            return init;
        }
    }

    let mut forwardInputProgress = false;
    let mut effective_end = end_op;

    // fill input buffer.
    // Once the last job of the frame is created, remaining input belongs to
    // the next frame: it is left untouched, like the single-thread path does.
    // No job can follow the last one.
    if mtctx.jobReady == 0 && mtctx.frameEnded == 0 && *input_pos < input.len() {
        if mtctx.inBuff.buffer.capacity() == 0 {
            debug_assert_eq!(mtctx.inBuff.filled, 0);
            let _ = ZSTDMT_tryGetInputRange(mtctx);
        }
        if mtctx.inBuff.buffer.capacity() != 0 {
            let syncPoint = findSynchronizationPoint(mtctx, input, *input_pos);
            if syncPoint.flush != 0 && effective_end == ZSTD_EndDirective::ZSTD_e_continue {
                effective_end = ZSTD_EndDirective::ZSTD_e_flush;
            }
            let to_load = syncPoint
                .toLoad
                .min(input.len().saturating_sub(*input_pos))
                .min(mtctx.targetSectionSize.saturating_sub(mtctx.inBuff.filled));
            if !ZSTDMT_copyToInputBuffer(mtctx, &input[*input_pos..*input_pos + to_load]) {
                return ERROR(ErrorCode::Generic);
            }
            *input_pos += to_load;
            mtctx.inBuff.filled += to_load;
            forwardInputProgress = to_load > 0;
        }
    }

    if *input_pos < input.len() && effective_end == ZSTD_EndDirective::ZSTD_e_end {
        effective_end = ZSTD_EndDirective::ZSTD_e_flush;
    }

    let should_create_job = mtctx.inBuff.filled >= mtctx.targetSectionSize
        || (effective_end != ZSTD_EndDirective::ZSTD_e_continue && mtctx.inBuff.filled > 0)
        || (effective_end == ZSTD_EndDirective::ZSTD_e_end && mtctx.frameEnded == 0);

    if mtctx.jobReady == 0 && should_create_job {
        let create = ZSTDMT_createCompressionJob(mtctx, mtctx.inBuff.filled, effective_end);
        if ERR_isError(create) {
            return create;
        }
    }

    let can_wait = !forwardInputProgress && *output_pos < output.len();
    if mtctx.jobReady != 0 {
        let wJobID = (mtctx.nextJobID & mtctx.jobIDMask) as usize;
        let job = &mtctx.jobs[wJobID];
        let already_complete = job.lastJob != 0 && job.src.size == 0 && job.jobID > 0;
        // A submitted job can provide output while the new job waits for a slot.
        let wait_for_slot = can_wait
            && mtctx.doneJobID == mtctx.nextJobID
            && (*input_pos < input.len() || end_op != ZSTD_EndDirective::ZSTD_e_continue);
        let submitted = if already_complete {
            true
        } else {
            match ZSTDMT_spawnCompressionJob(mtctx, wJobID, wait_for_slot) {
                Ok(submitted) => submitted,
                Err(error) => return error,
            }
        };
        if submitted {
            mtctx.nextJobID += 1;
            mtctx.jobReady = 0;
        }
    }

    let remaining = ZSTDMT_flushProduced(
        mtctx,
        output,
        output_pos,
        can_wait as u32,
        effective_end,
    );
    if *input_pos < input.len() && mtctx.frameEnded == 0 {
        // input not consumed : do not end flush yet
        remaining.max(1)
    } else {
        remaining
    }
}

/// Port of `ZSTDMT_sizeof_CCtx`. Counts the resident job table, pools,
/// round buffer and local dictionary and LDM storage.
#[inline]
pub fn ZSTDMT_sizeof_CCtx(mtctx: &ZSTDMT_CCtx) -> usize {
    core::mem::size_of::<ZSTDMT_CCtx>()
        + mtctx.jobs.capacity() * core::mem::size_of::<ZSTDMT_jobDescription>()
        + mtctx.jobReceivers.capacity()
            * core::mem::size_of::<Option<Mutex<ZSTDMT_jobCompletion>>>()
        + mtctx
            .bufPool
            .as_ref()
            .map(|p| ZSTDMT_sizeof_bufferPool(p))
            .unwrap_or(0)
        + mtctx
            .cctxPool
            .as_ref()
            .map(|p| ZSTDMT_sizeof_CCtxPool(p))
            .unwrap_or(0)
        + mtctx
            .seqPool
            .as_ref()
            .map(|p| ZSTDMT_sizeof_seqPool(p))
            .unwrap_or(0)
        + if let Some(pool) = mtctx.threadPool.as_ref() {
            POOL_sizeof(pool)
        } else if let Some(pool) = mtctx.threadPoolRef.as_ref() {
            POOL_sizeof(pool)
        } else if mtctx.rayonThreadPoolRef.is_some() {
            core::mem::size_of::<rayon::ThreadPool>()
        } else {
            0
        }
        + mtctx.roundBuff.buffer.data.capacity()
        + mtctx.prefixDict.capacity()
        + mtctx.serial.ldmDict.capacity()
        + mtctx.cdictLocal.as_ref().map_or(0, crate::compress::zstd_compress::ZSTD_sizeof_CDict)
        + mtctx.serial.ldmState.as_ref().map_or(
            0, crate::compress::zstd_compress::ZSTD_sizeof_ldmState_allocated,
        )
}

/// Port of `ZSTDMT_toFlushNow`.
#[inline]
pub fn ZSTDMT_toFlushNow(mtctx: &ZSTDMT_CCtx) -> usize {
    let jobID = mtctx.doneJobID;
    if jobID == mtctx.nextJobID {
        return 0;
    }

    let wJobID = (jobID & mtctx.jobIDMask) as usize;
    let Some(jobPtr) = mtctx.jobs.get(wJobID) else {
        return 0;
    };
    let (_, cResult) = ZSTDMT_jobProgress(mtctx, wJobID, jobPtr);
    let produced = if crate::common::error::ERR_isError(cResult) {
        0
    } else {
        cResult
    };
    let flushed = if crate::common::error::ERR_isError(cResult) {
        0
    } else {
        jobPtr.dstFlushed
    };
    produced.saturating_sub(flushed)
}

/// Port of `ZSTDMT_nextInputSizeHint`. Suggests the remaining space in
/// the current target section; when the section is exactly full,
/// upstream wraps back to a full-section hint.
#[inline]
pub fn ZSTDMT_nextInputSizeHint(mtctx: &ZSTDMT_CCtx) -> usize {
    let hint = mtctx.targetSectionSize.saturating_sub(mtctx.inBuff.filled);
    if hint == 0 {
        mtctx.targetSectionSize
    } else {
        hint
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zstdmt_api_surface_stubs_behave_safely() {
        // The MT context now owns live worker-pool scaffolding; this
        // test keeps the surface-level API contracts pinned.
        use crate::compress::zstd_compress::ZSTD_EndDirective;

        // Creator now constructs the owned MT context scaffolding for
        // positive worker counts.
        let ctx = ZSTDMT_createCCtx(1).expect("mt ctx");
        assert_eq!(ctx.params.nbWorkers, 1);
        assert_eq!(ctx.jobIDMask + 1, 4);
        assert!(ctx.bufPool.is_some());
        assert!(ctx.cctxPool.is_some());
        assert!(ctx.seqPool.is_some());
        assert_eq!(
            ctx.bufPool.as_ref().unwrap().totalBuffers,
            ZSTDMT_bufPoolMaxNbBuffers(1) as usize
        );
        assert_eq!(
            ctx.seqPool.as_ref().unwrap().totalBuffers,
            ZSTDMT_seqPoolMaxNbBuffers(1) as usize
        );
        let advanced =
            ZSTDMT_createCCtx_advanced(1, ZSTD_customMem::default()).expect("advanced mt ctx");
        assert_eq!(advanced.params.nbWorkers, 1);
        assert!(ZSTDMT_createCCtx(0).is_none());
        assert!(ZSTDMT_createCCtx_advanced(0, ZSTD_customMem::default()).is_none());

        // Free accepts None without panicking.
        assert_eq!(ZSTDMT_freeCCtx(None), 0);

        // Size / flush-now queries work on a default empty ctx.
        let empty = ZSTDMT_CCtx::default();
        assert_eq!(
            ZSTDMT_sizeof_CCtx(&empty),
            core::mem::size_of::<ZSTDMT_CCtx>()
        );
        assert_eq!(ZSTDMT_toFlushNow(&empty), 0);
        assert_eq!(ZSTDMT_nextInputSizeHint(&empty), ZSTD_BLOCKSIZE_MAX);

        let live_size = ZSTDMT_sizeof_CCtx(&ctx);
        assert!(live_size > core::mem::size_of::<ZSTDMT_CCtx>());

        let mut params = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init(&mut params, 3);
        params.nbWorkers = 1;
        let mut mt = ZSTDMT_createCCtx(1).expect("mt");
        assert_eq!(ZSTDMT_initCStream_internal(&mut mt, &[], ZSTD_dictContentType_e::ZSTD_dct_auto, None, params, 1), 0);
        let mut dst = [0u8; 128];
        let mut dp = 0usize;
        let mut sp = 0usize;
        let mut rc = ZSTDMT_compressStream_generic(
            &mut mt,
            &mut dst,
            &mut dp,
            b"x",
            &mut sp,
            ZSTD_EndDirective::ZSTD_e_end,
        );
        let empty = [];
        while rc != 0 {
            let mut empty_pos = 0usize;
            rc = ZSTDMT_compressStream_generic(
                &mut mt,
                &mut dst,
                &mut dp,
                &empty,
                &mut empty_pos,
                ZSTD_EndDirective::ZSTD_e_end,
            );
        }
        assert_eq!(rc, 0);
        assert_eq!(sp, 1);
        assert!(dp > 0);
    }

    #[test]
    fn zstdmt_next_input_size_hint_tracks_remaining_section_space() {
        let mut mt = ZSTDMT_CCtx::default();
        mt.targetSectionSize = 1024;
        mt.inBuff.filled = 100;
        assert_eq!(ZSTDMT_nextInputSizeHint(&mt), 924);

        mt.inBuff.filled = 1024;
        assert_eq!(ZSTDMT_nextInputSizeHint(&mt), 1024);
    }

    #[test]
    fn zstdmt_header_constants_match_upstream_defaults() {
        #[cfg(target_pointer_width = "32")]
        assert_eq!(ZSTDMT_NBWORKERS_MAX, 64);
        #[cfg(not(target_pointer_width = "32"))]
        assert_eq!(ZSTDMT_NBWORKERS_MAX, 256);
        assert_eq!(ZSTDMT_JOBSIZE_MIN, 512 * 1024);
        assert_eq!(RSYNC_MIN_BLOCK_SIZE, ZSTD_BLOCKSIZE_MAX);
    }

    #[test]
    fn zstdmt_ldm_target_job_log_uses_strategy_cycle_log() {
        let mut params = ZSTD_CCtx_params::default();
        params.ldmParams.enableLdm = ZSTD_ParamSwitch_e::ZSTD_ps_enable;
        params.cParams.chainLog = 20;
        params.cParams.strategy = 6;

        assert_eq!(ZSTDMT_computeTargetJobLog(&params), 22);

        params.cParams.strategy = 5;
        assert_eq!(ZSTDMT_computeTargetJobLog(&params), 23);
    }

    #[test]
    fn S48_target_job_log_is_capped_at_256MB_on_32bit() {
        // upstream S48: ZSTDMT_JOBLOG_MAX is 28 (256 MB) on 32-bit, 30 on 64-bit
        let (jobLogMax, jobSizeMax) = if crate::common::mem::MEM_32bits() != 0 { (28, 256 << 20) } else { (30, 1024 << 20) };
        assert_eq!((ZSTDMT_JOBLOG_MAX, ZSTDMT_JOBSIZE_MAX), (jobLogMax, jobSizeMax));
        let mut params = ZSTD_CCtx_params::default();
        params.ldmParams.enableLdm = ZSTD_ParamSwitch_e::ZSTD_ps_disable;
        params.cParams.windowLog = 30;
        assert_eq!(ZSTDMT_computeTargetJobLog(&params), jobLogMax);
    }

    #[test]
    fn zstdmt_resize_borrowed_buffer_preserves_existing_bytes() {
        let backing = [1u8, 2, 3, 4];
        let pool = ZSTDMT_bufferPool {
            bufferSize: 8,
            totalBuffers: 1,
            buffers: Vec::new(),
            _cMem: ZSTD_customMem::default(),
        };
        let borrowed = Buffer::borrowed(backing.as_ptr() as usize, backing.len());

        // SAFETY: `backing` outlives the call and is not written during it.
        let resized = unsafe { ZSTDMT_resizeBuffer(&pool, borrowed) };

        assert_eq!(resized.capacity(), 8);
        assert_eq!(&resized.data[..backing.len()], &backing);
        assert_eq!(&resized.data[backing.len()..], &[0, 0, 0, 0]);
    }

    #[test]
    fn zstdmt_update_cparams_while_compressing_rederives_but_preserves_windowlog() {
        use crate::decompress::zstd_decompress::ZSTD_CONTENTSIZE_UNKNOWN;

        let mut mt = ZSTDMT_CCtx::default();
        mt.params.cParams.windowLog = 23;

        let mut params = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init(&mut params, 9);
        params.cParams.windowLog = 18;
        params.cParams.hashLog = 9;
        params.cParams.chainLog = 9;

        ZSTDMT_updateCParams_whileCompressing(&mut mt, &params);

        let mut expected = ZSTD_getCParamsFromCCtxParams(
            &params,
            ZSTD_CONTENTSIZE_UNKNOWN,
            0,
            ZSTD_CParamMode_e::ZSTD_cpm_noAttachDict,
        );
        expected.windowLog = 23;

        assert_eq!(mt.params.compressionLevel, 9);
        assert_eq!(mt.params.cParams.windowLog, 23);
        assert_eq!(mt.params.cParams.hashLog, expected.hashLog);
        assert_eq!(mt.params.cParams.chainLog, expected.chainLog);
        assert_eq!(mt.params.cParams.strategy, expected.strategy);
    }

    #[test]
    fn zstdmt_sequence_pool_reuses_typed_storage() {
        let mut pool = ZSTDMT_createSeqPool(1, ZSTD_customMem::default()).unwrap();
        ZSTDMT_setNbSeq(&mut pool, 128);
        let mut first = ZSTDMT_getSeq(Some(&mut pool), 128).unwrap();
        let allocation = first.seq.as_ptr();
        first.seq[0].offset = 10;
        first.size = 1;
        first.pos = 1;
        ZSTDMT_releaseSeq(&mut pool, first);
        let reused = ZSTDMT_getSeq(Some(&mut pool), 128).unwrap();
        assert_eq!(reused.seq.as_ptr(), allocation);
        assert_eq!(reused.seq[0].offset, 0);
        assert_eq!((reused.pos, reused.size, reused.capacity), (0, 0, 128));
    }

    #[test]
    fn zstdmt_serial_reset_reuses_ldm_tables_across_frames() {
        let mut pool = ZSTDMT_createSeqPool(1, ZSTD_customMem::default()).unwrap();
        let mut params = ZSTD_CCtx_params::default();
        params.cParams = crate::compress::zstd_compress::ZSTD_getCParams(3, 0, 0);
        params.ldmParams.enableLdm = ZSTD_ParamSwitch_e::ZSTD_ps_enable;
        params.ldmParams.hashLog = 8;
        params.ldmParams.bucketSizeLog = 4;
        params.ldmParams.hashRateLog = 4;
        let mut serial = SerialState::default();
        let reset = |serial: &mut SerialState, pool: &mut ZSTDMT_seqPool, p| {
            ZSTDMT_serialState_reset(serial, pool, p, 1 << 20, &[], ZSTD_dictContentType_e::ZSTD_dct_auto)
        };
        assert_eq!(reset(&mut serial, &mut pool, params), 0);
        let state = serial.ldmState.as_mut().unwrap();
        let table = state.hashTable.as_ptr();
        let buckets = state.bucketOffsets.as_ptr();
        state.hashTable[0].offset = 20;
        state.bucketOffsets[0] = 3;
        let mut disabled = params;
        disabled.ldmParams.enableLdm = ZSTD_ParamSwitch_e::ZSTD_ps_disable;
        assert_eq!(reset(&mut serial, &mut pool, disabled), 0);
        assert_eq!(reset(&mut serial, &mut pool, params), 0);
        let state = serial.ldmState.as_ref().unwrap();
        assert_eq!(state.hashTable.as_ptr(), table);
        assert_eq!(state.bucketOffsets.as_ptr(), buckets);
        assert_eq!(state.hashTable[0].offset, 0);
        assert_eq!(state.bucketOffsets[0], 0);
    }

    #[test]
    fn zstdmt_create_job_prepares_ldm_sequences_serially() {
        let mut params = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init(&mut params, 3);
        params.nbWorkers = 1;
        params.ldmEnable = ZSTD_ParamSwitch_e::ZSTD_ps_enable;
        params.ldmParams.enableLdm = ZSTD_ParamSwitch_e::ZSTD_ps_enable;
        params.ldmParams.minMatchLength = 64;
        params.ldmParams.hashLog = 8;
        params.ldmParams.bucketSizeLog = 4;
        params.ldmParams.hashRateLog = 4;

        let mut mt = ZSTDMT_createCCtx(1).expect("mt");
        assert_eq!(ZSTDMT_initCStream_internal(&mut mt, &[], ZSTD_dictContentType_e::ZSTD_dct_auto, None, params, 0), 0);

        // Job input lives in the round buffer, as upstream.
        let src = vec![b'a'; 4096];
        assert_eq!(ZSTDMT_tryGetInputRange(&mut mt), 1);
        assert!(ZSTDMT_copyToInputBuffer(&mut mt, &src));
        mt.inBuff.filled = src.len();

        assert_eq!(
            ZSTDMT_createCompressionJob(&mut mt, src.len(), ZSTD_EndDirective::ZSTD_e_end),
            0
        );
        let job = &mt.jobs[0];
        assert!(job.rawSeqStore.capacity > 0);
        // The serial LDM window now covers the job input.
        let window = mt.serial.ldmState.as_ref().expect("ldm state").window;
        assert_eq!(
            window.nextSrc - crate::compress::match_state::ZSTD_WINDOW_START_INDEX,
            src.len() as u32
        );
        assert!(mt
            .serial
            .ldmState
            .as_ref()
            .is_some_and(|state| !state.hashTable.is_empty()));
    }

    #[test]
    fn zstdmt_create_job_takes_dst_buffer_from_pool() {
        let mut params = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init(&mut params, 3);
        params.nbWorkers = 1;

        let mut mt = ZSTDMT_createCCtx(1).expect("mt");
        assert_eq!(ZSTDMT_initCStream_internal(&mut mt, &[], ZSTD_dictContentType_e::ZSTD_dct_auto, None, params, 0), 0);
        {
            let pool = mt.bufPool.as_mut().expect("buf pool");
            ZSTDMT_setBufferSize(pool, 1024);
            ZSTDMT_releaseBuffer(pool, Buffer::from_vec(vec![0xA5; 1024]));
            assert_eq!(pool.buffers.len(), 1);
        }

        let src = b"pooled destination buffer job payload".to_vec();
        mt.inBuff.buffer = Buffer::from_vec(src.clone());
        mt.inBuff.filled = src.len();

        assert_eq!(
            ZSTDMT_createCompressionJob(&mut mt, src.len(), ZSTD_EndDirective::ZSTD_e_end),
            0
        );
        assert_eq!(mt.bufPool.as_ref().unwrap().buffers.len(), 0);
        assert_eq!(mt.jobs[0].dstBuff.capacity(), 1024);

        ZSTDMT_releaseAllJobResources(&mut mt);
    }

    #[test]
    fn zstdmt_init_sizes_round_buffer_like_upstream_slack_window() {
        let mut params = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init(&mut params, 3);
        params.nbWorkers = 2;
        params.jobSize = ZSTD_BLOCKSIZE_MAX;
        params.overlapLog = 1;

        let mut mt = ZSTDMT_createCCtx(2).expect("mt");
        assert_eq!(ZSTDMT_initCStream_internal(&mut mt, &[], ZSTD_dictContentType_e::ZSTD_dct_auto, None, params, 0), 0);

        let nb_slack_buffers = 2 + usize::from(mt.targetPrefixSize > 0);
        let expected = mt
            .targetSectionSize
            .saturating_mul(mt.params.nbWorkers as usize)
            .saturating_add(mt.targetSectionSize.saturating_mul(nb_slack_buffers));
        assert_eq!(mt.roundBuff.capacity, expected);
        assert_eq!(mt.roundBuff.pos, 0);
    }

    #[test]
    fn zstdmt_try_get_input_range_borrows_round_buffer_memory() {
        let mut params = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init(&mut params, 3);
        params.nbWorkers = 1;
        params.jobSize = ZSTDMT_JOBSIZE_MIN;
        params.overlapLog = 1;

        let mut mt = ZSTDMT_createCCtx(1).expect("mt");
        assert_eq!(ZSTDMT_initCStream_internal(&mut mt, &[], ZSTD_dictContentType_e::ZSTD_dct_auto, None, params, 0), 0);

        let round_start = mt.roundBuff.buffer.start();
        assert_eq!(ZSTDMT_tryGetInputRange(&mut mt), 1);
        assert!(mt.inBuff.buffer.is_borrowed());
        assert_eq!(mt.inBuff.buffer.start(), round_start);
        assert_eq!(mt.inBuff.buffer.capacity(), mt.targetSectionSize);
        assert!(mt.inBuff.buffer.data.is_empty());

        let src = b"range lives in round buffer";
        assert!(ZSTDMT_copyToInputBuffer(&mut mt, src));
        mt.inBuff.filled = src.len();
        assert_eq!(&mt.roundBuff.buffer.data[..src.len()], src);

        assert_eq!(
            ZSTDMT_createCompressionJob(&mut mt, src.len(), ZSTD_EndDirective::ZSTD_e_flush),
            0
        );
        let job = &mt.jobs[0];
        assert!(job.srcBuff.is_borrowed());
        assert_eq!(job.src.start, round_start);
        // SAFETY: `job.src` views `mt`'s live round buffer; nothing writes it.
        assert_eq!(unsafe { range_as_slice(job.src) }, src);
    }

    #[test]
    fn zstdmt_try_get_input_range_wraps_prefix_into_round_buffer_start() {
        let mut mt = ZSTDMT_CCtx::default();
        mt.targetSectionSize = 10;
        mt.targetPrefixSize = 4;
        mt.roundBuff = RoundBuff_t {
            buffer: Buffer::from_vec(vec![0; 32]),
            capacity: 32,
            pos: 28,
        };
        let round_start = mt.roundBuff.buffer.start();
        mt.roundBuff.buffer.data[24..28].copy_from_slice(b"pref");
        mt.inBuff.prefix = Range {
            start: round_start + 24,
            size: 4,
        };
        mt.inBuff.prefixInRoundBuffer = true;

        assert_eq!(ZSTDMT_tryGetInputRange(&mut mt), 1);

        assert_eq!(&mt.roundBuff.buffer.data[..4], b"pref");
        assert_eq!(
            mt.inBuff.prefix,
            Range {
                start: round_start,
                size: 4
            }
        );
        assert!(mt.inBuff.buffer.is_borrowed());
        assert_eq!(mt.inBuff.buffer.start(), round_start + 4);
        assert_eq!(mt.inBuff.buffer.capacity(), mt.targetSectionSize);
        assert_eq!(mt.roundBuff.pos, 4);

        assert!(ZSTDMT_copyToInputBuffer(&mut mt, b"0123456789"));
        mt.inBuff.filled = 10;
        assert_eq!(&mt.roundBuff.buffer.data[4..14], b"0123456789");
    }

    #[test]
    fn zstdmt_worker_cctx_returns_to_pool_after_join() {
        let mut params = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init(&mut params, 3);
        params.nbWorkers = 1;

        let mut mt = ZSTDMT_createCCtx(1).expect("mt");
        assert_eq!(ZSTDMT_initCStream_internal(&mut mt, &[], ZSTD_dictContentType_e::ZSTD_dct_auto, None, params, 1), 0);
        assert_eq!(mt.cctxPool.as_ref().unwrap().cctxs.len(), 1);

        mt.inBuff.buffer = Buffer::from_vec(b"x".to_vec());
        mt.inBuff.filled = mt.inBuff.buffer.data.len();
        let job_size = mt.inBuff.filled;

        assert_eq!(
            ZSTDMT_createCompressionJob(&mut mt, job_size, ZSTD_EndDirective::ZSTD_e_end),
            0
        );
        let wJobID = (mt.doneJobID & mt.jobIDMask) as usize;
        assert_eq!(ZSTDMT_spawnCompressionJob(&mut mt, wJobID, true), Ok(true));
        assert_eq!(mt.cctxPool.as_ref().unwrap().cctxs.len(), 0);
        mt.nextJobID += 1;
        mt.jobReady = 0;
        crate::common::pool::POOL_joinJobs(mt.threadPool.as_deref().unwrap());
        assert_eq!(mt.jobs[wJobID].cSize, 0);
        let ready = ZSTDMT_toFlushNow(&mt);
        assert!(ready > 0);
        let progress = ZSTDMT_getFrameProgression(&mt);
        assert_eq!(progress.consumed, job_size as u64);
        assert_eq!(progress.produced, ready as u64);
        assert_eq!(progress.flushed, 0);
        assert_eq!(progress.nbActiveWorkers, 0);
        assert_eq!(ZSTDMT_joinPendingJob(&mut mt, wJobID), 0);
        assert_eq!(mt.jobs[wJobID].cSize, ready);
        assert_eq!(mt.cctxPool.as_ref().unwrap().cctxs.len(), 1);
    }

    #[test]
    fn zstdmt_recreates_owned_pool_on_init_after_detach_with_same_worker_count() {
        let shared = ZSTD_createThreadPool(1).unwrap();
        let mut mt = ZSTDMT_createCCtx_advanced_internal(1, ZSTD_customMem::default(), Some(&shared), None).unwrap();
        let mut params = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init(&mut params, 3);
        params.nbWorkers = 1;

        ZSTDMT_setThreadPool(&mut mt, None);
        assert!(mt.threadPool.is_none());
        assert!(mt.threadPoolRef.is_none());
        assert_eq!(ZSTDMT_initCStream_internal(
            &mut mt, &[], ZSTD_dictContentType_e::ZSTD_dct_auto, None, params, 0,
        ), 0);
        assert!(mt.threadPool.is_some());
        assert_eq!(mt.params.nbWorkers, 1);
    }

    #[test]
    fn zstdmt_worker_count_change_keeps_attached_native_pool_size() {
        // Upstream `31db1af29` (S17): a provided pool keeps its size.
        let pool = ZSTD_createThreadPool(1).unwrap();
        let mut mt = ZSTDMT_createCCtx_advanced_internal(
            1, ZSTD_customMem::default(), Some(&pool), None,
        ).unwrap();
        let original_size = POOL_sizeof(&pool);
        let mut params = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init(&mut params, 3);
        params.nbWorkers = 3;
        assert_eq!(ZSTDMT_initCStream_internal(
            &mut mt, &[], ZSTD_dictContentType_e::ZSTD_dct_auto, None, params, 0,
        ), 0);
        assert_eq!(POOL_sizeof(&pool), original_size);
        assert_eq!(mt.params.nbWorkers, 3);
    }

    #[test]
    fn job_creation_checks_input_and_job_id_before_dispatch() {
        use crate::common::error::{ERR_getErrorCode, ErrorCode};

        let mut mt = ZSTDMT_createCCtx(1).unwrap();
        let end = ZSTD_EndDirective::ZSTD_e_end;
        let rc = ZSTDMT_createCompressionJob(&mut mt, 1, end);
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::SrcSizeWrong);
        assert_eq!(mt.jobReady, 0);

        mt.doneJobID = u32::MAX - 1;
        mt.nextJobID = mt.doneJobID;
        assert_eq!(ZSTDMT_createCompressionJob(&mut mt, 0, end), 0);
        assert_eq!(mt.jobReady, 1);

        mt.jobReady = 0;
        mt.nextJobID = u32::MAX;
        let rc = ZSTDMT_createCompressionJob(&mut mt, 0, end);
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::FrameIndexTooLarge);
        assert_eq!(mt.jobReady, 0);
    }

    #[test]
    fn zstdmt_failed_jobs_table_growth_keeps_existing_state() {
        use crate::common::error::{ERR_getErrorCode, ErrorCode};

        let mut mt = ZSTDMT_createCCtx(1).unwrap();
        let table_len = mt.jobs.len();
        mt.jobReady = 1;
        mt.jobs[0].src.size = 17;

        for workers in [1 << 31, u32::MAX] {
            let rc = ZSTDMT_expandJobsTable(&mut mt, workers);
            assert_eq!(ERR_getErrorCode(rc), ErrorCode::MemoryAllocation);
        }
        assert_eq!(mt.jobs.len(), table_len);
        assert_eq!(mt.jobReceivers.len(), table_len);
        assert_eq!(mt.jobIDMask as usize + 1, table_len);
        assert_eq!(mt.jobReady, 1);
        assert_eq!(mt.jobs[0].src.size, 17);
    }

    #[test]
    fn zstdmt_continue_returns_progress_with_a_full_native_pool() {
        use crate::prelude::*;
        use std::time::Duration;

        fn hold_worker(opaque: *mut core::ffi::c_void) {
            // SAFETY: the test transfers this box to the worker in POOL_add.
            let (started, release) = *unsafe {
                Box::from_raw(opaque.cast::<(mpsc::Sender<()>, mpsc::Receiver<()>)>())
            };
            started.send(()).unwrap();
            let _ = release.recv();
        }

        let pool = ZSTD_createThreadPool(1).unwrap();
        let (started, running) = mpsc::channel::<()>();
        let (release, held) = mpsc::channel::<()>();
        let gate = Box::into_raw(Box::new((started, held))).cast();
        POOL_add(&pool, hold_worker, gate);
        running.recv_timeout(Duration::from_secs(5)).unwrap();

        let (report, progress) = mpsc::channel();
        std::thread::scope(|scope| {
            let compression = scope.spawn(|| {
                let src = vec![b'x'; 2 * ZSTDMT_JOBSIZE_MIN];
                let mut dst = vec![0; ZSTD_compressBound(src.len())];
                let mut cctx = ZSTD_createCCtx().unwrap();
                assert_eq!(ZSTD_CCtx_refThreadPool(&mut cctx, Some(&pool)), 0);
                for (param, value) in [
                    (ZSTD_cParameter::ZSTD_c_nbWorkers, 1),
                    (ZSTD_cParameter::ZSTD_c_jobSize, ZSTDMT_JOBSIZE_MIN as i32),
                    (ZSTD_cParameter::ZSTD_c_checksumFlag, 1),
                ] {
                    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, param, value)));
                }

                let (mut ip, mut op) = (0, 0);
                let rc = ZSTD_compressStream2(
                    &mut cctx, &mut dst, &mut op, &src, &mut ip, ZSTD_EndDirective::ZSTD_e_continue,
                );
                let fps = ZSTD_getFrameProgression(&cctx);
                let ready = cctx.mtctx.as_ref().map(|mt| mt.jobReady);
                report.send((rc, ip, op, fps, ready)).unwrap();

                assert_eq!(ZSTD_compressStream2(
                    &mut cctx, &mut dst, &mut op, &src, &mut ip, ZSTD_EndDirective::ZSTD_e_end,
                ), 0);
                assert_eq!(ip, src.len());
                let mut decoded = vec![0; src.len()];
                assert_eq!(ZSTD_decompress(&mut decoded, &dst[..op]), src.len());
                assert_eq!(decoded, src);
            });
            let result = progress.recv_timeout(Duration::from_secs(5));
            // Release the worker before asserting, including on timeout.
            drop(release);
            let (rc, ip, op, fps, ready) = result.expect("continue blocked on a full pool");
            assert_eq!((rc, ip, op), (1, ZSTDMT_JOBSIZE_MIN, 0));
            assert_eq!(ready, Some(1));
            assert_eq!(fps.currentJobID, 0);
            assert_eq!(fps.ingested, ZSTDMT_JOBSIZE_MIN as u64);
            compression.join().unwrap();
        });
    }

    #[test]
    fn zstdmt_empty_final_job_after_prior_job_is_not_posted_to_worker() {
        use crate::common::error::ERR_isError;

        let mut params = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init(&mut params, 3);
        params.nbWorkers = 1;

        let mut mt = ZSTDMT_createCCtx(1).expect("mt");
        assert_eq!(ZSTDMT_initCStream_internal(&mut mt, &[], ZSTD_dictContentType_e::ZSTD_dct_auto, None, params, 0), 0);

        let mut out = vec![0u8; ZSTD_compressBound(16) + 16];
        let mut out_pos = 0usize;
        let mut input_pos = 0usize;
        let mut remaining = ZSTDMT_compressStream_generic(
            &mut mt,
            &mut out,
            &mut out_pos,
            b"first job",
            &mut input_pos,
            ZSTD_EndDirective::ZSTD_e_flush,
        );
        let empty = [];
        while remaining != 0 {
            let mut empty_pos = 0usize;
            remaining = ZSTDMT_compressStream_generic(
                &mut mt,
                &mut out,
                &mut out_pos,
                &empty,
                &mut empty_pos,
                ZSTD_EndDirective::ZSTD_e_flush,
            );
        }
        assert_eq!(mt.nextJobID, 1);
        assert_eq!(mt.doneJobID, 1);
        assert_eq!(mt.frameEnded, 0);

        POOL_free(mt.threadPool.take());
        mt.threadPoolRef = None;
        mt.rayonThreadPoolRef = None;

        let before_final = mt.nextJobID;
        let mut empty_pos = 0usize;
        let rc = ZSTDMT_compressStream_generic(
            &mut mt,
            &mut out,
            &mut out_pos,
            &empty,
            &mut empty_pos,
            ZSTD_EndDirective::ZSTD_e_end,
        );

        assert!(
            !ERR_isError(rc),
            "empty final job must not require a worker"
        );
        assert_eq!(rc, 0);
        assert_eq!(mt.nextJobID, before_final + 1);
        assert_eq!(mt.doneJobID, mt.nextJobID);
        assert_eq!(mt.frameEnded, 1);
        assert!(mt.jobReceivers.iter().all(Option::is_none));
    }

    #[test]
    fn zstdmt_compress_stream_generic_roundtrips_single_job_frame() {
        use crate::decompress::zstd_decompress::ZSTD_decompress;

        let src = b"the quick brown fox jumps over the lazy dog";
        let mut params = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init(&mut params, 3);
        params.nbWorkers = 1;
        let mut mt = ZSTDMT_createCCtx(1).expect("mt");
        assert_eq!(
            ZSTDMT_initCStream_internal(&mut mt, &[], ZSTD_dictContentType_e::ZSTD_dct_auto, None, params, src.len() as u64),
            0
        );

        let mut compressed = vec![0u8; ZSTD_compressBound(src.len())];
        let mut cpos = 0usize;
        let mut spos = 0usize;
        let mut rem = ZSTDMT_compressStream_generic(
            &mut mt,
            &mut compressed,
            &mut cpos,
            src,
            &mut spos,
            ZSTD_EndDirective::ZSTD_e_end,
        );
        let empty = [];
        while rem != 0 {
            let mut empty_pos = 0usize;
            rem = ZSTDMT_compressStream_generic(
                &mut mt,
                &mut compressed,
                &mut cpos,
                &empty,
                &mut empty_pos,
                ZSTD_EndDirective::ZSTD_e_end,
            );
        }
        assert_eq!(rem, 0);
        assert_eq!(spos, src.len());

        let mut roundtrip = vec![0u8; src.len()];
        let dsize = ZSTD_decompress(&mut roundtrip, &compressed[..cpos]);
        assert_eq!(dsize, src.len());
        assert_eq!(roundtrip, src);
    }

    #[test]
    fn zstdmt_compress_stream_generic_supports_partial_output_flush() {
        use crate::decompress::zstd_decompress::ZSTD_decompress;

        let src = b"abcdefabcdefabcdefabcdefabcdefabcdef";
        let mut mt = ZSTDMT_createCCtx(1).expect("mt");
        let mut first = [0u8; 8];
        let mut first_pos = 0usize;
        let mut input_pos = 0usize;
        let mut remaining = ZSTDMT_compressStream_generic(
            &mut mt,
            &mut first,
            &mut first_pos,
            src,
            &mut input_pos,
            ZSTD_EndDirective::ZSTD_e_end,
        );
        let empty = [];
        let mut empty_pos = 0usize;
        while remaining != 0 && first_pos == 0 {
            empty_pos = 0;
            remaining = ZSTDMT_compressStream_generic(
                &mut mt,
                &mut first,
                &mut first_pos,
                &empty,
                &mut empty_pos,
                ZSTD_EndDirective::ZSTD_e_end,
            );
        }
        assert_eq!(input_pos, src.len());
        assert!(remaining > 0);
        assert!(ZSTDMT_toFlushNow(&mt) > 0);

        let mut tail = vec![0u8; remaining];
        let mut tail_pos = 0usize;
        remaining = ZSTDMT_compressStream_generic(
            &mut mt,
            &mut tail,
            &mut tail_pos,
            &empty,
            &mut empty_pos,
            ZSTD_EndDirective::ZSTD_e_end,
        );
        assert_eq!(remaining, 0);

        let mut frame = first[..first_pos].to_vec();
        frame.extend_from_slice(&tail[..tail_pos]);
        let mut roundtrip = vec![0u8; src.len()];
        let dsize = ZSTD_decompress(&mut roundtrip, &frame);
        assert_eq!(dsize, src.len());
        assert_eq!(roundtrip, src);
    }

    #[test]
    fn zstdmt_multijob_checksum_trailer_is_emitted_and_truncation_fails() {
        use crate::common::error::ERR_isError;
        use crate::decompress::zstd_decompress::{ZSTD_decompress, ZSTD_CONTENTSIZE_UNKNOWN};

        let src = vec![b'M'; ZSTDMT_JOBSIZE_MIN * 2 + 4096];
        let mut params = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init(&mut params, 3);
        params.nbWorkers = 2;
        params.jobSize = ZSTDMT_JOBSIZE_MIN;
        params.overlapLog = 1;
        params.fParams.checksumFlag = 1;

        let mut mt = ZSTDMT_createCCtx(2).expect("mt");
        assert_eq!(
            ZSTDMT_initCStream_internal(&mut mt, &[], ZSTD_dictContentType_e::ZSTD_dct_auto, None, params, ZSTD_CONTENTSIZE_UNKNOWN),
            0
        );

        let mut compressed = vec![0u8; ZSTD_compressBound(src.len()) + 64 * 1024];
        let mut cpos = 0usize;
        let mut spos = 0usize;
        let mut remaining = ZSTDMT_compressStream_generic(
            &mut mt,
            &mut compressed,
            &mut cpos,
            &src,
            &mut spos,
            ZSTD_EndDirective::ZSTD_e_end,
        );
        while remaining != 0 {
            if spos < src.len() {
                remaining = ZSTDMT_compressStream_generic(
                    &mut mt,
                    &mut compressed,
                    &mut cpos,
                    &src,
                    &mut spos,
                    ZSTD_EndDirective::ZSTD_e_end,
                );
            } else {
                let empty = [];
                let mut empty_pos = 0usize;
                remaining = ZSTDMT_compressStream_generic(
                    &mut mt,
                    &mut compressed,
                    &mut cpos,
                    &empty,
                    &mut empty_pos,
                    ZSTD_EndDirective::ZSTD_e_end,
                );
            }
        }

        assert_eq!(spos, src.len());
        assert!(mt.nextJobID > 1, "test must exercise multiple MT jobs");
        assert_ne!(
            compressed[4] & 0x04,
            0,
            "frame header must request checksum"
        );

        let expected = crate::common::xxhash::XXH64(&src, 0) as u32;
        let trailer = crate::common::mem::MEM_readLE32(&compressed[cpos - 4..cpos]);
        assert_eq!(trailer, expected, "MT frame must end with XXH64 trailer");

        let mut decoded = vec![0u8; src.len()];
        let dsize = ZSTD_decompress(&mut decoded, &compressed[..cpos]);
        assert_eq!(dsize, src.len());
        assert_eq!(decoded, src);

        let truncated = &compressed[..cpos - 4];
        let mut rejected = vec![0u8; src.len() + 4096];
        let rc = ZSTD_decompress(&mut rejected, truncated);
        assert!(
            ERR_isError(rc),
            "checksum frame without trailer must be rejected (rc={rc})"
        );
    }

    #[test]
    fn zstdmt_compress_stream_generic_consumes_by_target_section() {
        let src = vec![b'a'; ZSTDMT_JOBSIZE_MIN + 4096];
        let mut params = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init(&mut params, 3);
        params.nbWorkers = 1;
        params.jobSize = ZSTDMT_JOBSIZE_MIN;
        params.overlapLog = 1;

        let mut mt = ZSTDMT_createCCtx(1).expect("mt");
        assert_eq!(
            ZSTDMT_initCStream_internal(&mut mt, &[], ZSTD_dictContentType_e::ZSTD_dct_auto, None, params, src.len() as u64),
            0
        );
        assert_eq!(mt.targetSectionSize, ZSTDMT_JOBSIZE_MIN);

        let mut out = vec![0u8; ZSTD_compressBound(src.len())];
        let mut out_pos = 0usize;
        let mut input_pos = 0usize;
        let remaining = ZSTDMT_compressStream_generic(
            &mut mt,
            &mut out,
            &mut out_pos,
            &src,
            &mut input_pos,
            ZSTD_EndDirective::ZSTD_e_end,
        );

        assert_eq!(input_pos, mt.targetSectionSize);
        assert!(remaining > 0);
        assert_eq!(mt.nextJobID, 1);
        assert_ne!(mt.frameEnded, 1);
    }

    #[test]
    fn zstdmt_failed_worker_reports_all_input_consumed() {
        let src = b"x";
        let mut cctx = ZSTD_createCCtx_advanced(ZSTD_customMem::default()).unwrap();
        let mut params = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init(&mut params, 3);
        params.cParams = crate::compress::zstd_compress::ZSTD_getCParams(3, 0, 0);
        let mut job = ZSTDMT_jobDescription {
            src: Range { start: src.as_ptr() as usize, size: src.len() },
            firstJob: 1,
            lastJob: 1,
            fullFrameSize: 0,
            params,
            ..ZSTDMT_jobDescription::default()
        };
        // SAFETY: the test's ranges point into locals that outlive the call.
        unsafe { ZSTDMT_compressionJob(&mut job, &mut cctx) };
        assert_eq!(
            crate::common::error::ERR_getErrorCode(job.cSize),
            crate::common::error::ErrorCode::SrcSizeWrong,
        );
        assert_eq!(job.consumed, src.len());
    }

    #[test]
    fn zstdmt_get_frame_progression_ignores_errored_job_output() {
        use crate::common::error::{ErrorCode, ERROR};

        let mut mt = ZSTDMT_CCtx::default();
        mt.jobIDMask = 0;
        mt.nextJobID = 1;
        mt.jobReady = 0;
        mt.consumed = 11;
        mt.produced = 7;
        mt.inBuff.filled = 5;
        mt.jobs = vec![ZSTDMT_jobDescription {
            src: Range { start: 0, size: 13 },
            consumed: 3,
            cSize: ERROR(ErrorCode::Generic),
            dstFlushed: 9,
            ..ZSTDMT_jobDescription::default()
        }];

        let fps = ZSTDMT_getFrameProgression(&mt);
        assert_eq!(fps.ingested, 29);
        assert_eq!(fps.consumed, 14);
        assert_eq!(fps.produced, 7);
        assert_eq!(fps.flushed, 7);
        assert_eq!(fps.nbActiveWorkers, 1);
    }

    #[test]
    fn zstdmt_flush_produced_releases_completed_job_and_marks_all_done() {
        let mut mt = ZSTDMT_createCCtx(1).expect("mt");
        mt.frameEnded = 1;
        mt.nextJobID = 1;
        mt.doneJobID = 0;
        mt.jobIDMask = 3;
        mt.jobs[0] = ZSTDMT_jobDescription {
            src: Range { start: 0, size: 4 },
            consumed: 4,
            cSize: 3,
            dstFlushed: 0,
            dstBuff: Buffer::from_vec(vec![1, 2, 3]),
            ..ZSTDMT_jobDescription::default()
        };

        let mut out = [0u8; 8];
        let mut out_pos = 0usize;
        let remaining = ZSTDMT_flushProduced(
            &mut mt,
            &mut out,
            &mut out_pos,
            0,
            ZSTD_EndDirective::ZSTD_e_end,
        );

        assert_eq!(remaining, 0);
        assert_eq!(out_pos, 3);
        assert_eq!(&out[..3], &[1, 2, 3]);
        assert_eq!(mt.doneJobID, 1);
        assert_eq!(mt.consumed, 4);
        assert_eq!(mt.produced, 3);
        assert_eq!(mt.allJobsCompleted, 1);
        assert_eq!(mt.jobs[0].cSize, 0);
        assert!(mt.jobs[0].dstBuff.data.is_empty());
    }

    #[test]
    fn zstdmt_flush_produced_returns_error_and_clears_jobs() {
        use crate::common::error::{ERR_isError, ErrorCode, ERROR};

        let mut mt = ZSTDMT_createCCtx(1).expect("mt");
        mt.nextJobID = 1;
        mt.doneJobID = 0;
        mt.jobIDMask = 3;
        mt.inBuff.buffer = Buffer::from_vec(vec![9, 8, 7]);
        mt.inBuff.filled = 3;
        mt.allJobsCompleted = 0;
        mt.jobs[0] = ZSTDMT_jobDescription {
            src: Range { start: 0, size: 4 },
            consumed: 1,
            cSize: ERROR(ErrorCode::MemoryAllocation),
            dstBuff: Buffer::from_vec(vec![1, 2, 3]),
            ..ZSTDMT_jobDescription::default()
        };

        let mut out = [0u8; 8];
        let mut out_pos = 0usize;
        let code = ZSTDMT_flushProduced(
            &mut mt,
            &mut out,
            &mut out_pos,
            0,
            ZSTD_EndDirective::ZSTD_e_continue,
        );

        assert!(ERR_isError(code));
        assert_eq!(mt.doneJobID, mt.nextJobID);
        assert_eq!(mt.inBuff.filled, 0);
        assert!(mt.inBuff.buffer.data.is_empty());
        assert_eq!(mt.allJobsCompleted, 1);
        assert!(mt
            .jobs
            .iter()
            .all(|job| job.cSize == 0 && job.dstBuff.data.is_empty()));
    }

    #[test]
    fn zstdmt_get_input_data_in_use_skips_first_round_buffer_pass() {
        let mut mt = ZSTDMT_CCtx::default();
        mt.targetSectionSize = 10;
        mt.roundBuff = RoundBuff_t {
            capacity: 40,
            ..RoundBuff_t::default()
        };
        mt.doneJobID = 0;
        mt.nextJobID = 3;
        mt.jobIDMask = 3;
        mt.jobs = vec![ZSTDMT_jobDescription::default(); 4];
        mt.jobs[0] = ZSTDMT_jobDescription {
            src: Range {
                start: 1000,
                size: 10,
            },
            consumed: 0,
            ..ZSTDMT_jobDescription::default()
        };

        assert_eq!(ZSTDMT_getInputDataInUse(&mt), Range::default());

        mt.nextJobID = 4;
        assert_eq!(
            ZSTDMT_getInputDataInUse(&mt),
            Range {
                start: 1000,
                size: 10
            }
        );
    }

    #[test]
    fn zstdmt_protects_job_input_when_prefix_belongs_to_a_separate_buffer() {
        let mut mt = ZSTDMT_CCtx::default();
        mt.targetSectionSize = 10;
        mt.roundBuff.capacity = 20;
        mt.nextJobID = 2;
        mt.jobIDMask = 1;
        let src = Range { start: 100, size: 10 };
        let prefix = Range { start: 96, size: 4 };
        // first job: its prefix is an external raw dictionary
        mt.jobs = vec![ZSTDMT_jobDescription {
            src,
            prefix: Range { start: 7, size: 3 },
            firstJob: 1,
            ..ZSTDMT_jobDescription::default()
        }];
        assert_eq!(ZSTDMT_getInputDataInUse(&mt), src);
        // later job: its prefix is in the round buffer, right before src
        mt.jobs[0].firstJob = 0;
        mt.jobs[0].prefix = prefix;
        mt.jobs[0].prefixInRoundBuffer = true;
        assert_eq!(ZSTDMT_getInputDataInUse(&mt), prefix);
    }

    /// Upstream S108 (`2b9c78315`, fuzzer.c "MT input ring protects source
    /// behind an external prefix").
    #[test]
    fn S108_job_input_range_protects_source_behind_external_prefix() {
        let ring = [0u8; 8];
        let externalPrefix = [0u8; 3];
        let ringStart = ring.as_ptr() as usize;
        let src = Range { start: ringStart + 4, size: 4 };
        let mut prefix = Range { start: externalPrefix.as_ptr() as usize, size: externalPrefix.len() };
        assert_eq!(ZSTDMT_getJobInputRange(prefix, src, 1), src);

        // Later jobs retain their preceding input-ring prefix.
        prefix.start = ringStart;
        prefix.size = 4;
        assert_eq!(ZSTDMT_getJobInputRange(prefix, src, 0), prefix);

        // With no prefix, the source itself must remain protected.
        prefix.size = 0;
        assert_eq!(ZSTDMT_getJobInputRange(prefix, src, 0), src);
    }

    #[test]
    fn find_synchronization_point_flushes_immediately_when_buffer_tail_already_hits() {
        let mut mt = ZSTDMT_CCtx::default();
        mt.params.rsyncable = 1;
        mt.targetSectionSize = ZSTDMT_JOBSIZE_MIN;
        mt.inBuff.buffer = Buffer::from_vec(vec![b'a'; ZSTDMT_JOBSIZE_MIN]);
        mt.inBuff.filled = ZSTDMT_JOBSIZE_MIN;
        let tail_hash = ZSTD_rollingHash_compute(
            &mt.inBuff.buffer.data[mt.inBuff.filled - RSYNC_LENGTH..mt.inBuff.filled],
        );
        mt.rsync.primePower =
            crate::compress::zstd_hashes::ZSTD_rollingHash_primePower(RSYNC_LENGTH as u32);
        mt.rsync.hitMask = tail_hash;

        let sync = findSynchronizationPoint(&mt, b"trailing input", 0);
        assert_eq!(sync.toLoad, 0);
        assert_eq!(sync.flush, 1);
    }

    #[test]
    fn zstdmt_init_rsync_mask_uses_target_section_kilobytes() {
        let mut params = ZSTD_CCtx_params::default();
        ZSTD_CCtxParams_init(&mut params, 3);
        params.nbWorkers = 1;
        params.jobSize = ZSTDMT_JOBSIZE_MIN;
        params.rsyncable = 1;

        let mut mt = ZSTDMT_createCCtx(1).expect("mt");
        assert_eq!(ZSTDMT_initCStream_internal(&mut mt, &[], ZSTD_dictContentType_e::ZSTD_dct_auto, None, params, 0), 0);

        let rsync_bits = ZSTD_highbit32((ZSTDMT_JOBSIZE_MIN >> 10) as u32) + 10;
        assert_eq!(rsync_bits, 19);
        assert_eq!(mt.rsync.hitMask, (1u64 << rsync_bits) - 1);
    }

    #[test]
    fn find_synchronization_point_waits_for_minimum_rsync_block_size() {
        let mut mt = ZSTDMT_CCtx::default();
        mt.params.rsyncable = 1;
        mt.targetSectionSize = ZSTDMT_JOBSIZE_MIN;
        mt.inBuff.buffer = Buffer::from_vec(vec![b'a'; RSYNC_LENGTH]);
        mt.inBuff.filled = RSYNC_LENGTH;
        mt.rsync.primePower =
            crate::compress::zstd_hashes::ZSTD_rollingHash_primePower(RSYNC_LENGTH as u32);
        mt.rsync.hitMask = 0;

        let sync = findSynchronizationPoint(&mt, b"short rsync input", 0);
        assert_eq!(sync.toLoad, b"short rsync input".len());
        assert_eq!(sync.flush, 0);
    }

    #[test]
    fn find_synchronization_point_uses_buffered_tail_when_scanning_new_input() {
        let mut mt = ZSTDMT_CCtx::default();
        mt.params.rsyncable = 1;
        mt.targetSectionSize = ZSTDMT_JOBSIZE_MIN + 3;
        mt.inBuff.buffer = Buffer::from_vec(vec![b'b'; ZSTDMT_JOBSIZE_MIN]);
        mt.inBuff.filled = ZSTDMT_JOBSIZE_MIN;
        mt.rsync.primePower =
            crate::compress::zstd_hashes::ZSTD_rollingHash_primePower(RSYNC_LENGTH as u32);

        let prev = &mt.inBuff.buffer.data[mt.inBuff.filled - RSYNC_LENGTH..mt.inBuff.filled];
        let prev_hash = ZSTD_rollingHash_compute(prev);
        let next_byte = b'c';
        let target_hash =
            ZSTD_rollingHash_rotate(prev_hash, prev[0], next_byte, mt.rsync.primePower);
        mt.rsync.hitMask = target_hash;

        let sync = findSynchronizationPoint(&mt, &[next_byte, b'd', b'e'], 0);
        assert_eq!(sync.toLoad, 1);
        assert_eq!(sync.flush, 1);
    }

    /// S17 (upstream `a2026f948`, `31db1af29`, fuzzer.c "thread pool test :
    /// change the pool and nbWorkers of a context"): after
    /// `ZSTD_CCtx_refThreadPool()` the next frames run on the new pool (the
    /// MT context is recreated), and nbWorkers does not resize a pool the
    /// application provided.
    #[test]
    fn S17_refThreadPool_rebinds_and_does_not_resize_shared_pool() {
        use crate::common::pool::{POOL_isSame, POOL_sizeof, ZSTD_freeThreadPool};
        use crate::compress::zstd_compress::{
            ZSTD_CCtx_refThreadPool, ZSTD_CCtx_setParameter, ZSTD_cParameter, ZSTD_compress2,
            ZSTD_compressBound, ZSTD_createCCtx,
        };

        let src: Vec<u8> = (0..1u32 << 20).map(|i| (i % 251) as u8 ^ (i >> 13) as u8).collect();
        let mut dst = vec![0u8; ZSTD_compressBound(src.len())];
        let mut cctx = ZSTD_createCCtx().unwrap();
        let pool1 = ZSTD_createThreadPool(1).unwrap();
        let pool2 = ZSTD_createThreadPool(1).unwrap();
        let ok = |r: usize| !crate::common::error::ERR_isError(r);
        assert!(ok(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_nbWorkers, 2)));
        assert!(ok(ZSTD_CCtx_refThreadPool(&mut cctx, Some(&pool1))));
        assert!(ok(ZSTD_compress2(&mut cctx, &mut dst, &src)));
        let mt = cctx.mtctx.as_ref().unwrap();
        assert!(POOL_isSame(mt.threadPoolRef.as_ref(), Some(&pool1)));
        // the next frames must use pool2, then an internal pool
        assert!(ok(ZSTD_CCtx_refThreadPool(&mut cctx, Some(&pool2))));
        assert!(cctx.mtctx.is_none());
        ZSTD_freeThreadPool(Some(pool1));
        assert!(ok(ZSTD_compress2(&mut cctx, &mut dst, &src)));
        let mt = cctx.mtctx.as_ref().unwrap();
        assert!(POOL_isSame(mt.threadPoolRef.as_ref(), Some(&pool2)));
        let pool2Size = POOL_sizeof(&pool2);
        // the context must not resize a pool it shares
        assert!(ok(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_nbWorkers, 4)));
        assert!(ok(ZSTD_compress2(&mut cctx, &mut dst, &src)));
        assert_eq!(POOL_sizeof(&pool2), pool2Size);
        assert!(ok(ZSTD_CCtx_refThreadPool(&mut cctx, None)));
        ZSTD_freeThreadPool(Some(pool2));
        assert!(ok(ZSTD_compress2(&mut cctx, &mut dst, &src)));
        let mt = cctx.mtctx.as_ref().unwrap();
        assert!(mt.threadPoolRef.is_none() && mt.threadPool.is_some());
    }

    /// Round 10 (Miri/TSan driver): a ring buffer shrunk to a few small
    /// sections, so jobs wrap it several times within a few KB of input
    /// and the main thread copies the next prefix and fills new sections
    /// while workers still read older ones. Small enough for Miri
    /// (`cargo +nightly miri test --features mt --lib r10_small_ring`).
    fn r10_small_ring_frame(nbWorkers: i32, src: &[u8], ldm: bool, chunk: usize, flush: bool) -> Vec<u8> {
        use crate::prelude::*;
        use ZSTD_cParameter::*;
        let section = 1024usize;
        let mut cctx = ZSTD_createCCtx().unwrap();
        for (p, v) in [
            (ZSTD_c_compressionLevel, 1),
            (ZSTD_c_nbWorkers, nbWorkers),
            (ZSTD_c_windowLog, 10),
            (ZSTD_c_checksumFlag, 1),
            (ZSTD_c_enableLongDistanceMatching, ldm as i32),
        ] {
            assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, p, v)));
        }
        let mut dst = vec![0u8; ZSTD_compressBound(src.len()) + 64];
        let (mut ip, mut op) = (0usize, 0usize);
        // Initializes the MT context (no input yet).
        let r = ZSTD_compressStream2(&mut cctx, &mut dst, &mut op, &src[..0], &mut ip, ZSTD_EndDirective::ZSTD_e_continue);
        assert!(!ZSTD_isError(r));
        {
            // No job has run yet: replace the ring and the job buffers by
            // ones sized for the small sections.
            let mt = cctx.mtctx.as_mut().expect("mt context");
            assert!(mt.targetPrefixSize < section && mt.nextJobID == 0);
            mt.targetSectionSize = section;
            let window = if ldm { 1usize << 10 } else { 0 };
            let capacity = window.max(section * nbWorkers as usize) + 3 * section;
            mt.roundBuff.buffer = Buffer::from_vec(vec![0u8; capacity]);
            mt.roundBuff.capacity = capacity;
            ZSTDMT_setBufferSize(mt.bufPool.as_mut().unwrap(), ZSTD_compressBound(section));
        }
        let mut avail = 0usize;
        loop {
            avail = (avail + chunk).min(src.len());
            let end = avail == src.len();
            let mode = if end {
                ZSTD_EndDirective::ZSTD_e_end
            } else if flush {
                ZSTD_EndDirective::ZSTD_e_flush
            } else {
                ZSTD_EndDirective::ZSTD_e_continue
            };
            loop {
                let r = ZSTD_compressStream2(&mut cctx, &mut dst, &mut op, &src[..avail], &mut ip, mode);
                assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
                if mode == ZSTD_EndDirective::ZSTD_e_continue || (r == 0 && ip == avail) {
                    break;
                }
            }
            if end {
                break;
            }
        }
        dst.truncate(op);
        dst
    }

    fn r10_corpus(n: usize) -> Vec<u8> {
        let mut x = 0x2545_f491u32;
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let len = (x >> 24) as usize % 40 + 4;
            if x & 3 == 0 && v.len() > 600 {
                // repeat from far back: matches across sections and wraps
                let from = v.len() - 600 + (x >> 8) as usize % 300;
                for i in 0..len {
                    let b = v[from + i];
                    v.push(b);
                }
            } else {
                v.extend((0..len).map(|i| b"zstd ring buffer "[(i + (x as usize >> 4)) % 17]));
            }
        }
        v.truncate(n);
        v
    }

    #[test]
    fn r10_small_ring_wraps_match_across_worker_counts() {
        let src = r10_corpus(if cfg!(miri) { 7000 } else { 9000 });
        let workers: &[i32] = if cfg!(miri) { &[3] } else { &[2, 3] };
        for (ldm, chunk, flush) in [(false, 700, false), (true, 1500, true)] {
            let reference = r10_small_ring_frame(1, &src, ldm, chunk, flush);
            let mut back = vec![0u8; src.len()];
            assert_eq!(crate::prelude::ZSTD_decompress(&mut back, &reference), src.len());
            assert_eq!(back, src);
            for &workers in workers {
                assert_eq!(
                    r10_small_ring_frame(workers, &src, ldm, chunk, flush),
                    reference,
                    "workers {workers} ldm {ldm}"
                );
            }
        }
    }

    /// Pledged size that makes job 1 of a frame panic on its worker.
    pub(super) const R10_PANIC_PLEDGE: u64 = 3_000_017;

    /// A panic in a worker job fails the frame with an error (no hang, no
    /// abort) on the native pool (owned or shared) and on a rayon pool;
    /// the context and the pools stay usable and produce the same frames.
    #[test]
    fn r10_worker_panic_fails_frame_and_context_recovers() {
        use crate::prelude::*;
        use ZSTD_cParameter::*;
        let src: Vec<u8> = (0..R10_PANIC_PLEDGE as usize)
            .map(|i| (i % 251) as u8 ^ (i >> 11) as u8)
            .collect();
        let setup = |c: &mut ZSTD_CCtx| {
            for (p, v) in [(ZSTD_c_compressionLevel, 1), (ZSTD_c_nbWorkers, 2), (ZSTD_c_jobSize, 512 * 1024)] {
                assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(c, p, v)));
            }
        };
        // Without a pledged size (a first ZSTD_e_continue call): no panic.
        let stream = |c: &mut ZSTD_CCtx| {
            let mut dst = vec![0u8; ZSTD_compressBound(src.len())];
            let (mut ip, mut op) = (0, 0);
            let r = ZSTD_compressStream2(c, &mut dst, &mut op, &src[..1000], &mut ip, ZSTD_EndDirective::ZSTD_e_continue);
            assert!(!ZSTD_isError(r));
            loop {
                let r = ZSTD_compressStream2(c, &mut dst, &mut op, &src, &mut ip, ZSTD_EndDirective::ZSTD_e_end);
                assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
                if r == 0 {
                    break;
                }
            }
            dst.truncate(op);
            dst
        };
        let mut fresh = ZSTD_createCCtx().unwrap();
        setup(&mut fresh);
        // ZSTD_compress2 pledges src.len(): job 1 panics.
        let mut dst = vec![0u8; ZSTD_compressBound(src.len())];
        assert!(ZSTD_isError(ZSTD_compress2(&mut fresh, &mut dst, &src)));
        assert!(ZSTD_isError(ZSTD_compress2(&mut fresh, &mut dst, &src)));
        let reference = {
            let mut c = ZSTD_createCCtx().unwrap();
            setup(&mut c);
            stream(&mut c)
        };
        let mut back = vec![0u8; src.len()];
        assert_eq!(ZSTD_decompress(&mut back, &reference), src.len());
        assert_eq!(back, src);
        let native = ZSTD_createThreadPool(1).unwrap();
        let rayon = std::sync::Arc::new(rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap());
        for pool in 0..3 {
            let mut c = ZSTD_createCCtx().unwrap();
            setup(&mut c);
            match pool {
                1 => assert_eq!(ZSTD_CCtx_refThreadPool(&mut c, Some(&native)), 0),
                2 => assert_eq!(ZSTD_CCtx_refRayonThreadPool(&mut c, Some(&rayon)), 0),
                _ => {}
            }
            for _ in 0..2 {
                assert!(ZSTD_isError(ZSTD_compress2(&mut c, &mut dst, &src)), "pool {pool}");
                // Streaming the same input with an unknown size works.
                assert_eq!(stream(&mut c), reference, "pool {pool}");
            }
            // Abandon a frame whose panicked job is still unjoined.
            let (mut ip, mut op) = (0, 0);
            assert_eq!(ZSTD_CCtx_setPledgedSrcSize(&mut c, R10_PANIC_PLEDGE), 0);
            let _ = ZSTD_compressStream2(&mut c, &mut dst[..10], &mut op, &src, &mut ip, ZSTD_EndDirective::ZSTD_e_continue);
            let _ = ZSTD_compressStream2(&mut c, &mut dst[..10], &mut op, &src, &mut ip, ZSTD_EndDirective::ZSTD_e_continue);
            assert_eq!(ZSTD_CCtx_reset(&mut c, ZSTD_ResetDirective::ZSTD_reset_session_only), 0);
            assert_eq!(stream(&mut c), reference, "pool {pool}");
        }
        // The shared pools still run other contexts' jobs.
        let mut c = ZSTD_createCCtx().unwrap();
        setup(&mut c);
        assert_eq!(ZSTD_CCtx_refThreadPool(&mut c, Some(&native)), 0);
        let half = &src[..2_000_000];
        let expect = {
            let mut d = ZSTD_createCCtx().unwrap();
            setup(&mut d);
            let mut out = vec![0u8; ZSTD_compressBound(half.len())];
            let n = ZSTD_compress2(&mut d, &mut out, half);
            out.truncate(n);
            out
        };
        let mut out = vec![0u8; ZSTD_compressBound(half.len())];
        let n = ZSTD_compress2(&mut c, &mut out, half);
        assert_eq!(out[..n], expect[..]);
    }
}
