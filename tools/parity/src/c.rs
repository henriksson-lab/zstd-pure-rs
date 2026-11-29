//! Minimal FFI surface of the vendored upstream library (compiled by build.rs).
#![allow(non_camel_case_types, non_snake_case, dead_code)]

use core::ffi::{c_char, c_int, c_uint, c_void};

#[repr(C)]
pub struct ZSTD_inBuffer {
    pub src: *const c_void,
    pub size: usize,
    pub pos: usize,
}

#[repr(C)]
pub struct ZSTD_outBuffer {
    pub dst: *mut c_void,
    pub size: usize,
    pub pos: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ZSTD_Sequence {
    pub offset: u32,
    pub litLength: u32,
    pub matchLength: u32,
    pub rep: u32,
}

pub enum CCtx {}
pub enum DCtx {}
pub enum CDict {}
pub enum DDict {}

extern "C" {
    /// csrc/parity_alloc.c: nonzero makes upstream's ZSTD_malloc zero its
    /// allocations. Set it before any upstream call, from one thread.
    pub static mut zstd_parity_zero_alloc: c_int;

    pub fn ZSTD_isError(code: usize) -> c_uint;
    pub fn ZSTD_getErrorName(code: usize) -> *const c_char;
    pub fn ZSTD_compressBound(srcSize: usize) -> usize;

    pub fn ZSTD_createCCtx() -> *mut CCtx;
    pub fn ZSTD_freeCCtx(cctx: *mut CCtx) -> usize;
    pub fn ZSTD_CCtx_setParameter(cctx: *mut CCtx, param: c_int, value: c_int) -> usize;
    pub fn ZSTD_CCtx_setPledgedSrcSize(cctx: *mut CCtx, size: u64) -> usize;
    pub fn ZSTD_CCtx_reset(cctx: *mut CCtx, reset: c_int) -> usize;
    pub fn ZSTD_CCtx_loadDictionary(cctx: *mut CCtx, dict: *const c_void, size: usize) -> usize;
    pub fn ZSTD_CCtx_refPrefix(cctx: *mut CCtx, prefix: *const c_void, size: usize) -> usize;
    pub fn ZSTD_CCtx_refCDict(cctx: *mut CCtx, cdict: *const CDict) -> usize;
    pub fn ZSTD_compress2(
        cctx: *mut CCtx,
        dst: *mut c_void,
        cap: usize,
        src: *const c_void,
        size: usize,
    ) -> usize;
    pub fn ZSTD_compressStream2(
        cctx: *mut CCtx,
        output: *mut ZSTD_outBuffer,
        input: *mut ZSTD_inBuffer,
        endOp: c_int,
    ) -> usize;
    pub fn ZSTD_createCDict(dict: *const c_void, size: usize, level: c_int) -> *mut CDict;
    pub fn ZSTD_generateSequences(
        cctx: *mut CCtx,
        outSeqs: *mut ZSTD_Sequence,
        outSeqsSize: usize,
        src: *const c_void,
        srcSize: usize,
    ) -> usize;
    pub fn ZSTD_freeCDict(cdict: *mut CDict) -> usize;
    pub fn ZSTD_compressBegin_usingDict(cctx: *mut CCtx, dict: *const c_void, dictSize: usize, level: c_int) -> usize;
    pub fn ZSTD_compressBegin(cctx: *mut CCtx, level: c_int) -> usize;
    pub fn ZSTD_compressContinue(cctx: *mut CCtx, dst: *mut c_void, cap: usize, src: *const c_void, size: usize) -> usize;
    pub fn ZSTD_compressEnd(cctx: *mut CCtx, dst: *mut c_void, cap: usize, src: *const c_void, size: usize) -> usize;

    pub fn ZSTD_createDCtx() -> *mut DCtx;
    pub fn ZSTD_freeDCtx(dctx: *mut DCtx) -> usize;
    pub fn ZSTD_DCtx_setParameter(dctx: *mut DCtx, param: c_int, value: c_int) -> usize;
    pub fn ZSTD_DCtx_loadDictionary(dctx: *mut DCtx, dict: *const c_void, size: usize) -> usize;
    pub fn ZSTD_DCtx_refPrefix(dctx: *mut DCtx, prefix: *const c_void, size: usize) -> usize;
    pub fn ZSTD_DCtx_refDDict(dctx: *mut DCtx, ddict: *const DDict) -> usize;
    pub fn ZSTD_createDDict(dict: *const c_void, size: usize) -> *mut DDict;
    pub fn ZSTD_freeDDict(ddict: *mut DDict) -> usize;
    pub fn ZSTD_decompressStream(
        dctx: *mut DCtx,
        output: *mut ZSTD_outBuffer,
        input: *mut ZSTD_inBuffer,
    ) -> usize;
    pub fn ZSTD_decompressDCtx(
        dctx: *mut DCtx,
        dst: *mut c_void,
        cap: usize,
        src: *const c_void,
        size: usize,
    ) -> usize;
}

#[repr(C)]
pub struct ZDICT_params_t {
    pub compressionLevel: c_int,
    pub notificationLevel: c_uint,
    pub dictID: c_uint,
}

#[repr(C)]
pub struct ZDICT_legacy_params_t {
    pub selectivityLevel: c_uint,
    pub zParams: ZDICT_params_t,
}

#[repr(C)]
pub struct ZDICT_cover_params_t {
    pub k: c_uint,
    pub d: c_uint,
    pub steps: c_uint,
    pub nbThreads: c_uint,
    pub splitPoint: f64,
    pub shrinkDict: c_uint,
    pub shrinkDictMaxRegression: c_uint,
    pub zParams: ZDICT_params_t,
}

#[repr(C)]
pub struct ZDICT_fastCover_params_t {
    pub k: c_uint,
    pub d: c_uint,
    pub f: c_uint,
    pub steps: c_uint,
    pub nbThreads: c_uint,
    pub splitPoint: f64,
    pub accel: c_uint,
    pub shrinkDict: c_uint,
    pub shrinkDictMaxRegression: c_uint,
    pub zParams: ZDICT_params_t,
}

extern "C" {
    pub fn ZDICT_trainFromBuffer(
        dst: *mut c_void, cap: usize, samples: *const c_void,
        sampleSizes: *const usize, nbSamples: c_uint,
    ) -> usize;
    pub fn ZDICT_trainFromBuffer_cover(
        dst: *mut c_void, cap: usize, samples: *const c_void,
        sampleSizes: *const usize, nbSamples: c_uint, params: ZDICT_cover_params_t,
    ) -> usize;
    pub fn ZDICT_optimizeTrainFromBuffer_cover(
        dst: *mut c_void, cap: usize, samples: *const c_void,
        sampleSizes: *const usize, nbSamples: c_uint, params: *mut ZDICT_cover_params_t,
    ) -> usize;
    pub fn ZDICT_trainFromBuffer_fastCover(
        dst: *mut c_void, cap: usize, samples: *const c_void,
        sampleSizes: *const usize, nbSamples: c_uint, params: ZDICT_fastCover_params_t,
    ) -> usize;
    pub fn ZDICT_optimizeTrainFromBuffer_fastCover(
        dst: *mut c_void, cap: usize, samples: *const c_void,
        sampleSizes: *const usize, nbSamples: c_uint, params: *mut ZDICT_fastCover_params_t,
    ) -> usize;
    pub fn ZDICT_trainFromBuffer_legacy(
        dst: *mut c_void,
        cap: usize,
        samples: *const c_void,
        sampleSizes: *const usize,
        nbSamples: c_uint,
        params: ZDICT_legacy_params_t,
    ) -> usize;
    pub fn ZDICT_addEntropyTablesFromBuffer(
        dict: *mut c_void, contentSize: usize, cap: usize, samples: *const c_void,
        sampleSizes: *const usize, nbSamples: c_uint,
    ) -> usize;
    pub fn ZDICT_finalizeDictionary(
        dst: *mut c_void,
        cap: usize,
        content: *const c_void,
        contentSize: usize,
        samples: *const c_void,
        sampleSizes: *const usize,
        nbSamples: c_uint,
        params: ZDICT_params_t,
    ) -> usize;
}

pub fn err_name(code: usize) -> String {
    unsafe { std::ffi::CStr::from_ptr(ZSTD_getErrorName(code)) }
        .to_string_lossy()
        .into_owned()
}

pub fn is_error(code: usize) -> bool {
    unsafe { ZSTD_isError(code) != 0 }
}

// ---------------------------------------------------------------- capiseq
// Stateful compression API (used by the `capiseq` subcommand).

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ZSTD_compressionParameters {
    pub windowLog: c_uint,
    pub chainLog: c_uint,
    pub hashLog: c_uint,
    pub searchLog: c_uint,
    pub minMatch: c_uint,
    pub targetLength: c_uint,
    pub strategy: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ZSTD_frameParameters {
    pub contentSizeFlag: c_int,
    pub checksumFlag: c_int,
    pub noDictIDFlag: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ZSTD_parameters {
    pub cParams: ZSTD_compressionParameters,
    pub fParams: ZSTD_frameParameters,
}

#[repr(C)]
pub struct ZSTD_customMem {
    pub customAlloc: *const c_void,
    pub customFree: *const c_void,
    pub opaque: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZSTD_frameProgression {
    pub ingested: u64,
    pub consumed: u64,
    pub produced: u64,
    pub flushed: u64,
    pub currentJobID: c_uint,
    pub nbActiveWorkers: c_uint,
}

pub enum CCtxParams {}

extern "C" {
    pub fn ZSTD_CCtx_getParameter(c: *const CCtx, p: c_int, v: *mut c_int) -> usize;
    pub fn ZSTD_CCtx_loadDictionary_advanced(c: *mut CCtx, d: *const c_void, n: usize, dlm: c_int, dct: c_int) -> usize;
    pub fn ZSTD_CCtx_refPrefix_advanced(c: *mut CCtx, d: *const c_void, n: usize, dct: c_int) -> usize;
    pub fn ZSTD_CCtx_setCParams(c: *mut CCtx, cp: ZSTD_compressionParameters) -> usize;
    pub fn ZSTD_CCtx_setFParams(c: *mut CCtx, fp: ZSTD_frameParameters) -> usize;
    pub fn ZSTD_CCtx_setParams(c: *mut CCtx, p: ZSTD_parameters) -> usize;
    pub fn ZSTD_CCtx_setParametersUsingCCtxParams(c: *mut CCtx, p: *const CCtxParams) -> usize;
    pub fn ZSTD_createCCtxParams() -> *mut CCtxParams;
    pub fn ZSTD_freeCCtxParams(p: *mut CCtxParams) -> usize;
    pub fn ZSTD_CCtxParams_setParameter(p: *mut CCtxParams, param: c_int, v: c_int) -> usize;
    pub fn ZSTD_compressCCtx(c: *mut CCtx, d: *mut c_void, cap: usize, s: *const c_void, n: usize, l: c_int) -> usize;
    pub fn ZSTD_compress_usingDict(c: *mut CCtx, d: *mut c_void, cap: usize, s: *const c_void, n: usize, dict: *const c_void, dn: usize, l: c_int) -> usize;
    pub fn ZSTD_compress_usingCDict(c: *mut CCtx, d: *mut c_void, cap: usize, s: *const c_void, n: usize, cd: *const CDict) -> usize;
    pub fn ZSTD_compress_usingCDict_advanced(c: *mut CCtx, d: *mut c_void, cap: usize, s: *const c_void, n: usize, cd: *const CDict, fp: ZSTD_frameParameters) -> usize;
    pub fn ZSTD_compress_advanced(c: *mut CCtx, d: *mut c_void, cap: usize, s: *const c_void, n: usize, dict: *const c_void, dn: usize, p: ZSTD_parameters) -> usize;
    pub fn ZSTD_compressStream(c: *mut CCtx, o: *mut ZSTD_outBuffer, i: *mut ZSTD_inBuffer) -> usize;
    pub fn ZSTD_flushStream(c: *mut CCtx, o: *mut ZSTD_outBuffer) -> usize;
    pub fn ZSTD_endStream(c: *mut CCtx, o: *mut ZSTD_outBuffer) -> usize;
    pub fn ZSTD_initCStream(c: *mut CCtx, l: c_int) -> usize;
    pub fn ZSTD_initCStream_srcSize(c: *mut CCtx, l: c_int, pss: u64) -> usize;
    pub fn ZSTD_initCStream_usingDict(c: *mut CCtx, d: *const c_void, n: usize, l: c_int) -> usize;
    pub fn ZSTD_initCStream_usingCDict(c: *mut CCtx, cd: *const CDict) -> usize;
    pub fn ZSTD_initCStream_advanced(c: *mut CCtx, d: *const c_void, n: usize, p: ZSTD_parameters, pss: u64) -> usize;
    pub fn ZSTD_initCStream_usingCDict_advanced(c: *mut CCtx, cd: *const CDict, fp: ZSTD_frameParameters, pss: u64) -> usize;
    pub fn ZSTD_resetCStream(c: *mut CCtx, pss: u64) -> usize;
    pub fn ZSTD_getFrameProgression(c: *const CCtx) -> ZSTD_frameProgression;
    pub fn ZSTD_toFlushNow(c: *mut CCtx) -> usize;
    pub fn ZSTD_createCDict_byReference(d: *const c_void, n: usize, l: c_int) -> *mut CDict;
    pub fn ZSTD_createCDict_advanced(d: *const c_void, n: usize, dlm: c_int, dct: c_int, cp: ZSTD_compressionParameters, mem: ZSTD_customMem) -> *mut CDict;
    pub fn ZSTD_createCDict_advanced2(d: *const c_void, n: usize, dlm: c_int, dct: c_int, p: *const CCtxParams, mem: ZSTD_customMem) -> *mut CDict;
    pub fn ZSTD_getDictID_fromCDict(cd: *const CDict) -> c_uint;
    pub fn ZSTD_getCParams(l: c_int, hint: u64, dictSize: usize) -> ZSTD_compressionParameters;
    pub fn ZSTD_compressBegin_advanced(c: *mut CCtx, d: *const c_void, n: usize, p: ZSTD_parameters, pss: u64) -> usize;
    pub fn ZSTD_compressBegin_usingCDict(c: *mut CCtx, cd: *const CDict) -> usize;
    pub fn ZSTD_compressBegin_usingCDict_advanced(c: *mut CCtx, cd: *const CDict, fp: ZSTD_frameParameters, pss: u64) -> usize;
    pub fn ZSTD_compressBlock(c: *mut CCtx, d: *mut c_void, cap: usize, s: *const c_void, n: usize) -> usize;
    pub fn ZSTD_getBlockSize(c: *const CCtx) -> usize;
    pub fn ZSTD_copyCCtx(dst: *mut CCtx, src: *const CCtx, pss: u64) -> usize;
    pub fn ZSTD_compressSequences(c: *mut CCtx, d: *mut c_void, cap: usize, seqs: *const ZSTD_Sequence, ns: usize, s: *const c_void, n: usize) -> usize;
    pub fn ZSTD_compressSequencesAndLiterals(c: *mut CCtx, d: *mut c_void, cap: usize, seqs: *const ZSTD_Sequence, ns: usize, lits: *const c_void, litSize: usize, litCap: usize, dsize: usize) -> usize;
    pub fn ZSTD_sequenceBound(n: usize) -> usize;
    pub fn ZSTD_mergeBlockDelimiters(seqs: *mut ZSTD_Sequence, n: usize) -> usize;
    pub fn ZSTD_DCtx_loadDictionary_advanced(d: *mut DCtx, dict: *const c_void, n: usize, dlm: c_int, dct: c_int) -> usize;
    pub fn ZSTD_decompress_usingDict(d: *mut DCtx, dst: *mut c_void, cap: usize, s: *const c_void, n: usize, dict: *const c_void, dn: usize) -> usize;
}
