//! Minimal FFI surface of the vendored upstream library (compiled by build.rs).
#![allow(non_camel_case_types, dead_code)]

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
