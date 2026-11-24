// Minimal FFI to the vendored upstream library.
#![allow(non_camel_case_types, dead_code)]
use core::ffi::{c_int, c_uint, c_void};

pub enum DCtx {}
extern "C" {
    pub fn ZSTD_isError(code: usize) -> c_uint;
    pub fn ZSTD_createDCtx() -> *mut DCtx;
    pub fn ZSTD_freeDCtx(d: *mut DCtx) -> usize;
    pub fn ZSTD_DCtx_setParameter(d: *mut DCtx, p: c_int, v: c_int) -> usize;
    pub fn ZSTD_decompressDCtx(d: *mut DCtx, dst: *mut c_void, cap: usize, src: *const c_void, n: usize) -> usize;
    pub fn ZSTD_decompress_usingDict(d: *mut DCtx, dst: *mut c_void, cap: usize, src: *const c_void, n: usize, dict: *const c_void, dn: usize) -> usize;
}

/// One-shot upstream decode with a window limit; Ok(bytes) or Err(()).
pub fn decode(src: &[u8], cap: usize, dict: Option<&[u8]>) -> Result<Vec<u8>, ()> {
    let mut out = vec![0u8; cap];
    unsafe {
        let d = ZSTD_createDCtx();
        ZSTD_DCtx_setParameter(d, 100, 20); // windowLogMax 20, same as the Rust side
        let n = match dict {
            Some(dict) => ZSTD_decompress_usingDict(d, out.as_mut_ptr().cast(), cap, src.as_ptr().cast(), src.len(), dict.as_ptr().cast(), dict.len()),
            None => ZSTD_decompressDCtx(d, out.as_mut_ptr().cast(), cap, src.as_ptr().cast(), src.len()),
        };
        ZSTD_freeDCtx(d);
        if ZSTD_isError(n) != 0 {
            return Err(());
        }
        out.truncate(n);
    }
    Ok(out)
}
