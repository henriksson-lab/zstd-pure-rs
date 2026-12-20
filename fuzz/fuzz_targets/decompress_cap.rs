#![no_main]
//! Differential decoder fuzzing against upstream with caller-chosen output
//! capacities, dictionaries and the block-level API: one-shot decoding into
//! a `dst` of arbitrary size, `ZSTD_decompress_usingDict` with a dictionary
//! cut from the input, and `ZSTD_decompressBlock` on a sequence of blocks.
//! Return values (including error codes) and output must match upstream.
use libfuzzer_sys::fuzz_target;
use zstd_pure_rs::prelude::*;

#[path = "c.rs"]
mod c;

mod cx {
    use core::ffi::c_void;
    extern "C" {
        pub fn ZSTD_getErrorCode(code: usize) -> core::ffi::c_int;
        pub fn ZSTD_decompressBegin(d: *mut super::c::DCtx) -> usize;
        pub fn ZSTD_decompressBlock(d: *mut super::c::DCtx, dst: *mut c_void, cap: usize, src: *const c_void, n: usize) -> usize;
    }
}

fn cap_of(sel: u16) -> usize {
    if sel < 1024 {
        sel as usize
    } else {
        ((sel as usize - 1024) * 9).min(1 << 19)
    }
}

/// Normalized result: Ok(n) or Err(error code).
fn norm_rs(r: usize) -> Result<usize, i32> {
    if ERR_isError(r) {
        Err(ZSTD_getErrorCode(r).as_i32())
    } else {
        Ok(r)
    }
}

fn norm_c(r: usize) -> Result<usize, i32> {
    unsafe {
        if c::ZSTD_isError(r) != 0 {
            Err(cx::ZSTD_getErrorCode(r))
        } else {
            Ok(r)
        }
    }
}

fn one_shot(src: &[u8], cap: usize, dict: Option<&[u8]>) {
    let mut out_c = vec![0u8; cap];
    let rc = unsafe {
        let d = c::ZSTD_createDCtx();
        c::ZSTD_DCtx_setParameter(d, 100, 20);
        let n = match dict {
            Some(dict) => c::ZSTD_decompress_usingDict(d, out_c.as_mut_ptr().cast(), cap, src.as_ptr().cast(), src.len(), dict.as_ptr().cast(), dict.len()),
            None => c::ZSTD_decompressDCtx(d, out_c.as_mut_ptr().cast(), cap, src.as_ptr().cast(), src.len()),
        };
        c::ZSTD_freeDCtx(d);
        norm_c(n)
    };
    let mut d = ZSTD_createDCtx();
    ZSTD_DCtx_setParameter(&mut d, ZSTD_dParameter::ZSTD_d_windowLogMax, 20);
    let mut out = vec![0u8; cap];
    let n = match dict {
        Some(dict) => ZSTD_decompress_usingDict(&mut d, &mut out, src, dict),
        None => ZSTD_decompressDCtx(&mut d, &mut out, src),
    };
    let rr = norm_rs(n);
    assert_eq!(rr, rc, "result differs from upstream (cap {cap}, dict {:?})", dict.map(|d| d.len()));
    if let Ok(n) = rr {
        assert!(out[..n] == out_c[..n], "output differs from upstream");
    }
}

fn blocks(data: &[u8]) {
    const OUT: usize = 1 << 20;
    let mut out_c = vec![0u8; OUT];
    let mut out_r = vec![0u8; OUT];
    let dc = unsafe { c::ZSTD_createDCtx() };
    unsafe { cx::ZSTD_decompressBegin(dc) };
    let mut d = ZSTD_createDCtx();
    ZSTD_decompressBegin(&mut d);
    let mut ip = 0usize;
    let mut op = 0usize;
    while ip + 3 <= data.len() {
        let len = (u16::from_le_bytes([data[ip], data[ip + 1]]) as usize) & 0x7fff;
        let sel = data[ip + 2];
        ip += 3;
        let end = (ip + len).min(data.len());
        let blk = &data[ip..end];
        ip = end;
        // Never 0: upstream skips its continuity update for an empty dst and
        // then reads before the buffer (a NULL-based prefix) on later blocks.
        let cap = if sel == 255 { 1 << 17 } else { 1 + (sel as usize) * 61 }.min(OUT - op);
        let rc = norm_c(unsafe {
            cx::ZSTD_decompressBlock(dc, out_c.as_mut_ptr().add(op).cast(), cap, blk.as_ptr().cast(), blk.len())
        });
        let rr = norm_rs(ZSTD_decompressBlock(&mut d, &mut out_r[op..op + cap], blk));
        assert_eq!(rr, rc, "decompressBlock result differs (cap {cap}, len {})", blk.len());
        match rr {
            Ok(n) => {
                assert!(out_r[op..op + n] == out_c[op..op + n], "decompressBlock output differs");
                op += n;
            }
            Err(_) => break,
        }
    }
    unsafe { c::ZSTD_freeDCtx(dc) };
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 3 {
        return;
    }
    let mode = data[0] % 3;
    let sel = u16::from_le_bytes([data[1], data[2]]);
    let src = &data[3..];
    match mode {
        0 => one_shot(src, cap_of(sel), None),
        1 => {
            let k = (sel as usize % 4096).min(src.len());
            one_shot(&src[k..], 1 << 18, Some(&src[..k]));
        }
        _ => blocks(src),
    }
});
