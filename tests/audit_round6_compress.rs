//! Regressions for the sixth audit (compression API).
#![allow(non_snake_case)]
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use zstd_pure_rs::prelude::*;

/// Counts the bytes the current thread holds, so a test can check that a
/// failed call frees what it allocated.
struct CountingAlloc;

thread_local! {
    static LIVE_BYTES: Cell<isize> = const { Cell::new(0) };
    static FAIL_ALLOCATION_AFTER: Cell<Option<usize>> = const { Cell::new(None) };
}

fn track(delta: isize) {
    let _ = LIVE_BYTES.try_with(|c| c.set(c.get() + delta));
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if FAIL_ALLOCATION_AFTER.try_with(|remaining| match remaining.get() {
            Some(0) => {
                remaining.set(None);
                true
            }
            Some(count) => {
                remaining.set(Some(count - 1));
                false
            }
            None => false,
        }).unwrap_or(false) {
            return std::ptr::null_mut();
        }
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            track(layout.size() as isize);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            track(layout.size() as isize);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        track(-(layout.size() as isize));
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            track(new_size as isize - layout.size() as isize);
        }
        p
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn live_bytes() -> isize {
    LIVE_BYTES.with(|c| c.get())
}

#[test]
fn dict_header_size_reports_entropy_allocation_failure() {
    let dict = include_bytes!("fixtures/r5_optassert.dict");
    let expected = ZDICT_getDictHeaderSize(dict);
    assert!(!ZSTD_isError(expected));
    let before = live_bytes();
    for allocation in 0..4 {
        FAIL_ALLOCATION_AFTER.with(|remaining| remaining.set(Some(allocation)));
        let result = ZDICT_getDictHeaderSize(dict);
        FAIL_ALLOCATION_AFTER.with(|remaining| assert_eq!(remaining.replace(None), None));
        assert_eq!(ZSTD_getErrorCode(result), zstd_pure_rs::ErrorCode::MemoryAllocation);
        assert_eq!(live_bytes(), before);
    }
    assert_eq!(ZDICT_getDictHeaderSize(dict), expected);
}

fn seq(offset: u32, litLength: u32, matchLength: u32) -> ZSTD_Sequence {
    ZSTD_Sequence { offset, litLength, matchLength, rep: 0 }
}

// `ZSTD_estimateDDictSize` overflowed (a panic in debug builds) for a
// dictionary size near `usize::MAX`.
#[test]
fn estimateDDictSize_huge_dict_is_an_error() {
    let r = ZSTD_estimateDDictSize(usize::MAX, ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy);
    assert!(ZSTD_isError(r));
    let r = ZSTD_estimateDDictSize(usize::MAX, ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef);
    assert!(!ZSTD_isError(r));
}

// A failed `ZSTD_initStaticCDict` (here: a zstd dictionary with corrupt
// entropy tables) leaked the CDict with its match-state tables.
#[test]
fn initStaticCDict_failure_does_not_leak() {
    let mut dict = vec![0u8; 4096];
    dict[..4].copy_from_slice(&0xEC30_A437u32.to_le_bytes());
    dict[4..8].copy_from_slice(&1234u32.to_le_bytes());
    for (i, b) in dict[8..].iter_mut().enumerate() {
        *b = (i * 7 + 3) as u8;
    }
    let cParams = ZSTD_getCParams(3, 0, dict.len());
    let mut workspace = vec![0u64; ZSTD_estimateCDictSize(dict.len(), 3) / 8 + 1024];
    // SAFETY: reinterpreting an initialized u64 buffer as bytes.
    let ws: &mut [u8] = unsafe {
        std::slice::from_raw_parts_mut(workspace.as_mut_ptr() as *mut u8, workspace.len() * 8)
    };
    assert!(ZSTD_initStaticCDict(ws, &dict, ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy, ZSTD_dictContentType_e::ZSTD_dct_auto, cParams).is_none());
    let before = live_bytes();
    for _ in 0..8 {
        assert!(ZSTD_initStaticCDict(ws, &dict, ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy, ZSTD_dictContentType_e::ZSTD_dct_auto, cParams).is_none());
    }
    assert_eq!(live_bytes(), before);
}

// No-delimiter sequences whose last sequence runs past the end of `src`:
// upstream stops after the block it flags as last (the frame is truncated
// and does not decode, but that is upstream's output); Rust went on to
// write further blocks after the last one.
#[test]
fn compressSequences_noDelim_stops_after_last_block_like_upstream() {
    let src: Vec<u8> = (0..100u32).map(|i| (i % 7) as u8).collect();
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut dst = vec![0u8; 1000];
    let n = ZSTD_compressSequences(&mut cctx, &mut dst, &[seq(7, 10, 95)], &src);
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
    // Upstream's output for the same call.
    let expected = [
        0x28, 0xb5, 0x2f, 0xfd, 0x20, 0x64, 0x51, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
        0x06, 0x00, 0x01, 0x02,
    ];
    assert_eq!(&dst[..n], &expected);

    // Sequences that describe more than `src` but end on a split match
    // still give upstream's (valid) frame.
    let mut cctx = ZSTD_createCCtx().unwrap();
    let n = ZSTD_compressSequences(&mut cctx, &mut dst, &[seq(7, 10, 200)], &src);
    let mut back = vec![0u8; 100];
    assert_eq!(ZSTD_decompress(&mut back, &dst[..n]), 100);
    assert_eq!(back, src);
}
