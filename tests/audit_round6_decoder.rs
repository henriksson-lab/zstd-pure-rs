//! Regressions for the sixth audit (decoder hardening review).
#![allow(non_snake_case)]
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};
use zstd_pure_rs::prelude::*;

/// Counts live heap bytes allocated by the current thread's tests, so a
/// leak on an error path shows up as a nonzero balance.
struct Counting;
static LIVE: AtomicIsize = AtomicIsize::new(0);
thread_local! { static TRACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
fn tracking() -> bool {
    TRACK.try_with(|t| t.get()).unwrap_or(false)
}
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if tracking() {
            LIVE.fetch_add(l.size() as isize, Ordering::SeqCst);
        }
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if tracking() {
            LIVE.fetch_sub(l.size() as isize, Ordering::SeqCst);
        }
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if tracking() {
            LIVE.fetch_add(n as isize - l.size() as isize, Ordering::SeqCst);
        }
        System.realloc(p, l, n)
    }
}
#[global_allocator]
static A: Counting = Counting;

const MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

fn block_header(last: bool, ty: u32, size: u32) -> [u8; 3] {
    let v = last as u32 | (ty << 1) | (size << 3);
    [v as u8, (v >> 8) as u8, (v >> 16) as u8]
}

/// `ZSTD_DECOMPRESSION_MARGIN` with a zero block size divided by zero
/// (a panic), and overflowed for huge sizes; it must return an error.
#[test]
fn decompression_margin_macro_rejects_bad_block_size() {
    let zero = std::hint::black_box(0usize);
    let r = ZSTD_DECOMPRESSION_MARGIN(1, zero);
    assert!(ZSTD_isError(r));
    let r = ZSTD_DECOMPRESSION_MARGIN(std::hint::black_box(usize::MAX), 1);
    assert!(ZSTD_isError(r));
    // Unchanged for ordinary inputs.
    assert_eq!(ZSTD_DECOMPRESSION_MARGIN(0, 1024), 1046);
    assert_eq!(ZSTD_DECOMPRESSION_MARGIN(1 << 20, 1 << 17), 18 + 4 + 3 * 8 + (1 << 17));
}

/// A failed `ZSTD_initStaticDDict` must not leak the DDict it built.
#[test]
fn static_ddict_failure_does_not_leak() {
    // Zstd dictionary magic followed by garbage entropy tables.
    let mut dict = vec![0x37, 0xa4, 0x30, 0xec, 1, 0, 0, 0];
    dict.extend(std::iter::repeat_n(0xffu8, 200));
    // 8-byte aligned workspace.
    let mut words = vec![0u64; (1 << 20) / 8];
    let wksp: &mut [u8] = unsafe {
        std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), words.len() * 8)
    };
    TRACK.with(|t| t.set(true));
    let before = LIVE.load(Ordering::SeqCst);
    for _ in 0..4 {
        let r = ZSTD_initStaticDDict(wksp, &dict, ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef, ZSTD_dictContentType_e::ZSTD_dct_auto);
        assert!(r.is_none());
    }
    let after = LIVE.load(Ordering::SeqCst);
    TRACK.with(|t| t.set(false));
    assert_eq!(after - before, 0, "leaked {} bytes", after - before);
}


fn raw_block(last: bool, data: &[u8]) -> Vec<u8> {
    let mut v = block_header(last, 0, data.len() as u32).to_vec();
    v.extend_from_slice(data);
    v
}

/// Frame header: 4-byte content size `fcs`, window log 17.
fn header_fcs32(fcs: u32) -> Vec<u8> {
    let mut v = MAGIC.to_vec();
    v.push(2 << 6);
    v.push((17 - 10) << 3);
    v.extend_from_slice(&fcs.to_le_bytes());
    v
}

/// Streams `src` in `in_chunk`-byte slices into a 1 MB output; returns
/// (last result, input consumed, output produced).
fn stream(src: &[u8], in_chunk: usize) -> (usize, usize, usize) {
    let mut d = ZSTD_createDCtx();
    let mut out = vec![0u8; 1 << 20];
    let (mut ip, mut op) = (0usize, 0usize);
    loop {
        let end = (ip + in_chunk).min(src.len());
        let r = ZSTD_decompressStream(&mut d, &mut out, &mut op, &src[..end], &mut ip);
        if ZSTD_isError(r) || ip == src.len() {
            return (r, ip, op);
        }
    }
}

/// Upstream decodes a buffered stream into `outBuff`, which holds just
/// the declared content size when that is smaller than the window: blocks
/// beyond it fail with `dstSize_tooSmall`. HEAD instead decoded every
/// block (40 kB of output for a frame declaring 10 bytes) and only
/// failed, if at all, at the last block.
#[test]
fn stream_blocks_beyond_small_content_size_fail_like_upstream() {
    // Truncated (no last block), so the single-pass shortcut is not taken.
    let mut f = header_fcs32(10);
    for i in 0..40u8 {
        f.extend(raw_block(false, &[b'A' + i % 26; 1000]));
    }
    let (r, _, op) = stream(&f, f.len());
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::DstSizeTooSmall);
    assert_eq!(op, 0);

    // Fed one byte at a time, upstream emits exactly the 10 bytes that
    // fit and then fails (checked against libzstd: in 23, out 10).
    let mut f = header_fcs32(10);
    for (i, b) in b"ABC".iter().copied().enumerate() {
        f.extend(raw_block(i == 2, &[b; 1000]));
    }
    let (r, ip, op) = stream(&f, 1);
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::DstSizeTooSmall);
    assert_eq!((ip, op), (23, 10));
}

/// An RLE block regenerating more than `outBuff` holds fails with
/// `dstSize_tooSmall` as upstream (HEAD: `corruption_detected` after
/// expanding it).
#[test]
fn stream_oversized_rle_block_is_dst_too_small() {
    // Unknown size, window log 10 (1 KB window).
    let mut f = MAGIC.to_vec();
    f.extend_from_slice(&[0, 0]);
    f.extend_from_slice(&block_header(false, 1, 100_000));
    f.push(7);
    f.extend(raw_block(true, &[b'z'; 200]));
    let (r, ip, op) = stream(&f, f.len());
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::DstSizeTooSmall);
    assert_eq!((ip, op), (0, 0));
}

/// Valid frames whose content size is below the window size decode
/// through the content-size-sized buffer, whatever the chunking.
#[test]
fn stream_small_content_size_frames_still_decode() {
    for &n in &[0usize, 1, 17, 1000, 5000, 70_000] {
        let src: Vec<u8> = (0..n).map(|i| (i * 7 % 251) as u8 ^ (i / 300) as u8).collect();
        let mut c = vec![0u8; ZSTD_compressBound(n)];
        let cn = ZSTD_compress(&mut c, &src, 3);
        assert!(!ZSTD_isError(cn));
        for &(ic, oc) in &[(1usize, 1usize), (13, 7), (4096, 333)] {
            let mut d = ZSTD_createDCtx();
            let mut out = vec![0u8; n];
            let (mut ip, mut op) = (0usize, 0usize);
            let mut guard = 0;
            loop {
                let iend = (ip + ic).min(cn);
                let oend = (op + oc).min(n);
                let r = ZSTD_decompressStream(&mut d, &mut out[..oend], &mut op, &c[..iend], &mut ip);
                assert!(!ZSTD_isError(r), "{n} {ic} {oc}: {}", ZSTD_getErrorName(r));
                if r == 0 {
                    break;
                }
                guard += 1;
                assert!(guard < 10_000_000);
            }
            assert_eq!(out, src, "{n} {ic} {oc}");
        }
    }
}
