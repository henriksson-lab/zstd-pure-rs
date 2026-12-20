//! Regressions for the eighth audit: compressor orchestration and the
//! entropy encoders. Sized for Miri (also on i686):
//! `MIRIFLAGS=-Zmiri-ignore-leaks cargo +nightly miri test --test audit_round8_compress`
#![allow(non_snake_case)]
use zstd_pure_rs::prelude::*;


fn data(n: usize, seed: u32) -> Vec<u8> {
    let words: [&[u8]; 6] = [b"lorem ", b"ipsum ", b"dolor ", b"sit ", b"amet, ", b"zstd "];
    let mut v = Vec::with_capacity(n);
    let mut x = seed;
    while v.len() < n {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        if x >> 27 == 0 {
            v.push((x >> 16) as u8);
        } else {
            v.extend_from_slice(words[((x >> 16) % 6) as usize]);
        }
    }
    v.truncate(n);
    v
}

fn set(cctx: &mut ZSTD_CCtx, p: ZSTD_cParameter, v: i32) {
    let rc = ZSTD_CCtx_setParameter(cctx, p, v);
    assert!(!ZSTD_isError(rc), "{p:?}={v}: {}", ZSTD_getErrorName(rc));
}

fn small_cctx(strategy: i32) -> Box<ZSTD_CCtx> {
    let mut cctx = ZSTD_createCCtx().unwrap();
    set(&mut cctx, ZSTD_cParameter::ZSTD_c_windowLog, 12);
    set(&mut cctx, ZSTD_cParameter::ZSTD_c_hashLog, 8);
    set(&mut cctx, ZSTD_cParameter::ZSTD_c_chainLog, 8);
    set(&mut cctx, ZSTD_cParameter::ZSTD_c_searchLog, 2);
    set(&mut cctx, ZSTD_cParameter::ZSTD_c_minMatch, 4);
    set(&mut cctx, ZSTD_cParameter::ZSTD_c_strategy, strategy);
    cctx
}

fn check_decodes(frame: &[u8], src: &[u8]) {
    let mut out = vec![0u8; src.len()];
    let d = ZSTD_decompress(&mut out, frame);
    assert_eq!(d, src.len(), "{}", ZSTD_getErrorName(d));
    assert_eq!(out, src);
}

/// Every strategy with `targetCBlockSize` and the block splitter, into
/// every small `dst` capacity: an error or a frame that decodes.
#[test]
fn tiny_dst_capacities_all_strategies() {
    let src = data(1200, 3);
    let caps: Vec<usize> = if cfg!(miri) {
        vec![0, 1, 5, 6, 9, 12, 20, 40, 100, 300, 600, 1300]
    } else {
        (0..1300).collect()
    };
    for strategy in 1..=9 {
        for mode in 0..3 {
            let mut cctx = small_cctx(strategy);
            match mode {
                1 => set(&mut cctx, ZSTD_cParameter::ZSTD_c_targetCBlockSize, 1340),
                2 => set(&mut cctx, ZSTD_cParameter::ZSTD_c_blockSplitterLevel, 6),
                _ => {}
            }
            let mut full = vec![0u8; ZSTD_compressBound(src.len())];
            let n = ZSTD_compress2(&mut cctx, &mut full, &src);
            assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
            check_decodes(&full[..n], &src);
            for &cap in &caps {
                let mut dst = vec![0u8; cap];
                let r = ZSTD_compress2(&mut cctx, &mut dst, &src);
                if !ZSTD_isError(r) {
                    assert_eq!(&dst[..r], &full[..n], "strategy {strategy} mode {mode} cap {cap}");
                }
            }
        }
    }
}

/// `ZSTD_ldm_getTableSize` rounded each LDM table to 64 bytes; upstream's
/// `ZSTD_cwksp_alloc_size` does not round, so small windows (a bucket
/// table of a few bytes) gave a larger estimate. Deltas from upstream.
#[test]
fn ldm_estimate_matches_upstream_small_windows() {
    for (wl, upstream_delta) in [(10, 708), (11, 900), (12, 1284), (13, 2052), (14, 4104)] {
        let mut e = [0usize; 2];
        for ldm in 0..2 {
            let mut p = ZSTD_createCCtxParams().unwrap();
            ZSTD_CCtxParams_init(&mut p, 1);
            ZSTD_CCtxParams_setParameter(&mut p, ZSTD_cParameter::ZSTD_c_windowLog, wl);
            ZSTD_CCtxParams_setParameter(&mut p, ZSTD_cParameter::ZSTD_c_enableLongDistanceMatching, ldm as i32);
            e[ldm] = ZSTD_estimateCCtxSize_usingCCtxParams(&p);
            assert!(!ZSTD_isError(e[ldm]));
        }
        assert_eq!(e[1] - e[0], upstream_delta, "windowLog {wl}");
    }
}

/// With `targetCBlockSize`, the superblock encoder chose the bit-packing
/// mode from the window log. On 32-bit targets an unvalidated offset of
/// 2^26 from a sequence producer then overflowed the bit container
/// (debug assertion; corrupt output in release).
#[test]
fn superblock_packs_long_external_offset() {
    fn producer(_: usize, out: &mut [ZSTD_Sequence], src: &[u8], _: &[u8], _: i32, _: usize) -> usize {
        out[0] = ZSTD_Sequence { offset: 1 << 26, litLength: 100, matchLength: 20, rep: 0 };
        out[1] = ZSTD_Sequence { offset: 0, litLength: src.len() as u32 - 120, matchLength: 0, rep: 0 };
        2
    }
    let src = data(1000, 9);
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_registerSequenceProducer(&mut cctx, 0, Some(producer));
    set(&mut cctx, ZSTD_cParameter::ZSTD_c_targetCBlockSize, 1340);
    let mut dst = vec![0u8; 2048];
    let n = ZSTD_compress2(&mut cctx, &mut dst, &src);
    // Upstream (64-bit): 526 bytes; the sequence section ends the frame.
    assert_eq!(n, 526, "{}", ZSTD_getErrorName(n));
    assert_eq!(&dst[n - 11..n], &[190, 2, 1, 0, 228, 0, 0, 0, 116, 143, 2]);
}

/// Superblock literals of one repeated byte (`set_rle`) into a sub-block
/// with fewer than 4 bytes left: a debug assertion in
/// `ZSTD_compressRleLiteralsBlock` fired before its `dstSize_tooSmall`
/// return. Results (sizes and errors) are upstream's.
#[test]
fn superblock_rle_literals_tiny_dst() {
    // Block 1: noise, all literals (a raw block, which leaves no slack in
    // `dst`). Block 2: one literal 'z' and a 10-byte match per 11 bytes,
    // so its literals are one repeated byte. Offsets are not validated
    // (the encoder does not read the match).
    fn producer(_: usize, out: &mut [ZSTD_Sequence], src: &[u8], _: &[u8], _: i32, _: usize) -> usize {
        let mut n = 0;
        if src[0] == b'z' {
            n = src.len() / 11;
            for seq in &mut out[..n] {
                *seq = ZSTD_Sequence { offset: 7, litLength: 1, matchLength: 10, rep: 0 };
            }
        }
        out[n] = ZSTD_Sequence { offset: 0, litLength: (src.len() - 11 * n) as u32, matchLength: 0, rep: 0 };
        n + 1
    }
    let mut src: Vec<u8> = (0..1024u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
    for i in 0..93 {
        src.push(b'z');
        src.extend(data(10, i));
    }
    src.push(b'z');
    assert_eq!(src.len(), 2048);
    let mut results = Vec::new();
    let mut dst = vec![0u8; 1100];
    for cap in 1030..1100 {
        let mut cctx = ZSTD_createCCtx().unwrap();
        ZSTD_registerSequenceProducer(&mut cctx, 0, Some(producer));
        set(&mut cctx, ZSTD_cParameter::ZSTD_c_targetCBlockSize, 1340);
        set(&mut cctx, ZSTD_cParameter::ZSTD_c_maxBlockSize, 1024);
        let r = ZSTD_compress2(&mut cctx, &mut dst[..cap], &src) as isize as i64;
        if results.last().is_none_or(|&(_, last)| last != r) {
            results.push((cap, r));
        }
    }
    // Upstream: dstSize_tooSmall (-70) until the frame fits.
    assert_eq!(results, [(1030, -70), (1089, 1080)]);
}
