//! Audit round 10: unsafe code regression coverage of `src/compress` and
//! `src/dict_builder` (see `docs/UNSAFE_AUDIT_compress.md`).
//!
//! The defects fixed in this round are in crate-private functions and are
//! pinned by unit tests next to them. These tests drive the public API
//! through the paths whose unchecked reads rely on cross-function
//! invariants (table-index history I1, block-view slicing, rep bounds), so
//! that Miri runs on single tests cover them: non-contiguous
//! `compressContinue` buffers (extDict), a small sliding window, tiny and
//! empty dictionaries, attached CDicts (dictMatchState), minimum table
//! sizes and tiny `dstCapacity`.

use zstd_pure_rs::prelude::*;

fn text(n: usize, mut seed: u32) -> Vec<u8> {
    const WORDS: [&[u8]; 8] = [
        b"alpha ",
        b"beta ",
        b"gamma ",
        b"delta ",
        b"x",
        b"yy",
        b"zzz\n",
        b"0123456789",
    ];
    let mut out = Vec::with_capacity(n + 16);
    while out.len() < n {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let w = WORDS[(seed >> 29) as usize];
        out.extend_from_slice(w);
        if seed & 0x100 != 0 {
            out.push((seed >> 16) as u8);
        }
    }
    out.truncate(n);
    out
}

fn cp(strategy: ZSTD_strategy, window_log: u32, min_match: u32) -> ZSTD_compressionParameters {
    ZSTD_compressionParameters {
        windowLog: window_log,
        chainLog: 6,
        hashLog: 6,
        searchLog: 1,
        minMatch: min_match,
        targetLength: 0,
        strategy,
    }
}

const STRATEGIES: [ZSTD_strategy; 9] = [
    ZSTD_fast,
    ZSTD_dfast,
    ZSTD_greedy,
    ZSTD_lazy,
    ZSTD_lazy2,
    ZSTD_btlazy2,
    ZSTD_btopt,
    ZSTD_btultra,
    ZSTD_btultra2,
];

/// Compresses `chunks` (each its own allocation, so consecutive inputs are
/// never contiguous and the window turns the previous segment into an
/// extDict) with `compressContinue` / `compressEnd`, then decompresses.
fn continue_roundtrip(params: ZSTD_compressionParameters, dict: &[u8], chunks: &[Vec<u8>]) {
    let fp = ZSTD_FrameParameters {
        contentSizeFlag: 0,
        checksumFlag: 1,
        noDictIDFlag: 1,
    };
    let mut cctx = ZSTD_createCCtx().unwrap();
    let rc = ZSTD_compressBegin_advanced(
        &mut cctx,
        dict,
        ZSTD_parameters {
            cParams: params,
            fParams: fp,
        },
        ZSTD_CONTENTSIZE_UNKNOWN,
    );
    assert!(!ZSTD_isError(rc), "{}", ZSTD_getErrorName(rc));
    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut frame = Vec::new();
    for (i, c) in chunks.iter().enumerate() {
        let mut out = vec![0u8; ZSTD_compressBound(c.len()) + 32];
        let n = if i + 1 == chunks.len() {
            ZSTD_compressEnd(&mut cctx, &mut out, c)
        } else {
            ZSTD_compressContinue(&mut cctx, &mut out, c)
        };
        assert!(
            !ZSTD_isError(n),
            "{:?} chunk {i}: {}",
            params,
            ZSTD_getErrorName(n)
        );
        frame.extend_from_slice(&out[..n]);
    }
    let mut back = vec![0u8; total + 1];
    let d = ZSTD_decompress_usingDict(&mut ZSTD_createDCtx(), &mut back, &frame, dict);
    assert_eq!(d, total, "{:?}: {}", params, ZSTD_getErrorName(d));
    let expected: Vec<u8> = chunks.concat();
    assert_eq!(&back[..total], &expected[..]);
}

fn chunked(seed: u32, sizes: &[usize]) -> Vec<Vec<u8>> {
    let all = text(sizes.iter().sum(), seed);
    let mut off = 0;
    sizes
        .iter()
        .map(|&s| {
            let v = all[off..off + s].to_vec();
            off += s;
            v
        })
        .collect()
}

/// extDict paths of every strategy, with minimum tables, a 1 KiB window and
/// segment lengths around the 8-byte `HASH_READ_SIZE` boundary.
#[test]
fn r10_extdict_all_strategies_min_tables() {
    let chunks = chunked(1, &[9, 1, 8, 7, 300, 16, 2000, 3, 1200]);
    for &s in &STRATEGIES {
        for mm in [3u32, 4, 5, 6, 7] {
            continue_roundtrip(cp(s, 10, mm), &[], &chunks);
        }
    }
}

/// Prefix (raw content) dictionaries of tiny sizes, including sizes below
/// and at `HASH_READ_SIZE`, followed by non-contiguous input.
#[test]
fn r10_tiny_raw_dicts_then_extdict() {
    let dict_src = text(64, 7);
    let chunks = chunked(3, &[40, 5, 700, 9]);
    for &s in &STRATEGIES {
        for dl in [1usize, 7, 8, 9, 15, 33] {
            continue_roundtrip(cp(s, 11, 4), &dict_src[..dl], &chunks);
        }
    }
}

/// Attached CDicts (dictMatchState, plus dedicated dict search for the lazy
/// strategies at their default parameters) with one-shot compression.
#[test]
fn r10_cdict_attach_all_levels() {
    let dict = text(3000, 11);
    let src = text(5000, 12);
    for level in [1, 2, 3, 4, 5, 6, 8, 11, 13, 16, 18, 19] {
        let cdict = ZSTD_createCDict(&dict, level).unwrap();
        let mut cctx = ZSTD_createCCtx().unwrap();
        let mut out = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress_usingCDict(&mut cctx, &mut out, &src, &cdict);
        assert!(!ZSTD_isError(n), "level {level}: {}", ZSTD_getErrorName(n));
        let mut back = vec![0u8; src.len()];
        let d = ZSTD_decompress_usingDict(&mut ZSTD_createDCtx(), &mut back, &out[..n], &dict);
        assert_eq!(d, src.len(), "level {level}");
        assert_eq!(back, src);
    }
}

/// Tiny `dstCapacity` on every strategy: an error or a valid frame, never a
/// write past `dst`.
#[test]
fn r10_tiny_dst_capacity_all_strategies() {
    let src = text(3000, 21);
    for &s in &STRATEGIES {
        for cap in [0usize, 1, 5, 9, 17, 64] {
            let mut cctx = ZSTD_createCCtx().unwrap();
            let fp = ZSTD_FrameParameters {
                contentSizeFlag: 1,
                checksumFlag: 0,
                noDictIDFlag: 1,
            };
            let rc = ZSTD_compressBegin_advanced(
                &mut cctx,
                &[],
                ZSTD_parameters {
                    cParams: cp(s, 12, 4),
                    fParams: fp,
                },
                src.len() as u64,
            );
            assert!(!ZSTD_isError(rc));
            let mut dst = vec![0u8; cap];
            let n = ZSTD_compressEnd(&mut cctx, &mut dst, &src);
            assert!(ZSTD_isError(n) || n <= cap);
        }
    }
}
