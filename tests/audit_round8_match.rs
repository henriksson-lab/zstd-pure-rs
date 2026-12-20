//! Regressions for the eighth audit (match finders and window management).
//!
//! The sweep tests drive every strategy through each window shape the
//! public API allows (no dictionary, prefix, loaded dictionary, attached
//! CDict, dedicated dictionary search, non-contiguous bufferless input,
//! streaming over a small window) with table and search parameters at
//! their limits. Sized for Miri:
//! `MIRIFLAGS=-Zmiri-ignore-leaks cargo +nightly miri test --test audit_round8_match`.
#![allow(non_snake_case)]
use zstd_pure_rs::prelude::*;

use ZSTD_cParameter::{ZSTD_c_strategy, ZSTD_c_windowLog, ZSTD_c_hashLog, ZSTD_c_chainLog, ZSTD_c_searchLog, ZSTD_c_minMatch, ZSTD_c_targetLength, ZSTD_c_enableLongDistanceMatching, ZSTD_c_ldmHashLog, ZSTD_c_ldmMinMatch, ZSTD_c_ldmBucketSizeLog, ZSTD_c_ldmHashRateLog};

fn data(n: usize, seed: u32) -> Vec<u8> {
    let words: [&[u8]; 7] =
        [b"lorem ", b"ipsum ", b"dolor ", b"sit ", b"amet, ", b"zstd ", b"aaaaaaaaaaaaaaaa"];
    let mut v = Vec::with_capacity(n);
    let mut x = seed;
    while v.len() < n {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        if x >> 28 == 0 {
            v.push((x >> 16) as u8);
        } else {
            v.extend_from_slice(words[((x >> 16) % 7) as usize]);
        }
    }
    v.truncate(n);
    v
}

const fn small() -> bool {
    cfg!(miri)
}

/// (hashLog, chainLog, searchLog, minMatch, targetLength). The last one
/// has `hashLog > chainLog` (dedicated dictionary search) and 64-entry
/// rows.
const TABLES: [(i32, i32, i32, i32, i32); 4] =
    [(6, 6, 1, 3, 0), (6, 7, 1, 7, 999), (11, 11, 5, 4, 1), (12, 8, 6, 6, 0)];

fn set_params(cctx: &mut ZSTD_CCtx, strategy: i32, t: (i32, i32, i32, i32, i32), wlog: i32) {
    let p = [
        (ZSTD_c_strategy, strategy),
        (ZSTD_c_windowLog, wlog),
        (ZSTD_c_hashLog, t.0),
        (ZSTD_c_chainLog, t.1),
        (ZSTD_c_searchLog, t.2),
        (ZSTD_c_minMatch, t.3),
        (ZSTD_c_targetLength, t.4),
    ];
    for (k, v) in p {
        let r = ZSTD_CCtx_setParameter(cctx, k, v);
        assert!(!ZSTD_isError(r), "{k:?}={v}");
    }
}

fn check_decode(frame: &[u8], src: &[u8], dict: &[u8], what: &str) {
    let mut out = vec![0u8; src.len() + 64];
    let mut dctx = ZSTD_createDCtx();
    let d = if dict.is_empty() {
        ZSTD_decompressDCtx(&mut dctx, &mut out, frame)
    } else {
        ZSTD_decompress_usingDict(&mut dctx, &mut out, frame, dict)
    };
    assert_eq!(d, src.len(), "{what}: {}", if ZSTD_isError(d) { ZSTD_getErrorName(d) } else { "" });
    assert!(out[..d] == *src, "{what}: content");
}

#[derive(Clone, Copy, Debug)]
enum Dict {
    None,
    Prefix,
    Load(i32),
    CDict { attach: i32, dds: bool },
}

fn one_shot(strategy: i32, t: (i32, i32, i32, i32, i32), dmode: Dict, dict: &[u8], src: &[u8]) {
    let what = format!("strategy {strategy} tables {t:?} dict {dmode:?} dict len {}", dict.len());
    let mut cctx = ZSTD_createCCtx().unwrap();
    set_params(&mut cctx, strategy, t, 10);
    let cdict;
    match dmode {
        Dict::None => {}
        Dict::Prefix => {
            assert!(!ZSTD_isError(ZSTD_CCtx_refPrefix(&mut cctx, dict)));
        }
        Dict::Load(attach) => {
            ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_forceAttachDict, attach);
            assert!(!ZSTD_isError(ZSTD_CCtx_loadDictionary(&mut cctx, dict)));
        }
        Dict::CDict { attach, dds } => {
            ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_forceAttachDict, attach);
            let mut cp = ZSTD_getCParams(3, src.len() as u64, dict.len());
            cp.strategy = strategy as u32;
            cp.windowLog = 10;
            cp.hashLog = t.0 as u32;
            cp.chainLog = t.1 as u32;
            cp.searchLog = t.2 as u32;
            cp.minMatch = t.3 as u32;
            cp.targetLength = t.4 as u32;
            let mut cpar = ZSTD_createCCtxParams().unwrap();
            ZSTD_CCtxParams_init(&mut cpar, 3);
            let mut params = ZSTD_getParams(3, src.len() as u64, dict.len());
            params.cParams = cp;
            ZSTD_CCtxParams_init_advanced(&mut cpar, params);
            ZSTD_CCtxParams_setParameter(&mut cpar, ZSTD_c_enableDedicatedDictSearch, dds as i32);
            cdict = ZSTD_createCDict_advanced2(
                dict,
                ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
                ZSTD_dictContentType_e::ZSTD_dct_rawContent,
                &cpar,
            );
            let Some(cd) = cdict.as_deref() else { return };
            assert!(!ZSTD_isError(ZSTD_CCtx_refCDict(&mut cctx, cd)));
        }
    }
    let mut out = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut cctx, &mut out, src);
    assert!(!ZSTD_isError(n), "{what}: {}", ZSTD_getErrorName(n));
    let d = if matches!(dmode, Dict::None) { &[][..] } else { dict };
    check_decode(&out[..n], src, d, &what);
}

fn sweep_one_shot(dicts: &[Dict], dict_lens: &[usize]) {
    let src = data(if small() { 2500 } else { 40_000 }, 5);
    let dsrc = data(if small() { 3000 } else { 70_000 }, 5);
    for strategy in 1..=9 {
        for &t in &TABLES {
            for &dmode in dicts {
                for &dl in dict_lens {
                    one_shot(strategy, t, dmode, &dsrc[..dl.min(dsrc.len())], &src);
                }
            }
        }
    }
}

#[test]
fn sweep_no_dict() {
    sweep_one_shot(&[Dict::None], &[0]);
}

#[test]
fn sweep_prefix() {
    sweep_one_shot(&[Dict::Prefix], &[1, 9, 2000, 100_000]);
}

#[test]
fn sweep_load_dictionary() {
    sweep_one_shot(&[Dict::Load(0), Dict::Load(1), Dict::Load(2)], &[1, 9, 2000, 100_000]);
}

#[test]
fn sweep_cdict() {
    sweep_one_shot(
        &[
            Dict::CDict { attach: 1, dds: false },
            Dict::CDict { attach: 1, dds: true },
            Dict::CDict { attach: 2, dds: false },
        ],
        &[9, 2000, 100_000],
    );
}

/// Bufferless API with each chunk in its own allocation: every
/// `ZSTD_compressContinue` starts a new segment, the previous one becomes
/// the extDict.
#[test]
fn sweep_noncontiguous_continue() {
    let src = data(if small() { 3000 } else { 60_000 }, 9);
    let dict = data(1500, 3);
    let chunk_sizes: &[usize] = &[1, 7, 8, 9, 300, 1500];
    for strategy in 1..=9u32 {
        for &t in &TABLES {
            // 0: no dictionary, 1: raw dictionary, 2: CDict (attached).
            for dict_kind in 0..3 {
                let with_dict = dict_kind != 0;
                let what = format!("strategy {strategy} tables {t:?} dict {dict_kind}");
                let mut cctx = ZSTD_createCCtx().unwrap();
                let mut params = ZSTD_getParams(3, 0, 0);
                params.cParams.strategy = strategy;
                params.cParams.windowLog = 10;
                params.cParams.hashLog = t.0 as u32;
                params.cParams.chainLog = t.1 as u32;
                params.cParams.searchLog = t.2 as u32;
                params.cParams.minMatch = t.3 as u32;
                params.cParams.targetLength = t.4 as u32;
                let d: &[u8] = if with_dict { &dict } else { &[] };
                let r = if dict_kind == 2 {
                    let Some(cdict) = ZSTD_createCDict_advanced(
                        d,
                        ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
                        ZSTD_dictContentType_e::ZSTD_dct_rawContent,
                        params.cParams,
                    ) else {
                        continue;
                    };
                    ZSTD_compressBegin_usingCDict(&mut cctx, &cdict)
                } else {
                    ZSTD_compressBegin_advanced(&mut cctx, d, params, u64::MAX)
                };
                assert!(!ZSTD_isError(r), "{what}: {}", ZSTD_getErrorName(r));
                let mut frame = Vec::new();
                let mut pos = 0usize;
                let mut k = 0usize;
                let mut held: Vec<Vec<u8>> = Vec::new();
                while pos < src.len() {
                    let n = chunk_sizes[k % chunk_sizes.len()].min(src.len() - pos);
                    k += 1;
                    // A fresh allocation per chunk (kept alive) so no two
                    // chunks are adjacent in memory.
                    let mut buf = Vec::with_capacity(n + 64);
                    buf.extend_from_slice(&src[pos..pos + n]);
                    pos += n;
                    let mut out = vec![0u8; ZSTD_compressBound(n) + 32];
                    let last = pos == src.len();
                    let c = if last {
                        ZSTD_compressEnd(&mut cctx, &mut out, &buf)
                    } else {
                        ZSTD_compressContinue(&mut cctx, &mut out, &buf)
                    };
                    assert!(!ZSTD_isError(c), "{what}: {}", ZSTD_getErrorName(c));
                    frame.extend_from_slice(&out[..c]);
                    held.push(buf);
                }
                check_decode(&frame, &src, d, &what);
            }
        }
    }
}

/// Streaming with a 1 KB window over input several windows long, in
/// small chunks with flushes: the stream buffer wraps and the window
/// slides past its start.
#[test]
fn sweep_streaming_small_window() {
    let src = data(if small() { 4000 } else { 80_000 }, 13);
    let dict = data(1200, 4);
    for strategy in 1..=9 {
        for &t in &TABLES {
            for dmode in [Dict::None, Dict::Prefix, Dict::Load(0)] {
                let what = format!("strategy {strategy} tables {t:?} dict {dmode:?}");
                let mut cctx = ZSTD_createCCtx().unwrap();
                set_params(&mut cctx, strategy, t, 10);
                match dmode {
                    Dict::Prefix => assert!(!ZSTD_isError(ZSTD_CCtx_refPrefix(&mut cctx, &dict))),
                    Dict::Load(_) => {
                        assert!(!ZSTD_isError(ZSTD_CCtx_loadDictionary(&mut cctx, &dict)))
                    }
                    _ => {}
                }
                let mut out = vec![0u8; ZSTD_compressBound(src.len()) + 4096];
                let mut opos = 0usize;
                let mut ipos = 0usize;
                let mut step = 0usize;
                while ipos < src.len() {
                    let n = [1usize, 333, 700, 1024, 2047][step % 5].min(src.len() - ipos);
                    let end = ipos + n;
                    let mut p = 0usize;
                    let flush = if step % 3 == 2 {
                        ZSTD_EndDirective::ZSTD_e_flush
                    } else {
                        ZSTD_EndDirective::ZSTD_e_continue
                    };
                    let r = ZSTD_compressStream2(
                        &mut cctx,
                        &mut out,
                        &mut opos,
                        &src[ipos..end],
                        &mut p,
                        flush,
                    );
                    assert!(!ZSTD_isError(r), "{what}: {}", ZSTD_getErrorName(r));
                    ipos += p;
                    step += 1;
                }
                loop {
                    let mut p = 0usize;
                    let r = ZSTD_compressStream2(
                        &mut cctx,
                        &mut out,
                        &mut opos,
                        &[],
                        &mut p,
                        ZSTD_EndDirective::ZSTD_e_end,
                    );
                    assert!(!ZSTD_isError(r), "{what}: {}", ZSTD_getErrorName(r));
                    if r == 0 {
                        break;
                    }
                }
                let d: &[u8] = if matches!(dmode, Dict::None) { &[] } else { &dict };
                check_decode(&out[..opos], &src, d, &what);
            }
        }
    }
}

/// Long-distance matching with its parameters at their limits.
#[test]
fn sweep_ldm() {
    let mut src = data(if small() { 3000 } else { 60_000 }, 21);
    let copy = src[..src.len() / 3].to_vec();
    src.extend_from_slice(&copy);
    for strategy in [1, 3, 5, 7, 9] {
        for (hl, mm, bs, hr) in [(6, 4, 1, 0), (6, 4096, 8, 25), (10, 16, 3, 2)] {
            let what = format!("strategy {strategy} ldm {hl} {mm} {bs} {hr}");
            let mut cctx = ZSTD_createCCtx().unwrap();
            set_params(&mut cctx, strategy, TABLES[2], 12);
            for (k, v) in [
                (ZSTD_c_enableLongDistanceMatching, 1),
                (ZSTD_c_ldmHashLog, hl),
                (ZSTD_c_ldmMinMatch, mm),
                (ZSTD_c_ldmBucketSizeLog, bs),
                (ZSTD_c_ldmHashRateLog, hr),
            ] {
                assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, k, v)), "{what} {k:?}");
            }
            let mut out = vec![0u8; ZSTD_compressBound(src.len())];
            let n = ZSTD_compress2(&mut cctx, &mut out, &src);
            assert!(!ZSTD_isError(n), "{what}: {}", ZSTD_getErrorName(n));
            check_decode(&out[..n], &src, &[], &what);
        }
    }
}
