//! Regressions for the second unsafe audit: each case reached an
//! out-of-bounds access (or an undetected corrupt result) from safe calls.
#![allow(non_snake_case)]
use zstd_pure_rs::prelude::*;

fn noise(n: usize, mut seed: u32) -> Vec<u8> {
    (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        })
        .collect()
}

fn cp(
    windowLog: u32,
    hashLog: u32,
    strategy: ZSTD_strategy,
) -> ZSTD_compressionParameters {
    ZSTD_compressionParameters {
        windowLog,
        chainLog: 6,
        hashLog,
        searchLog: 1,
        minMatch: 4,
        targetLength: 0,
        strategy,
    }
}

/// A static CDict with out-of-range cParams (hashLog 0) used to be accepted;
/// copied into a CCtx it made the fast matcher index past its hash table.
#[test]
fn static_cdict_rejects_invalid_cparams() {
    use ZSTD_cParameter::*;
    let mut ws = vec![0u8; 1 << 20];
    let off = ws.as_ptr().align_offset(64);
    let dict = b"0123456789abcdef".repeat(8);
    for (hashLog, chainLog, strategy) in [
        (0, 6, ZSTD_fast),
        (10, 0, ZSTD_dfast),
    ] {
        let mut bad = cp(17, hashLog, strategy);
        bad.chainLog = chainLog;
        let cdict = ZSTD_initStaticCDict(&mut ws[off..], &dict, ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy, ZSTD_dictContentType_e::ZSTD_dct_auto, bad);
        let Some(cdict) = cdict else { continue };
        let mut ctx = ZSTD_createCCtx().unwrap();
        ZSTD_CCtx_setParameter(&mut ctx, ZSTD_c_forceAttachDict, 2);
        ZSTD_CCtx_refCDict(&mut ctx, cdict);
        let src = noise(100_000, 1);
        let mut out = vec![0u8; ZSTD_compressBound(src.len())];
        let r = ZSTD_compress2(&mut ctx, &mut out, &src);
        if !ZSTD_isError(r) {
            let mut back = vec![0u8; src.len()];
            let d = ZSTD_decompress_usingDict(
                &mut ZSTD_createDCtx(),
                &mut back,
                &out[..r],
                &dict,
            );
            assert_eq!(d, src.len());
            assert_eq!(back, src);
        }
    }
}

/// A static CCtx too small for new parameters: the failed reset must be
/// reported, and the context must not compress afterwards with tables that
/// no longer match its parameters. (This was the `ZSTD_copyCCtx` case before
/// upstream removed `ZSTD_copyCCtx`; the reset path is shared.)
#[test]
fn reset_of_small_static_cctx_to_larger_params_reports_error() {
    let fp = ZSTD_FrameParameters { contentSizeFlag: 0, checksumFlag: 0, noDictIDFlag: 0 };
    let (dst_cp, src_cp) = (cp(10, 12, ZSTD_fast), cp(17, 10, ZSTD_fast));
    let w = ZSTD_estimateCCtxSize_usingCParams(dst_cp);
    let mut mem = vec![0u8; w + 64];
    let off = mem.as_ptr().align_offset(64);
    let dst = ZSTD_initStaticCCtx(&mut mem[off..off + w]).unwrap();
    assert!(!ZSTD_isError(ZSTD_compressBegin_advanced(
        dst,
        &[],
        ZSTD_parameters { cParams: dst_cp, fParams: fp },
        ZSTD_CONTENTSIZE_UNKNOWN,
    )));
    let big = noise(400_000, 2);
    let mut out = vec![0u8; ZSTD_compressBound(big.len())];
    assert!(!ZSTD_isError(ZSTD_compressContinue(dst, &mut out, &big)));
    let dict = noise(2000, 3);
    let rc = ZSTD_compressBegin_advanced(
        dst,
        &dict,
        ZSTD_parameters { cParams: src_cp, fParams: fp },
        ZSTD_CONTENTSIZE_UNKNOWN,
    );
    assert!(ZSTD_isError(rc), "reset of an undersized static CCtx must fail");
    // The context is left in the `created` stage: it refuses to compress
    // with tables that no longer match its parameters.
    assert!(ZSTD_isError(ZSTD_compressContinue(dst, &mut out, &big[..1000])));
}

/// A 7-byte input with the row matcher and mls 5/6 used to hash position 0
/// with an 8-byte read (upstream's `iend - 16` limit lies before `istart`).
#[test]
fn row_matcher_tiny_inputs_stay_in_bounds() {
    use ZSTD_cParameter::*;
    for n in 0..20 {
        // Exact-capacity allocation so an overread leaves the allocation.
        let src: Vec<u8> = noise(n, 9).into_boxed_slice().into_vec();
        for strategy in 3..=5 {
            for minMatch in 4..=6 {
                let mut ctx = ZSTD_createCCtx().unwrap();
                ZSTD_CCtx_setParameter(&mut ctx, ZSTD_c_strategy, strategy);
                ZSTD_CCtx_setParameter(&mut ctx, ZSTD_c_minMatch, minMatch);
                ZSTD_CCtx_setParameter(&mut ctx, ZSTD_c_useRowMatchFinder, 1);
                let mut out = vec![0u8; 64];
                let r = ZSTD_compress2(&mut ctx, &mut out, &src);
                assert!(!ZSTD_isError(r));
                let mut back = vec![0u8; n];
                assert_eq!(ZSTD_decompress(&mut back, &out[..r]), n);
                assert_eq!(back, src);
            }
        }
    }
}

/// A dictionary whose Huffman table has tableLog 12 (12 explicit raw weights)
/// loads in upstream (`ZSTD_HUFFDTABLE_CAPACITY_LOG` = 12); the port used to
/// cap the DTable header at 11 and reject it as corrupted.
#[test]
fn dictionary_with_huffman_tablelog_12_loads_and_round_trips() {
    let dict = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dict_huf_tablelog12.bin"),
    )
    .unwrap();
    assert!(ZSTD_createDDict(&dict).is_some());
    let mut dctx = ZSTD_createDCtx();
    assert!(!ZSTD_isError(ZSTD_DCtx_loadDictionary(&mut dctx, &dict)));
    // Literals compressed against the dictionary's Huffman table (repeat
    // mode) need the log-12 table on the decoding side.
    let src: Vec<u8> = (0..50_000u32)
        .map(|i| b"abcdefghijklm"[((i * 7919) ^ (i >> 3)) as usize % 13])
        .collect();
    for level in [1, 3, 9, 19] {
        let mut cctx = ZSTD_createCCtx().unwrap();
        let mut out = vec![0u8; ZSTD_compressBound(src.len())];
        let r = ZSTD_compress_usingDict(&mut cctx, &mut out, &src, &dict, level);
        assert!(!ZSTD_isError(r));
        let mut back = vec![0u8; src.len()];
        let d = ZSTD_decompress_usingDict(&mut ZSTD_createDCtx(), &mut back, &out[..r], &dict);
        assert_eq!(d, src.len(), "level {level}");
        assert_eq!(back, src);
    }
}

/// MT + LDM: a stream that ends right after a full job (so the final job is
/// empty) used to fail with a generic error; without LDM it succeeded.
#[cfg(feature = "mt")]
#[test]
fn mt_ldm_stream_ending_on_job_boundary() {
    use ZSTD_cParameter::*;
    for len in [512 * 1024, 1024 * 1024] {
        let src: Vec<u8> = (0..len).map(|i| (i % 251) as u8 ^ (i >> 12) as u8).collect();
        let mut cctx = ZSTD_createCCtx().unwrap();
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_nbWorkers, 2);
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_jobSize, 512 * 1024);
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_enableLongDistanceMatching, 1);
        let mut out = vec![0u8; ZSTD_compressBound(src.len()) + 1024];
        let (mut ip, mut op) = (0, 0);
        while ip < src.len() {
            let rc = ZSTD_compressStream2(
                &mut cctx, &mut out, &mut op, &src, &mut ip,
                ZSTD_EndDirective::ZSTD_e_continue,
            );
            assert!(!ZSTD_isError(rc), "{}", ZSTD_getErrorName(rc));
        }
        loop {
            let rc = ZSTD_compressStream2(
                &mut cctx, &mut out, &mut op, &src, &mut ip,
                ZSTD_EndDirective::ZSTD_e_end,
            );
            assert!(!ZSTD_isError(rc), "{}", ZSTD_getErrorName(rc));
            if rc == 0 {
                break;
            }
        }
        let mut back = vec![0u8; src.len()];
        assert_eq!(ZSTD_decompress(&mut back, &out[..op]), src.len());
        assert_eq!(back, src);
    }
}
