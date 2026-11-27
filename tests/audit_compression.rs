//! Public-entry compression checks for the unchecked match finders.
use zstd_pure_rs::prelude::*;

fn corpus(n: usize, mut seed: u32) -> Vec<u8> {
    (0..n)
        .map(|i| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if i % 97 < 83 {
                b"abracadabra---0123456789"[i % 23]
            } else {
                (seed >> 24) as u8
            }
        })
        .collect()
}

#[test]
fn public_matcher_boundaries_and_raw_dictionaries() {
    use ZSTD_cParameter::*;
    let dict = corpus(2048, 7);
    for strategy in 1..=9 {
        for min_match in [3, 4, 6, 7] {
            for row in [1, 2] {
                for n in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257, 2048] {
                    let src = corpus(n, 13);
                    for use_dict in [false, true] {
                        let mut ctx = ZSTD_createCCtx().unwrap();
                        for (p, v) in [
                            (ZSTD_c_strategy, strategy),
                            (ZSTD_c_minMatch, min_match),
                            (ZSTD_c_windowLog, 10),
                            (ZSTD_c_hashLog, 10),
                            (ZSTD_c_chainLog, 10),
                            (ZSTD_c_searchLog, 4),
                            (ZSTD_c_useRowMatchFinder, row),
                        ] {
                            assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut ctx, p, v)));
                        }
                        let d = if use_dict { dict.as_slice() } else { &[] };
                        assert!(!ZSTD_isError(ZSTD_CCtx_loadDictionary(&mut ctx, d)));
                        let mut compressed = vec![0; ZSTD_compressBound(n)];
                        let size = ZSTD_compress2(&mut ctx, &mut compressed, &src);
                        assert!(!ZSTD_isError(size), "strategy={strategy} min={min_match} row={row} n={n} dict={use_dict}: {}", ZSTD_getErrorName(size));
                        let mut decoder = ZSTD_createDCtx();
                        let mut out = vec![0; n];
                        let read = ZSTD_decompress_usingDict(
                            &mut decoder,
                            &mut out,
                            &compressed[..size],
                            d,
                        );
                        assert_eq!(
                            read, n,
                            "strategy={strategy} min={min_match} row={row} n={n} dict={use_dict}"
                        );
                        assert_eq!(out, src);
                    }
                }
            }
        }
    }
}

#[test]
fn public_optimal_prepared_dictionary_and_reset() {
    let dict = corpus(512, 7);
    let src = corpus(1024, 7);
    for level in [16, 19, 22] {
        let cdict = ZSTD_createCDict(&dict, level).unwrap();
        let mut ctx = ZSTD_createCCtx().unwrap();
        let mut compressed = vec![0; ZSTD_compressBound(src.len())];
        for _ in 0..2 {
            let size = ZSTD_compress_usingCDict(&mut ctx, &mut compressed, &src, &cdict);
            assert!(!ZSTD_isError(size));
            let mut decoder = ZSTD_createDCtx();
            let mut out = vec![0; src.len()];
            let read =
                ZSTD_decompress_usingDict(&mut decoder, &mut out, &compressed[..size], &dict);
            assert_eq!(read, src.len());
            assert_eq!(out, src);
            assert!(!ZSTD_isError(ZSTD_CCtx_reset(
                &mut ctx,
                ZSTD_ResetDirective::ZSTD_reset_session_only
            )));
        }
    }
}

#[test]
fn public_matchers_across_block_and_window_boundaries() {
    use ZSTD_cParameter::*;
    let src = corpus(2 * 128 * 1024 + 33, 17);
    let dict = corpus(3072, 19);
    for strategy in [1, 2, 3, 6, 7, 8, 9] {
        for ldm in [0, 1] {
            let mut ctx = ZSTD_createCCtx().unwrap();
            for (p, v) in [
                (ZSTD_c_strategy, strategy),
                (ZSTD_c_windowLog, 12),
                (ZSTD_c_hashLog, 10),
                (ZSTD_c_chainLog, 10),
                (ZSTD_c_searchLog, 3),
                (ZSTD_c_enableLongDistanceMatching, ldm),
                (ZSTD_c_targetLength, 4095),
            ] {
                assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut ctx, p, v)));
            }
            assert!(!ZSTD_isError(ZSTD_CCtx_loadDictionary(&mut ctx, &dict)));
            let mut compressed = vec![0; ZSTD_compressBound(src.len())];
            let size = ZSTD_compress2(&mut ctx, &mut compressed, &src);
            assert!(
                !ZSTD_isError(size),
                "strategy={strategy} ldm={ldm}: {}",
                ZSTD_getErrorName(size)
            );
            let mut decoder = ZSTD_createDCtx();
            let mut out = vec![0; src.len()];
            let read =
                ZSTD_decompress_usingDict(&mut decoder, &mut out, &compressed[..size], &dict);
            assert_eq!(read, src.len(), "strategy={strategy} ldm={ldm}");
            assert_eq!(out, src);
        }
    }
}

#[test]
fn public_optimal_small_tables_dictionary() {
    let dict = corpus(64, 7);
    let src = corpus(160, 7);
    let params = ZSTD_compressionParameters {
        windowLog: 10,
        chainLog: 6,
        hashLog: 6,
        searchLog: 1,
        minMatch: 3,
        targetLength: 4095,
        strategy: 9,
    };
    assert!(!ZSTD_isError(ZSTD_checkCParams(params)));
    let cdict = ZSTD_createCDict_advanced(
        &dict,
        ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
        ZSTD_dictContentType_e::ZSTD_dct_rawContent,
        params,
    )
    .unwrap();
    let mut ctx = ZSTD_createCCtx().unwrap();
    let mut compressed = vec![0; ZSTD_compressBound(src.len())];
    let size = ZSTD_compress_usingCDict(&mut ctx, &mut compressed, &src, &cdict);
    assert!(!ZSTD_isError(size));
    let mut decoder = ZSTD_createDCtx();
    let mut out = vec![0; src.len()];
    let read = ZSTD_decompress_usingDict(&mut decoder, &mut out, &compressed[..size], &dict);
    assert_eq!(read, src.len());
    assert_eq!(out, src);
}
