//! Regressions for the fifth audit (differential against upstream C).
#![allow(non_snake_case)]
use zstd_pure_rs::prelude::*;

fn compress_with_dict(level: i32, dict: &[u8], src: &[u8]) -> Vec<u8> {
    let mut c = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut c, ZSTD_cParameter::ZSTD_c_compressionLevel, level);
    assert_eq!(ZSTD_CCtx_loadDictionary(&mut c, dict), 0);
    let mut out = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut c, &mut out, src);
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
    out.truncate(n);
    let mut back = vec![0u8; src.len()];
    let d = ZSTD_decompress_usingDict(&mut ZSTD_createDCtx(), &mut back, &out, dict);
    assert!(!ZSTD_isError(d) && back == src);
    out
}

// The expected frames (`*.c.zst`) are upstream's output for the same calls.

// Hash-chain search with an attached dictionary: a `break` out of the
// prefix chain must not use up an attempt the dictionary search gets.
#[test]
fn lazy_hash_chain_dict_search_attempts_match_upstream() {
    let out = compress_with_dict(
        5,
        include_bytes!("fixtures/r5_nbatt.dict"),
        include_bytes!("fixtures/r5_nbatt.src"),
    );
    assert_eq!(out, include_bytes!("fixtures/r5_nbatt.c.zst"));
}

// Lazy skipping with an attached dictionary uses the post-increment step,
// like the no-dictionary path (only extDict uses the pre-increment value).
#[test]
fn lazy_skipping_with_attached_dict_matches_upstream() {
    let out = compress_with_dict(
        4,
        include_bytes!("fixtures/r5_lazyskip.dict"),
        include_bytes!("fixtures/r5_lazyskip.src"),
    );
    assert_eq!(out, include_bytes!("fixtures/r5_lazyskip.c.zst"));
}

#[test]
fn row_matcher_with_attached_dict_matches_upstream() {
    let out = compress_with_dict(
        5,
        include_bytes!("fixtures/r5_rowdms.dict"),
        include_bytes!("fixtures/r5_rowdms.src"),
    );
    assert_eq!(out, include_bytes!("fixtures/r5_rowdms.c.zst"));
}

/// A file of the vendored upstream sources (`zstd/`, not in the repository
/// or the package); `None`, and the test is skipped, when absent.
#[cfg(feature = "mt")]
fn upstream_source(rel: &str) -> Option<Vec<u8>> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("zstd/lib").join(rel);
    match std::fs::read(&path) {
        Ok(v) => Some(v),
        Err(_) => {
            eprintln!("skipping: {} not found", path.display());
            None
        }
    }
}

/// The vendored C sources make a deterministic text corpus (the expected
/// values below are upstream's for this corpus, so they follow the vendored
/// `zstd/` checkout and must be regenerated with the C library whenever these
/// four files change upstream).
#[cfg(feature = "mt")]
fn source_corpus() -> Option<Vec<u8>> {
    let mut v = Vec::new();
    for f in ["compress/zstd_compress.c", "compress/zstd_lazy.c", "compress/zstd_opt.c", "decompress/zstd_decompress.c"] {
        v.extend(upstream_source(f)?);
    }
    Some(v)
}

/// Deterministic source-like text, for tests that need no upstream values.
fn synthetic_text(n: usize) -> Vec<u8> {
    const WORDS: [&str; 16] = [
        "static ", "size_t ", "const ", "BYTE* ", "ip", "op", " = ", "+= ", "if (", ") {\n", "}\n", "return ",
        "ZSTD_", "matchLength", ";\n    ", "/* window */ ",
    ];
    let mut x: u32 = 0x9e37_79b9;
    let mut v = Vec::with_capacity(n + 32);
    while v.len() < n {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        v.extend_from_slice(WORDS[(x & 15) as usize].as_bytes());
        if x & 0x300 == 0 {
            v.extend_from_slice(format!("{}", x >> 20).as_bytes());
        }
    }
    v.truncate(n);
    v
}

// Multi-threaded with a dictionary (a CDict for the first job): upstream
// keeps the caller's forceMaxWindow for that job.
#[test]
#[cfg(feature = "mt")]
fn mt_first_job_with_cdict_keeps_force_max_window() {
    use zstd_pure_rs::common::xxhash::XXH64;
    use ZSTD_cParameter::*;
    let Some(src) = source_corpus() else { return };
    let dict = &src[..32768];
    // Upstream at v1.6.0-sec (upstream sync P2-3). The corpus is the vendored
    // upstream source, which the phase-2 picks change; at v1.6.0 it was
    // (160371, 0xab13df01c2ee6fde) and (151677, 0xee2d90f50e281713), after
    // P2-1 (161480, 0xd45c30f8b4bc741d) and (151774, 0xbab2d3729d1bfb76),
    // after P2-2 (160875, 0x7c97cd26c425d04e) and (152222, 0x836b3e7ae9766f49).
    for (level, want) in [(1, (162084, 0x8299dd047740884e)), (3, (152414, 0x050488ae49f6b198))] {
        let mut c = ZSTD_createCCtx().unwrap();
        ZSTD_CCtx_setParameter(&mut c, ZSTD_c_compressionLevel, level);
        ZSTD_CCtx_setParameter(&mut c, ZSTD_c_nbWorkers, 2);
        ZSTD_CCtx_setParameter(&mut c, ZSTD_c_forceMaxWindow, 1);
        assert_eq!(ZSTD_CCtx_loadDictionary(&mut c, dict), 0);
        let mut out = vec![0u8; ZSTD_compressBound(src.len())];
        let (mut op, mut ip) = (0, 0);
        let rc = ZSTD_compressStream2(&mut c, &mut out, &mut op, &src[..150_000], &mut ip, ZSTD_EndDirective::ZSTD_e_continue);
        assert!(!ZSTD_isError(rc));
        loop {
            let rc = ZSTD_compressStream2(&mut c, &mut out, &mut op, &src, &mut ip, ZSTD_EndDirective::ZSTD_e_end);
            assert!(!ZSTD_isError(rc));
            if rc == 0 {
                break;
            }
        }
        // (size, XXH64) of upstream's frame for the same calls
        assert_eq!((op, XXH64(&out[..op], 0)), want, "level {level}");
    }
}

// A dictionary with 12-bit Huffman codes: the optimal parser's literal cost
// exceeds its scale. Upstream asserted and release C shifted by the wrapped
// amount; since upstream S86 (`ZSTD_freqFromBitCost`) such a cost gives the
// minimum frequency 1. Since S154 the compressor still prices literals with
// the 12-bit table but does not reuse it for the frame's literals. Expected
// frame regenerated with upstream v1.6.0-sec (164 bytes; 166 at v1.6.0).
#[test]
fn optimal_parser_with_long_huffman_codes_in_dictionary() {
    let dict = include_bytes!("fixtures/r5_optassert.dict");
    let src = include_bytes!("fixtures/r5_optassert.src");
    assert_eq!(compress_with_dict(15, dict, src), include_bytes!("fixtures/r5_optassert.c.zst"));
}

// Upstream clamps the multi-threading parameters into their bounds
// (rsyncable with the overlapLog bounds) instead of rejecting them.
#[test]
#[cfg(feature = "mt")]
fn mt_parameters_clamp_like_upstream() {
    use ZSTD_cParameter::*;
    let b = ZSTD_cParam_getBounds(ZSTD_c_nbWorkers);
    assert_eq!((b.lowerBound, b.upperBound), (0, 256));
    for (param, value, want) in [
        (ZSTD_c_nbWorkers, -1, 0),
        (ZSTD_c_nbWorkers, 257, 256),
        (ZSTD_c_nbWorkers, i32::MAX, 256),
        (ZSTD_c_jobSize, i32::MAX, 1 << 30),
        (ZSTD_c_overlapLog, -1, 0),
        (ZSTD_c_overlapLog, 10, 9),
        (ZSTD_c_rsyncable, -1, 0),
        (ZSTD_c_rsyncable, 2, 2),
    ] {
        let mut c = ZSTD_createCCtx().unwrap();
        let rc = ZSTD_CCtx_setParameter(&mut c, param, value);
        assert!(!ZSTD_isError(rc), "{param:?} {value}");
        let mut got = 0;
        ZSTD_CCtx_getParameter(&c, param, &mut got);
        assert_eq!(got, want, "{param:?} {value}");
    }
}

fn acgt(n: usize) -> Vec<u8> {
    let mut x: u32 = 12345;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1103515245).wrapping_add(12345);
            b"ACGT"[((x >> 16) & 3) as usize]
        })
        .collect()
}

// With the post-block splitter on (btopt and above), sequence collection
// returned no sequences. Counts are upstream's for the same input.
#[test]
fn generate_sequences_with_block_splitter_matches_upstream() {
    let src = acgt(100_000);
    for (level, want) in [(9, 14305), (15, 255), (16, 258), (19, 209), (22, 209)] {
        let mut c = ZSTD_createCCtx().unwrap();
        ZSTD_CCtx_setParameter(&mut c, ZSTD_cParameter::ZSTD_c_compressionLevel, level);
        let mut seqs = vec![ZSTD_Sequence::default(); ZSTD_sequenceBound(src.len())];
        let n = ZSTD_generateSequences(&mut c, &mut seqs, &src);
        assert_eq!(n, want, "level {level}");
    }
}

// An empty ZSTD_compressContinue chunk dropped the copy of the earlier
// segment that later chunks still reference as extDict.
#[test]
fn compress_continue_with_empty_chunk_matches_upstream() {
    // The expected frame is upstream's for these bytes (the first 3648
    // bytes of `zstd/lib/compress/zstd_compress.c` at `48c0ed73`).
    let text = include_bytes!("fixtures/r5_empty_continue.src");
    let x = text[..2289].to_vec(); // a separate buffer
    let b = text[..3648].to_vec();
    let mut c = ZSTD_createCCtx().unwrap();
    assert_eq!(ZSTD_compressBegin(&mut c, 9), 0);
    let mut out = vec![0u8; 1 << 16];
    let mut op = 0;
    let r = ZSTD_compressContinue(&mut c, &mut out[op..], &x);
    assert!(!ZSTD_isError(r));
    op += r;
    for (s, e) in [(2289, 3495), (3495, 3594), (3594, 3594), (3594, 3648)] {
        let r = ZSTD_compressContinue(&mut c, &mut out[op..], &b[s..e]);
        assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
        op += r;
    }
    let r = ZSTD_compressEnd(&mut c, &mut out[op..], &b[..0]);
    assert!(!ZSTD_isError(r));
    op += r;
    assert_eq!(&out[..op], include_bytes!("fixtures/r5_empty_continue.c.zst"));
}

// A reused context kept the sequence limit of its earlier, larger frame,
// so external sequences beyond the current block's limit were accepted
// (upstream rejects them).
#[test]
fn reused_context_applies_the_current_sequence_limit() {
    let mut src = vec![b'a'; 1 + 900];
    src[0] = b'b';
    let mut seqs = vec![ZSTD_Sequence { offset: 1, litLength: 0, matchLength: 3, rep: 0 }; 300];
    seqs[0].litLength = 1;
    let mut out = vec![0u8; 1 << 16];
    let fresh = ZSTD_compressSequences(&mut ZSTD_createCCtx().unwrap(), &mut out, &seqs, &src);
    let mut c = ZSTD_createCCtx().unwrap();
    let big = vec![7u8; 200_000];
    let mut tmp = vec![0u8; ZSTD_compressBound(big.len())];
    assert!(!ZSTD_isError(ZSTD_compress2(&mut c, &mut tmp, &big)));
    let reused = ZSTD_compressSequences(&mut c, &mut out, &seqs, &src);
    assert!(ZSTD_isError(fresh), "fresh context accepted {fresh}");
    assert!(ZSTD_isError(reused), "reused context accepted {reused}");
}

// Block-level calls after ZSTD_compressBegin_usingCDict tripped upstream's
// debug asserts (debug-build panics here): input not contiguous in memory,
// and more input than the window.
#[test]
fn block_api_after_cdict_with_noncontiguous_and_long_input() {
    let text = synthetic_text(400_000);
    let dict = &text[..20_000];
    for level in [1, 3, 10] {
        let cdict = ZSTD_createCDict(dict, level).unwrap();
        // non-contiguous chunks
        let mut c = ZSTD_createCCtx().unwrap();
        assert_eq!(ZSTD_compressBegin_usingCDict(&mut c, &cdict), 0);
        let mut out = vec![0u8; 1 << 20];
        let a = text[30_000..40_000].to_vec();
        let b = text[50_000..60_000].to_vec();
        for chunk in [&a, &b, &a] {
            let r = ZSTD_compressContinue(&mut c, &mut out, chunk);
            assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
        }
        // blocks totalling more than the window
        let mut c = ZSTD_createCCtx().unwrap();
        assert_eq!(ZSTD_compressBegin_usingCDict(&mut c, &cdict), 0);
        let long = &text[20_000..];
        let bs = ZSTD_getBlockSize(&c);
        for block in long.chunks(bs).take(1 + (1 << 20) / bs) {
            let r = ZSTD_compressBlock(&mut c, &mut out, block);
            assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
        }
    }
}

// Sequence validation picks its dictionary size as upstream does (the
// CDict's content, else a raw prefix not yet consumed); a sequence reaching
// into a referenced prefix is accepted, with upstream's bytes.
#[test]
fn validated_sequences_with_a_raw_prefix_match_upstream() {
    use ZSTD_cParameter::*;
    let prefix: Vec<u8> = (0..100u8).collect();
    let seqs = [ZSTD_Sequence { offset: 100, litLength: 0, matchLength: 100, rep: 0 }];
    let mut c = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut c, ZSTD_c_validateSequences, 1);
    assert_eq!(ZSTD_CCtx_refPrefix(&mut c, &prefix), 0);
    let mut out = vec![0u8; 1024];
    let n = ZSTD_compressSequences(&mut c, &mut out, &seqs, &prefix);
    assert_eq!(
        &out[..n],
        &[40, 181, 47, 253, 32, 100, 61, 0, 0, 0, 1, 0, 225, 76, 3, 16]
    );
}

// Binary-tree search (btlazy2) over the streaming buffer's extDict: a
// candidate starting in the extDict whose common length already reaches
// the prefix was compared from the wrong position (same arithmetic as the
// opt-parser fix); output now equals upstream's.
#[test]
fn btlazy2_streaming_extdict_candidates_match_upstream() {
    use ZSTD_cParameter::*;
    let src = include_bytes!("fixtures/r5_dubt.src");
    let mut c = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut c, ZSTD_c_compressionLevel, 14);
    ZSTD_CCtx_setParameter(&mut c, ZSTD_c_windowLog, 12);
    let mut dst = vec![0u8; ZSTD_compressBound(src.len()) + 100];
    let (mut op, mut ip) = (0, 0);
    let rc = ZSTD_compressStream2(&mut c, &mut dst, &mut op, src, &mut ip, ZSTD_EndDirective::ZSTD_e_continue);
    assert!(!ZSTD_isError(rc));
    let rc = ZSTD_compressStream2(&mut c, &mut dst, &mut op, src, &mut ip, ZSTD_EndDirective::ZSTD_e_end);
    assert_eq!(rc, 0);
    assert_eq!(&dst[..op], include_bytes!("fixtures/r5_dubt.c.zst"));
}
