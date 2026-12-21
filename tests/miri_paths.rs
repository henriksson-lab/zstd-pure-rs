//! Small inputs through the unsafe-heavy paths, sized for Miri:
//! `cargo +nightly miri test --test miri_paths -- --test-threads=1`
//! (about 20 minutes). Natively it is a quick round-trip check.
//!
//! Under Miri, runtime CPU detection reports no BMI2, so the decoder's
//! BMI2-compiled bodies (the sequence decoders, including the no-extDict
//! fast executor, and the Huffman fast loops) only run when the features
//! are enabled at compile time:
//! `RUSTFLAGS="-C target-feature=+bmi1,+bmi2,+lzcnt" cargo +nightly miri test --test miri_paths`
use zstd_pure_rs::prelude::*;

fn data(n: usize, seed: u32) -> Vec<u8> {
    let words: [&[u8]; 6] = [b"lorem ", b"ipsum ", b"dolor ", b"sit ", b"amet, ", b"zstd "];
    let mut v = Vec::with_capacity(n);
    let mut x = seed;
    while v.len() < n {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        if x >> 28 == 0 {
            v.push((x >> 16) as u8); // some noise for literals
        } else {
            v.extend_from_slice(words[((x >> 16) % 6) as usize]);
        }
    }
    v.truncate(n);
    v
}

fn roundtrip(level: i32, src: &[u8]) {
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, level);
    let mut comp = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut cctx, &mut comp, src);
    assert!(!ZSTD_isError(n), "level {level}");
    comp.truncate(n);
    // Exact capacity (literals outside dst) and roomy capacity (literals
    // staged inside dst).
    for cap in [src.len(), src.len() + 300_000] {
        let mut out = vec![0u8; cap];
        let mut dctx = ZSTD_createDCtx();
        let d = ZSTD_decompressDCtx(&mut dctx, &mut out, &comp);
        assert_eq!(d, src.len(), "level {level} cap {cap}");
        assert_eq!(&out[..d], src);
    }
}

#[test]
fn miri_levels() {
    let src = data(6000, 7);
    for level in [-1, 1, 3, 6, 13, 16, 19] {
        roundtrip(level, &src);
    }
}

#[test]
fn miri_dictionary() {
    let dict = data(3000, 11);
    let src = data(4000, 11);
    for level in [3, 19] {
        let cdict = ZSTD_createCDict(&dict, level).unwrap();
        let mut cctx = ZSTD_createCCtx().unwrap();
        let mut comp = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress_usingCDict(&mut cctx, &mut comp, &src, &cdict);
        assert!(!ZSTD_isError(n));
        let ddict = ZSTD_createDDict(&dict).unwrap();
        let mut dctx = ZSTD_createDCtx();
        let mut out = vec![0u8; src.len()];
        let d = ZSTD_decompress_usingDDict(&mut dctx, &mut out, &comp[..n], &ddict);
        assert_eq!(d, src.len());
        assert_eq!(out, src);
    }
}

#[test]
fn miri_streaming_decode() {
    // `ZSTD_decompressStream` decodes blocks into the history buffer.
    let src = data(5000, 3);
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, 3);
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_contentSizeFlag, 0);
    let mut comp = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut cctx, &mut comp, &src);
    assert!(!ZSTD_isError(n));
    let mut dctx = ZSTD_createDCtx();
    let mut out = Vec::new();
    let mut buf = vec![0u8; 700];
    let (mut ip, mut isize) = (0usize, 0usize);
    loop {
        isize = (isize + 300).min(n);
        let mut op = 0usize;
        let r = ZSTD_decompressStream(&mut dctx, &mut buf, &mut op, &comp[..isize], &mut ip);
        assert!(!ZSTD_isError(r));
        out.extend_from_slice(&buf[..op]);
        if r == 0 && ip == n {
            break;
        }
    }
    assert_eq!(out, src);
}

fn roundtrip_with(cctx: &mut ZSTD_CCtx, src: &[u8]) {
    let mut comp = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compressCCtx(cctx, &mut comp, src, 1);
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
    let mut out = vec![0u8; src.len()];
    assert_eq!(ZSTD_decompress(&mut out, &comp[..n]), src.len());
    assert_eq!(out, src);
}

#[test]
fn miri_cloned_context_keeps_literal_slack() {
    // A clone used to drop the literal buffer's wildcopy slack.
    let mut cctx = ZSTD_createCCtx().unwrap();
    roundtrip_with(&mut cctx, &[b'a'; 1500]);
    let mut clone = Box::new((*cctx).clone());
    roundtrip_with(&mut clone, &data(1500, 5));
}

#[test]
fn miri_sequences_and_literals_then_compress() {
    // This entry point used to leave a zero-capacity literal buffer.
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_blockDelimiters, 1);
    let lits = vec![b'x'; 1500];
    let seqs = [ZSTD_Sequence { offset: 0, litLength: 1500, matchLength: 0, rep: 0 }];
    let mut dst = vec![0u8; 4096];
    let r = ZSTD_compressSequencesAndLiterals(&mut cctx, &mut dst, &seqs, &lits, lits.len() + 8, 1500);
    assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
    roundtrip_with(&mut cctx, &data(1500, 6));
}
