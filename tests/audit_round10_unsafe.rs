//! Unsafe-audit round 10 (`docs/UNSAFE_AUDIT_decompress.md`): public-API
//! paths through the decoder's unsafe code that earlier Miri suites did not
//! reach, sized for Miri:
//! `cargo +nightly miri test --test audit_round10_unsafe`, and with
//! `RUSTFLAGS="-C target-feature=+bmi1,+bmi2,+lzcnt"` for the BMI2 bodies.
//! The defects the audit fixed are in crate-internal functions; their
//! regression tests are unit tests (`audit_round10_unsafe` in
//! `zstd_decompress_block.rs`, `r10_*` in `bitstream.rs`).
use zstd_pure_rs::prelude::*;

fn data(n: usize, seed: u32) -> Vec<u8> {
    let words: [&[u8]; 6] = [
        b"lorem ", b"ipsum ", b"dolor ", b"sit ", b"amet, ", b"zstd ",
    ];
    let mut v = Vec::with_capacity(n);
    let mut x = seed;
    while v.len() < n {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        if x >> 28 == 0 {
            v.push((x >> 16) as u8);
        } else {
            v.extend_from_slice(words[((x >> 16) % 6) as usize]);
        }
    }
    v.truncate(n);
    v
}

/// A DDict makes the first block "cold", which selects the prefetch
/// (`Long`) sequence decoder. A roomy `dst` stages the literals inside it
/// (`ZSTD_decompressSequencesLong_body_rawLit_impl` with a pointer into
/// `dst`), an exact one in the context (`_body_impl`).
#[test]
fn r10_ddict_prefetch_decoder_both_literal_locations() {
    let dict = data(2500, 21);
    let src = data(3000, 21);
    let cdict = ZSTD_createCDict(&dict, 3).unwrap();
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut comp = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress_usingCDict(&mut cctx, &mut comp, &src, &cdict);
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
    let ddict = ZSTD_createDDict(&dict).unwrap();
    for cap in [src.len(), src.len() + 300_000] {
        let mut dctx = ZSTD_createDCtx();
        let mut out = vec![0u8; cap];
        let d = ZSTD_decompress_usingDDict(&mut dctx, &mut out, &comp[..n], &ddict);
        assert_eq!(d, src.len(), "cap {cap}: {}", ZSTD_getErrorName(d));
        assert_eq!(&out[..d], &src[..]);
    }
}

/// The block-level API with a raw-content dictionary: later blocks reach
/// back into earlier output (contiguous in `out`, as the API requires; a
/// reused buffer fails exactly like upstream) and into the dictionary as
/// ext-history.
#[test]
fn r10_decompress_continue_with_dictionary_history() {
    let dict = data(2000, 31);
    let src = data(2600, 31);
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, 3);
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_maxBlockSize, 1024);
    assert_eq!(ZSTD_CCtx_loadDictionary(&mut cctx, &dict), 0);
    let mut comp = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut cctx, &mut comp, &src);
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));

    let mut dctx = ZSTD_createDCtx();
    assert_eq!(ZSTD_decompressBegin_usingDict(&mut dctx, &dict), 0);
    let mut out = vec![0u8; src.len() + 64];
    let (mut ip, mut op) = (0usize, 0usize);
    loop {
        let need = ZSTD_nextSrcSizeToDecompress(&dctx);
        if need == 0 {
            break;
        }
        let r = ZSTD_decompressContinue(&mut dctx, &mut out[op..], &comp[ip..ip + need]);
        assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
        op += r;
        ip += need;
    }
    assert_eq!(ip, n);
    assert_eq!(&out[..op], &src[..]);
}

/// `ZSTD_decompressStream` with a dictionary and a small output buffer
/// decodes blocks into the context's history buffer (`from_raw_parts_mut`
/// over its spare capacity) while reading the dictionary copy and earlier
/// blocks from the same allocation as ext-history.
#[test]
fn r10_stream_decode_with_dictionary_into_history() {
    let dict = data(2000, 51);
    let src = data(2600, 51);
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, 3);
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_maxBlockSize, 1024);
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_contentSizeFlag, 0);
    assert_eq!(ZSTD_CCtx_loadDictionary(&mut cctx, &dict), 0);
    let mut comp = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut cctx, &mut comp, &src);
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));

    let mut dctx = ZSTD_createDCtx();
    assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, &dict), 0);
    let mut out = Vec::new();
    let mut buf = vec![0u8; 300];
    let (mut ip, mut isize) = (0usize, 0usize);
    loop {
        isize = (isize + 200).min(n);
        let mut op = 0usize;
        let r = ZSTD_decompressStream(&mut dctx, &mut buf, &mut op, &comp[..isize], &mut ip);
        assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
        out.extend_from_slice(&buf[..op]);
        if r == 0 && ip == n {
            break;
        }
    }
    assert_eq!(out, src);
}

/// Compressing into every too-small destination: the sequence encoder's
/// bit stream must not store past the buffer, even where its init fails
/// (fewer bytes left than one container).
#[test]
fn r10_compress_into_tiny_destinations() {
    let src = data(700, 41);
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut full = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compressCCtx(&mut cctx, &mut full, &src, 3);
    assert!(!ZSTD_isError(n));
    for cap in (0..n).step_by(7) {
        let mut dst = vec![0u8; cap];
        let r = ZSTD_compressCCtx(&mut cctx, &mut dst, &src, 3);
        assert!(ZSTD_isError(r), "cap {cap} gave {r}");
    }
}
