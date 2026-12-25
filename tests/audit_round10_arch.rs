//! Tenth audit: portability (big-endian, 32-bit, other targets).
//!
//! The reference frames in `tests/fixtures/arch/` are upstream's output on
//! x86_64 (`tests/fixtures/arch/gen.c` against the vendored `zstd/lib`).
//! Output must be bitwise identical on every target, so these tests are
//! meant to run under Miri on the cross targets as well:
//! `cargo +nightly miri test --target s390x-unknown-linux-gnu --test audit_round10_arch`
//! `cargo +nightly miri test --target i686-unknown-linux-gnu --test audit_round10_arch`
#![allow(non_snake_case)]
use zstd_pure_rs::prelude::*;

/// Same generator as `gen.c`.
fn gen(n: usize, seed: u32) -> Vec<u8> {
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
            for &b in words[((x >> 16) % 6) as usize] {
                if v.len() < n {
                    v.push(b);
                }
            }
        }
    }
    v
}

macro_rules! fx {
    ($name:literal) => {
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/arch/",
            $name
        ))
    };
}

const DICT: &[u8] = fx!("dict.bin");

fn compress(params: &[(ZSTD_cParameter, i32)], dict: Option<&[u8]>, src: &[u8]) -> Vec<u8> {
    let mut cctx = ZSTD_createCCtx().unwrap();
    for &(p, v) in params {
        let r = ZSTD_CCtx_setParameter(&mut cctx, p, v);
        assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
    }
    if let Some(d) = dict {
        assert_eq!(ZSTD_CCtx_loadDictionary(&mut cctx, d), 0);
    }
    let mut dst = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut cctx, &mut dst, src);
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
    dst.truncate(n);
    dst
}

fn decompress(frame: &[u8], dict: Option<&[u8]>, expected: &[u8]) {
    let mut dctx = ZSTD_createDCtx();
    let mut out = vec![0u8; expected.len()];
    let n = match dict {
        Some(d) => ZSTD_decompress_usingDict(&mut dctx, &mut out, frame, d),
        None => ZSTD_decompressDCtx(&mut dctx, &mut out, frame),
    };
    assert_eq!(n, expected.len(), "{}", ZSTD_getErrorName(n));
    assert!(out == expected);
}

fn check(name: &str, c_frame: &[u8], params: &[(ZSTD_cParameter, i32)], dict: Option<&[u8]>) {
    let src = gen(6000, 7);
    decompress(c_frame, dict, &src);
    let ours = compress(params, dict, &src);
    assert!(
        ours == c_frame,
        "{name}: {} bytes, upstream {} bytes",
        ours.len(),
        c_frame.len()
    );
}

use ZSTD_cParameter::{ZSTD_c_checksumFlag, ZSTD_c_compressionLevel, ZSTD_c_targetCBlockSize};

macro_rules! level_tests {
    ($($(#[$m:meta])* $fn:ident, $fn_dict:ident, $lvl:literal, $file:literal, $file_dict:literal;)*) => {$(
        #[test] $(#[$m])*
        fn $fn() {
            check($file, fx!($file), &[(ZSTD_c_compressionLevel, $lvl), (ZSTD_c_checksumFlag, 1)], None);
        }
        #[test] $(#[$m])*
        fn $fn_dict() {
            check($file_dict, fx!($file_dict), &[(ZSTD_c_compressionLevel, $lvl)], Some(DICT));
        }
    )*};
}

level_tests! {
    level_m5, level_m5_dict, -5, "l-5.zst", "l-5_dict.zst";
    level_1, level_1_dict, 1, "l1.zst", "l1_dict.zst";
    level_2, level_2_dict, 2, "l2.zst", "l2_dict.zst";
    level_3, level_3_dict, 3, "l3.zst", "l3_dict.zst";
    level_5, level_5_dict, 5, "l5.zst", "l5_dict.zst";
    level_6, level_6_dict, 6, "l6.zst", "l6_dict.zst";
    level_8, level_8_dict, 8, "l8.zst", "l8_dict.zst";
    level_13, level_13_dict, 13, "l13.zst", "l13_dict.zst";
    level_16, level_16_dict, 16, "l16.zst", "l16_dict.zst";
    level_19, level_19_dict, 19, "l19.zst", "l19_dict.zst";
    // The two-pass btultra2 search takes most of an hour under Miri.
    #[cfg_attr(miri, ignore = "slow under Miri")]
    level_22, level_22_dict, 22, "l22.zst", "l22_dict.zst";
}

#[test]
fn row_matcher_on_off() {
    for (lvl, row, frame) in [
        (5, 1, &fx!("l5_row1.zst")[..]),
        (5, 2, &fx!("l5_row2.zst")[..]),
        (6, 1, &fx!("l6_row1.zst")[..]),
        (6, 2, &fx!("l6_row2.zst")[..]),
    ] {
        check(
            "row",
            frame,
            &[
                (ZSTD_c_compressionLevel, lvl),
                (ZSTD_c_useRowMatchFinder, row),
            ],
            None,
        );
    }
}

#[test]
fn superblock() {
    check(
        "superblock",
        fx!("l3_superblock.zst"),
        &[
            (ZSTD_c_compressionLevel, 3),
            (ZSTD_c_targetCBlockSize, 1340),
        ],
        None,
    );
}

fn training_samples() -> (Vec<u8>, Vec<usize>) {
    (gen(4000, 11), vec![200; 20])
}

fn zparams() -> ZDICT_params_t {
    ZDICT_params_t {
        compressionLevel: 3,
        ..Default::default()
    }
}

#[test]
fn train_fastcover() {
    let (samples, sizes) = training_samples();
    let p = ZDICT_fastCover_params_t {
        k: 64,
        d: 8,
        f: 12,
        accel: 1,
        zParams: zparams(),
        ..Default::default()
    };
    let mut dict = vec![0u8; 1024];
    let n = ZDICT_trainFromBuffer_fastCover(&mut dict, 1024, &samples, &sizes, 20, p);
    assert!(ZDICT_isError(n) == 0, "{}", ZDICT_getErrorName(n));
    assert!(dict[..n] == fx!("dict_fastcover.bin")[..]);
}

#[test]
fn train_cover() {
    let (samples, sizes) = training_samples();
    let p = ZDICT_cover_params_t {
        k: 64,
        d: 8,
        zParams: zparams(),
        ..Default::default()
    };
    let mut dict = vec![0u8; 1024];
    let n = ZDICT_trainFromBuffer_cover(&mut dict, 1024, &samples, &sizes, 20, p);
    assert!(ZDICT_isError(n) == 0, "{}", ZDICT_getErrorName(n));
    assert!(dict[..n] == fx!("dict_cover.bin")[..]);
}

#[test]
fn train_legacy() {
    let (samples, sizes) = training_samples();
    let p = ZDICT_legacy_params_t {
        zParams: zparams(),
        ..Default::default()
    };
    let mut dict = vec![0u8; 1024];
    let n = ZDICT_trainFromBuffer_legacy(&mut dict, 1024, &samples, &sizes, 20, p);
    assert!(ZDICT_isError(n) == 0, "{}", ZDICT_getErrorName(n));
    assert!(dict[..n] == fx!("dict_legacy.bin")[..]);
}

/// A formatted dictionary (entropy tables, repeat offsets, dictionary ID).
#[test]
fn trained_dictionary_levels() {
    let d = &fx!("dict_fastcover.bin")[..];
    check(
        "l3_fastcover",
        fx!("l3_fastcover.zst"),
        &[(ZSTD_c_compressionLevel, 3)],
        Some(d),
    );
    check(
        "l19_fastcover",
        fx!("l19_fastcover.zst"),
        &[(ZSTD_c_compressionLevel, 19)],
        Some(d),
    );
    // A fresh DDict is cold, so the first block takes the prefetching
    // sequence decoder.
    let ddict = ZSTD_createDDict(d).unwrap();
    let src = gen(6000, 7);
    let mut out = vec![0u8; src.len()];
    let mut dctx = ZSTD_createDCtx();
    let n = ZSTD_decompress_usingDDict(&mut dctx, &mut out, fx!("l19_fastcover.zst"), &ddict);
    assert_eq!(n, src.len(), "{}", ZSTD_getErrorName(n));
    assert!(out == src);
}

#[test]
fn long_distance_matching() {
    check(
        "l3_ldm",
        fx!("l3_ldm.zst"),
        &[
            (ZSTD_c_compressionLevel, 3),
            (ZSTD_cParameter::ZSTD_c_enableLongDistanceMatching, 1),
        ],
        None,
    );
}

/// Streaming in 1000-byte input chunks and 512-byte output steps (no
/// pledged size), then streaming decompression in 700-byte steps.
fn stream(level: i32, c_frame: &[u8]) {
    let src = gen(6000, 7);
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_compressionLevel, level);
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_checksumFlag, 1);
    let mut dst = vec![0u8; 16384];
    let mut total = 0;
    for off in (0..6000).step_by(1000) {
        let input = &src[off..off + 1000];
        let mut ipos = 0;
        let end = off + 1000 == 6000;
        let e = if end {
            ZSTD_EndDirective::ZSTD_e_end
        } else {
            ZSTD_EndDirective::ZSTD_e_continue
        };
        loop {
            let mut opos = 0;
            let r = ZSTD_compressStream2(
                &mut cctx,
                &mut dst[total..total + 512],
                &mut opos,
                input,
                &mut ipos,
                e,
            );
            assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
            total += opos;
            if if end { r == 0 } else { ipos == input.len() } {
                break;
            }
        }
    }
    assert!(
        dst[..total] == c_frame[..],
        "level {level}: {total} bytes, upstream {}",
        c_frame.len()
    );

    let mut dctx = ZSTD_createDCtx();
    let mut out = vec![0u8; src.len()];
    let (mut ipos, mut opos) = (0, 0);
    loop {
        let iend = (ipos + 700).min(c_frame.len());
        let oend = (opos + 700).min(out.len());
        let mut ip = 0;
        let mut op = 0;
        let r = ZSTD_decompressStream(
            &mut dctx,
            &mut out[opos..oend],
            &mut op,
            &c_frame[ipos..iend],
            &mut ip,
        );
        assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
        ipos += ip;
        opos += op;
        if r == 0 {
            break;
        }
        assert!(
            ip > 0 || op > 0,
            "decoder stalled at input {ipos}, output {opos}"
        );
    }
    assert_eq!(ipos, c_frame.len());
    assert_eq!(opos, src.len());
    assert!(out == src);
}

#[test]
fn streaming_level_3() {
    stream(3, fx!("l3_stream.zst"));
}

#[test]
fn streaming_level_19() {
    stream(19, fx!("l19_stream.zst"));
}
