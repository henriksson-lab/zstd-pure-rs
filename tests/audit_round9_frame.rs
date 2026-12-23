//! Regressions for the ninth audit (frame, stream and API decoder).
//! Expected values are upstream's results for the same calls (small C
//! programs against the vendored `zstd/lib`).
#![allow(non_snake_case)]
use zstd_pure_rs::prelude::*;

/// A formatted dictionary (shared entropy tables, `fill` content) as in
/// upstream's `test_multipleDDicts` fixtures.
fn make_dict(id: u32, fill: u8) -> [u8; 44] {
    const HEADER: [u8; 28] = [
        0x37, 0xa4, 0x30, 0xec, 0, 0, 0, 0, // magic and dictionary ID
        128, 0x10, // Huffman table
        0x10, 0x3f, 0x10, 0x3f, 0x10, 0x3f, // FSE tables: symbols 0 and 1
        4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, // repeat offsets
    ];
    let mut d = [fill; 44];
    d[..28].copy_from_slice(&HEADER);
    d[4..8].copy_from_slice(&id.to_le_bytes());
    d
}

/// One compressed block copying eight dictionary bytes (no literals, one
/// match of length 8 at repeat offset 4), with a known content size.
fn make_frame(id: u32) -> Vec<u8> {
    const BLOCK: [u8; 10] = [0x3d, 0, 0, 0, 1, 0x54, 0, 0, 5, 1];
    let mut v = ZSTD_MAGICNUMBER.to_le_bytes().to_vec();
    v.push(3 | 32);
    v.extend_from_slice(&id.to_le_bytes());
    v.push(8);
    v.extend_from_slice(&BLOCK);
    v
}

fn stream_once(dctx: &mut ZSTD_DCtx, src: &[u8], out: &mut [u8]) -> (usize, usize) {
    let (mut ip, mut op) = (0, 0);
    let r = ZSTD_decompressStream(dctx, out, &mut op, src, &mut ip);
    (r, op)
}

/// `ZSTD_initDStream_usingDDict` is `reset(session_only)` + `refDDict`
/// upstream: with `ZSTD_d_refMultipleDDicts` it adds the DDict to the set
/// and keeps the DDicts registered before. Rust went through
/// `ZSTD_initDStream`, whose `refDDict(NULL)` freed the set, so a frame
/// for the first DDict failed with `dictionary_wrong` (upstream: 8 bytes).
#[test]
fn initDStream_usingDDict_keeps_multiple_ddict_set() {
    let dd1 = ZSTD_createDDict(&make_dict(1000, b'A')).unwrap();
    let dd2 = ZSTD_createDDict(&make_dict(2000, b'B')).unwrap();
    let frame = make_frame(1000);
    let mut dctx = ZSTD_createDCtx();
    assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_refMultipleDDicts, 1), 0);
    assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &dd1), 0);
    assert_eq!(ZSTD_initDStream_usingDDict(&mut dctx, &dd2), 5);
    let mut out = [0u8; 64];
    let (r, op) = stream_once(&mut dctx, &frame, &mut out);
    assert_eq!(r, 0, "{}", ZSTD_getErrorName(r));
    assert_eq!(&out[..op], b"AAAAAAAA");
    assert_eq!(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), 8);

    // `ZSTD_initDStream_usingDict` (`reset` + `loadDictionary`) replaces
    // the set by a local dictionary; the mode stays on.
    assert_eq!(ZSTD_initDStream_usingDict(&mut dctx, &make_dict(2000, b'B')), 5);
    let (r, _) = stream_once(&mut dctx, &frame, &mut out);
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::DictionaryWrong);
    assert_eq!(ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_session_only), 0);
    let (r, op) = stream_once(&mut dctx, &make_frame(2000), &mut out);
    assert_eq!(r, 0, "{}", ZSTD_getErrorName(r));
    assert_eq!(&out[..op], b"BBBBBBBB");
}
