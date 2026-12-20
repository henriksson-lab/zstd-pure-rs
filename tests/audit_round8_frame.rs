//! Regressions for the eighth audit (frame, stream and API decoder).
//! Expected values are upstream's results for the same calls.
#![allow(non_snake_case)]
use zstd_pure_rs::prelude::*;

/// A trained dictionary, and a block compressed with it
/// (`ZSTD_compressBegin_usingDict` level 3 + `ZSTD_compressBlock`, 600
/// bytes of text) whose literals reuse the dictionary's Huffman table
/// (treeless, `set_repeat`).
const DICT: &[u8] = include_bytes!("fixtures/session_reset_treeless.dict");
const BLOCK: &[u8] = include_bytes!("fixtures/session_reset_treeless.block");

/// `ZSTD_DCtx_reset(session_only)` leaves upstream's literal state alone: a
/// block-level call after it still decodes treeless literals with the
/// dictionary's Huffman table (upstream: 600 bytes; Rust dropped the table
/// and failed with `dictionary_corrupted`).
#[test]
fn session_reset_keeps_dictionary_huffman_table() {
    assert_eq!(BLOCK[0] & 3, 3);
    let ddict = ZSTD_createDDict(DICT).unwrap();
    let mut dctx = ZSTD_createDCtx();
    let mut expected = vec![0u8; 1024];
    assert_eq!(ZSTD_decompressBegin_usingDDict(&mut dctx, &ddict), 0);
    let n = ZSTD_decompressBlock(&mut dctx, &mut expected, BLOCK);
    assert_eq!(n, 600);

    assert_eq!(ZSTD_decompressBegin_usingDDict(&mut dctx, &ddict), 0);
    drop(ddict);
    assert_eq!(ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_session_only), 0);
    let mut out = vec![0u8; 1024];
    assert_eq!(ZSTD_decompressBlock(&mut dctx, &mut out, BLOCK), n);
    assert_eq!(out[..n], expected[..n]);
}
