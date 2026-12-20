//! Regressions for the eighth audit (block and entropy decoders). Expected
//! values are upstream's results for the same calls, checked with small C
//! programs against `zstd/lib`.
#![allow(non_snake_case)]
use zstd_pure_rs::prelude::*;

/// 20 sequences (4 literals + a 60-byte match at offset 1) over 1280 bytes
/// of `a`, RLE literals, made by `ZSTD_compressSequences`; then the window
/// descriptor is patched to 1 KB (`blockSizeMax` 1024) and `nbSeq` to 19.
/// The 17th sequence ends past `blockSizeMax + WILDCOPY_OVERLENGTH`, and the
/// bitstream does not end after 19 sequences.
const SHORT_NBSEQ_FRAME: [u8; 25] = [
    0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x00, 0x85, 0x00, 0x00, 0x05, 0x05, 0x61, 0x13, 0x54, 0x04,
    0x00, 0x27, 0x49, 0x92, 0x24, 0x49, 0x92, 0x24, 0x49, 0x12,
];

/// A cold DDict selects upstream's prefetching sequence decoder, which
/// checks the end of the bitstream before running the last 8 queued
/// sequences: `corruption_detected`. The regular decoder runs every
/// sequence first and fails on the overlong one: `dstSize_tooSmall`. Both
/// with the literals staged in `dst` (one-shot, large `dst`).
#[test]
fn prefetch_decoder_with_literals_in_dst_checks_bitstream_end_first() {
    let mut dst = vec![0u8; 1 << 20];

    let ddict = ZSTD_createDDict(b"some raw content dictionary bytes").unwrap();
    let mut dctx = ZSTD_createDCtx();
    let r = ZSTD_decompress_usingDDict(&mut dctx, &mut dst, &SHORT_NBSEQ_FRAME, &ddict);
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::CorruptionDetected);

    let r = ZSTD_decompressDCtx(&mut dctx, &mut dst, &SHORT_NBSEQ_FRAME);
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::DstSizeTooSmall);
}
