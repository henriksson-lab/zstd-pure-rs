//! Round 7: stateful compression API sequences (found with
//! `tools/parity capiseq`). Expected values are upstream's results for the
//! same calls.
use zstd_pure_rs::common::error::ERROR;
use zstd_pure_rs::prelude::*;

fn err(e: ErrorCode) -> usize {
    ERROR(e)
}

/// `ZSTD_compressSequencesAndLiterals` with sequences covering more than
/// `decompressedSize`: upstream lets `remaining` wrap and reports the
/// mismatch only after the blocks are written, so a block error (dst too
/// small, uncompressible block) comes first.
#[test]
fn sequences_and_literals_oversized_block_reports_block_error_first() {
    let lits = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJ";
    let seqs = [
        ZSTD_Sequence { offset: 4, litLength: 20, matchLength: 4, rep: 0 },
        ZSTD_Sequence { offset: 0, litLength: 0, matchLength: 0, rep: 0 },
    ];
    // (dstCapacity, decompressedSize, upstream result)
    let cases = [
        (18, 22, err(ErrorCode::DstSizeTooSmall)),
        (18, 26, err(ErrorCode::DstSizeTooSmall)),
        (42, 22, err(ErrorCode::DstSizeTooSmall)),
        (50, 22, err(ErrorCode::CannotProduceUncompressedBlock)),
        (58, 24, err(ErrorCode::CannotProduceUncompressedBlock)),
        (58, 26, err(ErrorCode::ExternalSequencesInvalid)),
    ];
    for (cap, dsize, want) in cases {
        let mut cctx = ZSTD_createCCtx().unwrap();
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_blockDelimiters, 1);
        let mut dst = vec![0u8; cap];
        let r = ZSTD_compressSequencesAndLiterals(&mut cctx, &mut dst, &seqs, &lits[..20], 36, dsize);
        assert_eq!(r, want, "cap {cap} decompressedSize {dsize}: got {}", ERR_getErrorName(r));
    }
}

/// `ZSTD_compressStream` returns `blockSizeMax - stableIn_notConsumed` in
/// stable-input mode; with input pending beyond the previous frame's block
/// size, upstream's hint wraps (it was clamped to 0 here).
#[test]
fn compress_stream_stable_input_hint_wraps_like_upstream() {
    use ZSTD_cParameter::*;
    let src: Vec<u8> = (0..4000u32).map(|i| (i * 7) as u8).collect();
    let mut dst = vec![0u8; 10000];
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_stableInBuffer, 1);
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_maxBlockSize, 1024);
    let (mut ip, mut op) = (0, 0);
    let r = ZSTD_compressStream2(&mut cctx, &mut dst, &mut op, &src[..100], &mut ip, ZSTD_EndDirective::ZSTD_e_end);
    assert_eq!((r, op), (0, 109));
    let (mut ip, mut op) = (0, 0);
    let r = ZSTD_compressStream(&mut cctx, &mut dst, &mut op, &src[..2000], &mut ip);
    // Upstream: 18446744073709549716 (the previous frame's block size, 100, minus 2000).
    assert_eq!((r, ip, op), (18446744073709549716, 2000, 0));
    let r = ZSTD_compressStream2(&mut cctx, &mut dst, &mut op, &src[..2000], &mut ip, ZSTD_EndDirective::ZSTD_e_end);
    assert_eq!((r, ip, op), (0, 2000, 287));
}

/// Stable input reported consumed by `ZSTD_e_continue`, then a flush that
/// fails: upstream has already rewound the caller's `pos` to the input not
/// compressed yet when the error is returned.
#[test]
fn stable_input_failed_flush_rewinds_input_pos() {
    use ZSTD_cParameter::*;
    let src: Vec<u8> = (0..4000u32).map(|i| (i * 7) as u8).collect();
    let mut dst = vec![0u8; 10000];
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_stableInBuffer, 1);
    ZSTD_CCtx_setPledgedSrcSize(&mut cctx, 100);
    let (mut ip, mut op) = (0, 0);
    let r = ZSTD_compressStream2(&mut cctx, &mut dst, &mut op, &src[..611], &mut ip, ZSTD_EndDirective::ZSTD_e_continue);
    assert_eq!((r, ip, op), (6, 611, 0));
    let r = ZSTD_compressStream2(&mut cctx, &mut dst, &mut op, &src[..611], &mut ip, ZSTD_EndDirective::ZSTD_e_flush);
    assert_eq!((r, ip, op), (ERROR(ErrorCode::SrcSizeWrong), 0, 0));
}
