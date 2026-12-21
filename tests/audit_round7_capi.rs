//! Round 7: stateful compression API sequences (found with
//! `tools/parity capiseq`). Expected values are upstream's results for the
//! same calls.
use zstd_pure_rs::common::error::ERROR;
use zstd_pure_rs::prelude::*;

fn err(e: ErrorCode) -> usize {
    ERROR(e)
}

#[test]
fn sequence_producer_failure_uses_upstream_error_code() {
    fn fail(_: usize, _: &mut [ZSTD_Sequence], _: &[u8], _: &[u8], _: i32, _: usize) -> usize {
        ZSTD_SEQUENCE_PRODUCER_ERROR
    }

    let src = [b'x'; 1024];
    let mut dst = vec![0; ZSTD_compressBound(src.len())];
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_registerSequenceProducer(&mut cctx, 0, Some(fail));
    assert_eq!(ZSTD_compress2(&mut cctx, &mut dst, &src), err(ErrorCode::SequenceProducerFailed));
}

#[test]
fn stable_input_can_flush_and_end_after_consuming_full_blocks() {
    let block_size = ZSTD_CStreamInSize();
    let src = vec![b'x'; 2 * block_size];
    let mut dst = vec![0; ZSTD_compressBound(src.len())];
    let mut cctx = ZSTD_createCCtx().unwrap();
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_stableInBuffer, 1)));
    let (mut ip, mut op) = (0, 0);
    for size in [block_size, src.len()] {
        assert_eq!(ZSTD_compressStream2(
            &mut cctx, &mut dst, &mut op, &src[..size], &mut ip, ZSTD_EndDirective::ZSTD_e_continue,
        ), 0);
        assert_eq!(ip, size);
        assert_eq!(ZSTD_flushStream(&mut cctx, &mut dst, &mut op), 0);
    }
    assert_eq!(ZSTD_endStream(&mut cctx, &mut dst, &mut op), 0);
    let mut decoded = vec![0; src.len()];
    assert_eq!(ZSTD_decompress(&mut decoded, &dst[..op]), src.len());
    assert_eq!(decoded, src);
}

/// `ZSTD_compressSequencesAndLiterals` with sequences that do not cover
/// `decompressedSize`: upstream lets `remaining` wrap and reports the
/// mismatch only after the blocks are written, so a block error (dst too
/// small, uncompressible block) comes first. Since upstream S26, a block
/// larger than the block size the pledged size allows (here 22 bytes) is
/// rejected before it is compressed.
#[test]
fn sequences_and_literals_oversized_block_reports_block_error_first() {
    let lits = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJ";
    let seqs = [
        ZSTD_Sequence { offset: 4, litLength: 20, matchLength: 4, rep: 0 },
        ZSTD_Sequence { offset: 0, litLength: 0, matchLength: 0, rep: 0 },
    ];
    // (dstCapacity, decompressedSize, upstream result)
    let cases = [
        (18, 22, err(ErrorCode::ExternalSequencesInvalid)),
        (18, 26, err(ErrorCode::DstSizeTooSmall)),
        (42, 22, err(ErrorCode::ExternalSequencesInvalid)),
        (50, 22, err(ErrorCode::ExternalSequencesInvalid)),
        (42, 24, err(ErrorCode::DstSizeTooSmall)),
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
    // Upstream uses size_t subtraction from the previous frame's block size.
    assert_eq!((r, ip, op), (100usize.wrapping_sub(2000), 2000, 0));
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
