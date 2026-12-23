//! Audit round 9: compressor orchestration and entropy encoders.

use zstd_pure_rs::prelude::*;

/// `ZSTD_compressSequences` without block delimiters, a sequence running one
/// byte past the end of `src`, and blocks smaller than that sequence's match.
/// The third block splits the match (moving its end back to keep `minMatch`),
/// leaving `minMatch - 1` bytes. In the next block the remaining part of the
/// match is shorter than `minMatch`, so the copier moves the end of the block
/// back to the sequence's literals: `bytesAdjustment` exceeds the block size.
/// Upstream subtracts it from its end pointer, which wraps, and copies
/// ~4 GiB of "last literals" (heap overflow under ASan). The port clamped the
/// subtraction to 0 and returned an empty block, so the caller wrote empty
/// raw blocks (after one flagged last) until `dst` was full and then failed
/// with `dstSize_tooSmall`. It is an invalid sequence set.
#[test]
fn no_delimiter_adjustment_past_block_start_is_invalid() {
    let src: Vec<u8> = (0..65542usize).map(|i| b"abcab"[i % 5]).collect();
    let seqs = [ZSTD_Sequence { offset: 2, litLength: 5, matchLength: 65538, rep: 0 }];
    let mut cctx = ZSTD_createCCtx().unwrap();
    use ZSTD_cParameter::*;
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_blockDelimiters, 0)));
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_minMatch, 3)));
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_maxBlockSize, 32768)));
    let mut dst = vec![0u8; ZSTD_compressBound(src.len())];
    let r = ZSTD_compressSequences(&mut cctx, &mut dst, &seqs, &src);
    assert!(ZSTD_isError(r));
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::ExternalSequencesInvalid);
}
