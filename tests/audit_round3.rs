//! Regressions for the third audit: public functions must return an error,
//! not panic or hang, on input they cannot handle.
#![allow(non_snake_case)]
use zstd_pure_rs::prelude::*;

fn text(n: usize) -> Vec<u8> {
    let words = b"lorem ipsum dolor sit amet consectetur adipiscing elit sed do ";
    (0..n).map(|i| words[(i * 7 + i / 13) % words.len()]).collect()
}

fn seq(offset: u32, litLength: u32, matchLength: u32) -> ZSTD_Sequence {
    ZSTD_Sequence { offset, litLength, matchLength, rep: 0 }
}

// ---------------------------------------------------------------- sequences

#[test]
fn compress_sequences_rejects_offsets_that_overflow_offbase() {
    use ZSTD_cParameter::*;
    let src = text(5000);
    for delimiters in [0, 1] {
        for repcodes in [0, 1] {
            let seqs = [seq(u32::MAX - 2, 10, 100), seq(0, 4890, 0)];
            let mut cctx = ZSTD_createCCtx().unwrap();
            ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_blockDelimiters, delimiters);
            ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_repcodeResolution, repcodes);
            let mut dst = vec![0u8; ZSTD_compressBound(src.len())];
            let rc = ZSTD_compressSequences(&mut cctx, &mut dst, &seqs, &src);
            assert!(ZSTD_isError(rc), "delimiters {delimiters} repcodes {repcodes}");

            let mut cctx = ZSTD_createCCtx().unwrap();
            ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_blockDelimiters, 1);
            ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_repcodeResolution, repcodes);
            let lits = &src[..4900];
            let rc = ZSTD_compressSequencesAndLiterals(
                &mut cctx, &mut dst, &seqs, lits, lits.len(), 5000,
            );
            assert!(ZSTD_isError(rc));
        }
    }
}

#[test]
fn compress_sequences_rejects_zero_match_with_offset() {
    use ZSTD_cParameter::*;
    let src = text(200);
    let seqs = [seq(5, 10, 0), seq(5, 10, 20), seq(0, 160, 0)];
    let mut dst = vec![0u8; 1024];
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_blockDelimiters, 1);
    assert!(ZSTD_isError(ZSTD_compressSequences(&mut cctx, &mut dst, &seqs, &src)));
    for repcodes in [0, 1] {
        let mut cctx = ZSTD_createCCtx().unwrap();
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_blockDelimiters, 1);
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_repcodeResolution, repcodes);
        let rc = ZSTD_compressSequencesAndLiterals(&mut cctx, &mut dst, &seqs, &src[..180], 180, 200);
        assert!(ZSTD_isError(rc));
    }
}

#[test]
fn compress_sequences_and_literals_rejects_two_long_lengths() {
    use ZSTD_cParameter::*;
    let lits = text(140_000);
    let seqs = [seq(1, 70_000, 4), seq(1, 70_000, 4), seq(0, 0, 0)];
    for repcodes in [0, 1] {
        let mut cctx = ZSTD_createCCtx().unwrap();
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_blockDelimiters, 1);
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_repcodeResolution, repcodes);
        let mut dst = vec![0u8; 1 << 18];
        let rc = ZSTD_compressSequencesAndLiterals(
            &mut cctx, &mut dst, &seqs, &lits, lits.len(), 140_008,
        );
        assert!(ZSTD_isError(rc));
    }
}

#[test]
fn sequence_helpers_do_not_overflow() {
    use ZSTD_cParameter::*;
    let lits = text(10);
    let seqs = [seq(0, 10, 0)];
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_blockDelimiters, 1);
    let mut dst = vec![0u8; 256];
    let _ = ZSTD_compressSequencesAndLiterals(&mut cctx, &mut dst, &seqs, &lits, 10, usize::MAX);

    let mut merged = [seq(0, u32::MAX, 0), seq(4, 10, 5), seq(0, 0, 0)];
    let _ = ZSTD_mergeBlockDelimiters(&mut merged);
}

// ------------------------------------------------------- parameters, sizes

#[test]
fn estimates_handle_extreme_arguments() {
    let bad = ZSTD_compressionParameters {
        windowLog: 40,
        chainLog: 10,
        hashLog: 10,
        searchLog: 1,
        minMatch: 4,
        targetLength: 0,
        strategy: 10,
    };
    assert!(ZSTD_isError(ZSTD_estimateCCtxSize_usingCParams(bad)));
    assert!(ZSTD_isError(ZSTD_estimateCStreamSize_usingCParams(bad)));
    let _ = ZSTD_estimateCDictSize(usize::MAX, 3);
    // Terminates: levels above the maximum share its parameters.
    assert_eq!(ZSTD_estimateCCtxSize(i32::MAX), ZSTD_estimateCCtxSize(ZSTD_maxCLevel()));
    assert_eq!(ZSTD_estimateCStreamSize(i32::MAX), ZSTD_estimateCStreamSize(ZSTD_maxCLevel()));

    let fp = ZSTD_FrameParameters { contentSizeFlag: 1, checksumFlag: 0, noDictIDFlag: 0 };
    let mut cctx = ZSTD_createCCtx().unwrap();
    let rc = ZSTD_compressBegin_advanced(
        &mut cctx,
        &[],
        ZSTD_parameters { cParams: bad, fParams: fp },
        0,
    );
    assert!(ZSTD_isError(rc));

    assert!(ZSTD_isError(ZSTD_decodingBufferSize_min(u64::MAX, u64::MAX)));
    assert!(ZSTD_isError(ZSTD_decodingBufferSize_min(u64::MAX - 1000, u64::MAX)));
    assert!(ZSTD_isError(ZSTD_estimateDStreamSize(usize::MAX)));
}

/// `windowLog` 31 with a dictionary: the double-fast dictMatchState
/// bound used `u32::MAX` instead of upstream's `1 << 31`.
#[test]
fn double_fast_window_log_31_with_dictionary() {
    use ZSTD_cParameter::*;
    let dict = text(2862);
    let src = text(20_000);
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_compressionLevel, 3);
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_windowLog, 31);
    assert!(!ZSTD_isError(ZSTD_CCtx_loadDictionary(&mut cctx, &dict)));
    let mut out = vec![0u8; ZSTD_compressBound(src.len()) + 64];
    let (mut ip, mut op) = (0, 0);
    loop {
        let rc = ZSTD_compressStream2(
            &mut cctx, &mut out, &mut op, &src, &mut ip, ZSTD_EndDirective::ZSTD_e_end,
        );
        assert!(!ZSTD_isError(rc), "{}", ZSTD_getErrorName(rc));
        if rc == 0 {
            break;
        }
    }
    let mut dctx = ZSTD_createDCtx();
    ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_windowLogMax, 31);
    let mut back = vec![0u8; src.len()];
    let d = ZSTD_decompress_usingDict(&mut dctx, &mut back, &out[..op], &dict);
    assert_eq!(d, src.len(), "{}", ZSTD_getErrorName(d));
    assert_eq!(back, src);
}

/// MT jobs after the first start with invalidated repcodes (rep[0] == 0);
/// the optimal parser's `rep[0] - 1` must wrap as upstream's does.
#[cfg(feature = "mt")]
#[test]
fn mt_optimal_parser_with_invalidated_repcodes() {
    use ZSTD_cParameter::*;
    let src = text(2 << 20);
    for level in [16, 18] {
        let mut cctx = ZSTD_createCCtx().unwrap();
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_nbWorkers, 2);
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_jobSize, 1);
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_compressionLevel, level);
        let mut out = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress2(&mut cctx, &mut out, &src);
        assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
        let mut back = vec![0u8; src.len()];
        assert_eq!(ZSTD_decompress(&mut back, &out[..n]), src.len());
        assert_eq!(back, src);
    }
}

// ------------------------------------------------------------------ decoder

/// Feeds `frame` through the bufferless API until a call fails; returns
/// the context in that state.
fn bufferless_until_error(frame: &[u8]) -> Box<ZSTD_DCtx> {
    let mut d = ZSTD_createDCtx();
    assert_eq!(ZSTD_decompressBegin(&mut d), 0);
    let mut dst = vec![0u8; 1 << 17];
    let mut pos = 0;
    loop {
        let n = ZSTD_nextSrcSizeToDecompress(&d);
        assert!(pos + n <= frame.len(), "frame decoded without error");
        let rc = ZSTD_decompressContinue(&mut d, &mut dst, &frame[pos..pos + n]);
        pos += n;
        if ZSTD_isError(rc) {
            return d;
        }
    }
}

#[test]
fn bufferless_calls_after_a_failed_block_return_errors() {
    let mut dst = vec![0u8; 64];
    // Raw last block of 4 bytes in a frame whose content size says 20.
    let raw = [0x28, 0xb5, 0x2f, 0xfd, 0x20, 0x14, 0x21, 0x00, 0x00, 1, 2, 3, 4];
    let mut d = bufferless_until_error(&raw);
    assert!(ZSTD_isError(ZSTD_decompressContinue(&mut d, &mut dst, &[1])));
    assert!(ZSTD_isError(ZSTD_decompressContinue(&mut d, &mut dst, &[])));
    // The same with an RLE last block.
    let rle = [0x28, 0xb5, 0x2f, 0xfd, 0x20, 0x14, 0x23, 0x00, 0x00, 7];
    let mut d = bufferless_until_error(&rle);
    assert!(ZSTD_isError(ZSTD_decompressContinue(&mut d, &mut dst, &[])));
    assert!(ZSTD_isError(ZSTD_decompressContinue(&mut d, &mut dst, &[1])));
}

/// `ZSTD_d_format` used to reset `expected`, breaking a bufferless frame in
/// progress (upstream only stores the format).
#[test]
fn format_parameter_does_not_reset_a_bufferless_frame() {
    let src = text(3000);
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_checksumFlag, 1);
    let mut frame = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut cctx, &mut frame, &src);
    frame.truncate(n);

    let mut d = ZSTD_createDCtx();
    ZSTD_decompressBegin(&mut d);
    let mut dst = vec![0u8; 1 << 17];
    let (mut pos, mut op) = (0, 0);
    while ZSTD_nextInputType(&d) != ZSTD_nextInputType_e::ZSTDnit_checksum {
        let n = ZSTD_nextSrcSizeToDecompress(&d);
        let rc = ZSTD_decompressContinue(&mut d, &mut dst[op..], &frame[pos..pos + n]);
        assert!(!ZSTD_isError(rc));
        pos += n;
        op += rc;
    }
    ZSTD_DCtx_setParameter(&mut d, ZSTD_dParameter::ZSTD_d_format, 1);
    let n = ZSTD_nextSrcSizeToDecompress(&d);
    assert_eq!(n, 4);
    let rc = ZSTD_decompressContinue(&mut d, &mut dst[op..], &frame[pos..pos + n]);
    assert!(!ZSTD_isError(rc));
    assert_eq!(&dst[..op], &src[..]);

    // Switching the format between the first header byte and the rest.
    let mut d = ZSTD_createDCtx();
    ZSTD_DCtx_setParameter(&mut d, ZSTD_dParameter::ZSTD_d_format, 1);
    ZSTD_decompressBegin(&mut d);
    let _ = ZSTD_decompressContinue(&mut d, &mut dst, &frame[4..5]);
    ZSTD_DCtx_setParameter(&mut d, ZSTD_dParameter::ZSTD_d_format, 0);
    let n = ZSTD_nextSrcSizeToDecompress(&d);
    let _ = ZSTD_decompressContinue(&mut d, &mut dst, &frame[5..5 + n.min(frame.len() - 5)]);
    let _ = ZSTD_decompressContinue(&mut d, &mut dst, &frame[..5]);
}

fn stream_into_small_output(d: &mut ZSTD_DCtx, frame: &[u8]) {
    let mut out = [0u8; 10];
    let (mut op, mut ip) = (0, 0);
    let rc = ZSTD_decompressStream(d, &mut out, &mut op, frame, &mut ip);
    assert!(!ZSTD_isError(rc));
}

/// Bufferless calls in the middle of a stream used to leave the streaming
/// state pointing past its buffers.
#[test]
fn bufferless_calls_mid_stream_return_errors() {
    let src = text(3000);
    let mut frame = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress(&mut frame, &src, 1);
    frame.truncate(n);
    let mut out = [0u8; 64];

    let mut d = ZSTD_createDCtx();
    stream_into_small_output(&mut d, &frame);
    ZSTD_decompressBegin(&mut d);
    let (mut op, mut ip) = (0, 0);
    let _ = ZSTD_decompressStream(&mut d, &mut out, &mut op, &frame, &mut ip);

    // ZSTD_decompressBlock into two unrelated buffers drops the history.
    let block_src = text(1000);
    let mut bc = ZSTD_createCCtx().unwrap();
    ZSTD_compressBegin(&mut bc, 1);
    let mut block = vec![0u8; 2048];
    let bn = ZSTD_compressBlock(&mut bc, &mut block, &block_src);
    assert!(!ZSTD_isError(bn) && bn > 0);
    let mut d = ZSTD_createDCtx();
    stream_into_small_output(&mut d, &frame);
    ZSTD_decompressBegin(&mut d);
    let (mut a, mut b) = (vec![0u8; 2048], vec![0u8; 2048]);
    let _ = ZSTD_decompressBlock(&mut d, &mut a, &block[..bn]);
    let _ = ZSTD_decompressBlock(&mut d, &mut b, &block[..bn]);
    let (mut op, mut ip) = (0, 0);
    let _ = ZSTD_decompressStream(&mut d, &mut out, &mut op, &frame, &mut ip);

    // A skippable frame streamed partly, then a bufferless header.
    let mut skip = vec![0x50, 0x2a, 0x4d, 0x18, 0xff, 0xff, 0x00, 0x00];
    skip.extend(std::iter::repeat_n(0u8, 100));
    let mut d = ZSTD_createDCtx();
    let (mut op, mut ip) = (0, 0);
    let _ = ZSTD_decompressStream(&mut d, &mut out, &mut op, &skip, &mut ip);
    ZSTD_decompressBegin(&mut d);
    let _ = ZSTD_decompressContinue(&mut d, &mut [], &frame[..5]);
    let (mut op, mut ip) = (0, 0);
    let _ = ZSTD_decompressStream(&mut d, &mut out, &mut op, &frame[5..], &mut ip);
}

// --------------------------------------------------------- dictionary trainers

fn samples(n: usize, size: usize, seed: u32) -> (Vec<u8>, Vec<usize>) {
    let mut x = seed;
    let data = (0..n * size)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 24) as u8
        })
        .collect();
    (data, vec![size; n])
}

/// COVER's active-dmer map has 4 << highbit(k - d + 1) slots; for
/// k - d + 1 ≥ 2^30 that no longer fits a u32 hash (release index panic, or
/// an endless probe loop for k ≥ 2^31). `COVER_map_init` refuses them
/// (`memory_allocation`, as upstream since S195).
#[test]
fn cover_rejects_k_beyond_its_map() {
    let (data, sizes) = samples(10, 100, 5);
    for k in [(1u32 << 30) + 7, (1u32 << 31) + 7] {
        let cap = k as usize;
        let mut dict = vec![0u8; cap];
        let p = ZDICT_cover_params_t { k, d: 8, ..Default::default() };
        let rc = ZDICT_trainFromBuffer_cover(&mut dict, cap, &data, &sizes, 10, p);
        assert_eq!(ZSTD_getErrorCode(rc), ErrorCode::MemoryAllocation);
    }
}

/// fastCover's U16 segment counters wrap like upstream's on runs of one
/// d-mer longer than 65535.
#[test]
fn fastcover_on_long_runs_of_one_dmer() {
    let data = vec![0u8; 10 * 20_000];
    let sizes = vec![20_000usize; 10];
    let mut dict = vec![0u8; 70_000];
    let p = ZDICT_fastCover_params_t { k: 70_000, d: 8, f: 20, ..Default::default() };
    let rc = ZDICT_trainFromBuffer_fastCover(&mut dict, 70_000, &data, &sizes, 10, p);
    let _ = rc;
}

/// Row matcher with hashLog above 24 + rowLog through the advanced APIs,
/// which skip `ZSTD_adjustCParams` (upstream shifts by more than 32 bits).
/// 64-bit only: since S185 hashLog 30 is above `ZSTD_HASHLOG_MAX` on 32-bit.
#[test]
#[cfg(target_pointer_width = "64")]
fn row_matcher_with_oversized_hash_log() {
    // Each case allocates hashLog-28 tables (clamped from 30), so keep it to
    // the two hash paths that used to assert (hash4, salted hash5/6).
    let src = text(20_000);
    for minMatch in [4, 6] {
        let strategy = 3;
        let cParams = ZSTD_compressionParameters {
            windowLog: 20,
            chainLog: 16,
            hashLog: 30,
            searchLog: 4,
            minMatch,
            targetLength: 0,
            strategy,
        };
        let fParams = ZSTD_FrameParameters { contentSizeFlag: 1, checksumFlag: 0, noDictIDFlag: 0 };
        let mut cctx = ZSTD_createCCtx().unwrap();
        let mut out = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress_advanced(
            &mut cctx, &mut out, &src, &[], ZSTD_parameters { cParams, fParams },
        );
        assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
        let mut back = vec![0u8; src.len()];
        assert_eq!(ZSTD_decompress(&mut back, &out[..n]), src.len());
        assert_eq!(back, src);
    }
}

/// A CDict with the row matcher and hashLog below rowLog is invalid and
/// rejected (upstream asserts).
#[test]
fn cdict_with_hash_log_below_row_log_is_rejected() {
    let dict = text(4000);
    let cParams = ZSTD_compressionParameters {
        windowLog: 17,
        chainLog: 16,
        hashLog: 3,
        searchLog: 4,
        minMatch: 5,
        targetLength: 0,
        strategy: 3,
    };
    assert!(ZSTD_createCDict_advanced(
        &dict,
        ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
        ZSTD_dictContentType_e::ZSTD_dct_auto,
        cParams,
    )
    .is_none());
}
