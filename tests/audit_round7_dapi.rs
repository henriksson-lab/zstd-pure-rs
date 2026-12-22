//! Regressions for the seventh audit (stateful decompression API call
//! sequences and corrupt input, found with `tools/parity dapiseq`).
//! Expected values are upstream's results for the same calls.
#![allow(non_snake_case)]
use zstd_pure_rs::prelude::*;

#[test]
fn static_dstream_enforces_workspace_budget_and_rejects_multiple_dicts() {
    let mut workspace = vec![0u64; ZSTD_estimateDCtxSize().div_ceil(8)];
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(workspace.as_mut_ptr().cast::<u8>(), workspace.len() * 8)
    };
    let dctx = ZSTD_initStaticDStream(bytes).unwrap();
    assert_eq!(ZSTD_getErrorCode(ZSTD_DCtx_setParameter(
        dctx, ZSTD_dParameter::ZSTD_d_refMultipleDDicts, 1,
    )), ErrorCode::ParameterUnsupported);

    let src = vec![b'x'; ZSTD_BLOCKSIZE_MAX];
    let mut frame = vec![0; ZSTD_compressBound(src.len())];
    let size = ZSTD_compress(&mut frame, &src, 3);
    assert!(!ZSTD_isError(size));
    let (mut ip, mut op) = (0, 0);
    let rc = ZSTD_decompressStream(dctx, &mut [], &mut op, &frame[..size - 1], &mut ip);
    assert_eq!(ZSTD_getErrorCode(rc), ErrorCode::MemoryAllocation);
}

struct Xs32(u32);
impl Xs32 {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

fn words(rng: &mut Xs32, n: usize, words: &[&str]) -> Vec<u8> {
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        let w = words[(rng.next() % words.len() as u32) as usize].as_bytes();
        let k = w.len().min(n - v.len());
        v.extend_from_slice(&w[..k]);
    }
    v
}

fn fnv(v: &[u8]) -> u64 {
    let mut x = 1469598103934665603u64;
    for &b in v {
        x ^= b as u64;
        x = x.wrapping_mul(1099511628211);
    }
    x
}

/// Bufferless decoding: a block written to a `dst` that does not continue
/// the previous one keeps only the previous segment as history, and the
/// dictionary is gone (upstream reads history by pointer). A block that
/// references the dictionary then fails as upstream does, instead of
/// decoding from a dictionary copy upstream no longer sees.
#[test]
fn bufferless_noncontiguous_dst_drops_dictionary() {
    let mut rng = Xs32(12345);
    let dict = words(&mut rng, 2000, &["alpha ", "beta ", "gamma ", "delta ", "epsilon ", "zeta "]);
    let mut src: Vec<u8> = (0..4096).map(|_| rng.next() as u8).collect();
    src.extend_from_slice(&dict);

    let mut cctx = ZSTD_createCCtx().unwrap();
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, 3)));
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_maxBlockSize, 4096)));
    assert!(!ZSTD_isError(ZSTD_CCtx_loadDictionary(&mut cctx, &dict)));
    let mut frame = vec![0u8; 10_000];
    let n = ZSTD_compress2(&mut cctx, &mut frame, &src);
    assert!(!ZSTD_isError(n));
    frame.truncate(n);
    assert_eq!(n, 4411); // upstream's frame

    for separate in [false, true] {
        let mut dctx = ZSTD_createDCtx();
        assert_eq!(ZSTD_decompressBegin_usingDict(&mut dctx, &dict), 0);
        let mut out = vec![0u8; 20_000];
        let (mut b1, mut b2) = (vec![0u8; 8192], vec![0u8; 8192]);
        let (mut ip, mut op, mut blk) = (0usize, 0usize, 0);
        let result = loop {
            let n = ZSTD_nextSrcSizeToDecompress(&dctx);
            if n == 0 {
                break Ok(op);
            }
            let is_block = matches!(
                ZSTD_nextInputType(&dctx),
                ZSTD_nextInputType_e::ZSTDnit_block | ZSTD_nextInputType_e::ZSTDnit_lastBlock
            );
            let dst: &mut [u8] = if separate && is_block {
                blk += 1;
                if blk == 1 { &mut b1 } else { &mut b2 }
            } else {
                &mut out[op..]
            };
            let r = ZSTD_decompressContinue(&mut dctx, dst, &frame[ip..ip + n]);
            if ZSTD_isError(r) {
                break Err(ZSTD_getErrorName(r).to_string());
            }
            if !separate {
                op += r;
            }
            ip += n;
        };
        if separate {
            // upstream: "Data corruption detected"
            assert_eq!(result, Err("Data corruption detected".to_string()));
        } else {
            assert_eq!(result, Ok(src.len()));
            assert_eq!(&out[..src.len()], &src[..]);
        }
    }
}

/// Treeless (repeat-table) 4-stream literals go through upstream's fast
/// Huffman loop first. Until v1.6.0 it did not require each bitstream to
/// end exactly, so a corrupted stream that loop accepted decoded (to
/// 12000 bytes, XXH64 0xe11b_99cd_3c57_8e49) instead of failing in the
/// strict fallback decoder. Since upstream S155 (`5e8fa6177`) the fast loop
/// checks the end too: v1.6.0-sec reports `corruption_detected`.
#[test]
fn treeless_four_stream_literals_are_exactly_consumed() {
    let mut x = 0x1234_5678u64;
    let src: Vec<u8> = (0..12_000)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let r = (x % 100) as u8;
            if r < 40 {
                b'a' + (r % 4)
            } else if r < 70 {
                b'e' + (r % 6)
            } else {
                b'k' + (r % 16)
            }
        })
        .collect();
    let mut cctx = ZSTD_createCCtx().unwrap();
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, 1)));
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_maxBlockSize, 2048)));
    let mut frame = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut cctx, &mut frame, &src);
    assert_eq!(n, 6725); // upstream's frame
    frame.truncate(n);
    // Block at 1155: treeless literals in 4 streams; flip a bit of stream 1.
    assert_eq!(frame[1158] & 3, 3);
    frame[1168] ^= 2;
    let mut out = vec![0u8; src.len() + 64];
    let r = ZSTD_decompress(&mut out, &frame);
    assert!(ZSTD_isError(r), "decoded {r}");
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::CorruptionDetected); // upstream's result
}

/// `ZSTD_DCtx_reset(session)` (here through `ZSTD_initDStream_usingDDict`)
/// keeps the last frame's parameters, as upstream. Before upstream S41 to
/// S46 (`e34256124` to `9eabb4c8c`), a stream with
/// `ZSTD_d_refMultipleDDicts` picked its DDict from them while the next
/// header was incomplete, so the stale dictID selected the registered
/// DDict. Now the dictionary load discards the DDict set (S44) and the
/// selection waits for a complete header (S45), so the frame decodes with
/// the loaded dictionary.
#[test]
fn session_reset_keeps_frame_params_for_ddict_selection() {
    let mut rng = Xs32(777);
    let w0 = ["alpha ", "beta ", "gamma ", "delta "];
    let w1 = ["one ", "two ", "three ", "four "];
    let content = words(&mut rng, 4000, &w0);
    let samples = words(&mut rng, 8000, &w0);
    let raw = words(&mut rng, 3000, &w1);
    let mut src = raw[500..2500].to_vec();
    src.extend(words(&mut rng, 1000, &w1));

    let mut a = vec![0u8; 8000];
    let params = ZDICT_params_t { compressionLevel: 3, notificationLevel: 0, dictID: 1234 };
    let an = ZDICT_finalizeDictionary(&mut a, 8000, &content, content.len(), &samples, &[1000; 8], 8, params);
    assert!(!ZSTD_isError(an));
    a.truncate(an);
    assert_eq!(ZSTD_getDictID_fromDict(&a), 1234);

    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut f1 = vec![0u8; 1000];
    let n1 = ZSTD_compress_usingDict(&mut cctx, &mut f1, &[], &a, 3);
    f1.truncate(n1);
    let mut f2 = vec![0u8; 4000];
    let n2 = ZSTD_compress_usingDict(&mut cctx, &mut f2, &src, &raw, 3);
    f2.truncate(n2);
    assert_eq!((n1, n2), (11, 487)); // upstream's frames

    let da = ZSTD_createDDict_byReference(&a).unwrap();
    let mut dctx = ZSTD_createDCtx();
    assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_refMultipleDDicts, 1), 0);
    assert_eq!(ZSTD_decompress_usingDDict(&mut dctx, &mut [], &f1, &da), 0);
    assert_eq!(ZSTD_initDStream_usingDDict(&mut dctx, &da), 5);
    assert_eq!(ZSTD_DCtx_loadDictionary_byReference(&mut dctx, &raw), 0);
    let mut out = vec![0u8; 5000];
    let (mut ip, mut op) = (0, 0);
    assert_eq!(ZSTD_decompressStream(&mut dctx, &mut out, &mut op, &f2[..3], &mut ip), 6);
    let r = ZSTD_decompressStream(&mut dctx, &mut out, &mut op, &f2, &mut ip);
    // Upstream at S46 (`w5_check.c`): decodes with the loaded dictionary.
    assert_eq!((r, ip, op), (0, 487, 3000));
    assert!(out[..op] == src[..]);
    assert_eq!(fnv(&out[..op]), 0xca06_1941_e4f1_43cc);
}

/// Block-level decoding: the sequence decoder saves the repcodes in the
/// context before checking that the trailing literals fit, so a block that
/// fails with `dstSize_tooSmall` there still changes the repcodes the next
/// block starts from (upstream's `dctx->entropy.rep`).
#[test]
fn failed_block_keeps_saved_repcodes() {
    let mut rng = Xs32(4242);
    let w = ["red ", "green ", "blue ", "cyan ", "magenta ", "yellow ", "black ", "white "];
    let src = words(&mut rng, 40_000, &w);
    let mut cctx = ZSTD_createCCtx().unwrap();
    assert_eq!(ZSTD_compressBegin(&mut cctx, 3), 0);
    let blocks: Vec<Vec<u8>> = src
        .chunks(4000)
        .map(|c| {
            let mut b = vec![0u8; 8000];
            let n = ZSTD_compressBlock(&mut cctx, &mut b, c);
            assert!(!ZSTD_isError(n) && n > 0);
            b.truncate(n);
            b
        })
        .collect();
    assert_eq!(ZSTD_compressBegin(&mut cctx, 3), 0);
    let mut zb = vec![0u8; 200];
    let zn = ZSTD_compressBlock(&mut cctx, &mut zb, &[b'z'; 1000]);
    assert_eq!(zn, 9);
    zb.truncate(zn);

    for (fail, expected) in [(false, 0x2ba8_2845_e006_b5f6u64), (true, 0xa634_fae2_9a64_2a5d)] {
        let mut dctx = ZSTD_createDCtx();
        assert_eq!(ZSTD_decompressBegin(&mut dctx), 0);
        let mut out = vec![0u8; 200_000];
        let mut op = 0;
        for b in &blocks[..3] {
            let r = ZSTD_decompressBlock(&mut dctx, &mut out[op..op + 131_072], b);
            assert_eq!(r, 4000);
            op += r;
        }
        if fail {
            let r = ZSTD_decompressBlock(&mut dctx, &mut out[op..op + 3999], &blocks[3]);
            assert_eq!(ZSTD_getErrorName(r), "Destination buffer is too small");
        }
        let r = ZSTD_decompressBlock(&mut dctx, &mut out[op..op + 131_072], &zb);
        assert_eq!(r, 1000);
        assert_eq!(fnv(&out[op..op + r]), expected, "fail={fail}");
    }
}

/// The prefetching ("long") sequence decoder runs for a freshly loaded
/// DDict. Upstream rejects an unfinished bitstream before executing the
/// last queued sequences, so a corrupted frame reports corruption even when
/// one of those sequences would also overflow `dst`.
#[test]
fn long_decoder_checks_bitstream_end_before_finishing_queue() {
    let frame = include_bytes!("fixtures/long_decoder_unfinished_bitstream.zst");
    let dict = include_bytes!("fixtures/long_decoder_unfinished_bitstream.dict");
    let ddict = ZSTD_createDDict(dict).unwrap();
    let mut dctx = ZSTD_createDCtx();
    let mut out = vec![0u8; 1962];
    let r = ZSTD_decompress_usingDDict(&mut dctx, &mut out, frame, &ddict);
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::CorruptionDetected); // upstream
}
