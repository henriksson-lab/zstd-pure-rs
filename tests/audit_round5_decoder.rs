//! Regressions for the fifth audit (decoder): every frame must start from
//! `ZSTD_decompressBegin` state plus the dictionary applied from its
//! immutable source, whatever ran on the context before.
#![allow(non_snake_case)]
use zstd_pure_rs::prelude::*;
use ZSTD_cParameter::*;

/// Deterministic text: words, numbers and punctuation, varied enough for
/// Huffman literals, FSE sequences and dictionary training.
fn text(len: usize, seed: u64) -> Vec<u8> {
    const WORDS: [&str; 24] = [
        "decoder ", "frame ", "block ", "literal ", "sequence ", "offset ", "window ", "table ",
        "dictionary ", "prefix ", "stream ", "context ", "header ", "checksum ", "entropy ",
        "huffman ", "match ", "length ", "repeat ", "buffer ", "output ", "input ", "state ",
        "reset ",
    ];
    let mut v = Vec::with_capacity(len + 32);
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    while v.len() < len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.extend_from_slice(WORDS[(s % 24) as usize].as_bytes());
        match (s >> 8) % 7 {
            0 => v.extend_from_slice(format!("{} ", (s >> 20) % 1000).as_bytes()),
            1 => v.extend_from_slice(b".\n"),
            2 => v.extend_from_slice(b", "),
            _ => {}
        }
    }
    v.truncate(len);
    v
}

fn train(seed: u64, cap: usize) -> Vec<u8> {
    let corpus = text(400_000, seed);
    let mut samples = Vec::new();
    let mut sizes = Vec::new();
    for i in 0..400 {
        let off = (i * 997) % (corpus.len() - 3000);
        let sz = 200 + (i * 31) % 2000;
        samples.extend_from_slice(&corpus[off..off + sz]);
        sizes.push(sz);
    }
    let mut d = vec![0u8; cap];
    let n = ZDICT_trainFromBuffer(&mut d, cap, &samples, &sizes, sizes.len() as u32);
    assert_eq!(ZDICT_isError(n), 0, "{}", ZDICT_getErrorName(n));
    d.truncate(n);
    d
}

fn compress(src: &[u8], level: i32, setup: impl FnOnce(&mut ZSTD_CCtx)) -> Vec<u8> {
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_compressionLevel, level);
    setup(&mut cctx);
    let mut out = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut cctx, &mut out, src);
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
    out.truncate(n);
    out
}

fn with_dict(src: &[u8], level: i32, dict: &[u8]) -> Vec<u8> {
    compress(src, level, |c| {
        assert_eq!(ZSTD_CCtx_loadDictionary(c, dict), 0);
    })
}

fn with_prefix(src: &[u8], level: i32, prefix: &[u8]) -> Vec<u8> {
    compress(src, level, |c| {
        assert_eq!(ZSTD_CCtx_refPrefix(c, prefix), 0);
    })
}

fn err(r: usize) -> String {
    if ZSTD_isError(r) {
        ZSTD_getErrorName(r).to_string()
    } else {
        r.to_string()
    }
}

/// Streams `src` to completion in `ichunk`-byte input pieces. `Err(0)`
/// means the decoder stopped making progress.
fn stream_all(dctx: &mut ZSTD_DCtx, src: &[u8], ichunk: usize, out: &mut [u8]) -> Result<usize, usize> {
    let (mut ip, mut op) = (0, 0);
    let mut stalls = 0;
    loop {
        let (pip, pop) = (ip, op);
        let end = (ip + ichunk).min(src.len());
        let r = ZSTD_decompressStream(dctx, out, &mut op, &src[..end], &mut ip);
        if ZSTD_isError(r) {
            return Err(r);
        }
        if r == 0 && ip == src.len() {
            return Ok(op);
        }
        stalls = if (ip, op) == (pip, pop) { stalls + 1 } else { 0 };
        if stalls > 4 {
            return Err(0);
        }
    }
}

/// Finding 1: a persistent dictionary (and its entropy tables) applies to
/// every frame, including frames decoded in one pass after other frames.
#[test]
fn persistent_dictionary_applies_to_every_single_pass_frame() {
    let dict = train(1, 16_000);
    let ddict = ZSTD_createDDict(&dict).unwrap();
    let corpus = text(200_000, 2);
    let frames: Vec<(Vec<u8>, &[u8])> = (0..12)
        .map(|i| {
            let src = &corpus[i * 9000..i * 9000 + 3000 + (i % 3) * 1000];
            let f = compress(src, [1, 3, 9, 19][i % 4], |c| {
                ZSTD_CCtx_setParameter(c, ZSTD_c_dictIDFlag, (i % 2) as i32);
                assert_eq!(ZSTD_CCtx_loadDictionary(c, &dict), 0);
            });
            (f, src)
        })
        .collect();

    for mode in 0..4 {
        let mut dctx = ZSTD_createDCtx();
        match mode {
            0 => assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, &dict), 0),
            1 => assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &ddict), 0),
            2 => assert!(!ZSTD_isError(ZSTD_initDStream_usingDict(&mut dctx, &dict))),
            _ => assert!(!ZSTD_isError(ZSTD_initDStream_usingDDict(&mut dctx, &ddict))),
        }
        for (i, (f, src)) in frames.iter().enumerate() {
            let mut out = vec![0u8; src.len()];
            let r = if i % 2 == 0 {
                ZSTD_decompressDCtx(&mut dctx, &mut out, f)
            } else {
                // whole frame and enough output: the single-pass shortcut
                let (mut ip, mut op) = (0, 0);
                let r = ZSTD_decompressStream(&mut dctx, &mut out, &mut op, f, &mut ip);
                if ZSTD_isError(r) { r } else { op }
            };
            assert_eq!(r, src.len(), "mode {mode} frame {i}: {}", err(r));
            assert!(out == *src, "mode {mode} frame {i}: wrong output");
        }
    }
}

/// Finding 2: `ZSTD_DCtx_refPrefix` between two streamed frames applies to
/// the second frame.
#[test]
fn refPrefix_between_streamed_frames_is_used() {
    let corpus = text(300_000, 3);
    let prefix = &corpus[200_000..230_000];
    let src_a = &corpus[0..5000];
    let src_b = &corpus[210_000..230_000];
    let fa = compress(src_a, 3, |_| {});
    let fb = with_prefix(src_b, 3, prefix);

    let mut dctx = ZSTD_createDCtx();
    let mut out = vec![0u8; 100_000];
    assert_eq!(stream_all(&mut dctx, &fa, 10, &mut out), Ok(src_a.len()));
    assert_eq!(&out[..src_a.len()], src_a);
    assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, prefix), 0);
    let r = stream_all(&mut dctx, &fb, fb.len(), &mut out);
    assert_eq!(r, Ok(src_b.len()), "{:?}", r.map_err(err));
    assert_eq!(&out[..src_b.len()], src_b);
}

/// Finding 3: a prefix consumed by a streamed frame must not leak into a
/// later one-shot frame.
#[test]
fn prefix_streamed_frame_then_one_shot_frame() {
    let corpus = text(700_000, 100);
    let prefix = &corpus[300_000..316_000];
    let src1 = &corpus[310_000..315_000];
    let f1 = with_prefix(src1, 3, prefix);
    for (i, level) in [1, 3, 9, 19].into_iter().enumerate() {
        let src2 = &corpus[i * 131_072..(i + 1) * 131_072];
        let f2 = compress(src2, level, |_| {});
        let mut dctx = ZSTD_createDCtx();
        assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, prefix), 0);
        let mut out = vec![0u8; 200_000];
        assert_eq!(stream_all(&mut dctx, &f1, 10, &mut out), Ok(src1.len()));
        assert_eq!(&out[..src1.len()], src1);
        let d = ZSTD_decompressDCtx(&mut dctx, &mut out, &f2);
        assert_eq!(d, src2.len(), "level {level}: {}", err(d));
        assert!(&out[..d] == src2, "level {level}: wrong output");
    }
}

/// Finding 4: block-level calls before a streamed frame must not leak
/// history, repeat offsets or tables into it.
#[test]
fn block_api_then_streamed_frame() {
    let corpus = text(100_000, 5);
    let mut cctx = ZSTD_createCCtx().unwrap();
    assert_eq!(ZSTD_compressBegin(&mut cctx, 5), 0);
    let blk = &corpus[10_000..14_000];
    let mut cb = vec![0u8; 8000];
    let cbn = ZSTD_compressBlock(&mut cctx, &mut cb, blk);
    assert!(!ZSTD_isError(cbn) && cbn > 0);
    let mut dctx = ZSTD_createDCtx();
    assert_eq!(ZSTD_decompressBegin(&mut dctx), 0);
    let mut bout = vec![0u8; blk.len()];
    assert_eq!(ZSTD_decompressBlock(&mut dctx, &mut bout, &cb[..cbn]), blk.len());
    assert_eq!(bout, blk);

    let mut src = b"xyz".to_vec();
    src.extend(std::iter::repeat_n(b'a', 3000));
    src.extend_from_slice(&corpus[50_000..60_000]);
    // no content size: the regular streaming path, not the single-pass one
    let f = compress(&src, 1, |c| {
        ZSTD_CCtx_setParameter(c, ZSTD_c_contentSizeFlag, 0);
    });
    let mut out = vec![0u8; src.len() + 100];
    let (mut op, mut ip) = (0, 0);
    let r = ZSTD_decompressStream(&mut dctx, &mut out, &mut op, &f, &mut ip);
    assert!(!ZSTD_isError(r), "{}", err(r));
    assert_eq!(op, src.len());
    assert!(out[..op] == src[..], "wrong output");
}

/// Finding 5: `ZSTD_decompress_usingDict` / `_usingDDict` use their own
/// dictionary only; the context's dictionary and a pending prefix stay.
#[test]
fn using_dict_leaves_context_dictionary_alone() {
    let dict = train(6, 16_000);
    let corpus = text(100_000, 7);
    let fd = with_dict(&corpus[20_000..40_000], 3, &dict);
    let fa = compress(&corpus[50_000..60_000], 3, |_| {});
    let empty = ZSTD_createDDict(&[]).unwrap();
    let mut out = vec![0u8; 20_000];

    let mut dctx = ZSTD_createDCtx();
    assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, &dict), 0);
    assert_eq!(ZSTD_decompress_usingDict(&mut dctx, &mut out, &fa, &[]), 10_000);
    assert_eq!(ZSTD_decompressDCtx(&mut dctx, &mut out, &fd), 20_000);
    assert_eq!(ZSTD_decompress_usingDDict(&mut dctx, &mut out, &fa, &empty), 10_000);
    assert_eq!(ZSTD_decompressDCtx(&mut dctx, &mut out, &fd), 20_000);
    assert_eq!(&out[..], &corpus[20_000..40_000]);

    // A pending single-use prefix is not consumed by either.
    let prefix = &corpus[0..30_000];
    let fp = with_prefix(&corpus[5_000..25_000], 3, prefix);
    let mut dctx = ZSTD_createDCtx();
    assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, prefix), 0);
    assert_eq!(ZSTD_decompress_usingDict(&mut dctx, &mut out, &fa, &[]), 10_000);
    assert_eq!(ZSTD_decompress_usingDDict(&mut dctx, &mut out, &fa, &empty), 10_000);
    let r = ZSTD_decompressDCtx(&mut dctx, &mut out, &fp);
    assert_eq!(r, 20_000, "{}", err(r));
    assert_eq!(&out[..], &corpus[5_000..25_000]);
}

/// Finding 5: as upstream, neither one-shot dictionary call checks the
/// streaming stage.
#[test]
fn using_dict_and_using_ddict_mid_stream() {
    let dict = train(8, 16_000);
    let ddict = ZSTD_createDDict(&dict).unwrap();
    let corpus = text(100_000, 9);
    let fd = with_dict(&corpus[0..20_000], 3, &dict);
    let fs = compress(&corpus[30_000..60_000], 3, |_| {});
    let mut out = vec![0u8; 30_000];
    for use_ddict in [false, true] {
        let mut dctx = ZSTD_createDCtx();
        let (mut op, mut ip) = (0, 0);
        let r = ZSTD_decompressStream(&mut dctx, &mut out, &mut op, &fs[..fs.len() / 2], &mut ip);
        assert!(!ZSTD_isError(r) && r != 0);
        let r = if use_ddict {
            ZSTD_decompress_usingDDict(&mut dctx, &mut out, &fd, &ddict)
        } else {
            ZSTD_decompress_usingDict(&mut dctx, &mut out, &fd, &dict)
        };
        assert_eq!(r, 20_000, "use_ddict={use_ddict}: {}", err(r));
        assert_eq!(&out[..20_000], &corpus[0..20_000]);
    }
}

/// `ZSTD_decompress_usingDict` with a zstd-format dictionary exposes only
/// the content after the entropy header (upstream `insertDictionary`), so
/// references into the header are out of range; a DDict exposes the whole
/// buffer.
#[test]
fn using_dict_exposes_content_after_dictionary_header() {
    let dict = train(10, 16_000);
    // Data that only matches the dictionary header bytes.
    let src = dict[..400].to_vec();
    let f = with_prefix(&src, 19, &dict);
    let mut out = vec![0u8; src.len()];
    let mut dctx = ZSTD_createDCtx();
    let r = ZSTD_decompress_usingDict(&mut dctx, &mut out, &f, &dict);
    assert!(ZSTD_isError(r), "decoded {} bytes from the dictionary header", err(r));
}

/// Release-build panic (index out of bounds in the Huffman decoder): stale
/// literal tables from earlier frames combined with a header-only table.
#[test]
fn stale_literal_tables_after_persistent_raw_dictionary_do_not_panic() {
    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }
    let f88 = unhex("28b52ffd60204ddd000098057b11bd8a2f837c6066f46b2fbd98979421050100151cdb6718");
    let f89 = unhex("28b52ffd64da02050b0026913826108d3a07183ea2152d0f0a3b8954ee2b40988f91103ce5e6fb3e2b5be0bb9d151100008202012f002c002f00add21802df89b5cecaff3746b32c7fdef48bf0fde19731fd62044974ba88862017294c0d67248824359c03c14592419329f9548abc2567af7c77e808f1a76198ba5e14df795bbc61a0bea5289072d546c6dc45e9ec09eab8d151b4cb9f01e60149782c1c34a289d66816a73727a815546b52adb40e75abc88b49220eaf7c6f77da6916b9299cf3d4a602fc39b9e4bb52a2d5987c33767d716db9040f80daacd883ce02007e59a49525ac956e65645676ca0c12c4112fa0f199145420b145a2ca39101244907476a751620308d39242f56dcf4c8018296b984ec87789224b209577487100284c442ef45e73501e07e7cce62067f841b69fa83b2ab0b9ff852c1248a170348c0402afd512107321781dd1708888ab5d9bdd03d63157320cfd6007fceb42d0131057fe99ef346cfacc75aba57d3e38");
    // A valid frame compressed with some other dictionary, without dictID.
    let f142 = unhex("28b52ffd606a01050800530d2639aa6c272d2616e04f26ae6eae7d39e92904df758e14fc3a3f2563dfe63adf759db4cee3793cbba3d6e3e41a579486de716755cea5e48d8db957fb94cc11c4b37ba7d3e1e0505a4a4a2c2a282d1bca8c94d28c940dc584c68a0cee1927135552f2c6a61f4cec7bcaf39ba5794d3b55c9b5ef0de53d0ece7bf38a99f6894c7735057f9dd57551a6bb9a9292397ed629c4f78652fbcd2c2f0227fc0ba9142a9ead11119ae74f81ffdd3c66db9cf007e5960fad70b93c3714b69b6b3377c123884634a98be0dbf680182133fe5a7f4305a5aea3f2eabff4537a9d17ab3f0645ff7e821760376136c57f3bfb4c8bf4bcfe1b308b249c60129a009041037318");
    let first = [f89, f88].concat();
    let r = std::panic::catch_unwind(move || {
        let mut dctx = ZSTD_createDCtx();
        assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, b"0123456"), 0);
        let mut out = vec![0u8; 30_000];
        let a = ZSTD_decompressDCtx(&mut dctx, &mut out, &first);
        let b = ZSTD_decompressDCtx(&mut dctx, &mut out, &f142);
        (a, b)
    });
    let (a, b) = r.expect("decoder panicked");
    assert_eq!(a, 20_986);
    assert!(ZSTD_isError(b));
}

/// K4: a single-use prefix is consumed by the next frame header, even a
/// skippable frame's (upstream `ZSTD_getDDict` in `zdss_loadHeader`).
#[test]
fn refPrefix_is_consumed_by_a_skippable_frame() {
    let corpus = text(100_000, 11);
    let prefix = &corpus[0..30_000];
    let fp = with_prefix(&corpus[0..20_000], 3, prefix);
    let mut input = vec![0x50, 0x2a, 0x4d, 0x18, 4, 0, 0, 0, 1, 2, 3, 4];
    input.extend_from_slice(&fp);
    let mut dctx = ZSTD_createDCtx();
    assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, prefix), 0);
    let mut out = vec![0u8; 30_000];
    let r = stream_all(&mut dctx, &input, input.len(), &mut out);
    assert!(r.is_err(), "the prefix outlived the skippable frame: {:?}", r);
}

/// K8: `ZSTD_decompressBegin` starts without dictionary content, whatever
/// the context referenced or decoded before.
#[test]
fn decompressBegin_drops_previous_dictionary_content() {
    let corpus = text(100_000, 12);
    let prefix = &corpus[0..30_000];
    let fp = with_prefix(&corpus[0..20_000], 3, prefix);
    let bufferless = |dctx: &mut ZSTD_DCtx, f: &[u8]| -> usize {
        let mut out = vec![0u8; 30_000];
        let (mut ip, mut op) = (0, 0);
        loop {
            let n = ZSTD_nextSrcSizeToDecompress(dctx);
            if n == 0 {
                return op;
            }
            let r = ZSTD_decompressContinue(dctx, &mut out[op..], &f[ip..ip + n]);
            if ZSTD_isError(r) {
                return r;
            }
            ip += n;
            op += r;
        }
    };
    let mut dctx = ZSTD_createDCtx();
    assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, prefix), 0);
    assert_eq!(ZSTD_decompressBegin(&mut dctx), 0);
    assert!(ZSTD_isError(bufferless(&mut dctx, &fp)));

    let mut dctx = ZSTD_createDCtx();
    assert_eq!(ZSTD_decompressBegin_usingDict(&mut dctx, prefix), 0);
    assert_eq!(bufferless(&mut dctx, &fp), 20_000);
    assert_eq!(ZSTD_decompressBegin(&mut dctx), 0);
    assert!(ZSTD_isError(bufferless(&mut dctx, &fp)));
}

/// Upstream's bufferless API does not enforce `ZSTD_d_windowLogMax`, and
/// `ZSTD_copyDCtx` does not copy it (it follows `inBuff` in the struct).
#[test]
fn window_limit_is_streaming_only_and_not_copied() {
    let corpus = text(300_000, 13);
    let src = &corpus[..200_000];
    let f = compress(src, 3, |c| {
        ZSTD_CCtx_setParameter(c, ZSTD_c_windowLog, 17);
    });
    let mut limited = ZSTD_createDCtx();
    assert_eq!(ZSTD_DCtx_setParameter(&mut limited, ZSTD_dParameter::ZSTD_d_windowLogMax, 10), 0);

    // bufferless
    assert_eq!(ZSTD_decompressBegin(&mut limited), 0);
    let mut out = vec![0u8; src.len()];
    let (mut ip, mut op) = (0, 0);
    loop {
        let n = ZSTD_nextSrcSizeToDecompress(&limited);
        if n == 0 {
            break;
        }
        let r = ZSTD_decompressContinue(&mut limited, &mut out[op..], &f[ip..ip + n]);
        assert!(!ZSTD_isError(r), "{}", err(r));
        ip += n;
        op += r;
    }
    assert_eq!(&out[..op], src);

    // copyDCtx keeps the destination's limit
    let mut copy = ZSTD_createDCtx();
    ZSTD_copyDCtx(&mut copy, &limited);
    let mut out = vec![0u8; src.len()];
    let (mut ip, mut op) = (0, 0);
    while op < src.len() {
        let oend = (op + 1000).min(src.len());
        let r = ZSTD_decompressStream(&mut copy, &mut out[..oend], &mut op, &f, &mut ip);
        assert!(!ZSTD_isError(r), "{}", err(r));
    }
    assert_eq!(out, src);
}

/// K5: with raw literals copied into `dst` (after `blockSizeMax`), a block
/// may not regenerate past them: `ZSTD_d_maxBlockSize` then limits the
/// one-shot output like upstream (`dstSize_tooSmall`).
#[test]
fn max_block_size_limits_one_shot_block_output() {
    let mut src = Vec::new();
    for i in 0..4398u32 {
        src.push(b"abcdefgh"[(i % 8) as usize]);
    }
    let f = compress(&src, 1, |c| {
        ZSTD_CCtx_setParameter(c, ZSTD_c_contentSizeFlag, 0);
    });
    let mut dctx = ZSTD_createDCtx();
    let mut out = vec![0u8; src.len() + 100];
    assert_eq!(ZSTD_decompressDCtx(&mut dctx, &mut out, &f), src.len());
    assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_maxBlockSize, 2048), 0);
    let r = ZSTD_decompressDCtx(&mut dctx, &mut out, &f);
    assert!(ZSTD_isError(r), "{}", err(r));
}

/// Block API: once a block or `ZSTD_insertBlock` breaks continuity twice,
/// the dictionary of `ZSTD_decompressBegin_usingDict` is out of the window
/// (upstream keeps only the previous segment as extDict).
#[test]
fn block_api_dictionary_leaves_window_after_two_discontinuities() {
    let corpus = text(100_000, 14);
    let dict = &corpus[0..30_000];
    let src = &corpus[5_000..9_000];
    let mut cctx = ZSTD_createCCtx().unwrap();
    assert_eq!(ZSTD_compressBegin_usingDict(&mut cctx, dict, 9), 0);
    let mut cb = vec![0u8; 8000];
    let n = ZSTD_compressBlock(&mut cctx, &mut cb, src);
    assert!(!ZSTD_isError(n) && n > 0);

    // dictionary in front of the block: decodes
    let mut dctx = ZSTD_createDCtx();
    assert_eq!(ZSTD_decompressBegin_usingDict(&mut dctx, dict), 0);
    let mut out = vec![0u8; src.len()];
    assert_eq!(ZSTD_decompressBlock(&mut dctx, &mut out, &cb[..n]), src.len());
    assert_eq!(out, src);

    // an inserted block elsewhere, then the block elsewhere again
    let mut dctx = ZSTD_createDCtx();
    assert_eq!(ZSTD_decompressBegin_usingDict(&mut dctx, dict), 0);
    let other = [b'q'];
    assert_eq!(ZSTD_insertBlock(&mut dctx, &other), 1);
    let r = ZSTD_decompressBlock(&mut dctx, &mut out, &cb[..n]);
    assert!(ZSTD_isError(r), "decoded {} bytes from a dictionary outside the window", err(r));
}
