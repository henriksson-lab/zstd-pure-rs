//! Regressions for the fourth audit.
#![allow(non_snake_case)]
use zstd_pure_rs::prelude::*;

/// Slow-to-compress text followed by fast zeros, so the first job is still
/// running when the round buffer wraps.
#[cfg(feature = "mt")]
fn skewed(head: usize, total: usize) -> Vec<u8> {
    let words = [&b"alpha "[..], b"beta ", b"gamma ", b"delta ", b"eps ", b"zeta ", b"eta ", b"theta "];
    let mut v = Vec::with_capacity(total);
    let mut s: u64 = 7;
    while v.len() < head {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.extend_from_slice(words[(s % 8) as usize]);
        if s % 5 == 0 {
            v.extend_from_slice(&s.to_le_bytes()[..4]);
        }
    }
    v.truncate(head);
    v.resize(total, 0);
    v
}

#[cfg(feature = "mt")]
fn compress_with_prefix(src: &[u8], dict: &[u8], setup: impl FnOnce(&mut ZSTD_CCtx)) -> Vec<u8> {
    use ZSTD_cParameter::*;
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_nbWorkers, 1);
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_jobSize, 512 << 10);
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_overlapLog, 1);
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_compressionLevel, 12);
    setup(&mut cctx);
    assert_eq!(ZSTD_CCtx_refPrefix(&mut cctx, dict), 0);
    let mut out = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut cctx, &mut out, src);
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
    out.truncate(n);
    out
}

#[cfg(feature = "mt")]
fn assert_roundtrip(frame: &[u8], src: &[u8], dict: &[u8]) {
    let mut dctx = ZSTD_createDCtx();
    let mut back = vec![0u8; src.len()];
    let n = ZSTD_decompress_usingDict(&mut dctx, &mut back, frame, dict);
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
    assert!(n == src.len() && back == src, "MT + refPrefix output does not round-trip");
}

// The first job's prefix is the refPrefix copy, not the bytes before its
// source in the round buffer; its source must still count as in use, or the
// round buffer is overwritten while the worker reads it (a data race).
#[test]
#[cfg(feature = "mt")]
fn mt_ref_prefix_protects_first_job_source_shared_pool() {
    let src = skewed(512 << 10, 8 << 20);
    let dict = skewed(4096, 4096);
    for _ in 0..2 {
        let pool = ZSTD_createThreadPool(8).unwrap();
        let frame = compress_with_prefix(&src, &dict, |c| {
            assert_eq!(ZSTD_CCtx_refThreadPool(c, Some(&pool)), 0);
        });
        assert_roundtrip(&frame, &src, &dict);
    }
}

#[test]
#[cfg(feature = "mt")]
fn mt_ref_prefix_protects_first_job_source_rayon_pool() {
    let src = skewed(512 << 10, 8 << 20);
    let dict = skewed(4096, 4096);
    let pool = std::sync::Arc::new(rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap());
    for _ in 0..2 {
        let frame = compress_with_prefix(&src, &dict, |c| {
            assert_eq!(ZSTD_CCtx_refRayonThreadPool(c, Some(&pool)), 0);
        });
        assert_roundtrip(&frame, &src, &dict);
    }
}

// Compressing from inside the same one-thread rayon pool used to block the
// only pool thread on a job that could then never run.
#[test]
#[cfg(feature = "mt")]
fn mt_rayon_compress_from_inside_pool_does_not_hang() {
    use ZSTD_cParameter::*;
    let src = skewed(1 << 20, 3 << 20);
    let pool = std::sync::Arc::new(rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap());
    let (tx, rx) = std::sync::mpsc::channel();
    let p = pool.clone();
    let s = src.clone();
    std::thread::spawn(move || {
        let frame = p.install(|| {
            let mut cctx = ZSTD_createCCtx().unwrap();
            ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_nbWorkers, 2);
            ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_jobSize, 512 << 10);
            assert_eq!(ZSTD_CCtx_refRayonThreadPool(&mut cctx, Some(&p)), 0);
            let mut out = vec![0u8; ZSTD_compressBound(s.len())];
            let n = ZSTD_compress2(&mut cctx, &mut out, &s);
            assert!(!ZSTD_isError(n));
            out.truncate(n);
            out
        });
        let _ = tx.send(frame);
    });
    let frame = rx
        .recv_timeout(std::time::Duration::from_secs(120))
        .expect("compression inside the rayon pool hung");
    assert_roundtrip(&frame, &src, &[]);
}

// ------------------------------------------------- compression state machine

fn stream(c: &mut ZSTD_CCtx, out: &mut [u8], src: &[u8], op: ZSTD_EndDirective) -> usize {
    let (mut opos, mut ipos) = (0, 0);
    ZSTD_compressStream2(c, out, &mut opos, src, &mut ipos, op)
}

fn text(n: usize) -> Vec<u8> {
    let words = b"lorem ipsum dolor sit amet consectetur adipiscing elit sed do ";
    (0..n).map(|i| words[(i * 7 + i / 13) % words.len()]).collect()
}

fn roundtrip_stream_end(c: &mut ZSTD_CCtx, src: &[u8]) {
    let mut out = vec![0u8; ZSTD_compressBound(src.len()) + 64];
    let (mut opos, mut ipos) = (0, 0);
    let rc = ZSTD_compressStream2(c, &mut out, &mut opos, src, &mut ipos, ZSTD_EndDirective::ZSTD_e_end);
    assert_eq!(rc, 0, "{}", ZSTD_getErrorName(rc));
    let mut back = vec![0u8; src.len()];
    let n = ZSTD_decompress(&mut back, &out[..opos]);
    assert!(!ZSTD_isError(n) && back == src);
}

// A one-shot or bufferless call on a context with a stream in progress
// reallocates the stream buffers; the stream must not resume afterwards with
// positions into the old ones.
#[test]
fn one_shot_calls_abandon_a_stream_in_progress() {
    let src = text(5000);
    let mut out = vec![0u8; ZSTD_compressBound(src.len())];
    type Interrupt = fn(&mut ZSTD_CCtx, &mut [u8], &[u8]) -> usize;
    let interrupts: [Interrupt; 4] = [
        |c, o, s| ZSTD_compressCCtx(c, o, s, 3),
        |c, o, s| ZSTD_compress_usingDict(c, o, s, b"some dictionary bytes", 3),
        |c, _, _| ZSTD_compressBegin(c, 3),
        |c, _, _| {
            let mut fresh = ZSTD_createCCtx().unwrap();
            ZSTD_compressBegin(&mut fresh, 1);
            ZSTD_copyCCtx(c, &fresh, 0)
        },
    ];
    for (i, interrupt) in interrupts.iter().enumerate() {
        for flush in [false, true] {
            let mut c = ZSTD_createCCtx().unwrap();
            if flush {
                // compressed bytes left pending in outBuff
                let mut small = [0u8; 10];
                let rc = stream(&mut c, &mut small, &src, ZSTD_EndDirective::ZSTD_e_flush);
                assert!(!ZSTD_isError(rc) && rc > 0);
            } else {
                let rc = stream(&mut c, &mut out, &src, ZSTD_EndDirective::ZSTD_e_continue);
                assert!(!ZSTD_isError(rc));
            }
            let rc = interrupt(&mut c, &mut out, &src);
            assert!(!ZSTD_isError(rc), "interrupt {i}: {}", ZSTD_getErrorName(rc));
            // A new stream starts cleanly.
            roundtrip_stream_end(&mut c, &src);
        }
    }
}

#[test]
fn stable_input_hint_after_smaller_block_size() {
    use ZSTD_cParameter::*;
    let src = text(5000);
    let mut out = vec![0u8; ZSTD_compressBound(src.len())];
    let mut c = ZSTD_createCCtx().unwrap();
    // leaves appliedParams with a 1 KiB block size
    let n = ZSTD_compress2(&mut c, &mut out, &src[..100]);
    assert!(!ZSTD_isError(n));
    ZSTD_CCtx_setParameter(&mut c, ZSTD_c_stableInBuffer, 1);
    let (mut opos, mut ipos) = (0, 0);
    let rc = ZSTD_compressStream(&mut c, &mut out, &mut opos, &src, &mut ipos);
    assert!(!ZSTD_isError(rc), "{}", ZSTD_getErrorName(rc));
}

#[test]
fn frame_progression_after_pledged_size_overrun() {
    let src = text(131073);
    let mut out = vec![0u8; ZSTD_compressBound(src.len())];
    let mut c = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setPledgedSrcSize(&mut c, 131072);
    let rc = stream(&mut c, &mut out, &src, ZSTD_EndDirective::ZSTD_e_continue);
    assert!(ZSTD_isError(rc));
    let _ = ZSTD_getFrameProgression(&c);
}

// Input a stable-buffer stream left unconsumed must not leak into the next
// frame after a session reset.
#[test]
fn session_reset_clears_unconsumed_stable_input() {
    use ZSTD_cParameter::*;
    let src = text(5000);
    let mut out = vec![0u8; ZSTD_compressBound(src.len()) + 64];
    let mut c = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut c, ZSTD_c_stableInBuffer, 1);
    let rc = stream(&mut c, &mut out, &src[..500], ZSTD_EndDirective::ZSTD_e_continue);
    assert!(!ZSTD_isError(rc));
    ZSTD_CCtx_reset(&mut c, ZSTD_ResetDirective::ZSTD_reset_session_only);
    let n = ZSTD_compress2(&mut c, &mut out, &src);
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
    let mut back = vec![0u8; src.len()];
    let d = ZSTD_decompress(&mut back, &out[..n]);
    assert!(!ZSTD_isError(d) && back == src);
}

#[test]
#[cfg(feature = "mt")]
fn copy_cctx_rejects_source_last_used_multithreaded() {
    use ZSTD_cParameter::*;
    let src = text(5000);
    let mut out = vec![0u8; ZSTD_compressBound(src.len()) + 64];
    let mut c = ZSTD_createCCtx().unwrap();
    ZSTD_compressBegin(&mut c, 1);
    ZSTD_CCtx_setParameter(&mut c, ZSTD_c_nbWorkers, 1);
    ZSTD_CCtx_setParameter(&mut c, ZSTD_c_compressionLevel, 9);
    let rc = stream(&mut c, &mut out, &src, ZSTD_EndDirective::ZSTD_e_flush);
    assert!(!ZSTD_isError(rc));
    let mut d = ZSTD_createCCtx().unwrap();
    let rc = ZSTD_copyCCtx(&mut d, &c, 0);
    assert!(ZSTD_isError(rc));
}

// Above the MT size threshold the sequence compressors would run on state
// that was never reset and emit a frame that does not decode.
#[test]
#[cfg(feature = "mt")]
fn compress_sequences_refuses_the_multithreaded_path() {
    use ZSTD_cParameter::*;
    let src = text(2 << 20);
    let mut c = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut c, ZSTD_c_nbWorkers, 2);
    let seqs = [ZSTD_Sequence { offset: 0, litLength: src.len() as u32, matchLength: 0, rep: 0 }];
    ZSTD_CCtx_setParameter(&mut c, ZSTD_c_blockDelimiters, 1);
    let mut out = vec![0u8; ZSTD_compressBound(src.len()) + 64];
    let n = ZSTD_compressSequences(&mut c, &mut out, &seqs, &src);
    if !ZSTD_isError(n) {
        let mut back = vec![0u8; src.len()];
        let d = ZSTD_decompress(&mut back, &out[..n]);
        assert!(!ZSTD_isError(d) && back == src, "corrupt frame");
    }
    // the context stays usable
    roundtrip_stream_end(&mut c, &text(5000));
}

// The estimates were simplified versions of upstream's and fell short of
// what the context needs, so a static context sized by them failed.
#[test]
fn static_contexts_sized_by_the_estimates_work() {
    let src = text(300_000);
    for level in [1, 3, 9] {
        let mut ws = vec![0u8; ZSTD_estimateCStreamSize(level)];
        let c = ZSTD_initStaticCStream(&mut ws).expect("static cstream");
        assert_eq!(ZSTD_initCStream(c, level), 0);
        roundtrip_stream_end(c, &src);
        let mut ws = vec![0u8; ZSTD_estimateCCtxSize(level)];
        let c = ZSTD_initStaticCCtx(&mut ws).expect("static cctx");
        let mut out = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compressCCtx(c, &mut out, &src, level);
        assert!(!ZSTD_isError(n), "level {level}: {}", ZSTD_getErrorName(n));
    }
}

// ------------------------------------------------------- dictionary builder

// Samples repeating the trainer's guard noise let `isIncluded` compare past
// the end of the buffer (upstream reads out of bounds).
#[test]
fn legacy_trainer_compare_stops_at_buffer_end() {
    let s: [u8; 526] = [3, 0, 2, 55, 1, 70, 12, 2, 2, 85, 139, 240, 30, 0, 2, 250, 1, 1, 144, 104, 2, 40, 62, 243, 0, 3, 2, 56, 3, 3, 3, 2, 1, 158, 184, 131, 88, 1, 3, 2, 0, 78, 19, 186, 0, 1, 162, 93, 3, 184, 245, 0, 41, 138, 164, 185, 226, 51, 247, 105, 221, 225, 137, 112, 5, 188, 15, 79, 183, 243, 110, 209, 14, 222, 95, 14, 142, 206, 31, 67, 216, 219, 31, 154, 88, 184, 178, 0, 3, 0, 2, 55, 1, 70, 12, 2, 2, 85, 139, 240, 30, 0, 2, 250, 1, 1, 144, 104, 2, 40, 62, 243, 0, 3, 2, 56, 3, 3, 3, 2, 1, 158, 184, 131, 88, 1, 3, 2, 0, 78, 19, 186, 0, 1, 162, 93, 3, 184, 245, 0, 41, 138, 164, 185, 226, 51, 247, 105, 221, 225, 137, 112, 5, 188, 15, 79, 183, 243, 110, 209, 14, 222, 95, 14, 142, 206, 31, 67, 216, 219, 31, 154, 88, 184, 178, 0, 2, 13, 1, 3, 182, 0, 0, 0, 239, 3, 0, 2, 55, 1, 70, 12, 2, 2, 85, 139, 240, 30, 0, 2, 250, 1, 1, 144, 104, 2, 40, 62, 243, 0, 3, 2, 56, 3, 3, 3, 2, 1, 158, 184, 131, 88, 1, 3, 2, 0, 78, 19, 186, 0, 1, 162, 93, 3, 184, 245, 0, 41, 138, 164, 185, 0, 2, 13, 1, 3, 182, 0, 0, 239, 3, 0, 2, 55, 1, 70, 184, 245, 0, 41, 138, 164, 185, 0, 2, 13, 1, 3, 182, 0, 0, 239, 3, 0, 2, 55, 1, 70, 12, 2, 2, 85, 139, 240, 30, 0, 2, 250, 1, 1, 144, 104, 2, 40, 62, 243, 0, 3, 2, 56, 3, 3, 3, 2, 1, 158, 184, 131, 88, 1, 3, 2, 0, 78, 19, 186, 0, 1, 162, 93, 3, 184, 245, 0, 41, 138, 164, 185, 226, 51, 247, 105, 221, 225, 137, 112, 5, 188, 15, 79, 183, 243, 110, 209, 14, 222, 95, 14, 142, 206, 31, 67, 216, 219, 31, 154, 88, 184, 178, 0, 2, 13, 1, 3, 182, 0, 0, 239, 3, 0, 2, 55, 1, 70, 12, 2, 2, 85, 139, 240, 30, 0, 2, 250, 1, 1, 144, 104, 2, 40, 62, 243, 0, 3, 2, 56, 3, 3, 3, 2, 1, 158, 184, 131, 88, 1, 3, 2, 0, 78, 19, 186, 0, 1, 162, 93, 3, 184, 245, 0, 41, 138, 164, 185, 226, 51, 247, 105, 221, 225, 137, 112, 5, 188, 15, 79, 183, 243, 110, 209, 14, 222, 95, 14, 142, 206, 31, 67, 216, 219, 31, 154, 88, 184, 178, 0, 2, 13, 1, 3, 182, 0, 0, 0, 239, 3, 0, 2, 55, 239, 3, 0, 2, 55, 1, 70, 12, 2, 2, 85, 139, 240, 30, 0, 2, 250, 1, 1, 144, 104, 2, 40, 62, 243, 0, 3, 2, 56, 3, 3, 3, 2, 1, 158, 184, 131, 88, 1, 3, 2, 0, 78, 19, 186, 0, 1, 162, 93, 3, 184, 245, 0, 41, 138, 164, 185];
    let mut dict = [0u8; 256];
    let p = ZDICT_legacy_params_t { selectivityLevel: 31, ..Default::default() };
    let _ = ZDICT_trainFromBuffer_legacy(&mut dict, 256, &s, &[s.len()], 1, p);
}

fn dict_corpus() -> (Vec<u8>, Vec<usize>) {
    let mut data = Vec::new();
    let mut sizes = Vec::new();
    for i in 0..200usize {
        let sample = format!(
            "{{\"id\": {i}, \"name\": \"user{}\", \"tags\": [\"alpha\", \"beta{}\"], \"score\": {}}}",
            i * 7 % 13,
            i % 5,
            i * 31 % 97
        );
        data.extend_from_slice(sample.as_bytes());
        sizes.push(sample.len());
    }
    (data, sizes)
}

// notificationLevel is a u32 stored into an int; 1 << 31 made the
// optimizers' child display level overflow.
#[test]
fn optimizers_accept_any_notification_level() {
    let (data, sizes) = dict_corpus();
    let n = sizes.len() as u32;
    let mut dict = vec![0u8; 4096];
    let zParams = ZDICT_params_t { notificationLevel: 1 << 31, ..Default::default() };
    let mut p = ZDICT_cover_params_t { k: 100, d: 8, steps: 1, zParams, ..Default::default() };
    let _ = ZDICT_optimizeTrainFromBuffer_cover(&mut dict, 4096, &data, &sizes, n, &mut p);
    let mut p = ZDICT_fastCover_params_t { k: 100, d: 8, steps: 1, zParams, ..Default::default() };
    let _ = ZDICT_optimizeTrainFromBuffer_fastCover(&mut dict, 4096, &data, &sizes, n, &mut p);
}

// Only the first dictContentSize bytes of customDictContent are the
// content (upstream builds the entropy statistics from those alone).
#[test]
fn finalize_dictionary_uses_only_the_given_content_size() {
    let (data, sizes) = dict_corpus();
    let n = sizes.len() as u32;
    let content = &data[..4000];
    let mut exact = vec![0u8; 2000];
    let mut longer = vec![0u8; 2000];
    let p = ZDICT_params_t::default();
    let a = ZDICT_finalizeDictionary(&mut exact, 2000, &content[..300], 300, &data, &sizes, n, p);
    let b = ZDICT_finalizeDictionary(&mut longer, 2000, content, 300, &data, &sizes, n, p);
    assert!(ZDICT_isError(a) == 0 && ZDICT_isError(b) == 0);
    assert_eq!(exact[..a], longer[..b]);
}

// A dictionary whose FSE tables give a match length zero frequency makes
// its cost equal the optimal parser's scale (upstream asserts below it).
#[test]
fn optimal_parser_with_zero_frequency_dictionary_symbol() {
    let dict = include_bytes!("fixtures/dict_opt_zero_freq_fse.bin");
    let src = include_bytes!("fixtures/dict_opt_zero_freq_fse_src.bin");
    let mut cctx = ZSTD_createCCtx().unwrap();
    assert_eq!(ZSTD_CCtx_loadDictionary(&mut cctx, dict), 0);
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, 22);
    let mut out = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut cctx, &mut out, src);
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
    let mut dctx = ZSTD_createDCtx();
    let mut back = vec![0u8; src.len()];
    let d = ZSTD_decompress_usingDict(&mut dctx, &mut back, &out[..n], dict);
    assert!(!ZSTD_isError(d) && back[..] == src[..]);
}

// ------------------------------------------------------------------ decoder

fn skewed_symbols(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            if (x >> 28) == 0 { (x >> 16) as u8 } else { b'A' + ((x >> 20) % 3) as u8 }
        })
        .collect()
}

fn compress_level(src: &[u8], level: i32, dict: &[u8]) -> Vec<u8> {
    use ZSTD_cParameter::*;
    let mut c = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut c, ZSTD_c_compressionLevel, level);
    ZSTD_CCtx_setParameter(&mut c, ZSTD_c_checksumFlag, 1);
    if !dict.is_empty() {
        assert_eq!(ZSTD_CCtx_loadDictionary(&mut c, dict), 0);
    }
    let mut out = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut c, &mut out, src);
    assert!(!ZSTD_isError(n));
    out.truncate(n);
    out
}

/// Streams `input` through `d` in `chunk`-sized input pieces and 4 KiB
/// outputs; returns everything decoded or the first error.
fn stream_decode(d: &mut ZSTD_DCtx, input: &[u8], chunk: usize) -> Result<Vec<u8>, String> {
    let mut decoded = Vec::new();
    let mut fed = 0;
    loop {
        let end = (fed + chunk).min(input.len());
        let piece = &input[..end];
        let mut ip = fed;
        let mut o = [0u8; 4096];
        let mut op = 0;
        let rc = ZSTD_decompressStream(d, &mut o, &mut op, piece, &mut ip);
        if ZSTD_isError(rc) {
            return Err(ZSTD_getErrorName(rc).to_string());
        }
        decoded.extend_from_slice(&o[..op]);
        fed = ip;
        if fed == input.len() && op == 0 {
            return Ok(decoded);
        }
    }
}

// The streaming decoder kept the previous frame's repeat offsets and entropy
// tables when it started the next frame without a dictionary.
#[test]
fn streaming_decodes_every_frame_of_a_concatenation() {
    for (n, level, seed) in [(5000, 19, 1), (5000, 19, 2), (5000, 19, 3), (200_000, 1, 4), (60_000, 3, 5), (20_000, 9, 6)] {
        let src = skewed_symbols(n, seed);
        let frame = compress_level(&src, level, &[]);
        let two = [frame.clone(), frame].concat();
        let want = [src.clone(), src].concat();
        for chunk in [two.len(), 1000, 7] {
            let mut d = ZSTD_createDCtx();
            assert_eq!(stream_decode(&mut d, &two, chunk).as_deref(), Ok(&want[..]),
                "n {n} level {level} chunk {chunk}");
        }
    }
}

// The same through a session reset between frames, with and without a
// persistent dictionary.
#[test]
fn streaming_after_session_reset_starts_a_clean_frame() {
    let dict: Vec<u8> = skewed_symbols(3000, 77);
    for use_dict in [false, true] {
        let d_bytes: &[u8] = if use_dict { &dict } else { &[] };
        let src = skewed_symbols(5000, 9);
        let frame = compress_level(&src, 19, d_bytes);
        let mut d = ZSTD_createDCtx();
        if use_dict {
            assert_eq!(ZSTD_DCtx_loadDictionary(&mut d, &dict), 0);
        }
        for _ in 0..3 {
            assert_eq!(stream_decode(&mut d, &frame, 1000).as_deref(), Ok(&src[..]), "dict {use_dict}");
            ZSTD_DCtx_reset(&mut d, ZSTD_DResetDirective::ZSTD_reset_session_only);
        }
    }
}

// Switching to magicless after ZSTD_decompressBegin leaves `expected` at the
// zstd1 prefix length, longer than a magicless header.
#[test]
fn bufferless_header_longer_than_magicless_header() {
    let mut d = ZSTD_createDCtx();
    assert_eq!(ZSTD_decompressBegin(&mut d), 0);
    ZSTD_DCtx_setParameter(&mut d, ZSTD_dParameter::ZSTD_d_format, 1);
    let mut dst = [0u8; 64];
    let rc = ZSTD_decompressContinue(&mut d, &mut dst, &[0x20, 0, 0, 0, 0]);
    assert!(ZSTD_isError(rc));
}

// ZSTD_initStaticCDict skipped the table-size limits other CDicts get: the
// tagged fast/dfast tables shifted by more than 32 bits (debug panic), and
// a row-matcher hashLog above the context's limit overflowed the copy.
#[test]
fn static_cdict_applies_table_size_limits() {
    use ZSTD_cParameter::*;
    let dict: Vec<u8> = (0..20_000u32).map(|i| (i * 7 % 251) as u8 ^ (i / 300) as u8).collect();
    for (strategy, hashLog, chainLog) in [(ZSTD_fast, 25, 6), (ZSTD_dfast, 16, 25), (ZSTD_dfast, 25, 16)] {
        let cps = ZSTD_compressionParameters {
            windowLog: 20, chainLog, hashLog, searchLog: 1, minMatch: 4, targetLength: 0, strategy,
        };
        let constrained = ZSTD_compressionParameters {
            hashLog: hashLog.min(24),
            chainLog: chainLog.min(24),
            ..cps
        };
        let needed = ZSTD_estimateCDictSize_advanced(
            dict.len(), constrained, ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
        );
        assert!(!ZSTD_isError(needed));
        let mut ws = vec![0u8; needed + 8];
        let off = ws.as_ptr().align_offset(8);
        let cdict = ZSTD_initStaticCDict(&mut ws[off..], &dict, ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy, ZSTD_dictContentType_e::ZSTD_dct_auto, cps).unwrap();
        for force in [1, 2] {
            let mut c = ZSTD_createCCtx().unwrap();
            ZSTD_CCtx_setParameter(&mut c, ZSTD_c_forceAttachDict, force);
            assert_eq!(ZSTD_CCtx_refCDict(&mut c, cdict), 0);
            let src = text(50_000);
            let mut out = vec![0u8; ZSTD_compressBound(src.len())];
            let n = ZSTD_compress2(&mut c, &mut out, &src);
            assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
            let mut back = vec![0u8; src.len()];
            let d = ZSTD_decompress_usingDict(&mut ZSTD_createDCtx(), &mut back, &out[..n], &dict);
            assert!(!ZSTD_isError(d) && back == src);
        }
    }
}
