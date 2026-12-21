//! Regressions for the seventh audit: multi-threaded compression
//! (concurrency, shared pools, context lifecycle) and the dictionary
//! trainers (differential against upstream C).
#![allow(non_snake_case)]
use zstd_pure_rs::prelude::*;

#[cfg(feature = "mt")]
#[test]
fn mt_rejects_mismatched_pledges_across_jobs() {
    const JOB_SIZE: usize = 512 * 1024;
    let src = vec![b'x'; 3 * JOB_SIZE];
    let mut dst = vec![0; ZSTD_compressBound(src.len())];
    let mut cctx = ZSTD_createCCtx().unwrap();
    mt::setup(&mut cctx, 3, 2, JOB_SIZE as i32);

    for pledge in [src.len() - 1, src.len() + 1] {
        // A rejected pledge does not reset the session (upstream 7ecc5bea9).
        assert_eq!(ZSTD_CCtx_reset(&mut cctx, ZSTD_ResetDirective::ZSTD_reset_session_only), 0);
        assert_eq!(ZSTD_CCtx_setPledgedSrcSize(&mut cctx, pledge as u64), 0);
        let (mut ip, mut op) = (0, 0);
        let rc = ZSTD_compressStream2(
            &mut cctx,
            &mut dst,
            &mut op,
            &src[..JOB_SIZE],
            &mut ip,
            ZSTD_EndDirective::ZSTD_e_continue,
        );
        assert!(!ZSTD_isError(rc));
        assert_eq!(ip, JOB_SIZE);
        let rc = ZSTD_compressStream2(
            &mut cctx, &mut dst, &mut op, &src, &mut ip, ZSTD_EndDirective::ZSTD_e_end,
        );
        assert_eq!(ZSTD_getErrorCode(rc), ErrorCode::SrcSizeWrong);
    }

    let size = ZSTD_compress2(&mut cctx, &mut dst, &src);
    assert!(!ZSTD_isError(size));
    assert_eq!(mt::decompress(&dst[..size], src.len()), src);
}

#[cfg(feature = "mt")]
mod mt {
    use super::*;

    /// Deterministic mixed corpus: source text, noise and runs.
    pub fn corpus(n: usize, seed: u64) -> Vec<u8> {
        let text = &source_like_text()[..];
        let mut x = seed | 1;
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let len = (x % 50_000) as usize + 1;
            match x % 4 {
                0 => v.extend((0..len).map(|i| (x >> (i % 56)) as u8)),
                1 => v.resize(v.len() + len, x as u8),
                _ => {
                    let s = (x >> 8) as usize % (text.len() - len.min(text.len() - 1));
                    v.extend_from_slice(&text[s..(s + len).min(text.len())]);
                }
            }
        }
        v.truncate(n);
        v
    }

    /// Deterministic source-like text (no file reads, so Miri can run it).
    fn source_like_text() -> Vec<u8> {
        const WORDS: [&str; 16] = [
            "static ", "size_t ", "const ", "BYTE* ", "ip", "op", " = ", "+= ", "if (", ") {\n", "}\n",
            "return ", "ZSTD_", "matchLength", ";\n    ", "/* window */ ",
        ];
        let mut x: u32 = 0x9e37_79b9;
        let mut v = Vec::with_capacity(368_000);
        while v.len() < 368_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            v.extend_from_slice(WORDS[(x & 15) as usize].as_bytes());
            if x & 0x300 == 0 {
                v.extend_from_slice(format!("{}", x >> 20).as_bytes());
            }
        }
        v
    }

    pub fn decompress(frame: &[u8], n: usize) -> Vec<u8> {
        let mut out = vec![0u8; n + 1];
        let r = ZSTD_decompress(&mut out, frame);
        assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
        out.truncate(r);
        out
    }

    pub fn setup(cctx: &mut ZSTD_CCtx, level: i32, workers: i32, job: i32) {
        use ZSTD_cParameter::*;
        for (p, v) in [(ZSTD_c_compressionLevel, level), (ZSTD_c_nbWorkers, workers), (ZSTD_c_jobSize, job)] {
            assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(cctx, p, v)));
        }
    }

    /// Streams `src` with `ZSTD_e_continue` chunks of `chunk` bytes, then ends.
    pub fn stream(cctx: &mut ZSTD_CCtx, src: &[u8], chunk: usize) -> Vec<u8> {
        let mut dst = vec![0u8; ZSTD_compressBound(src.len()) + 64];
        let (mut ip, mut op, mut avail) = (0usize, 0usize, 0usize);
        loop {
            avail = (avail + chunk).min(src.len());
            let end = avail == src.len();
            let mode = if end { ZSTD_EndDirective::ZSTD_e_end } else { ZSTD_EndDirective::ZSTD_e_continue };
            let r = ZSTD_compressStream2(cctx, &mut dst, &mut op, &src[..avail], &mut ip, mode);
            assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
            if end && r == 0 && ip == src.len() {
                break;
            }
        }
        dst.truncate(op);
        dst
    }

    pub fn one_shot(level: i32, workers: i32, src: &[u8]) -> Vec<u8> {
        let mut c = ZSTD_createCCtx().unwrap();
        setup(&mut c, level, workers, 512 * 1024);
        let mut dst = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress2(&mut c, &mut dst, src);
        assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
        dst.truncate(n);
        dst
    }
}

/// Several contexts compress at once on their own threads, some sharing one
/// native pool with fewer threads than workers; every frame equals the
/// frame a lone context produces.
#[cfg(feature = "mt")]
#[test]
fn mt_concurrent_contexts_and_shared_pools_match_lone_context() {
    use mt::*;
    let src = std::sync::Arc::new(corpus(2_300_000, 7));
    let reference = one_shot(3, 3, &src);
    assert_eq!(decompress(&reference, src.len()), *src);
    let pool = std::sync::Arc::new(ZSTD_createThreadPool(1).unwrap());
    let rayon = std::sync::Arc::new(rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap());
    let threads: Vec<_> = (0..6)
        .map(|t| {
            let (src, pool, rayon) = (src.clone(), pool.clone(), rayon.clone());
            std::thread::spawn(move || {
                let mut c = ZSTD_createCCtx().unwrap();
                setup(&mut c, 3, 3, 512 * 1024);
                match t % 3 {
                    0 => {}
                    1 => assert_eq!(ZSTD_CCtx_refThreadPool(&mut c, Some(&**pool)), 0),
                    _ => assert_eq!(ZSTD_CCtx_refRayonThreadPool(&mut c, Some(&rayon)), 0),
                }
                let mut dst = vec![0u8; ZSTD_compressBound(src.len())];
                let n = ZSTD_compress2(&mut c, &mut dst, &src);
                assert!(!ZSTD_isError(n));
                dst.truncate(n);
                dst
            })
        })
        .collect();
    for t in threads {
        assert_eq!(t.join().unwrap(), reference);
    }
    // From a thread of the one-thread rayon pool the context compresses with.
    let inside = rayon.install(|| {
        let mut c = ZSTD_createCCtx().unwrap();
        setup(&mut c, 3, 3, 512 * 1024);
        assert_eq!(ZSTD_CCtx_refRayonThreadPool(&mut c, Some(&rayon)), 0);
        stream(&mut c, &src, 400_000)
    });
    assert_eq!(decompress(&inside, src.len()), *src);
}

/// One context: worker count changed between frames, frames abandoned
/// mid-stream (session reset, pool swap), and a context dropped while its
/// jobs run. Each completed frame equals a fresh context's frame.
#[cfg(feature = "mt")]
#[test]
fn mt_context_lifecycle_between_and_during_frames() {
    use mt::*;
    let src = corpus(1_700_000, 11);
    let pool = ZSTD_createThreadPool(2).unwrap();
    let mut c = ZSTD_createCCtx().unwrap();
    for workers in [1, 4, 2, 0, 3] {
        setup(&mut c, 1, workers, 512 * 1024);
        let mut fresh = ZSTD_createCCtx().unwrap();
        setup(&mut fresh, 1, workers, 512 * 1024);
        let expect = stream(&mut fresh, &src, 300_000);
        // Start a frame and abandon it with jobs in flight.
        let mut dst = vec![0u8; 1 << 16];
        let (mut ip, mut op) = (0, 0);
        let r = ZSTD_compressStream2(&mut c, &mut dst, &mut op, &src[..1_200_000], &mut ip, ZSTD_EndDirective::ZSTD_e_continue);
        assert!(!ZSTD_isError(r));
        assert_eq!(ZSTD_CCtx_reset(&mut c, ZSTD_ResetDirective::ZSTD_reset_session_only), 0);
        // Swap the pool while the abandoned jobs may still run.
        assert_eq!(ZSTD_CCtx_refThreadPool(&mut c, if workers % 2 == 0 { Some(&*pool) } else { None }), 0);
        assert_eq!(stream(&mut c, &src, 300_000), expect);
        assert_eq!(decompress(&expect, src.len()), src);
    }
    // Drop contexts mid-frame (jobs running or queued on a shared pool).
    for workers in [1, 4] {
        let mut d = ZSTD_createCCtx().unwrap();
        setup(&mut d, 3, workers, 512 * 1024);
        assert_eq!(ZSTD_CCtx_refThreadPool(&mut d, Some(&*pool)), 0);
        let mut dst = vec![0u8; 100];
        let (mut ip, mut op) = (0, 0);
        let r = ZSTD_compressStream2(&mut d, &mut dst, &mut op, &src, &mut ip, ZSTD_EndDirective::ZSTD_e_flush);
        assert!(!ZSTD_isError(r));
        drop(d);
    }
    drop(pool);
}

fn json_samples() -> (Vec<u8>, Vec<usize>) {
    let mut data = Vec::new();
    let mut sizes = Vec::new();
    for i in 0..200usize {
        let s = format!(
            "{{\"id\": {i}, \"name\": \"user{}\", \"tags\": [\"alpha\", \"beta{}\"], \"score\": {}}}",
            i * 7 % 13,
            i % 5,
            i * 31 % 97
        );
        data.extend_from_slice(s.as_bytes());
        sizes.push(s.len());
    }
    (data, sizes)
}

/// The optimizers check their parameters in upstream's order: a `k` larger
/// than the capacity no longer pre-empts upstream's own errors (expected
/// codes are upstream's for the same calls), and `k = u32::MAX` still
/// terminates.
#[test]
fn dict_optimizers_report_upstream_errors_for_large_k() {
    let (data, sizes) = json_samples();
    let nb = sizes.len() as u32;
    for (cap, k, expect) in [
        (100usize, 200u32, ErrorCode::DstSizeTooSmall),
        (1000, 1024, ErrorCode::Generic),
        (1000, u32::MAX, ErrorCode::Generic),
    ] {
        let mut dict = vec![0u8; cap];
        let mut p = ZDICT_cover_params_t { k, d: 8, steps: 1, nbThreads: 1, ..Default::default() };
        let r = ZDICT_optimizeTrainFromBuffer_cover(&mut dict, cap, &data, &sizes, nb, &mut p);
        assert_eq!(ZSTD_getErrorCode(r), expect, "cover cap {cap} k {k}");
        let mut p = ZDICT_fastCover_params_t { k, d: 8, steps: 1, nbThreads: 1, ..Default::default() };
        let r = ZDICT_optimizeTrainFromBuffer_fastCover(&mut dict, cap, &data, &sizes, nb, &mut p);
        assert_eq!(ZSTD_getErrorCode(r), expect, "fastCover cap {cap} k {k}");
    }
    // f beyond FASTCOVER_MAX_F is still refused before its 2^f table.
    let mut dict = vec![0u8; 4096];
    let mut p = ZDICT_fastCover_params_t { d: 8, f: 40, steps: 1, nbThreads: 1, ..Default::default() };
    let r = ZDICT_optimizeTrainFromBuffer_fastCover(&mut dict, 4096, &data, &sizes, nb, &mut p);
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::ParameterOutOfBound);
}

/// Small enough for Miri (`cargo +nightly miri test --features mt --test
/// audit_round7_mtdict mt_small`): a stream with unknown size runs on the
/// workers, flushing small jobs with a raw prefix, LDM and a checksum,
/// then a context dropped with jobs in flight.
#[cfg(feature = "mt")]
#[test]
fn mt_small_flushed_stream_roundtrips() {
    use mt::*;
    use ZSTD_cParameter::*;
    let src = corpus(6000, 3);
    let prefix = corpus(700, 5);
    let mut c = ZSTD_createCCtx().unwrap();
    for (p, v) in [
        (ZSTD_c_compressionLevel, 1),
        (ZSTD_c_nbWorkers, 2),
        (ZSTD_c_windowLog, 10),
        (ZSTD_c_enableLongDistanceMatching, 1),
        (ZSTD_c_checksumFlag, 1),
    ] {
        assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut c, p, v)));
    }
    assert_eq!(ZSTD_CCtx_refPrefix(&mut c, &prefix), 0);
    let mut dst = vec![0u8; ZSTD_compressBound(src.len()) + 64];
    let (mut ip, mut op) = (0, 0);
    for end in (1500..=src.len()).step_by(1500) {
        let mode = if end == src.len() { ZSTD_EndDirective::ZSTD_e_end } else { ZSTD_EndDirective::ZSTD_e_flush };
        loop {
            let r = ZSTD_compressStream2(&mut c, &mut dst, &mut op, &src[..end], &mut ip, mode);
            assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
            if r == 0 {
                break;
            }
        }
    }
    let mut d = ZSTD_createDCtx();
    assert_eq!(ZSTD_DCtx_refPrefix(&mut d, &prefix), 0);
    let mut back = vec![0u8; src.len()];
    let (mut dp, mut sp) = (0, 0);
    let r = ZSTD_decompressStream(&mut d, &mut back, &mut dp, &dst[..op], &mut sp);
    assert_eq!(r, 0);
    assert_eq!(back, src);
    // Jobs in flight when the context goes away.
    let (mut ip, mut op) = (0, 0);
    let r = ZSTD_compressStream2(&mut c, &mut dst[..20], &mut op, &src, &mut ip, ZSTD_EndDirective::ZSTD_e_flush);
    assert!(!ZSTD_isError(r));
    drop(c);
}
