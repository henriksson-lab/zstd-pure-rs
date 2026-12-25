//! Audit round 10: multi-threaded compression concurrency.
//!
//! The tests are small so they also run under Miri, which explores thread
//! interleavings (`MIRIFLAGS="-Zmiri-ignore-leaks -Zmiri-many-seeds=0..8"
//! cargo +nightly miri test --features mt --test audit_round10_mt`), and
//! under ThreadSanitizer.
#![cfg(feature = "mt")]

use std::sync::Arc;
use zstd_pure_rs::prelude::*;
use ZSTD_cParameter::*;

fn corpus(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed | 1;
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let len = (x >> 24) as usize % 48 + 3;
        if x & 3 == 0 && v.len() > 512 {
            let from = v.len() - 512 + (x >> 8) as usize % 256;
            for i in 0..len {
                let b = v[from + i];
                v.push(b);
            }
        } else {
            v.extend((0..len).map(|i| b"multi-threaded zstd "[(i + (x as usize >> 5)) % 20]));
        }
    }
    v.truncate(n);
    v
}

fn setup(c: &mut ZSTD_CCtx, workers: i32) {
    for (p, v) in [
        (ZSTD_c_compressionLevel, 1),
        (ZSTD_c_nbWorkers, workers),
        (ZSTD_c_windowLog, 10),
        (ZSTD_c_checksumFlag, 1),
    ] {
        assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(c, p, v)));
    }
}

/// Feeds `src` in `chunk`-byte steps, flushing each (one small job per
/// step, size unknown so the frame stays multi-threaded), then ends.
fn flushed_stream(c: &mut ZSTD_CCtx, src: &[u8], chunk: usize) -> Vec<u8> {
    let mut dst = vec![0u8; ZSTD_compressBound(src.len()) + 256];
    let (mut ip, mut op) = (0usize, 0usize);
    let mut end = 0;
    while end < src.len() {
        end = (end + chunk).min(src.len());
        let mode = if end == src.len() {
            ZSTD_EndDirective::ZSTD_e_end
        } else {
            ZSTD_EndDirective::ZSTD_e_flush
        };
        loop {
            let r = ZSTD_compressStream2(c, &mut dst, &mut op, &src[..end], &mut ip, mode);
            assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
            if r == 0 && ip == end {
                break;
            }
        }
    }
    dst.truncate(op);
    dst
}

fn decompress(frame: &[u8], n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n + 1];
    let r = ZSTD_decompress(&mut out, frame);
    assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
    out.truncate(r);
    out
}

#[test]
fn mt_types_are_send_and_pools_are_sync() {
    fn send<T: Send>() {}
    fn sync<T: Sync>() {}
    send::<ZSTD_CCtx>();
    send::<Box<ZSTD_CCtx>>();
    send::<ZSTD_CDict>();
    send::<ZSTD_DCtx>();
    send::<ZSTD_threadPool>();
    sync::<ZSTD_threadPool>();
    sync::<ZSTD_CDict>();
}

/// A context with jobs in flight moves to another thread, which finishes
/// the frame; the frame equals one made on a single thread.
#[test]
fn mt_context_moves_between_threads_mid_frame() {
    let src = corpus(4000, 3);
    let reference = {
        let mut c = ZSTD_createCCtx().unwrap();
        setup(&mut c, 2);
        flushed_stream(&mut c, &src, 1000)
    };
    assert_eq!(decompress(&reference, src.len()), src);

    let mut c = ZSTD_createCCtx().unwrap();
    setup(&mut c, 2);
    let mut dst = vec![0u8; ZSTD_compressBound(src.len()) + 256];
    let (mut ip, mut op) = (0usize, 0usize);
    // Two flushed jobs; the output buffer is too small to drain them, so a
    // job can still be running when the context changes threads.
    for end in [1000, 2000] {
        let r = ZSTD_compressStream2(
            &mut c,
            &mut dst[..op + 8],
            &mut op,
            &src[..end],
            &mut ip,
            ZSTD_EndDirective::ZSTD_e_flush,
        );
        assert!(!ZSTD_isError(r));
    }
    let src2 = src.clone();
    let (frame, c) = std::thread::spawn(move || {
        let mut end = ip;
        loop {
            end = (end + 1000).min(src2.len());
            let mode = if end == src2.len() {
                ZSTD_EndDirective::ZSTD_e_end
            } else {
                ZSTD_EndDirective::ZSTD_e_flush
            };
            loop {
                let r =
                    ZSTD_compressStream2(&mut c, &mut dst, &mut op, &src2[..end], &mut ip, mode);
                assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
                if r == 0 && ip == end {
                    break;
                }
            }
            if end == src2.len() {
                break;
            }
        }
        dst.truncate(op);
        (dst, c)
    })
    .join()
    .unwrap();
    assert_eq!(frame, reference);
    // And back: the context is reused on the first thread.
    let mut c = c;
    assert_eq!(flushed_stream(&mut c, &src, 1000), reference);
}

/// Two contexts on two threads share one single-thread native pool, two
/// more share a single-thread rayon pool; each frame equals a lone
/// context's frame.
#[test]
fn mt_contexts_share_pools_across_threads() {
    let src = Arc::new(corpus(3000, 5));
    let reference = {
        let mut c = ZSTD_createCCtx().unwrap();
        setup(&mut c, 2);
        flushed_stream(&mut c, &src, 1000)
    };
    let native = ZSTD_createThreadPool(1).unwrap();
    let rayon = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap(),
    );
    let contexts: Vec<_> = (0..4)
        .map(|t| {
            let mut c = ZSTD_createCCtx().unwrap();
            setup(&mut c, 2);
            if t % 2 == 0 {
                assert_eq!(ZSTD_CCtx_refThreadPool(&mut c, Some(&native)), 0);
            } else {
                assert_eq!(ZSTD_CCtx_refRayonThreadPool(&mut c, Some(&rayon)), 0);
            }
            c
        })
        .collect();
    // Only the contexts retain the pools when compression starts.
    drop(native);
    drop(rayon);
    let threads: Vec<_> = contexts
        .into_iter()
        .map(|mut c| {
            let src = src.clone();
            std::thread::spawn(move || flushed_stream(&mut c, &src, 1000))
        })
        .collect();
    for t in threads {
        assert_eq!(t.join().unwrap(), reference);
    }
}

/// Jobs in flight when the frame is abandoned (session reset), the pool
/// detached, or the context dropped (also on another thread, and with the
/// last handle of its shared pool).
#[test]
fn mt_reset_detach_and_drop_with_jobs_in_flight() {
    let src = corpus(3000, 9);
    let reference = {
        let mut c = ZSTD_createCCtx().unwrap();
        setup(&mut c, 2);
        flushed_stream(&mut c, &src, 1000)
    };
    let start = |c: &mut ZSTD_CCtx| {
        let mut dst = vec![0u8; 16];
        let (mut ip, mut op) = (0usize, 0usize);
        for end in [1000, 2000] {
            let r = ZSTD_compressStream2(
                c,
                &mut dst,
                &mut op,
                &src[..end],
                &mut ip,
                ZSTD_EndDirective::ZSTD_e_flush,
            );
            assert!(!ZSTD_isError(r));
        }
    };
    let pool = ZSTD_createThreadPool(1).unwrap();
    let mut c = ZSTD_createCCtx().unwrap();
    setup(&mut c, 2);
    assert_eq!(ZSTD_CCtx_refThreadPool(&mut c, Some(&pool)), 0);
    start(&mut c);
    // Not in the init stage: the pool cannot be swapped mid-frame.
    assert!(ZSTD_isError(ZSTD_CCtx_refThreadPool(&mut c, None)));
    assert_eq!(
        ZSTD_CCtx_reset(&mut c, ZSTD_ResetDirective::ZSTD_reset_session_only),
        0
    );
    assert_eq!(ZSTD_CCtx_refThreadPool(&mut c, None), 0);
    drop(pool);
    assert_eq!(flushed_stream(&mut c, &src, 1000), reference);
    start(&mut c);
    std::thread::spawn(move || drop(c)).join().unwrap();

    // Dropping the context drops the last handle of its shared pool.
    let pool = ZSTD_createThreadPool(1).unwrap();
    let mut c = ZSTD_createCCtx().unwrap();
    setup(&mut c, 2);
    assert_eq!(ZSTD_CCtx_refThreadPool(&mut c, Some(&pool)), 0);
    ZSTD_freeThreadPool(Some(pool));
    start(&mut c);
    drop(c);
}

/// A context whose jobs wait in the queue of a one-thread rayon pool is
/// finished on that pool's only thread: the join must run the queued jobs
/// there instead of blocking the thread they need (it hung before).
#[test]
fn mt_rayon_join_from_the_pool_thread_runs_queued_jobs() {
    use std::sync::mpsc;
    use std::time::Duration;
    let src = corpus(3000, 13);
    let reference = {
        let mut c = ZSTD_createCCtx().unwrap();
        setup(&mut c, 2);
        let mut dst = vec![0u8; ZSTD_compressBound(src.len()) + 256];
        let (mut ip, mut op) = (0usize, 0usize);
        let r = ZSTD_compressStream2(
            &mut c,
            &mut dst,
            &mut op,
            &src[..1000],
            &mut ip,
            ZSTD_EndDirective::ZSTD_e_flush,
        );
        assert!(!ZSTD_isError(r));
        loop {
            let r = ZSTD_compressStream2(
                &mut c,
                &mut dst,
                &mut op,
                &src,
                &mut ip,
                ZSTD_EndDirective::ZSTD_e_end,
            );
            assert!(!ZSTD_isError(r));
            if r == 0 {
                break;
            }
        }
        dst.truncate(op);
        dst
    };
    assert_eq!(decompress(&reference, src.len()), src);
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap(),
    );
    let (to_pool, from_main) = mpsc::channel::<(Box<ZSTD_CCtx>, usize)>();
    let (done, result) = mpsc::channel::<Vec<u8>>();
    // Occupy the pool's only thread until the context arrives.
    let src2 = src.clone();
    pool.spawn(move || {
        let (mut c, mut ip) = from_main.recv().unwrap();
        let mut dst = vec![0u8; ZSTD_compressBound(src2.len()) + 256];
        let mut op = 0;
        loop {
            let r = ZSTD_compressStream2(
                &mut c,
                &mut dst,
                &mut op,
                &src2,
                &mut ip,
                ZSTD_EndDirective::ZSTD_e_end,
            );
            assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
            if r == 0 {
                break;
            }
        }
        dst.truncate(op);
        let _ = done.send(dst);
    });
    let mut c = ZSTD_createCCtx().unwrap();
    setup(&mut c, 2);
    assert_eq!(ZSTD_CCtx_refRayonThreadPool(&mut c, Some(&pool)), 0);
    // Queue a job without waiting for it (no room for output).
    let (mut ip, mut op) = (0usize, 0usize);
    let r = ZSTD_compressStream2(
        &mut c,
        &mut [],
        &mut op,
        &src[..1000],
        &mut ip,
        ZSTD_EndDirective::ZSTD_e_flush,
    );
    assert!(!ZSTD_isError(r) && ip == 1000 && op == 0);
    to_pool.send((c, ip)).unwrap();
    let frame = result
        .recv_timeout(Duration::from_secs(60))
        .expect("join on the pool thread hung");
    assert_eq!(frame, reference);
}
