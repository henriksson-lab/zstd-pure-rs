//! Public-interface lifetime and input-validation regressions.
#![cfg(feature = "mt")]
use zstd_pure_rs::prelude::*;

#[cfg(feature = "mt")]
fn compress_after_pool_attachment(mut cctx: Box<ZSTD_CCtx>) {
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(
        &mut cctx,
        ZSTD_cParameter::ZSTD_c_nbWorkers,
        2,
    )));
    // Exceed the threshold below which the one-shot path disables MT.
    let src = b"safe callers can release their pool handles ".repeat(20_000);
    let mut compressed = vec![0; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut cctx, &mut compressed, &src);
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
    let mut decoded = vec![0; src.len()];
    assert_eq!(ZSTD_decompress(&mut decoded, &compressed[..n]), src.len());
    assert_eq!(decoded, src);
}

#[cfg(feature = "mt")]
#[test]
fn attached_native_pool_survives_caller_handle_and_original_context() {
    let mut cctx = ZSTD_createCCtx().unwrap();
    let pool = ZSTD_createThreadPool(2).unwrap();
    assert_eq!(ZSTD_CCtx_refThreadPool(&mut cctx, Some(&pool)), 0);
    let cloned = Box::new((*cctx).clone());
    drop(cctx);
    ZSTD_freeThreadPool(Some(pool));
    compress_after_pool_attachment(cloned);
}

#[cfg(feature = "mt")]
#[test]
fn attached_rayon_pool_survives_caller_handle_and_original_context() {
    let mut cctx = ZSTD_createCCtx().unwrap();
    let pool = std::sync::Arc::new(
        rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap(),
    );
    let weak = std::sync::Arc::downgrade(&pool);
    assert_eq!(ZSTD_CCtx_refRayonThreadPool(&mut cctx, Some(&pool)), 0);
    let cloned = Box::new((*cctx).clone());
    drop(cctx);
    drop(pool);
    assert!(weak.upgrade().is_some(), "attachment must retain pool ownership");
    compress_after_pool_attachment(cloned);
    assert!(weak.upgrade().is_none(), "dropping contexts must release the pool");
}

#[cfg(feature = "mt")]
#[test]
fn dropping_context_waits_for_jobs_on_shared_pool() {
    use std::sync::{mpsc, Arc};
    use std::time::Duration;

    let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap());
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    pool.spawn(move || {
        started_tx.send(()).unwrap();
        release_rx.recv().unwrap();
    });
    started_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    let mut cctx = ZSTD_createCCtx().unwrap();
    assert_eq!(ZSTD_CCtx_refRayonThreadPool(&mut cctx, Some(&pool)), 0);
    for (param, value) in [
        (ZSTD_cParameter::ZSTD_c_nbWorkers, 1),
        (ZSTD_cParameter::ZSTD_c_jobSize, 512 * 1024),
        (ZSTD_cParameter::ZSTD_c_overlapLog, 1),
    ] {
        assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, param, value)));
    }
    let src = vec![42; 512 * 1024 + 1];
    let mut output = vec![0; ZSTD_compressBound(src.len())];
    let (mut ip, mut op) = (0, 0);
    let rc = ZSTD_compressStream2(
        &mut cctx, &mut output, &mut op, &src, &mut ip,
        ZSTD_EndDirective::ZSTD_e_continue,
    );
    // Release the blocked worker even if the assertions below fail.
    let (dropped_tx, dropped_rx) = mpsc::channel();
    let dropping = std::thread::spawn(move || {
        drop(cctx);
        dropped_tx.send(()).unwrap();
    });
    let returned_early = dropped_rx.recv_timeout(Duration::from_millis(100)).is_ok();
    release_tx.send(()).unwrap();
    dropping.join().unwrap();
    assert!(!ZSTD_isError(rc), "{}", ZSTD_getErrorName(rc));
    assert!(ip > 0, "no input consumed, so no job was queued");
    assert!(!returned_early, "context freed storage while a queued job still borrowed it");
}

#[cfg(feature = "mt")]
#[test]
fn growing_worker_count_between_frames_joins_running_jobs() {
    // Growing the job table used to discard the receivers of running
    // jobs, so nothing waited for them before their buffers were reused.
    let mut x = 1u32;
    let src: Vec<u8> = (0..4usize << 20)
        .map(|i| {
            x = x.wrapping_mul(1103515245).wrapping_add(12345);
            if i % 7 == 0 { (x >> 16) as u8 } else { b'a' + (i % 13) as u8 }
        })
        .collect();
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut out = vec![0u8; ZSTD_compressBound(src.len())];
    for round in 0..6 {
        ZSTD_CCtx_reset(&mut cctx, ZSTD_ResetDirective::ZSTD_reset_session_only);
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_nbWorkers, 2 + round);
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, 3);
        let (mut ip, mut op) = (0, 0);
        let rc = ZSTD_compressStream2(
            &mut cctx, &mut out, &mut op, &src, &mut ip,
            ZSTD_EndDirective::ZSTD_e_continue,
        );
        assert!(!ZSTD_isError(rc), "{}", ZSTD_getErrorName(rc));
    }
    // Finish the last frame and check it.
    ZSTD_CCtx_reset(&mut cctx, ZSTD_ResetDirective::ZSTD_reset_session_only);
    let n = ZSTD_compress2(&mut cctx, &mut out, &src);
    assert!(!ZSTD_isError(n));
    let mut decoded = vec![0; src.len()];
    assert_eq!(ZSTD_decompress(&mut decoded, &out[..n]), src.len());
    assert_eq!(decoded, src);
}
