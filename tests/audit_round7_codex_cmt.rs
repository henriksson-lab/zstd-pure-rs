//! Round 7 (compression, second Codex pass): allocations sized by
//! caller-controlled parameters must fail with `memory_allocation`, as
//! upstream's `malloc` failure does, instead of aborting the process.
//!
//! Each test re-runs itself in a child process whose address space is
//! limited (`ulimit -v`), so the large tables cannot be allocated there.
//! Linux only; skipped when `sh` is unavailable.

#![cfg(target_os = "linux")]

use std::process::Command;
use zstd_pure_rs::prelude::*;

const CHILD_ENV: &str = "ZSTD_PURE_RS_ALLOC_LIMIT_CHILD";
/// Address-space limit for the child, in KiB (1.5 GiB).
const LIMIT_KIB: u64 = 1536 * 1024;

/// Runs `body` in a child process with a limited address space; returns
/// whether this call was the child (which then ran `body`).
fn in_limited_child(test_name: &str, body: impl FnOnce()) {
    if std::env::var_os(CHILD_ENV).is_some() {
        body();
        return;
    }
    let exe = std::env::current_exe().expect("test binary path");
    let script = format!("ulimit -v {LIMIT_KIB} && exec \"$0\" \"$@\"");
    let output = match Command::new("sh")
        .arg("-c")
        .arg(script)
        .arg(exe)
        .args([test_name, "--exact", "--nocapture", "--test-threads=1"])
        .env(CHILD_ENV, "1")
        .output()
    {
        Ok(output) => output,
        Err(_) => return, // no shell: skip
    };
    assert!(
        output.status.success(),
        "{test_name} failed in the memory-limited child ({:?}):\n{}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    // The filter must have matched exactly one test.
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("1 passed"),
        "{test_name}: child did not run the test:\n{}",
        String::from_utf8_lossy(&output.stdout)
    );
}

fn assert_memory_allocation(rc: usize) {
    assert!(ERR_isError(rc), "expected an error, got {rc}");
    assert_eq!(ERR_getErrorName(rc), "Allocation error : not enough memory");
}

fn start_stream(cctx: &mut ZSTD_CCtx) -> usize {
    let src = vec![b'a'; 1000];
    let mut dst = vec![0u8; 4096];
    let (mut op, mut ip) = (0, 0);
    ZSTD_compressStream2(cctx, &mut dst, &mut op, &src, &mut ip, ZSTD_EndDirective::ZSTD_e_continue)
}

/// The context stays usable: a later frame with smaller tables round-trips.
fn assert_reusable(cctx: &mut ZSTD_CCtx) {
    let rc = ZSTD_CCtx_reset(cctx, ZSTD_ResetDirective::ZSTD_reset_session_and_parameters);
    assert!(!ERR_isError(rc));
    let src: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8 ^ (i / 1000) as u8).collect();
    let mut dst = vec![0u8; ZSTD_compressBound(src.len())];
    let size = ZSTD_compress2(cctx, &mut dst, &src);
    assert!(!ERR_isError(size), "{}", ERR_getErrorName(size));
    let mut out = vec![0u8; src.len()];
    assert_eq!(ZSTD_decompress(&mut out, &dst[..size]), src.len());
    assert!(out == src);
}

fn set(cctx: &mut ZSTD_CCtx, param: ZSTD_cParameter, value: i32) {
    let rc = ZSTD_CCtx_setParameter(cctx, param, value);
    assert!(!ERR_isError(rc), "{param:?}={value}: {}", ERR_getErrorName(rc));
}

/// Streaming input buffer of `windowSize + blockSize` (2 GiB with
/// windowLog 31).
#[cfg(target_pointer_width = "64")]
#[test]
fn stream_input_buffer_allocation_failure_returns_error() {
    in_limited_child("stream_input_buffer_allocation_failure_returns_error", || {
        let mut cctx = ZSTD_createCCtx().unwrap();
        set(&mut cctx, ZSTD_cParameter::ZSTD_c_windowLog, 31);
        assert_memory_allocation(start_stream(&mut cctx));
        assert_reusable(&mut cctx);
    });
}

/// Match-finder hash table of `4 << hashLog` bytes.
#[cfg(target_pointer_width = "64")]
#[test]
fn match_state_table_allocation_failure_returns_error() {
    in_limited_child("match_state_table_allocation_failure_returns_error", || {
        let mut cctx = ZSTD_createCCtx().unwrap();
        set(&mut cctx, ZSTD_cParameter::ZSTD_c_strategy, ZSTD_btlazy2 as i32);
        set(&mut cctx, ZSTD_cParameter::ZSTD_c_hashLog, 30);
        assert_memory_allocation(start_stream(&mut cctx));
        assert_reusable(&mut cctx);
    });
}

/// Long-distance-matching hash table of `8 << ldmHashLog` bytes.
#[cfg(target_pointer_width = "64")]
#[test]
fn ldm_table_allocation_failure_returns_error() {
    in_limited_child("ldm_table_allocation_failure_returns_error", || {
        let mut cctx = ZSTD_createCCtx().unwrap();
        set(&mut cctx, ZSTD_cParameter::ZSTD_c_enableLongDistanceMatching, 1);
        set(&mut cctx, ZSTD_cParameter::ZSTD_c_ldmHashLog, 30);
        assert_memory_allocation(start_stream(&mut cctx));
        assert_reusable(&mut cctx);
    });
}

/// A bufferless frame whose context reset fails cannot continue with the
/// previous frame's (smaller) tables: the context is left in the `created`
/// stage (upstream frees its workspace and would continue on freed memory).
#[cfg(target_pointer_width = "64")]
#[test]
fn failed_bufferless_reset_leaves_context_unusable() {
    in_limited_child("failed_bufferless_reset_leaves_context_unusable", || {
        let mut cctx = ZSTD_createCCtx().unwrap();
        let src = vec![b'x'; 5000];
        let mut dst = vec![0u8; ZSTD_compressBound(src.len()) + 64];
        assert!(!ERR_isError(ZSTD_compressBegin(&mut cctx, 1)));
        assert!(!ERR_isError(ZSTD_compressContinue(&mut cctx, &mut dst, &src)));
        let mut params = ZSTD_getParams(19, ZSTD_CONTENTSIZE_UNKNOWN, 0);
        params.cParams.strategy = ZSTD_btlazy2;
        params.cParams.hashLog = 30;
        assert_memory_allocation(ZSTD_compressBegin_advanced(
            &mut cctx,
            &[],
            params,
            ZSTD_CONTENTSIZE_UNKNOWN,
        ));
        let rc = ZSTD_compressContinue(&mut cctx, &mut dst, &src);
        assert_eq!(
            ERR_getErrorName(rc),
            "Operation not authorized at current processing stage"
        );
        assert_reusable(&mut cctx);
    });
}

/// CDict tables (`4 << hashLog` + `4 << chainLog` bytes; a large dictionary
/// keeps the adjusted logs at 30): upstream's `ZSTD_createCDict_advanced`
/// returns NULL.
#[cfg(target_pointer_width = "64")]
#[test]
fn cdict_table_allocation_failure_returns_none() {
    in_limited_child("cdict_table_allocation_failure_returns_none", || {
        let mut cparams = ZSTD_getCParams(19, 0, 0);
        cparams.strategy = ZSTD_btlazy2;
        cparams.windowLog = 30;
        cparams.hashLog = 30;
        cparams.chainLog = 30;
        let dict = vec![b'd'; 256 << 20];
        let cdict = ZSTD_createCDict_advanced(
            &dict,
            ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
            ZSTD_dictContentType_e::ZSTD_dct_rawContent,
            cparams,
        );
        assert!(cdict.is_none());
    });
}

/// Multi-threaded round buffer: with LDM it holds a window of
/// `1 << windowLog` bytes plus the jobs.
#[cfg(all(feature = "mt", target_pointer_width = "64"))]
#[test]
fn mt_round_buffer_allocation_failure_returns_error() {
    in_limited_child("mt_round_buffer_allocation_failure_returns_error", || {
        let mut cctx = ZSTD_createCCtx().unwrap();
        set(&mut cctx, ZSTD_cParameter::ZSTD_c_nbWorkers, 2);
        set(&mut cctx, ZSTD_cParameter::ZSTD_c_enableLongDistanceMatching, 1);
        set(&mut cctx, ZSTD_cParameter::ZSTD_c_windowLog, 31);
        set(&mut cctx, ZSTD_cParameter::ZSTD_c_jobSize, 1 << 20);
        assert_memory_allocation(start_stream(&mut cctx));
    });
}

/// Multi-threaded serial LDM state (`ZSTDMT_serialState_reset`).
#[cfg(all(feature = "mt", target_pointer_width = "64"))]
#[test]
fn mt_ldm_table_allocation_failure_returns_error() {
    in_limited_child("mt_ldm_table_allocation_failure_returns_error", || {
        let mut cctx = ZSTD_createCCtx().unwrap();
        set(&mut cctx, ZSTD_cParameter::ZSTD_c_nbWorkers, 2);
        set(&mut cctx, ZSTD_cParameter::ZSTD_c_enableLongDistanceMatching, 1);
        set(&mut cctx, ZSTD_cParameter::ZSTD_c_ldmHashLog, 30);
        set(&mut cctx, ZSTD_cParameter::ZSTD_c_jobSize, 1 << 20);
        assert_memory_allocation(start_stream(&mut cctx));
    });
}
