//! The CLI must not deadlock with a caller that writes all of stdin
//! before reading stdout when the pipes are small (Linux can hand out
//! 4 KB pipe buffers under memory pressure). Upstream reads its input in
//! whole `ZSTD_DStreamInSize()` jobs (`fread` fills each one), so an
//! input smaller than one job is read completely before any output is
//! written. The CLI used to read only what one `read()` returned and
//! write the decoded data straight away, which blocked on a full stdout
//! pipe while the caller was still blocked writing stdin.

#![cfg(all(feature = "cli", target_os = "linux"))]

use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::{FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use zstd_pure_rs::prelude::{ZSTD_compress, ZSTD_compressBound};

extern "C" {
    fn pipe2(fds: *mut i32, flags: i32) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
}

const O_CLOEXEC: i32 = 0o2_000_000;
const F_SETPIPE_SZ: i32 = 1031;
const SIGKILL: i32 = 9;

/// A pipe whose buffer is shrunk to one page: (read end, write end).
fn small_pipe() -> (OwnedFd, OwnedFd) {
    let mut fds = [0i32; 2];
    // SAFETY: `fds` holds two ints for pipe2 to fill; on success both are
    // fresh descriptors owned by nobody else, so wrapping them is sound.
    unsafe {
        assert_eq!(pipe2(fds.as_mut_ptr(), O_CLOEXEC), 0, "pipe2");
        assert_eq!(fcntl(fds[0], F_SETPIPE_SZ, 4096i32), 4096, "F_SETPIPE_SZ");
        (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1]))
    }
}

fn ours() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_zstd"))
}

/// Our binary, plus the upstream one when available (to check that the
/// harness itself is sound: upstream must pass too).
fn binaries() -> Vec<PathBuf> {
    let mut bins = vec![ours()];
    if let Some(bin) = std::env::var_os("ZSTD_UPSTREAM_BIN") {
        bins.push(PathBuf::from(bin));
    } else if let Some(path) = std::env::var_os("PATH") {
        bins.extend(
            std::env::split_paths(&path)
                .map(|dir| dir.join("zstd"))
                .find(|candidate| candidate.is_file()),
        );
    }
    bins
}

/// Runs `bin` the way `tests/cli_parity.rs` does (write all of stdin,
/// then read stdout) over 4 KB pipes; kills it after a timeout.
fn run_small_pipes(bin: &Path, label: &str, args: &[&str], stdin: &[u8]) -> (Option<i32>, Vec<u8>) {
    let (in_read, in_write) = small_pipe();
    let (out_read, out_write) = small_pipe();
    let mut child = Command::new(bin)
        .args(args)
        .env_remove("ZSTD_CLEVEL")
        .env_remove("ZSTD_NBTHREADS")
        .stdin(Stdio::from(in_read))
        .stdout(Stdio::from(out_write))
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let pid = child.id() as i32;
    let done = Arc::new(AtomicBool::new(false));
    let timed_out = Arc::new(AtomicBool::new(false));
    let watchdog = {
        let (done, timed_out) = (done.clone(), timed_out.clone());
        std::thread::spawn(move || {
            let start = Instant::now();
            while !done.load(Ordering::SeqCst) {
                if start.elapsed() > Duration::from_secs(20) {
                    timed_out.store(true, Ordering::SeqCst);
                    // SAFETY: plain syscall; the child is not reaped
                    // until `wait` below, so the pid is still ours.
                    unsafe { kill(pid, SIGKILL) };
                    return;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        })
    };
    let mut stdin_pipe = File::from(in_write);
    let _ = stdin_pipe.write_all(stdin);
    drop(stdin_pipe);
    let mut out = Vec::new();
    let _ = File::from(out_read).read_to_end(&mut out);
    let status = child.wait().unwrap();
    done.store(true, Ordering::SeqCst);
    watchdog.join().unwrap();
    assert!(
        !timed_out.load(Ordering::SeqCst),
        "{}: {label} {args:?}: CLI deadlocked on 4 KB pipes",
        bin.display()
    );
    (status.code(), out)
}

fn noise(len: usize, mut state: u32) -> Vec<u8> {
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (state >> 16) as u8
        })
        .collect()
}

fn crc32(src: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in src {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// A gzip member made of stored deflate blocks.
fn gzip_stored(payload: &[u8]) -> Vec<u8> {
    let mut gz = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3];
    let chunks: Vec<&[u8]> = payload.chunks(65_535).collect();
    for (i, chunk) in chunks.iter().enumerate() {
        gz.push(u8::from(i + 1 == chunks.len()));
        let len = chunk.len() as u16;
        gz.extend_from_slice(&len.to_le_bytes());
        gz.extend_from_slice(&(!len).to_le_bytes());
        gz.extend_from_slice(chunk);
    }
    gz.extend_from_slice(&crc32(payload).to_le_bytes());
    gz.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    gz
}

fn zstd_frame(payload: &[u8]) -> Vec<u8> {
    let mut dst = vec![0u8; ZSTD_compressBound(payload.len())];
    let size = ZSTD_compress(&mut dst, payload, 3);
    assert!(size <= dst.len());
    dst.truncate(size);
    dst
}

#[test]
fn decompression_over_small_pipes_does_not_deadlock() {
    // Incompressible payloads, so the input itself is ~90 KB (more than
    // the 4 KB pipes, less than one 128 KB read job).
    let gz_payload = noise(40_000, 1);
    let zst_payload = noise(50_000, 2);
    let gz = gzip_stored(&gz_payload);
    let zst = zstd_frame(&zst_payload);
    let cat = |a: &[u8], b: &[u8]| [a, b].concat();
    let cases = [
        ("zst", zst.clone(), zst_payload.clone()),
        ("gz", gz.clone(), gz_payload.clone()),
        ("zst+gz", cat(&zst, &gz), cat(&zst_payload, &gz_payload)),
        ("gz+zst", cat(&gz, &zst), cat(&gz_payload, &zst_payload)),
    ];
    for bin in binaries() {
        for (label, input, expected) in &cases {
            let (code, out) = run_small_pipes(&bin, label, &["-d", "-q", "-c"], input);
            assert_eq!(code, Some(0), "{}: {label}: exit code", bin.display());
            assert!(out == *expected, "{}: {label}: output differs", bin.display());
        }
    }
}

#[test]
fn compression_over_small_pipes_does_not_deadlock() {
    let payload = noise(90_000, 3);
    for bin in binaries() {
        let (code, out) = run_small_pipes(&bin, "compress", &["-q", "-c"], &payload);
        assert_eq!(code, Some(0), "{}", bin.display());
        assert_eq!(&out[..4], &[0x28, 0xb5, 0x2f, 0xfd]);
        assert!(out.len() > payload.len());
    }
}
