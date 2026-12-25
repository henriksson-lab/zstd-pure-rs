//! Audit round 10: CLI and dictionary-builder leftovers from round 9.
//! Each test failed before its fix, except the one pinning a deliberate
//! divergence (`failed_run_keeps_the_existing_output`).

#![cfg(unix)]

#[cfg(feature = "cli")]
use std::os::unix::process::ExitStatusExt;
#[cfg(feature = "cli")]
use std::path::{Path, PathBuf};
#[cfg(feature = "cli")]
use std::process::{Command, Output, Stdio};

#[cfg(feature = "cli")]
fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zstd_pure_r10cli_{label}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[cfg(feature = "cli")]
fn zstd(args: &[&str], dir: &Path, stdout: Stdio) -> Output {
    Command::new(env!("CARGO_BIN_EXE_zstd"))
        .args(args)
        .current_dir(dir)
        .env_remove("ZSTD_CLEVEL")
        .env_remove("ZSTD_NBTHREADS")
        .stdin(Stdio::null())
        .stdout(stdout)
        .stderr(Stdio::piped())
        .output()
        .unwrap()
}

/// The write end of a pipe whose reader is gone.
#[cfg(feature = "cli")]
fn broken_pipe() -> Stdio {
    let mut reader = Command::new("true").stdin(Stdio::piped()).spawn().unwrap();
    let writer = reader.stdin.take().unwrap();
    reader.wait().unwrap();
    Stdio::from(writer)
}

/// Help and version go to stdout with upstream's `DISPLAYOUT`: a failed
/// write is ignored (exit 0 on `/dev/full`), a broken pipe kills the
/// process by SIGPIPE. Before: `println!` panicked (exit 101) for the
/// version, and help failed with exit 1 and an error message.
#[cfg(feature = "cli")]
#[test]
fn help_and_version_on_full_or_broken_stdout_exit_like_upstream() {
    let dir = temp_dir("stdout");
    for args in [
        &["-V"][..],
        &["-qV"],
        &["-vV"],
        &["--version"],
        &["-h"],
        &["-H"],
        &["--help"],
    ] {
        // Some Unix targets (including macOS) have no /dev/full.
        if Path::new("/dev/full").exists() {
            let full = std::fs::OpenOptions::new()
                .write(true)
                .open("/dev/full")
                .unwrap();
            let out = zstd(args, &dir, Stdio::from(full));
            assert_eq!(
                out.status.code(),
                Some(0),
                "{args:?} on /dev/full: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                out.stderr.is_empty(),
                "{args:?}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }

        let out = zstd(args, &dir, broken_pipe());
        assert_eq!(
            out.status.signal(),
            Some(13),
            "{args:?} on a broken pipe: {:?}",
            out.status
        );
        assert!(
            out.stderr.is_empty(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        let out = zstd(args, &dir, Stdio::piped());
        assert!(out.status.success() && !out.stdout.is_empty(), "{args:?}");
        if matches!(args[0], "-h" | "-H" | "--help") {
            let help = String::from_utf8_lossy(&out.stdout);
            for flag in ["-T,", "--threads", "--single-thread", "--auto-threads"] {
                assert_eq!(help.contains(flag), args[0] != "-h", "{args:?} {flag}");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `-T0` counts physical cores (`UTIL_countPhysicalCores`), or logical
/// ones with `--auto-threads=logical`, and says so at `-vvv`. Before: the
/// default worker count was used and `--auto-threads` was refused.
#[cfg(feature = "cli")]
#[test]
fn auto_threads_counts_cores_like_upstream() {
    let dir = temp_dir("autothreads");
    std::fs::write(dir.join("in"), b"auto threads ".repeat(1000)).unwrap();
    let note = |args: &[&str]| {
        let mut all = vec!["-f", "-vvv", "in", "-o", "in.zst"];
        all.extend_from_slice(args);
        let out = zstd(&all, &dir, Stdio::null());
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        stderr
            .lines()
            .find(|line| line.starts_with("Note: "))
            .map(str::to_owned)
    };
    let physical = note(&["-T0"]).expect("physical core note");
    assert!(
        physical.ends_with(" physical core(s) detected "),
        "{physical}"
    );
    assert_eq!(
        note(&["-T0", "--auto-threads=physical"]),
        Some(physical.clone())
    );
    let logical = note(&["-T0", "--auto-threads", "logical"]).expect("logical core note");
    assert!(logical.ends_with(" logical core(s) detected "), "{logical}");
    let count = |line: &str| line.split(' ').nth(1).unwrap().parse::<u32>().unwrap();
    assert!(count(&physical) >= 1 && count(&logical) >= count(&physical));
    assert_eq!(note(&["-T0", "--single-thread"]), None);
    assert_eq!(note(&["-T3"]), None);
    // NEXT_FIELD errors.
    let out = zstd(&["-f", "in", "--auto-threads", "-v"], &dir, Stdio::null());
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr)
        .contains("command cannot be separated from its argument"));
    let out = zstd(&["-f", "in", "--auto-threads"], &dir, Stdio::null());
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("missing command argument"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Deliberate divergence (docs/PARITY_STATUS.md): the output is written
/// to a temporary sibling renamed over the destination on success, so a
/// failed run leaves an existing destination as it was. Upstream removes
/// the destination before writing and the partial output on failure.
#[cfg(feature = "cli")]
#[test]
fn failed_run_keeps_the_existing_output() {
    let dir = temp_dir("keep");
    let data: Vec<u8> = (0..200_000u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
        .collect();
    std::fs::write(dir.join("data"), &data).unwrap();
    assert!(
        zstd(&["-q", "-f", "data", "-o", "data.zst"], &dir, Stdio::null())
            .status
            .success()
    );
    let frame = std::fs::read(dir.join("data.zst")).unwrap();
    std::fs::write(dir.join("bad.zst"), &frame[..frame.len() / 2]).unwrap();
    std::fs::write(dir.join("out"), b"old content").unwrap();
    let out = zstd(
        &["-q", "-f", "-d", "bad.zst", "-o", "out"],
        &dir,
        Stdio::null(),
    );
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(std::fs::read(dir.join("out")).unwrap(), b"old content");
    let leftovers: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.contains("zstd-tmp"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// fastCover's `2^f` tables come from zeroed allocations, as upstream's
/// `calloc`: a large `f` on a small corpus only uses the pages it writes.
/// Before: `resize` wrote every page (f = 28: about 1.5 GB resident; on a
/// 240 KB corpus upstream peaks at 0.5 GB for f = 28..31, Rust at 1.6 GB
/// for f = 28 and 12.6 GB for f = 31). This corpus has few distinct
/// d-mers, so only a few MB are used now. Measured in a child process
/// (peak RSS is per process).
#[cfg(all(target_os = "linux", target_pointer_width = "64", not(miri)))]
#[test]
fn fastcover_large_f_tables_touch_only_used_pages() {
    use zstd_pure_rs::prelude::*;
    const CHILD: &str = "ZSTD_PURE_R10_FASTCOVER_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "fastcover_large_f_tables_touch_only_used_pages",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{stdout}{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let hwm_kb: u64 = stdout
            .lines()
            .find_map(|line| line.split_once("r10 VmHWM kB ").map(|(_, kb)| kb.trim()))
            .expect("child report")
            .parse()
            .unwrap();
        assert!(hwm_kb < 800 * 1024, "fastCover f=28 peak RSS {hwm_kb} kB");
        return;
    }
    // 300 small JSON-like samples from a small vocabulary (few distinct d-mers).
    let mut samples = Vec::new();
    let mut sizes = Vec::new();
    for i in 0..300u32 {
        let s = format!(
            "{{\"id\":{},\"kind\":\"{}\",\"tags\":[\"{}\",\"{}\"],\"ok\":{}}}",
            i % 50,
            ["alpha", "beta", "gamma", "delta"][(i % 4) as usize],
            ["red", "green", "blue"][(i % 3) as usize],
            ["x", "y"][(i % 2) as usize],
            i % 2 == 0
        );
        samples.extend_from_slice(s.as_bytes());
        sizes.push(s.len());
    }
    let mut dict = vec![0u8; 4096];
    let p = ZDICT_fastCover_params_t {
        k: 64,
        d: 8,
        f: 28,
        steps: 1,
        splitPoint: 1.0,
        accel: 1,
        ..Default::default()
    };
    let n =
        ZDICT_trainFromBuffer_fastCover(&mut dict, 4096, &samples, &sizes, sizes.len() as u32, p);
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let hwm = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .unwrap()
        .trim()
        .trim_end_matches(" kB")
        .trim();
    println!("\nr10 VmHWM kB {hwm}");
}
