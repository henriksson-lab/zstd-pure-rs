//! Round-9 CLI audit regressions (`src/bin/zstd.rs` against upstream
//! `programs/fileio.c`). Each test failed before its fix.

#![cfg(all(feature = "cli", unix))]

use std::fs;
use std::io::{Read, Write};
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zstd_pure_r9cli_{label}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(args: &[&str], dir: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_zstd"))
        .args(args)
        .current_dir(dir)
        .env_remove("ZSTD_CLEVEL")
        .env_remove("ZSTD_NBTHREADS")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .unwrap()
}

fn assert_ok(out: &Output, what: &str) {
    assert!(out.status.success(), "{what} failed: {}", String::from_utf8_lossy(&out.stderr));
}

fn payload(len: usize) -> Vec<u8> {
    let mut state = 0x9e37_79b9u32;
    (0..len)
        .map(|i| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if i % 7 == 0 { (state >> 24) as u8 } else { b"zstd pipe "[i % 10] }
        })
        .collect()
}

/// Upstream creates the output under its own name. A name that is valid
/// but leaves no room for the Rust-only temporary suffix (NAME_MAX is 255
/// on Linux) must still be written, by creating the destination directly.
#[test]
fn output_name_too_long_for_temporary_sibling_is_created_directly() {
    let dir = temp_dir("longname");
    let name = "n".repeat(246);
    let data = payload(20_000);
    fs::write(dir.join(&name), &data).unwrap();

    let out = run(&["-q", &name], &dir);
    assert_ok(&out, "compress");
    let zst = format!("{name}.zst");
    assert!(dir.join(&zst).is_file());

    fs::remove_file(dir.join(&name)).unwrap();
    let out = run(&["-q", "-d", &zst], &dir);
    assert_ok(&out, "decompress");
    assert_eq!(fs::read(dir.join(&name)).unwrap(), data);

    // A failed operation removes the output it created directly.
    fs::write(dir.join(&zst), b"not a zstd frame").unwrap();
    fs::remove_file(dir.join(&name)).unwrap();
    let out = run(&["-q", "-d", &zst], &dir);
    assert!(!out.status.success());
    assert!(!dir.join(&name).exists());
    let leftovers: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains("zstd-tmp"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
    let _ = fs::remove_dir_all(&dir);
}

/// Upstream leaves SIGPIPE at its default: when the reader of its output
/// goes away (`zstd -dc f | head -c 10`), the process is killed by the
/// signal, silently, instead of reporting a write error with exit code 70.
#[test]
fn closed_output_pipe_terminates_by_sigpipe_like_upstream() {
    let dir = temp_dir("sigpipe");
    let data = payload(8 << 20);
    fs::write(dir.join("big"), &data).unwrap();
    let out = run(&["-q", "-1", "-f", "big", "-o", "big.zst"], &dir);
    assert_ok(&out, "compress");

    for args in [&["-dc", "big.zst"][..], &["-1", "-c", "big"][..]] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_zstd"))
            .args(args)
            .current_dir(&dir)
            .env_remove("ZSTD_CLEVEL")
            .env_remove("ZSTD_NBTHREADS")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let mut head = [0u8; 10];
        stdout.read_exact(&mut head).unwrap();
        drop(stdout);
        let mut stderr = String::new();
        child.stderr.take().unwrap().read_to_string(&mut stderr).unwrap();
        let status = child.wait().unwrap();
        assert_eq!(status.signal(), Some(13), "{args:?}: {status:?}, stderr: {stderr}");
        assert!(stderr.is_empty(), "{args:?}: {stderr}");
    }
    let _ = std::io::stderr().flush();
    let _ = fs::remove_dir_all(&dir);
}

fn compressed(dir: &Path, args: &[&str]) -> Vec<u8> {
    let mut all = vec!["-q", "-c"];
    all.extend_from_slice(args);
    all.push("src");
    let out = run(&all, dir);
    assert_ok(&out, &format!("{args:?}"));
    out.stdout
}

/// More than one 512 KiB job, so multi-threaded output differs from
/// single-threaded output and depends on the job size.
fn mt_dir(label: &str) -> PathBuf {
    let dir = temp_dir(label);
    let text: String = (1..400_000u32).map(|i| format!("{i}\n")).collect();
    fs::write(dir.join("src"), text).unwrap();
    dir
}

/// Upstream reads `--jobsize=#` as a `size_t` and passes `(int)chunkSize`
/// on: 3G wraps to a negative size (clamped to the 512 KiB minimum job),
/// 4G wraps to 0 (automatic). The port rejected values beyond 32 bits and
/// clamped the others to INT_MAX, which changed the compressed bytes.
#[test]
fn job_size_beyond_int_wraps_like_upstream() {
    let dir = mt_dir("jobsize");
    let min_job = compressed(&dir, &["-T2", "--jobsize=512K"]);
    let auto = compressed(&dir, &["-T2"]);
    assert_ne!(min_job, auto);
    assert_eq!(compressed(&dir, &["-T2", "--jobsize=3G"]), min_job);
    assert_eq!(compressed(&dir, &["-T2", "-B3G"]), min_job);
    assert_eq!(compressed(&dir, &["-T2", "--jobsize=4G"]), auto);
    let out = run(&["-q", "-c", "-T2", "--jobsize=99999999999999999999", "src"], &dir);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("numeric value overflows size_t"));
    let out = run(&["-q", "-c", "-T2", "--jobsize=1MBx", "src"], &dir);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("only numeric values with optional suffixes"));
    let _ = fs::remove_dir_all(&dir);
}

/// `FIO_setNbWorkers(prefs, (int)nbWorkers)`: a worker count beyond
/// INT_MAX wraps negative, which the library clamps to 0 (single-threaded).
/// `-T#` and `--single-thread` apply in command-line order. The port
/// clamped to INT_MAX (multi-threaded) and let `--single-thread` win
/// wherever it appeared.
#[test]
fn worker_count_follows_upstream_order_and_int_conversion() {
    let dir = mt_dir("workers");
    let single = compressed(&dir, &["--single-thread"]);
    let mt = compressed(&dir, &["-T2"]);
    assert_ne!(single, mt);
    assert_eq!(compressed(&dir, &["-T3000000000"]), single);
    assert_eq!(compressed(&dir, &["--single-thread", "-T2"]), mt);
    assert_eq!(compressed(&dir, &["-T2", "--single-thread"]), single);
    assert_eq!(compressed(&dir, &["-T1K"]), mt);
    let _ = fs::remove_dir_all(&dir);
}
