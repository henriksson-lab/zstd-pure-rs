//! Side-by-side CLI behaviour checks against the upstream `zstd` binary
//! (zstdcli.c / fileio.c): compressed bytes for the streaming paths,
//! exit codes, multi-file error handling and decoder memory limits.
//!
//! Skips cleanly when no upstream `zstd` is on `$PATH` (or named by
//! `ZSTD_UPSTREAM_BIN`). Inputs are small and generated in-test.

#![cfg(all(feature = "cli", unix))]

use std::fs;
use std::io::Write;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn ours() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_zstd"))
}

fn upstream() -> Option<PathBuf> {
    if let Some(bin) = std::env::var_os("ZSTD_UPSTREAM_BIN") {
        return Some(PathBuf::from(bin));
    }
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join("zstd"))
        .find(|candidate| candidate.is_file())
}

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zstd_pure_parity_{label}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(bin: &Path, args: &[&str], dir: &Path, stdin: &[u8], env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .current_dir(dir)
        .env_remove("ZSTD_CLEVEL")
        .env_remove("ZSTD_NBTHREADS")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (key, value) in env {
        cmd.env(key, value);
    }
    let mut child = cmd.spawn().unwrap();
    let _ = child.stdin.take().unwrap().write_all(stdin);
    child.wait_with_output().unwrap()
}

/// Text-like payload with long-range repeats (~300 KB).
fn payload() -> Vec<u8> {
    let mut out = Vec::new();
    let mut state = 0x1234_5678u32;
    let words = [&b"zstd "[..], b"parity ", b"stream ", b"frame ", b"window ", b"\n"];
    while out.len() < 150_000 {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        out.extend_from_slice(words[(state >> 16) as usize % words.len()]);
        out.extend_from_slice(format!("{}", state % 1000).as_bytes());
    }
    let copy = out.clone();
    out.extend_from_slice(&copy);
    out
}

/// Runs both binaries in fresh copies of `setup` and compares exit code,
/// stdout and the resulting directory contents.
fn assert_same(label: &str, setup: &dyn Fn(&Path), args: &[&str], stdin: &[u8], env: &[(&str, &str)]) {
    let Some(up) = upstream() else {
        eprintln!("upstream zstd not on PATH; skipping {label}");
        return;
    };
    let mut results = Vec::new();
    for (who, bin) in [("upstream", up), ("ours", ours())] {
        let dir = temp_dir(&format!("{label}_{who}"));
        setup(&dir);
        let out = run(&bin, args, &dir, stdin, env);
        let mut files: Vec<(String, Vec<u8>)> = fs::read_dir(&dir)
            .unwrap()
            .map(|entry| {
                let entry = entry.unwrap();
                let content = fs::read(entry.path()).unwrap_or_default();
                (entry.file_name().to_string_lossy().into_owned(), content)
            })
            .collect();
        files.sort();
        let _ = fs::remove_dir_all(&dir);
        results.push((out, files));
    }
    let (up_out, up_files) = &results[0];
    let (our_out, our_files) = &results[1];
    assert_eq!(
        up_out.status.code(),
        our_out.status.code(),
        "{label}: exit code; upstream stderr: {} ours: {}",
        String::from_utf8_lossy(&up_out.stderr),
        String::from_utf8_lossy(&our_out.stderr)
    );
    assert!(up_out.stdout == our_out.stdout, "{label}: stdout differs");
    let names = |files: &[(String, Vec<u8>)]| files.iter().map(|f| f.0.clone()).collect::<Vec<_>>();
    assert_eq!(names(up_files), names(our_files), "{label}: output files");
    for (up_file, our_file) in up_files.iter().zip(our_files) {
        assert!(up_file.1 == our_file.1, "{label}: {} content differs", up_file.0);
    }
}

fn write_inputs(dir: &Path) {
    fs::write(dir.join("a.txt"), payload()).unwrap();
    fs::write(dir.join("b.txt"), &payload()[..5000]).unwrap();
    fs::write(dir.join("dict"), &payload()[1000..30_000]).unwrap();
}

#[test]
fn streaming_compression_matches_upstream_bytes() {
    let cases: [&[&str]; 9] = [
        &["-q", "a.txt"],
        &["-q", "-19", "b.txt"],
        &["-q", "-D", "dict", "a.txt"],
        &["-q", "--long", "a.txt"],
        &["-q", "--long=24", "-c"],
        &["-q", "-T2", "--rsyncable", "-B1M", "-c"],
        &["-q", "--zstd=wlog=20,clog=16,hlog=17,slog=3,mml=5,tlen=8,strat=4", "a.txt"],
        &["-q", "--adapt", "-c"],
        &["-q", "-D", "dict", "-c"],
    ];
    for args in cases {
        assert_same(&args.join(" "), &write_inputs, args, &payload(), &[]);
    }
    // Empty stdin.
    assert_same("empty stdin", &write_inputs, &["-q", "-c"], b"", &[]);
    // ZSTD_CLEVEL as the default level, and its warning path.
    assert_same("ZSTD_CLEVEL", &write_inputs, &["-q", "-c", "a.txt"], b"", &[("ZSTD_CLEVEL", "7")]);
    assert_same("bad ZSTD_CLEVEL", &write_inputs, &["-c", "a.txt"], b"", &[("ZSTD_CLEVEL", "x")]);
    assert_same("bad ZSTD_NBTHREADS", &write_inputs, &["-q", "b.txt"], b"", &[("ZSTD_NBTHREADS", "x")]);
}

#[test]
fn multi_file_failures_continue_like_upstream() {
    let setup = |dir: &Path| {
        write_inputs(dir);
        fs::create_dir(dir.join("subdir")).unwrap();
        symlink("a.txt", dir.join("link.txt")).unwrap();
    };
    let cases: [&[&str]; 7] = [
        &["-q", "b.txt", "missing", "a.txt"],
        &["-q", "b.txt", "subdir", "a.txt"],
        &["-q", "-c", "b.txt", "missing", "a.txt"],
        &["-q", "-f", "-o", "cat.zst", "b.txt", "missing", "a.txt"],
        &["-q", "--rm", "link.txt", "b.txt"],
        &["-q", "link.txt"],
        &["-q", "-T", "2", "-c", "b.txt"],
    ];
    for args in cases {
        assert_same(&args.join(" "), &setup, args, b"", &[]);
    }
}

#[test]
fn decompression_errors_and_memory_limit_match_upstream() {
    let Some(up) = upstream() else {
        eprintln!("upstream zstd not on PATH; skipping");
        return;
    };
    let dir = temp_dir("dsetup");
    // A frame whose header declares a 1 MiB window (no content size).
    let frame = run(&up, &["-q", "-c", "--zstd=wlog=20"], &dir, &payload(), &[]).stdout;
    let good = run(&up, &["-q", "-c"], &dir, &payload()[..5000], &[]).stdout;
    let _ = fs::remove_dir_all(&dir);
    let setup = move |dir: &Path| {
        fs::write(dir.join("w20.zst"), &frame).unwrap();
        fs::write(dir.join("good.zst"), &good).unwrap();
        let mut corrupt = good.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 0xff;
        fs::write(dir.join("corrupt.zst"), corrupt).unwrap();
        fs::write(dir.join("trunc.zst"), &good[..good.len() / 2]).unwrap();
    };
    let cases: [&[&str]; 8] = [
        &["-d", "-c", "--memory=512KB", "w20.zst"],
        &["-d", "-c", "-q", "-M1MB", "w20.zst"],
        &["-d", "-c", "-q", "--long=20", "w20.zst"],
        &["-d", "-c", "-q", "--memory=3x", "w20.zst"],
        &["-d", "-q", "good.zst", "missing.zst", "corrupt.zst"],
        &["-t", "-q", "good.zst", "corrupt.zst", "trunc.zst"],
        &["-d", "-q", "-f", "-o", "cat.out", "good.zst", "corrupt.zst", "good.zst"],
        &["-d", "-q", "--rm", "good.zst"],
    ];
    for args in cases {
        assert_same(&args.join(" "), &setup, args, b"", &[]);
    }
    let Some(up) = upstream() else { return };
    let dir = temp_dir("dhelp");
    setup(&dir);
    for bin in [up, ours()] {
        let out = run(&bin, &["-d", "-c", "--memory=512KB", "w20.zst"], &dir, b"", &[]);
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("w20.zst : Use --long=20 or --memory=1MB"),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mixed_zstd_and_gzip_members_decode_like_upstream() {
    let Some(up) = upstream() else {
        eprintln!("upstream zstd not on PATH; skipping");
        return;
    };
    let dir = temp_dir("mixsetup");
    let gz = Command::new("gzip")
        .arg("-c")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .and_then(|mut child| {
            child.stdin.take().unwrap().write_all(&payload()[..40_000])?;
            child.wait_with_output()
        });
    let Ok(gz) = gz else {
        eprintln!("gzip not available; skipping");
        return;
    };
    let zst = run(&up, &["-q", "-c"], &dir, &payload()[40_000..90_000], &[]).stdout;
    let _ = fs::remove_dir_all(&dir);
    let mut zst_gz = zst.clone();
    zst_gz.extend_from_slice(&gz.stdout);
    let mut gz_zst = gz.stdout.clone();
    gz_zst.extend_from_slice(&zst);
    let mut gz_garbage = gz.stdout.clone();
    gz_garbage.extend_from_slice(b"trailing garbage");
    // Round 8: a truncated member streams out what decodes before the
    // error, as zlib does (the in-memory decoder emitted nothing).
    let mut zst_gz_truncated = zst.clone();
    zst_gz_truncated.extend_from_slice(&gz.stdout[..gz.stdout.len() / 2]);
    for (label, input) in [
        ("zst+gz", zst_gz),
        ("gz+zst", gz_zst),
        ("gz+garbage", gz_garbage),
        ("zst+truncated gz", zst_gz_truncated),
    ] {
        assert_same(label, &|_: &Path| {}, &["-d", "-q", "-c"], &input, &[]);
    }
}
