//! CLI output-file handling compared with upstream `zstd` (fileio.c):
//! symlinked and special outputs, attributes taken from the source file,
//! and concatenated outputs that name one of the inputs.

#![cfg(all(feature = "cli", unix))]

use std::fs;
use std::io::Write;
use std::os::unix::fs::{symlink, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, SystemTime};

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "zstd_pure_output_{label}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(args: &[&str], dir: &Path, stdin: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_zstd"))
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let _ = child.stdin.take().unwrap().write_all(stdin);
    child.wait_with_output().unwrap()
}

fn assert_ok(out: &Output, what: &str) {
    assert!(
        out.status.success(),
        "{what} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn payload() -> Vec<u8> {
    (0..50_000u32).flat_map(|i| (i % 251).to_le_bytes()).collect()
}

/// Upstream unlinks an existing output before creating it, so a forced
/// write to a symlink replaces the link and leaves its target alone.
#[test]
fn forced_output_replaces_symlink_instead_of_writing_through_it() {
    let dir = temp_dir("symlink");
    fs::write(dir.join("src"), payload()).unwrap();
    fs::write(dir.join("dict"), b"some dictionary content ".repeat(20)).unwrap();
    let cases: [(&str, &[&str]); 3] = [
        ("stream", &["-q", "-f", "src", "-o", "link"]),
        ("stdin", &["-q", "-f", "-o", "link"]),
        ("dict", &["-q", "-f", "-D", "dict", "src", "-o", "link"]),
    ];
    for (what, args) in cases {
        fs::write(dir.join("victim"), b"victim").unwrap();
        let _ = fs::remove_file(dir.join("link"));
        symlink("victim", dir.join("link")).unwrap();
        let out = run(args, &dir, &payload());
        assert_ok(&out, what);
        assert_eq!(fs::read(dir.join("victim")).unwrap(), b"victim", "{what}");
        let link = fs::symlink_metadata(dir.join("link")).unwrap();
        assert!(link.file_type().is_file(), "{what}: link not replaced");
    }
    let _ = fs::remove_dir_all(&dir);
}

/// S14 (upstream `cec5da450`, playTests.sh): output is never written
/// through a dangling symbolic link. Without `-f` the link counts as an
/// existing file; `-f` replaces the link; existing non-regular files are
/// still opened.
#[test]
#[allow(non_snake_case)]
fn S14_output_is_not_written_through_dangling_symlink() {
    let dir = temp_dir("dangling");
    fs::write(dir.join("hello.tmp"), b"hello world\n").unwrap();
    assert_ok(&run(&["-q", "--rm", "hello.tmp"], &dir, b""), "compress");
    symlink("tmpLinkTarget", dir.join("hello.tmp")).unwrap();
    let out = run(&["-q", "-d", "hello.tmp.zst"], &dir, b"");
    assert!(!out.status.success(), "output should not be written through a dangling link");
    assert!(!dir.join("tmpLinkTarget").exists(), "link target should not have been created");
    assert_ok(&run(&["-q", "-d", "-f", "hello.tmp.zst"], &dir, b""), "-d -f");
    let meta = fs::symlink_metadata(dir.join("hello.tmp")).unwrap();
    assert!(meta.file_type().is_file(), "--force replaces the link");
    assert_eq!(fs::read(dir.join("hello.tmp")).unwrap(), b"hello world\n");
    assert!(!dir.join("tmpLinkTarget").exists());
    assert_ok(&run(&["-q", "-d", "hello.tmp.zst", "-o", "/dev/null"], &dir, b""), "/dev/null");
    let _ = fs::remove_dir_all(&dir);
}

/// Upstream only asks before replacing regular files and writes devices
/// in place: `-o /dev/null` works with and without `-f`.
#[test]
fn dev_null_output_is_written_in_place() {
    let dir = temp_dir("devnull");
    fs::write(dir.join("src"), payload()).unwrap();
    assert_ok(&run(&["-q", "src", "-o", "src.zst"], &dir, b""), "compress");
    let cases: [&[&str]; 4] = [
        &["-q", "src", "-o", "/dev/null"],
        &["-q", "-f", "src", "-o", "/dev/null"],
        &["-q", "-d", "src.zst", "-o", "/dev/null"],
        &["-q", "-d", "-f", "src.zst", "-o", "/dev/null"],
    ];
    for args in cases {
        assert_ok(&run(args, &dir, b""), &args.join(" "));
    }
    let _ = fs::remove_dir_all(&dir);
}

/// Upstream gives the output of a regular source file that file's
/// permission bits and times (`UTIL_setFDStat`, `UTIL_utime`).
#[test]
fn output_takes_source_permissions_and_times() {
    let dir = temp_dir("stat");
    let src = dir.join("src");
    fs::write(&src, payload()).unwrap();
    fs::write(dir.join("dict"), b"some dictionary content ".repeat(20)).unwrap();
    let mtime = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    let set_attrs = |path: &Path, mode: u32| {
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
        let file = fs::File::options().write(true).open(path).unwrap();
        file.set_times(fs::FileTimes::new().set_modified(mtime).set_accessed(mtime))
            .unwrap();
    };
    set_attrs(&src, 0o600);
    // An existing output does not keep its own mode.
    fs::write(dir.join("old.zst"), b"old").unwrap();
    fs::set_permissions(dir.join("old.zst"), fs::Permissions::from_mode(0o644)).unwrap();

    let cases: [(&[&str], &str, u32); 3] = [
        (&["-q", "src", "-o", "a.zst"], "a.zst", 0o600),
        (&["-q", "-f", "src", "-o", "old.zst"], "old.zst", 0o600),
        (&["-q", "-D", "dict", "src", "-o", "b.zst"], "b.zst", 0o600),
    ];
    for (args, output, mode) in cases {
        assert_ok(&run(args, &dir, b""), output);
        let meta = fs::metadata(dir.join(output)).unwrap();
        assert_eq!(meta.mode() & 0o777, mode, "{output} mode");
        assert_eq!(meta.modified().unwrap(), mtime, "{output} mtime");
    }

    set_attrs(&dir.join("a.zst"), 0o640);
    assert_ok(&run(&["-q", "-d", "a.zst", "-o", "a.out"], &dir, b""), "decompress");
    let meta = fs::metadata(dir.join("a.out")).unwrap();
    assert_eq!(meta.mode() & 0o777, 0o640);
    assert_eq!(meta.modified().unwrap(), mtime);
    assert_eq!(fs::read(dir.join("a.out")).unwrap(), payload());

    // stdin input and concatenated outputs keep the default permissions.
    let default_mode = |name: &str| fs::metadata(dir.join(name)).unwrap().mode() & 0o777;
    assert_ok(&run(&["-q", "-o", "stdin.zst"], &dir, &payload()), "stdin");
    assert_ok(&run(&["-q", "-f", "src", "dict", "-o", "cat.zst"], &dir, b""), "concat");
    assert_eq!(default_mode("stdin.zst"), default_mode("cat.zst"));
    assert_ne!(fs::metadata(dir.join("cat.zst")).unwrap().modified().unwrap(), mtime);
    let _ = fs::remove_dir_all(&dir);
}

/// Concatenating into one of the inputs would destroy it before it is
/// read (upstream 1.5.7 does); refuse as for a single input.
#[test]
fn concatenated_output_refuses_to_overwrite_an_input() {
    let dir = temp_dir("concat");
    fs::write(dir.join("a"), payload()).unwrap();
    fs::write(dir.join("b"), b"second input".repeat(100)).unwrap();
    let out = run(&["-q", "-f", "a", "b", "-o", "b"], &dir, b"");
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr)
            .contains("Refusing to open an output file which will overwrite the input file")
    );
    assert_eq!(fs::read(dir.join("b")).unwrap(), b"second input".repeat(100));
    let _ = fs::remove_dir_all(&dir);
}

/// Round 8: upstream opens an existing output with O_TRUNC, so it can be
/// replaced in a directory that takes no new entries. Writing through a
/// sibling temporary file failed there ("Permission denied", exit 1).
#[test]
fn existing_output_in_read_only_directory_is_overwritten_in_place() {
    let dir = temp_dir("rodir");
    fs::write(dir.join("src"), payload()).unwrap();
    let ro = dir.join("ro");
    fs::create_dir(&ro).unwrap();
    fs::write(ro.join("out.zst"), b"old").unwrap();
    fs::write(ro.join("out"), b"old").unwrap();
    fs::write(ro.join("bad"), b"old").unwrap();
    fs::write(dir.join("junk.zst"), b"not a frame").unwrap();
    let frame = run(&["-q", "-c", "src"], &dir, b"").stdout;
    fs::write(dir.join("src.zst"), &frame).unwrap();
    fs::set_permissions(&ro, fs::Permissions::from_mode(0o555)).unwrap();
    if fs::write(ro.join("probe"), b"").is_ok() {
        // Running with permission overrides (root): nothing to check.
        let _ = fs::remove_file(ro.join("probe"));
    } else {
        let out = run(&["-q", "-f", "src", "-o", "ro/out.zst"], &dir, b"");
        assert_ok(&out, "compress");
        assert_eq!(fs::read(ro.join("out.zst")).unwrap(), frame);
        let out = run(&["-q", "-d", "-f", "src.zst", "-o", "ro/out"], &dir, b"");
        assert_ok(&out, "decompress");
        assert_eq!(fs::read(ro.join("out")).unwrap(), payload());
        // A failed decode truncates it; upstream's removal then fails.
        let out = run(&["-q", "-d", "-f", "junk.zst", "-o", "ro/bad"], &dir, b"");
        assert_eq!(out.status.code(), Some(1));
        assert_eq!(fs::read(ro.join("bad")).unwrap(), b"");
        assert_eq!(fs::read_dir(&ro).unwrap().count(), 3);
    }
    fs::set_permissions(&ro, fs::Permissions::from_mode(0o755)).unwrap();
    let _ = fs::remove_dir_all(&dir);
}

/// Upstream's `source-identity.c` interposer (tests/cli-tests/common),
/// adapted to the port: Rust's `File::open` calls `open64`/`open`, not
/// `fopen`. On the first read-only open of `$ZSTD_TEST_RACE_TARGET`, it
/// renames `$ZSTD_TEST_RACE_REPLACEMENT` over the target, or makes the
/// target mode 600 when no replacement is given.
const SOURCE_IDENTITY_C: &str = r#"
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef int (*open_fn)(const char*, int, ...);

static int openSource(const char* symbol, const char* path, int flags, mode_t mode)
{
    static int changed = 0;
    open_fn const realOpen = (open_fn)dlsym(RTLD_NEXT, symbol);
    const char* const target = getenv("ZSTD_TEST_RACE_TARGET");
    if (realOpen == NULL) {
        fputs("source-identity: cannot find real open\n", stderr);
        _exit(90);
    }
    if (!changed && target != NULL && !strcmp(path, target) && (flags & O_ACCMODE) == O_RDONLY) {
        const char* const replacement = getenv("ZSTD_TEST_RACE_REPLACEMENT");
        changed = 1;
        if (replacement != NULL ? rename(replacement, path) != 0 : chmod(path, 0600) != 0) {
            perror("source-identity");
            _exit(91);
        }
        fprintf(stderr, "source-identity: changed %s\n", path);
    }
    return realOpen(path, flags, mode);
}

static mode_t openMode(int flags, va_list ap)
{
    return (flags & (O_CREAT | O_TMPFILE)) ? (mode_t)va_arg(ap, int) : 0;
}

int open(const char* path, int flags, ...)
{
    va_list ap; mode_t mode;
    va_start(ap, flags); mode = openMode(flags, ap); va_end(ap);
    return openSource("open", path, flags, mode);
}

int open64(const char* path, int flags, ...)
{
    va_list ap; mode_t mode;
    va_start(ap, flags); mode = openMode(flags, ap); va_end(ap);
    return openSource("open64", path, flags, mode);
}
"#;

/// S63 (upstream `5c4b8142b`, cli-tests `file-handling/source-identity.sh`):
/// the source is checked after opening. A path replaced between the stat
/// and the open (by a symlink or another file) is refused without creating
/// an output; a mode change keeps the identity, and the output gets the
/// opened file's new mode. Needs native Linux and `cc`, as upstream's test.
#[test]
#[allow(non_snake_case)]
#[cfg(target_os = "linux")]
fn S63_source_identity_is_verified_after_opening() {
    let dir = temp_dir("source_identity");
    fs::write(dir.join("source-identity.c"), SOURCE_IDENTITY_C).unwrap();
    let built = Command::new("cc")
        .args(["-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "source-identity.c", "-ldl"])
        .args(["-o", "source-identity.so"])
        .current_dir(&dir)
        .status();
    if !built.is_ok_and(|s| s.success()) {
        eprintln!("S63: cannot build the interposer, skipped");
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let preload = dir.join("source-identity.so");
    let run_raced = |name: &str, replacement: Option<&str>| -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_zstd"));
        cmd.args(["-q", name, "-o", &format!("{name}.zst")])
            .current_dir(&dir)
            .env("LD_PRELOAD", &preload)
            .env("ZSTD_TEST_RACE_TARGET", name);
        if let Some(r) = replacement {
            cmd.env("ZSTD_TEST_RACE_REPLACEMENT", r);
        }
        cmd.output().unwrap()
    };

    fs::write(dir.join("protected"), b"protected sentinel\n").unwrap();
    fs::set_permissions(dir.join("protected"), fs::Permissions::from_mode(0o600)).unwrap();
    symlink(dir.join("protected"), dir.join("symlink-input.replacement")).unwrap();
    fs::copy(dir.join("protected"), dir.join("regular-input.replacement")).unwrap();
    for name in ["symlink-input", "regular-input"] {
        fs::write(dir.join(name), b"ordinary input\n").unwrap();
        fs::set_permissions(dir.join(name), fs::Permissions::from_mode(0o644)).unwrap();
        let out = run_raced(name, Some(&format!("{name}.replacement")));
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.lines().any(|l| l == format!("source-identity: changed {name}")), "{name}: {stderr}");
        assert_eq!(out.status.code(), Some(1), "{name}: source replacement was accepted: {stderr}");
        assert!(
            stderr.lines().any(|l| l == format!("zstd: {name} changed while opening -- ignored")),
            "{name}: {stderr}"
        );
        assert!(!dir.join(format!("{name}.zst")).exists(), "{name}: rejected source created an output file");
    }

    // Changing mode does not change identity, but the output uses the new mode.
    fs::write(dir.join("metadata-input"), b"same inode\n").unwrap();
    fs::set_permissions(dir.join("metadata-input"), fs::Permissions::from_mode(0o644)).unwrap();
    let out = run_raced("metadata-input", None);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_ok(&out, "metadata-input");
    assert!(stderr.lines().any(|l| l == "source-identity: changed metadata-input"), "{stderr}");
    let mode = |p: &str| fs::metadata(dir.join(p)).unwrap().mode() & 0o777;
    assert_eq!(mode("metadata-input"), 0o600);
    assert_eq!(mode("metadata-input.zst"), 0o600);
    let out = run(&["-dcq", "metadata-input.zst"], &dir, b"");
    assert_ok(&out, "decompress");
    assert_eq!(out.stdout, b"same inode\n");
    let _ = fs::remove_dir_all(&dir);
}
