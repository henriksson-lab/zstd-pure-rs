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

/// Upstream's `source-identity.c` interposer (tests/cli-tests/common, with
/// the `openat` hook of S101), adapted to the port: `open64`/`open` instead
/// of `fopen`. On the first read-only open of `$ZSTD_TEST_RACE_TARGET` (in
/// the current directory), it renames `$ZSTD_TEST_RACE_REPLACEMENT` over
/// the target, or makes the target mode 600 when no replacement is given.
/// Since S101 the CLI opens sources relative to their parent directory with
/// `rustix`, which makes raw system calls on Linux unless built with
/// `--cfg rustix_use_libc`: only then can the open be interposed.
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
typedef int (*openat_fn)(int, const char*, int, ...);

static void changeSource(const char* path, int flags)
{
    static int changed = 0;
    const char* const target = getenv("ZSTD_TEST_RACE_TARGET");
    if (!changed && target != NULL && !strcmp(path, target) && (flags & O_ACCMODE) == O_RDONLY) {
        const char* const replacement = getenv("ZSTD_TEST_RACE_REPLACEMENT");
        changed = 1;
        if (replacement != NULL ? rename(replacement, path) != 0 : chmod(path, 0600) != 0) {
            perror("source-identity");
            _exit(91);
        }
        fprintf(stderr, "source-identity: changed %s\n", path);
    }
}

static int openSource(const char* symbol, const char* path, int flags, mode_t mode)
{
    open_fn const realOpen = (open_fn)dlsym(RTLD_NEXT, symbol);
    if (realOpen == NULL) {
        fputs("source-identity: cannot find real open\n", stderr);
        _exit(90);
    }
    changeSource(path, flags);
    return realOpen(path, flags, mode);
}

static int openatSource(const char* symbol, int dirfd, const char* path, int flags, mode_t mode)
{
    openat_fn const realOpenat = (openat_fn)dlsym(RTLD_NEXT, symbol);
    if (realOpenat == NULL) {
        fputs("source-identity: cannot find real openat\n", stderr);
        _exit(90);
    }
    changeSource(path, flags);
    return realOpenat(dirfd, path, flags, mode);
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

int openat(int dirfd, const char* path, int flags, ...)
{
    va_list ap; mode_t mode;
    va_start(ap, flags); mode = openMode(flags, ap); va_end(ap);
    return openatSource("openat", dirfd, path, flags, mode);
}

int openat64(int dirfd, const char* path, int flags, ...)
{
    va_list ap; mode_t mode;
    va_start(ap, flags); mode = openMode(flags, ap); va_end(ap);
    return openatSource("openat64", dirfd, path, flags, mode);
}
"#;

/// S63 (upstream `5c4b8142b`, cli-tests `file-handling/source-identity.sh`):
/// the source is checked after opening. A path replaced between the stat
/// and the open (by a symlink or another file) is refused without creating
/// an output; a mode change keeps the identity, and the output gets the
/// opened file's new mode. Needs native Linux and `cc`, as upstream's test,
/// and is skipped when the source's open can't be interposed (see
/// `SOURCE_IDENTITY_C`).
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
        if name == "symlink-input" && !stderr.contains("source-identity: changed") {
            assert_ok(&out, name);
            eprintln!("S63: the source open can't be interposed (rustix raw system calls), skipped");
            let _ = fs::remove_dir_all(&dir);
            return;
        }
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

/// Upstream's `parent-race.c` interposer (tests/cli-tests/common, S101),
/// adapted to the port. It swaps the directory `$ZSTD_TEST_PARENT_RACE_PARENT`
/// for a symlink to `$ZSTD_TEST_PARENT_RACE_REPLACEMENT` (the original is
/// renamed to `$ZSTD_TEST_PARENT_RACE_SAVED`), once, at
/// `$ZSTD_TEST_PARENT_RACE_WHEN`:
/// - `open`: right after the opened `$ZSTD_TEST_PARENT_RACE_TARGET` is
///   fstat'ed (`statx(fd, "", AT_EMPTY_PATH)` from `File::metadata`), which
///   the CLI does right after opening it. Upstream hooks `fopen`/`fdopen`;
///   the port opens through `rustix`, whose raw system calls on Linux an
///   interposer can't see.
/// - `close` (default): right before the descriptor of the target is closed
///   (matched by file identity, as upstream).
/// - `write`: right before the first write to a file in the parent. The
///   port writes its output to a temporary sibling, so the output can't be
///   matched by name; this replaces upstream's `close` and `stat` triggers
///   on the output.
/// Upstream's `sigint` trigger has no counterpart (the CLI has no SIGINT
/// handler).
#[cfg(target_os = "linux")]
const PARENT_RACE_C: &str = r#"
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

typedef int (*close_fn)(int);
typedef ssize_t (*write_fn)(int, const void*, size_t);
typedef int (*statx_fn)(int, const char*, int, unsigned int, struct statx*);

static int done = 0;

static const char* trigger(void)
{
    const char* const when = getenv("ZSTD_TEST_PARENT_RACE_WHEN");
    return when != NULL ? when : "close";
}

static int isTarget(int fd)
{
    const char* const target = getenv("ZSTD_TEST_PARENT_RACE_TARGET");
    struct stat fdStat;
    struct stat targetStat;
    return target != NULL && fd >= 0
        && fstat(fd, &fdStat) == 0 && S_ISREG(fdStat.st_mode)
        && stat(target, &targetStat) == 0
        && fdStat.st_dev == targetStat.st_dev
        && fdStat.st_ino == targetStat.st_ino;
}

static int isInParent(int fd)
{
    static char parentPath[PATH_MAX];
    static int resolved = 0;
    const char* const parent = getenv("ZSTD_TEST_PARENT_RACE_PARENT");
    char link[64];
    char path[PATH_MAX];
    char* slash;
    ssize_t n;
    if (parent == NULL) return 0;
    if (!resolved) {
        if (realpath(parent, parentPath) == NULL) return 0;
        resolved = 1;
    }
    snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
    n = readlink(link, path, sizeof(path) - 1);
    if (n <= 0) return 0;
    path[n] = '\0';
    slash = strrchr(path, '/');
    if (slash == NULL) return 0;
    *slash = '\0';
    return !strcmp(path, parentPath);
}

static void changeParent(const char* when)
{
    const char* const parent = getenv("ZSTD_TEST_PARENT_RACE_PARENT");
    const char* const saved = getenv("ZSTD_TEST_PARENT_RACE_SAVED");
    const char* const replacement = getenv("ZSTD_TEST_PARENT_RACE_REPLACEMENT");
    done = 1;
    if (parent == NULL || saved == NULL || replacement == NULL
     || rename(parent, saved) != 0 || symlink(replacement, parent) != 0) {
        perror("parent-race");
        _exit(91);
    }
    fprintf(stderr, "parent-race: changed parent on %s\n", when);
}

int statx(int dirfd, const char* path, int flags, unsigned int mask, struct statx* buf)
{
    static statx_fn realStatx = NULL;
    int result;
    if (realStatx == NULL)
        realStatx = (statx_fn)dlsym(RTLD_NEXT, "statx");
    result = realStatx(dirfd, path, flags, mask, buf);
    if (result == 0 && !done && !strcmp(trigger(), "open")
     && (flags & AT_EMPTY_PATH) && path[0] == '\0' && isTarget(dirfd))
        changeParent("open");
    return result;
}

ssize_t write(int fd, const void* buf, size_t count)
{
    static write_fn realWrite = NULL;
    if (realWrite == NULL)
        realWrite = (write_fn)dlsym(RTLD_NEXT, "write");
    if (!done && !strcmp(trigger(), "write") && isInParent(fd))
        changeParent("write");
    return realWrite(fd, buf, count);
}

int close(int fd)
{
    static close_fn realClose = NULL;
    if (realClose == NULL)
        realClose = (close_fn)dlsym(RTLD_NEXT, "close");
    if (!done && !strcmp(trigger(), "close") && isTarget(fd))
        changeParent("close");
    return realClose(fd);
}
"#;

/// Builds `PARENT_RACE_C` in `dir`, or `None` (test skipped) without `cc`.
#[cfg(target_os = "linux")]
fn build_parent_race(dir: &Path, test: &str) -> Option<PathBuf> {
    fs::write(dir.join("parent-race.c"), PARENT_RACE_C).unwrap();
    let built = Command::new("cc")
        .args(["-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "parent-race.c", "-ldl"])
        .args(["-o", "parent-race.so"])
        .current_dir(dir)
        .status();
    if !built.is_ok_and(|s| s.success()) {
        eprintln!("{test}: cannot build the interposer, skipped");
        return None;
    }
    Some(dir.join("parent-race.so"))
}

/// Runs the CLI in `cwd` under the interposer: `vars` are (WHEN, TARGET,
/// PARENT, SAVED); the replacement is `cwd/protected`.
#[cfg(target_os = "linux")]
fn run_parent_race(so: &Path, cwd: &Path, vars: [&str; 4], args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_zstd"))
        .args(args)
        .current_dir(cwd)
        .env("LD_PRELOAD", so)
        .env("ZSTD_TEST_PARENT_RACE_WHEN", vars[0])
        .env("ZSTD_TEST_PARENT_RACE_TARGET", vars[1])
        .env("ZSTD_TEST_PARENT_RACE_PARENT", vars[2])
        .env("ZSTD_TEST_PARENT_RACE_SAVED", vars[3])
        .env("ZSTD_TEST_PARENT_RACE_REPLACEMENT", cwd.join("protected"))
        .stdin(Stdio::null())
        .output()
        .unwrap()
}

#[cfg(target_os = "linux")]
fn assert_swapped(out: &Output, when: &str, what: &str) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.lines().any(|l| l == format!("parent-race: changed parent on {when}")),
        "{what}: interposer did not fire: {stderr}"
    );
}

/// A fresh scenario directory `dir/name` with `work/` and `protected/`.
#[cfg(target_os = "linux")]
fn scenario(dir: &Path, name: &str) -> PathBuf {
    let s = dir.join(name);
    let _ = fs::remove_dir_all(&s);
    fs::create_dir_all(s.join("work")).unwrap();
    fs::create_dir_all(s.join("protected")).unwrap();
    s
}

fn is_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink())
}

/// S89 + S101 (upstream `41e64e53a`, `dca70ea1c`, cli-tests
/// `file-handling/source-rm-parent-race.sh`): the source's parent is
/// swapped for a symlink to another directory when the source is closed.
/// `--rm` must not remove the file the path now names (S89); since S101 it
/// removes the processed source itself, in the directory it was opened in.
#[test]
#[allow(non_snake_case)]
#[cfg(target_os = "linux")]
fn S89_S101_rm_removes_the_processed_source() {
    let dir = temp_dir("source_rm_race");
    let Some(so) = build_parent_race(&dir, "S89") else {
        let _ = fs::remove_dir_all(&dir);
        return;
    };
    for decompress in [false, true] {
        let what = if decompress { "decompress" } else { "compress" };
        let s = scenario(&dir, what);
        let input = b"attacker content\n";
        let (args, victim): (&[&str], Vec<u8>) = if decompress {
            let frame = run(&["-q", "-c"], &s, input).stdout;
            fs::write(s.join("protected/victim"), &frame).unwrap();
            (&["-q", "-d", "--rm", "-o", "out", "work/victim"], frame)
        } else {
            fs::write(s.join("protected/victim"), b"protected content\n").unwrap();
            (&["-q", "--rm", "-o", "out.zst", "work/victim"], input.to_vec())
        };
        let sentinel = fs::read(s.join("protected/victim")).unwrap();
        fs::write(s.join("work/victim"), &victim).unwrap();
        let out = run_parent_race(&so, &s, ["close", "work/victim", "work", "held"], args);
        assert_swapped(&out, "close", what);
        assert_ok(&out, what);
        assert!(is_symlink(&s.join("work")), "{what}: source parent was not replaced");
        // Re-resolving the source pathname would delete the protected file.
        assert_eq!(fs::read(s.join("protected/victim")).unwrap(), sentinel, "{what}");
        // --rm removed the source itself, from the directory it was opened in.
        assert!(!s.join("held/victim").exists(), "{what}: source was not removed");
        // The processed content was the original input, not the protected file.
        if decompress {
            assert_eq!(fs::read(s.join("out")).unwrap(), input);
        } else {
            let out = run(&["-dcq", "out.zst"], &s, b"");
            assert_ok(&out, "verify");
            assert_eq!(out.stdout, input);
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

/// A frame of `payload_len` bytes, truncated to half its size: decoding
/// writes some output, then fails.
fn truncated_frame(dir: &Path, payload_len: usize) -> Vec<u8> {
    let data: Vec<u8> = (0..payload_len as u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8 % 61).collect();
    let frame = run(&["-q", "-c"], dir, &data).stdout;
    frame[..frame.len() / 2].to_vec()
}

/// S93 + S101 (upstream `4fd7ff9b2`, `dca70ea1c`, cli-tests
/// `file-handling/dst-rm-parent-race.sh`): a failed decompression removes
/// only the partial output it created, from the directory it was created
/// in, after that directory was swapped for a symlink to another one.
/// (Upstream swaps when the output is closed; the port swaps on the first
/// write of its temporary output, before it removes it.)
#[test]
#[allow(non_snake_case)]
#[cfg(target_os = "linux")]
fn S93_S101_failed_output_is_removed_from_its_directory() {
    let dir = temp_dir("dst_rm_race");
    let Some(so) = build_parent_race(&dir, "S93") else {
        let _ = fs::remove_dir_all(&dir);
        return;
    };
    let s = scenario(&dir, "s");
    fs::write(s.join("work/victim.zst"), truncated_frame(&dir, 1 << 20)).unwrap();
    fs::write(s.join("protected/victim"), b"protected content\n").unwrap();
    let out = run_parent_race(&so, &s, ["write", "work/victim", "work", "held"], &["-q", "-d", "work/victim.zst"]);
    assert!(!out.status.success(), "decompressing a truncated frame should fail");
    assert_swapped(&out, "write", "dst");
    assert!(is_symlink(&s.join("work")), "output parent was not replaced");
    // Re-resolving the output pathname would delete the protected file.
    assert_eq!(fs::read(s.join("protected/victim")).unwrap(), b"protected content\n");
    assert_eq!(fs::read_dir(s.join("protected")).unwrap().count(), 1);
    // The partial output was removed, from the directory it was created in.
    let left: Vec<_> = fs::read_dir(s.join("held")).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(left, ["victim.zst"], "partial output was left behind");
    let _ = fs::remove_dir_all(&dir);
}

/// S101 (cli-tests `file-handling/create-parent-race.sh`): right after the
/// source is opened, its parent is swapped for a symlink to another
/// directory. The output still goes next to the source (into what is now
/// `held/`), never into the swapped-in directory; with `-f`, the existing
/// output is checked and replaced next to the source.
#[test]
#[allow(non_snake_case)]
#[cfg(target_os = "linux")]
fn S101_output_is_created_next_to_the_opened_source() {
    let dir = temp_dir("create_race");
    let Some(so) = build_parent_race(&dir, "S101 create") else {
        let _ = fs::remove_dir_all(&dir);
        return;
    };
    let payload = b"chosen content\n";
    let frame = run(&["-q", "-c"], &dir, payload).stdout;
    // Decompression
    let s = scenario(&dir, "dec");
    fs::write(s.join("work/job.zst"), &frame).unwrap();
    let out = run_parent_race(&so, &s, ["open", "work/job.zst", "work", "held"], &["-q", "-d", "work/job.zst"]);
    assert_swapped(&out, "open", "dec");
    assert_ok(&out, "dec");
    assert!(is_symlink(&s.join("work")));
    assert!(!s.join("protected/job").exists(), "decompressed output created in the swapped-in directory");
    assert_eq!(fs::read(s.join("held/job")).unwrap(), payload);
    // Compression
    let s = scenario(&dir, "cmp");
    fs::write(s.join("work/job"), payload).unwrap();
    let out = run_parent_race(&so, &s, ["open", "work/job", "work", "held"], &["-q", "work/job"]);
    assert_swapped(&out, "open", "cmp");
    assert_ok(&out, "cmp");
    assert!(!s.join("protected/job.zst").exists(), "compressed output created in the swapped-in directory");
    assert_eq!(run(&["-dcq", "held/job.zst"], &s, b"").stdout, payload);
    // --force: the existing output is checked and removed next to the source
    let s = scenario(&dir, "force");
    fs::write(s.join("work/job.zst"), &frame).unwrap();
    fs::write(s.join("work/job"), b"stale output\n").unwrap();
    fs::write(s.join("protected/job"), b"protected content\n").unwrap();
    let out = run_parent_race(&so, &s, ["open", "work/job.zst", "work", "held"], &["-q", "-d", "-f", "work/job.zst"]);
    assert_swapped(&out, "open", "force");
    assert_ok(&out, "force");
    assert_eq!(fs::read(s.join("protected/job")).unwrap(), b"protected content\n");
    assert_eq!(fs::read(s.join("held/job")).unwrap(), payload);
    let _ = fs::remove_dir_all(&dir);
}

/// S101 (cli-tests `file-handling/same-file-parent-race.sh`): the output is
/// compared with the source that was opened, not with whatever its
/// pathname resolves to later. Covers the same pathname, a hard link and
/// another spelling of the parent (opened separately from the source)
/// after the parent is swapped right after the source is opened, and the
/// converse: aliases in the swapped-in directory are no false positive.
#[test]
#[allow(non_snake_case)]
#[cfg(target_os = "linux")]
fn S101_same_file_check_uses_the_opened_source() {
    let dir = temp_dir("same_file_race");
    let payload = b"source must survive\n";
    let frame = run(&["-q", "-c"], &dir, payload).stdout;
    // This basic check also runs without the interposer.
    for decompress in [false, true] {
        let name = if decompress { "portable-decompress" } else { "portable-compress" };
        let content: &[u8] = if decompress { &frame } else { payload };
        fs::write(dir.join(name), content).unwrap();
        let dst = format!("./{name}");
        let mut args = vec!["-q", "-f"];
        if decompress {
            args.push("-d");
        }
        args.extend(["-o", &dst, name]);
        let out = run(&args, &dir, b"");
        assert_eq!(out.status.code(), Some(1), "{name}: output alias was not rejected");
        assert!(String::from_utf8_lossy(&out.stderr)
            .contains("Refusing to open an output file which will overwrite the input file"));
        assert_eq!(fs::read(dir.join(name)).unwrap(), content);
    }
    let Some(so) = build_parent_race(&dir, "S101 same-file") else {
        let _ = fs::remove_dir_all(&dir);
        return;
    };
    for decompress in [false, true] {
        for alias in ["same", "hardlink", "renamed-parent"] {
            let what = format!("{}-{alias}", if decompress { "decompress" } else { "compress" });
            let s = scenario(&dir, &what);
            let content: &[u8] = if decompress { &frame } else { payload };
            fs::write(s.join("work/job"), content).unwrap();
            let destination = match alias {
                "same" => "work/job",
                "hardlink" => {
                    fs::hard_link(s.join("work/job"), s.join("work/alias")).unwrap();
                    "work/alias"
                }
                // S150: the parent exists before the rename and is opened
                // separately from the source (was `held/job`, which only
                // exists after the rename; its lookup now fails up front).
                _ => "work/../work/job",
            };
            let mut args = vec!["-q", "-f"];
            if decompress {
                args.push("-d");
            }
            args.extend(["-o", destination, "work/job"]);
            let out = run_parent_race(&so, &s, ["open", "work/job", "work", "held"], &args);
            assert_swapped(&out, "open", &what);
            assert!(is_symlink(&s.join("work")), "{what}: source parent was not replaced");
            assert_eq!(out.status.code(), Some(1), "{what}: output alias was not rejected");
            assert!(String::from_utf8_lossy(&out.stderr)
                .contains("Refusing to open an output file which will overwrite the input file"));
            assert_eq!(fs::read(s.join("held/job")).unwrap(), content, "{what}");
            assert!(!s.join("protected/job").exists(), "{what}: replacement directory was modified");
            if alias == "hardlink" {
                assert_eq!(fs::read(s.join("held/alias")).unwrap(), content, "{what}");
            }
        }
    }
    // Aliases in the replacement directory are no false positive.
    let s = scenario(&dir, "unrelated");
    fs::write(s.join("work/job"), payload).unwrap();
    fs::write(s.join("protected/job"), b"protected sentinel\n").unwrap();
    fs::hard_link(s.join("protected/job"), s.join("protected/job.zst")).unwrap();
    let out = run_parent_race(&so, &s, ["open", "work/job", "work", "held"], &["-q", "-f", "work/job"]);
    assert_swapped(&out, "open", "unrelated");
    assert_ok(&out, "unrelated");
    assert_eq!(fs::read(s.join("protected/job")).unwrap(), b"protected sentinel\n");
    assert_eq!(fs::read(s.join("protected/job.zst")).unwrap(), b"protected sentinel\n");
    assert_eq!(run(&["-dcq", "held/job.zst"], &s, b"").stdout, payload);
    let _ = fs::remove_dir_all(&dir);
}

/// S101 (cli-tests `file-handling/source-size-parent-race.sh`): the source
/// size comes from the opened file. A replacement of a different size
/// behind a swapped parent must not change the compressed content, and
/// `--rm` then removes the processed source.
#[test]
#[allow(non_snake_case)]
#[cfg(target_os = "linux")]
fn S101_source_size_comes_from_the_opened_source() {
    let dir = temp_dir("source_size_race");
    let Some(so) = build_parent_race(&dir, "S101 source-size") else {
        let _ = fs::remove_dir_all(&dir);
        return;
    };
    let gen = |len: usize, seed: u32| -> Vec<u8> {
        let mut state = seed;
        (0..len)
            .map(|i| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                if i % 7 < 4 { (i % 251) as u8 } else { (state >> 16) as u8 }
            })
            .collect()
    };
    let payload = gen(256 << 10, 1);
    for size in [128usize << 10, 384 << 10] {
        let s = scenario(&dir, &format!("{size}"));
        fs::write(s.join("work/job"), &payload).unwrap();
        let sentinel = gen(size, 2);
        fs::write(s.join("protected/job"), &sentinel).unwrap();
        let out = run_parent_race(&so, &s, ["open", "work/job", "work", "held"], &["-q", "--rm", "work/job"]);
        assert_swapped(&out, "open", "source-size");
        assert_ok(&out, "source-size");
        assert!(is_symlink(&s.join("work")));
        assert!(!s.join("protected/job.zst").exists(), "output escaped into the replacement directory");
        assert_eq!(fs::read(s.join("protected/job")).unwrap(), sentinel);
        assert!(run(&["-dcq", "held/job.zst"], &s, b"").stdout == payload, "replacement size {size} changed the content");
        assert!(!s.join("held/job").exists(), "successfully compressed source was not removed");
    }
    let _ = fs::remove_dir_all(&dir);
}

/// S101 (cli-tests `file-handling/search-only-parent-race.sh`): parent
/// directories are opened for name resolution only (Linux `O_PATH`), so a
/// directory with search but no read permission still binds the output,
/// `--rm` and the removal of a failed output. Skipped as root, which
/// bypasses the permission.
#[test]
#[allow(non_snake_case)]
#[cfg(target_os = "linux")]
fn S101_search_only_directories_are_bound() {
    let dir = temp_dir("search_only_race");
    if fs::metadata(&dir).unwrap().uid() == 0 {
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let Some(so) = build_parent_race(&dir, "S101 search-only") else {
        let _ = fs::remove_dir_all(&dir);
        return;
    };
    let payload = b"search permission is sufficient\n";
    let frame = run(&["-q", "-c"], &dir, payload).stdout;
    let restore = |s: &Path| {
        for d in ["held", "work"] {
            if !is_symlink(&s.join(d)) {
                let _ = fs::set_permissions(s.join(d), fs::Permissions::from_mode(0o755));
            }
        }
    };
    for decompress in [false, true] {
        let what = if decompress { "decompress" } else { "compress" };
        let s = scenario(&dir, what);
        let (source, output, content): (&str, &str, &[u8]) =
            if decompress { ("job.zst", "job", &frame) } else { ("job", "job.zst", payload) };
        fs::write(s.join("work").join(source), content).unwrap();
        fs::set_permissions(s.join("work"), fs::Permissions::from_mode(0o300)).unwrap();
        let src = format!("work/{source}");
        let mut args = vec!["-q", "--rm"];
        if decompress {
            args.push("-d");
        }
        args.push(&src);
        let out = run_parent_race(&so, &s, ["open", &src, "work", "held"], &args);
        restore(&s);
        assert_swapped(&out, "open", what);
        assert_ok(&out, what);
        assert!(is_symlink(&s.join("work")), "{what}: source parent was not replaced");
        assert!(!s.join("protected").join(output).exists(), "{what}: output escaped the search-only directory");
        assert!(!s.join("held").join(source).exists(), "{what}: source was not removed");
        if decompress {
            assert_eq!(fs::read(s.join("held/job")).unwrap(), payload);
        } else {
            assert_eq!(run(&["-dcq", "held/job.zst"], &s, b"").stdout, payload);
        }
    }
    // An independently selected, search-only output directory: a failed
    // decompression removes its own partial output after that parent is
    // swapped.
    let s = scenario(&dir, "dst-error");
    fs::write(s.join("input.zst"), truncated_frame(&dir, 1 << 20)).unwrap();
    fs::write(s.join("protected/job"), b"protected output\n").unwrap();
    fs::set_permissions(s.join("work"), fs::Permissions::from_mode(0o300)).unwrap();
    let out = run_parent_race(&so, &s, ["write", "work/job", "work", "held"], &["-q", "-d", "input.zst", "-o", "work/job"]);
    restore(&s);
    assert!(!out.status.success(), "decompressing a truncated frame should fail");
    assert_swapped(&out, "write", "dst-error");
    assert!(is_symlink(&s.join("work")));
    assert_eq!(fs::read(s.join("protected/job")).unwrap(), b"protected output\n");
    assert_eq!(fs::read_dir(s.join("held")).unwrap().count(), 0, "partial output was left in the search-only directory");
    let _ = fs::remove_dir_all(&dir);
}

/// S101 (cli-tests `file-handling/concat-parent-race.sh`): a concatenated
/// output (`-o` with several inputs) stays in the directory it was opened
/// in, created or overwritten, and `--rm` stays disabled. The portable
/// cases run without the interposer; the raced ones swap the output's
/// parent while the output is written (upstream: right after it is
/// stat'ed).
#[test]
#[allow(non_snake_case)]
fn S101_concatenated_output_stays_in_its_directory() {
    let dir = temp_dir("concat_race");
    fs::write(dir.join("first"), b"first input\n").unwrap();
    fs::write(dir.join("second"), b"second input\n").unwrap();
    let expected = b"first input\nsecond input\n".to_vec();
    assert_ok(&run(&["-q", "first", "-o", "first.zst"], &dir, b""), "first");
    assert_ok(&run(&["-q", "second", "-o", "second.zst"], &dir, b""), "second");
    let sentinel = b"protected output\n";
    #[cfg(target_os = "linux")]
    let so = build_parent_race(&dir, "S101 concat");
    #[cfg(not(target_os = "linux"))]
    let so: Option<PathBuf> = None;
    for raced in [false, true] {
        if raced && so.is_none() {
            break;
        }
        for decompress in [false, true] {
            for overwrite in [false, true] {
                let what = format!(
                    "{}-{}-{}",
                    if raced { "race" } else { "portable" },
                    if decompress { "decompress" } else { "compress" },
                    if overwrite { "overwrite" } else { "create" }
                );
                let s = dir.join(&what);
                let _ = fs::remove_dir_all(&s);
                for d in ["source", "work", "protected"] {
                    fs::create_dir_all(s.join(d)).unwrap();
                }
                let (first, second) = if decompress { ("first.zst", "second.zst") } else { ("first", "second") };
                fs::copy(dir.join(first), s.join("source").join(first)).unwrap();
                fs::copy(dir.join(second), s.join("source").join(second)).unwrap();
                fs::write(s.join("protected/combined"), sentinel).unwrap();
                if overwrite {
                    fs::write(s.join("work/combined"), b"stale output\n").unwrap();
                }
                let (src1, src2) = (format!("source/{first}"), format!("source/{second}"));
                let mut args = vec!["-q", "-f", "--rm"];
                if decompress {
                    args.push("-d");
                }
                args.extend([src1.as_str(), src2.as_str(), "-o", "work/combined"]);
                let output = if raced {
                    #[cfg(target_os = "linux")]
                    {
                        let out = run_parent_race(so.as_ref().unwrap(), &s, ["write", "work/combined", "work", "held"], &args);
                        assert_swapped(&out, "write", &what);
                        assert_ok(&out, &what);
                    }
                    assert!(is_symlink(&s.join("work")), "{what}: output parent was not replaced");
                    s.join("held/combined")
                } else {
                    assert_ok(&run(&args, &s, b""), &what);
                    s.join("work/combined")
                };
                let content = fs::read(&output).unwrap();
                if decompress {
                    assert_eq!(content, expected, "{what}");
                } else {
                    let out = run(&["-dcq", output.to_str().unwrap()], &s, b"");
                    assert_eq!(out.stdout, expected, "{what}");
                }
                assert_eq!(fs::read(s.join("protected/combined")).unwrap(), sentinel, "{what}");
                // --rm must remain disabled for concatenated inputs.
                assert_eq!(fs::read(s.join("source").join(first)).unwrap(), fs::read(dir.join(first)).unwrap());
                assert_eq!(fs::read(s.join("source").join(second)).unwrap(), fs::read(dir.join(second)).unwrap());
            }
        }
        if !raced {
            let c = run(&["-qc", "first", "second"], &dir, b"").stdout;
            assert_eq!(run(&["-dcq"], &dir, &c).stdout, expected);
            assert_eq!(run(&["-dcq", "first.zst", "second.zst"], &dir, b"").stdout, expected);
            assert_ok(&run(&["-tq", "first.zst", "second.zst"], &dir, b""), "-t");
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

/// S101 (cli-tests `file-handling/mtime-parent-race.sh`, the `parent`
/// cases): the output gets the source's modification time, and a parent
/// swapped when the output is closed leaves the swapped-in directory's file
/// alone. (The port sets the times on the open output before it is renamed
/// into place, so the `leaf` cases, which swap the output name itself for a
/// link, don't apply: the times are already on the file.)
#[test]
#[allow(non_snake_case)]
fn S101_output_mtime_is_set_on_the_output() {
    let dir = temp_dir("mtime_race");
    let mtime = SystemTime::UNIX_EPOCH + Duration::from_secs(946_684_800);
    let sentinel_mtime = SystemTime::UNIX_EPOCH + Duration::from_secs(978_307_200);
    let set_mtime = |path: &Path, t: SystemTime| {
        let file = fs::File::options().write(true).open(path).unwrap();
        file.set_times(fs::FileTimes::new().set_modified(t)).unwrap();
    };
    let mtime_of = |path: &Path| fs::symlink_metadata(path).unwrap().modified().unwrap();
    fs::write(dir.join("payload"), b"timestamp payload\n").unwrap();
    set_mtime(&dir.join("payload"), mtime);
    assert_ok(&run(&["-q", "payload", "-o", "payload.zst"], &dir, b""), "compress");
    assert_eq!(mtime_of(&dir.join("payload.zst")), mtime);
    assert_ok(&run(&["-dq", "payload.zst", "-o", "decoded"], &dir, b""), "decompress");
    assert_eq!(mtime_of(&dir.join("decoded")), mtime);
    assert_eq!(fs::read(dir.join("decoded")).unwrap(), b"timestamp payload\n");
    #[cfg(target_os = "linux")]
    {
        let Some(so) = build_parent_race(&dir, "S101 mtime") else {
            let _ = fs::remove_dir_all(&dir);
            return;
        };
        for decompress in [false, true] {
            let what = if decompress { "decompress" } else { "compress" };
            let s = scenario(&dir, what);
            let (source, output, from) =
                if decompress { ("job.zst", "job", "payload.zst") } else { ("job", "job.zst", "payload") };
            fs::copy(dir.join(from), s.join("work").join(source)).unwrap();
            set_mtime(&s.join("work").join(source), mtime);
            fs::write(s.join("protected").join(output), b"protected timestamp\n").unwrap();
            set_mtime(&s.join("protected").join(output), sentinel_mtime);
            let (src, dst) = (format!("work/{source}"), format!("work/{output}"));
            let mut args = vec!["-q"];
            if decompress {
                args.push("-d");
            }
            args.extend([src.as_str(), "-o", dst.as_str()]);
            let out = run_parent_race(&so, &s, ["close", &dst, "work", "held"], &args);
            assert_swapped(&out, "close", what);
            assert_ok(&out, what);
            assert!(is_symlink(&s.join("work")));
            assert_eq!(fs::read(s.join("protected").join(output)).unwrap(), b"protected timestamp\n");
            assert_eq!(mtime_of(&s.join("protected").join(output)), sentinel_mtime, "{what}");
            assert_eq!(mtime_of(&s.join("held").join(output)), mtime, "{what}");
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

/// S101 (cli-tests `file-handling/directory-fd-lifetime.sh`, the parts
/// without `--output-dir-flat`, which the CLI doesn't implement): more
/// inputs than the descriptor limit expose leaked directory descriptors.
/// Source and output share their parent descriptor, which must stay
/// usable for `--rm`.
#[test]
#[allow(non_snake_case)]
fn S101_directory_descriptors_are_released() {
    let dir = temp_dir("dirfd_lifetime");
    fs::create_dir(dir.join("same")).unwrap();
    for i in 1..=64 {
        fs::write(dir.join(format!("same/file{i:03}")), b"directory descriptor lifetime\n").unwrap();
    }
    let zstd = env!("CARGO_BIN_EXE_zstd");
    let sh = |script: &str| {
        Command::new("sh").arg("-c").arg(script).arg("sh").arg(zstd).current_dir(&dir).output().unwrap()
    };
    if !sh("ulimit -n 32").status.success() {
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let out = sh("ulimit -n 32 && \"$1\" -q --rm same/*");
    assert_ok(&out, "compress");
    for i in 1..=64 {
        assert!(!dir.join(format!("same/file{i:03}")).exists(), "source remained in the shared directory");
    }
    let out = sh("ulimit -n 32 && \"$1\" -q -d --rm same/*.zst");
    assert_ok(&out, "decompress");
    for i in 1..=64 {
        assert_eq!(fs::read(dir.join(format!("same/file{i:03}"))).unwrap(), b"directory descriptor lifetime\n");
        assert!(!dir.join(format!("same/file{i:03}.zst")).exists());
    }
    let _ = fs::remove_dir_all(&dir);
}
