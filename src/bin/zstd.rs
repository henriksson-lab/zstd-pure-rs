//! `zstd` CLI binary — pure-Rust port of a subset of upstream's
//! `zstd/programs/zstdcli.c`. Supports compression + decompression
//! of `.zst` files end-to-end, raw-content dictionaries via `-D`,
//! XXH64 checksum trailers via `--check` / `--no-check`, verbose
//! ratio reporting via `-v`, and buffered stdin/stdout via `-`.

use clap::{
    error::{ContextKind, ContextValue, ErrorKind}, ArgAction, CommandFactory, Parser};
use std::env;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, BufWriter, IsTerminal, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command as ProcessCommand, ExitCode, Stdio};
use std::sync::atomic::{AtomicI32, Ordering};

// Rust-only: messages to stderr never panic. std's `eprint!` panics when
// the write fails (stderr closed, a full disk, a pipe whose reader left),
// which stopped a batch midway with exit code 101; upstream ignores the
// `fprintf` result. These shadow the std macros for this file.
macro_rules! eprint {
    ($($arg:tt)*) => {{
        let _ = std::io::Write::write_fmt(&mut std::io::stderr(), format_args!($($arg)*));
    }};
}
macro_rules! eprintln {
    () => {{
        let _ = std::io::Write::write_all(&mut std::io::stderr(), b"\n");
    }};
    ($($arg:tt)*) => {{
        let mut stderr = std::io::stderr().lock();
        let _ = std::io::Write::write_fmt(&mut stderr, format_args!($($arg)*));
        let _ = std::io::Write::write_all(&mut stderr, b"\n");
    }};
}

use zstd_pure_rs::common::error::{ERR_getErrorName, ERR_isError};
use zstd_pure_rs::prelude::{
    ErrorCode, ZSTD_CCtx_loadDictionary_byReference, ZSTD_CCtx_setParameter,
    ZSTD_CCtx_setPledgedSrcSize, ZSTD_CStreamInSize, ZSTD_CStreamOutSize, ZSTD_DCtx_loadDictionary_byReference,
    ZSTD_DCtx_reset, ZSTD_DCtx_setFormat, ZSTD_DCtx_setMaxWindowSize, ZSTD_DCtx_setParameter,
    ZSTD_DResetDirective, ZSTD_DStreamInSize, ZSTD_DStreamOutSize, ZSTD_EndDirective,
    ZSTD_FrameHeader, ZSTD_ParamSwitch_e, ZSTD_cParameter, ZSTD_compressStream2, ZSTD_createCCtx, ZSTD_createDCtx,
    ZSTD_dParameter, ZSTD_decompressStream, ZSTD_forceIgnoreChecksum_e, ZSTD_format_e,
    ZSTD_getErrorCode, ZSTD_getFrameHeader, ZSTD_isFrame, ZSTD_maxCLevel, ZSTD_minCLevel,
    ZSTD_FRAMEHEADERSIZE_MAX, ZSTD_WINDOWLOG_MAX_32, ZSTD_WINDOWLOG_MAX_64,
};

fn upstream_version_banner() -> String {
    format!(
        "*** Zstandard CLI ({}-bit) v{}, by Yann Collet ***",
        usize::BITS,
        zstd_pure_rs::ZSTD_VERSION_STRING
    )
}

/// glibc ignores upstream's `setvbuf(f, NULL, _IOFBF, 1 MB)` size and keeps a
/// block-sized buffer, so write errors surface on the write that hits them.
const FILE_OUTPUT_BUFFER_SIZE: usize = 4096;
const DECODE_WINDOW_LOG_MAX: i32 = if usize::BITS == 32 {
    ZSTD_WINDOWLOG_MAX_32 as i32
} else {
    ZSTD_WINDOWLOG_MAX_64 as i32
};

/// Mirror of the most-used `zstd` flags. The subset is kept small on
/// purpose — we add flags as the matching features land.
#[derive(Parser, Debug)]
#[command(
    name = "zstd",
    about = "Pure-Rust port of the zstd CLI — compression, decompression, dict support, and buffered stdin/stdout",
    version = concat!(
        env!("CARGO_PKG_VERSION"),
        " (pure-rust port of libzstd ",
        "1.6.0",
        ")",
    ),
    long_version = concat!(
        env!("CARGO_PKG_VERSION"),
        " (pure-rust port of libzstd ",
        "1.6.0",  // matches ZSTD_VERSION_STRING; gated by `cli_long_version_matches_library_ZSTD_VERSION_STRING` test
        ")",
    ),
    disable_help_subcommand = true,
    args_override_self = true
)]
struct Cli {
    /// Decompress the input (default is compress).
    #[arg(short = 'd', long = "decompress", alias = "uncompress")]
    decompress: bool,

    /// Display full help and exit.
    #[arg(short = 'H', action = ArgAction::SetTrue, hide = true)]
    help_advanced: bool,

    /// Compress the input.
    #[arg(short = 'z', long = "compress", hide = true)]
    compress: bool,

    /// Test compressed input integrity without writing decoded output.
    #[arg(short = 't', long = "test", hide = true)]
    test: bool,

    /// Write output to stdout (even when a file is given).
    #[arg(short = 'c', long = "stdout")]
    stdout: bool,

    /// Force overwrite of existing files.
    #[arg(short = 'f', long = "force")]
    force: bool,

    /// Keep source files after processing. This port never removes inputs by default.
    #[arg(short = 'k', long = "keep", hide = true)]
    keep: bool,

    /// Remove source files after successful file output.
    #[arg(long = "rm", hide = true)]
    rm: bool,

    /// Gzip compatibility: do not store original filename.
    #[arg(short = 'n', hide = true)]
    no_name: bool,

    /// Copy unrecognized input through unchanged when decompressing.
    #[arg(long = "pass-through")]
    pass_through: bool,

    /// Disable pass-through of unrecognized input when decompressing.
    #[arg(long = "no-pass-through")]
    no_pass_through: bool,

    /// Quiet mode.
    #[arg(short = 'q', long = "quiet", action = ArgAction::Count)]
    quiet: u8,

    /// Verbose mode — prints compression ratio on each file.
    #[arg(short = 'v', long = "verbose", action = ArgAction::Count)]
    verbose: u8,

    /// Write output to an explicit file path (mirrors upstream's `-o`).
    #[arg(short = 'o', value_name = "OUTPUT")]
    output_file: Option<PathBuf>,

    #[arg(long = "__zstd_pure_internal_output_file", hide = true)]
    internal_output_file: Option<PathBuf>,

    /// Internal normalized compression level. Users select it with upstream-style -N forms.
    #[arg(long = "level", hide = true)]
    level: Option<i32>,

    /// Internal normalized `--fast[=#]` level.
    #[arg(long = "__zstd_pure_internal_fast", overrides_with = "level", hide = true)]
    fast_level: Option<u32>,

    /// Enable levels beyond 19, up to 22; requires more memory.
    #[arg(long = "ultra")]
    ultra: bool,

    /// Enable long distance matching. The pure-Rust subset treats it as an ultra-level unlock.
    #[arg(long = "long", num_args = 0..=1, require_equals = true, default_missing_value = "27", hide = true)]
    long: Option<String>,

    /// Enable the maximum compression settings.
    #[arg(long = "max")]
    max: bool,

    /// Limit decompression memory (`--memory=#`, `-M#`).
    #[arg(long = "memory", alias = "memlimit", alias = "memlimit-decompress", hide = true)]
    memory: Option<String>,

    /// Path to a raw-content dictionary. Must be the same on the
    /// compressor and decompressor.
    #[arg(short = 'D', value_name = "DICT")]
    dict: Option<PathBuf>,

    #[arg(long = "__zstd_pure_internal_dict", hide = true)]
    internal_dict: Option<PathBuf>,

    /// Add an XXH64 content checksum trailer on compression, and validate it on decompression when present.
    /// This is the upstream CLI default.
    #[arg(short = 'C', long = "check")]
    check: bool,

    /// Disable the default XXH64 content checksum trailer.
    #[arg(long = "no-check")]
    no_check: bool,

    /// Emit the frame content-size field when known.
    #[arg(long = "content-size", hide = true)]
    content_size: bool,

    /// Do not emit the frame content-size field.
    #[arg(long = "no-content-size", hide = true)]
    no_content_size: bool,

    /// Do not emit a dictionary ID in the frame header.
    #[arg(long = "no-dictID", hide = true)]
    no_dict_id: bool,

    /// Accepted upstream knobs that are no-ops in this single-threaded subset.
    #[arg(long = "sparse", hide = true)]
    sparse: bool,

    #[arg(long = "no-sparse", hide = true)]
    no_sparse: bool,

    #[arg(long = "mmap-dict", hide = true)]
    mmap_dict: bool,

    #[arg(long = "no-mmap-dict", hide = true)]
    no_mmap_dict: bool,

    #[arg(long = "progress", hide = true)]
    progress: bool,

    #[arg(long = "no-progress", hide = true)]
    no_progress: bool,

    /// Enable the row match finder for supported compression strategies.
    #[arg(long, overrides_with = "no_row_match_finder", hide_short_help = true)]
    row_match_finder: bool,

    /// Disable the row match finder.
    #[arg(long, hide_short_help = true)]
    no_row_match_finder: bool,

    #[arg(long = "rsyncable", hide = true)]
    rsyncable: bool,

    #[arg(long = "adapt", num_args = 0..=1, require_equals = true, default_missing_value = "", hide = true)]
    adapt: Option<String>,

    #[arg(long = "format", require_equals = true, hide = true)]
    format: Option<String>,

    /// Set the number of compression workers. Use -T0 to select the core count.
    #[arg(short = 'T', long = "threads", value_name = "THREADS", hide_short_help = true)]
    threads: Option<String>,

    /// Disable worker threads and run compression in the caller thread.
    #[arg(long = "single-thread", hide_short_help = true)]
    single_thread: bool,

    /// Select physical (default) or logical cores for -T0.
    /// Outside Linux both modes use the available parallelism.
    #[arg(long = "auto-threads", require_equals = true, value_name = "physical|logical", hide_short_help = true)]
    auto_threads: Option<String>,

    /// Multithreaded job size. Hidden to match upstream's advanced option surface.
    #[arg(long = "jobsize", value_name = "SIZE", hide = true)]
    jobsize: Option<String>,

    /// Advanced zstd compression parameters.
    #[arg(long = "zstd", require_equals = true, hide = true)]
    zstd_params: Option<String>,

    /// Emit / expect magicless-format frames (`ZSTD_f_zstd1_magicless`):
    /// skip the 4-byte magic prefix on compression, and require the
    /// same format on decompression. Saves 4 bytes/frame but breaks
    /// interoperability with standard zstd tools.
    #[arg(long = "magicless")]
    magicless: bool,

    /// Input files. Use `-` for stdin.
    files: Vec<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputDirective {
    Stdout,
    File,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OperationDirective {
    Compress,
    Decompress,
    Test,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TerminalDirective {
    Version,
    ShortHelp,
    LongHelp,
}

fn normalize_level_short_args<I>(args: I) -> Result<Vec<OsString>, String>
where
    I: IntoIterator<Item = OsString>,
{
    let mut options_done = false;
    let mut normalized = Vec::new();
    for arg in args {
        let mut emit_original = true;
        if options_done {
            normalized.push(arg);
            continue;
        }
        if let Some(s) = arg.to_str() {
            if s == "--" {
                options_done = true;
            } else if s.len() > 1 && s.starts_with('-') && !s.starts_with("--") {
                let shorts = &s[1..];
                if !matches!(shorts.chars().next(), Some('D' | 'L' | 'o')) {
                    let mut replacements = Vec::new();
                    let mut chunk = String::new();
                    let mut digits = String::new();
                    let mut saw_digits = false;
                    let mut chars = shorts.chars().peekable();
                    while let Some(c) = chars.next() {
                        if c.is_ascii_digit() {
                            if !chunk.is_empty() {
                                replacements.push(OsString::from(format!("-{chunk}")));
                                chunk.clear();
                            }
                            digits.push(c);
                            saw_digits = true;
                        } else {
                            if !digits.is_empty() {
                                let mut level = digits.parse::<u32>().map_err(|_| {
                                    "error: numeric value overflows 32-bit unsigned int".to_string()
                                })?;
                                digits.clear();
                                if matches!(c, 'K' | 'M' | 'G') {
                                    let shift = match c {
                                        'K' => 10,
                                        'M' => 20,
                                        'G' => 30,
                                        _ => unreachable!(),
                                    };
                                    level = level.checked_mul(1u32 << shift).ok_or_else(|| {
                                        "error: numeric value overflows 32-bit unsigned int"
                                            .to_string()
                                    })?;
                                    if chars.peek() == Some(&'i') {
                                        chars.next();
                                    }
                                    if chars.peek() == Some(&'B') {
                                        chars.next();
                                    }
                                    replacements
                                        .push(OsString::from(format!("--level={}", level as i32)));
                                    continue;
                                }
                                replacements
                                    .push(OsString::from(format!("--level={}", level as i32)));
                                digits.clear();
                            }
                            chunk.push(c);
                        }
                    }
                    if !digits.is_empty() {
                        let level = digits.parse::<u32>().map_err(|_| {
                            "error: numeric value overflows 32-bit unsigned int".to_string()
                        })?;
                        replacements.push(OsString::from(format!("--level={}", level as i32)));
                    }
                    if !chunk.is_empty() {
                        replacements.push(OsString::from(format!("-{chunk}")));
                    }
                    if saw_digits {
                        normalized.extend(replacements);
                        emit_original = false;
                    }
                }
            }
        }
        if emit_original {
            normalized.push(arg);
        }
    }
    Ok(normalized)
}

fn normalize_fast_args<I>(args: I) -> Result<Vec<OsString>, String>
where
    I: IntoIterator<Item = OsString>,
{
    let mut options_done = false;
    let mut normalized = Vec::new();
    for arg in args {
        if options_done {
            normalized.push(arg);
            continue;
        }
        if let Some(s) = arg.to_str() {
            if s == "--" {
                options_done = true;
            } else if s == "--fast" {
                normalized.push(OsString::from("--__zstd_pure_internal_fast=1"));
                continue;
            } else if let Some(value) = s.strip_prefix("--fast=") {
                let (level, _) = read_unsigned_prefix_checked(value)?;
                if level == 0 {
                    return Err(format!("Incorrect parameter: {s}"));
                }
                let max_fast = u32::try_from(-ZSTD_minCLevel()).unwrap_or(0);
                normalized.push(OsString::from(format!(
                    "--__zstd_pure_internal_fast={}",
                    level.min(max_fast)
                )));
                continue;
            }
        }
        normalized.push(arg);
    }
    Ok(normalized)
}

fn read_unsigned_prefix_checked(input: &str) -> Result<(u32, &str), String> {
    let digits_len = input.bytes().take_while(|b| b.is_ascii_digit()).count();
    let mut value = if digits_len == 0 {
        0
    } else {
        input[..digits_len]
            .parse::<u32>()
            .map_err(|_| "error: numeric value overflows 32-bit unsigned int".to_string())?
    };
    let mut rest = &input[digits_len..];
    let shift = match rest.as_bytes().first().copied() {
        Some(b'K') => Some(10),
        Some(b'M') => Some(20),
        Some(b'G') => Some(30),
        _ => None,
    };
    if let Some(shift) = shift {
        value = value
            .checked_mul(1u32 << shift)
            .ok_or_else(|| "error: numeric value overflows 32-bit unsigned int".to_string())?;
        rest = &rest[1..];
        if let Some(after) = rest.strip_prefix('i') {
            rest = after;
        }
        if let Some(after) = rest.strip_prefix('B') {
            rest = after;
        }
    }
    Ok((value, rest))
}

/// Length of the `readU32FromChar` numeric prefix of `s` (digits plus an
/// optional K/M/G multiplier with optional `i` and `B`).
fn numeric_prefix_len(s: &str) -> usize {
    let bytes = s.as_bytes();
    let mut len = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
    if matches!(bytes.get(len), Some(b'K' | b'M' | b'G')) {
        len += 1;
        if bytes.get(len) == Some(&b'i') {
            len += 1;
        }
        if bytes.get(len) == Some(&b'B') {
            len += 1;
        }
    }
    len
}

/// Whether a short-option cluster contains a field option (`-D`, `-o`
/// take a path; `-T`, `-B`, `-M` read a numeric prefix), skipping the
/// numeric level prefixes that can contain `M`/`B` suffix letters.
fn short_cluster_has_field(shorts: &str) -> bool {
    let mut rest = shorts;
    while let Some(c) = rest.chars().next() {
        if c.is_ascii_digit() {
            rest = &rest[numeric_prefix_len(rest)..];
            continue;
        }
        if matches!(c, 'D' | 'o' | 'T' | 'B' | 'M') {
            return true;
        }
        rest = &rest[c.len_utf8()..];
    }
    false
}

fn normalize_attached_field_args<I>(args: I) -> Result<Vec<OsString>, String>
where
    I: IntoIterator<Item = OsString>,
{
    let mut options_done = false;
    let mut iter = args.into_iter();
    let mut normalized = Vec::new();
    while let Some(arg) = iter.next() {
        if options_done {
            normalized.push(arg);
            continue;
        }
        if let Some(s) = arg.to_str() {
            if s == "--" {
                options_done = true;
            } else if let Some(rest) = s.strip_prefix("--auto-threads") {
                // `longCommandWArg` + `NEXT_FIELD`: the value follows `=`,
                // or is the next argument (the rest of this one is ignored).
                let value = match rest.strip_prefix('=') {
                    Some(value) => OsString::from(value),
                    None => {
                        let value = iter
                            .next()
                            .ok_or_else(|| "error: missing command argument ".to_string())?;
                        if value.to_str().is_some_and(|value| value.starts_with('-')) {
                            return Err(
                                "error: command cannot be separated from its argument by another command ".into(),
                            );
                        }
                        value
                    }
                };
                let mut normalized_arg = OsString::from("--auto-threads=");
                normalized_arg.push(value);
                normalized.push(normalized_arg);
                continue;
            } else if (s.len() > 2 || matches!(s, "-T" | "-B" | "-M"))
                && s.starts_with('-')
                && !s.starts_with("--")
                && short_cluster_has_field(&s[1..])
            {
                let mut rest = &s[1..];
                while let Some(c) = rest.chars().next() {
                    if c.is_ascii_digit() {
                        let len = numeric_prefix_len(rest);
                        normalized.push(OsString::from(format!("-{}", &rest[..len])));
                        rest = &rest[len..];
                        continue;
                    }
                    rest = &rest[c.len_utf8()..];
                    match c {
                        'T' | 'B' | 'M' => {
                            // Upstream reads a numeric prefix of the same
                            // argument (`-T` alone means 0); the rest of
                            // the cluster is parsed as further options.
                            let len = numeric_prefix_len(rest);
                            let value = if len == 0 { "0" } else { &rest[..len] };
                            read_unsigned_prefix_checked(value)?;
                            let long = match c {
                                'T' => "--threads",
                                'B' => "--jobsize",
                                _ => "--memory",
                            };
                            normalized.push(OsString::from(format!("{long}={value}")));
                            rest = &rest[len..];
                        }
                        'D' | 'o' => {
                            if let Some(value) = rest.strip_prefix('=') {
                                let long = if c == 'D' {
                                    "--__zstd_pure_internal_dict"
                                } else {
                                    "--__zstd_pure_internal_output_file"
                                };
                                normalized.push(OsString::from(format!("{long}={value}")));
                                break;
                            }
                            normalized.push(OsString::from(format!("-{c}")));
                            let value = iter
                                .next()
                                .ok_or_else(|| "error: missing command argument ".to_string())?;
                            if value.to_str().is_some_and(|value| value.starts_with('-')) {
                                return Err(
                                    "error: command cannot be separated from its argument by another command ".into(),
                                );
                            }
                            normalized.push(value);
                        }
                        '-' => return Err("Incorrect parameter: --".into()),
                        _ => normalized.push(OsString::from(format!("-{c}"))),
                    }
                }
                continue;
            }
        }
        normalized.push(arg);
    }
    Ok(normalized)
}

fn last_checksum_directive(args: &[OsString]) -> Option<bool> {
    let mut last = None;
    for arg in args.iter().skip(1) {
        let Some(arg) = arg.to_str() else {
            continue;
        };
        if arg == "--" {
            break;
        }
        if arg == "--check" {
            last = Some(true);
        } else if arg == "--no-check" {
            last = Some(false);
        } else if let Some(shorts) = arg.strip_prefix('-') {
            if !shorts.starts_with('-') && !shorts.chars().all(|c| c.is_ascii_digit()) {
                for c in shorts.chars() {
                    match c {
                        'C' => last = Some(true),
                        'D' | 'L' | 'o' => break,
                        _ => {}
                    }
                }
            }
        }
    }
    last
}

fn raw_display_level(args: &[OsString]) -> i32 {
    let mut display_level = 2i32;
    let mut i = 1usize;
    while i < args.len() {
        let Some(arg) = args[i].to_str() else {
            i += 1;
            continue;
        };
        if arg == "--" {
            break;
        }
        if arg == "--quiet" {
            display_level -= 1;
        } else if arg == "--verbose" {
            display_level += 1;
        } else if matches!(
            arg,
            "-D" | "-L"
                | "-o"
                | "--__zstd_pure_internal_dict"
                | "--level"
                | "--__zstd_pure_internal_output_file"
        ) {
            i += 1;
        } else if arg.starts_with("--__zstd_pure_internal_dict=")
            || arg.starts_with("--level=")
            || arg.starts_with("--__zstd_pure_internal_output_file=")
        {
        } else if let Some(shorts) = arg.strip_prefix('-') {
            if !shorts.starts_with('-') && !shorts.chars().all(|c| c.is_ascii_digit()) {
                for c in shorts.chars() {
                    match c {
                        'q' => display_level -= 1,
                        'v' => display_level += 1,
                        'D' | 'L' | 'o' => break,
                        _ => {}
                    }
                }
            }
        }
        i += 1;
    }
    display_level
}

#[cfg(test)]
fn raw_quiet_level(args: &[OsString]) -> u8 {
    2i32.saturating_sub(raw_display_level(args)) as u8
}

#[cfg(test)]
fn upstream_version_directive(args: &[OsString]) -> Option<(i32, usize)> {
    upstream_terminal_directive(args).and_then(|(directive, display_level, index)| {
        (directive == TerminalDirective::Version).then_some((display_level, index))
    })
}

fn upstream_terminal_directive(args: &[OsString]) -> Option<(TerminalDirective, i32, usize)> {
    let mut display_level = 2i32;
    for (index, arg) in args.iter().enumerate().skip(1) {
        let Some(arg) = arg.to_str() else {
            continue;
        };
        if arg == "--" {
            break;
        }
        match arg {
            "--version" => return Some((TerminalDirective::Version, display_level, index)),
            "--help" => return Some((TerminalDirective::LongHelp, display_level, index)),
            "--quiet" => {
                display_level -= 1;
                continue;
            }
            "--verbose" => {
                display_level += 1;
                continue;
            }
            _ => {}
        }
        if let Some(shorts) = arg.strip_prefix('-') {
            if !shorts.starts_with('-') && !shorts.chars().all(|c| c.is_ascii_digit()) {
                for c in shorts.chars() {
                    match c {
                        'V' => return Some((TerminalDirective::Version, display_level, index)),
                        'h' => return Some((TerminalDirective::ShortHelp, display_level, index)),
                        'H' => return Some((TerminalDirective::LongHelp, display_level, index)),
                        'q' => display_level -= 1,
                        'v' => display_level += 1,
                        'D' | 'L' | 'o' => break,
                        _ => {}
                    }
                }
            }
        }
    }
    None
}

/// Upstream's `DISPLAYOUT` (`fprintf(stdout, ...)`) for the help and
/// version texts: a failed write is ignored (exit code 0 on `/dev/full`
/// or a closed stdout), except that a reader gone from a pipe ends the
/// process by SIGPIPE. `println!` would panic instead (audit round 10).
fn display_out(text: &str) {
    let mut out = io::stdout().lock();
    if let Err(err) = out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        exit_on_broken_pipe(&err);
    }
}

fn print_upstream_help(directive: TerminalDirective) {
    let help = match directive {
        TerminalDirective::ShortHelp => Cli::command().render_help(),
        TerminalDirective::LongHelp => Cli::command().render_long_help(),
        TerminalDirective::Version => unreachable!("version has a separate printer"),
    };
    display_out(&format!("{help}\n"));
}

fn print_upstream_version(display_level: i32) {
    if display_level < 2 {
        display_out(&format!("{}\n", zstd_pure_rs::ZSTD_VERSION_STRING));
        return;
    }
    let mut banner = upstream_version_banner();
    banner.push('\n');
    if display_level >= 3 {
        banner.push_str("*** supports: zstd, gzip, lz4, lzma, xz \n");
    }
    display_out(&banner);
}

fn validate_args_before_version_exit(
    args: &[OsString],
    version_index: usize,
) -> Result<(), String> {
    let prefix = args[..=version_index].to_vec();
    reject_level_alias_args(&prefix)?;
    reject_long_equals_field_args(&prefix)?;
    reject_long_field_alias_args(&prefix)?;
    reject_format_field_args(&prefix)?;
    reject_empty_adapt_equals_args(&prefix)?;
    let normalized = normalize_attached_field_args(prefix)?;
    reject_attached_separate_field_args(&normalized)
}

fn last_pass_through_directive(args: &[OsString]) -> Option<bool> {
    let mut last = None;
    for arg in args.iter().skip(1) {
        let Some(arg) = arg.to_str() else {
            continue;
        };
        if arg == "--" {
            break;
        }
        if arg == "--pass-through" {
            last = Some(true);
        } else if arg == "--no-pass-through" {
            last = Some(false);
        }
    }
    last
}

fn last_operation_directive(args: &[OsString]) -> Option<OperationDirective> {
    let mut last = None;
    for arg in args.iter().skip(1) {
        let Some(arg) = arg.to_str() else {
            continue;
        };
        if arg == "--" {
            break;
        }
        match arg {
            "--compress" => last = Some(OperationDirective::Compress),
            "--decompress" | "--uncompress" => last = Some(OperationDirective::Decompress),
            "--test" => last = Some(OperationDirective::Test),
            _ => {
                if let Some(shorts) = arg.strip_prefix('-') {
                    if !shorts.starts_with('-') && !shorts.chars().all(|c| c.is_ascii_digit()) {
                        for c in shorts.chars() {
                            match c {
                                'z' => last = Some(OperationDirective::Compress),
                                'd' => last = Some(OperationDirective::Decompress),
                                't' => last = Some(OperationDirective::Test),
                                'D' | 'L' | 'o' => break,
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }
    last
}

fn last_content_size_directive(args: &[OsString]) -> Option<bool> {
    let mut last = None;
    for arg in args.iter().skip(1) {
        let Some(arg) = arg.to_str() else {
            continue;
        };
        if arg == "--" {
            break;
        }
        if arg == "--content-size" {
            last = Some(true);
        } else if arg == "--no-content-size" {
            last = Some(false);
        }
    }
    last
}

fn last_dict_id_directive(args: &[OsString]) -> Option<bool> {
    let mut last = None;
    for arg in args.iter().skip(1) {
        let Some(arg) = arg.to_str() else {
            continue;
        };
        if arg == "--" {
            break;
        }
        if arg == "--no-dictID" {
            last = Some(false);
        }
    }
    last
}

fn last_remove_source_directive(args: &[OsString]) -> Option<bool> {
    let mut last = None;
    for arg in args.iter().skip(1) {
        let Some(arg) = arg.to_str() else {
            continue;
        };
        if arg == "--" {
            break;
        }
        match arg {
            "--rm" => last = Some(true),
            "--keep" => last = Some(false),
            _ => {
                if let Some(shorts) = arg.strip_prefix('-') {
                    if !shorts.starts_with('-') && !shorts.chars().all(|c| c.is_ascii_digit()) {
                        for c in shorts.chars() {
                            match c {
                                'k' => last = Some(false),
                                'D' | 'L' | 'o' => break,
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }
    last
}

fn read_adapt_int_field(input: &str) -> Result<(i32, &str), String> {
    let (negative, input) = if let Some(rest) = input.strip_prefix('-') {
        (true, rest)
    } else {
        (false, input)
    };
    let (parsed, rest) = read_unsigned_prefix_checked(input)
        .map_err(|_| "error: numeric value overflows 32-bit int".to_string())?;
    // S106: values beyond int are rejected instead of wrapping into negative levels.
    if parsed > i32::MAX as u32 {
        return Err("error: numeric value overflows 32-bit int".to_string());
    }
    let parsed = parsed as i32;
    if negative {
        Ok((parsed.wrapping_neg(), rest))
    } else {
        Ok((parsed, rest))
    }
}

fn parse_adapt_parameters(input: &str) -> Result<(i32, i32), String> {
    let mut min = ZSTD_minCLevel();
    let mut max = ZSTD_maxCLevel();
    let mut rest = input;
    loop {
        if let Some(value) = rest.strip_prefix("min=") {
            let parsed;
            (parsed, rest) = read_adapt_int_field(value)?;
            min = parsed;
        } else if let Some(value) = rest.strip_prefix("max=") {
            let parsed;
            (parsed, rest) = read_adapt_int_field(value)?;
            max = parsed;
        } else {
            return Err(format!("Incorrect parameter: --adapt={input}"));
        }
        if let Some(after_comma) = rest.strip_prefix(',') {
            rest = after_comma;
            continue;
        }
        break;
    }
    if !rest.is_empty() {
        return Err(format!("Incorrect parameter: --adapt={input}"));
    }
    // S104/S105: clamp to the supported range of levels, as `-#` and
    // `--fast=#` do, before comparing the bounds, so that one bound alone is
    // clamped too.
    let (min_c_level, max_c_level) = (ZSTD_minCLevel(), ZSTD_maxCLevel());
    if min < min_c_level {
        min = min_c_level;
    }
    if min > max_c_level {
        min = max_c_level;
    }
    if max < min_c_level {
        max = min_c_level;
    }
    if max > max_c_level {
        max = max_c_level;
    }
    if min > max {
        return Err(format!("Incorrect parameter: --adapt={input}"));
    }
    Ok((min, max))
}

fn reject_attached_separate_field_args(args: &[OsString]) -> Result<(), String> {
    let mut i = 1usize;
    while i < args.len() {
        let arg_os = &args[i];
        let Some(arg) = arg_os.to_str() else {
            i += 1;
            continue;
        };
        if arg == "--" {
            break;
        }
        if matches!(
            arg,
            "-D" | "-o" | "--__zstd_pure_internal_dict" | "--__zstd_pure_internal_output_file"
        ) {
            if args
                .get(i + 1)
                .and_then(|value| value.to_str())
                .is_some_and(|value| value.starts_with('-'))
            {
                return Err(
                    "error: command cannot be separated from its argument by another command".into(),
                );
            }
            i += 1;
        }
        i += 1;
    }
    Ok(())
}

fn reject_long_equals_field_args(args: &[OsString]) -> Result<(), String> {
    for arg in args.iter().skip(1) {
        let Some(arg) = arg.to_str() else {
            continue;
        };
        if arg == "--" {
            break;
        }
        if arg.starts_with("--dict=") {
            return Err(format!("Incorrect parameter: {arg}"));
        }
        if arg.starts_with("--output-file=") {
            return Err(format!("Incorrect parameter: {arg}"));
        }
    }
    Ok(())
}

fn reject_long_field_alias_args(args: &[OsString]) -> Result<(), String> {
    for arg in args.iter().skip(1) {
        let Some(arg) = arg.to_str() else {
            continue;
        };
        if arg == "--" {
            break;
        }
        if arg == "--dict" {
            return Err("Incorrect parameter: --dict".into());
        }
        if arg == "--output-file" {
            return Err("Incorrect parameter: --output-file".into());
        }
    }
    Ok(())
}

fn reject_level_alias_args(args: &[OsString]) -> Result<(), String> {
    for arg in args.iter().skip(1) {
        let Some(arg) = arg.to_str() else {
            continue;
        };
        if arg == "--" {
            break;
        }
        if arg == "--level" || arg.starts_with("--level=") {
            return Err(format!("Incorrect parameter: {arg}"));
        }
        if let Some(shorts) = arg.strip_prefix('-') {
            if !shorts.starts_with('-') {
                for c in shorts.chars() {
                    match c {
                        'L' => return Err("Incorrect parameter: -L".into()),
                        'D' | 'o' => break,
                        _ => {}
                    }
                }
            }
        }
    }
    Ok(())
}

fn reject_format_field_args(args: &[OsString]) -> Result<(), String> {
    for arg in args.iter().skip(1) {
        let Some(arg) = arg.to_str() else {
            continue;
        };
        if arg == "--" {
            break;
        }
        if arg == "--format" {
            return Err("Incorrect parameter: --format".into());
        }
    }
    Ok(())
}

fn reject_empty_adapt_equals_args(args: &[OsString]) -> Result<(), String> {
    for arg in args.iter().skip(1) {
        let Some(arg) = arg.to_str() else {
            continue;
        };
        if arg == "--" {
            break;
        }
        if arg == "--adapt=" {
            return Err("Incorrect parameter: --adapt=".into());
        }
    }
    Ok(())
}

fn last_output_directive(args: &[OsString]) -> Option<OutputDirective> {
    let mut last = None;
    let mut i = 1usize;
    while i < args.len() {
        let Some(arg) = args[i].to_str() else {
            i += 1;
            continue;
        };
        if arg == "--" {
            break;
        }
        if arg == "--stdout" || arg == "-c" {
            last = Some(OutputDirective::Stdout);
        } else if arg == "--__zstd_pure_internal_output_file" || arg == "-o" {
            last = Some(OutputDirective::File);
            i += 1;
        } else if arg.starts_with("--__zstd_pure_internal_output_file=") {
            last = Some(OutputDirective::File);
        } else if let Some(shorts) = arg.strip_prefix('-') {
            if !shorts.starts_with('-') && !shorts.chars().all(|c| c.is_ascii_digit()) {
                for c in shorts.chars() {
                    match c {
                        'c' => last = Some(OutputDirective::Stdout),
                        'o' => {
                            last = Some(OutputDirective::File);
                            break;
                        }
                        'D' | 'L' => break,
                        _ => {}
                    }
                }
            }
        }
        i += 1;
    }
    last
}

fn last_path_field(args: &[OsString], short: &str, internal_long: &str) -> Option<PathBuf> {
    let mut last = None;
    let mut i = 1usize;
    while i < args.len() {
        let Some(arg) = args[i].to_str() else {
            i += 1;
            continue;
        };
        if arg == "--" {
            break;
        }
        if arg == short || arg == internal_long {
            if let Some(value) = args.get(i + 1) {
                last = Some(PathBuf::from(value));
            }
            i += 1;
        } else if let Some(value) = arg.strip_prefix(internal_long) {
            if let Some(value) = value.strip_prefix('=') {
                last = Some(PathBuf::from(value));
            }
        }
        i += 1;
    }
    last
}

fn output_file_stdout_mark_is_rejected(args: &[OsString]) -> bool {
    let mut i = 1usize;
    while i < args.len() {
        let Some(arg) = args[i].to_str() else {
            i += 1;
            continue;
        };
        if arg == "--" {
            break;
        }
        if arg == "-o" {
            if args
                .get(i + 1)
                .and_then(|value| value.to_str())
                .is_some_and(|value| value == "-")
            {
                return true;
            }
            i += 1;
        } else if arg == "--output-file=-" {
            return true;
        }
        i += 1;
    }
    false
}

fn compression_extension(format: &str) -> &'static str {
    match format {
        "gzip" => ".gz",
        "xz" => ".xz",
        "lzma" => ".lzma",
        "lz4" => ".lz4",
        _ => ".zst",
    }
}

fn infer_output_path(input: &Path, decompress: bool, format: &str) -> Option<PathBuf> {
    if decompress {
        // Strip recognized decompression suffixes, including tar shorthands.
        // The suffixes are ASCII, so they are stripped from the raw name:
        // a name that is not valid UTF-8 keeps its bytes.
        let s = input.as_os_str();
        for ext in [".tzst", ".tgz", ".txz", ".tlz4"] {
            if let Some(mut stripped) = os_str_strip_suffix(s, ext) {
                if stripped.is_empty() {
                    return None;
                }
                stripped.push(".tar");
                return Some(PathBuf::from(stripped));
            }
        }
        for ext in [".zst", ".zstd", ".gz", ".xz", ".lzma", ".lz4"] {
            if let Some(stripped) = os_str_strip_suffix(s, ext) {
                if stripped.is_empty() {
                    return None;
                }
                return Some(PathBuf::from(stripped));
            }
        }
        None
    } else {
        Some(path_with_suffix(input, compression_extension(format)))
    }
}

/// `name` followed by `suffix`, keeping the bytes of a name that is not
/// valid UTF-8 (upstream concatenates C strings).
fn path_with_suffix(name: &Path, suffix: &str) -> PathBuf {
    let mut s = name.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

/// `s` without the ASCII `suffix`, or `None` if it doesn't end with it.
fn os_str_strip_suffix(s: &std::ffi::OsStr, suffix: &str) -> Option<std::ffi::OsString> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let stripped = s.as_bytes().strip_suffix(suffix.as_bytes())?;
        Some(std::ffi::OsStr::from_bytes(stripped).to_owned())
    }
    #[cfg(not(unix))]
    {
        let stripped = s.to_str()?.strip_suffix(suffix)?;
        Some(stripped.into())
    }
}

fn require_user_confirmation(
    prompt: &str,
    abort_msg: &str,
    acceptable_letters: &[u8],
    has_stdin_input: bool,
) -> Result<(), String> {
    if has_stdin_input {
        eprintln!("stdin is an input - not proceeding.");
        return Err(String::new());
    }

    eprint!("{prompt}");
    io::stderr().flush().map_err(|e| e.to_string())?;
    let stdin = io::stdin();
    let mut stdin = stdin.lock();
    // `getchar()`: `None` is EOF (or a read error).
    let mut getchar = || -> Option<u8> {
        let mut byte = [0u8; 1];
        loop {
            match stdin.read(&mut byte) {
                Ok(1) => return Some(byte[0]),
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                _ => return None,
            }
        }
    };
    let mut ch = getchar();
    // `strchr(acceptableLetters, ch)`, which also finds the terminating NUL.
    let accepted = ch.is_some_and(|c| c == 0 || acceptable_letters.contains(&c));
    // Flush the rest of the line, unless the answer already ended it.
    while ch.is_some_and(|c| c != b'\n') {
        ch = getchar();
    }
    if !accepted {
        eprintln!("{abort_msg} ");
        return Err(String::new());
    }
    Ok(())
}
/// Upstream's `UTIL_setFDStat` + `UTIL_utimeInDir`: the output of a regular
/// source file gets its group, permission bits, owner (best effort) and
/// modification time, with the access time set to now (`UTIL_utimensat`'s
/// `{UTIME_NOW, st_mtim}`). Upstream sets the times by name in the
/// output's parent directory after closing it; here they are set on the
/// open descriptor before the output is renamed into place, which is bound
/// to the same file.
fn transfer_source_stat(file: &File, source: &fs::Metadata) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{fchown, MetadataExt, PermissionsExt};

        let _ = fchown(file, None, Some(source.gid()));
        let _ = file.set_permissions(fs::Permissions::from_mode(source.mode() & 0o777));
        let _ = fchown(file, Some(source.uid()), None);
    }
    #[cfg(unix)]
    {
        use rustix::fs::{Timespec, Timestamps, UTIME_NOW};
        use std::os::unix::fs::MetadataExt;

        let times = Timestamps {
            last_access: Timespec { tv_sec: 0, tv_nsec: UTIME_NOW },
            last_modification: Timespec {
                tv_sec: source.mtime() as _,
                tv_nsec: source.mtime_nsec() as _,
            },
        };
        let _ = rustix::fs::futimens(file, &times);
    }
    #[cfg(not(unix))]
    {
        let _ = file.set_permissions(source.permissions());
        let mut times = fs::FileTimes::new().set_accessed(std::time::SystemTime::now());
        if let Ok(modified) = source.modified() {
            times = times.set_modified(modified);
        }
        let _ = file.set_times(times);
    }
}
/// `ZSTDCLI_NBTHREADS_DEFAULT`: `MAX(1, MIN(4, UTIL_countLogicalCores() / 4))`.
fn upstream_default_nb_workers() -> u32 {
    (util_count_logical_cores() / 4).clamp(1, 4)
}

/// `sysconf(_SC_NPROCESSORS_ONLN)`, which glibc and musl read from
/// `/sys/devices/system/cpu/online` (a list of ranges such as `0-3,8`).
/// Falls back on the standard library's count (`-1` upstream becomes 1).
fn sysconf_nprocessors_onln() -> u32 {
    #[cfg(target_os = "linux")]
    if let Ok(list) = fs::read_to_string("/sys/devices/system/cpu/online") {
        let mut count = 0u32;
        let mut valid = true;
        for range in list.trim().split(',').filter(|range| !range.is_empty()) {
            let (lo, hi) = range.split_once('-').unwrap_or((range, range));
            match (lo.parse::<u32>(), hi.parse::<u32>()) {
                (Ok(lo), Ok(hi)) if lo <= hi => count = count.saturating_add(hi - lo + 1),
                _ => valid = false,
            }
        }
        if valid && count > 0 {
            return count;
        }
    }
    std::thread::available_parallelism().map_or(1, |cores| cores.get() as u32)
}

/// `UTIL_countCores` (util.c, Linux): the online processors, divided by
/// the hyperthreading ratio `siblings / cpu cores` from `/proc/cpuinfo`
/// for the physical count. Like upstream, the first count is kept for the
/// rest of the process, whichever kind was asked.
fn util_count_cores(logical: bool) -> u32 {
    static NUM_CORES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *NUM_CORES.get_or_init(|| {
        let num_cores = sysconf_nprocessors_onln();
        if !cfg!(target_os = "linux") {
            return num_cores;
        }
        let Ok(cpuinfo) = fs::read("/proc/cpuinfo") else {
            return num_cores;
        };
        // `atoi(sep + 1)` of the last "siblings" / "cpu cores" lines.
        let atoi = |text: &[u8]| -> Option<i32> {
            let sep = text.iter().position(|&b| b == b':')?;
            let rest = &text[sep + 1..];
            let rest = &rest[rest.iter().take_while(|b| b.is_ascii_whitespace()).count()..];
            let (negative, rest) = match rest.first() {
                Some(b'-') => (true, &rest[1..]),
                Some(b'+') => (false, &rest[1..]),
                _ => (false, rest),
            };
            let digits = rest.iter().take_while(|b| b.is_ascii_digit()).count();
            let value = std::str::from_utf8(&rest[..digits]).ok()?.parse::<i64>().unwrap_or(0);
            Some(if negative { -value } else { value } as i32)
        };
        let (mut siblings, mut cpu_cores) = (0i32, 0i32);
        // fgets with an 80-byte buffer: a longer line continues as the
        // next "line".
        for line in cpuinfo.split_inclusive(|&b| b == b'\n') {
            for chunk in line.chunks(79) {
                if chunk.starts_with(b"siblings") {
                    match atoi(chunk) {
                        Some(value) => siblings = value,
                        None => return num_cores, // formatting was broken?
                    }
                }
                if chunk.starts_with(b"cpu cores") {
                    match atoi(chunk) {
                        Some(value) => cpu_cores = value,
                        None => return num_cores,
                    }
                }
            }
        }
        let mut ratio = 1i32;
        if siblings != 0 && cpu_cores != 0 && siblings > cpu_cores {
            ratio = siblings / cpu_cores;
        }
        if ratio != 0 && num_cores as i64 > ratio as i64 && !logical {
            return num_cores / ratio as u32;
        }
        num_cores
    })
}

/// `UTIL_countPhysicalCores`.
fn util_count_physical_cores() -> u32 {
    util_count_cores(false)
}

/// `UTIL_countLogicalCores`.
fn util_count_logical_cores() -> u32 {
    util_count_cores(true)
}

/// `readSizeTFromCharChecked` + `readSizeTFromChar`'s overflow error.
fn read_size_t_prefix_checked(input: &str) -> Result<(usize, &str), String> {
    const OVERFLOW: &str = "error: numeric value overflows size_t";
    let digits_len = input.bytes().take_while(|b| b.is_ascii_digit()).count();
    let mut value = 0usize;
    for digit in input[..digits_len].bytes() {
        value = value
            .checked_mul(10)
            .and_then(|v| v.checked_add(usize::from(digit - b'0')))
            .ok_or_else(|| OVERFLOW.to_string())?;
    }
    let mut rest = &input[digits_len..];
    let shift = match rest.as_bytes().first().copied() {
        Some(b'K') => Some(10),
        Some(b'M') => Some(20),
        Some(b'G') => Some(30),
        _ => None,
    };
    if let Some(shift) = shift {
        if value > usize::MAX >> shift {
            return Err(OVERFLOW.to_string());
        }
        value <<= shift;
        rest = &rest[1..];
        if let Some(after) = rest.strip_prefix('i') {
            rest = after;
        }
        if let Some(after) = rest.strip_prefix('B') {
            rest = after;
        }
    }
    Ok((value, rest))
}

/// Upstream's `NEXT_UINT32` / `NEXT_TSIZE` error for trailing characters.
const NUMERIC_SUFFIX_ERROR: &str =
    "error: only numeric values with optional suffixes K, KB, KiB, M, MB, MiB, G, GB, GiB are allowed";

/// `--jobsize=#` (`NEXT_TSIZE(chunkSize)`): a `size_t`, which upstream
/// passes on as `(int)chunkSize`.
fn parse_job_size_value(value: &str) -> Result<usize, String> {
    let (job_size, rest) = read_size_t_prefix_checked(value)?;
    if !rest.is_empty() {
        return Err(NUMERIC_SUFFIX_ERROR.into());
    }
    Ok(job_size)
}

/// zstdcli.c's `NBWORKERS_UNSET`.
const NBWORKERS_UNSET: u32 = u32::MAX;

/// What `threads_directives` collects.
struct ThreadsDirectives {
    nb_workers: Option<u32>,
    single_thread: bool,
    set_threads_non1: bool,
    /// `--auto-threads=logical` (`defaultLogicalCores`).
    default_logical_cores: bool,
}

/// `-T#`, `--threads=#`, `--single-thread` and `--auto-threads`, replayed
/// in command-line order as upstream parses them (arguments already
/// normalized, `-T#` into `--threads=#`, `--auto-threads X` into
/// `--auto-threads=X`): the last `nbWorkers` set (`None`: not set), whether
/// `--single-thread` appeared (`singleThread`, which only stops `-T0` from
/// counting cores), `setThreads_non1` and `defaultLogicalCores`.
fn threads_directives(args: &[OsString]) -> Result<ThreadsDirectives, String> {
    let mut nb_workers = None;
    let mut single_thread = false;
    let mut set_threads_non1 = false;
    let mut default_logical_cores = false;
    let mut i = 1usize;
    while i < args.len() {
        let Some(arg) = args[i].to_str() else {
            i += 1;
            continue;
        };
        if arg == "--" {
            break;
        }
        let value = if arg == "--single-thread" {
            nb_workers = Some(0);
            single_thread = true;
            None
        } else if let Some(mode) = arg.strip_prefix("--auto-threads=") {
            if mode == "logical" {
                default_logical_cores = true;
            }
            None
        } else if let Some(value) = arg.strip_prefix("--threads=") {
            Some(value)
        } else if arg == "--threads" {
            i += 1;
            args.get(i).and_then(|value| value.to_str())
        } else {
            None
        };
        if let Some(value) = value {
            let (workers, rest) = read_unsigned_prefix_checked(value)?;
            if !rest.is_empty() {
                return Err(NUMERIC_SUFFIX_ERROR.into());
            }
            nb_workers = Some(workers);
            set_threads_non1 = workers != 1;
        }
        i += 1;
    }
    Ok(ThreadsDirectives { nb_workers, single_thread, set_threads_non1, default_logical_cores })
}
fn path_is_stdout_mark(path: &Path) -> bool {
    path == Path::new("-")
}

#[cfg(unix)]
fn metadata_is_same_file(left: &fs::Metadata, right: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;

    left.dev() == right.dev() && left.ino() == right.ino()
}

#[cfg(not(unix))]
fn metadata_is_same_file(_left: &fs::Metadata, _right: &fs::Metadata) -> bool {
    false
}

fn existing_files_are_same(left: &Path, right: &Path) -> io::Result<bool> {
    if path_is_stdout_mark(left) || path_is_stdout_mark(right) {
        return Ok(false);
    }
    let right_meta = match fs::metadata(right) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    let left_meta = fs::metadata(left)?;
    if metadata_is_same_file(&left_meta, &right_meta) {
        return Ok(true);
    }
    let left_canon = fs::canonicalize(left)?;
    let right_canon = fs::canonicalize(right)?;
    Ok(left_canon == right_canon)
}
// ---------------------------------------------------------------------
// Directory-relative file operations (util.c `UTIL_*InDir`, upstream
// `20e37a702`). With a parent descriptor, an operation resolves only the
// last path component relative to that directory, even after the
// directory is renamed or replaced at its original pathname. Unbound
// (upstream's dirfd -1: non-unix, or the parent cannot be opened), they
// keep the full-pathname behaviour.
// ---------------------------------------------------------------------

/// A `stat_t` as the CLI uses it: file type and identity (dev/ino, unix
/// only).
#[derive(Clone, Copy, Debug)]
struct PathStat {
    kind: FileKind,
    #[cfg_attr(not(unix), allow(dead_code))]
    dev: u64,
    #[cfg_attr(not(unix), allow(dead_code))]
    ino: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FileKind {
    Regular,
    Directory,
    Symlink,
    Fifo,
    BlockDevice,
    Other,
}

impl PathStat {
    fn from_metadata(meta: &fs::Metadata) -> Self {
        let file_type = meta.file_type();
        let kind = if file_type.is_file() {
            FileKind::Regular
        } else if file_type.is_dir() {
            FileKind::Directory
        } else if file_type.is_symlink() {
            FileKind::Symlink
        } else if is_fifo(meta) {
            FileKind::Fifo
        } else if is_block_device(meta) {
            FileKind::BlockDevice
        } else {
            FileKind::Other
        };
        #[cfg(unix)]
        let (dev, ino) = {
            use std::os::unix::fs::MetadataExt;
            (meta.dev(), meta.ino())
        };
        #[cfg(not(unix))]
        let (dev, ino) = (0, 0);
        PathStat { kind, dev, ino }
    }

    #[cfg(unix)]
    #[allow(clippy::unnecessary_cast)] // `stat_t` field types vary by platform
    fn from_rustix(stat: &rustix::fs::Stat) -> Self {
        use rustix::fs::FileType;
        let kind = match FileType::from_raw_mode(stat.st_mode as rustix::fs::RawMode) {
            FileType::RegularFile => FileKind::Regular,
            FileType::Directory => FileKind::Directory,
            FileType::Symlink => FileKind::Symlink,
            FileType::Fifo => FileKind::Fifo,
            FileType::BlockDevice => FileKind::BlockDevice,
            _ => FileKind::Other,
        };
        PathStat { kind, dev: stat.st_dev as u64, ino: stat.st_ino as u64 }
    }

    fn is_file(&self) -> bool {
        self.kind == FileKind::Regular
    }
}

/// `UTIL_isSameFileStat` for two stats of the same path (a pathname's and
/// an opened file's): dev/ino on unix. Windows' `stat_t` carries no file
/// identity, so upstream compares the names there
/// (`UTIL_isSameFileWin32(path, path)`), which always matches.
#[cfg(unix)]
fn path_stat_is_same_file(left: &PathStat, right: &PathStat) -> bool {
    left.dev == right.dev && left.ino == right.ino
}

#[cfg(not(unix))]
fn path_stat_is_same_file(_left: &PathStat, _right: &PathStat) -> bool {
    true
}

/// A parent directory descriptor from `UTIL_openParentDir`, or unbound
/// (upstream's -1). A descriptor borrowed from `refDir` is shared, and
/// dropping the last handle is `UTIL_closeParentDir`.
#[derive(Clone, Default)]
struct ParentDir {
    #[cfg(unix)]
    fd: Option<std::sync::Arc<std::os::fd::OwnedFd>>,
}

impl ParentDir {
    #[cfg(unix)]
    fn fd(&self) -> Option<&std::os::fd::OwnedFd> {
        self.fd.as_deref()
    }
}

/// `UTIL_baseName`: the last `/`-separated component of `filename`, and
/// the length of the directory prefix before it (separator included).
#[cfg(unix)]
fn util_base_name(filename: &Path) -> (&std::ffi::OsStr, usize) {
    use std::os::unix::ffi::OsStrExt;
    let bytes = filename.as_os_str().as_bytes();
    let base = bytes.iter().rposition(|&b| b == b'/').map_or(0, |sep| sep + 1);
    (std::ffi::OsStr::from_bytes(&bytes[base..]), base)
}

/// `UTIL_openParentDir`: open `filename`'s parent directory, or share
/// `ref_dir` when `ref_name` has a byte-for-byte identical directory
/// prefix (equivalent spellings are not canonicalized). An error when the
/// parent cannot be opened, or `filename` names no file (ends in `/`:
/// `EINVAL`). Platforms without directory-relative operations return an
/// unbound directory, for the pathname fallback.
fn util_open_parent_dir(
    filename: &Path,
    ref_dir: &ParentDir,
    ref_name: Option<&Path>,
) -> io::Result<ParentDir> {
    #[cfg(unix)]
    {
        use rustix::fs::{Mode, OFlags};
        use std::os::unix::ffi::OsStrExt;
        // The directory is only used to resolve names: Linux's O_PATH
        // doesn't require read permission on it (upstream also uses
        // O_SEARCH where it exists, which rustix doesn't expose).
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let flags = OFlags::PATH | OFlags::DIRECTORY | OFlags::CLOEXEC;
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC;
        let (base, prefix_len) = util_base_name(filename);
        if base.is_empty() {
            return Err(io::Error::from_raw_os_error(rustix::io::Errno::INVAL.raw_os_error()));
        }
        let bytes = filename.as_os_str().as_bytes();
        if let (Some(fd), Some(ref_name)) = (&ref_dir.fd, ref_name) {
            let ref_bytes = ref_name.as_os_str().as_bytes();
            if util_base_name(ref_name).1 == prefix_len && ref_bytes[..prefix_len] == bytes[..prefix_len] {
                return Ok(ParentDir { fd: Some(fd.clone()) });
            }
        }
        let dir_name: &[u8] = if prefix_len == 0 { b"." } else { &bytes[..prefix_len] };
        let dir_name = std::ffi::OsStr::from_bytes(dir_name);
        let fd = rustix::fs::open(dir_name, flags, Mode::empty())?;
        Ok(ParentDir { fd: Some(std::sync::Arc::new(fd)) })
    }
    #[cfg(not(unix))]
    {
        let _ = (filename, ref_dir, ref_name);
        Ok(ParentDir::default())
    }
}

/// How `util_open_in_dir` opens a file (upstream's open flags).
#[derive(Clone, Copy)]
enum OpenMode {
    /// `O_RDONLY`.
    Read,
    /// `O_WRONLY` (devices and pipes).
    Write,
    /// `O_WRONLY|O_TRUNC`.
    Truncate,
    /// `O_WRONLY|O_CREAT|O_EXCL` with the given permissions (`None`:
    /// 0666, the default of `File::create`).
    CreateNew(Option<u32>),
}

/// `UTIL_openInDir` (and `UTIL_fopenReadInDir` for `OpenMode::Read`).
fn util_open_in_dir(dir: &ParentDir, filename: &Path, mode: OpenMode) -> io::Result<File> {
    #[cfg(unix)]
    if let Some(fd) = dir.fd() {
        use rustix::fs::{Mode, OFlags};
        let (flags, perms) = match mode {
            OpenMode::Read => (OFlags::RDONLY, 0),
            OpenMode::Write => (OFlags::WRONLY, 0),
            OpenMode::Truncate => (OFlags::WRONLY | OFlags::TRUNC, 0),
            OpenMode::CreateNew(perms) => {
                (OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL, perms.unwrap_or(0o666))
            }
        };
        let mode = Mode::from_raw_mode(perms as rustix::fs::RawMode);
        let base = util_base_name(filename).0;
        return Ok(File::from(rustix::fs::openat(fd, base, flags | OFlags::CLOEXEC, mode)?));
    }
    let _ = dir;
    let mut options = File::options();
    match mode {
        OpenMode::Read => options.read(true),
        OpenMode::Write => options.write(true),
        OpenMode::Truncate => options.write(true).truncate(true),
        OpenMode::CreateNew(_perms) => {
            #[cfg(unix)]
            if let Some(perms) = _perms {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(perms);
            }
            options.write(true).create_new(true)
        }
    };
    options.open(filename)
}

/// `UTIL_removeInDir`.
fn util_remove_in_dir(dir: &ParentDir, filename: &Path) -> io::Result<()> {
    #[cfg(unix)]
    if let Some(fd) = dir.fd() {
        let base = util_base_name(filename).0;
        return Ok(rustix::fs::unlinkat(fd, base, rustix::fs::AtFlags::empty())?);
    }
    let _ = dir;
    fs::remove_file(filename)
}

/// `UTIL_statInDir` (follows symbolic links).
fn util_stat_in_dir(dir: &ParentDir, filename: &Path) -> io::Result<PathStat> {
    #[cfg(unix)]
    if let Some(fd) = dir.fd() {
        let base = util_base_name(filename).0;
        let stat = rustix::fs::statat(fd, base, rustix::fs::AtFlags::empty())?;
        return Ok(PathStat::from_rustix(&stat));
    }
    let _ = dir;
    fs::metadata(filename).map(|meta| PathStat::from_metadata(&meta))
}

/// `UTIL_isLinkInDir`.
fn util_is_link_in_dir(dir: &ParentDir, filename: &Path) -> bool {
    #[cfg(unix)]
    if let Some(fd) = dir.fd() {
        let base = util_base_name(filename).0;
        return rustix::fs::statat(fd, base, rustix::fs::AtFlags::SYMLINK_NOFOLLOW)
            .is_ok_and(|stat| PathStat::from_rustix(&stat).kind == FileKind::Symlink);
    }
    let _ = dir;
    fs::symlink_metadata(filename).is_ok_and(|meta| meta.file_type().is_symlink())
}

/// Rust-only: renames the temporary output over the destination, both in
/// the destination's parent `dir` (upstream writes the destination
/// directly, so it has no rename).
fn util_rename_in_dir(dir: &ParentDir, from: &Path, to: &Path) -> io::Result<()> {
    #[cfg(unix)]
    if let Some(fd) = dir.fd() {
        let from = util_base_name(from).0;
        let to = util_base_name(to).0;
        return Ok(rustix::fs::renameat(fd, from, fd, to)?);
    }
    let _ = dir;
    fs::rename(from, to)
}

/// Rust-only: whether stdin is a regular file (not a pipe or terminal).
fn stdin_is_regular_file() -> bool {
    #[cfg(unix)]
    {
        use std::os::fd::AsFd;
        rustix::fs::fstat(io::stdin().as_fd())
            .is_ok_and(|stat| rustix::fs::FileType::from_raw_mode(stat.st_mode) == rustix::fs::FileType::RegularFile)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Rust-only: whether `path` names the file open as stdin (same device
/// and inode).
fn is_same_file_as_stdin(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::fd::AsFd;
        is_same_file_as_fd(path, io::stdin().as_fd())
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        false
    }
}

/// Rust-only: whether `path` names the file open as stdout.
fn is_same_file_as_stdout(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::fd::AsFd;
        is_same_file_as_fd(path, io::stdout().as_fd())
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        false
    }
}

#[cfg(unix)]
fn is_same_file_as_fd(path: &Path, fd: std::os::fd::BorrowedFd<'_>) -> bool {
    #![allow(clippy::unnecessary_cast)] // `st_dev` / `st_ino` types vary by platform
    use std::os::unix::fs::MetadataExt;
    let Ok(stat) = rustix::fs::fstat(fd) else {
        return false;
    };
    fs::metadata(path).is_ok_and(|meta| meta.dev() == stat.st_dev as u64 && meta.ino() == stat.st_ino as u64)
}

/// Rust-only: `util_rename_in_dir` that fails with `AlreadyExists` instead
/// of replacing an existing destination.
fn util_rename_noreplace_in_dir(dir: &ParentDir, from: &Path, to: &Path) -> io::Result<()> {
    #[cfg(unix)]
    if let Some(fd) = dir.fd() {
        let from = util_base_name(from).0;
        let to = util_base_name(to).0;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        match rustix::fs::renameat_with(fd, from, fd, to, rustix::fs::RenameFlags::NOREPLACE) {
            Ok(()) => return Ok(()),
            Err(err) if err == rustix::io::Errno::INVAL || err == rustix::io::Errno::NOSYS => {}
            Err(err) => return Err(err.into()),
        }
        // Without an atomic no-replace rename: link (fails if the name
        // exists), then remove the temporary name.
        return match rustix::fs::linkat(fd, from, fd, to, rustix::fs::AtFlags::empty()) {
            Ok(()) => {
                let _ = rustix::fs::unlinkat(fd, from, rustix::fs::AtFlags::empty());
                Ok(())
            }
            // A filesystem without hard links (FAT reports EPERM): a plain
            // rename, unless the name exists by now.
            Err(err)
                if err == rustix::io::Errno::PERM
                    || err == rustix::io::Errno::OPNOTSUPP
                    || err == rustix::io::Errno::NOSYS =>
            {
                if rustix::fs::statat(fd, to, rustix::fs::AtFlags::SYMLINK_NOFOLLOW).is_ok() {
                    return Err(io::Error::from(io::ErrorKind::AlreadyExists));
                }
                Ok(rustix::fs::renameat(fd, from, fd, to)?)
            }
            Err(err) => Err(err.into()),
        };
    }
    let _ = dir;
    if fs::symlink_metadata(to).is_ok() {
        return Err(io::Error::from(io::ErrorKind::AlreadyExists));
    }
    fs::rename(from, to)
}

fn resolve_compression_level(level: i32, ultra: bool, display_level: i32) -> i32 {
    let max_level = if ultra { ZSTD_maxCLevel() } else { 19 };
    if level > max_level {
        if display_level >= 2 {
            eprintln!(
                "Warning : compression level higher than max, reduced to {max_level}. Specify --ultra to raise the limit to 22 and use --long=31 for maximum compression. Note that this requires high amounts of memory, and the resulting data might be rejected by third-party decoders and is therefore only recommended for archival purposes. "
            );
        }
        max_level
    } else {
        level
    }
}

/// The memory the xz tool says it needs ("N MiB of memory is required")
/// after a memory limit error.
fn xz_memory_needed_mb(message: &str) -> Option<u64> {
    message
        .split("xz: ")
        .find_map(|line| line.split_once(" MiB of memory is required"))
        .and_then(|(mib, _)| mib.trim().replace(',', "").parse::<u64>().ok())
}

/// Which structure a `FrameWalker` follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WalkFormat {
    /// One .xz stream (liblzma's `lzma_stream_decoder` without
    /// `LZMA_CONCATENATED`).
    Xz,
    /// One LZ4 frame (`LZ4F_decompress` until it returns 0).
    Lz4,
}

/// The part of the structure a `FrameWalker` is reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WalkState {
    Lz4Header,
    Lz4HeaderRest,
    Lz4Block,
    XzStreamHeader,
    XzBlockStart,
    XzBlockHeader,
    XzLzma2Control,
    XzLzma2Uncompressed,
    XzLzma2Compressed,
    XzIndexCount,
    XzIndexRecords,
    XzFooter,
    /// The end of the frame (after the pending skip).
    End,
}

/// Rust-only: finds where one .xz stream or LZ4 frame ends without
/// decoding it, from its block and chunk sizes. Upstream decodes one
/// stream or frame with liblzma / liblz4 and goes on with the next frame
/// in the input (zstd, gzip, ...); the system tool that decodes it here
/// would read the whole rest of the input, so it gets only these bytes.
/// A structure that cannot be followed (malformed, or an .xz block whose
/// size is not given and whose last filter is not LZMA2) gives the tool
/// the rest of the input, which then reports the error as before.
struct FrameWalker {
    state: WalkState,
    /// Bytes still to pass before collecting `need` bytes for `state`.
    skip: u64,
    need: usize,
    header: Vec<u8>,
    /// Rest of the input goes to the tool.
    unbounded: bool,
    lz4_block_checksum: bool,
    lz4_content_checksum: bool,
    xz_check_size: u64,
    /// Size of the current LZMA2 data, or of the index so far.
    xz_count: u64,
    xz_varint: u64,
    xz_varint_len: u32,
    xz_varints_left: u64,
}

impl FrameWalker {
    fn new(format: WalkFormat) -> Self {
        let (state, need) = match format {
            WalkFormat::Lz4 => (WalkState::Lz4Header, 6),
            WalkFormat::Xz => (WalkState::XzStreamHeader, 12),
        };
        FrameWalker {
            state,
            skip: 0,
            need,
            header: Vec::new(),
            unbounded: false,
            lz4_block_checksum: false,
            lz4_content_checksum: false,
            xz_check_size: 0,
            xz_count: 0,
            xz_varint: 0,
            xz_varint_len: 0,
            xz_varints_left: 0,
        }
    }

    fn done(&self) -> bool {
        !self.unbounded && self.state == WalkState::End && self.skip == 0
    }

    /// How many bytes of `data` (the input following the bytes already
    /// walked) belong to the frame; all of them while it does not end.
    fn advance(&mut self, data: &[u8]) -> usize {
        let mut pos = 0usize;
        while pos < data.len() && !self.unbounded && !self.done() {
            if self.skip > 0 {
                let n = self.skip.min((data.len() - pos) as u64);
                pos += n as usize;
                self.skip -= n;
                continue;
            }
            let n = (self.need - self.header.len()).min(data.len() - pos);
            self.header.extend_from_slice(&data[pos..pos + n]);
            pos += n;
            if self.header.len() == self.need {
                let header = std::mem::take(&mut self.header);
                if !self.step(&header) {
                    self.unbounded = true;
                }
            }
        }
        if self.unbounded {
            data.len()
        } else {
            pos
        }
    }

    fn next(&mut self, skip: u64, state: WalkState, need: usize) -> bool {
        self.skip = skip;
        self.state = state;
        self.need = need;
        true
    }

    /// Reads an .xz variable-length integer (at most 9 bytes).
    fn xz_varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
        let mut value = 0u64;
        for i in 0..9 {
            let byte = *buf.get(*pos)?;
            *pos += 1;
            value |= u64::from(byte & 0x7F) << (7 * i);
            if byte & 0x80 == 0 {
                return Some(value);
            }
        }
        None
    }

    /// Consumes the collected `header` for the current state; false when
    /// the structure cannot be followed.
    fn step(&mut self, h: &[u8]) -> bool {
        let pad4 = |n: u64| (4 - n % 4) % 4;
        match self.state {
            WalkState::Lz4Header => {
                let flg = h[4];
                if u32::from_le_bytes([h[0], h[1], h[2], h[3]]) != 0x184D_2204 || flg >> 6 != 1 {
                    return false;
                }
                self.lz4_block_checksum = flg & 0x10 != 0;
                self.lz4_content_checksum = flg & 0x04 != 0;
                let rest = 1 + if flg & 0x08 != 0 { 8 } else { 0 } + if flg & 0x01 != 0 { 4 } else { 0 };
                self.next(0, WalkState::Lz4HeaderRest, rest)
            }
            WalkState::Lz4HeaderRest => self.next(0, WalkState::Lz4Block, 4),
            WalkState::Lz4Block => {
                let word = u32::from_le_bytes([h[0], h[1], h[2], h[3]]);
                if word == 0 {
                    let checksum = if self.lz4_content_checksum { 4 } else { 0 };
                    return self.next(checksum, WalkState::End, 0);
                }
                let size = u64::from(word & 0x7FFF_FFFF);
                let checksum = if self.lz4_block_checksum { 4 } else { 0 };
                self.next(size + checksum, WalkState::Lz4Block, 4)
            }
            WalkState::XzStreamHeader => {
                if h[..6] != [0xFD, b'7', b'z', b'X', b'Z', 0] || h[6] != 0 || h[7] & 0xF0 != 0 {
                    return false;
                }
                const CHECK_SIZES: [u64; 16] = [0, 4, 4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 32, 64, 64, 64];
                self.xz_check_size = CHECK_SIZES[usize::from(h[7] & 0x0F)];
                self.next(0, WalkState::XzBlockStart, 1)
            }
            WalkState::XzBlockStart => {
                if h[0] == 0 {
                    // Index indicator.
                    self.xz_count = 1;
                    self.xz_varint = 0;
                    self.xz_varint_len = 0;
                    return self.next(0, WalkState::XzIndexCount, 1);
                }
                self.next(0, WalkState::XzBlockHeader, usize::from(h[0]) * 4 + 3)
            }
            WalkState::XzBlockHeader => {
                let flags = h[0];
                if flags & 0x3C != 0 {
                    return false;
                }
                let mut pos = 1usize;
                let compressed = if flags & 0x40 != 0 {
                    let Some(size) = Self::xz_varint(h, &mut pos) else {
                        return false;
                    };
                    Some(size)
                } else {
                    None
                };
                if flags & 0x80 != 0 && Self::xz_varint(h, &mut pos).is_none() {
                    return false;
                }
                let mut last_filter = 0u64;
                for _ in 0..=(flags & 3) {
                    let (Some(id), Some(props)) =
                        (Self::xz_varint(h, &mut pos), Self::xz_varint(h, &mut pos))
                    else {
                        return false;
                    };
                    last_filter = id;
                    pos = match usize::try_from(props).ok().and_then(|p| pos.checked_add(p)) {
                        Some(end) if end <= h.len() => end,
                        _ => return false,
                    };
                }
                match compressed {
                    Some(size) => {
                        let Some(skip) = size
                            .checked_add(pad4(size))
                            .and_then(|s| s.checked_add(self.xz_check_size))
                        else {
                            return false;
                        };
                        self.next(skip, WalkState::XzBlockStart, 1)
                    }
                    None if last_filter == 0x21 => {
                        self.xz_count = 0;
                        self.next(0, WalkState::XzLzma2Control, 1)
                    }
                    None => false,
                }
            }
            WalkState::XzLzma2Control => {
                let control = h[0];
                self.xz_count += 1;
                match control {
                    0 => self.next(pad4(self.xz_count) + self.xz_check_size, WalkState::XzBlockStart, 1),
                    1 | 2 => self.next(0, WalkState::XzLzma2Uncompressed, 2),
                    0x80.. => {
                        let props = if (control >> 5) & 3 >= 2 { 1 } else { 0 };
                        self.next(0, WalkState::XzLzma2Compressed, 4 + props)
                    }
                    _ => false,
                }
            }
            WalkState::XzLzma2Uncompressed => {
                let size = u64::from(u16::from_be_bytes([h[0], h[1]])) + 1;
                self.xz_count += 2 + size;
                self.next(size, WalkState::XzLzma2Control, 1)
            }
            WalkState::XzLzma2Compressed => {
                let packed = u64::from(u16::from_be_bytes([h[2], h[3]])) + 1;
                self.xz_count += h.len() as u64 + packed;
                self.next(packed, WalkState::XzLzma2Control, 1)
            }
            WalkState::XzIndexCount | WalkState::XzIndexRecords => {
                let byte = h[0];
                self.xz_count += 1;
                if self.state == WalkState::XzIndexCount {
                    if self.xz_varint_len == 9 {
                        return false;
                    }
                    self.xz_varint |= u64::from(byte & 0x7F) << (7 * self.xz_varint_len);
                    self.xz_varint_len += 1;
                    if byte & 0x80 != 0 {
                        return self.next(0, WalkState::XzIndexCount, 1);
                    }
                    let Some(varints) = self.xz_varint.checked_mul(2) else {
                        return false;
                    };
                    self.xz_varints_left = varints;
                } else if byte & 0x80 == 0 {
                    self.xz_varints_left -= 1;
                }
                if self.xz_varints_left > 0 {
                    return self.next(0, WalkState::XzIndexRecords, 1);
                }
                // Index padding and CRC32, then the stream footer.
                self.next(pad4(self.xz_count) + 4, WalkState::XzFooter, 12)
            }
            WalkState::XzFooter => {
                if h[10..12] != *b"YZ" {
                    return false;
                }
                self.next(0, WalkState::End, 0)
            }
            WalkState::End => false,
        }
    }
}

/// Runs an external (de)compressor over the rest of `input` (with a
/// `walker`: over the frame it delimits), streaming its output into
/// `sink` as it is produced (upstream links the codec library and streams
/// too), so neither side is held in memory. Returns the bytes read and
/// written, or the tool's failure message; a failure to read the input or
/// write the output is a `Fatal` (already printed).
/// Rust-only: `command` in the absolute directories of `PATH`.
fn find_in_absolute_path(command: &str) -> Option<PathBuf> {
    let path = env::var_os("PATH")?;
    env::split_paths(&path)
        .filter(|dir| dir.is_absolute())
        .map(|dir| dir.join(command))
        .find(|candidate| {
            fs::metadata(candidate).is_ok_and(|meta| {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    meta.is_file() && meta.permissions().mode() & 0o111 != 0
                }
                #[cfg(not(unix))]
                {
                    meta.is_file()
                }
            })
        })
}

fn run_filter(
    command: &str,
    args: &[&str],
    input: &mut InBuf,
    sink: &mut Sink,
    format: &str,
    mut walker: Option<FrameWalker>,
) -> Result<Result<(u64, u64), String>, Fatal> {
    // Rust-only: the input's format alone selects the tool, so it is looked
    // up in absolute `PATH` entries only (an empty or relative entry would
    // run a program from the current directory), and its environment
    // options are cleared (upstream links the codecs and runs nothing).
    let Some(program) = find_in_absolute_path(command) else {
        return Ok(Err(format!("{format} support is unavailable: {command} not found")));
    };
    let mut child = match ProcessCommand::new(program)
        .env_remove("XZ_OPT")
        .env_remove("XZ_DEFAULTS")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(e) => return Ok(Err(format!("{format} support is unavailable: {e}"))),
    };
    let (Some(mut stdin), Some(mut stdout), Some(mut stderr)) =
        (child.stdin.take(), child.stdout.take(), child.stderr.take())
    else {
        let _ = child.kill();
        let _ = child.wait();
        return Ok(Err(format!("{format} support is unavailable: pipe not opened")));
    };
    let block = ZSTD_DStreamInSize().max(1);
    let (fed, written, stderr_text) = std::thread::scope(|scope| {
        let spawn_failed = |err: io::Error| format!("{format} encoder/decoder thread failed to start: {err}");
        let reader = std::thread::Builder::new()
            .spawn_scoped(scope, move || -> Result<u64, Fatal> {
                let mut buf = vec![0u8; ZSTD_DStreamOutSize().max(1)];
                let mut total = 0u64;
                loop {
                    match stdout.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            sink.write(&buf[..n])?;
                            total += n as u64;
                        }
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
                Ok(total)
            })
            .map_err(spawn_failed);
        let errors = std::thread::Builder::new()
            .spawn_scoped(scope, move || {
                let mut text = Vec::new();
                let _ = stderr.read_to_end(&mut text);
                text
            })
            .map_err(spawn_failed);
        // Feed the input on this thread; a closed pipe (the tool stopped
        // reading, or the output side failed) ends the feeding.
        let mut fed = Ok((0u64, false));
        if reader.is_ok() && errors.is_ok() {
            let mut total = 0u64;
            fed = loop {
                if walker.as_ref().is_some_and(FrameWalker::done) {
                    break Ok((total, false));
                }
                if let Err(fatal) = input.fill(block) {
                    break Err(fatal);
                }
                if input.loaded() == 0 {
                    break Ok((total, false));
                }
                let n = match walker.as_mut() {
                    Some(walker) => walker.advance(input.data()),
                    None => input.loaded(),
                };
                if stdin.write_all(&input.data()[..n]).is_err() {
                    break Ok((total, true));
                }
                input.consume(n);
                total += n as u64;
            };
        }
        drop(stdin);
        if fed.is_err() || reader.is_err() || errors.is_err() {
            let _ = child.kill();
        }
        let written = match reader {
            Ok(handle) => handle.join().unwrap_or(Err(Fatal(1))).map(Ok),
            Err(msg) => Ok(Err(msg)),
        };
        let stderr_text = match errors {
            Ok(handle) => Ok(handle.join().unwrap_or_default()),
            Err(msg) => Err(msg),
        };
        (fed, written, stderr_text)
    });
    let status = child.wait();
    let (fed, write_failed) = fed?;
    let written = match written? {
        Ok(written) => written,
        Err(msg) => return Ok(Err(msg)),
    };
    let stderr_text = match stderr_text {
        Ok(text) => text,
        Err(msg) => return Ok(Err(msg)),
    };
    match status {
        Ok(status) if status.success() => {}
        Ok(_) => {
            let stderr = String::from_utf8_lossy(&stderr_text);
            let detail = stderr.trim();
            if detail.is_empty() {
                return Ok(Err(format!("{format} encoder/decoder failed")));
            }
            return Ok(Err(format!("{format} encoder/decoder failed: {detail}")));
        }
        Err(e) => return Ok(Err(format!("{format} encoder/decoder failed: {e}"))),
    }
    // The tool stopped reading before the end of its input.
    if write_failed {
        return Ok(Err(format!("{format} encoder/decoder input failed: Broken pipe")));
    }
    Ok(Ok((fed, written)))
}
// ---------------------------------------------------------------------
// Display helpers (upstream `DISPLAYLEVEL` / `EXM_THROW`).
// ---------------------------------------------------------------------

static G_DISPLAY_LEVEL: AtomicI32 = AtomicI32::new(2);

fn g_dl() -> i32 {
    G_DISPLAY_LEVEL.load(Ordering::Relaxed)
}

fn set_g_dl(level: i32) {
    G_DISPLAY_LEVEL.store(level, Ordering::Relaxed);
}

macro_rules! displaylevel {
    ($level:expr, $($arg:tt)*) => {
        if g_dl() >= $level {
            eprint!($($arg)*);
        }
    };
}

/// An upstream `EXM_THROW`: the message is already printed and the
/// process exits with this code once outputs are cleaned up.
#[derive(Debug)]
struct Fatal(i32);

fn exm_throw(code: i32, msg: &str) -> Fatal {
    displaylevel!(1, "zstd: error {code} : {msg} \n");
    Fatal(code)
}

/// `strerror(errno)` text of an I/O error (without Rust's "(os error N)").
fn strerror(err: &io::Error) -> String {
    let text = err.to_string();
    match text.find(" (os error ") {
        Some(idx) => text[..idx].to_string(),
        None => text,
    }
}

/// Upstream leaves SIGPIPE at its default action, so a write to a pipe
/// whose reader has gone (`zstd -dc f | head`) kills it silently. The Rust
/// runtime ignores SIGPIPE, which `run_filter` relies on to see EPIPE from
/// its tools; for the CLI's own output (stdout, a FIFO named as output),
/// the failed write ends the process by the signal, as upstream's would.
fn exit_on_broken_pipe(err: &io::Error) {
    #[cfg(unix)]
    if err.raw_os_error() == Some(rustix::io::Errno::PIPE.raw_os_error()) {
        use std::os::raw::c_int;
        const SIGPIPE: c_int = 13;
        const SIG_DFL: usize = 0;
        extern "C" {
            fn signal(signum: c_int, handler: usize) -> usize;
            fn raise(sig: c_int) -> c_int;
        }
        // SAFETY: plain libc calls with constant arguments; resetting a
        // disposition to SIG_DFL installs no handler. SIGPIPE is 13 on all
        // supported unix targets.
        unsafe {
            signal(SIGPIPE, SIG_DFL);
            raise(SIGPIPE);
        }
    }
    #[cfg(not(unix))]
    let _ = err;
}

const STDIN_MARK: &str = "/*stdin*\\";
const STDOUT_MARK: &str = "/*stdout*\\";

fn src_name(path: &Path) -> String {
    if path == Path::new("-") {
        STDIN_MARK.to_string()
    } else {
        path.display().to_string()
    }
}

/// `UTIL_makeHumanReadableSize`.
fn human_size(size: u64) -> (f64, usize, &'static str) {
    if g_dl() > 3 {
        if size >= 1u64 << 53 {
            return (size as f64 / (1u64 << 20) as f64, 2, " MiB");
        }
        return (size as f64, 0, " B");
    }
    let (value, suffix) = if size >= 1u64 << 60 {
        (size as f64 / (1u64 << 60) as f64, " EiB")
    } else if size >= 1u64 << 50 {
        (size as f64 / (1u64 << 50) as f64, " PiB")
    } else if size >= 1u64 << 40 {
        (size as f64 / (1u64 << 40) as f64, " TiB")
    } else if size >= 1u64 << 30 {
        (size as f64 / (1u64 << 30) as f64, " GiB")
    } else if size >= 1u64 << 20 {
        (size as f64 / (1u64 << 20) as f64, " MiB")
    } else if size >= 1u64 << 10 {
        (size as f64 / (1u64 << 10) as f64, " KiB")
    } else {
        (size as f64, " B")
    };
    let precision = if value >= 100.0 || value as u64 == size {
        0
    } else if value >= 10.0 {
        1
    } else if value > 1.0 {
        2
    } else {
        3
    };
    (value, precision, suffix)
}

// ---------------------------------------------------------------------
// Preferences (upstream `FIO_prefs_t` + `FIO_ctx_t`).
// ---------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CompressionType {
    Zstd,
    Gzip,
    Xz,
    Lzma,
    Lz4,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct CParams {
    window_log: u32,
    chain_log: u32,
    hash_log: u32,
    search_log: u32,
    min_match: u32,
    target_length: u32,
    strategy: u32,
}

/// `compressionParams` plus the `g_*` advanced globals of zstdcli.c.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct AdvParams {
    cparams: CParams,
    overlap_log: Option<u32>,
    ldm_hash_log: u32,
    ldm_min_match: u32,
    ldm_bucket_size_log: Option<u32>,
    ldm_hash_rate_log: Option<u32>,
}

/// `parseCompressionParameters`: returns `Ok(false)` on malformed input.
fn parse_compression_parameters(input: &str, p: &mut AdvParams) -> Result<bool, String> {
    const KEYS: [[&str; 2]; 12] = [
        ["windowLog=", "wlog="],
        ["chainLog=", "clog="],
        ["hashLog=", "hlog="],
        ["searchLog=", "slog="],
        ["minMatch=", "mml="],
        ["targetLength=", "tlen="],
        ["strategy=", "strat="],
        ["overlapLog=", "ovlog="],
        ["ldmHashLog=", "lhlog="],
        ["ldmMinMatch=", "lmml="],
        ["ldmBucketSizeLog=", "lblog="],
        ["ldmHashRateLog=", "lhrlog="],
    ];
    let mut s = input;
    loop {
        let matched = KEYS.iter().enumerate().find_map(|(idx, names)| {
            names
                .iter()
                .find_map(|name| s.strip_prefix(name))
                .map(|rest| (idx, rest))
        });
        let Some((idx, rest)) = matched else {
            return Ok(false);
        };
        let (value, rest) = read_unsigned_prefix_checked(rest)?;
        match idx {
            0 => p.cparams.window_log = value,
            1 => p.cparams.chain_log = value,
            2 => p.cparams.hash_log = value,
            3 => p.cparams.search_log = value,
            4 => p.cparams.min_match = value,
            5 => p.cparams.target_length = value,
            6 => p.cparams.strategy = value,
            7 => p.overlap_log = Some(value),
            8 => p.ldm_hash_log = value,
            9 => p.ldm_min_match = value,
            10 => p.ldm_bucket_size_log = Some(value),
            _ => p.ldm_hash_rate_log = Some(value),
        }
        s = rest;
        match s.strip_prefix(',') {
            Some(after) => s = after,
            None => break,
        }
    }
    Ok(s.is_empty())
}

/// `setMaxCompression` (zstdcli.c).
fn set_max_compression(p: &mut AdvParams) {
    p.cparams = CParams {
        window_log: if usize::BITS == 32 { 30 } else { 31 },
        chain_log: if usize::BITS == 32 { 29 } else { 30 },
        hash_log: 30,
        search_log: if usize::BITS == 32 { 29 } else { 30 },
        min_match: 3,
        target_length: 1 << 17,
        strategy: 9,
    };
    p.overlap_log = Some(9);
    p.ldm_hash_log = 30;
    p.ldm_hash_rate_log = Some(0);
    p.ldm_min_match = 16;
    p.ldm_bucket_size_log = Some(8);
}

/// Replays `--zstd=`, `--long[=#]` and `--max` in command-line order,
/// since each of them can override fields set by the others.
fn advanced_params_from_args(args: &[OsString]) -> Result<AdvParams, String> {
    let mut p = AdvParams::default();
    for arg in args.iter().skip(1) {
        let Some(arg) = arg.to_str() else {
            continue;
        };
        if arg == "--" {
            break;
        }
        if arg == "--max" {
            set_max_compression(&mut p);
        } else if let Some(rest) = arg.strip_prefix("--long") {
            let window_log = if rest.is_empty() {
                27
            } else if let Some(value) = rest.strip_prefix('=') {
                read_unsigned_prefix_checked(value)?.0
            } else {
                continue;
            };
            if p.cparams.window_log == 0 {
                p.cparams.window_log = window_log;
            }
        } else if let Some(value) = arg.strip_prefix("--zstd=") {
            if !parse_compression_parameters(value, &mut p)? {
                return Err(format!("Incorrect parameter: {arg}"));
            }
        }
    }
    Ok(p)
}

/// `init_cLevel`: `ZSTD_CLEVEL`, with upstream's warnings.
fn init_c_level() -> i32 {
    let Some(env) = env::var_os("ZSTD_CLEVEL") else {
        return 3;
    };
    let env = env.to_string_lossy().into_owned();
    let (sign, digits) = if let Some(rest) = env.strip_prefix('-') {
        (-1i32, rest)
    } else if let Some(rest) = env.strip_prefix('+') {
        (1, rest)
    } else {
        (1, env.as_str())
    };
    if digits.starts_with(|c: char| c.is_ascii_digit()) {
        match read_unsigned_prefix_checked(digits) {
            Err(_) => {
                eprintln!("Ignore environment variable setting ZSTD_CLEVEL={env}: numeric value too large ");
                return 3;
            }
            Ok((value, "")) => return sign.wrapping_mul(value as i32),
            Ok(_) => {}
        }
    }
    eprintln!("Ignore environment variable setting ZSTD_CLEVEL={env}: not a valid integer value ");
    3
}

/// `init_nbWorkers`: `ZSTD_NBTHREADS`; warnings are shown at display
/// level `display_level`.
fn init_nb_workers(default: Option<u32>, display_level: i32) -> Option<u32> {
    let Some(env) = env::var_os("ZSTD_NBTHREADS") else {
        return default;
    };
    let env = env.to_string_lossy().into_owned();
    if env.starts_with(|c: char| c.is_ascii_digit()) {
        match read_unsigned_prefix_checked(&env) {
            Err(_) => {
                if display_level >= 2 {
                    eprintln!("Ignore environment variable setting ZSTD_NBTHREADS={env}: numeric value too large ");
                }
                return default;
            }
            Ok((value, "")) => return Some(value),
            Ok(_) => {}
        }
    }
    if display_level >= 2 {
        eprintln!("Ignore environment variable setting ZSTD_NBTHREADS={env}: not a valid unsigned value ");
    }
    default
}

/// Parses a `--memory=` value (`NEXT_UINT32`).
fn parse_memory_value(value: &str) -> Result<u32, String> {
    let (mem, rest) = read_unsigned_prefix_checked(value)?;
    if !rest.is_empty() {
        return Err("error: only numeric values with optional suffixes K, KB, KiB, M, MB, MiB, G, GB, GiB are allowed ".into());
    }
    Ok(mem)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Out {
    Stdout,
    /// Test mode (`nulmark`): nothing is written.
    Null,
    File(PathBuf),
}

impl Out {
    fn name(&self) -> String {
        match self {
            Out::Stdout => STDOUT_MARK.to_string(),
            Out::Null => "/dev/null".to_string(),
            Out::File(path) => path.display().to_string(),
        }
    }
}

struct Prefs {
    ctype: CompressionType,
    magicless: bool,
    test_mode: bool,
    overwrite: bool,
    allow_block_devices: bool,
    remove_src: bool,
    checksum: bool,
    content_size: bool,
    dict_id: bool,
    /// 0: off, 1: auto (regular files), 2: forced by `--sparse`.
    sparse: i32,
    pass_through: Option<bool>,
    mem_limit: u32,
    level: i32,
    ldm: bool,
    row_match_finder: ZSTD_ParamSwitch_e,
    adv: AdvParams,
    nb_workers: i32,
    job_size: i32,
    rsyncable: bool,
    adapt: bool,
    summary_always: bool,
    has_stdin_input: bool,
    has_stdout_output: bool,
    nb_files_total: usize,
    // FIO_ctx_t counters
    nb_files_processed: usize,
    total_in: u64,
    total_out: u64,
}

impl Prefs {
    fn should_display_summary(&self) -> bool {
        g_dl() >= 2 || self.summary_always
    }

    fn should_display_file_summary(&self) -> bool {
        self.should_display_summary() && (self.nb_files_total <= 1 || g_dl() >= 3)
    }

    fn should_display_multiple_file_summary(&self) -> bool {
        self.should_display_summary() && self.nb_files_processed >= 1 && self.nb_files_total > 1
    }
}

// ---------------------------------------------------------------------
// Input buffer (upstream read pool) and output sink (write pool).
// ---------------------------------------------------------------------

/// `ReadPoolCtx_t` in synchronous mode: input arrives in whole jobs of
/// `job_size` bytes, each filled completely (`fread`) unless the input
/// ends, and is coalesced into a buffer of twice that size. Reading
/// whole jobs matters for pipes: an input shorter than one job is read
/// completely before anything is written, so a caller that writes all
/// of stdin before reading stdout cannot deadlock with us however small
/// the pipe buffers are (upstream behaves the same way).
struct InBuf {
    src: Box<dyn Read>,
    buf: Vec<u8>,
    job_size: usize,
    start: usize,
    end: usize,
    reached_eof: bool,
}

impl InBuf {
    fn new(src: Box<dyn Read>, job_size: usize) -> Self {
        let job_size = job_size.max(1);
        Self {
            src,
            buf: vec![0; 2 * job_size],
            job_size,
            start: 0,
            end: 0,
            reached_eof: false,
        }
    }

    fn data(&self) -> &[u8] {
        &self.buf[self.start..self.end]
    }

    fn loaded(&self) -> usize {
        self.end - self.start
    }

    fn consume(&mut self, n: usize) {
        self.start += n;
        debug_assert!(self.start <= self.end);
        if self.start == self.end {
            self.start = 0;
            self.end = 0;
        }
    }

    fn compact(&mut self) {
        if self.start > 0 {
            self.buf.copy_within(self.start..self.end, 0);
            self.end -= self.start;
            self.start = 0;
        }
    }

    /// `AIO_ReadPool_executeReadJob`: reads one job at `end`, looping
    /// like `fread` until the job is full or the input ends.
    fn read_job(&mut self) -> Result<usize, Fatal> {
        if self.reached_eof {
            return Ok(0);
        }
        let job_end = self.end + self.job_size;
        debug_assert!(job_end <= self.buf.len());
        let mut read = 0;
        while self.end < job_end {
            match self.src.read(&mut self.buf[self.end..job_end]) {
                Ok(0) => {
                    self.reached_eof = true;
                    break;
                }
                Ok(n) => {
                    self.end += n;
                    read += n;
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(exm_throw(37, "Read error")),
            }
        }
        Ok(read)
    }

    /// `AIO_ReadPool_fillBuffer`: unless at least `n` bytes (bounded by
    /// the job size) are loaded, appends the next job; returns the bytes
    /// read (0 at the end of the input).
    fn fill(&mut self, n: usize) -> Result<usize, Fatal> {
        let n = n.min(self.job_size);
        if self.loaded() >= n {
            return Ok(0);
        }
        self.compact();
        self.read_job()
    }
}

/// An output file being written. Regular files are written to a
/// temporary sibling that is renamed over the destination on success
/// (and removed otherwise); devices and pipes are written directly.
/// When no temporary sibling can be created (a directory that takes no
/// new entries, or a name too long for the suffix), the destination is
/// opened directly, as upstream always does (`in_place`), and removed
/// when processing fails (upstream's `FIO_removeFile` on error).
/// All of it happens in the destination's parent `dir` (S101), and a
/// failed output is only removed while its name still resolves to the
/// file that was created (`created`, the fstat right after creation; S93).
struct OutFile {
    display: String,
    final_path: PathBuf,
    tmp_path: Option<PathBuf>,
    writer: BufWriter<File>,
    sparse: bool,
    stored_skips: u64,
    source: Option<fs::Metadata>,
    committed: bool,
    in_place: bool,
    dir: ParentDir,
    created: Option<PathStat>,
    /// Rust-only: the destination did not exist when it was checked, so the
    /// temporary output must not replace a file created there since
    /// (upstream creates the destination itself with O_EXCL up front).
    no_replace: bool,
}

/// Upstream `addHandler` / `INThandler` / `clearHandler`: on Ctrl-C, the
/// output file being written is removed, a newline printed and the process
/// exits with code 2. Rust-only: a hidden temporary output is also removed
/// on SIGTERM and SIGHUP (then the signal ends the process as before),
/// since it would otherwise stay behind unseen.
#[cfg(unix)]
mod artefact {
    use std::ffi::{c_char, c_int, c_void, CString, OsStr};
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, Ordering};

    const SIGHUP: c_int = 1;
    const SIGINT: c_int = 2;
    const SIGTERM: c_int = 15;
    const SIG_DFL: usize = 0;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const AT_FDCWD: c_int = -100;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    const AT_FDCWD: c_int = -2;

    extern "C" {
        fn signal(signum: c_int, handler: usize) -> usize;
        fn raise(sig: c_int) -> c_int;
        fn unlinkat(dirfd: c_int, path: *const c_char, flags: c_int) -> c_int;
        fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
        fn _exit(status: c_int) -> !;
    }

    /// The name to remove (owned `CString`, or null) and its directory.
    /// Whoever swaps the pointer out owns it: the handler never frees it,
    /// it ends the process.
    static NAME: AtomicPtr<c_char> = AtomicPtr::new(std::ptr::null_mut());
    static DIR: AtomicI32 = AtomicI32::new(AT_FDCWD);
    static ALSO_TERM: AtomicBool = AtomicBool::new(false);

    extern "C" fn handler(sig: c_int) {
        let name = NAME.swap(std::ptr::null_mut(), Ordering::SeqCst);
        // SAFETY: async-signal-safe libc calls; `name` is a valid C string
        // nobody else frees (see `NAME`).
        unsafe {
            if !name.is_null() {
                unlinkat(DIR.load(Ordering::SeqCst), name, 0);
            }
            if sig == SIGINT {
                write(2, b"\n".as_ptr().cast(), 1);
                _exit(2);
            }
            signal(sig, SIG_DFL);
            raise(sig);
        }
    }

    /// `addHandler`: remove `name` (relative to `dir`, or the working
    /// directory) on Ctrl-C; `temporary` adds SIGTERM and SIGHUP.
    pub(super) fn set(dir: Option<&std::os::fd::OwnedFd>, name: &OsStr, temporary: bool) {
        clear();
        let Ok(name) = CString::new(name.as_bytes()) else {
            return;
        };
        DIR.store(dir.map_or(AT_FDCWD, |fd| fd.as_raw_fd()), Ordering::SeqCst);
        NAME.store(name.into_raw(), Ordering::SeqCst);
        ALSO_TERM.store(temporary, Ordering::SeqCst);
        // SAFETY: installs a handler that only makes async-signal-safe calls.
        unsafe {
            signal(SIGINT, handler as extern "C" fn(c_int) as usize);
            if temporary {
                signal(SIGTERM, handler as extern "C" fn(c_int) as usize);
                signal(SIGHUP, handler as extern "C" fn(c_int) as usize);
            }
        }
    }

    /// `clearHandler` (idempotent).
    pub(super) fn clear() {
        let name = NAME.swap(std::ptr::null_mut(), Ordering::SeqCst);
        if name.is_null() {
            return;
        }
        // SAFETY: resets dispositions to the default (no handler).
        unsafe {
            signal(SIGINT, SIG_DFL);
            if ALSO_TERM.load(Ordering::SeqCst) {
                signal(SIGTERM, SIG_DFL);
                signal(SIGHUP, SIG_DFL);
            }
        }
        // SAFETY: `name` came from `CString::into_raw` in `set`, and was
        // swapped out here, so this is its only owner.
        drop(unsafe { CString::from_raw(name) });
    }
}

#[cfg(not(unix))]
mod artefact {
    pub(super) fn clear() {}
}

impl OutFile {
    /// Registers the file just created for removal on Ctrl-C.
    fn add_handler(&self) {
        #[cfg(unix)]
        {
            let (path, temporary) = match &self.tmp_path {
                Some(tmp) => (tmp, true),
                None if self.in_place => (&self.final_path, false),
                None => return,
            };
            if self.created.is_none() {
                return;
            }
            let dir = self.dir.fd();
            let name = if dir.is_some() { util_base_name(path).0 } else { path.as_os_str() };
            artefact::set(dir, name, temporary);
        }
    }
}

impl Drop for OutFile {
    fn drop(&mut self) {
        artefact::clear();
        if !self.committed {
            let Some(created) = &self.created else {
                return;
            };
            if let Some(tmp) = &self.tmp_path {
                // Rust-only temporary name: removed silently, with the
                // same identity check as `FIO_removeFile`.
                if util_stat_in_dir(&self.dir, tmp)
                    .is_ok_and(|stat| stat.is_file() && path_stat_is_same_file(&stat, created))
                {
                    let _ = util_remove_in_dir(&self.dir, tmp);
                }
            } else if self.in_place {
                let _ = fio_remove_file(&self.dir, &self.final_path, Some(created));
            }
        }
    }
}

impl OutFile {
    fn seek_forward(&mut self, n: u64, code: i32, msg: &str) -> Result<(), Fatal> {
        let n = i64::try_from(n).map_err(|_| exm_throw(code, msg))?;
        self.writer
            .seek(SeekFrom::Current(n))
            .map(|_| ())
            .map_err(|_| exm_throw(code, msg))
    }

    fn write_raw(&mut self, data: &[u8], code: i32, msg: &str) -> Result<(), Fatal> {
        self.writer.write_all(data).map_err(|err| {
            exit_on_broken_pipe(&err);
            exm_throw(code, &format!("{msg} : {}", strerror(&err)))
        })
    }

    /// `FIO_sparseWrite`.
    fn write(&mut self, data: &[u8]) -> Result<(), Fatal> {
        if !self.sparse {
            return self.write_raw(data, 70, "Write error : cannot write block");
        }
        const WORD: usize = std::mem::size_of::<usize>();
        const SEGMENT: usize = 32 * 1024;
        if self.stored_skips > 1 << 30 {
            self.seek_forward(1 << 30, 91, "1 GB skip error (sparse file support)")?;
            self.stored_skips -= 1 << 30;
        }
        let words_end = data.len() / WORD * WORD;
        let mut pos = 0;
        while pos < words_end {
            let seg_end = (pos + SEGMENT).min(words_end);
            let mut nz = pos;
            while nz < seg_end && data[nz..nz + WORD].iter().all(|&b| b == 0) {
                nz += WORD;
            }
            self.stored_skips += (nz - pos) as u64;
            if nz != seg_end {
                self.seek_forward(self.stored_skips, 92, "Sparse skip error ; try --no-sparse")?;
                self.stored_skips = 0;
                self.write_raw(&data[nz..seg_end], 93, "Write error : cannot write block")?;
            }
            pos = seg_end;
        }
        if words_end < data.len() {
            let rest = &data[words_end..];
            let zeros = rest.iter().take_while(|&&b| b == 0).count();
            self.stored_skips += zeros as u64;
            if zeros != rest.len() {
                self.seek_forward(self.stored_skips, 92, "Sparse skip error ; try --no-sparse")?;
                self.write_raw(
                    &rest[zeros..],
                    95,
                    "Write error : cannot write end of decoded block",
                )?;
                self.stored_skips = 0;
            }
        }
        Ok(())
    }

    /// `FIO_sparseWriteEnd`.
    fn sparse_end(&mut self) -> Result<(), Fatal> {
        if self.stored_skips > 0 {
            self.seek_forward(self.stored_skips - 1, 69, "Final skip error (sparse file support)")?;
            self.write_raw(&[0], 69, "Write error : cannot write last zero")?;
            self.stored_skips = 0;
        }
        Ok(())
    }

    /// Finishes the file. `keep` is false when processing failed, in
    /// which case the partial output is discarded. Returns whether
    /// closing succeeded.
    fn close(mut self, keep: bool) -> Result<bool, Fatal> {
        if keep {
            self.sparse_end()?;
            if self.tmp_path.is_none() {
                artefact::clear();
            }
        }
        if let Err(err) = self.writer.flush() {
            exit_on_broken_pipe(&err);
            displaylevel!(1, "zstd: {}: {} \n", self.display, strerror(&err));
            return Ok(false);
        }
        if !keep {
            // Upstream sets the source's stat on its output even after a
            // failure, before trying to remove it (which can fail in a
            // directory without write permission).
            if self.in_place {
                if let Some(source) = &self.source {
                    transfer_source_stat(self.writer.get_ref(), source);
                }
            }
            return Ok(true);
        }
        if let Some(source) = &self.source {
            transfer_source_stat(self.writer.get_ref(), source);
        }
        if let Some(tmp) = &self.tmp_path {
            artefact::clear();
            let renamed = if self.no_replace {
                util_rename_noreplace_in_dir(&self.dir, tmp, &self.final_path)
            } else {
                util_rename_in_dir(&self.dir, tmp, &self.final_path)
            };
            if let Err(err) = renamed {
                if err.kind() == io::ErrorKind::AlreadyExists {
                    displaylevel!(1, "zstd: {} already exists; not overwritten  \n", self.display);
                } else {
                    displaylevel!(1, "zstd: {}: {} \n", self.display, strerror(&err));
                }
                return Ok(false);
            }
        }
        self.committed = true;
        Ok(true)
    }
}

enum Sink {
    Stdout(BufWriter<io::Stdout>),
    File(Box<OutFile>),
    Null,
}

impl Sink {
    fn write(&mut self, data: &[u8]) -> Result<(), Fatal> {
        if data.is_empty() {
            return Ok(());
        }
        match self {
            Sink::Stdout(writer) => writer.write_all(data).map_err(|err| {
                exit_on_broken_pipe(&err);
                exm_throw(70, &format!("Write error : cannot write block : {}", strerror(&err)))
            }),
            Sink::File(file) => file.write(data),
            Sink::Null => Ok(()),
        }
    }

    /// `AIO_WritePool_sparseWriteEnd` at the end of each frame.
    fn sparse_end(&mut self) -> Result<(), Fatal> {
        match self {
            Sink::File(file) => file.sparse_end(),
            _ => Ok(()),
        }
    }

    fn is_stdout(&self) -> bool {
        matches!(self, Sink::Stdout(_))
    }

    fn file_path(&self) -> Option<&Path> {
        match self {
            Sink::File(file) => Some(&file.final_path),
            _ => None,
        }
    }

    fn close(self, keep: bool) -> Result<bool, Fatal> {
        match self {
            Sink::Stdout(mut writer) => match writer.flush() {
                Ok(()) => Ok(true),
                Err(err) => {
                    exit_on_broken_pipe(&err);
                    displaylevel!(1, "zstd: {STDOUT_MARK}: {} \n", strerror(&err));
                    Ok(false)
                }
            },
            Sink::File(file) => file.close(keep),
            Sink::Null => Ok(true),
        }
    }
}

#[cfg(unix)]
fn is_fifo(meta: &fs::Metadata) -> bool {
    use std::os::unix::fs::FileTypeExt;
    meta.file_type().is_fifo()
}

#[cfg(not(unix))]
fn is_fifo(_meta: &fs::Metadata) -> bool {
    false
}

#[cfg(unix)]
fn is_block_device(meta: &fs::Metadata) -> bool {
    use std::os::unix::fs::FileTypeExt;
    meta.file_type().is_block_device()
}

#[cfg(not(unix))]
fn is_block_device(_meta: &fs::Metadata) -> bool {
    false
}

/// `FIO_openSrcFile`. `dir` is the source's parent directory (unbound
/// for stdin).
fn open_src_file(
    prefs: &Prefs,
    dir: &ParentDir,
    src: &Path,
) -> Option<(Box<dyn Read>, Option<fs::Metadata>)> {
    if src == Path::new("-") {
        return Some((Box::new(io::stdin()), None));
    }
    let meta = match util_stat_in_dir(dir, src) {
        Ok(meta) => meta,
        Err(err) => {
            displaylevel!(1, "zstd: can't stat {} : {} -- ignored \n", src.display(), strerror(&err));
            return None;
        }
    };
    if !meta.is_file()
        && meta.kind != FileKind::Fifo
        && !(prefs.allow_block_devices && meta.kind == FileKind::BlockDevice)
    {
        displaylevel!(1, "zstd: {} is not a regular file -- ignored \n", src.display());
        return None;
    }
    let file = match util_open_in_dir(dir, src, OpenMode::Read) {
        Ok(file) => file,
        Err(err) => {
            displaylevel!(1, "zstd: {}: {} \n", src.display(), strerror(&err));
            return None;
        }
    };
    let opened_meta = match file.metadata() {
        Ok(meta) => meta,
        Err(err) => {
            displaylevel!(
                1,
                "zstd: can't stat open file {} : {} -- ignored \n",
                src.display(),
                strerror(&err)
            );
            return None;
        }
    };
    // The pathname may have been replaced since the stat above. Never read
    // a different file or copy the old file's permissions to its output.
    // (`UTIL_isSameFileStat` compares names on Windows, so the check always
    // passes there.)
    if !path_stat_is_same_file(&meta, &PathStat::from_metadata(&opened_meta)) {
        displaylevel!(1, "zstd: {} changed while opening -- ignored\n", src.display());
        return None;
    }
    // Use the opened file's metadata even when its identity is unchanged.
    // In particular, its permissions may have changed before the open.
    Some((Box::new(file), Some(opened_meta)))
}

/// `FIO_openDstFile`. `None` means the file was not opened (message
/// already printed). `dir` is the destination's parent directory;
/// `src_stat` is the fstat of the opened source (`None` without a source
/// file, e.g. stdin), and `source` the stat to transfer to the output.
fn open_dst_file(
    prefs: &Prefs,
    dir: ParentDir,
    src: Option<&Path>,
    src_stat: Option<&fs::Metadata>,
    dst: &Out,
    source: Option<&fs::Metadata>,
    sparse_allowed: bool,
) -> Result<Option<Sink>, Fatal> {
    let path = match dst {
        Out::Null => return Ok(Some(Sink::Null)),
        Out::Stdout => {
            return Ok(Some(Sink::Stdout(BufWriter::with_capacity(
                FILE_OUTPUT_BUFFER_SIZE,
                io::stdout(),
            ))))
        }
        Out::File(path) => path,
    };
    let display = path.display().to_string();

    let dst_stat = util_stat_in_dir(&dir, path).ok();
    let dst_exists = dst_stat.is_some();
    // Compare the opened source with the destination that will actually
    // be modified: resolving either full pathname again could reach a
    // replacement parent. Windows has no file identity in its stat, so the
    // names are compared there (`UTIL_isSameFile`).
    debug_assert!(src_stat.is_none() || src.is_some());
    #[cfg(unix)]
    let same_file = match (&dst_stat, src_stat) {
        (Some(dst_stat), Some(src_stat)) => {
            path_stat_is_same_file(&PathStat::from_metadata(src_stat), dst_stat)
        }
        _ => false,
    };
    #[cfg(not(unix))]
    let same_file = src_stat.is_some()
        && src.is_some_and(|src| existing_files_are_same(src, path).unwrap_or(false));
    if same_file {
        displaylevel!(1, "zstd: Refusing to open an output file which will overwrite the input file \n");
        return Ok(None);
    }

    // A dangling symbolic link counts as an existing file: writing
    // through it would create its target.
    let dst_is_dangling_link = !dst_exists && util_is_link_in_dir(&dir, path);
    // Rust-only: a link to a device or pipe also needs confirmation, as an
    // existing file does (upstream writes through it silently, and `--rm`
    // then deletes the source although the output went to, say, /dev/null
    // or an attacker's pipe in a shared directory).
    // Only with `--rm`: writing through such a link otherwise is wanted;
    // and not for a link to the process's own stdout (`-o /dev/stdout`).
    let dst_is_link_to_special = prefs.remove_src
        && dst_stat
            .as_ref()
            .is_some_and(|meta| !meta.is_file() && meta.kind != FileKind::Directory)
        && util_is_link_in_dir(&dir, path)
        && !is_same_file_as_stdout(path);
    if (dst_stat.as_ref().is_some_and(|meta| meta.is_file())
        || dst_is_dangling_link
        || dst_is_link_to_special)
        && !prefs.overwrite
    {
        if g_dl() <= 1 {
            displaylevel!(1, "zstd: {display} already exists; not overwritten  \n");
            return Ok(None);
        }
        eprint!("zstd: {display} already exists; ");
        if require_user_confirmation(
            "overwrite (y/n) ? ",
            "Not overwritten  \n",
            b"yY",
            prefs.has_stdin_input,
        )
        .is_err()
        {
            return Ok(None);
        }
    }
    if dst_is_dangling_link {
        // Replaced, never written through. An existing regular file is
        // replaced by renaming the temporary output over it.
        let _ = util_remove_in_dir(&dir, path);
    }

    match &dst_stat {
        Some(meta) if meta.kind == FileKind::Directory => {
            displaylevel!(1, "zstd: {display}: Is a directory\n");
            return Ok(None);
        }
        Some(meta) if !meta.is_file() => {
            // Devices and pipes are written in place, without truncation
            // or sparse seeks, and refused if they turned into a regular
            // file since the stat.
            let opened = util_open_in_dir(&dir, path, OpenMode::Write).and_then(|file| {
                if file.metadata().is_ok_and(|meta| meta.is_file()) {
                    Err(io::Error::from_raw_os_error(17)) // EEXIST
                } else {
                    Ok(file)
                }
            });
            return match opened {
                Ok(file) => Ok(Some(Sink::File(Box::new(OutFile {
                    display,
                    final_path: path.clone(),
                    tmp_path: None,
                    writer: BufWriter::with_capacity(FILE_OUTPUT_BUFFER_SIZE, file),
                    sparse: false,
                    stored_skips: 0,
                    source: None,
                    committed: false,
                    in_place: false,
                    dir,
                    created: None,
                    no_replace: false,
                })))),
                Err(err) => {
                    displaylevel!(1, "zstd: {display}: {}\n", strerror(&err));
                    Ok(None)
                }
            };
        }
        _ => {}
    }

    let mut tmp_name = std::ffi::OsString::from(".");
    tmp_name.push(path.file_name().unwrap_or(std::ffi::OsStr::new("out")));
    tmp_name.push(format!(".zstd-tmp.{}", std::process::id()));
    let tmp_path = path.with_file_name(tmp_name);
    // Upstream's TEMPORARY_FILE_PERMISSIONS until the source's are set.
    let perms = if source.is_some() { Some(0o600) } else { None };
    let (file, tmp_path) = match util_open_in_dir(&dir, &tmp_path, OpenMode::CreateNew(perms)) {
        Ok(file) => (file, Some(tmp_path)),
        Err(err) => {
            // No sibling can be created (a directory without write
            // permission, or a name with no room for the temporary
            // suffix). Open the destination itself as upstream does: an
            // existing regular file or link is removed first and the
            // destination created with O_WRONLY|O_CREAT|O_EXCL and `mode`,
            // so output doesn't go to the target of a link. Only a file
            // that could not be removed is opened O_WRONLY|O_TRUNC.
            let is_link = util_is_link_in_dir(&dir, path);
            let opened = match util_stat_in_dir(&dir, path) {
                Ok(meta) if meta.is_file() || is_link => match util_remove_in_dir(&dir, path) {
                    Ok(()) => util_open_in_dir(&dir, path, OpenMode::CreateNew(perms)),
                    // As upstream, through a link too (overwriting it was
                    // confirmed above).
                    Err(_) => util_open_in_dir(&dir, path, OpenMode::Truncate),
                },
                Ok(_) => Err(err),
                Err(_) => util_open_in_dir(&dir, path, OpenMode::CreateNew(perms)),
            };
            match opened {
                Ok(file) => (file, None),
                Err(err) => {
                    displaylevel!(1, "zstd: {display}: {}\n", strerror(&err));
                    return Ok(None);
                }
            }
        }
    };
    // Identity of the file just created: on failure, remove only that one.
    let created = file.metadata().ok().map(|meta| PathStat::from_metadata(&meta));
    let out = Box::new(OutFile {
        display,
        final_path: path.clone(),
        in_place: tmp_path.is_none(),
        tmp_path,
        writer: BufWriter::with_capacity(FILE_OUTPUT_BUFFER_SIZE, file),
        sparse: sparse_allowed && prefs.sparse != 0,
        stored_skips: 0,
        source: source.cloned(),
        committed: false,
        dir,
        created,
        no_replace: dst_stat.is_none(),
    });
    out.add_handler();
    Ok(Some(Sink::File(out)))
}

/// `FIO_openDstDir`: the output's parent directory. Pathname-based output
/// is used only when directory-relative operations are unavailable (and for
/// stdout and test mode), not after an error opening the parent, which is
/// reported (`None`).
fn fio_open_dst_dir(out: &Out, src_dir: &ParentDir, src: Option<&Path>) -> Option<ParentDir> {
    let Out::File(path) = out else {
        return Some(ParentDir::default());
    };
    match util_open_parent_dir(path, src_dir, src) {
        Ok(dir) => Some(dir),
        Err(err) => {
            displaylevel!(1, "zstd: cannot open output directory for {}: {}\n", path.display(), strerror(&err));
            None
        }
    }
}

/// `FIO_removeFile`: unlink `path` in its parent `dir` (unbound: by
/// pathname), even if it's read-only. When `expected` is given, check
/// that `path` still resolves to the file it describes (same device and
/// inode): the source file that was opened and processed under `--rm`,
/// or the output a failed operation created. Without a directory binding,
/// a parent directory swapped since makes `path` name a different file,
/// which is left alone. The check and the unlink are not atomic: the last
/// component can still be replaced in between. `None` when there is no
/// identity to bind to (an existing destination being overwritten). Ok on
/// success or safe refusal.
fn fio_remove_file(dir: &ParentDir, path: &Path, expected: Option<&PathStat>) -> io::Result<()> {
    match util_stat_in_dir(dir, path) {
        Err(_) => {
            displaylevel!(2, "zstd: Failed to stat {} while trying to remove it\n", path.display());
            Ok(())
        }
        Ok(meta) if !meta.is_file() => {
            displaylevel!(2, "zstd: Refusing to remove non-regular file {}\n", path.display());
            Ok(())
        }
        Ok(meta) if expected.is_some_and(|expected| !path_stat_is_same_file(&meta, expected)) => {
            displaylevel!(1, "zstd: {} changed while processing -- ignored for removal\n", path.display());
            Ok(())
        }
        Ok(_) => util_remove_in_dir(dir, path),
    }
}

/// `FIO_multiFilesConcatWarning` (display level cutoff 1). Returns true
/// to abort.
fn multi_files_concat_warning(prefs: &mut Prefs, out: &Out) -> bool {
    if prefs.test_mode || prefs.nb_files_total == 1 {
        return false;
    }
    if prefs.has_stdout_output {
        displaylevel!(2, "zstd: WARNING: all input files will be processed and concatenated into stdout. \n");
    } else {
        displaylevel!(
            2,
            "zstd: WARNING: all input files will be processed and concatenated into a single output file: {} \n",
            out.name()
        );
    }
    displaylevel!(2, "The concatenated output CANNOT regenerate original file names nor directory structure. \n");
    if prefs.remove_src {
        displaylevel!(2, "Since it's a destructive operation, input files will not be removed. \n");
        prefs.remove_src = false;
    }
    if prefs.has_stdout_output || prefs.overwrite {
        return false;
    }
    if g_dl() <= 1 {
        displaylevel!(1, "Concatenating multiple processed inputs into a single output loses file metadata. \n");
        displaylevel!(1, "Aborting. \n");
        return true;
    }
    require_user_confirmation("Proceed? (y/n): ", "Aborting...", b"yY", prefs.has_stdin_input).is_err()
}

/// Concatenating into one of the inputs would destroy it before it is
/// read (upstream truncates it); refuse the whole operation instead.
fn concat_output_is_an_input(files: &[PathBuf], out: &Out) -> bool {
    let Out::File(path) = out else {
        return false;
    };
    if files
        .iter()
        .any(|src| src != Path::new("-") && existing_files_are_same(src, path).unwrap_or(false))
    {
        displaylevel!(1, "zstd: Refusing to open an output file which will overwrite the input file \n");
        return true;
    }
    false
}

/// `FIO_setDictBufferMalloc` + `FIO_getDictFileStat`.
fn load_dictionary(path: &Path) -> Result<(Vec<u8>, fs::Metadata), Fatal> {
    let name = path.display();
    let meta = fs::metadata(path).map_err(|err| {
        exm_throw(31, &format!("Stat failed on dictionary file {name}: {}", strerror(&err)))
    })?;
    if !meta.is_file() {
        return Err(exm_throw(32, &format!("Dictionary {name} must be a regular file.")));
    }
    let mut file = File::open(path).map_err(|err| {
        exm_throw(33, &format!("Couldn't open dictionary {name}: {}", strerror(&err)))
    })?;
    const DICTSIZE_MAX: u64 = 32 << 20;
    if meta.len() > DICTSIZE_MAX {
        return Err(exm_throw(
            34,
            &format!("Dictionary file {name} is too large (> {DICTSIZE_MAX} bytes)"),
        ));
    }
    // Upstream reads exactly the size the stat gave (`fread` of
    // `fileSize` bytes), whatever the file holds by now: a file that
    // reports a smaller size (e.g. in /proc) or grows is not read further.
    let file_size = meta.len();
    let mut dict = Vec::with_capacity(file_size as usize);
    let read = (&mut file).take(file_size).read_to_end(&mut dict);
    match read {
        Ok(n) if n as u64 == file_size => {}
        Ok(_) => {
            // A short `fread` without an error: upstream prints the
            // unchanged errno.
            return Err(exm_throw(35, &format!("Error reading dictionary file {name} : Success")));
        }
        Err(err) => {
            return Err(exm_throw(
                35,
                &format!("Error reading dictionary file {name} : {}", strerror(&err)),
            ))
        }
    }
    Ok((dict, meta))
}

fn check_zstd(rc: usize) -> Result<usize, Fatal> {
    if ERR_isError(rc) {
        Err(exm_throw(11, ERR_getErrorName(rc)))
    } else {
        Ok(rc)
    }
}

// ---------------------------------------------------------------------
// Compression (`FIO_createCResources`, `FIO_compressZstdFrame`, ...).
// ---------------------------------------------------------------------

struct CRess {
    cctx: Box<zstd_pure_rs::prelude::ZSTD_CCtx>,
    dict: Option<(PathBuf, fs::Metadata)>,
    out_buf: Vec<u8>,
}

fn create_cresources(prefs: &Prefs, dict_path: Option<&Path>) -> Result<CRess, Fatal> {
    let mut cctx = ZSTD_createCCtx()
        .ok_or_else(|| exm_throw(30, "allocation error : can't create ZSTD_CCtx"))?;
    let dict = dict_path.map(load_dictionary).transpose()?;

    let mut cp = prefs.adv.cparams;
    if prefs.adapt && !prefs.ldm && cp.window_log == 0 {
        cp.window_log = 23; // ADAPT_WINDOWLOG_DEFAULT
    }
    let adv = &prefs.adv;
    let mut params = vec![
        (ZSTD_cParameter::ZSTD_c_contentSizeFlag, i32::from(prefs.content_size)),
        (ZSTD_cParameter::ZSTD_c_dictIDFlag, i32::from(prefs.dict_id)),
        (ZSTD_cParameter::ZSTD_c_checksumFlag, i32::from(prefs.checksum)),
        (ZSTD_cParameter::ZSTD_c_compressionLevel, prefs.level),
        (ZSTD_cParameter::ZSTD_c_targetCBlockSize, 0),
        (ZSTD_cParameter::ZSTD_c_srcSizeHint, 0),
        (ZSTD_cParameter::ZSTD_c_enableLongDistanceMatching, i32::from(prefs.ldm)),
        (ZSTD_cParameter::ZSTD_c_ldmHashLog, adv.ldm_hash_log as i32),
        (ZSTD_cParameter::ZSTD_c_ldmMinMatch, adv.ldm_min_match as i32),
    ];
    if let Some(v) = adv.ldm_bucket_size_log {
        params.push((ZSTD_cParameter::ZSTD_c_ldmBucketSizeLog, v as i32));
    }
    if let Some(v) = adv.ldm_hash_rate_log {
        params.push((ZSTD_cParameter::ZSTD_c_ldmHashRateLog, v as i32));
    }
    params.extend([
        (ZSTD_cParameter::ZSTD_c_useRowMatchFinder, prefs.row_match_finder as i32),
        (ZSTD_cParameter::ZSTD_c_windowLog, cp.window_log as i32),
        (ZSTD_cParameter::ZSTD_c_chainLog, cp.chain_log as i32),
        (ZSTD_cParameter::ZSTD_c_hashLog, cp.hash_log as i32),
        (ZSTD_cParameter::ZSTD_c_searchLog, cp.search_log as i32),
        (ZSTD_cParameter::ZSTD_c_minMatch, cp.min_match as i32),
        (ZSTD_cParameter::ZSTD_c_targetLength, cp.target_length as i32),
        (ZSTD_cParameter::ZSTD_c_strategy, cp.strategy as i32),
        (ZSTD_cParameter::ZSTD_c_literalCompressionMode, 0),
        (ZSTD_cParameter::ZSTD_c_enableDedicatedDictSearch, 1),
        (ZSTD_cParameter::ZSTD_c_nbWorkers, prefs.nb_workers),
        (ZSTD_cParameter::ZSTD_c_jobSize, prefs.job_size),
    ]);
    if let Some(v) = adv.overlap_log {
        params.push((ZSTD_cParameter::ZSTD_c_overlapLog, v as i32));
    }
    params.push((ZSTD_cParameter::ZSTD_c_rsyncable, i32::from(prefs.rsyncable)));
    if prefs.magicless {
        params.push((
            ZSTD_cParameter::ZSTD_c_format,
            ZSTD_format_e::ZSTD_f_zstd1_magicless as i32,
        ));
    }
    for (param, value) in params {
        check_zstd(ZSTD_CCtx_setParameter(&mut cctx, param, value))?;
    }
    let dict = match dict {
        Some((bytes, meta)) => {
            check_zstd(ZSTD_CCtx_loadDictionary_byReference(&mut cctx, &bytes))?;
            Some((dict_path.unwrap().to_path_buf(), meta))
        }
        None => None,
    };
    Ok(CRess {
        cctx,
        dict,
        out_buf: vec![0; ZSTD_CStreamOutSize()],
    })
}

/// `FIO_compressZstdFrame`: returns (bytes read, bytes written).
fn compress_zstd_frame(
    ress: &mut CRess,
    input: &mut InBuf,
    sink: &mut Sink,
    file_size: Option<u64>,
) -> Result<(u64, u64), Fatal> {
    if let Some(size) = file_size {
        check_zstd(ZSTD_CCtx_setPledgedSrcSize(&mut ress.cctx, size))?;
    }
    let in_size = ZSTD_CStreamInSize();
    let mut read_size = 0u64;
    let mut compressed = 0u64;
    loop {
        read_size += input.fill(in_size)? as u64;
        let end = input.loaded() == 0 || Some(read_size) == file_size;
        let directive = if end {
            ZSTD_EndDirective::ZSTD_e_end
        } else {
            ZSTD_EndDirective::ZSTD_e_continue
        };
        let loaded = input.loaded();
        let mut in_pos = 0usize;
        let mut still_to_flush = 1usize;
        while in_pos != loaded || (end && still_to_flush != 0) {
            let mut out_pos = 0usize;
            still_to_flush = check_zstd(ZSTD_compressStream2(
                &mut ress.cctx,
                &mut ress.out_buf,
                &mut out_pos,
                input.data(),
                &mut in_pos,
                directive,
            ))?;
            sink.write(&ress.out_buf[..out_pos])?;
            compressed += out_pos as u64;
        }
        input.consume(loaded);
        if end {
            break;
        }
    }
    if let Some(size) = file_size {
        if read_size != size {
            return Err(exm_throw(
                27,
                &format!("Read error : Incomplete read : {read_size} / {size} B"),
            ));
        }
    }
    Ok((read_size, compressed))
}

/// `FIO_compressFilename_internal`: returns (bytes read, bytes written).
fn compress_filename_internal(
    prefs: &Prefs,
    ress: &mut CRess,
    input: &mut InBuf,
    sink: &mut Sink,
    src: &Path,
    file_size: Option<u64>,
) -> Result<(u64, u64), Fatal> {
    match prefs.ctype {
        CompressionType::Zstd => compress_zstd_frame(ress, input, sink, file_size),
        CompressionType::Gzip => Err(exm_throw(
            20,
            &format!(
                "zstd: {}: file cannot be compressed as gzip (zstd compiled without ZSTD_GZCOMPRESS) -- ignored \n",
                src_name(src)
            ),
        )),
        CompressionType::Lz4 => Err(exm_throw(
            20,
            &format!(
                "zstd: {}: file cannot be compressed as lz4 (zstd compiled without ZSTD_LZ4COMPRESS) -- ignored \n",
                src_name(src)
            ),
        )),
        CompressionType::Xz | CompressionType::Lzma => {
            // The system `xz` uses liblzma with upstream's preset and check.
            let format = if prefs.ctype == CompressionType::Xz { "xz" } else { "lzma" };
            let level = format!("-{}", prefs.level.clamp(0, 9));
            run_filter(
                "xz",
                &["-zc", &format!("--format={format}"), &level],
                input,
                sink,
                format,
                None,
            )?
            .map_err(|err| exm_throw(84, &format!("zstd: {}: {err}", src_name(src))))
        }
    }
}

enum Dst<'a> {
    Open(&'a mut Sink),
    Name(Out),
}

/// `FIO_compressFilename_srcFile` + `FIO_compressFilename_dstFile`.
fn compress_src_file(
    prefs: &mut Prefs,
    ress: &mut CRess,
    dst: Dst<'_>,
    src: &Path,
) -> Result<i32, Fatal> {
    let is_stdin = src == Path::new("-");
    if !is_stdin {
        if let Ok(meta) = fs::metadata(src) {
            if meta.is_dir() {
                displaylevel!(1, "zstd: {} is a directory -- ignored \n", src.display());
                return Ok(1);
            }
            if let Some((dict_path, dict_meta)) = &ress.dict {
                if metadata_is_same_file(&meta, dict_meta) {
                    displaylevel!(1, "zstd: cannot use {} as an input file and dictionary \n", src.display());
                    let _ = dict_path;
                    return Ok(1);
                }
            }
        }
    }
    // Bind both parents before opening a potentially blocking source.
    let src_dir = if is_stdin {
        ParentDir::default()
    } else {
        util_open_parent_dir(src, &ParentDir::default(), None).unwrap_or_default()
    };
    let dst_dir = match &dst {
        Dst::Name(out) => match fio_open_dst_dir(out, &src_dir, Some(src)) {
            Some(dir) => dir,
            None => return Ok(1),
        },
        Dst::Open(_) => ParentDir::default(),
    };
    let Some((reader, src_meta)) = open_src_file(prefs, &src_dir, src) else {
        return Ok(1);
    };
    // The opened source's size, not a fresh lookup of its pathname.
    let file_size = src_meta.as_ref().filter(|meta| meta.is_file()).map(|meta| meta.len());
    let mut input = InBuf::new(reader, ZSTD_CStreamInSize());

    let (result, dst_name) = match dst {
        Dst::Open(sink) => {
            if sink.file_path().is_some_and(|out| {
                !is_stdin && existing_files_are_same(src, out).unwrap_or(false)
            }) {
                displaylevel!(1, "zstd: Refusing to open an output file which will overwrite the input file \n");
                return Ok(1);
            }
            let name = if sink.is_stdout() {
                STDOUT_MARK.to_string()
            } else {
                sink.file_path().map(|p| p.display().to_string()).unwrap_or_default()
            };
            let sizes = compress_filename_internal(prefs, ress, &mut input, sink, src, file_size)?;
            (sizes, name)
        }
        Dst::Name(out) => {
            let transfer = !is_stdin
                && out != Out::Stdout
                && src_meta.as_ref().is_some_and(|meta| meta.is_file());
            let source = if transfer { src_meta.as_ref() } else { None };
            let Some(mut sink) =
                open_dst_file(prefs, dst_dir, Some(src), src_meta.as_ref(), &out, source, false)?
            else {
                return Ok(1);
            };
            let sizes = compress_filename_internal(prefs, ress, &mut input, &mut sink, src, file_size)?;
            if !sink.close(true)? {
                return Ok(1);
            }
            (sizes, out.name())
        }
    };
    // The source is closed before `--rm` removes it (upstream's `fclose`).
    drop(input);
    let (read, written) = result;
    prefs.total_in += read;
    prefs.total_out += written;
    if prefs.should_display_file_summary() {
        let (iv, ip, is) = human_size(read);
        let (ov, op, os) = human_size(written);
        if read == 0 {
            eprintln!(
                "{:<20} :  ({:6.*}{} => {:6.*}{}, {}) ",
                src_name(src),
                ip,
                iv,
                is,
                op,
                ov,
                os,
                dst_name
            );
        } else {
            eprintln!(
                "{:<20} :{:6.2}%   ({:6.*}{} => {:6.*}{}, {}) ",
                src_name(src),
                written as f64 / read as f64 * 100.0,
                ip,
                iv,
                is,
                op,
                ov,
                os,
                dst_name
            );
        }
    }
    if prefs.remove_src && !is_stdin {
        let expected = src_meta.as_ref().map(PathStat::from_metadata);
        if let Err(err) = fio_remove_file(&src_dir, src, expected.as_ref()) {
            return Err(exm_throw(1, &format!("zstd: {}: {}", src.display(), strerror(&err))));
        }
    }
    Ok(0)
}

fn compress_filenames(
    prefs: &mut Prefs,
    files: &[PathBuf],
    out: Option<Out>,
    suffix: &str,
    dict_path: Option<&Path>,
) -> Result<i32, Fatal> {
    let mut ress = create_cresources(prefs, dict_path)?;
    if files.len() == 1 {
        if let Some(out) = out {
            return compress_src_file(prefs, &mut ress, Dst::Name(out), &files[0]);
        }
    }
    let mut error = 0;
    if let Some(out) = out {
        if multi_files_concat_warning(prefs, &out) || concat_output_is_an_input(files, &out) {
            return Ok(1);
        }
        // Rust keeps the output's parent directory for the final rename
        // (upstream only uses the shared output through its stream).
        let Some(dst_dir) = fio_open_dst_dir(&out, &ParentDir::default(), None) else {
            return Ok(1);
        };
        match open_dst_file(prefs, dst_dir, None, None, &out, None, false)? {
            None => error = 1,
            Some(mut sink) => {
                for src in files {
                    let status = compress_src_file(prefs, &mut ress, Dst::Open(&mut sink), src)?;
                    if status == 0 {
                        prefs.nb_files_processed += 1;
                    }
                    error |= status;
                }
                if !sink.close(true)? {
                    return Err(exm_throw(
                        29,
                        &format!("Write error (close failed) : cannot properly close {}", out.name()),
                    ));
                }
            }
        }
    } else {
        for src in files {
            let dst = if src == Path::new("-") {
                Out::Stdout
            } else {
                Out::File(path_with_suffix(src, suffix))
            };
            let status = compress_src_file(prefs, &mut ress, Dst::Name(dst), src)?;
            if status == 0 {
                prefs.nb_files_processed += 1;
            }
            error |= status;
        }
    }
    if prefs.should_display_multiple_file_summary() {
        let (iv, ip, is) = human_size(prefs.total_in);
        let (ov, op, os) = human_size(prefs.total_out);
        if prefs.total_in == 0 {
            eprintln!(
                "{:3} files compressed : ({:6.*}{:>4} => {:6.*}{:>4})",
                prefs.nb_files_processed, ip, iv, is, op, ov, os
            );
        } else {
            eprintln!(
                "{:3} files compressed : {:.2}% ({:6.*}{:>4} => {:6.*}{:>4})",
                prefs.nb_files_processed,
                prefs.total_out as f64 / prefs.total_in as f64 * 100.0,
                ip,
                iv,
                is,
                op,
                ov,
                os
            );
        }
    }
    Ok(error)
}

// ---------------------------------------------------------------------
// Decompression (`FIO_createDResources`, `FIO_decompressFrames`, ...).
// ---------------------------------------------------------------------

struct DRess {
    dctx: Box<zstd_pure_rs::prelude::ZSTD_DCtx>,
    out_buf: Vec<u8>,
}

fn create_dresources(prefs: &Prefs, dict_path: Option<&Path>) -> Result<DRess, Fatal> {
    let dict = dict_path.map(load_dictionary).transpose()?;
    let mut dctx = ZSTD_createDCtx();
    check_zstd(ZSTD_DCtx_setMaxWindowSize(&mut dctx, prefs.mem_limit as usize))?;
    check_zstd(ZSTD_DCtx_setParameter(
        &mut dctx,
        ZSTD_dParameter::ZSTD_d_forceIgnoreChecksum,
        if prefs.checksum {
            ZSTD_forceIgnoreChecksum_e::ZSTD_d_validateChecksum as i32
        } else {
            ZSTD_forceIgnoreChecksum_e::ZSTD_d_ignoreChecksum as i32
        },
    ))?;
    if prefs.magicless {
        check_zstd(ZSTD_DCtx_setFormat(&mut dctx, ZSTD_format_e::ZSTD_f_zstd1_magicless))?;
    }
    check_zstd(ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_session_only))?;
    if let Some((bytes, _)) = &dict {
        check_zstd(ZSTD_DCtx_loadDictionary_byReference(&mut dctx, bytes))?;
    }
    Ok(DRess {
        dctx,
        out_buf: vec![0; ZSTD_DStreamOutSize()],
    })
}

fn highbit64(v: u64) -> u32 {
    63 - v.leading_zeros()
}

/// `FIO_zstdErrorHelp`.
fn zstd_error_help(prefs: &Prefs, src_buf: &[u8], err: usize, src: &str) {
    if ZSTD_getErrorCode(err) != ErrorCode::FrameParameterWindowTooLarge {
        return;
    }
    let mut header = ZSTD_FrameHeader::default();
    if ZSTD_getFrameHeader(&mut header, src_buf) == 0 {
        let window_size = header.windowSize;
        let window_log =
            highbit64(window_size) + u32::from(window_size & window_size.wrapping_sub(1) != 0);
        displaylevel!(
            1,
            "{src} : Window size larger than maximum : {window_size} > {} \n",
            prefs.mem_limit
        );
        if window_log <= DECODE_WINDOW_LOG_MAX as u32 {
            let window_mb = (window_size >> 20) + u64::from(window_size & ((1 << 20) - 1) != 0);
            displaylevel!(1, "{src} : Use --long={window_log} or --memory={window_mb}MB \n");
            return;
        }
    }
    displaylevel!(
        1,
        "{src} : Window log larger than ZSTD_WINDOWLOG_MAX={}; not supported \n",
        DECODE_WINDOW_LOG_MAX
    );
}

/// `FIO_decompressZstdFrame`: `None` on decoding error.
fn decompress_zstd_frame(
    prefs: &Prefs,
    ress: &mut DRess,
    input: &mut InBuf,
    sink: &mut Sink,
    src: &str,
) -> Result<Option<u64>, Fatal> {
    ZSTD_DCtx_reset(&mut ress.dctx, ZSTD_DResetDirective::ZSTD_reset_session_only);
    input.fill(ZSTD_FRAMEHEADERSIZE_MAX)?;
    let mut frame_size = 0u64;
    loop {
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let hint = ZSTD_decompressStream(
            &mut ress.dctx,
            &mut ress.out_buf,
            &mut out_pos,
            input.data(),
            &mut in_pos,
        );
        if ERR_isError(hint) {
            displaylevel!(1, "{src} : Decoding error (36) : {} \n", ERR_getErrorName(hint));
            zstd_error_help(prefs, input.data(), hint, src);
            return Ok(None);
        }
        sink.write(&ress.out_buf[..out_pos])?;
        frame_size += out_pos as u64;
        input.consume(in_pos);
        if hint == 0 {
            break;
        }
        let to_decode = hint.min(ZSTD_DStreamInSize());
        if input.loaded() < to_decode && input.fill(to_decode)? == 0 {
            displaylevel!(1, "{src} : Read error (39) : premature end \n");
            return Ok(None);
        }
    }
    sink.sparse_end()?;
    Ok(Some(frame_size))
}

/// `FIO_passThrough`.
fn pass_through_rest(input: &mut InBuf, sink: &mut Sink) -> Result<i32, Fatal> {
    let block = (64 * 1024).min(ZSTD_DStreamInSize()).min(ZSTD_DStreamOutSize());
    input.fill(block)?;
    while input.loaded() > 0 {
        let n = block.min(input.loaded());
        sink.write(&input.data()[..n])?;
        input.consume(n);
        input.fill(block)?;
    }
    sink.sparse_end()?;
    Ok(0)
}

/// `FIO_decompressFrames`.
fn decompress_frames(
    prefs: &mut Prefs,
    ress: &mut DRess,
    input: &mut InBuf,
    sink: &mut Sink,
    dst_is_stdout: bool,
    src: &str,
) -> Result<i32, Fatal> {
    let pass_through = prefs
        .pass_through
        .unwrap_or(prefs.overwrite && dst_is_stdout);
    let mut read_something = false;
    let mut file_size = 0u64;
    loop {
        input.fill(4)?;
        if input.loaded() == 0 {
            if !read_something {
                displaylevel!(1, "zstd: {src}: unexpected end of file \n");
                return Ok(1);
            }
            break;
        }
        read_something = true;
        if prefs.magicless {
            match decompress_zstd_frame(prefs, ress, input, sink, src)? {
                Some(size) => file_size += size,
                None => return Ok(1),
            }
            continue;
        }
        if input.loaded() < 4 {
            if pass_through {
                return pass_through_rest(input, sink);
            }
            displaylevel!(1, "zstd: {src}: unknown header \n");
            return Ok(1);
        }
        let buf = input.data();
        let (b0, b1) = (buf[0], buf[1]);
        let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        if ZSTD_isFrame(buf) != 0 {
            match decompress_zstd_frame(prefs, ress, input, sink, src)? {
                Some(size) => file_size += size,
                None => return Ok(1),
            }
        } else if b0 == 31 && b1 == 139 {
            let mut emit = |data: &[u8]| sink.write(data);
            let result = inflate_gzip_member(input, &mut emit);
            sink.sparse_end()?;
            match result {
                Ok(size) => file_size += size,
                Err(InflateError::Truncated) => {
                    displaylevel!(1, "zstd: {src}: premature gz end \n");
                    return Ok(1);
                }
                Err(InflateError::Data) => {
                    displaylevel!(1, "zstd: {src}: inflate error -3 \n");
                    return Ok(1);
                }
                Err(InflateError::Io(code)) => return Err(Fatal(code)),
            }
        } else if (b0 == 0xFD && b1 == 0x37) || (b0 == 0x5D && b1 == 0x00) || magic == 0x184D2204 {
            // xz / lzma / lz4: decoded by the system tool. An .xz stream
            // or LZ4 frame is delimited (`FrameWalker`), so the frame loop
            // goes on after it as upstream's does; a .lzma stream has no
            // size to delimit it without decoding, so its tool consumes the
            // rest of the input.
            // --memory also limits xz/lzma decoding (upstream passes it to
            // liblzma, which refuses to allocate more).
            debug_assert!(prefs.mem_limit > 0);
            let memlimit = format!("--memlimit-decompress={}", prefs.mem_limit);
            let (tool, args, format, walker): (&str, &[&str], &str, _) = if b0 == 0xFD {
                ("xz", &["-dc", "--format=xz", &memlimit], "xz", Some(FrameWalker::new(WalkFormat::Xz)))
            } else if b0 == 0x5D {
                ("xz", &["-dc", "--format=lzma", &memlimit], "lzma", None)
            } else {
                ("lz4", &["-dc"], "lz4", Some(FrameWalker::new(WalkFormat::Lz4)))
            };
            let result = run_filter(tool, args, input, sink, format, walker)?;
            sink.sparse_end()?;
            match result {
                Ok((_, written)) => file_size += written,
                Err(err)
                    if tool == "xz"
                        && err.contains("Memory usage limit reached")
                        && xz_memory_needed_mb(&err)
                            .is_some_and(|mb| mb << 20 > u64::from(prefs.mem_limit)) =>
                {
                    // LZMA_MEMLIMIT_ERROR. The xz tool reports the memory
                    // needed in MiB, rounded up (upstream: lzma_memusage(),
                    // in bytes). For .xz streams it can report less than
                    // the limit; that case keeps xz's own message (below).
                    let mem_mb = xz_memory_needed_mb(&err).unwrap_or(0);
                    displaylevel!(
                        1,
                        "{src} : Memory needed by xz/lzma decoder larger than maximum : {} > {} \n",
                        mem_mb << 20,
                        prefs.mem_limit
                    );
                    if mem_mb <= u64::from(u32::MAX >> 20) {
                        displaylevel!(1, "{src} : Use --memory={mem_mb}MB \n");
                    }
                    return Ok(1);
                }
                Err(err) => {
                    displaylevel!(1, "zstd: {src}: {err} \n");
                    return Ok(1);
                }
            }
        } else if pass_through {
            return pass_through_rest(input, sink);
        } else {
            displaylevel!(1, "zstd: {src}: unsupported format \n");
            return Ok(1);
        }
    }
    prefs.total_out += file_size;
    if prefs.should_display_file_summary() {
        eprintln!("{src:<20}: {file_size} bytes ");
    }
    Ok(0)
}

/// `FIO_decompressSrcFile` + `FIO_decompressDstFile`.
fn decompress_src_file(
    prefs: &mut Prefs,
    ress: &mut DRess,
    dst: Dst<'_>,
    src: &Path,
) -> Result<i32, Fatal> {
    let is_stdin = src == Path::new("-");
    if !is_stdin && fs::metadata(src).is_ok_and(|meta| meta.is_dir()) {
        displaylevel!(1, "zstd: {} is a directory -- ignored \n", src.display());
        return Ok(1);
    }
    // Bind both parents before opening a potentially blocking source
    // (test mode, `Out::Null`, has no output parent).
    let src_dir = if is_stdin {
        ParentDir::default()
    } else {
        util_open_parent_dir(src, &ParentDir::default(), None).unwrap_or_default()
    };
    let dst_dir = match &dst {
        Dst::Name(out) => match fio_open_dst_dir(out, &src_dir, Some(src)) {
            Some(dir) => dir,
            None => return Ok(1),
        },
        Dst::Open(_) => ParentDir::default(),
    };
    let Some((reader, src_meta)) = open_src_file(prefs, &src_dir, src) else {
        return Ok(1);
    };
    let mut input = InBuf::new(reader, ZSTD_DStreamInSize());
    let name = src_name(src);
    let mut result = match dst {
        Dst::Open(sink) => {
            if sink.file_path().is_some_and(|out| {
                !is_stdin && existing_files_are_same(src, out).unwrap_or(false)
            }) {
                displaylevel!(1, "zstd: Refusing to open an output file which will overwrite the input file \n");
                return Ok(1);
            }
            let is_stdout = sink.is_stdout();
            decompress_frames(prefs, ress, &mut input, sink, is_stdout, &name)?
        }
        Dst::Name(out) => {
            let transfer = !is_stdin
                && out != Out::Stdout
                && src_meta.as_ref().is_some_and(|meta| meta.is_file());
            let source = if transfer { src_meta.as_ref() } else { None };
            let Some(mut sink) =
                open_dst_file(prefs, dst_dir, Some(src), src_meta.as_ref(), &out, source, true)?
            else {
                return Ok(1);
            };
            let is_stdout = out == Out::Stdout;
            let mut result = decompress_frames(prefs, ress, &mut input, &mut sink, is_stdout, &name)?;
            if !sink.close(result == 0)? {
                result = 1;
            }
            result
        }
    };
    // The source is closed before `--rm` removes it (upstream's `fclose`).
    drop(input);
    if prefs.remove_src && result == 0 && !is_stdin {
        let expected = src_meta.as_ref().map(PathStat::from_metadata);
        if let Err(err) = fio_remove_file(&src_dir, src, expected.as_ref()) {
            displaylevel!(1, "zstd: {}: {} \n", src.display(), strerror(&err));
            result = 1;
        }
    }
    Ok(result)
}

fn decompress_filenames(
    prefs: &mut Prefs,
    files: &[PathBuf],
    out: Option<Out>,
    dict_path: Option<&Path>,
) -> Result<i32, Fatal> {
    let mut ress = create_dresources(prefs, dict_path)?;
    if files.len() == 1 {
        if let Some(out) = out {
            return decompress_src_file(prefs, &mut ress, Dst::Name(out), &files[0]);
        }
    }
    let mut error = 0;
    if let Some(out) = out {
        if multi_files_concat_warning(prefs, &out) || concat_output_is_an_input(files, &out) {
            return Ok(1);
        }
        let Some(dst_dir) = fio_open_dst_dir(&out, &ParentDir::default(), None) else {
            return Ok(1);
        };
        let mut sink = match open_dst_file(prefs, dst_dir, None, None, &out, None, true)? {
            Some(sink) => sink,
            None => return Err(exm_throw(19, &format!("cannot open {}", out.name()))),
        };
        for src in files {
            let status = decompress_src_file(prefs, &mut ress, Dst::Open(&mut sink), src)?;
            if status == 0 {
                prefs.nb_files_processed += 1;
            }
            error |= status;
        }
        if !sink.close(true)? {
            return Err(exm_throw(
                72,
                "Write error : close failed : cannot properly close output file",
            ));
        }
    } else {
        for src in files {
            let dst = if src == Path::new("-") {
                Out::Stdout
            } else {
                match infer_output_path(src, true, "zstd") {
                    Some(path) => Out::File(path),
                    None => {
                        displaylevel!(
                            1,
                            "zstd: {}: unknown suffix (.zst/.tzst/.gz/.tgz/.lzma/.xz/.txz/.lz4/.tlz4 expected). Can't derive the output file name. Specify it with -o dstFileName. Ignoring.\n",
                            src.display()
                        );
                        error = 1;
                        continue;
                    }
                }
            };
            let status = decompress_src_file(prefs, &mut ress, Dst::Name(dst), src)?;
            if status == 0 {
                prefs.nb_files_processed += 1;
            }
            error |= status;
        }
    }
    if prefs.should_display_multiple_file_summary() {
        eprintln!(
            "{} files decompressed : {:6} bytes total ",
            prefs.nb_files_processed, prefs.total_out
        );
    }
    Ok(error)
}

// ---------------------------------------------------------------------
// gzip member decoder (zlib `inflate` with gzip wrapping), so mixed
// zstd/gzip concatenations can be split per member like upstream.
// ---------------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
enum InflateError {
    /// Input ended early (zlib `Z_BUF_ERROR` under `Z_FINISH`).
    Truncated,
    /// Invalid stream (zlib `Z_DATA_ERROR`).
    Data,
    /// Reading the input or writing the output failed.
    Io(i32),
}

impl From<Fatal> for InflateError {
    fn from(fatal: Fatal) -> Self {
        InflateError::Io(fatal.0)
    }
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

/// Running CRC-32 (`crc` is the previous result, 0 to start).
fn crc32_update(crc: u32, src: &[u8]) -> u32 {
    let mut crc = !crc;
    for &byte in src {
        crc = CRC32_TABLE[((crc ^ u32::from(byte)) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
}

#[cfg(test)]
fn crc32_ieee(src: &[u8]) -> u32 {
    crc32_update(0, src)
}

/// Bit reader pulling bytes from the streamed input as zlib does, so a
/// member is decoded without loading the whole input.
struct BitReader<'a> {
    input: &'a mut InBuf,
    bit_buf: u64,
    bit_cnt: u32,
}

impl BitReader<'_> {
    fn byte(&mut self) -> Result<u8, InflateError> {
        if self.input.loaded() == 0 {
            self.input.fill(1)?;
            if self.input.loaded() == 0 {
                return Err(InflateError::Truncated);
            }
        }
        let byte = self.input.data()[0];
        self.input.consume(1);
        Ok(byte)
    }

    fn bits(&mut self, need: u32) -> Result<u32, InflateError> {
        while self.bit_cnt < need {
            let byte = self.byte()?;
            self.bit_buf |= u64::from(byte) << self.bit_cnt;
            self.bit_cnt += 8;
        }
        let value = (self.bit_buf & ((1u64 << need) - 1)) as u32;
        self.bit_buf >>= need;
        self.bit_cnt -= need;
        Ok(value)
    }

    /// Drops the bits left in the current byte (bytes are only pulled
    /// when needed, so fewer than 8 bits are ever buffered).
    fn align(&mut self) {
        self.bit_buf = 0;
        self.bit_cnt = 0;
    }
}

/// Decoded output: the last 32 KiB stay as the match window, everything
/// else is handed to `emit` in decoder-output-sized chunks.
struct InflateOut<'e> {
    window: Vec<u8>,
    /// `window[..emitted]` has been passed to `emit`.
    emitted: usize,
    crc: u32,
    total: u64,
    emit: &'e mut dyn FnMut(&[u8]) -> Result<(), Fatal>,
}

const INFLATE_WINDOW: usize = 32 * 1024;

impl InflateOut<'_> {
    fn flush(&mut self) -> Result<(), InflateError> {
        let pending = &self.window[self.emitted..];
        if !pending.is_empty() {
            self.crc = crc32_update(self.crc, pending);
            self.total += pending.len() as u64;
            (self.emit)(pending)?;
        }
        if self.window.len() > INFLATE_WINDOW {
            self.window.drain(..self.window.len() - INFLATE_WINDOW);
        }
        self.emitted = self.window.len();
        Ok(())
    }

    #[inline]
    fn reserve(&mut self, n: usize) -> Result<(), InflateError> {
        if self.window.len() - self.emitted >= ZSTD_DStreamOutSize() {
            self.flush()?;
        }
        self.window.try_reserve(n).map_err(|_| InflateError::Data)
    }
}

struct Huffman {
    count: [u16; 16],
    symbol: Vec<u16>,
}

/// Builds a canonical Huffman decoder; returns it with the number of
/// unused codes (negative when over-subscribed).
fn huffman_construct(lengths: &[u8]) -> (Huffman, i32) {
    let mut count = [0u16; 16];
    for &len in lengths {
        count[len as usize] += 1;
    }
    let mut symbol = vec![0u16; lengths.len()];
    if count[0] as usize == lengths.len() {
        return (Huffman { count, symbol }, 0);
    }
    let mut left = 1i32;
    for &c in &count[1..] {
        left <<= 1;
        left -= i32::from(c);
        if left < 0 {
            return (Huffman { count, symbol }, left);
        }
    }
    let mut offs = [0u16; 16];
    for len in 1..15 {
        offs[len + 1] = offs[len] + count[len];
    }
    for (sym, &len) in lengths.iter().enumerate() {
        if len != 0 {
            symbol[offs[len as usize] as usize] = sym as u16;
            offs[len as usize] += 1;
        }
    }
    (Huffman { count, symbol }, left)
}

fn huffman_decode(br: &mut BitReader<'_>, h: &Huffman) -> Result<usize, InflateError> {
    let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
    for len in 1..16 {
        code |= br.bits(1)? as i32;
        let count = i32::from(h.count[len]);
        if code - count < first {
            return Ok(h.symbol[(index + (code - first)) as usize] as usize);
        }
        index += count;
        first += count;
        first <<= 1;
        code <<= 1;
    }
    Err(InflateError::Data)
}

/// A code built from lengths must be complete, except for a single code
/// of length one (zlib's rule for literal/length and distance codes).
fn huffman_checked(lengths: &[u8]) -> Result<Huffman, InflateError> {
    let (h, left) = huffman_construct(lengths);
    let used = lengths.len() - h.count[0] as usize;
    if left < 0 || (left > 0 && !(used == 1 && h.count[1] == 1)) {
        return Err(InflateError::Data);
    }
    Ok(h)
}

fn inflate_codes(
    br: &mut BitReader<'_>,
    out: &mut InflateOut<'_>,
    lencode: &Huffman,
    distcode: &Huffman,
) -> Result<(), InflateError> {
    const LBASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEXT: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DBASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DEXT: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    loop {
        let sym = huffman_decode(br, lencode)?;
        if sym < 256 {
            out.reserve(1)?;
            out.window.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let sym = sym - 257;
            if sym >= 29 {
                return Err(InflateError::Data);
            }
            let len = usize::from(LBASE[sym]) + br.bits(u32::from(LEXT[sym]))? as usize;
            let dsym = huffman_decode(br, distcode)?;
            if dsym >= 30 {
                return Err(InflateError::Data);
            }
            let dist = usize::from(DBASE[dsym]) + br.bits(u32::from(DEXT[dsym]))? as usize;
            // The window keeps at least the last 32 KiB (all of the
            // output when there is less), so this is zlib's "distance
            // too far back" check.
            if dist > out.window.len() {
                return Err(InflateError::Data);
            }
            out.reserve(len)?;
            let start = out.window.len() - dist;
            for i in 0..len {
                let byte = out.window[start + i];
                out.window.push(byte);
            }
        }
    }
}

fn inflate_dynamic(br: &mut BitReader<'_>, out: &mut InflateOut<'_>) -> Result<(), InflateError> {
    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let nlen = br.bits(5)? as usize + 257;
    let ndist = br.bits(5)? as usize + 1;
    let ncode = br.bits(4)? as usize + 4;
    if nlen > 286 || ndist > 30 {
        return Err(InflateError::Data);
    }
    let mut lengths = [0u8; 320];
    for &idx in &ORDER[..ncode] {
        lengths[idx] = br.bits(3)? as u8;
    }
    let (lencode, left) = huffman_construct(&lengths[..19]);
    if left != 0 {
        return Err(InflateError::Data);
    }
    let mut index = 0;
    while index < nlen + ndist {
        let sym = huffman_decode(br, &lencode)?;
        if sym < 16 {
            lengths[index] = sym as u8;
            index += 1;
        } else {
            let (value, repeat) = match sym {
                16 => {
                    if index == 0 {
                        return Err(InflateError::Data);
                    }
                    (lengths[index - 1], 3 + br.bits(2)? as usize)
                }
                17 => (0, 3 + br.bits(3)? as usize),
                _ => (0, 11 + br.bits(7)? as usize),
            };
            if index + repeat > nlen + ndist {
                return Err(InflateError::Data);
            }
            lengths[index..index + repeat].fill(value);
            index += repeat;
        }
    }
    if lengths[256] == 0 {
        return Err(InflateError::Data);
    }
    let lencode = huffman_checked(&lengths[..nlen])?;
    let distcode = huffman_checked(&lengths[nlen..nlen + ndist])?;
    inflate_codes(br, out, &lencode, &distcode)
}

/// Decodes one gzip member from `input` (positioned at its magic),
/// passing the output to `emit` as it is produced, like upstream's
/// `FIO_decompressGzFrame` loop over zlib. Leaves `input` just past the
/// member and returns the decoded size. On a truncated member the output
/// decoded so far has been emitted (zlib hands it out before reporting
/// `Z_BUF_ERROR`).
fn inflate_gzip_member(
    input: &mut InBuf,
    emit: &mut dyn FnMut(&[u8]) -> Result<(), Fatal>,
) -> Result<u64, InflateError> {
    let mut br = BitReader {
        input,
        bit_buf: 0,
        bit_cnt: 0,
    };
    let mut header_crc = 0u32;
    let mut header_byte = |br: &mut BitReader<'_>| -> Result<u8, InflateError> {
        let byte = br.byte()?;
        header_crc = crc32_update(header_crc, &[byte]);
        Ok(byte)
    };
    let mut fixed = [0u8; 10];
    for slot in &mut fixed {
        *slot = header_byte(&mut br)?;
    }
    if fixed[0] != 0x1f || fixed[1] != 0x8b || fixed[2] != 8 || fixed[3] & 0xe0 != 0 {
        return Err(InflateError::Data);
    }
    let flags = fixed[3];
    if flags & 0x04 != 0 {
        let xlen = u16::from_le_bytes([header_byte(&mut br)?, header_byte(&mut br)?]);
        for _ in 0..xlen {
            header_byte(&mut br)?;
        }
    }
    for flag in [0x08, 0x10] {
        if flags & flag != 0 {
            while header_byte(&mut br)? != 0 {}
        }
    }
    if flags & 0x02 != 0 {
        let expected = header_crc as u16;
        let crc = u16::from_le_bytes([br.byte()?, br.byte()?]);
        if crc != expected {
            return Err(InflateError::Data);
        }
    }

    let mut out = InflateOut {
        window: Vec::new(),
        emitted: 0,
        crc: 0,
        total: 0,
        emit,
    };
    let result = (|| -> Result<(), InflateError> {
        loop {
            let last = br.bits(1)?;
            match br.bits(2)? {
                0 => {
                    br.align();
                    let len = u16::from_le_bytes([br.byte()?, br.byte()?]);
                    let nlen = u16::from_le_bytes([br.byte()?, br.byte()?]);
                    if len != !nlen {
                        return Err(InflateError::Data);
                    }
                    let mut left = usize::from(len);
                    while left > 0 {
                        if br.input.loaded() == 0 {
                            br.input.fill(1)?;
                            if br.input.loaded() == 0 {
                                return Err(InflateError::Truncated);
                            }
                        }
                        let n = left.min(br.input.loaded());
                        out.reserve(n)?;
                        out.window.extend_from_slice(&br.input.data()[..n]);
                        br.input.consume(n);
                        left -= n;
                    }
                }
                1 => {
                    let mut lengths = [0u8; 288];
                    lengths[..144].fill(8);
                    lengths[144..256].fill(9);
                    lengths[256..280].fill(7);
                    lengths[280..].fill(8);
                    let (lencode, _) = huffman_construct(&lengths);
                    let (distcode, _) = huffman_construct(&[5u8; 30]);
                    inflate_codes(&mut br, &mut out, &lencode, &distcode)?;
                }
                2 => inflate_dynamic(&mut br, &mut out)?,
                _ => return Err(InflateError::Data),
            }
            if last == 1 {
                return Ok(());
            }
        }
    })();
    match result {
        Ok(()) => {}
        Err(InflateError::Truncated) => {
            out.flush()?;
            return Err(InflateError::Truncated);
        }
        Err(err) => return Err(err),
    }
    br.align();
    let mut trailer = [0u8; 8];
    for slot in &mut trailer {
        match br.byte() {
            Ok(byte) => *slot = byte,
            Err(err) => {
                out.flush()?;
                return Err(err);
            }
        }
    }
    let crc = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    let size = u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
    let pending = &out.window[out.emitted..];
    let total = out.total + pending.len() as u64;
    if crc != crc32_update(out.crc, pending) || size != total as u32 {
        return Err(InflateError::Data);
    }
    out.flush()?;
    Ok(total)
}
// ---------------------------------------------------------------------
// Command line driver (upstream `main` after argument parsing).
// ---------------------------------------------------------------------

fn last_long_directive(args: &[OsString], on: &str, off: &str) -> Option<bool> {
    let mut last = None;
    for arg in args.iter().skip(1) {
        let Some(arg) = arg.to_str() else {
            continue;
        };
        if arg == "--" {
            break;
        }
        if arg == on {
            last = Some(true);
        } else if arg == off {
            last = Some(false);
        }
    }
    last
}

fn run() -> Result<i32, String> {
    // Upstream evaluates these while declaring main()'s locals, before
    // any argument is parsed, so their warnings always show.
    let env_c_level = init_c_level();
    let env_nb_workers = init_nb_workers(None, 2);

    let original_args: Vec<OsString> = std::env::args_os().collect();
    if let Some((directive, display_level, directive_index)) =
        upstream_terminal_directive(&original_args)
    {
        validate_args_before_version_exit(&original_args, directive_index)?;
        if directive == TerminalDirective::Version {
            print_upstream_version(display_level);
        } else {
            print_upstream_help(directive);
        }
        return Ok(0);
    }
    let reject_stdout_output_file = output_file_stdout_mark_is_rejected(&original_args);
    reject_level_alias_args(&original_args)?;
    reject_long_equals_field_args(&original_args)?;
    reject_long_field_alias_args(&original_args)?;
    reject_format_field_args(&original_args)?;
    reject_empty_adapt_equals_args(&original_args)?;
    let raw_args = normalize_attached_field_args(original_args)?;
    reject_attached_separate_field_args(&raw_args)?;
    let output_directive = last_output_directive(&raw_args);
    let checksum_directive = last_checksum_directive(&raw_args);
    let content_size_directive = last_content_size_directive(&raw_args);
    let dict_id_directive = last_dict_id_directive(&raw_args);
    let remove_source_directive = last_remove_source_directive(&raw_args);
    let pass_through_directive = last_pass_through_directive(&raw_args);
    let operation_directive = last_operation_directive(&raw_args);
    let sparse_directive = last_long_directive(&raw_args, "--sparse", "--no-sparse");
    let progress_directive = last_long_directive(&raw_args, "--progress", "--no-progress");
    let adv = advanced_params_from_args(&raw_args)?;
    let threads = threads_directives(&raw_args)?;
    let normalized_args = normalize_fast_args(normalize_level_short_args(raw_args.clone())?)?;
    let cli = match Cli::try_parse_from(normalized_args) {
        Ok(cli) => cli,
        Err(e) if matches!(e.kind(), ErrorKind::DisplayHelp | ErrorKind::DisplayVersion) => {
            e.print().map_err(|e| e.to_string())?;
            return Ok(0);
        }
        Err(e) if e.kind() == ErrorKind::UnknownArgument => {
            return Err(match e.get(ContextKind::InvalidArg) {
                Some(ContextValue::String(arg)) => format!("Incorrect parameter: {arg}"),
                _ => e.to_string(),
            })
        }
        // `--zstd` / `--format` without `=#`: upstream's badUsage.
        Err(e) if e.kind() == ErrorKind::NoEquals => {
            return Err(match e.get(ContextKind::InvalidArg) {
                Some(ContextValue::String(arg)) => {
                    let name = arg.split(['=', ' ']).next().unwrap_or(arg);
                    format!("Incorrect parameter: {name}")
                }
                _ => e.to_string(),
            })
        }
        // `-o` / `-D` as the last argument: upstream's NEXT_FIELD error.
        Err(e)
            if e.kind() == ErrorKind::InvalidValue
                && matches!(
                    e.get(ContextKind::InvalidArg),
                    Some(ContextValue::String(arg)) if arg.starts_with("-o ") || arg.starts_with("-D ")
                ) =>
        {
            return Err("error: missing command argument".into())
        }
        Err(e) => return Err(e.to_string()),
    };
    if usize::BITS == 32 && cli.max {
        if raw_display_level(&raw_args) >= 2 {
            eprintln!("--max is incompatible with 32-bit mode ");
        }
        return Err("Incorrect parameter: --max".into());
    }
    if cli.help_advanced {
        print_upstream_help(TerminalDirective::LongHelp);
        return Ok(0);
    }
    let ctype = match cli.format.as_deref().unwrap_or("zstd") {
        "zstd" => CompressionType::Zstd,
        "gzip" => CompressionType::Gzip,
        "xz" => CompressionType::Xz,
        "lzma" => CompressionType::Lzma,
        "lz4" => CompressionType::Lz4,
        other => return Err(format!("Incorrect parameter: --format={other}")),
    };
    let suffix = compression_extension(cli.format.as_deref().unwrap_or("zstd"));

    let operation = operation_directive.unwrap_or(if cli.test {
        OperationDirective::Test
    } else if cli.decompress && !cli.compress {
        OperationDirective::Decompress
    } else {
        OperationDirective::Compress
    });
    let test_mode = operation == OperationDirective::Test;
    let explicit_stdout = match output_directive {
        Some(OutputDirective::Stdout) => true,
        Some(OutputDirective::File) => false,
        None => cli.stdout,
    };
    let parsed_output_file = last_path_field(&raw_args, "-o", "--__zstd_pure_internal_output_file")
        .or_else(|| {
            cli.output_file
                .clone()
                .or_else(|| cli.internal_output_file.clone())
        });
    if reject_stdout_output_file
        && parsed_output_file
            .as_deref()
            .is_some_and(path_is_stdout_mark)
    {
        return Err(
            "--output-file/-o does not accept '-' as an output file; use -c/--stdout".into(),
        );
    }
    let mem_limit_arg = cli.memory.as_deref().map(parse_memory_value).transpose()?;

    let force = cli.force;
    let force_stdout = force || explicit_stdout;
    let mut display_level = 2 + i32::from(cli.verbose) - i32::from(cli.quiet);
    set_g_dl(display_level);

    // Welcome message (if verbose).
    displaylevel!(3, "{}\n", upstream_version_banner());

    // `nbWorkers` starts from ZSTD_NBTHREADS (or unset), then follows the
    // command line; `-T0` counts cores unless --single-thread was given.
    let mut nb_workers = env_nb_workers.unwrap_or(NBWORKERS_UNSET);
    if let Some(workers) = threads.nb_workers {
        nb_workers = workers;
    }

    if operation == OperationDirective::Decompress && threads.set_threads_non1 {
        displaylevel!(2, "Warning : decompression does not support multi-threading\n");
    }
    if nb_workers == 0 && !threads.single_thread {
        // automatically set # workers based on # of reported cpu cores
        if threads.default_logical_cores {
            nb_workers = util_count_logical_cores();
            displaylevel!(3, "Note: {nb_workers} logical core(s) detected \n");
        } else {
            nb_workers = util_count_physical_cores();
            displaylevel!(3, "Note: {nb_workers} physical core(s) detected \n");
        }
    }
    if operation == OperationDirective::Compress {
        displaylevel!(4, "Compressing with {nb_workers} worker threads \n");
    }

    // Symbolic links are skipped unless -f.
    let mut files = cli.files.clone();
    if !force {
        let nb_names = files.len();
        files.retain(|file| {
            if file == Path::new("-") {
                return true;
            }
            let is_link = fs::symlink_metadata(file).is_ok_and(|m| m.file_type().is_symlink());
            let is_fifo_target = fs::metadata(file).is_ok_and(|m| is_fifo(&m));
            if is_link && !is_fifo_target {
                displaylevel!(2, "Warning : {} is a symbolic link, ignoring \n", file.display());
                return false;
            }
            true
        });
        if files.is_empty() && nb_names > 0 {
            return Ok(1);
        }
    }

    let mut remove_src = remove_source_directive.unwrap_or(cli.rm && !cli.keep);
    let mut out = if explicit_stdout {
        Some(Out::Stdout)
    } else {
        parsed_output_file.map(Out::File)
    };
    if test_mode {
        out = Some(Out::Null);
        remove_src = false;
    }
    if files.is_empty() {
        files.push(PathBuf::from("-"));
    }
    let has_stdin_input = files.iter().any(|file| file == Path::new("-"));
    // Rust-only: for the overwrite prompt, an input that is a piped stdin
    // under another name (`/dev/stdin`, `/dev/fd/0`) counts as stdin too, so
    // the prompt doesn't consume the piped data. It doesn't change where
    // the output goes.
    let prompt_reads_input = has_stdin_input
        || (!stdin_is_regular_file() && files.iter().any(|file| is_same_file_as_stdin(file)));
    if files.len() == 1 && has_stdin_input && out.is_none() {
        out = Some(Out::Stdout);
    }

    if !force && has_stdin_input && io::stdin().is_terminal() {
        displaylevel!(1, "stdin is a console, aborting\n");
        return Ok(1);
    }
    if matches!(out, None | Some(Out::Stdout))
        && io::stdout().is_terminal()
        && has_stdin_input
        && !force_stdout
        && operation != OperationDirective::Decompress
    {
        displaylevel!(1, "stdout is a console, aborting\n");
        return Ok(1);
    }

    // --max sets advanced parameters and enables long-distance matching,
    // leaving the selected compression level in effect.
    let requested_level = if let Some(fast) = cli.fast_level {
        -(fast.min(i32::MAX as u32) as i32) // i32::MIN has no negation
    } else {
        cli.level.unwrap_or(env_c_level)
    };
    let ldm = cli.long.is_some() || cli.max;
    let mut level =
        resolve_compression_level(requested_level, cli.ultra || ldm, display_level);

    let has_stdout_output = out == Some(Out::Stdout);
    if has_stdout_output && display_level == 2 {
        display_level = 1;
        set_g_dl(display_level);
    }
    if has_stdout_output && remove_src {
        displaylevel!(3, "Note: src files are not removed when output is stdout \n");
        remove_src = false;
    }

    let mem_limit = match mem_limit_arg {
        Some(limit) if limit != 0 => limit,
        _ if adv.cparams.window_log == 0 => 1u32 << 27,
        _ => 1u32 << (adv.cparams.window_log & 31),
    };
    let dict_path = last_path_field(&raw_args, "-D", "--__zstd_pure_internal_dict")
        .or_else(|| cli.dict.clone().or_else(|| cli.internal_dict.clone()));

    let mut prefs = Prefs {
        ctype,
        magicless: cli.magicless,
        test_mode,
        overwrite: force,
        allow_block_devices: force,
        remove_src,
        checksum: checksum_directive.unwrap_or(true),
        content_size: content_size_directive.unwrap_or(!cli.no_content_size),
        dict_id: dict_id_directive.unwrap_or(!cli.no_dict_id),
        sparse: match sparse_directive {
            Some(true) => 2,
            Some(false) => 0,
            None => 1,
        },
        pass_through: pass_through_directive,
        mem_limit,
        level,
        ldm,
        row_match_finder: if cli.row_match_finder {
            ZSTD_ParamSwitch_e::ZSTD_ps_enable
        } else if cli.no_row_match_finder {
            ZSTD_ParamSwitch_e::ZSTD_ps_disable
        } else {
            ZSTD_ParamSwitch_e::ZSTD_ps_auto
        },
        adv,
        nb_workers: 0,
        job_size: 0,
        rsyncable: cli.rsyncable,
        adapt: cli.adapt.is_some(),
        summary_always: progress_directive == Some(true),
        has_stdin_input: prompt_reads_input,
        has_stdout_output,
        nb_files_total: files.len(),
        nb_files_processed: 0,
        total_in: 0,
        total_out: 0,
    };

    let result = if operation == OperationDirective::Compress {
        if nb_workers == NBWORKERS_UNSET {
            nb_workers = init_nb_workers(Some(upstream_default_nb_workers()), g_dl())
                .unwrap_or_else(upstream_default_nb_workers);
        }
        // `FIO_setNbWorkers(prefs, (int)nbWorkers)` and
        // `FIO_setJobSize(prefs, (int)chunkSize)`: values beyond INT_MAX
        // wrap (a negative worker count then means single-threaded).
        prefs.nb_workers = nb_workers as i32;
        let job_size = cli
            .jobsize
            .as_deref()
            .map(parse_job_size_value)
            .transpose()?
            .unwrap_or(0);
        prefs.job_size = job_size as i32;
        if prefs.job_size != 0 && prefs.nb_workers == 0 {
            displaylevel!(2, "Setting block size is useless in single-thread mode \n");
        }
        if prefs.adv.overlap_log.is_some_and(|o| o != 0) && prefs.nb_workers == 0 {
            displaylevel!(2, "Setting overlapLog is useless in single-thread mode \n");
        }
        let (adapt_min, adapt_max) = match cli.adapt.as_deref().filter(|a| !a.is_empty()) {
            Some(adapt) => parse_adapt_parameters(adapt)?,
            None => (ZSTD_minCLevel(), ZSTD_maxCLevel()),
        };
        let run = |prefs: &mut Prefs, level: &mut i32| -> Result<i32, Fatal> {
            if prefs.adapt && prefs.nb_workers == 0 {
                return Err(exm_throw(1, "Adaptive mode is not compatible with single thread mode \n"));
            }
            if prefs.rsyncable && prefs.nb_workers == 0 {
                return Err(exm_throw(1, "Rsyncable mode is not compatible with single thread mode \n"));
            }
            if adapt_min > *level {
                *level = adapt_min;
            }
            if adapt_max < *level {
                *level = adapt_max;
            }
            prefs.level = *level;
            compress_filenames(prefs, &files, out.clone(), suffix, dict_path.as_deref())
        };
        run(&mut prefs, &mut level)
    } else {
        decompress_filenames(&mut prefs, &files, out.clone(), dict_path.as_deref())
    };
    match result {
        Ok(status) => Ok(status),
        Err(Fatal(code)) => Ok(code),
    }
}

fn main() -> ExitCode {
    let args = std::env::args_os().collect::<Vec<_>>();
    let display_args = normalize_attached_field_args(args.clone()).unwrap_or(args);
    let display_level = raw_display_level(&display_args);
    match run() {
        Ok(code) => ExitCode::from(code.clamp(0, 255) as u8),
        Err(e) => {
            if display_level >= 1 && !e.is_empty() {
                // Upstream's badUsage()/errorOut() messages carry no prefix.
                if e.starts_with("Incorrect parameter: ") || e.starts_with("error: ") {
                    eprintln!("{} ", e.trim_end());
                } else {
                    eprintln!("zstd: {e}");
                }
            }
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }

    #[test]
    fn repeated_quiet_and_verbose_flags_match_upstream_counts() {
        let cli = Cli::try_parse_from(
            normalize_level_short_args(args(&["zstd", "-qq", "-vv", "-c", "-"])).unwrap(),
        )
        .expect("parse repeated quiet/verbose");

        assert_eq!(cli.quiet, 2);
        assert_eq!(cli.verbose, 2);
        assert_eq!(raw_quiet_level(&args(&["zstd", "-qq", "-D", "-q", "-"])), 2);
        assert_eq!(raw_quiet_level(&args(&["zstd", "--quiet", "--", "-qq"])), 1);
        assert_eq!(raw_display_level(&args(&["zstd", "-qv", "file"])), 2);
        assert_eq!(raw_display_level(&args(&["zstd", "-qqv", "file"])), 1);
    }

    #[test]
    fn version_directive_exits_at_first_upstream_version_flag() {
        assert_eq!(
            upstream_version_directive(&args(&["zstd", "-V"])),
            Some((2, 1))
        );
        assert_eq!(
            upstream_version_directive(&args(&["zstd", "--version", "--level", "9"])),
            Some((2, 1))
        );
        assert_eq!(
            upstream_version_directive(&args(&["zstd", "-qV", "--format", "bad"])),
            Some((1, 1))
        );
        assert_eq!(
            upstream_version_directive(&args(&["zstd", "-vV"])),
            Some((3, 1))
        );
        assert_eq!(
            upstream_version_directive(&args(&["zstd", "--", "-V"])),
            None
        );
        let argv = args(&["zstd", "-D", "-V"]);
        let (_, version_index) = upstream_version_directive(&argv).unwrap();
        assert!(validate_args_before_version_exit(&argv, version_index).is_err());
    }

    #[test]
    fn terminal_directive_uses_first_upstream_exit_flag() {
        assert_eq!(
            upstream_terminal_directive(&args(&["zstd", "--help", "--version"])),
            Some((TerminalDirective::LongHelp, 2, 1))
        );
        assert_eq!(
            upstream_terminal_directive(&args(&["zstd", "--version", "--help"])),
            Some((TerminalDirective::Version, 2, 1))
        );
        assert_eq!(
            upstream_terminal_directive(&args(&["zstd", "-hV"])),
            Some((TerminalDirective::ShortHelp, 2, 1))
        );
        assert_eq!(
            upstream_terminal_directive(&args(&["zstd", "-qH", "--format"])),
            Some((TerminalDirective::LongHelp, 1, 1))
        );
    }

    #[test]
    fn pass_through_directive_uses_last_upstream_flag() {
        assert_eq!(
            last_pass_through_directive(&args(&["zstd", "--pass-through"])),
            Some(true)
        );
        assert_eq!(
            last_pass_through_directive(&args(&["zstd", "--pass-through", "--no-pass-through"])),
            Some(false)
        );
        assert_eq!(
            last_pass_through_directive(&args(&["zstd", "--no-pass-through", "--pass-through"])),
            Some(true)
        );
    }

    #[test]
    fn checksum_directive_accepts_upstream_short_c_and_uses_last_flag() {
        assert_eq!(last_checksum_directive(&args(&["zstd", "-C"])), Some(true));
        assert_eq!(
            last_checksum_directive(&args(&["zstd", "--no-check", "-C"])),
            Some(true)
        );
        assert_eq!(
            last_checksum_directive(&args(&["zstd", "-C", "--no-check"])),
            Some(false)
        );
        assert_eq!(
            last_checksum_directive(&args(&["zstd", "-qC", "input"])),
            Some(true)
        );
        assert_eq!(
            last_checksum_directive(&args(&["zstd", "-D=pathC", "-"])),
            None
        );
    }

    #[test]
    fn attached_separate_field_args_follow_upstream_guard() {
        assert!(reject_attached_separate_field_args(&args(&["zstd", "-D", "dict"])).is_ok());
        assert_eq!(
            normalize_attached_field_args(args(&["zstd", "-D=-q"])).unwrap(),
            args(&["zstd", "--__zstd_pure_internal_dict=-q"])
        );
        assert_eq!(
            reject_attached_separate_field_args(
                &normalize_attached_field_args(args(&["zstd", "-D", "-q"])).unwrap()
            )
            .unwrap_err(),
            "error: command cannot be separated from its argument by another command"
        );

        assert!(reject_attached_separate_field_args(&args(&["zstd", "-o", "out"])).is_ok());
        assert_eq!(
            normalize_attached_field_args(args(&["zstd", "-o=-q"])).unwrap(),
            args(&["zstd", "--__zstd_pure_internal_output_file=-q"])
        );
        assert_eq!(
            reject_attached_separate_field_args(
                &normalize_attached_field_args(args(&["zstd", "-o", "-q"])).unwrap()
            )
            .unwrap_err(),
            "error: command cannot be separated from its argument by another command"
        );
        assert_eq!(
            normalize_attached_field_args(args(&["zstd", "-co", "out", "in"])).unwrap(),
            args(&["zstd", "-c", "-o", "out", "in"])
        );
        assert_eq!(
            normalize_attached_field_args(args(&["zstd", "-oc", "out", "in"])).unwrap(),
            args(&["zstd", "-o", "out", "-c", "in"])
        );
        assert_eq!(
            normalize_attached_field_args(args(&["zstd", "-oout", "in"])).unwrap_err(),
            "error: missing command argument "
        );
        assert_eq!(
            normalize_attached_field_args(args(&["zstd", "-o-", "in"])).unwrap_err(),
            "Incorrect parameter: --"
        );
        assert_eq!(
            normalize_attached_field_args(args(&["zstd", "-T1", "in"])).unwrap(),
            args(&["zstd", "--threads=1", "in"])
        );
        // Upstream reads -T/-B/-M numeric prefixes from the same argument:
        // a bare -T means 0 and the next argument stays a file name.
        assert_eq!(
            normalize_attached_field_args(args(&["zstd", "-T", "2"])).unwrap(),
            args(&["zstd", "--threads=0", "2"])
        );
        assert_eq!(
            normalize_attached_field_args(args(&["zstd", "-T=2", "in"])).unwrap(),
            args(&["zstd", "--threads=0", "-=", "-2", "in"])
        );
        assert_eq!(
            normalize_attached_field_args(args(&["zstd", "-B1M", "in"])).unwrap(),
            args(&["zstd", "--jobsize=1M", "in"])
        );
        assert_eq!(
            normalize_attached_field_args(args(&["zstd", "-qM64MBc", "in"])).unwrap(),
            args(&["zstd", "-q", "--memory=64MB", "-c", "in"])
        );
        assert_eq!(
            normalize_attached_field_args(args(&["zstd", "-19MT2", "in"])).unwrap(),
            args(&["zstd", "-19M", "--threads=2", "in"])
        );
        let cli = Cli::try_parse_from(
            normalize_level_short_args(
                normalize_attached_field_args(args(&["zstd", "-T1", "-c", "in"])).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(cli.threads.as_deref(), Some("1"));
        assert_eq!(cli.level, None);
        let cli = Cli::try_parse_from(
            normalize_level_short_args(
                normalize_attached_field_args(args(&["zstd", "-B1M", "--zstd=ovlog=5", "in"]))
                    .unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(cli.jobsize.as_deref(), Some("1M"));
        assert_eq!(cli.zstd_params.as_deref(), Some("ovlog=5"));

        assert_eq!(
            reject_long_equals_field_args(&args(&["zstd", "--dict=dict"])).unwrap_err(),
            "Incorrect parameter: --dict=dict"
        );
        assert_eq!(
            reject_long_equals_field_args(&args(&["zstd", "--output-file=out"])).unwrap_err(),
            "Incorrect parameter: --output-file=out"
        );
        assert_eq!(
            reject_long_field_alias_args(&args(&["zstd", "--dict", "dict"])).unwrap_err(),
            "Incorrect parameter: --dict"
        );
        assert_eq!(
            reject_long_field_alias_args(&args(&["zstd", "--output-file", "out"])).unwrap_err(),
            "Incorrect parameter: --output-file"
        );
    }

    #[test]
    fn mt_advanced_parameters_parse_like_upstream_cli_surface() {
        assert_eq!(parse_job_size_value("1M").unwrap(), 1 << 20);
        assert_eq!(parse_job_size_value("512KiB").unwrap(), 512 << 10);
        assert_eq!(parse_job_size_value("1MBx").unwrap_err(), NUMERIC_SUFFIX_ERROR);
        assert_eq!(parse_job_size_value("4G").unwrap(), 4 << 30);
        let parse = |input: &str| {
            let mut p = AdvParams::default();
            parse_compression_parameters(input, &mut p).map(|ok| ok.then_some(p))
        };
        assert_eq!(parse("overlapLog=7").unwrap().unwrap().overlap_log, Some(7));
        assert_eq!(parse("overlapLog=6,ovlog=8").unwrap().unwrap().overlap_log, Some(8));
        let p = parse("wlog=23,clog=16,hlog=17,slog=3,mml=5,tlen=8,strat=4,lhlog=20,lmml=32,lblog=4,lhrlog=5")
            .unwrap()
            .unwrap();
        assert_eq!(
            p.cparams,
            CParams {
                window_log: 23,
                chain_log: 16,
                hash_log: 17,
                search_log: 3,
                min_match: 5,
                target_length: 8,
                strategy: 4,
            }
        );
        assert_eq!(
            (p.ldm_hash_log, p.ldm_min_match, p.ldm_bucket_size_log, p.ldm_hash_rate_log),
            (20, 32, Some(4), Some(5))
        );
        assert_eq!(parse("windowLog=23x").unwrap(), None);
        assert_eq!(parse("bogus=1").unwrap(), None);
        // --long only sets the window log when --zstd has not set it yet,
        // and --max overrides everything before it.
        let adv = advanced_params_from_args(&args(&["zstd", "--zstd=wlog=22", "--long=25"])).unwrap();
        assert_eq!(adv.cparams.window_log, 22);
        let adv = advanced_params_from_args(&args(&["zstd", "--long=25", "--zstd=wlog=22"])).unwrap();
        assert_eq!(adv.cparams.window_log, 22);
        let adv = advanced_params_from_args(&args(&["zstd", "--long"])).unwrap();
        assert_eq!(adv.cparams.window_log, 27);
        let adv = advanced_params_from_args(&args(&["zstd", "--zstd=wlog=22", "--max"])).unwrap();
        assert_eq!(adv.cparams.window_log, if usize::BITS == 32 { 30 } else { 31 });
    }

    #[test]
    fn level_aliases_are_rejected_like_upstream() {
        assert_eq!(
            reject_level_alias_args(&args(&["zstd", "--level", "9"])).unwrap_err(),
            "Incorrect parameter: --level"
        );
        assert_eq!(
            reject_level_alias_args(&args(&["zstd", "--level=9"])).unwrap_err(),
            "Incorrect parameter: --level=9"
        );
        assert_eq!(
            reject_level_alias_args(&args(&["zstd", "-L9"])).unwrap_err(),
            "Incorrect parameter: -L"
        );
        assert_eq!(
            reject_level_alias_args(&args(&["zstd", "-qL9"])).unwrap_err(),
            "Incorrect parameter: -L"
        );
        assert!(reject_level_alias_args(&args(&["zstd", "--", "--level=9"])).is_ok());
    }

    #[test]
    fn format_option_requires_upstream_equals_spelling() {
        let cli = Cli::try_parse_from(args(&["zstd", "--format=zstd", "-c", "-"]))
            .expect("parse upstream --format=zstd spelling");
        assert_eq!(cli.format.as_deref(), Some("zstd"));

        assert_eq!(
            reject_format_field_args(&args(&["zstd", "--format", "zstd", "-c", "-"])).unwrap_err(),
            "Incorrect parameter: --format"
        );
    }

    #[test]
    fn empty_adapt_equals_is_rejected_but_bare_adapt_is_allowed() {
        assert_eq!(
            reject_empty_adapt_equals_args(&args(&["zstd", "--adapt=", "-c", "-"])).unwrap_err(),
            "Incorrect parameter: --adapt="
        );
        assert!(reject_empty_adapt_equals_args(&args(&["zstd", "--adapt", "-c", "-"])).is_ok());
    }

    #[test]
    fn fast_and_long_options_use_upstream_numeric_prefix_parsing() {
        let fast = normalize_fast_args(args(&["zstd", "--fast=1", "-c", "-"]))
            .expect("numeric fast level is accepted");
        assert_eq!(
            fast,
            args(&["zstd", "--__zstd_pure_internal_fast=1", "-c", "-"])
        );
        assert_eq!(
            normalize_fast_args(args(&["zstd", "--fast=0abc", "-c", "-"])).unwrap_err(),
            "Incorrect parameter: --fast=0abc"
        );
        assert_eq!(
            normalize_fast_args(args(&["zstd", "--fast=1K", "-c", "-"])).unwrap(),
            args(&["zstd", "--__zstd_pure_internal_fast=1024", "-c", "-"])
        );
        assert_eq!(
            normalize_fast_args(args(&["zstd", "--fast=1M", "-c", "-"])).unwrap(),
            args(&["zstd", "--__zstd_pure_internal_fast=131072", "-c", "-"])
        );
        assert_eq!(
            normalize_fast_args(args(&["zstd", "--fast=1G", "-c", "-"])).unwrap(),
            args(&["zstd", "--__zstd_pure_internal_fast=131072", "-c", "-"])
        );
        assert_eq!(
            normalize_fast_args(args(&["zstd", "--fast=1abc", "-c", "-"])).unwrap(),
            args(&["zstd", "--__zstd_pure_internal_fast=1", "-c", "-"])
        );
        assert_eq!(
            normalize_fast_args(args(&["zstd", "--fast=1Kabc", "-c", "-"])).unwrap(),
            args(&["zstd", "--__zstd_pure_internal_fast=1024", "-c", "-"])
        );
        assert_eq!(
            normalize_fast_args(args(&["zstd", "--fast=4294967296", "-c", "-"])).unwrap_err(),
            "error: numeric value overflows 32-bit unsigned int"
        );
    }

    #[test]
    fn short_level_digits_accept_upstream_size_suffixes_and_overflow_errors() {
        assert_eq!(
            normalize_level_short_args(args(&["zstd", "-1Kq", "-c", "-"])).unwrap(),
            args(&["zstd", "--level=1024", "-q", "-c", "-"])
        );
        assert_eq!(
            normalize_level_short_args(args(&["zstd", "-1KiBq", "-c", "-"])).unwrap(),
            args(&["zstd", "--level=1024", "-q", "-c", "-"])
        );
        assert_eq!(
            normalize_level_short_args(args(&["zstd", "-1Gq", "-c", "-"])).unwrap(),
            args(&["zstd", "--level=1073741824", "-q", "-c", "-"])
        );
        assert_eq!(
            normalize_level_short_args(args(&["zstd", "-3Gq", "-c", "-"])).unwrap(),
            args(&["zstd", "--level=-1073741824", "-q", "-c", "-"])
        );
        assert_eq!(
            normalize_level_short_args(args(&["zstd", "-4294967296", "-c", "-"])).unwrap_err(),
            "error: numeric value overflows 32-bit unsigned int"
        );
    }

    #[test]
    fn adapt_parameters_validate_and_bound_levels_like_upstream() {
        assert_eq!(
            parse_adapt_parameters("min=5").unwrap(),
            (5, ZSTD_maxCLevel())
        );
        assert_eq!(
            parse_adapt_parameters("max=1").unwrap(),
            (ZSTD_minCLevel(), 1)
        );
        assert_eq!(parse_adapt_parameters("min=1,max=5").unwrap(), (1, 5));
        assert_eq!(
            parse_adapt_parameters("min=").unwrap(),
            (0, ZSTD_maxCLevel())
        );
        assert_eq!(
            parse_adapt_parameters("min=4294967296").unwrap_err(),
            "error: numeric value overflows 32-bit int"
        );
        assert_eq!(
            parse_adapt_parameters("max=-1").unwrap(),
            (ZSTD_minCLevel(), -1)
        );
        assert_eq!(parse_adapt_parameters("min=-5,max=-1").unwrap(), (-5, -1));
        // S106: beyond int is rejected (was -1073741824).
        assert_eq!(
            parse_adapt_parameters("min=3G").unwrap_err(),
            "error: numeric value overflows 32-bit int"
        );
        assert_eq!(
            parse_adapt_parameters("max=3000000000").unwrap_err(),
            "error: numeric value overflows 32-bit int"
        );
        // S104/S105: clamped to the supported levels before the comparison
        // (max=-3M alone was rejected).
        let (min_c, max_c) = (ZSTD_minCLevel(), ZSTD_maxCLevel());
        assert_eq!(parse_adapt_parameters("max=-3M").unwrap(), (min_c, min_c));
        assert_eq!(parse_adapt_parameters("min=-200000").unwrap(), (min_c, max_c));
        assert_eq!(parse_adapt_parameters("max=-200000").unwrap(), (min_c, min_c));
        assert_eq!(parse_adapt_parameters("min=200000").unwrap(), (max_c, max_c));
        assert_eq!(
            parse_adapt_parameters("min=-200000,max=-200000").unwrap(),
            (min_c, min_c)
        );
        assert_eq!(parse_adapt_parameters("min=1,max=200000").unwrap(), (1, max_c));
        assert_eq!(
            parse_adapt_parameters("min=200000,max=200000").unwrap(),
            (max_c, max_c)
        );
        assert_eq!(parse_adapt_parameters("max=2147483647").unwrap(), (min_c, max_c));
        assert!(parse_adapt_parameters("bad").is_err());
        assert!(parse_adapt_parameters("min=6,max=2").is_err());

        let (adapt_min, adapt_max) = parse_adapt_parameters("min=5,max=9").unwrap();
        let mut requested_level = 3;
        if requested_level < adapt_min {
            requested_level = adapt_min;
        }
        if requested_level > adapt_max {
            requested_level = adapt_max;
        }
        assert_eq!(requested_level, 5);
    }

    #[test]
    fn ultra_unlocks_upstream_high_compression_levels() {
        let cli = Cli::try_parse_from(
            normalize_level_short_args(args(&["zstd", "--ultra", "-22", "-c", "input"])).unwrap(),
        )
        .expect("parse --ultra with level 22");

        assert!(cli.ultra);
        assert_eq!(cli.level, Some(22));
        assert_eq!(resolve_compression_level(22, true, 0), ZSTD_maxCLevel());
        assert_eq!(resolve_compression_level(22, false, 0), 19);
    }

    #[test]
    fn output_file_dash_rejection_tracks_source_spelling() {
        assert!(output_file_stdout_mark_is_rejected(&args(&[
            "zstd", "-o", "-", "-"
        ])));
        assert!(output_file_stdout_mark_is_rejected(&args(&[
            "zstd",
            "--output-file=-",
            "-"
        ])));
        assert!(!output_file_stdout_mark_is_rejected(&args(&[
            "zstd", "-o=-", "in.txt"
        ])));
        let normalized = normalize_attached_field_args(args(&["zstd", "-o=-", "in.txt"])).unwrap();
        assert_eq!(
            last_output_directive(&normalized),
            Some(OutputDirective::File)
        );
        let normalized =
            normalize_attached_field_args(args(&["zstd", "-oc", "out", "in.txt"])).unwrap();
        assert_eq!(
            last_output_directive(&normalized),
            Some(OutputDirective::Stdout)
        );
    }

    #[test]
    fn path_fields_use_last_upstream_value_across_equal_and_separate_forms() {
        let normalized =
            normalize_attached_field_args(args(&["zstd", "-o", "one", "-o=two", "in.txt"]))
                .unwrap();
        assert_eq!(
            last_path_field(&normalized, "-o", "--__zstd_pure_internal_output_file"),
            Some(PathBuf::from("two"))
        );

        let normalized =
            normalize_attached_field_args(args(&["zstd", "-o=one", "-o", "two", "in.txt"]))
                .unwrap();
        assert_eq!(
            last_path_field(&normalized, "-o", "--__zstd_pure_internal_output_file"),
            Some(PathBuf::from("two"))
        );

        let normalized =
            normalize_attached_field_args(args(&["zstd", "-D", "dict1", "-D=dict2", "in.txt"]))
                .unwrap();
        assert_eq!(
            last_path_field(&normalized, "-D", "--__zstd_pure_internal_dict"),
            Some(PathBuf::from("dict2"))
        );

        let normalized =
            normalize_attached_field_args(args(&["zstd", "-D=dict1", "-D", "dict2", "in.txt"]))
                .unwrap();
        assert_eq!(
            last_path_field(&normalized, "-D", "--__zstd_pure_internal_dict"),
            Some(PathBuf::from("dict2"))
        );
    }

    #[test]
    fn decompress_output_name_restores_tar_suffix_for_tzst() {
        assert_eq!(
            infer_output_path(Path::new("archive.tzst"), true, "zstd"),
            Some(PathBuf::from("archive.tar"))
        );
        assert_eq!(
            infer_output_path(Path::new("archive.tar.zst"), true, "zstd"),
            Some(PathBuf::from("archive.tar"))
        );
        assert_eq!(infer_output_path(Path::new(".zst"), true, "zstd"), None);
        assert_eq!(infer_output_path(Path::new(".tzst"), true, "zstd"), None);
    }

    #[test]
    fn compress_output_name_uses_selected_format_suffix() {
        assert_eq!(
            infer_output_path(Path::new("payload"), false, "zstd"),
            Some(PathBuf::from("payload.zst"))
        );
        assert_eq!(
            infer_output_path(Path::new("payload"), false, "gzip"),
            Some(PathBuf::from("payload.gz"))
        );
    }

    /// A gzip member made of stored deflate blocks.
    fn gzip_stored(payload: &[u8]) -> Vec<u8> {
        let mut gz = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3];
        let chunks: Vec<&[u8]> = if payload.is_empty() {
            vec![&[]]
        } else {
            payload.chunks(65_535).collect()
        };
        for (i, chunk) in chunks.iter().enumerate() {
            gz.push(u8::from(i + 1 == chunks.len()));
            let len = chunk.len() as u16;
            gz.extend_from_slice(&len.to_le_bytes());
            gz.extend_from_slice(&(!len).to_le_bytes());
            gz.extend_from_slice(chunk);
        }
        gz.extend_from_slice(&crc32_ieee(payload).to_le_bytes());
        gz.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        gz
    }

    /// Runs the streaming gzip decoder over `src` through a tiny input
    /// buffer; returns the result, the emitted output and the unread rest.
    fn inflate_vec(src: &[u8]) -> (Result<u64, InflateError>, Vec<u8>, Vec<u8>) {
        let mut input = InBuf::new(Box::new(io::Cursor::new(src.to_vec())), 7);
        let mut out = Vec::new();
        let mut emit = |data: &[u8]| {
            out.extend_from_slice(data);
            Ok(())
        };
        let result = inflate_gzip_member(&mut input, &mut emit);
        let mut rest = Vec::new();
        loop {
            input.fill(1).unwrap();
            if input.loaded() == 0 {
                break;
            }
            rest.extend_from_slice(input.data());
            let n = input.loaded();
            input.consume(n);
        }
        (result, out, rest)
    }

    #[test]
    fn gzip_member_decoder_splits_members_and_validates_trailer() {
        let payload = b"stored gzip payload ".repeat(5000);
        let mut gz = gzip_stored(&payload);
        let member_len = gz.len();
        gz.extend_from_slice(b"trailing zstd frame");
        let (result, out, rest) = inflate_vec(&gz);
        assert_eq!(result, Ok(payload.len() as u64));
        assert_eq!(out, payload);
        assert_eq!(rest, b"trailing zstd frame");
        // Truncated: what was decoded is still emitted, as zlib does.
        let (result, out, _) = inflate_vec(&gz[..member_len - 1]);
        assert_eq!(result, Err(InflateError::Truncated));
        assert_eq!(out, payload);
        let (result, out, _) = inflate_vec(&gz[..member_len - 20]);
        assert_eq!(result, Err(InflateError::Truncated));
        assert_eq!(out[..], payload[..out.len()]);
        assert!(out.len() > payload.len() / 2);

        let mut corrupted = gz.clone();
        corrupted[member_len - 8] ^= 0x01;
        assert_eq!(inflate_vec(&corrupted).0, Err(InflateError::Data));

        // Fixed-Huffman block: "a" then end of block ("\x4b\x04\x00").
        let mut fixed = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3, 0x4b, 0x04, 0x00];
        fixed.extend_from_slice(&crc32_ieee(b"a").to_le_bytes());
        fixed.extend_from_slice(&1u32.to_le_bytes());
        assert_eq!(inflate_vec(&fixed), (Ok(1), b"a".to_vec(), Vec::new()));
    }

    #[test]
    fn gzip_member_decoder_checks_header_crc() {
        let payload = b"stored gzip payload with a header checksum";
        let mut gz = gzip_stored(payload);
        gz[3] |= 0x02;
        let header_checksum = (crc32_ieee(&gz[..10]) as u16).to_le_bytes();
        gz.splice(10..10, header_checksum);
        assert_eq!(inflate_vec(&gz).1, payload);

        let mut bad = gz.clone();
        bad[10] ^= 1;
        assert_eq!(inflate_vec(&bad).0, Err(InflateError::Data));
    }

    /// Round 8: gzip members were decoded in memory (the whole input and
    /// the whole output), so a small member of zeros exhausted memory
    /// where upstream streams it. The decoder now keeps only its 32 KiB
    /// window plus one output chunk.
    #[test]
    fn gzip_member_decoder_streams_with_bounded_memory() {
        // Fixed-Huffman member: 'a', then matches of length 258 at
        // distance 1 (symbol 285 = 8 bits 11000101, distance code 0 = 5 bits).
        let mut bits: Vec<u8> = Vec::new();
        let mut push = |value: u32, n: u32, msb_first: bool| {
            for i in 0..n {
                let bit = if msb_first { value >> (n - 1 - i) } else { value >> i } & 1;
                bits.push(bit as u8);
            }
        };
        push(1, 1, false); // final
        push(1, 2, false); // fixed
        push(0x30 + u32::from(b'a'), 8, true);
        let matches = 40_000u64;
        for _ in 0..matches {
            push(0xc5, 8, true);
            push(0, 5, true);
        }
        push(0, 7, true); // end of block
        let mut gz = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3];
        for chunk in bits.chunks(8) {
            gz.push(chunk.iter().enumerate().fold(0u8, |b, (i, &bit)| b | (bit << i)));
        }
        let total = 1 + matches * 258;
        let crc = crc32_update(0, &vec![b'a'; total as usize]);
        gz.extend_from_slice(&crc.to_le_bytes());
        gz.extend_from_slice(&(total as u32).to_le_bytes());

        let mut input = InBuf::new(Box::new(io::Cursor::new(gz)), 1024);
        let (mut seen, mut largest) = (0u64, 0usize);
        let mut emit = |data: &[u8]| {
            assert!(data.iter().all(|&b| b == b'a'));
            seen += data.len() as u64;
            largest = largest.max(data.len());
            Ok(())
        };
        assert_eq!(inflate_gzip_member(&mut input, &mut emit), Ok(total));
        assert_eq!(seen, total);
        assert!(largest <= ZSTD_DStreamOutSize() + 258, "chunk of {largest} bytes");
    }

    fn test_prefs() -> Prefs {
        Prefs {
            ctype: CompressionType::Zstd,
            magicless: false,
            test_mode: false,
            overwrite: true,
            allow_block_devices: false,
            remove_src: false,
            checksum: true,
            content_size: true,
            dict_id: true,
            sparse: 1,
            pass_through: None,
            mem_limit: 1 << 27,
            level: 3,
            ldm: false,
            row_match_finder: ZSTD_ParamSwitch_e::ZSTD_ps_auto,
            adv: AdvParams::default(),
            nb_workers: 0,
            job_size: 0,
            rsyncable: false,
            adapt: false,
            summary_always: false,
            has_stdin_input: false,
            has_stdout_output: false,
            nb_files_total: 1,
            nb_files_processed: 0,
            total_in: 0,
            total_out: 0,
        }
    }

    #[test]
    fn output_is_committed_only_after_processing_succeeds() {
        let prefs = test_prefs();
        let path = env::temp_dir().join(format!("zstd-output-commit-{}.zst", std::process::id()));
        let out = Out::File(path.clone());
        let mut sink = open_dst_file(&prefs, ParentDir::default(), None, None, &out, None, false).unwrap().unwrap();
        sink.write(b"previous output").unwrap();
        assert!(sink.close(true).unwrap());

        let mut sink = open_dst_file(&prefs, ParentDir::default(), None, None, &out, None, false).unwrap().unwrap();
        sink.write(b"partial output").unwrap();
        assert!(sink.close(false).unwrap());
        assert_eq!(fs::read(&path).unwrap(), b"previous output");

        // Sparse output keeps the bytes and the length, including a
        // trailing zero run.
        let mut data = vec![0u8; 100_000];
        data[70_000] = 7;
        let mut sink = open_dst_file(&prefs, ParentDir::default(), None, None, &out, None, true).unwrap().unwrap();
        sink.write(&data).unwrap();
        sink.sparse_end().unwrap();
        assert!(sink.close(true).unwrap());
        assert_eq!(fs::read(&path).unwrap(), data);
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn compat_filter_drains_stdout_while_feeding_stdin() {
        let payload: Vec<u8> = (0..2 * 1024 * 1024u32).map(|i| (i % 251) as u8).collect();
        let path = env::temp_dir().join(format!("zstd-filter-stream-{}", std::process::id()));
        let prefs = test_prefs();
        let mut input = InBuf::new(Box::new(io::Cursor::new(payload.clone())), 1000);
        let mut sink = open_dst_file(&prefs, ParentDir::default(), None, None, &Out::File(path.clone()), None, false)
            .unwrap()
            .unwrap();
        let sizes = run_filter("cat", &[], &mut input, &mut sink, "cat", None).unwrap().unwrap();
        assert!(sink.close(true).unwrap());
        assert_eq!(sizes, (payload.len() as u64, payload.len() as u64));
        assert_eq!(fs::read(&path).unwrap(), payload);
        fs::remove_file(&path).unwrap();
        // A failing tool reports its message; the output side stays usable.
        let mut input = InBuf::new(Box::new(io::Cursor::new(payload.clone())), 1000);
        let mut sink = Sink::Null;
        let err = run_filter("false", &[], &mut input, &mut sink, "false", None).unwrap().unwrap_err();
        assert!(err.starts_with("false encoder/decoder"), "{err}");
    }

    #[test]
    fn same_existing_input_and_output_is_rejected_even_with_force() {
        let path = std::env::temp_dir().join(format!(
            "zstd_pure_same_input_output_{}",
            std::process::id()
        ));
        fs::write(&path, b"same file guard").unwrap();
        let prefs = test_prefs();
        let src_stat = fs::metadata(&path).unwrap();
        let dir = util_open_parent_dir(&path, &ParentDir::default(), None).unwrap();
        let opened = open_dst_file(&prefs, dir, Some(&path), Some(&src_stat), &Out::File(path.clone()), None, false)
            .unwrap()
            .is_some();
        let content = fs::read(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert!(!opened);
        assert_eq!(content, b"same file guard");
    }

    #[test]
    fn clap_parse_errors_return_through_quiet_gate() {
        let err = Cli::try_parse_from(
            normalize_level_short_args(args(&["zstd", "-qq", "--not-a-real-option"])).unwrap(),
        )
        .unwrap_err();

        assert!(!matches!(
            err.kind(),
            ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
        ));
        assert_eq!(
            raw_quiet_level(&args(&["zstd", "-qq", "--not-a-real-option"])),
            2
        );
    }
}
