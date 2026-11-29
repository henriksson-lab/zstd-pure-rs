//! `zstd` CLI binary — pure-Rust port of a subset of upstream's
//! `zstd/programs/zstdcli.c`. Supports compression + decompression
//! of `.zst` files end-to-end, raw-content dictionaries via `-D`,
//! XXH64 checksum trailers via `--check` / `--no-check`, verbose
//! ratio reporting via `-v`, and buffered stdin/stdout via `-`.

use clap::{error::ErrorKind, ArgAction, CommandFactory, Parser};
use std::env;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command as ProcessCommand, ExitCode, Stdio};

use zstd_pure_rs::common::error::{ERR_getErrorName, ERR_isError};
use zstd_pure_rs::prelude::{
    ZSTD_CCtx_loadDictionary, ZSTD_CCtx_setParameter, ZSTD_CCtx_setPledgedSrcSize,
    ZSTD_CStreamInSize, ZSTD_CStreamOutSize, ZSTD_EndDirective, ZSTD_cParameter, ZSTD_compress2,
    ZSTD_compressBound, ZSTD_compressStream, ZSTD_compressStream2, ZSTD_createCCtx, ZSTD_endStream,
    ZSTD_forceIgnoreChecksum_e, ZSTD_maxCLevel, ZSTD_minCLevel,
};
use zstd_pure_rs::prelude::{ZSTD_DCtx_setParameter, ZSTD_createDCtx, ZSTD_dParameter};
use zstd_pure_rs::prelude::{
    ZSTD_DCtx_loadDictionary, ZSTD_DStreamOutSize, ZSTD_decompressStream, ZSTD_WINDOWLOG_MAX_32,
    ZSTD_WINDOWLOG_MAX_64,
};
use zstd_pure_rs::prelude::{
    ZSTD_DCtx_setFormat, ZSTD_findFrameSizeInfo, ZSTD_format_e,
    ZSTD_CONTENTSIZE_ERROR, ZSTD_MAGICNUMBER, ZSTD_MAGIC_SKIPPABLE_MASK,
    ZSTD_MAGIC_SKIPPABLE_START,
};
#[cfg(test)]
use zstd_pure_rs::prelude::{ZSTD_getFrameContentSize, ZSTD_CONTENTSIZE_UNKNOWN};

const UPSTREAM_ZSTD_VERSION: &str = "1.6.0";
const UPSTREAM_ZSTD_VERSION_BANNER: &str = "*** Zstandard CLI (64-bit) v1.6.0, by Yann Collet ***";
const FILE_OUTPUT_BUFFER_SIZE: usize = 1 << 20;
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
    #[arg(long = "level", default_value_t = 3, hide = true)]
    level: i32,

    /// Internal normalized `--fast[=#]` level.
    #[arg(long = "__zstd_pure_internal_fast", hide = true)]
    fast_level: Option<u32>,

    /// Enable levels beyond 19, up to 22; requires more memory.
    #[arg(long = "ultra")]
    ultra: bool,

    /// Enable long distance matching. The pure-Rust subset treats it as an ultra-level unlock.
    #[arg(long = "long", num_args = 0..=1, require_equals = true, default_missing_value = "27", hide = true)]
    long: Option<String>,

    /// Maximum compression shorthand. The pure-Rust subset maps it to max level.
    #[arg(long = "max", hide = true)]
    max: bool,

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

    #[arg(long = "rsyncable", hide = true)]
    rsyncable: bool,

    #[arg(long = "adapt", num_args = 0..=1, require_equals = true, default_missing_value = "", hide = true)]
    adapt: Option<String>,

    #[arg(long = "format", require_equals = true, hide = true)]
    format: Option<String>,

    /// Spawn worker threads for compression. `-T0` selects the upstream-style automatic default.
    #[arg(short = 'T', long = "threads", value_name = "THREADS", hide = true)]
    threads: Option<u32>,

    /// Disable worker threads and run compression in the caller thread.
    #[arg(long = "single-thread", hide = true)]
    single_thread: bool,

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

struct SinkWriter;

impl Write for SinkWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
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
            } else if s.len() > 2
                && s.starts_with('-')
                && !s.starts_with("--")
                && s[1..].char_indices().any(|(idx, c)| {
                    matches!(c, 'D' | 'o' | 'T')
                        || (c == 'B'
                            && (idx == 0
                                || s[1..][..idx].chars().last().is_some_and(|prev| {
                                    !prev.is_ascii_digit() && !matches!(prev, 'K' | 'M' | 'G' | 'i')
                                })))
                })
            {
                let mut chars = s[1..].chars().peekable();
                while let Some(c) = chars.next() {
                    match c {
                        'D' | 'o' | 'T' | 'B' => {
                            if chars.peek() == Some(&'=') {
                                chars.next();
                                let value = chars.by_ref().collect::<String>();
                                let long = match c {
                                    'D' => "--__zstd_pure_internal_dict",
                                    'o' => "--__zstd_pure_internal_output_file",
                                    'T' => "--threads",
                                    'B' => "--jobsize",
                                    _ => unreachable!(),
                                };
                                normalized.push(OsString::from(format!("{long}={value}")));
                                break;
                            }
                            let normalized_field = if c == 'B' {
                                "--jobsize".to_string()
                            } else {
                                format!("-{c}")
                            };
                            normalized.push(OsString::from(normalized_field));
                            let value = if matches!(c, 'T' | 'B') {
                                let value = chars.by_ref().collect::<String>();
                                if value.is_empty() {
                                    iter.next().ok_or_else(|| {
                                        "error: missing command argument ".to_string()
                                    })?
                                } else {
                                    OsString::from(value)
                                }
                            } else {
                                iter.next()
                                    .ok_or_else(|| "error: missing command argument ".to_string())?
                            };
                            if value.to_str().is_some_and(|value| value.starts_with('-')) {
                                return Err(
                                    "error: command cannot be separated from its argument by another command ".into(),
                                );
                            }
                            normalized.push(value);
                            if matches!(c, 'T' | 'B') {
                                break;
                            }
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

fn print_upstream_help(directive: TerminalDirective) -> Result<(), String> {
    match directive {
        TerminalDirective::ShortHelp => Cli::command().print_help().map_err(|e| e.to_string())?,
        TerminalDirective::LongHelp => Cli::command()
            .print_long_help()
            .map_err(|e| e.to_string())?,
        TerminalDirective::Version => unreachable!("version has a separate printer"),
    }
    println!();
    Ok(())
}

fn print_upstream_version(display_level: i32) {
    if display_level < 2 {
        println!("{UPSTREAM_ZSTD_VERSION}");
    } else {
        println!("{UPSTREAM_ZSTD_VERSION_BANNER}");
        if display_level >= 3 {
            println!("*** supports: zstd, gzip, lz4, lzma, xz ");
        }
    }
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
    if !rest.is_empty() || min > max {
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
                    "command cannot be separated from its argument by another command".into(),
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

fn long_window_log(long: Option<&str>) -> Result<Option<i32>, String> {
    long.map(|value| read_unsigned_prefix_checked(value).map(|(value, _)| value as i32))
        .transpose()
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

fn read_input(path: &Path) -> io::Result<Vec<u8>> {
    if path == Path::new("-") {
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf)?;
        Ok(buf)
    } else {
        fs::read(path)
    }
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
        let s = input.to_string_lossy();
        for ext in [".tzst", ".tgz", ".txz", ".tlz4"] {
            if let Some(stripped) = s.strip_suffix(ext) {
                if stripped.is_empty() {
                    return None;
                }
                return Some(PathBuf::from(format!("{stripped}.tar")));
            }
        }
        for ext in [".zst", ".zstd", ".gz", ".xz", ".lzma", ".lz4"] {
            if let Some(stripped) = s.strip_suffix(ext) {
                if stripped.is_empty() {
                    return None;
                }
                return Some(PathBuf::from(stripped));
            }
        }
        None
    } else {
        Some(PathBuf::from(format!(
            "{}{}",
            input.display(),
            compression_extension(format)
        )))
    }
}

fn output_path_for_input(
    input: &Path,
    decompress: bool,
    explicit_stdout: bool,
    effective_output_file: Option<&PathBuf>,
    format: &str,
) -> Result<Option<PathBuf>, String> {
    if let Some(output_file) = effective_output_file {
        return Ok(Some(output_file.clone()));
    }
    if explicit_stdout || input == Path::new("-") {
        return Ok(None);
    }
    match infer_output_path(input, decompress, format) {
        Some(path) => Ok(Some(path)),
        None => Err(format!(
            "{}: unknown suffix (.zst/.tzst/.gz/.tgz/.xz/.txz/.lzma/.lz4/.tlz4 expected). Can't derive the output file name. Specify it with -o dstFileName. Ignoring.",
            input.display()
        )),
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
    let mut answer = [0u8; 1];
    let accepted = stdin.read(&mut answer).map_err(|e| e.to_string())? == 1
        && acceptable_letters.contains(&answer[0]);
    let mut flush = Vec::new();
    stdin
        .read_until(b'\n', &mut flush)
        .map_err(|e| e.to_string())?;
    if !accepted {
        eprintln!("{abort_msg} ");
        return Err(String::new());
    }
    Ok(())
}

/// Asks before replacing an existing regular file (upstream's
/// `UTIL_isRegularFile`, which follows symlinks); other existing entries
/// (devices, pipes, dangling symlinks) are written without asking. Returns
/// whether something already exists at `path`.
fn prepare_output_path(
    path: Option<&Path>,
    force: bool,
    display_level: i32,
    has_stdin_input: bool,
) -> Result<bool, String> {
    let Some(path) = path else {
        return Ok(false);
    };
    match fs::symlink_metadata(path) {
        Ok(_) => {}
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(format!("{}: {err}", path.display())),
    }
    if force || !fs::metadata(path).is_ok_and(|meta| meta.is_file()) {
        return Ok(true);
    }
    if display_level <= 1 {
        if display_level >= 1 {
            eprintln!("zstd: {} already exists; not overwritten  ", path.display());
        }
        return Err(String::new());
    }
    eprint!("zstd: {} already exists; ", path.display());
    require_user_confirmation(
        "overwrite (y/n) ? ",
        "Not overwritten  ",
        b"yY",
        has_stdin_input,
    )?;
    Ok(true)
}

/// Upstream's `UTIL_setFDStat` + `UTIL_utime`: the output of a regular
/// source file gets its group, permission bits, owner (best effort) and
/// access/modification times.
fn transfer_source_stat(file: &File, source: &fs::Metadata) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{fchown, MetadataExt, PermissionsExt};

        let _ = fchown(file, None, Some(source.gid()));
        let _ = file.set_permissions(fs::Permissions::from_mode(source.mode() & 0o777));
        let _ = fchown(file, Some(source.uid()), None);
    }
    #[cfg(not(unix))]
    let _ = file.set_permissions(source.permissions());
    let mut times = fs::FileTimes::new();
    if let Ok(accessed) = source.accessed() {
        times = times.set_accessed(accessed);
    }
    if let Ok(modified) = source.modified() {
        times = times.set_modified(modified);
    }
    let _ = file.set_times(times);
}

/// Writes the output file `path`. A regular file is written to a temporary
/// file next to it and renamed over `path` only once `write` succeeded, so
/// a failure leaves no partial output, and an existing symlink is replaced
/// rather than written through (upstream unlinks an existing output before
/// creating it). Devices and pipes are written directly, as upstream does.
/// `replace` is `prepare_output_path`'s answer; `source` is the stat of a
/// regular input file whose attributes the output takes over.
fn with_output_file<T>(
    path: &Path,
    replace: bool,
    source: Option<&fs::Metadata>,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<T, String>,
) -> Result<T, String> {
    let output_error = |err| format!("{}: {err}", path.display());
    match fs::metadata(path) {
        Ok(meta) if meta.is_dir() => return Err(format!("{}: Is a directory", path.display())),
        Ok(meta) if !meta.is_file() => {
            let file = File::options().write(true).open(path).map_err(output_error)?;
            if file.metadata().map_err(output_error)?.is_file() {
                return Err(format!("{}: output type changed while opening", path.display()));
            }
            let mut writer = BufWriter::with_capacity(FILE_OUTPUT_BUFFER_SIZE, file);
            let result = write(&mut writer)?;
            writer.flush().map_err(output_error)?;
            return Ok(result);
        }
        _ => {}
    }
    if !replace && fs::symlink_metadata(path).is_ok() {
        // Appeared after `prepare_output_path` checked.
        return Err(output_error(io::Error::from(io::ErrorKind::AlreadyExists)));
    }

    let tmp_path = path.with_extension(format!(
        "{}.tmp.{}",
        path.extension().and_then(|ext| ext.to_str()).unwrap_or("out"),
        std::process::id()
    ));
    let mut options = File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    if source.is_some() {
        use std::os::unix::fs::OpenOptionsExt;

        // Upstream's TEMPORARY_FILE_PERMISSIONS until the source's are set.
        options.mode(0o600);
    }
    let file = options
        .open(&tmp_path)
        .map_err(|err| format!("{}: {err}", tmp_path.display()))?;
    let mut writer = BufWriter::with_capacity(FILE_OUTPUT_BUFFER_SIZE, file);
    let result = write(&mut writer).and_then(|result| {
        writer.flush().map_err(output_error)?;
        if let Some(source) = source {
            transfer_source_stat(writer.get_ref(), source);
        }
        Ok(result)
    });
    drop(writer);
    let result = result.and_then(|result| {
        fs::rename(&tmp_path, path).map_err(output_error)?;
        Ok(result)
    });
    if result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    result
}

fn file_starts_like_zstd(input: &Path) -> io::Result<bool> {
    let mut file = File::open(input)?;
    let mut prefix = [0u8; 4];
    let mut filled = 0usize;
    while filled < prefix.len() {
        match file.read(&mut prefix[filled..])? {
            0 => return Ok(false),
            n => filled += n,
        }
    }
    let magic = u32::from_le_bytes(prefix);
    Ok(magic == ZSTD_MAGICNUMBER
        || (magic & ZSTD_MAGIC_SKIPPABLE_MASK) == ZSTD_MAGIC_SKIPPABLE_START)
}

fn configure_zstd_compressor(
    cctx: &mut zstd_pure_rs::prelude::ZSTD_CCtx,
    level: i32,
    checksum: bool,
    content_size: bool,
    pledged_size: u64,
    nb_workers: i32,
    job_size: usize,
    overlap_log: Option<i32>,
) -> Result<(), String> {
    for (param, value) in [
        (ZSTD_cParameter::ZSTD_c_compressionLevel, level),
        (
            ZSTD_cParameter::ZSTD_c_contentSizeFlag,
            if content_size { 1 } else { 0 },
        ),
        (
            ZSTD_cParameter::ZSTD_c_checksumFlag,
            if checksum { 1 } else { 0 },
        ),
        (ZSTD_cParameter::ZSTD_c_dictIDFlag, 0),
        (
            ZSTD_cParameter::ZSTD_c_format,
            ZSTD_format_e::ZSTD_f_zstd1 as i32,
        ),
        (ZSTD_cParameter::ZSTD_c_nbWorkers, nb_workers),
        (
            ZSTD_cParameter::ZSTD_c_jobSize,
            job_size.min(i32::MAX as usize) as i32,
        ),
    ] {
        let rc = ZSTD_CCtx_setParameter(cctx, param, value);
        if ERR_isError(rc) {
            return Err(ERR_getErrorName(rc).to_string());
        }
    }
    if let Some(overlap_log) = overlap_log {
        let rc = ZSTD_CCtx_setParameter(cctx, ZSTD_cParameter::ZSTD_c_overlapLog, overlap_log);
        if ERR_isError(rc) {
            return Err(ERR_getErrorName(rc).to_string());
        }
    }
    let rc = ZSTD_CCtx_setPledgedSrcSize(cctx, pledged_size);
    if ERR_isError(rc) {
        return Err(ERR_getErrorName(rc).to_string());
    }
    Ok(())
}

fn upstream_default_nb_workers() -> u32 {
    let cores = std::thread::available_parallelism()
        .map(|cores| cores.get())
        .unwrap_or(1);
    ((cores / 4).clamp(1, 4)) as u32
}

fn parse_nb_workers_value(value: &str) -> Result<u32, String> {
    let (threads, rest) = read_unsigned_prefix_checked(value)?;
    if !rest.is_empty() {
        return Err(format!("Incorrect parameter: -T{value}"));
    }
    Ok(threads)
}

fn parse_job_size_value(value: &str) -> Result<usize, String> {
    let (job_size, rest) = read_unsigned_prefix_checked(value)?;
    if !rest.is_empty() {
        return Err(format!("Incorrect parameter: --jobsize={value}"));
    }
    Ok(job_size as usize)
}

fn parse_zstd_overlap_log(value: &str) -> Result<Option<i32>, String> {
    let mut rest = value;
    loop {
        let Some((key, after_key)) = rest.split_once('=') else {
            return Err(format!("Incorrect parameter: --zstd={value}"));
        };
        if !matches!(key, "overlapLog" | "ovlog") {
            return Err(format!("Incorrect parameter: --zstd={value}"));
        }
        let value_end = after_key
            .bytes()
            .position(|byte| byte == b',')
            .unwrap_or(after_key.len());
        let param_value = &after_key[..value_end];
        let (parsed, unused) = read_unsigned_prefix_checked(param_value)?;
        if param_value.is_empty() || !unused.is_empty() {
            return Err(format!("Incorrect parameter: --zstd={value}"));
        }
        let overlap_log = parsed.min(i32::MAX as u32) as i32;
        if value_end == after_key.len() {
            return Ok(Some(overlap_log));
        }
        rest = &after_key[value_end + 1..];
        if rest.is_empty() {
            return Err(format!("Incorrect parameter: --zstd={value}"));
        }
    }
}

fn env_nb_workers() -> Result<Option<u32>, String> {
    let Ok(value) = env::var("ZSTD_NBTHREADS") else {
        return Ok(None);
    };
    if value.is_empty() {
        return Ok(None);
    }
    parse_nb_workers_value(&value).map(Some)
}

fn resolve_nb_workers(cli: &Cli, decompress: bool) -> Result<i32, String> {
    if decompress {
        return Ok(0);
    }
    if cli.single_thread {
        return Ok(0);
    }
    let workers = match cli.threads {
        Some(0) => upstream_default_nb_workers(),
        Some(workers) => workers,
        None => env_nb_workers()?.unwrap_or_else(upstream_default_nb_workers),
    };
    Ok(workers.min(i32::MAX as u32) as i32)
}

fn read_exact_vec<R: Read>(reader: &mut R, len: usize) -> io::Result<Vec<u8>> {
    // `Read` implementations may read the buffer they are given, so it
    // must be initialized.
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

fn stream_buffered_compress_zstd_file_to_writer<W: Write + ?Sized>(
    input: &Path,
    writer: &mut W,
    level: i32,
    checksum: bool,
    content_size: bool,
    nb_workers: i32,
    job_size: usize,
    overlap_log: Option<i32>,
) -> Result<(usize, usize), String> {
    let file = File::open(input).map_err(|e| format!("{}: {e}", input.display()))?;
    let src_size = file
        .metadata()
        .map_err(|e| format!("{}: {e}", input.display()))?
        .len();
    let mut reader = file;
    if level >= 23
        && src_size <= 256 << 20
        && nb_workers == 0
        && job_size == 0
        && overlap_log.is_none()
    {
        let src = read_exact_vec(&mut reader, src_size as usize)
            .map_err(|e| format!("{}: {e}", input.display()))?;
        let compressed = compress_bytes(
            &src,
            level,
            None,
            checksum,
            content_size,
            false,
            false,
            None,
            true,
        )?;
        writer.write_all(&compressed).map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
        return Ok((src.len(), compressed.len()));
    }
    let mut cctx = ZSTD_createCCtx().ok_or("cctx alloc failed")?;
    configure_zstd_compressor(
        &mut cctx,
        level,
        checksum,
        content_size,
        src_size,
        nb_workers,
        job_size,
        overlap_log,
    )?;

    let file_chunk_size = ZSTD_CStreamInSize().max(1);
    let mut input_buf = vec![0u8; file_chunk_size];
    let mut output_buf = vec![0u8; ZSTD_CStreamOutSize().saturating_mul(2).max(32)];
    let mut total_in = 0usize;
    let mut total_out = 0usize;
    let mut ended = false;

    loop {
        let read = reader
            .read(&mut input_buf)
            .map_err(|e| format!("{}: {e}", input.display()))?;
        if read == 0 {
            break;
        }
        total_in = total_in.saturating_add(read);
        let final_chunk = total_in as u64 == src_size;
        let end_in_stream = final_chunk && read >= ZSTD_CStreamInSize();
        let end_op = if end_in_stream {
            ZSTD_EndDirective::ZSTD_e_end
        } else {
            ZSTD_EndDirective::ZSTD_e_continue
        };
        let mut src_pos = 0usize;
        while src_pos < read || (end_in_stream && !ended) {
            let mut dst_pos = 0usize;
            let rc = ZSTD_compressStream2(
                &mut cctx,
                &mut output_buf,
                &mut dst_pos,
                &input_buf[..read],
                &mut src_pos,
                end_op,
            );
            if ERR_isError(rc) {
                return Err(ERR_getErrorName(rc).to_string());
            }
            if dst_pos > 0 {
                writer
                    .write_all(&output_buf[..dst_pos])
                    .map_err(|e| e.to_string())?;
                total_out = total_out.saturating_add(dst_pos);
            }
            if end_in_stream && rc == 0 {
                ended = true;
                break;
            }
            if dst_pos == 0 && src_pos >= read {
                output_buf.resize(output_buf.len().saturating_add(rc.max(32)), 0);
            }
        }
    }

    if !ended {
        loop {
            let mut dst_pos = 0usize;
            let rc = ZSTD_endStream(&mut cctx, &mut output_buf, &mut dst_pos);
            if ERR_isError(rc) {
                return Err(ERR_getErrorName(rc).to_string());
            }
            if dst_pos > 0 {
                writer
                    .write_all(&output_buf[..dst_pos])
                    .map_err(|e| e.to_string())?;
                total_out = total_out.saturating_add(dst_pos);
            }
            if rc == 0 {
                break;
            }
            if dst_pos == 0 {
                output_buf.resize(output_buf.len().saturating_add(rc.max(32)), 0);
            }
        }
    }

    writer.flush().map_err(|e| e.to_string())?;
    Ok((total_in, total_out))
}

fn stream_buffered_compress_zstd_file(
    input: &Path,
    out_path: Option<&Path>,
    replace: bool,
    source: Option<&fs::Metadata>,
    level: i32,
    checksum: bool,
    content_size: bool,
    nb_workers: i32,
    job_size: usize,
    overlap_log: Option<i32>,
) -> Result<(usize, usize), String> {
    let compress = |writer: &mut dyn Write| {
        stream_buffered_compress_zstd_file_to_writer(
            input,
            writer,
            level,
            checksum,
            content_size,
            nb_workers,
            job_size,
            overlap_log,
        )
    };
    if let Some(path) = out_path {
        with_output_file(path, replace, source, |writer| compress(writer))
    } else {
        compress(&mut io::stdout().lock())
    }
}

fn stream_decompress_zstd_file_to_writer<W: Write>(
    input: &Path,
    writer: &mut W,
    ignore_checksum: bool,
) -> Result<(usize, usize), String> {
    let file = File::open(input).map_err(|e| format!("{}: {e}", input.display()))?;
    let mut reader = BufReader::new(file);
    let mut dctx = ZSTD_createDCtx();
    configure_zstd_decoder(&mut dctx, ZSTD_format_e::ZSTD_f_zstd1, ignore_checksum)?;
    let mut total_in = 0usize;
    let mut total_out = 0usize;
    let mut frame_complete = false;
    let mut output = vec![0; ZSTD_DStreamOutSize()];

    loop {
        let chunk = reader
            .fill_buf()
            .map_err(|e| format!("{}: {e}", input.display()))?;
        if chunk.is_empty() && frame_complete {
            break;
        }
        let mut consumed = 0;
        let mut produced = 0;
        let rc = ZSTD_decompressStream(&mut dctx, &mut output, &mut produced, chunk, &mut consumed);
        if ERR_isError(rc) {
            return Err(ERR_getErrorName(rc).to_string());
        }
        if consumed == 0 && produced == 0 && rc != 0 && chunk.is_empty() {
            return Err(format!("{}: unexpected end of file", input.display()));
        }
        reader.consume(consumed);
        writer.write_all(&output[..produced]).map_err(|e| e.to_string())?;
        total_in = total_in.saturating_add(consumed);
        total_out = total_out.saturating_add(produced);
        frame_complete = rc == 0;
    }

    writer.flush().map_err(|e| e.to_string())?;
    Ok((total_in, total_out))
}

fn stream_decompress_zstd_file(
    input: &Path,
    out_path: Option<&Path>,
    replace: bool,
    source: Option<&fs::Metadata>,
    ignore_checksum: bool,
) -> Result<(usize, usize), String> {
    if let Some(path) = out_path {
        with_output_file(path, replace, source, |writer| {
            stream_decompress_zstd_file_to_writer(input, writer, ignore_checksum)
        })
    } else {
        stream_decompress_zstd_file_to_writer(input, &mut io::stdout().lock(), ignore_checksum)
    }
}

fn remove_source_file(input: &Path) -> Result<(), String> {
    if input == Path::new("-") {
        return Ok(());
    }
    fs::remove_file(input).map_err(|e| format!("{}: {e}", input.display()))
}

fn should_remove_source(remove_src_file: bool, out_path: Option<&Path>) -> bool {
    remove_src_file && out_path.is_some()
}

fn effective_remove_source(remove_src_file: bool, explicit_stdout: bool, test_mode: bool) -> bool {
    remove_src_file && !explicit_stdout && !test_mode
}

fn effective_decompress_pass_through(
    explicit_pass_through: bool,
    force: bool,
    pass_through_directive: Option<bool>,
    output_is_stdout: bool,
    test_mode: bool,
) -> bool {
    explicit_pass_through
        || (!test_mode && force && pass_through_directive != Some(false) && output_is_stdout)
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

fn reject_same_input_output(input: &Path, output: Option<&Path>) -> Result<(), String> {
    let Some(output) = output else {
        return Ok(());
    };
    if existing_files_are_same(input, output).map_err(|e| format!("{}: {e}", output.display()))? {
        return Err("Refusing to open an output file which will overwrite the input file".into());
    }
    Ok(())
}

fn confirm_multi_input_output(
    out_path: &Path,
    inputs: &[PathBuf],
    force: bool,
    display_level: i32,
) -> Result<(), String> {
    if display_level >= 2 {
        eprintln!(
            "zstd: WARNING: all input files will be processed and concatenated into a single output file: {} ",
            out_path.display()
        );
        eprintln!(
            "The concatenated output CANNOT regenerate original file names nor directory structure. "
        );
    }
    if force {
        return Ok(());
    }
    if display_level <= 1 {
        if display_level >= 1 {
            eprintln!("Concatenating multiple processed inputs into a single output loses file metadata. ");
            eprintln!("Aborting. ");
        }
        return Err(String::new());
    }
    require_user_confirmation(
        "Proceed? (y/n): ",
        "Aborting...",
        b"yY",
        inputs.iter().any(|input| input == Path::new("-")),
    )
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

fn decompressed_bound_for_format(src: &[u8], format: ZSTD_format_e) -> Result<usize, String> {
    let mut bound: u64 = 0;
    let mut cursor = src;
    while !cursor.is_empty() {
        let info = ZSTD_findFrameSizeInfo(cursor, format);
        if ERR_isError(info.compressedSize) || info.decompressedBound == ZSTD_CONTENTSIZE_ERROR {
            return Err(format!(
                "frame walk failed: {}",
                ERR_getErrorName(info.compressedSize)
            ));
        }
        bound = bound.saturating_add(info.decompressedBound);
        cursor = &cursor[info.compressedSize..];
    }
    usize::try_from(bound).map_err(|_| "decompressed bound exceeds addressable memory".to_string())
}

fn configure_zstd_decoder(
    dctx: &mut zstd_pure_rs::prelude::ZSTD_DCtx,
    format: ZSTD_format_e,
    ignore_checksum: bool,
) -> Result<(), String> {
    let rc = ZSTD_DCtx_setFormat(dctx, format);
    if ERR_isError(rc) {
        return Err(ERR_getErrorName(rc).to_string());
    }
    let rc = ZSTD_DCtx_setParameter(
        dctx,
        ZSTD_dParameter::ZSTD_d_windowLogMax,
        DECODE_WINDOW_LOG_MAX,
    );
    if ERR_isError(rc) {
        return Err(ERR_getErrorName(rc).to_string());
    }
    if ignore_checksum {
        let rc = ZSTD_DCtx_setParameter(
            dctx,
            ZSTD_dParameter::ZSTD_d_forceIgnoreChecksum,
            ZSTD_forceIgnoreChecksum_e::ZSTD_d_ignoreChecksum as i32,
        );
        if ERR_isError(rc) {
            return Err(ERR_getErrorName(rc).to_string());
        }
    }
    Ok(())
}

fn decompress_bytes(
    src: &[u8],
    dict: Option<&[u8]>,
    magicless: bool,
    ignore_checksum: bool,
) -> Result<Vec<u8>, String> {
    // Size the output buffer from format-aware frame metadata. When a
    // frame declares FCS the walker returns the exact size; otherwise
    // it returns nbBlocks * blockSizeMax for that frame. This matters
    // for magicless frames because the default `ZSTD_findDecompressedSize`
    // path assumes a 4-byte zstd1 magic prefix.
    let format = if magicless {
        ZSTD_format_e::ZSTD_f_zstd1_magicless
    } else {
        ZSTD_format_e::ZSTD_f_zstd1
    };
    // Validates the frame layout (and gives the frame-walk error message
    // for malformed input) without trusting the sizes it declares.
    decompressed_bound_for_format(src, format)?;

    // Stream into a growing buffer: frame headers can declare (or imply,
    // through many tiny blocks) far more output than the input produces,
    // so the output is not allocated up front from those sizes.
    let mut dctx = ZSTD_createDCtx();
    configure_zstd_decoder(&mut dctx, format, ignore_checksum)?;
    if let Some(d) = dict {
        let rc = ZSTD_DCtx_loadDictionary(&mut dctx, d);
        if ERR_isError(rc) {
            return Err(ERR_getErrorName(rc).to_string());
        }
    }
    let mut dst = Vec::new();
    let mut chunk = vec![0u8; ZSTD_DStreamOutSize()];
    let mut ip = 0usize;
    loop {
        let mut op = 0usize;
        let rc = ZSTD_decompressStream(&mut dctx, &mut chunk, &mut op, src, &mut ip);
        if ERR_isError(rc) {
            return Err(ERR_getErrorName(rc).to_string());
        }
        dst.try_reserve(op)
            .map_err(|_| "cannot allocate memory for the decompressed output".to_string())?;
        dst.extend_from_slice(&chunk[..op]);
        if ip == src.len() && op < chunk.len() {
            if rc != 0 {
                // input ended inside a frame
                return Err("Src size is incorrect".to_string());
            }
            break;
        }
    }
    Ok(dst)
}

fn is_gzip_input(src: &[u8]) -> bool {
    src.len() >= 2 && src[0] == 0x1f && src[1] == 0x8b
}

fn is_xz_input(src: &[u8]) -> bool {
    src.len() >= 2 && src[0] == 0xfd && src[1] == 0x37
}

fn is_lzma_input(src: &[u8]) -> bool {
    src.len() >= 2 && src[0] == 0x5d && src[1] == 0x00
}

fn is_lz4_input(src: &[u8]) -> bool {
    src.len() >= 4 && src[..4] == [0x04, 0x22, 0x4d, 0x18]
}

fn run_filter(command: &str, args: &[&str], src: &[u8], format: &str) -> Result<Vec<u8>, String> {
    let mut child = ProcessCommand::new(command)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{format} support is unavailable: {e}"))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| format!("{format} support is unavailable: stdin pipe not opened"))?;
    let (out, write_result) = std::thread::scope(|scope| {
        let writer = match std::thread::Builder::new().spawn_scoped(scope, move || {
            stdin
                .write_all(src)
                .map_err(|e| format!("{format} encoder/decoder input failed: {e}"))
        }) {
            Ok(writer) => writer,
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("{format} encoder/decoder input thread failed to start: {err}"));
            }
        };
        let out = child.wait_with_output();
        let write_result = writer
            .join()
            .map_err(|_| format!("{format} encoder/decoder input thread panicked"))?;
        let out = out.map_err(|e| format!("{format} encoder/decoder failed: {e}"))?;
        Ok((out, write_result))
    })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let detail = stderr.trim();
        if detail.is_empty() {
            return Err(format!("{format} encoder/decoder failed"));
        }
        return Err(format!("{format} encoder/decoder failed: {detail}"));
    }
    write_result?;
    Ok(out.stdout)
}

fn decompress_compat_format(src: &[u8], format: &str) -> Result<Vec<u8>, String> {
    match format {
        "gzip" => run_filter("gzip", &["-dc"], src, "gzip"),
        "xz" => run_filter("xz", &["-dc", "--format=xz"], src, "xz"),
        "lzma" => run_filter("xz", &["-dc", "--format=lzma"], src, "lzma"),
        "lz4" => run_filter("lz4", &["-dc"], src, "lz4"),
        _ => unreachable!(),
    }
}

fn read_gzip_cstring(src: &[u8], pos: &mut usize) -> Result<(), String> {
    while *pos < src.len() {
        let b = src[*pos];
        *pos += 1;
        if b == 0 {
            return Ok(());
        }
    }
    Err("gzip header is truncated".into())
}

fn gzip_payload_bounds(src: &[u8]) -> Result<(usize, usize), String> {
    if src.len() < 18 || !is_gzip_input(src) {
        return Err("unsupported format ".into());
    }
    if src[2] != 8 {
        return Err("gzip stream uses unsupported compression method".into());
    }
    let flags = src[3];
    if flags & 0b1110_0000 != 0 {
        return Err("gzip stream has reserved header flags set".into());
    }
    let mut pos = 10usize;
    if flags & 0x04 != 0 {
        if pos + 2 > src.len() {
            return Err("gzip header is truncated".into());
        }
        let xlen = u16::from_le_bytes([src[pos], src[pos + 1]]) as usize;
        pos += 2;
        if pos + xlen > src.len() {
            return Err("gzip header is truncated".into());
        }
        pos += xlen;
    }
    if flags & 0x08 != 0 {
        read_gzip_cstring(src, &mut pos)?;
    }
    if flags & 0x10 != 0 {
        read_gzip_cstring(src, &mut pos)?;
    }
    if flags & 0x02 != 0 {
        if pos + 2 > src.len() {
            return Err("gzip header is truncated".into());
        }
        let expected = u16::from_le_bytes([src[pos], src[pos + 1]]);
        if crc32_ieee(&src[..pos]) as u16 != expected {
            return Err("gzip header checksum mismatch".into());
        }
        pos += 2;
    }
    if pos + 8 > src.len() {
        return Err("gzip stream is truncated".into());
    }
    Ok((pos, src.len() - 8))
}

fn gzip_decompress_stored_blocks(src: &[u8]) -> Result<Vec<u8>, String> {
    let (payload_start, trailer_start) = gzip_payload_bounds(src)?;
    let payload = &src[payload_start..trailer_start];
    let mut byte_pos = 0;
    let mut dst = Vec::new();

    loop {
        // Stored blocks end on byte boundaries. Their three header bits
        // occupy the low bits of the next byte, followed by padding.
        let header = *payload
            .get(byte_pos)
            .ok_or("gzip deflate stream is truncated")?;
        let final_block = header & 1 != 0;
        if header & 0b110 != 0 {
            return Err("gzip deflate stream uses unsupported compressed blocks".into());
        }
        byte_pos += 1;
        if byte_pos + 4 > payload.len() {
            return Err("gzip stored block header is truncated".into());
        }
        let len = u16::from_le_bytes([payload[byte_pos], payload[byte_pos + 1]]);
        let nlen = u16::from_le_bytes([payload[byte_pos + 2], payload[byte_pos + 3]]);
        if len != !nlen {
            return Err("gzip stored block length check failed".into());
        }
        let data_start = byte_pos + 4;
        let data_end = data_start + usize::from(len);
        if data_end > payload.len() {
            return Err("gzip stored block is truncated".into());
        }
        dst.try_reserve(usize::from(len))
            .map_err(|_| "cannot allocate memory for the decompressed output")?;
        dst.extend_from_slice(&payload[data_start..data_end]);
        if final_block {
            if data_end != payload.len() {
                return Err("gzip stream contains data after the final block".into());
            }
            break;
        }
        byte_pos = data_end;
    }

    let expected_crc = u32::from_le_bytes([
        src[trailer_start],
        src[trailer_start + 1],
        src[trailer_start + 2],
        src[trailer_start + 3],
    ]);
    let expected_size = u32::from_le_bytes([
        src[trailer_start + 4],
        src[trailer_start + 5],
        src[trailer_start + 6],
        src[trailer_start + 7],
    ]);
    if crc32_ieee(&dst) != expected_crc {
        return Err("gzip checksum mismatch".into());
    }
    if dst.len() as u32 != expected_size {
        return Err("gzip content size mismatch".into());
    }
    Ok(dst)
}

fn decompress_or_passthrough_bytes(
    input: &Path,
    src: &[u8],
    dict: Option<&[u8]>,
    magicless: bool,
    ignore_checksum: bool,
    pass_through: bool,
) -> Result<Vec<u8>, String> {
    if !magicless {
        if src.is_empty() {
            return Err(format!("{}: unexpected end of file ", input.display()));
        }
        if src.len() < 4 {
            if pass_through {
                return Ok(src.to_vec());
            }
            return Err(format!("{}: unknown header ", input.display()));
        }
    }
    if !magicless && is_gzip_input(src) {
        return gzip_decompress_stored_blocks(src)
            .or_else(|_| decompress_compat_format(src, "gzip"));
    }
    if !magicless && is_xz_input(src) {
        return decompress_compat_format(src, "xz");
    }
    if !magicless && is_lzma_input(src) {
        return decompress_compat_format(src, "lzma");
    }
    if !magicless && is_lz4_input(src) {
        return decompress_compat_format(src, "lz4");
    }
    if !looks_like_zstd_input(src, magicless) {
        if pass_through {
            return Ok(src.to_vec());
        }
        return Err(format!("{}: unsupported format ", input.display()));
    }
    decompress_bytes(src, dict, magicless, ignore_checksum)
}

fn looks_like_zstd_input(src: &[u8], magicless: bool) -> bool {
    if magicless {
        return true;
    }
    if src.len() < 4 {
        return false;
    }
    let magic = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    magic == ZSTD_MAGICNUMBER || (magic & ZSTD_MAGIC_SKIPPABLE_MASK) == ZSTD_MAGIC_SKIPPABLE_START
}

fn grow_compressed_output(dst: &mut Vec<u8>, additional: usize) -> Result<(), String> {
    dst.try_reserve(additional)
        .map_err(|_| "cannot allocate memory for the compressed output")?;
    dst.resize(dst.len() + additional, 0);
    Ok(())
}

fn compress_bytes(
    src: &[u8],
    level: i32,
    dict: Option<&[u8]>,
    checksum: bool,
    content_size: bool,
    dict_id: bool,
    magicless: bool,
    window_log: Option<i32>,
    source_size_known: bool,
) -> Result<Vec<u8>, String> {
    let bound = ZSTD_compressBound(src.len());
    if ERR_isError(bound) {
        return Err(format!("compressBound error: {}", ERR_getErrorName(bound)));
    }
    let mut dst = Vec::new();
    grow_compressed_output(&mut dst, bound.max(32))?;
    let format = if magicless {
        ZSTD_format_e::ZSTD_f_zstd1_magicless
    } else {
        ZSTD_format_e::ZSTD_f_zstd1
    };
    let mut cctx = ZSTD_createCCtx().ok_or("cctx alloc failed")?;
    for (param, value) in [
        (ZSTD_cParameter::ZSTD_c_compressionLevel, level),
        (
            ZSTD_cParameter::ZSTD_c_contentSizeFlag,
            if content_size { 1 } else { 0 },
        ),
        (
            ZSTD_cParameter::ZSTD_c_checksumFlag,
            if checksum { 1 } else { 0 },
        ),
        (
            ZSTD_cParameter::ZSTD_c_dictIDFlag,
            if dict.is_some() && dict_id { 1 } else { 0 },
        ),
        (ZSTD_cParameter::ZSTD_c_format, format as i32),
    ] {
        let rc = ZSTD_CCtx_setParameter(&mut cctx, param, value);
        if ERR_isError(rc) {
            return Err(ERR_getErrorName(rc).to_string());
        }
    }
    if let Some(window_log) = window_log {
        let rc = ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_windowLog, window_log);
        if ERR_isError(rc) {
            return Err(ERR_getErrorName(rc).to_string());
        }
    }
    if let Some(d) = dict {
        let rc = ZSTD_CCtx_loadDictionary(&mut cctx, d);
        if ERR_isError(rc) {
            return Err(ERR_getErrorName(rc).to_string());
        }
    }
    if source_size_known {
        let n = ZSTD_compress2(&mut cctx, &mut dst, src);
        if ERR_isError(n) {
            return Err(ERR_getErrorName(n).to_string());
        }
        dst.truncate(n);
    } else {
        let mut src_pos = 0usize;
        let mut dst_pos = 0usize;
        loop {
            let rc = ZSTD_compressStream(&mut cctx, &mut dst, &mut dst_pos, src, &mut src_pos);
            if ERR_isError(rc) {
                return Err(ERR_getErrorName(rc).to_string());
            }
            if src_pos >= src.len() {
                break;
            }
            if src_pos < src.len() && dst_pos == dst.len() {
                grow_compressed_output(&mut dst, ZSTD_CStreamOutSize().max(32))?;
            }
        }
        loop {
            let rc = ZSTD_endStream(&mut cctx, &mut dst, &mut dst_pos);
            if ERR_isError(rc) {
                return Err(ERR_getErrorName(rc).to_string());
            }
            if rc == 0 {
                break;
            }
            if dst_pos == dst.len() {
                grow_compressed_output(&mut dst, rc.max(ZSTD_CStreamOutSize()).max(32))?;
            }
        }
        dst.truncate(dst_pos);
    }
    Ok(dst)
}

fn crc32_ieee(src: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in src {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn gzip_stored_blocks(src: &[u8]) -> Result<Vec<u8>, String> {
    let blocks = src.len().div_ceil(65_535).max(1);
    let mut dst = Vec::new();
    dst.try_reserve_exact(src.len().saturating_add(blocks * 5 + 18))
        .map_err(|_| "cannot allocate memory for the compressed output")?;
    dst.extend_from_slice(&[
        0x1f, 0x8b, // gzip magic
        0x08, // deflate
        0x00, // flags
        0x00, 0x00, 0x00, 0x00, // mtime
        0x00, // extra flags
        0x03, // Unix
    ]);

    if src.is_empty() {
        dst.extend_from_slice(&[0x01, 0x00, 0x00, 0xff, 0xff]);
    } else {
        let mut remaining = src;
        while !remaining.is_empty() {
            let take = remaining.len().min(65_535);
            let final_block = take == remaining.len();
            dst.push(if final_block { 0x01 } else { 0x00 });
            let len = take as u16;
            dst.extend_from_slice(&len.to_le_bytes());
            dst.extend_from_slice(&(!len).to_le_bytes());
            dst.extend_from_slice(&remaining[..take]);
            remaining = &remaining[take..];
        }
    }

    dst.extend_from_slice(&crc32_ieee(src).to_le_bytes());
    dst.extend_from_slice(&(src.len() as u32).to_le_bytes());
    Ok(dst)
}

fn compress_bytes_for_format(
    src: &[u8],
    level: i32,
    dict: Option<&[u8]>,
    checksum: bool,
    content_size: bool,
    dict_id: bool,
    magicless: bool,
    window_log: Option<i32>,
    format: &str,
    source_size_known: bool,
) -> Result<Vec<u8>, String> {
    match format {
        "zstd" => compress_bytes(
            src,
            level,
            dict,
            checksum,
            content_size,
            dict_id,
            magicless,
            window_log,
            source_size_known,
        ),
        "gzip" => {
            if dict.is_some() {
                return Err("--format=gzip does not support zstd dictionaries".into());
            }
            if magicless {
                return Err("--format=gzip does not support --magicless".into());
            }
            gzip_stored_blocks(src)
        }
        "xz" | "lzma" | "lz4" => {
            if dict.is_some() {
                return Err(format!(
                    "--format={format} does not support zstd dictionaries"
                ));
            }
            if magicless {
                return Err(format!("--format={format} does not support --magicless"));
            }
            match format {
                "xz" => run_filter(
                    "xz",
                    &["-zc", "--format=xz", &format!("-{}", level.clamp(0, 9))],
                    src,
                    "xz",
                ),
                "lzma" => run_filter(
                    "xz",
                    &["-zc", "--format=lzma", &format!("-{}", level.clamp(0, 9))],
                    src,
                    "lzma",
                ),
                "lz4" => run_filter("lz4", &["-zc", "-q"], src, "lz4"),
                _ => unreachable!(),
            }
        }
        _ => Err(format!("Unsupported format: {format}")),
    }
}

fn run() -> Result<(), String> {
    let original_args: Vec<OsString> = std::env::args_os().collect();
    if let Some((directive, display_level, directive_index)) =
        upstream_terminal_directive(&original_args)
    {
        validate_args_before_version_exit(&original_args, directive_index)?;
        if directive == TerminalDirective::Version {
            print_upstream_version(display_level);
        } else {
            print_upstream_help(directive)?;
        }
        return Ok(());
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
    let normalized_args = normalize_fast_args(normalize_level_short_args(raw_args.clone())?)?;
    let cli = match Cli::try_parse_from(normalized_args) {
        Ok(cli) => cli,
        Err(e) if matches!(e.kind(), ErrorKind::DisplayHelp | ErrorKind::DisplayVersion) => {
            e.print().map_err(|e| e.to_string())?;
            return Ok(());
        }
        Err(e) => return Err(e.to_string()),
    };
    if cli.help_advanced {
        Cli::command()
            .print_long_help()
            .map_err(|e| e.to_string())?;
        println!();
        return Ok(());
    }
    let output_format = cli.format.as_deref().unwrap_or("zstd");
    if let Some(format) = cli.format.as_deref() {
        if !matches!(format, "zstd" | "gzip" | "xz" | "lzma" | "lz4") {
            return Err(format!("Incorrect parameter: --format={format}"));
        }
    }

    let inputs = if cli.files.is_empty() {
        vec![PathBuf::from("-")]
    } else {
        cli.files.clone()
    };
    let operation = operation_directive.unwrap_or_else(|| {
        if cli.test {
            OperationDirective::Test
        } else if cli.decompress && !cli.compress {
            OperationDirective::Decompress
        } else {
            OperationDirective::Compress
        }
    });
    let decompress = matches!(
        operation,
        OperationDirective::Decompress | OperationDirective::Test
    );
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
    let effective_output_file = if explicit_stdout {
        None
    } else {
        parsed_output_file.clone()
    };
    if reject_stdout_output_file
        && parsed_output_file
            .as_deref()
            .is_some_and(path_is_stdout_mark)
    {
        return Err(
            "--output-file/-o does not accept '-' as an output file; use -c/--stdout".into(),
        );
    }
    let pass_through = pass_through_directive.unwrap_or(cli.pass_through && !cli.no_pass_through);
    let display_level = 2 + i32::from(cli.verbose) - i32::from(cli.quiet);
    let has_stdin_input = inputs.iter().any(|input| input == Path::new("-"));
    let requested_remove_src_file = remove_source_directive.unwrap_or(cli.rm && !cli.keep);
    if requested_remove_src_file && explicit_stdout && display_level >= 3 {
        eprintln!("Note: src files are not removed when output is stdout ");
    }
    let remove_src_file =
        effective_remove_source(requested_remove_src_file, explicit_stdout, test_mode);
    let mut requested_level = if cli.max {
        ZSTD_maxCLevel()
    } else if let Some(fast) = cli.fast_level {
        -(fast.min(i32::MAX as u32) as i32) // i32::MIN has no negation
    } else {
        cli.level
    };
    if let Some(adapt) = cli.adapt.as_deref().filter(|adapt| !adapt.is_empty()) {
        let (adapt_min, adapt_max) = parse_adapt_parameters(adapt)?;
        if requested_level < adapt_min {
            requested_level = adapt_min;
        }
        if requested_level > adapt_max {
            requested_level = adapt_max;
        }
    }
    let effective_level = resolve_compression_level(
        requested_level,
        cli.ultra || cli.long.is_some() || cli.max,
        display_level,
    );
    let window_log = long_window_log(cli.long.as_deref())?;
    let content_size = content_size_directive.unwrap_or(!cli.no_content_size);
    let dict_id = dict_id_directive.unwrap_or(!cli.no_dict_id);
    let nb_workers = resolve_nb_workers(&cli, decompress)?;
    let job_size = cli
        .jobsize
        .as_deref()
        .map(parse_job_size_value)
        .transpose()?
        .unwrap_or(0);
    let overlap_log = cli
        .zstd_params
        .as_deref()
        .map(parse_zstd_overlap_log)
        .transpose()?
        .flatten();

    // Load the dict once (if provided) — used by every file.
    let parsed_dict = last_path_field(&raw_args, "-D", "--__zstd_pure_internal_dict")
        .or_else(|| cli.dict.clone().or_else(|| cli.internal_dict.clone()));
    let dict_bytes: Option<Vec<u8>> = parsed_dict
        .as_ref()
        .map(|p| fs::read(p).map_err(|e| format!("dict {}: {e}", p.display())))
        .transpose()?;
    let dict_ref = dict_bytes.as_deref();

    if let Some(out_path) = effective_output_file.as_ref().filter(|_| inputs.len() > 1) {
        if test_mode {
            return Err("test mode does not support concatenated output".into());
        }
        confirm_multi_input_output(out_path, &inputs, cli.force, display_level)?;
        let remove_concatenated_sources = false;
        if remove_src_file && display_level >= 2 {
            eprintln!("Since it's a destructive operation, input files will not be removed. ");
        }
        for input in &inputs {
            reject_same_input_output(input, Some(out_path))?;
        }
        let replace = prepare_output_path(Some(out_path), cli.force, display_level, has_stdin_input)?;
        let (total_src_size, total_dst_size) = with_output_file(out_path, replace, None, |writer| {
            let mut total_src_size = 0usize;
            let mut total_dst_size = 0usize;
            for input in &inputs {
                let checksum = checksum_directive.unwrap_or(true);
                if decompress
                    && input != Path::new("-")
                    && output_format == "zstd"
                    && dict_ref.is_none()
                    && !cli.magicless
                    && file_starts_like_zstd(input).map_err(|e| format!("{}: {e}", input.display()))?
                {
                    let (src_len, dst_len) = stream_decompress_zstd_file_to_writer(
                        input,
                        writer,
                        checksum_directive == Some(false),
                    )?;
                    total_src_size = total_src_size.saturating_add(src_len);
                    total_dst_size = total_dst_size.saturating_add(dst_len);
                    continue;
                }
                if !decompress
                    && input != Path::new("-")
                    && output_format == "zstd"
                    && dict_ref.is_none()
                    && !cli.magicless
                    && window_log.is_none()
                {
                    let (src_len, dst_len) = stream_buffered_compress_zstd_file_to_writer(
                        input,
                        writer,
                        effective_level,
                        checksum,
                        content_size,
                        nb_workers,
                        job_size,
                        overlap_log,
                    )?;
                    total_src_size = total_src_size.saturating_add(src_len);
                    total_dst_size = total_dst_size.saturating_add(dst_len);
                    continue;
                }
                let src = read_input(input).map_err(|e| format!("{}: {e}", input.display()))?;
                total_src_size = total_src_size.saturating_add(src.len());
                let dst = if decompress {
                    decompress_or_passthrough_bytes(
                        input,
                        &src,
                        dict_ref,
                        cli.magicless,
                        checksum_directive == Some(false),
                        pass_through,
                    )?
                } else {
                    compress_bytes_for_format(
                        &src,
                        effective_level,
                        dict_ref,
                        checksum,
                        content_size,
                        dict_id,
                        cli.magicless,
                        window_log,
                        output_format,
                        input != Path::new("-"),
                    )?
                };
                writer
                    .write_all(&dst)
                    .map_err(|e| format!("{}: {e}", out_path.display()))?;
                total_dst_size = total_dst_size.saturating_add(dst.len());
            }
            Ok((total_src_size, total_dst_size))
        })?;
        if should_remove_source(remove_concatenated_sources, Some(out_path)) {
            for input in &inputs {
                remove_source_file(input)?;
            }
        }
        if display_level >= 2 {
            if decompress {
                eprintln!(
                    "{} files decompressed : {} bytes total",
                    inputs.len(),
                    total_dst_size
                );
            } else {
                let ratio = if total_src_size == 0 {
                    0.0
                } else {
                    (total_dst_size as f64 * 100.0) / (total_src_size as f64)
                };
                eprintln!(
                    "  {} files compressed : {:.2}% ({} B => {} B)",
                    inputs.len(),
                    ratio,
                    total_src_size,
                    total_dst_size
                );
            }
        }
        return Ok(());
    }

    for input in &inputs {
        let out_path = if test_mode {
            None
        } else {
            output_path_for_input(
                input,
                decompress,
                explicit_stdout,
                effective_output_file.as_ref(),
                output_format,
            )?
        };
        reject_same_input_output(input, out_path.as_deref())?;
        let replace = if !test_mode {
            prepare_output_path(
                out_path.as_deref(),
                cli.force,
                display_level,
                has_stdin_input,
            )?
        } else {
            false
        };
        // Upstream transfers the stat of regular source files only.
        let source_stat = if input == Path::new("-") {
            None
        } else {
            fs::metadata(input).ok().filter(|meta| meta.is_file())
        };
        let output_is_stdout = out_path.is_none();
        let effective_pass_through = effective_decompress_pass_through(
            pass_through,
            cli.force,
            pass_through_directive,
            output_is_stdout,
            test_mode,
        );
        if decompress
            && input != Path::new("-")
            && output_format == "zstd"
            && dict_ref.is_none()
            && !cli.magicless
            && file_starts_like_zstd(input).map_err(|e| format!("{}: {e}", input.display()))?
        {
            let (src_len, dst_len) = if test_mode {
                let mut sink = SinkWriter;
                stream_decompress_zstd_file_to_writer(
                    input,
                    &mut sink,
                    checksum_directive == Some(false),
                )?
            } else {
                stream_decompress_zstd_file(
                    input,
                    out_path.as_deref(),
                    replace,
                    source_stat.as_ref(),
                    checksum_directive == Some(false),
                )?
            };
            if should_remove_source(remove_src_file, out_path.as_deref()) {
                remove_source_file(input)?;
            }
            if test_mode {
                if display_level >= 2 {
                    eprintln!("{}: OK", input.display());
                }
                continue;
            }
            let effective_display_level = if output_is_stdout && display_level == 2 {
                1
            } else {
                display_level
            };
            if effective_display_level >= 2 {
                eprintln!(
                    "{}: decompressed {} -> {} bytes",
                    input.display(),
                    src_len,
                    dst_len
                );
            }
            continue;
        }
        let checksum = checksum_directive.unwrap_or(true);
        if !decompress
            && !test_mode
            && input != Path::new("-")
            && output_format == "zstd"
            && dict_ref.is_none()
            && !cli.magicless
            && window_log.is_none()
        {
            let (src_len, dst_len) = stream_buffered_compress_zstd_file(
                input,
                out_path.as_deref(),
                replace,
                source_stat.as_ref(),
                effective_level,
                checksum,
                content_size,
                nb_workers,
                job_size,
                overlap_log,
            )?;
            if should_remove_source(remove_src_file, out_path.as_deref()) {
                remove_source_file(input)?;
            }
            let effective_display_level = if output_is_stdout && display_level == 2 {
                1
            } else {
                display_level
            };
            if effective_display_level >= 2 {
                eprintln!(
                    "{}: compressed {} -> {} bytes",
                    input.display(),
                    src_len,
                    dst_len
                );
            }
            continue;
        }
        let src = read_input(input).map_err(|e| format!("{}: {e}", input.display()))?;
        let dst = if decompress {
            decompress_or_passthrough_bytes(
                input,
                &src,
                dict_ref,
                cli.magicless,
                checksum_directive == Some(false),
                effective_pass_through,
            )?
        } else {
            compress_bytes_for_format(
                &src,
                effective_level,
                dict_ref,
                checksum,
                content_size,
                dict_id,
                cli.magicless,
                window_log,
                output_format,
                input != Path::new("-"),
            )?
        };
        if test_mode {
            if display_level >= 2 {
                eprintln!("{}: OK", input.display());
            }
            continue;
        }
        if let Some(path) = out_path.as_deref() {
            with_output_file(path, replace, source_stat.as_ref(), |writer| {
                writer.write_all(&dst).map_err(|e| format!("{}: {e}", path.display()))
            })?;
        } else {
            io::stdout().write_all(&dst).map_err(|e| format!("<stdout>: {e}"))?;
        }
        if should_remove_source(remove_src_file, out_path.as_deref()) {
            remove_source_file(input)?;
        }
        let effective_display_level = if output_is_stdout && display_level == 2 {
            1
        } else {
            display_level
        };
        if effective_display_level >= 2 {
            let verb = if decompress {
                "decompressed"
            } else {
                "compressed"
            };
            let ratio = if !decompress && !src.is_empty() {
                format!(" ({:.2}%)", (dst.len() as f64 * 100.0) / (src.len() as f64))
            } else {
                String::new()
            };
            eprintln!(
                "{}: {verb} {} -> {} bytes{ratio}",
                input.display(),
                src.len(),
                dst.len()
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = std::env::args_os().collect::<Vec<_>>();
    let display_args = normalize_attached_field_args(args.clone()).unwrap_or(args);
    let display_level = raw_display_level(&display_args);
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            if display_level >= 1 && !e.is_empty() {
                eprintln!("zstd: {e}");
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
            "command cannot be separated from its argument by another command"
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
            "command cannot be separated from its argument by another command"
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
            args(&["zstd", "-T", "1", "in"])
        );
        assert_eq!(
            normalize_attached_field_args(args(&["zstd", "-T=2", "in"])).unwrap(),
            args(&["zstd", "--threads=2", "in"])
        );
        assert_eq!(
            normalize_attached_field_args(args(&["zstd", "-B1M", "in"])).unwrap(),
            args(&["zstd", "--jobsize", "1M", "in"])
        );
        assert_eq!(
            normalize_attached_field_args(args(&["zstd", "-B=2M", "in"])).unwrap(),
            args(&["zstd", "--jobsize=2M", "in"])
        );
        let cli = Cli::try_parse_from(
            normalize_level_short_args(
                normalize_attached_field_args(args(&["zstd", "-T1", "-c", "in"])).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(cli.threads, Some(1));
        assert_eq!(cli.level, 3);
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
        assert_eq!(
            parse_job_size_value("1MBx").unwrap_err(),
            "Incorrect parameter: --jobsize=1MBx"
        );
        assert_eq!(parse_zstd_overlap_log("overlapLog=7").unwrap(), Some(7));
        assert_eq!(parse_zstd_overlap_log("ovlog=6").unwrap(), Some(6));
        assert_eq!(
            parse_zstd_overlap_log("overlapLog=6,ovlog=8").unwrap(),
            Some(8)
        );
        assert_eq!(
            parse_zstd_overlap_log("windowLog=23").unwrap_err(),
            "Incorrect parameter: --zstd=windowLog=23"
        );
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
        assert_eq!(long_window_log(Some("abc")).unwrap(), Some(0));
        assert_eq!(long_window_log(Some("")).unwrap(), Some(0));
        assert_eq!(long_window_log(Some("1abc")).unwrap(), Some(1));
        assert_eq!(long_window_log(Some("1Kabc")).unwrap(), Some(1024));
        assert_eq!(long_window_log(Some("1Gabc")).unwrap(), Some(1073741824));
        assert_eq!(long_window_log(Some("27")).unwrap(), Some(27));
        assert_eq!(
            long_window_log(Some("4294967296")).unwrap_err(),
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
        assert_eq!(
            parse_adapt_parameters("min=3G").unwrap(),
            (-1073741824, ZSTD_maxCLevel())
        );
        assert!(parse_adapt_parameters("max=-3M").is_err());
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
        assert_eq!(cli.level, 22);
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

    #[test]
    fn decompress_bytes_does_not_allocate_declared_content_size() {
        // Frame header declaring a 1 TiB content size, then one 10-byte
        // raw block: the output must not be allocated from the header.
        let frame = [
            0x28, 0xb5, 0x2f, 0xfd, 0xc0, 0x50, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
            0x51, 0x00, 0x00, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
        ];
        assert!(decompress_bytes(&frame, None, false, false).is_err());
    }

    #[test]
    fn stdin_compression_does_not_emit_content_size_without_known_source_size() {
        let payload = b"stdin content-size parity payload".repeat(4);
        let from_file = compress_bytes(&payload, 3, None, false, true, true, false, None, true)
            .expect("known-size compression");
        let from_stdin = compress_bytes(&payload, 3, None, false, true, true, false, None, false)
            .expect("unknown-size compression");

        assert_eq!(ZSTD_getFrameContentSize(&from_file), payload.len() as u64);
        assert_eq!(
            ZSTD_getFrameContentSize(&from_stdin),
            ZSTD_CONTENTSIZE_UNKNOWN
        );
        assert_eq!(
            decompress_bytes(&from_stdin, None, false, false).unwrap(),
            payload
        );

        let empty_stdin = compress_bytes(&[], 3, None, false, true, true, false, None, false)
            .expect("empty unknown-size compression");
        assert_eq!(
            ZSTD_getFrameContentSize(&empty_stdin),
            ZSTD_CONTENTSIZE_UNKNOWN
        );
        assert!(decompress_bytes(&empty_stdin, None, false, false)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn output_dash_follows_resolved_output_directive() {
        assert_eq!(
            output_path_for_input(Path::new("payload"), false, true, None, "zstd").unwrap(),
            None
        );
        assert_eq!(
            output_path_for_input(
                Path::new("payload"),
                false,
                false,
                Some(&PathBuf::from("-")),
                "zstd",
            )
            .unwrap(),
            Some(PathBuf::from("-"))
        );
        assert_eq!(
            output_path_for_input(
                Path::new("payload"),
                false,
                true,
                Some(&PathBuf::from("-")),
                "zstd",
            )
            .unwrap(),
            Some(PathBuf::from("-"))
        );
    }

    #[test]
    fn gzip_stored_blocks_roundtrip_and_validate_trailer() {
        let payload = b"stored gzip payload ".repeat(5000);
        let gz = gzip_stored_blocks(&payload).unwrap();
        assert_eq!(gzip_decompress_stored_blocks(&gz).unwrap(), payload);

        let mut corrupted = gz.clone();
        let trailer_pos = corrupted.len() - 8;
        corrupted[trailer_pos] ^= 0x01;
        assert_eq!(
            gzip_decompress_stored_blocks(&corrupted).unwrap_err(),
            "gzip checksum mismatch"
        );
    }

    #[test]
    fn gzip_stored_blocks_accept_valid_header_checksum() {
        let payload = b"stored gzip payload with a header checksum";
        let mut gz = gzip_stored_blocks(payload).unwrap();
        gz[3] |= 0x02;
        let header_checksum = (crc32_ieee(&gz[..10]) as u16).to_le_bytes();
        gz.splice(10..10, header_checksum);

        assert_eq!(gzip_decompress_stored_blocks(&gz).unwrap(), payload);

        // zlib (upstream's gzip support) rejects a wrong header CRC ...
        let mut bad = gz.clone();
        bad[10] ^= 1;
        assert!(gzip_decompress_stored_blocks(&bad).is_err());
        // ... and bytes between the final block and the trailer.
        let mut trailing = gzip_stored_blocks(payload).unwrap();
        let trailer_start = trailing.len() - 8;
        trailing.splice(trailer_start..trailer_start, [0, 0]);
        assert!(gzip_decompress_stored_blocks(&trailing).is_err());
    }

    #[test]
    fn output_is_committed_only_after_the_writer_succeeds() {
        let path = env::temp_dir().join(format!("zstd-output-commit-{}.zst", std::process::id()));
        with_output_file(&path, false, None, |writer| {
            writer.write_all(b"previous output").map_err(|err| err.to_string())
        })
        .unwrap();

        let result: Result<(), String> = with_output_file(&path, true, None, |writer| {
            writer.write_all(b"partial output").map_err(|err| err.to_string())?;
            Err("processing failed".into())
        });

        assert_eq!(result.unwrap_err(), "processing failed");
        assert_eq!(fs::read(&path).unwrap(), b"previous output");
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn short_decompression_inputs_match_upstream_header_errors() {
        let input = Path::new("short.zst");
        assert_eq!(
            decompress_or_passthrough_bytes(input, b"", None, false, false, false).unwrap_err(),
            "short.zst: unexpected end of file "
        );
        assert_eq!(
            decompress_or_passthrough_bytes(input, b"abc", None, false, false, false).unwrap_err(),
            "short.zst: unknown header "
        );
        assert_eq!(
            decompress_or_passthrough_bytes(input, b"", None, false, false, true).unwrap_err(),
            "short.zst: unexpected end of file "
        );
        assert_eq!(
            decompress_or_passthrough_bytes(input, b"abc", None, false, false, true).unwrap(),
            b"abc"
        );
    }

    #[test]
    fn compat_filter_drains_stdout_while_feeding_stdin() {
        let payload = vec![b'x'; 2 * 1024 * 1024];
        let out = run_filter("cat", &[], &payload, "cat").unwrap();
        assert_eq!(out, payload);
    }

    #[test]
    fn same_existing_input_and_output_is_rejected_even_with_force() {
        let path = std::env::temp_dir().join(format!(
            "zstd_pure_same_input_output_{}",
            std::process::id()
        ));
        fs::write(&path, b"same file guard").unwrap();

        let result = reject_same_input_output(&path, Some(&path));
        let _ = fs::remove_file(&path);

        assert_eq!(
            result.unwrap_err(),
            "Refusing to open an output file which will overwrite the input file"
        );
    }

    #[test]
    fn rm_source_lifecycle_skips_stdin_and_stdout() {
        assert!(!effective_remove_source(true, true, false));
        assert!(!effective_remove_source(true, false, true));
        assert!(effective_remove_source(true, false, false));
        assert!(!effective_remove_source(false, false, false));
        assert!(!should_remove_source(true, None));
        assert!(should_remove_source(true, Some(Path::new("out.zst"))));
        assert!(!should_remove_source(false, Some(Path::new("out.zst"))));
        assert!(remove_source_file(Path::new("-")).is_ok());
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
