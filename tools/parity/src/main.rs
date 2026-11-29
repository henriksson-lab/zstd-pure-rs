//! Differential parity checks: zstd-pure-rs against the vendored upstream C
//! library, through the same public API calls on both sides.
//!
//! `cargo run --release -- parity [filter]` compares compressed bytes for
//! inputs × parameter sets × API paths, and decoder call traces
//! (return value, input pos, output pos) for every upstream frame.
//! `cargo run --release -- bench` reports Rust/C speed ratios.

mod c;
mod mtfuzz;
mod dictfuzz;
mod capiseq;
mod dapiseq;

use core::ffi::{c_int, c_void};
use std::time::Instant;
use zstd_pure_rs::prelude::*;

// ---------------------------------------------------------------- inputs

fn repo(path: &str) -> Vec<u8> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    std::fs::read(root.join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn cat_dir(dir: &str, ext: &str) -> Vec<u8> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut files: Vec<_> = std::fs::read_dir(root.join(dir))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == ext))
        .collect();
    files.sort();
    files.iter().flat_map(|p| std::fs::read(p).unwrap()).collect()
}

fn xorshift(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect()
}

pub struct Input {
    name: &'static str,
    data: Vec<u8>,
}

fn inputs() -> Vec<Input> {
    let src_c = cat_dir("zstd/lib/compress", "c");
    let mut mixed = src_c.clone();
    mixed.extend(repo("tests/fixtures/binary.bin"));
    mixed.extend(xorshift(50_000, 7));
    mixed.extend(repo("tests/fixtures/small.fastq").repeat(20));
    vec![
        Input { name: "empty", data: Vec::new() },
        Input { name: "one", data: b"x".to_vec() },
        Input { name: "lorem", data: repo("tests/fixtures/lorem.txt") },
        Input { name: "fastq", data: repo("tests/fixtures/small.fastq").repeat(4) },
        Input { name: "binary", data: repo("tests/fixtures/binary.bin") },
        Input { name: "zeros", data: vec![0u8; 300_000] },
        Input { name: "random", data: xorshift(100_000, 1) },
        Input { name: "csrc", data: src_c },
        Input { name: "mixed", data: mixed },
    ]
}

fn big_input() -> Input {
    let mut data = cat_dir("zstd/lib/compress", "c");
    data.extend(cat_dir("zstd/lib/decompress", "c"));
    data.extend(cat_dir("zstd/lib/common", "h"));
    data.extend(cat_dir("src/compress", "rs"));
    data.extend(cat_dir("src/decompress", "rs"));
    Input { name: "big", data }
}

// ---------------------------------------------------------------- configs

#[derive(Clone)]
pub struct Config {
    name: String,
    params: Vec<(c_int, c_int)>,
    big: bool,
}

const LEVEL: c_int = 100;
const WINDOWLOG: c_int = 101;
const STRATEGY: c_int = 107;
const TARGETCBLOCK: c_int = 130;
const LDM: c_int = 160;
const CSIZEFLAG: c_int = 200;
const CHECKSUM: c_int = 201;
const DICTID: c_int = 202;
const FORMAT: c_int = 10;
const NBWORKERS: c_int = 400;
const JOBSIZE: c_int = 401;
const OVERLAP: c_int = 402;
const RSYNCABLE: c_int = 500;
const FORCEMAXWINDOW: c_int = 1000;
const FORCEATTACH: c_int = 1001;
const LITMODE: c_int = 1002;
const SRCSIZEHINT: c_int = 1004;
const ROWMF: c_int = 1011;
const MAXBLOCK: c_int = 1015;
const BLOCKSPLITTER: c_int = 1017;
const DDS: c_int = 1005;
const MINMATCH: c_int = 105;
/// Not a parameter: `extreme` uses it to call `ZSTD_CCtx_setPledgedSrcSize`.
const PLEDGED: c_int = -1;

fn cfg(name: impl Into<String>, params: &[(c_int, c_int)]) -> Config {
    Config { name: name.into(), params: params.to_vec(), big: false }
}

fn configs() -> Vec<Config> {
    let mut v = Vec::new();
    for l in [-5, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 22] {
        v.push(cfg(format!("level{l}"), &[(LEVEL, l)]));
    }
    v.push(cfg("l3+flags", &[(LEVEL, 3), (CHECKSUM, 1), (CSIZEFLAG, 0), (DICTID, 0)]));
    for s in 1..=9 {
        v.push(cfg(format!("strategy{s}"), &[(LEVEL, 3), (STRATEGY, s)]));
    }
    for (l, w) in [(5, 10), (5, 17), (19, 12), (19, 18)] {
        v.push(cfg(format!("l{l}+wlog{w}"), &[(LEVEL, l), (WINDOWLOG, w)]));
    }
    v.push(cfg("l3+targetCBlock", &[(LEVEL, 3), (TARGETCBLOCK, 1340)]));
    v.push(cfg("l19+targetCBlock", &[(LEVEL, 19), (TARGETCBLOCK, 1340)]));
    for b in 1..=6 {
        v.push(cfg(format!("l3+split{b}"), &[(LEVEL, 3), (BLOCKSPLITTER, b)]));
        v.push(cfg(format!("l17+split{b}"), &[(LEVEL, 17), (BLOCKSPLITTER, b)]));
    }
    for m in [1, 2] {
        v.push(cfg(format!("l3+litmode{m}"), &[(LEVEL, 3), (LITMODE, m)]));
        v.push(cfg(format!("l-3+litmode{m}"), &[(LEVEL, -3), (LITMODE, m)]));
    }
    for r in [1, 2] {
        for l in [5, 7, 12] {
            v.push(cfg(format!("l{l}+rowmf{r}"), &[(LEVEL, l), (ROWMF, r)]));
        }
    }
    // Dedicated dictionary search only acts with a dictionary.
    for l in [5, 7, 9] {
        v.push(cfg(format!("l{l}+dds"), &[(LEVEL, l), (DDS, 1)]));
    }
    v.push(cfg("l7+dds+mm6", &[(LEVEL, 7), (DDS, 1), (MINMATCH, 6)]));
    v.push(cfg("l3+magicless", &[(LEVEL, 3), (FORMAT, 1)]));
    v.push(cfg("l3+forceMaxWindow", &[(LEVEL, 3), (FORCEMAXWINDOW, 1)]));
    v.push(cfg("l3+srcSizeHint", &[(LEVEL, 3), (SRCSIZEHINT, 1000)]));
    v.push(cfg("l3+maxBlock4K", &[(LEVEL, 3), (MAXBLOCK, 4096)]));
    v.push(cfg("l19+maxBlock4K", &[(LEVEL, 19), (MAXBLOCK, 4096)]));
    let mut big = vec![
        cfg("big:l3", &[(LEVEL, 3)]),
        cfg("big:l3+ldm", &[(LEVEL, 3), (LDM, 1)]),
        cfg("big:l19+ldm", &[(LEVEL, 19), (LDM, 1)]),
        cfg("big:l3+mt2", &[(LEVEL, 3), (NBWORKERS, 2)]),
        cfg("big:l3+mt4+job", &[(LEVEL, 3), (NBWORKERS, 4), (JOBSIZE, 1 << 20)]),
        cfg("big:l9+mt2+ovl", &[(LEVEL, 9), (NBWORKERS, 2), (OVERLAP, 5)]),
        cfg("big:l3+mt2+rsync", &[(LEVEL, 3), (NBWORKERS, 2), (RSYNCABLE, 1)]),
        cfg("big:l3+mt2+ldm", &[(LEVEL, 3), (NBWORKERS, 2), (LDM, 1)]),
    ];
    for c in &mut big {
        c.big = true;
    }
    v.extend(big);
    v
}

#[derive(Clone)]
pub enum DictMode {
    None,
    Load(Vec<u8>),
    CDict(Vec<u8>, c_int),
    Prefix(Vec<u8>),
}

impl DictMode {
    fn name(&self) -> &'static str {
        match self {
            DictMode::None => "nodict",
            DictMode::Load(_) => "loaddict",
            DictMode::CDict(..) => "cdict",
            DictMode::Prefix(_) => "prefix",
        }
    }
    fn bytes(&self) -> Option<&[u8]> {
        match self {
            DictMode::None => None,
            DictMode::Load(d) | DictMode::CDict(d, _) | DictMode::Prefix(d) => Some(d),
        }
    }
}

#[derive(Clone, Copy)]
pub enum Api {
    OneShot,
    /// compressStream2: continue with these chunk sizes, then end.
    Stream { inc: usize, outc: usize, flush: bool },
}

impl Api {
    fn name(&self) -> String {
        match self {
            Api::OneShot => "compress2".into(),
            Api::Stream { inc, outc, flush } => {
                format!("stream{inc}/{outc}{}", if *flush { "+flush" } else { "" })
            }
        }
    }
}

// ---------------------------------------------------------------- C side

/// Output capacity: the bound, plus room for a block header per flush
/// (flushing every few bytes emits more than `ZSTD_compressBound`).
fn stream_dst_size(bound: usize, len: usize, api: Api) -> usize {
    match api {
        Api::Stream { inc, flush: true, .. } => bound + 1024 + (len / inc + 1) * 8,
        _ => bound + 1024,
    }
}

fn c_compress(cfg: &Config, dict: &DictMode, api: Api, src: &[u8]) -> Result<Vec<u8>, String> {
    unsafe {
        let cctx = c::ZSTD_createCCtx();
        let check = |rc: usize, what: &str| -> Result<(), String> {
            if c::is_error(rc) {
                Err(format!("C {what}: {}", c::err_name(rc)))
            } else {
                Ok(())
            }
        };
        let mut cdict = core::ptr::null_mut();
        let result = (|| {
            for &(p, val) in &cfg.params {
                if p == PLEDGED {
                    check(c::ZSTD_CCtx_setPledgedSrcSize(cctx, val as u64), "setPledgedSrcSize")?;
                    continue;
                }
                check(c::ZSTD_CCtx_setParameter(cctx, p, val), "setParameter")?;
            }
            match dict {
                DictMode::None => {}
                DictMode::Load(d) => check(
                    c::ZSTD_CCtx_loadDictionary(cctx, d.as_ptr().cast(), d.len()),
                    "loadDictionary",
                )?,
                DictMode::Prefix(d) => {
                    check(c::ZSTD_CCtx_refPrefix(cctx, d.as_ptr().cast(), d.len()), "refPrefix")?
                }
                DictMode::CDict(d, level) => {
                    cdict = c::ZSTD_createCDict(d.as_ptr().cast(), d.len(), *level);
                    check(c::ZSTD_CCtx_refCDict(cctx, cdict), "refCDict")?
                }
            }
            let mut dst = vec![0u8; stream_dst_size(c::ZSTD_compressBound(src.len()), src.len(), api)];
            match api {
                Api::OneShot => {
                    let n = c::ZSTD_compress2(
                        cctx,
                        dst.as_mut_ptr().cast(),
                        dst.len(),
                        src.as_ptr().cast(),
                        src.len(),
                    );
                    check(n, "compress2")?;
                    dst.truncate(n);
                    Ok(dst)
                }
                Api::Stream { inc, outc, flush } => {
                    let mut out = c::ZSTD_outBuffer { dst: dst.as_mut_ptr().cast(), size: 0, pos: 0 };
                    let mut inb = c::ZSTD_inBuffer { src: src.as_ptr().cast(), size: 0, pos: 0 };
                    loop {
                        inb.size = (inb.pos + inc).min(src.len()).max(inb.size);
                        out.size = (out.pos + outc).min(dst.len());
                        let last = inb.size == src.len();
                        let op = if last { 2 } else if flush { 1 } else { 0 };
                        let r = c::ZSTD_compressStream2(cctx, &mut out, &mut inb, op);
                        check(r, "compressStream2")?;
                        if std::env::var_os("PARITY_TRACE").is_some() {
                            eprintln!("c  stream: r={r} ip={} op={} isize={} osize={} last={last}", inb.pos, out.pos, inb.size, out.size);
                        }
                        if last && r == 0 && inb.pos == src.len() {
                            break;
                        }
                    }
                    dst.truncate(out.pos);
                    Ok(dst)
                }
            }
        })();
        c::ZSTD_freeCCtx(cctx);
        if !cdict.is_null() {
            c::ZSTD_freeCDict(cdict);
        }
        result
    }
}

/// Decoder trace: one (ret, in_pos, out_pos) line per call, then the output.
fn c_decode_trace(
    frame: &[u8],
    dict: &DictMode,
    magicless: bool,
    inc: usize,
    outc: usize,
) -> (Vec<(usize, usize, usize)>, Result<Vec<u8>, String>) {
    let mut trace = Vec::new();
    unsafe {
        let dctx = c::ZSTD_createDCtx();
        if magicless {
            c::ZSTD_DCtx_setParameter(dctx, 1000, 1);
        }
        match dict {
            DictMode::None => {}
            DictMode::Load(d) | DictMode::CDict(d, _) => {
                c::ZSTD_DCtx_loadDictionary(dctx, d.as_ptr().cast(), d.len());
            }
            DictMode::Prefix(d) => {
                c::ZSTD_DCtx_refPrefix(dctx, d.as_ptr().cast(), d.len());
            }
        }
        let mut output = Vec::new();
        let mut buf = vec![0u8; outc];
        let mut inb = c::ZSTD_inBuffer { src: frame.as_ptr().cast(), size: 0, pos: 0 };
        let result = loop {
            inb.size = (inb.pos + inc).min(frame.len()).max(inb.size);
            let mut out = c::ZSTD_outBuffer { dst: buf.as_mut_ptr().cast::<c_void>(), size: outc, pos: 0 };
            let r = c::ZSTD_decompressStream(dctx, &mut out, &mut inb);
            if c::is_error(r) {
                break Err(c::err_name(r));
            }
            trace.push((r, inb.pos, out.pos));
            output.extend_from_slice(&buf[..out.pos]);
            if r == 0 && inb.pos == frame.len() {
                break Ok(output);
            }
            if trace.len() > 50_000_000 {
                break Err("runaway".into());
            }
        };
        c::ZSTD_freeDCtx(dctx);
        (trace, result)
    }
}

// ---------------------------------------------------------------- Rust side

fn rs_cparam(p: c_int) -> ZSTD_cParameter {
    use ZSTD_cParameter::*;
    const ALL: &[ZSTD_cParameter] = &[
        ZSTD_c_compressionLevel, ZSTD_c_windowLog, ZSTD_c_hashLog, ZSTD_c_chainLog,
        ZSTD_c_searchLog, ZSTD_c_minMatch, ZSTD_c_targetLength, ZSTD_c_strategy,
        ZSTD_c_targetCBlockSize, ZSTD_c_enableLongDistanceMatching, ZSTD_c_ldmHashLog,
        ZSTD_c_ldmMinMatch, ZSTD_c_ldmBucketSizeLog, ZSTD_c_ldmHashRateLog,
        ZSTD_c_contentSizeFlag, ZSTD_c_checksumFlag, ZSTD_c_dictIDFlag, ZSTD_c_format,
        ZSTD_c_nbWorkers, ZSTD_c_jobSize, ZSTD_c_overlapLog, ZSTD_c_rsyncable,
        ZSTD_c_forceMaxWindow, ZSTD_c_forceAttachDict, ZSTD_c_literalCompressionMode,
        ZSTD_c_srcSizeHint, ZSTD_c_enableDedicatedDictSearch, ZSTD_c_stableInBuffer,
        ZSTD_c_stableOutBuffer, ZSTD_c_blockDelimiters, ZSTD_c_validateSequences,
        ZSTD_c_splitAfterSequences, ZSTD_c_useRowMatchFinder, ZSTD_c_deterministicRefPrefix,
        ZSTD_c_prefetchCDictTables, ZSTD_c_enableSeqProducerFallback, ZSTD_c_maxBlockSize,
        ZSTD_c_repcodeResolution, ZSTD_c_blockSplitterLevel,
    ];
    *ALL.iter().find(|x| **x as c_int == p).unwrap_or_else(|| panic!("param {p}"))
}

fn rs_compress(cfg: &Config, dict: &DictMode, api: Api, src: &[u8]) -> Result<Vec<u8>, String> {
    let check = |rc: usize, what: &str| -> Result<(), String> {
        if ERR_isError(rc) {
            Err(format!("Rust {what}: {}", ERR_getErrorName(rc)))
        } else {
            Ok(())
        }
    };
    let mut cctx = ZSTD_createCCtx().unwrap();
    for &(p, val) in &cfg.params {
        if p == PLEDGED {
            check(ZSTD_CCtx_setPledgedSrcSize(&mut cctx, val as u64), "setPledgedSrcSize")?;
            continue;
        }
        check(ZSTD_CCtx_setParameter(&mut cctx, rs_cparam(p), val), "setParameter")?;
    }
    let cdict;
    match dict {
        DictMode::None => {}
        DictMode::Load(d) => check(ZSTD_CCtx_loadDictionary(&mut cctx, d), "loadDictionary")?,
        DictMode::Prefix(d) => check(ZSTD_CCtx_refPrefix(&mut cctx, d), "refPrefix")?,
        DictMode::CDict(d, level) => {
            cdict = ZSTD_createCDict(d, *level).ok_or("Rust createCDict")?;
            check(ZSTD_CCtx_refCDict(&mut cctx, &cdict), "refCDict")?
        }
    }
    let mut dst = vec![0u8; stream_dst_size(ZSTD_compressBound(src.len()), src.len(), api)];
    match api {
        Api::OneShot => {
            let n = ZSTD_compress2(&mut cctx, &mut dst, src);
            check(n, "compress2")?;
            dst.truncate(n);
            Ok(dst)
        }
        Api::Stream { inc, outc, flush } => {
            let (mut ip, mut isize, mut op) = (0usize, 0usize, 0usize);
            loop {
                isize = (ip + inc).min(src.len()).max(isize);
                let osize = (op + outc).min(dst.len());
                let last = isize == src.len();
                let mode = if last {
                    ZSTD_EndDirective::ZSTD_e_end
                } else if flush {
                    ZSTD_EndDirective::ZSTD_e_flush
                } else {
                    ZSTD_EndDirective::ZSTD_e_continue
                };
                let r = ZSTD_compressStream2(
                    &mut cctx,
                    &mut dst[..osize],
                    &mut op,
                    &src[..isize],
                    &mut ip,
                    mode,
                );
                check(r, "compressStream2")?;
                if std::env::var_os("PARITY_TRACE").is_some() {
                    eprintln!("rs stream: r={r} ip={ip} op={op} isize={isize} osize={osize} last={last}");
                }
                if last && r == 0 && ip == src.len() {
                    break;
                }
            }
            dst.truncate(op);
            Ok(dst)
        }
    }
}

fn rs_decode_trace(
    frame: &[u8],
    dict: &DictMode,
    magicless: bool,
    inc: usize,
    outc: usize,
) -> (Vec<(usize, usize, usize)>, Result<Vec<u8>, String>) {
    let mut trace = Vec::new();
    let mut dctx = ZSTD_createDCtx();
    if magicless {
        ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_format, 1);
    }
    match dict {
        DictMode::None => {}
        DictMode::Load(d) | DictMode::CDict(d, _) => {
            ZSTD_DCtx_loadDictionary(&mut dctx, d);
        }
        DictMode::Prefix(d) => {
            ZSTD_DCtx_refPrefix(&mut dctx, d);
        }
    }
    let mut output = Vec::new();
    let mut buf = vec![0u8; outc];
    let (mut ip, mut isize) = (0usize, 0usize);
    let result = loop {
        isize = (ip + inc).min(frame.len()).max(isize);
        let mut op = 0usize;
        let r = ZSTD_decompressStream(&mut dctx, &mut buf, &mut op, &frame[..isize], &mut ip);
        if ERR_isError(r) {
            break Err(ERR_getErrorName(r).to_string());
        }
        trace.push((r, ip, op));
        output.extend_from_slice(&buf[..op]);
        if r == 0 && ip == frame.len() {
            break Ok(output);
        }
        if trace.len() > 50_000_000 {
            break Err("runaway".into());
        }
    };
    (trace, result)
}

// ---------------------------------------------------------------- driver

fn first_diff(a: &[u8], b: &[u8]) -> String {
    let i = a.iter().zip(b).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
    format!("len C {} vs Rust {}, first diff at {i}", a.len(), b.len())
}

fn parity(filter: Option<String>) -> usize {
    let mut failures = 0usize;
    let mut checks = 0usize;
    let small = inputs();
    let big = big_input();
    let dict_src = cat_dir("zstd/lib/decompress", "c");
    let raw_dict = dict_src[..32 * 1024].to_vec();
    let apis = [
        Api::OneShot,
        Api::Stream { inc: 997, outc: 1 << 17, flush: false },
        Api::Stream { inc: 1 << 17, outc: 333, flush: false },
        Api::Stream { inc: 4096, outc: 1 << 17, flush: true },
    ];
    let dicts = [
        DictMode::None,
        DictMode::Load(raw_dict.clone()),
        DictMode::CDict(raw_dict.clone(), 3),
        DictMode::Prefix(raw_dict.clone()),
    ];
    for cfg in configs() {
        let ins: Vec<&Input> = if cfg.big { vec![&big] } else { small.iter().collect() };
        let magicless = cfg.params.contains(&(FORMAT, 1));
        for dict in &dicts {
            // Dictionaries only with a handful of configs to bound runtime.
            if !matches!(dict, DictMode::None)
                && !["level1", "level3", "level9", "level19", "l3+flags", "big:l3", "big:l3+mt2", "big:l3+mt2+ldm"]
                    .contains(&cfg.name.as_str())
                && !cfg.name.contains("+dds")
            {
                continue;
            }
            for api in apis {
                if cfg.big && matches!(api, Api::Stream { outc: 333, .. }) {
                    continue;
                }
                for input in &ins {
                    let label = format!("{} {} {} {}", cfg.name, dict.name(), api.name(), input.name);
                    if let Some(f) = &filter {
                        if !label.contains(f.as_str()) {
                            continue;
                        }
                    }
                    checks += 1;
                    let cres = c_compress(&cfg, dict, api, &input.data);
                    let rres = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        rs_compress(&cfg, dict, api, &input.data)
                    }))
                    .unwrap_or_else(|_| Err("Rust PANIC".into()));
                    let frame = match (&cres, &rres) {
                        (Ok(a), Ok(b)) if a == b => a.clone(),
                        (Ok(a), Ok(b)) => {
                            failures += 1;
                            if let Some(dir) = std::env::var_os("PARITY_DUMP") {
                                let dir = std::path::PathBuf::from(dir);
                                std::fs::write(dir.join("c.zst"), a).unwrap();
                                std::fs::write(dir.join("rs.zst"), b).unwrap();
                                if let Some(d) = dict.bytes() {
                                    std::fs::write(dir.join("dict.bin"), d).unwrap();
                                }
                            }
                            // Byte-different is a parity gap; undecodable is a correctness bug.
                            let (_, dec) = c_decode_trace(b, dict, magicless, usize::MAX / 2, 1 << 24);
                            let valid = dec.as_deref() == Ok(input.data.as_slice());
                            println!(
                                "COMPRESS MISMATCH {label}: {}{}",
                                first_diff(a, b),
                                if valid { " (Rust frame decodes correctly)" } else { " ** RUST FRAME CORRUPT **" }
                            );
                            continue;
                        }
                        (Err(a), Err(b)) => {
                            println!("both error {label}: {a} / {b}");
                            continue;
                        }
                        _ => {
                            failures += 1;
                            let short = |r: &Result<Vec<u8>, String>| match r {
                                Ok(v) => format!("Ok({} bytes)", v.len()),
                                Err(e) => format!("Err({e})"),
                            };
                            println!(
                                "COMPRESS RESULT MISMATCH {label}: C {} Rust {}",
                                short(&cres),
                                short(&rres)
                            );
                            continue;
                        }
                    };
                    // Decoder traces on the (identical) frame.
                    for (inc, outc) in [(usize::MAX / 2, 1 << 24), (1 << 17, 1 << 17), (777, 555)] {
                        if cfg.big && inc == 777 {
                            continue;
                        }
                        let (ct, cr) = c_decode_trace(&frame, dict, magicless, inc, outc);
                        let (rt, rr) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            rs_decode_trace(&frame, dict, magicless, inc, outc)
                        }))
                        .unwrap_or_else(|_| (Vec::new(), Err("Rust PANIC".into())));
                        if ct != rt || cr != rr {
                            failures += 1;
                            let i = ct.iter().zip(&rt).position(|(a, b)| a != b);
                            println!(
                                "DECODE MISMATCH {label} dec{inc}/{outc}: calls C {} Rust {}, first diff {:?}: C {:?} Rust {:?}; result C {:?} Rust {:?}",
                                ct.len(), rt.len(), i,
                                i.and_then(|i| ct.get(i)), i.and_then(|i| rt.get(i)),
                                cr.as_ref().map(|v| v.len()), rr.as_ref().map(|v| v.len()),
                            );
                        } else if cr.as_deref() != Ok(input.data.as_slice()) {
                            failures += 1;
                            println!("ROUNDTRIP FAILED {label}");
                        }
                    }
                }
            }
        }
    }
    println!("{checks} compression checks, {failures} failures");
    failures
}

// ---------------------------------------------------------------- decoder parameters

/// One decoder configuration: parameters, DDicts to reference, stable output.
struct DecCfg {
    name: &'static str,
    params: Vec<(c_int, c_int)>,
    ddicts: Vec<Vec<u8>>,
    stable_out: bool,
}

type Trace = (Vec<(usize, usize, usize)>, Result<Vec<u8>, String>);

fn c_decode_cfg(frame: &[u8], cfg: &DecCfg, inc: usize, outc: usize) -> Trace {
    let mut trace = Vec::new();
    unsafe {
        let dctx = c::ZSTD_createDCtx();
        let mut ddicts = Vec::new();
        for &(p, v) in &cfg.params {
            let rc = c::ZSTD_DCtx_setParameter(dctx, p, v);
            if c::is_error(rc) {
                c::ZSTD_freeDCtx(dctx);
                return (trace, Err(format!("setParameter: {}", c::err_name(rc))));
            }
        }
        for d in &cfg.ddicts {
            let dd = c::ZSTD_createDDict(d.as_ptr().cast(), d.len());
            c::ZSTD_DCtx_refDDict(dctx, dd);
            ddicts.push(dd);
        }
        let total = if cfg.stable_out { outc } else { outc };
        let mut buf = vec![0u8; total];
        let mut output = Vec::new();
        let mut inb = c::ZSTD_inBuffer { src: frame.as_ptr().cast(), size: 0, pos: 0 };
        let mut out = c::ZSTD_outBuffer { dst: buf.as_mut_ptr().cast::<c_void>(), size: outc, pos: 0 };
        let result = loop {
            inb.size = (inb.pos + inc).min(frame.len()).max(inb.size);
            if !cfg.stable_out {
                out.pos = 0;
            }
            let before = out.pos;
            let r = c::ZSTD_decompressStream(dctx, &mut out, &mut inb);
            if c::is_error(r) {
                break Err(c::err_name(r));
            }
            trace.push((r, inb.pos, out.pos));
            output.extend_from_slice(&buf[before..out.pos]);
            if r == 0 && inb.pos == frame.len() {
                break Ok(output);
            }
            if trace.len() > 10_000_000 {
                break Err("runaway".into());
            }
        };
        c::ZSTD_freeDCtx(dctx);
        for dd in ddicts {
            c::ZSTD_freeDDict(dd);
        }
        (trace, result)
    }
}

fn rs_dparam(p: c_int) -> ZSTD_dParameter {
    use ZSTD_dParameter::*;
    const ALL: &[ZSTD_dParameter] = &[
        ZSTD_d_windowLogMax, ZSTD_d_format, ZSTD_d_stableOutBuffer, ZSTD_d_forceIgnoreChecksum,
        ZSTD_d_refMultipleDDicts, ZSTD_d_disableHuffmanAssembly, ZSTD_d_maxBlockSize,
    ];
    *ALL.iter().find(|x| **x as c_int == p).unwrap_or_else(|| panic!("dparam {p}"))
}

fn rs_decode_cfg(frame: &[u8], cfg: &DecCfg, inc: usize, outc: usize) -> Trace {
    let mut trace = Vec::new();
    let mut dctx = ZSTD_createDCtx();
    for &(p, v) in &cfg.params {
        let rc = ZSTD_DCtx_setParameter(&mut dctx, rs_dparam(p), v);
        if ERR_isError(rc) {
            return (trace, Err(format!("setParameter: {}", ERR_getErrorName(rc))));
        }
    }
    let ddicts: Vec<_> = cfg.ddicts.iter().map(|d| ZSTD_createDDict(d).unwrap()).collect();
    for dd in &ddicts {
        ZSTD_DCtx_refDDict(&mut dctx, dd);
    }
    let mut buf = vec![0u8; outc];
    let mut output = Vec::new();
    let (mut ip, mut isize, mut op) = (0usize, 0usize, 0usize);
    let result = loop {
        isize = (ip + inc).min(frame.len()).max(isize);
        if !cfg.stable_out {
            op = 0;
        }
        let before = op;
        let r = ZSTD_decompressStream(&mut dctx, &mut buf, &mut op, &frame[..isize], &mut ip);
        if ERR_isError(r) {
            break Err(ERR_getErrorName(r).to_string());
        }
        trace.push((r, ip, op));
        output.extend_from_slice(&buf[before..op]);
        if r == 0 && ip == frame.len() {
            break Ok(output);
        }
        if trace.len() > 10_000_000 {
            break Err("runaway".into());
        }
    };
    (trace, result)
}

/// `dicttrain`: dictionary trainers on both sides, byte compare.
fn dictlegacy() -> usize {
    let mut failures = 0;
    let corpora = [
        ("lib-c", cat_dir("zstd/lib/compress", "c")),
        ("lib-h", cat_dir("zstd/lib/common", "h")),
        ("rs", cat_dir("src/compress", "rs")),
    ];
    for (name, data) in &corpora {
        for chunk in [500usize, 2000, 9000] {
            let sizes: Vec<usize> = data.chunks(chunk).map(|c| c.len()).collect();
            for (cap, sel) in [(4096usize, 0u32), (16384, 0), (65536, 9)] {
                let mut cd = vec![0u8; cap];
                let mut rd = vec![0u8; cap];
                let cn = unsafe {
                    c::ZDICT_trainFromBuffer_legacy(
                        cd.as_mut_ptr().cast(), cap, data.as_ptr().cast(), sizes.as_ptr(),
                        sizes.len() as u32,
                        c::ZDICT_legacy_params_t {
                            selectivityLevel: sel,
                            zParams: c::ZDICT_params_t { compressionLevel: 0, notificationLevel: 0, dictID: 0 },
                        },
                    )
                };
                let rn = ZDICT_trainFromBuffer_legacy(
                    &mut rd, cap, data, &sizes, sizes.len() as u32,
                    ZDICT_legacy_params_t { selectivityLevel: sel, zParams: Default::default() },
                );
                let ok = cn == rn && (c::is_error(cn) || cd[..cn] == rd[..rn]);
                if !ok {
                    failures += 1;
                }
                let first = cd.iter().zip(rd.iter()).position(|(a, b)| a != b);
                if let Some(dir) = std::env::var_os("PARITY_DUMP") {
                    let dir = std::path::PathBuf::from(dir);
                    std::fs::write(dir.join(format!("c-{name}-{chunk}-{cap}.dict")), &cd[..cn.min(cap)]).unwrap();
                    std::fs::write(dir.join(format!("rs-{name}-{chunk}-{cap}.dict")), &rd[..rn.min(cap)]).unwrap();
                }
                println!("{} {name} chunk{chunk} cap{cap} sel{sel}: C {cn} Rust {rn} first diff {first:?}",
                    if ok { "ok " } else { "DIFF" });
            }
        }
    }
    failures += dictcover();
    println!("dict trainers: {failures} failures");
    failures
}

/// COVER / fastCover trainers (fixed and optimizing) and the default
/// trainer, byte compare against upstream.
fn dictcover() -> usize {
    let mut failures = 0;
    let corpora = [
        ("lib-h", cat_dir("zstd/lib/common", "h")),
        ("lib-c", cat_dir("zstd/lib/compress", "c")),
    ];
    let zc = || c::ZDICT_params_t { compressionLevel: 0, notificationLevel: 0, dictID: 0 };
    for (name, data) in &corpora {
        for chunk in [700usize, 3000] {
            let sizes: Vec<usize> = data.chunks(chunk).map(|c| c.len()).collect();
            let nb = sizes.len() as u32;
            let cap = 16384usize;
            let mut report = |what: String, cd: &[u8], cn: usize, rd: &[u8], rn: usize| {
                let ok = cn == rn && (c::is_error(cn) || cd[..cn] == rd[..rn]);
                if !ok {
                    failures += 1;
                }
                let first = cd.iter().zip(rd.iter()).position(|(a, b)| a != b);
                println!("{} {name} chunk{chunk} {what}: C {cn} Rust {rn} first diff {first:?}",
                    if ok { "ok " } else { "DIFF" });
            };
            for (k, d) in [(200u32, 8u32), (1024, 6)] {
                let (mut cd, mut rd) = (vec![0u8; cap], vec![0u8; cap]);
                let cn = unsafe {
                    c::ZDICT_trainFromBuffer_cover(cd.as_mut_ptr().cast(), cap, data.as_ptr().cast(),
                        sizes.as_ptr(), nb, c::ZDICT_cover_params_t { k, d, steps: 0, nbThreads: 1,
                        splitPoint: 0.0, shrinkDict: 0, shrinkDictMaxRegression: 0, zParams: zc() })
                };
                let rn = ZDICT_trainFromBuffer_cover(&mut rd, cap, data, &sizes, nb,
                    ZDICT_cover_params_t { k, d, nbThreads: 1, ..Default::default() });
                report(format!("cover k{k} d{d}"), &cd, cn, &rd, rn);
            }
            for (k, d, f, accel) in [(200u32, 8u32, 20u32, 1u32), (1024, 6, 15, 3)] {
                let (mut cd, mut rd) = (vec![0u8; cap], vec![0u8; cap]);
                let cn = unsafe {
                    c::ZDICT_trainFromBuffer_fastCover(cd.as_mut_ptr().cast(), cap, data.as_ptr().cast(),
                        sizes.as_ptr(), nb, c::ZDICT_fastCover_params_t { k, d, f, steps: 0, nbThreads: 1,
                        splitPoint: 0.0, accel, shrinkDict: 0, shrinkDictMaxRegression: 0, zParams: zc() })
                };
                let rn = ZDICT_trainFromBuffer_fastCover(&mut rd, cap, data, &sizes, nb,
                    ZDICT_fastCover_params_t { k, d, f, accel, nbThreads: 1, ..Default::default() });
                report(format!("fastCover k{k} d{d} f{f} a{accel}"), &cd, cn, &rd, rn);
            }
            {
                let (mut cd, mut rd) = (vec![0u8; cap], vec![0u8; cap]);
                let mut cp = c::ZDICT_cover_params_t { k: 0, d: 0, steps: 4, nbThreads: 1,
                    splitPoint: 0.0, shrinkDict: 0, shrinkDictMaxRegression: 0, zParams: zc() };
                let cn = unsafe {
                    c::ZDICT_optimizeTrainFromBuffer_cover(cd.as_mut_ptr().cast(), cap,
                        data.as_ptr().cast(), sizes.as_ptr(), nb, &mut cp)
                };
                let mut rp = ZDICT_cover_params_t { steps: 4, nbThreads: 1, ..Default::default() };
                let rn = ZDICT_optimizeTrainFromBuffer_cover(&mut rd, cap, data, &sizes, nb, &mut rp);
                report(format!("optimize cover -> C k{} d{} / Rust k{} d{}", cp.k, cp.d, rp.k, rp.d),
                    &cd, cn, &rd, rn);
            }
            {
                let (mut cd, mut rd) = (vec![0u8; cap], vec![0u8; cap]);
                let mut cp = c::ZDICT_fastCover_params_t { k: 0, d: 0, f: 0, steps: 4, nbThreads: 1,
                    splitPoint: 0.0, accel: 0, shrinkDict: 0, shrinkDictMaxRegression: 0, zParams: zc() };
                let cn = unsafe {
                    c::ZDICT_optimizeTrainFromBuffer_fastCover(cd.as_mut_ptr().cast(), cap,
                        data.as_ptr().cast(), sizes.as_ptr(), nb, &mut cp)
                };
                let mut rp = ZDICT_fastCover_params_t { steps: 4, nbThreads: 1, ..Default::default() };
                let rn = ZDICT_optimizeTrainFromBuffer_fastCover(&mut rd, cap, data, &sizes, nb, &mut rp);
                report(format!("optimize fastCover -> C k{} d{} / Rust k{} d{}", cp.k, cp.d, rp.k, rp.d),
                    &cd, cn, &rd, rn);
            }
            {
                let (mut cd, mut rd) = (vec![0u8; cap], vec![0u8; cap]);
                let cn = unsafe {
                    c::ZDICT_trainFromBuffer(cd.as_mut_ptr().cast(), cap, data.as_ptr().cast(),
                        sizes.as_ptr(), nb)
                };
                let rn = ZDICT_trainFromBuffer(&mut rd, cap, data, &sizes, nb);
                report("default trainer".into(), &cd, cn, &rd, rn);
            }
        }
    }
    failures
}

fn c_finalize_dict(content: &[u8], samples: &[&[u8]], dict_id: u32) -> Vec<u8> {
    let joined: Vec<u8> = samples.concat();
    let sizes: Vec<usize> = samples.iter().map(|s| s.len()).collect();
    let mut dict = vec![0u8; content.len() + 4096];
    let n = unsafe {
        c::ZDICT_finalizeDictionary(
            dict.as_mut_ptr().cast(),
            dict.len(),
            content.as_ptr().cast(),
            content.len(),
            joined.as_ptr().cast(),
            sizes.as_ptr(),
            sizes.len() as u32,
            c::ZDICT_params_t { compressionLevel: 3, notificationLevel: 0, dictID: dict_id },
        )
    };
    assert!(!c::is_error(n), "ZDICT_finalizeDictionary: {}", c::err_name(n));
    dict.truncate(n);
    dict
}

fn decparams() -> usize {
    let mut failures = 0;
    let csrc = cat_dir("zstd/lib/compress", "c");
    let dsrc = cat_dir("zstd/lib/decompress", "c");
    let samples: Vec<&[u8]> = csrc.chunks(4096).take(200).collect();
    let dict_a = c_finalize_dict(&dsrc[..32 * 1024], &samples, 1001);
    let dict_b = c_finalize_dict(&csrc[..32 * 1024], &samples, 2002);
    // The Rust dictionary builder must produce the same bytes.
    {
        let joined: Vec<u8> = samples.concat();
        let sizes: Vec<usize> = samples.iter().map(|s| s.len()).collect();
        let mut rd = vec![0u8; 32 * 1024 + 4096];
        let cap = rd.len();
        let n = ZDICT_finalizeDictionary(
            &mut rd, cap, &dsrc[..32 * 1024], 32 * 1024, &joined, &sizes, sizes.len() as u32,
            ZDICT_params_t { compressionLevel: 3, notificationLevel: 0, dictID: 1001 },
        );
        rd.truncate(n);
        if rd != dict_a {
            failures += 1;
            println!("ZDICT_finalizeDictionary MISMATCH: {}", first_diff(&dict_a, &rd));
        }
    }
    let lorem = repo("tests/fixtures/lorem.txt");
    let fastq = repo("tests/fixtures/small.fastq").repeat(4);
    let l3 = cfg("l3", &[(LEVEL, 3)]);
    let fa = c_compress(&l3, &DictMode::Load(dict_a.clone()), Api::OneShot, &lorem).unwrap();
    let fb = c_compress(&l3, &DictMode::Load(dict_b.clone()), Api::OneShot, &fastq).unwrap();
    let big = c_compress(&l3, &DictMode::None, Api::OneShot, &csrc).unwrap();
    let plain = c_compress(&l3, &DictMode::None, Api::OneShot, &lorem).unwrap();
    let multi: Vec<u8> = [fa.clone(), fb.clone(), fa.clone(), plain.clone()].concat();

    let cases: Vec<(DecCfg, &[u8])> = vec![
        (DecCfg { name: "refMultipleDDicts", params: vec![(1003, 1)], ddicts: vec![dict_a.clone(), dict_b.clone()], stable_out: false }, &multi),
        (DecCfg { name: "singleDDict-wrong", params: vec![], ddicts: vec![dict_a.clone(), dict_b.clone()], stable_out: false }, &multi),
        (DecCfg { name: "stableOut", params: vec![(1001, 1)], ddicts: vec![], stable_out: true }, &big),
        (DecCfg { name: "stableOut-dict", params: vec![(1001, 1)], ddicts: vec![dict_a.clone()], stable_out: true }, &fa),
        (DecCfg { name: "maxBlock4K", params: vec![(1005, 4096)], ddicts: vec![], stable_out: false }, &big),
        (DecCfg { name: "maxBlock128K", params: vec![(1005, 1 << 17)], ddicts: vec![], stable_out: false }, &big),
        (DecCfg { name: "disableHufAsm", params: vec![(1004, 1)], ddicts: vec![], stable_out: false }, &big),
        (DecCfg { name: "maxBlock-oob", params: vec![(1005, 100)], ddicts: vec![], stable_out: false }, &big),
    ];
    for (cfg, frame) in &cases {
        let sizes: &[(usize, usize)] = if cfg.stable_out {
            &[(usize::MAX / 2, 1 << 22), (777, 1 << 22), (1, 1 << 22), (usize::MAX / 2, 1000)]
        } else {
            &[(usize::MAX / 2, 1 << 22), (1 << 17, 1 << 17), (777, 555)]
        };
        for &(inc, outc) in sizes {
            let (ct, cr) = c_decode_cfg(frame, cfg, inc, outc);
            let (rt, rr) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                rs_decode_cfg(frame, cfg, inc, outc)
            }))
            .unwrap_or_else(|_| (Vec::new(), Err("Rust PANIC".into())));
            let same = ct == rt && cr == rr;
            if !same {
                failures += 1;
                let i = ct.iter().zip(&rt).position(|(a, b)| a != b);
                println!(
                    "DECPARAM MISMATCH {} in{inc}/out{outc}: calls C {} Rust {}, first diff {:?}: C {:?} Rust {:?}; result C {:?} Rust {:?}",
                    cfg.name, ct.len(), rt.len(), i, i.and_then(|i| ct.get(i)), i.and_then(|i| rt.get(i)),
                    cr.as_ref().map(|v| v.len()), rr.as_ref().map(|v| v.len()),
                );
            } else {
                println!("ok {} in{inc}/out{outc}: {} calls, {:?}", cfg.name, ct.len(), cr.as_ref().map(|v| v.len()));
            }
        }
    }
    println!("decparams: {failures} failures");
    failures
}

// ---------------------------------------------------------------- bench

fn time<F: FnMut()>(mut f: F) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

/// `bench [--save FILE | --check FILE]`: report Rust/C time ratios; save them
/// as a baseline, or fail if any ratio is more than 15% worse than the
/// baseline (ratios are compared, so machine load mostly cancels out).
fn bench_cmd(args: &[String]) -> i32 {
    let ratios = bench();
    match (args.first().map(String::as_str), args.get(1)) {
        (Some("--save"), Some(path)) => {
            let text: String = ratios.iter().map(|(k, v)| format!("{k} {v:.3}\n")).collect();
            std::fs::write(path, text).unwrap();
            println!("saved baseline to {path}");
            0
        }
        (Some("--check"), Some(path)) => {
            let base = std::fs::read_to_string(path).unwrap();
            let mut regressions = 0;
            for line in base.lines() {
                let mut it = line.split_whitespace();
                let (Some(k), Some(v)) = (it.next(), it.next()) else { continue };
                let v: f64 = v.parse().unwrap();
                if let Some((_, now)) = ratios.iter().find(|(name, _)| name == k) {
                    let verdict = if *now > v * 1.15 { regressions += 1; "REGRESSION" } else { "ok" };
                    println!("{k}: baseline {v:.3} now {now:.3} {verdict}");
                }
            }
            if regressions > 0 { 1 } else { 0 }
        }
        _ => 0,
    }
}

fn bench() -> Vec<(String, f64)> {
    let mut ratios = Vec::new();
    let input = big_input();
    let src = &input.data;
    println!("input {} bytes; ratio = Rust time / C time (lower is better)", src.len());
    for level in [-1, 1, 3, 6, 9, 19] {
        let cfg = cfg(format!("level{level}"), &[(LEVEL, level)]);
        let frame = c_compress(&cfg, &DictMode::None, Api::OneShot, src).unwrap();
        let tc = time(|| {
            c_compress(&cfg, &DictMode::None, Api::OneShot, src).unwrap();
        });
        let tr = time(|| {
            rs_compress(&cfg, &DictMode::None, Api::OneShot, src).unwrap();
        });
        let mut out = vec![0u8; src.len()];
        let dc = time(|| unsafe {
            let d = c::ZSTD_createDCtx();
            let n = c::ZSTD_decompressDCtx(d, out.as_mut_ptr().cast(), out.len(), frame.as_ptr().cast(), frame.len());
            assert_eq!(n, src.len());
            c::ZSTD_freeDCtx(d);
        });
        let dr = time(|| {
            let mut d = ZSTD_createDCtx();
            let n = ZSTD_decompressDCtx(&mut d, &mut out, &frame);
            assert_eq!(n, src.len());
        });
        println!(
            "level {level:3}: compress C {:7.1} MB/s Rust {:7.1} MB/s ratio {:.2} | decompress C {:7.1} MB/s Rust {:7.1} MB/s ratio {:.2}",
            src.len() as f64 / tc / 1e6, src.len() as f64 / tr / 1e6, tr / tc,
            src.len() as f64 / dc / 1e6, src.len() as f64 / dr / 1e6, dr / dc,
        );
        ratios.push((format!("compress_l{level}"), tr / tc));
        ratios.push((format!("decompress_l{level}"), dr / dc));
    }
    // Block-level API with contiguous chunks of one buffer: Rust keeps a
    // copy of each chunk as window history (upstream points at the caller's
    // buffer), so this isolates the cost of that copy.
    for level in [1, 3] {
        for chunk in [4096usize, 65536] {
            let chunks: Vec<&[u8]> = src.chunks(chunk).collect();
            let mut out = vec![0u8; c_compress_bound(chunk) + 32];
            let tc = time(|| unsafe {
                let cctx = c::ZSTD_createCCtx();
                let rc = c::ZSTD_compressBegin(cctx, level);
                assert!(!c::is_error(rc));
                for (i, ch) in chunks.iter().enumerate() {
                    let f = if i + 1 == chunks.len() { c::ZSTD_compressEnd } else { c::ZSTD_compressContinue };
                    let n = f(cctx, out.as_mut_ptr() as *mut c_void, out.len(), ch.as_ptr() as *const c_void, ch.len());
                    assert!(!c::is_error(n));
                }
                c::ZSTD_freeCCtx(cctx);
            });
            let tr = time(|| {
                let mut cctx = ZSTD_createCCtx().unwrap();
                let rc = ZSTD_compressBegin(&mut cctx, level);
                assert!(!ZSTD_isError(rc));
                for (i, ch) in chunks.iter().enumerate() {
                    let n = if i + 1 == chunks.len() {
                        ZSTD_compressEnd(&mut cctx, &mut out, ch)
                    } else {
                        ZSTD_compressContinue(&mut cctx, &mut out, ch)
                    };
                    assert!(!ZSTD_isError(n));
                }
            });
            println!(
                "continue level {level} chunk {chunk:6}: C {:7.1} MB/s Rust {:7.1} MB/s ratio {:.2}",
                src.len() as f64 / tc / 1e6, src.len() as f64 / tr / 1e6, tr / tc,
            );
            ratios.push((format!("continue{chunk}_l{level}"), tr / tc));
        }
    }
    ratios
}

fn c_compress_bound(n: usize) -> usize {
    unsafe { c::ZSTD_compressBound(n) }
}

/// `seqdiff <level> <input> <dictmode: none|cdict|cdict-attach|load|prefix>`:
/// runs ZSTD_generateSequences on both sides and prints the first
/// difference (debugging aid for byte-parity gaps).
fn seqdiff(args: &[String]) {
    let level: c_int = args.first().map_or(3, |a| a.parse().unwrap());
    let input_name = args.get(1).map_or("csrc", |s| s.as_str());
    let mode = args.get(2).map_or("cdict-attach", |s| s.as_str());
    let input = inputs().into_iter().find(|i| i.name == input_name).expect("input");
    let mut src = input.data;
    if let Some(n) = args.get(3) {
        if n != "-" {
            src.truncate(n.parse().unwrap());
        }
    }
    // Extra `param=value` pairs (numeric ZSTD_cParameter ids).
    let extra: Vec<(c_int, c_int)> = args
        .iter()
        .skip(4)
        .map(|kv| {
            let (k, v) = kv.split_once('=').unwrap();
            (k.parse().unwrap(), v.parse().unwrap())
        })
        .collect();
    let dict_src = cat_dir("zstd/lib/decompress", "c");
    let raw_dict = dict_src[..32 * 1024].to_vec();
    let cap = src.len() + 1024;
    // C
    let cseqs = unsafe {
        let cctx = c::ZSTD_createCCtx();
        c::ZSTD_CCtx_setParameter(cctx, LEVEL, level);
        for &(k, v) in &extra {
            c::ZSTD_CCtx_setParameter(cctx, k, v);
        }
        let mut cd = core::ptr::null_mut();
        match mode {
            "cdict" | "cdict-attach" => {
                if mode == "cdict-attach" {
                    c::ZSTD_CCtx_setParameter(cctx, FORCEATTACH, 1);
                }
                cd = c::ZSTD_createCDict(raw_dict.as_ptr() as *const c_void, raw_dict.len(), 3);
                c::ZSTD_CCtx_refCDict(cctx, cd);
            }
            "load" => {
                c::ZSTD_CCtx_loadDictionary(cctx, raw_dict.as_ptr() as *const c_void, raw_dict.len());
            }
            "prefix" => {
                c::ZSTD_CCtx_refPrefix(cctx, raw_dict.as_ptr() as *const c_void, raw_dict.len());
            }
            _ => {}
        }
        let mut v = vec![c::ZSTD_Sequence::default(); cap];
        let n = c::ZSTD_generateSequences(cctx, v.as_mut_ptr(), cap, src.as_ptr() as *const c_void, src.len());
        assert!(!c::is_error(n), "C: {}", c::err_name(n));
        v.truncate(n);
        c::ZSTD_freeCCtx(cctx);
        if !cd.is_null() {
            c::ZSTD_freeCDict(cd);
        }
        v
    };
    // Rust
    let rseqs = {
        let mut cctx = ZSTD_createCCtx().unwrap();
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, level);
        for &(k, v) in &extra {
            ZSTD_CCtx_setParameter(&mut cctx, rs_cparam(k), v);
        }
        let cd;
        match mode {
            "cdict" | "cdict-attach" => {
                if mode == "cdict-attach" {
                    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_forceAttachDict, 1);
                }
                cd = ZSTD_createCDict(&raw_dict, 3).unwrap();
                ZSTD_CCtx_refCDict(&mut cctx, &cd);
            }
            "load" => {
                ZSTD_CCtx_loadDictionary(&mut cctx, &raw_dict);
            }
            "prefix" => {
                ZSTD_CCtx_refPrefix(&mut cctx, &raw_dict);
            }
            _ => {}
        }
        let mut v = vec![ZSTD_Sequence::default(); cap];
        let n = ZSTD_generateSequences(&mut cctx, &mut v, &src);
        assert!(!ZSTD_isError(n), "Rust: {}", ZSTD_getErrorName(n));
        v.truncate(n);
        v
    };
    println!("C {} seqs, Rust {} seqs", cseqs.len(), rseqs.len());
    let mut pos = 0usize;
    for (i, (a, b)) in cseqs.iter().zip(rseqs.iter()).enumerate() {
        if (a.offset, a.litLength, a.matchLength, a.rep) != (b.offset, b.litLength, b.matchLength, b.rep) {
            println!("first diff at seq {i}, input pos {pos}");
            for j in i.saturating_sub(3)..(i + 4).min(cseqs.len()).min(rseqs.len()) {
                let (a, b) = (cseqs[j], rseqs[j]);
                println!(
                    "  {j}: C (off {}, ll {}, ml {}, rep {})  Rust (off {}, ll {}, ml {}, rep {})",
                    a.offset, a.litLength, a.matchLength, a.rep, b.offset, b.litLength, b.matchLength, b.rep
                );
            }
            return;
        }
        pos += (a.litLength + a.matchLength) as usize;
    }
    println!("no difference in the common prefix");
}

/// `blkdiff <level> <input> <chunk> [nodict]`: block-level API
/// (compressBegin_usingDict + compressContinue per chunk + compressEnd)
/// on both sides; prints the first differing output chunk.
fn blkdiff(args: &[String]) {
    let level: c_int = args.first().map_or(3, |a| a.parse().unwrap());
    let input_name = args.get(1).map_or("csrc", |s| s.as_str());
    let chunk: usize = args.get(2).map_or(131072, |a| a.parse().unwrap());
    let nodict = args.get(3).is_some_and(|a| a == "nodict");
    let src = inputs().into_iter().find(|i| i.name == input_name).expect("input").data;
    let dict_src = cat_dir("zstd/lib/decompress", "c");
    let dict: Vec<u8> = if nodict { Vec::new() } else { dict_src[..32 * 1024].to_vec() };
    let chunks: Vec<&[u8]> = src.chunks(chunk).collect();
    let mut couts = Vec::new();
    unsafe {
        let cctx = c::ZSTD_createCCtx();
        let rc = c::ZSTD_compressBegin_usingDict(cctx, dict.as_ptr() as *const c_void, dict.len(), level);
        assert!(!c::is_error(rc));
        for (i, ch) in chunks.iter().enumerate() {
            let mut out = vec![0u8; c::ZSTD_compressBound(ch.len()) + 32];
            let f = if i + 1 == chunks.len() { c::ZSTD_compressEnd } else { c::ZSTD_compressContinue };
            let n = f(cctx, out.as_mut_ptr() as *mut c_void, out.len(), ch.as_ptr() as *const c_void, ch.len());
            assert!(!c::is_error(n), "C {}", c::err_name(n));
            out.truncate(n);
            couts.push(out);
        }
        c::ZSTD_freeCCtx(cctx);
    }
    let mut routs = Vec::new();
    {
        let mut cctx = ZSTD_createCCtx().unwrap();
        let rc = ZSTD_compressBegin_usingDict(&mut cctx, &dict, level);
        assert!(!ZSTD_isError(rc));
        for (i, ch) in chunks.iter().enumerate() {
            let mut out = vec![0u8; ZSTD_compressBound(ch.len()) + 32];
            let n = if i + 1 == chunks.len() {
                ZSTD_compressEnd(&mut cctx, &mut out, ch)
            } else {
                ZSTD_compressContinue(&mut cctx, &mut out, ch)
            };
            assert!(!ZSTD_isError(n), "Rust {}", ZSTD_getErrorName(n));
            out.truncate(n);
            routs.push(out);
        }
    }
    for (i, (a, b)) in couts.iter().zip(routs.iter()).enumerate() {
        if a != b {
            println!("chunk {i} differs: C {} bytes, Rust {} bytes", a.len(), b.len());
            let hdrs = |d: &[u8]| {
                let mut v = Vec::new();
                let mut p = 0usize;
                while p + 3 <= d.len() {
                    let h = d[p] as u32 | (d[p + 1] as u32) << 8 | (d[p + 2] as u32) << 16;
                    let (t, sz) = ((h >> 1) & 3, (h >> 3) as usize);
                    v.push((t, sz));
                    p += 3 + if t == 1 { 1 } else { sz };
                }
                v
            };
            println!("  C blocks {:?}", hdrs(a));
            println!("  R blocks {:?}", hdrs(b));
            let first = a.iter().zip(b.iter()).position(|(x, y)| x != y);
            println!("  first differing byte {:?}", first);
            return;
        }
    }
    println!("all {} chunks identical", couts.len());
}


// ---------------------------------------------------------------- extreme parameters

/// `extreme [seed] [count] [filter]`: random configurations with parameters
/// at their limits (strategy x windowLog/hashLog/chainLog/searchLog extremes,
/// minMatch, targetLength, LDM parameters, row match finder, size hints,
/// pledged sizes, dictionaries attached or copied, dedicated dictionary
/// search, workers), one-shot and streamed down to 1-byte chunks, over
/// inputs that cross the window. Compressed bytes must equal upstream's and
/// decode back. Build with ZSTD_PARITY_OCF=1 and
/// RUSTFLAGS="--cfg zstd_overflow_correct_frequently" to also exercise
/// index overflow correction on both sides.
fn cfg_has(p: &[(c_int, c_int)], param: c_int) -> bool {
    p.iter().any(|&(q, _)| q == param)
}

fn extreme(seed: u64, count: usize, filter: Option<String>) -> usize {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut rnd = move |n: u64| -> u64 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    let csrc = cat_dir("zstd/lib/compress", "c");
    let dsrc = cat_dir("zstd/lib/decompress", "c");
    let samples: Vec<&[u8]> = csrc.chunks(4096).take(200).collect();
    let full_dict = c_finalize_dict(&dsrc[..16 * 1024], &samples, 777);
    let raw_dict = dsrc[..20 * 1024].to_vec();
    let mut failures = 0usize;
    let mut both_err = 0usize;
    for iter in 0..count {
        // Input: text, binary, zeros, random or a mix; sometimes long enough to
        // cross small windows several times.
        let len = match rnd(6) {
            0 => rnd(40) as usize,
            1 => rnd(2000) as usize,
            2 => rnd(40_000) as usize,
            3 => 100_000 + rnd(200_000) as usize,
            4 => 128 * 1024 + rnd(3) as usize * 1024 - 1 + rnd(3) as usize,
            _ => 300_000 + rnd(600_000) as usize,
        };
        let start = rnd(csrc.len() as u64 / 2) as usize;
        let data: Vec<u8> = match rnd(5) {
            0 => csrc.iter().cycle().skip(start).take(len).copied().collect(),
            1 => vec![b'a'; len],
            2 => xorshift(len, iter as u64 + 1),
            3 => {
                let mut v = Vec::with_capacity(len);
                while v.len() < len {
                    let n = 1 + rnd(3000) as usize;
                    if rnd(3) == 0 {
                        v.extend(xorshift(n, v.len() as u64 + 3));
                    } else {
                        let s = rnd(csrc.len() as u64 - 4000) as usize;
                        v.extend_from_slice(&csrc[s..s + n]);
                    }
                }
                v.truncate(len);
                v
            }
            _ => {
                // Short-period repeats (offsets < 8 and around 16).
                let period = 1 + rnd(20) as usize;
                let unit = xorshift(period, 9);
                unit.iter().cycle().take(len).copied().collect()
            }
        };

        let strategy = 1 + rnd(9) as c_int;
        let pick = |r: u64, lo: c_int, hi: c_int, mid: c_int| match r {
            0 => lo,
            1 => hi,
            _ => mid,
        };
        let mut p: Vec<(c_int, c_int)> = vec![(STRATEGY, strategy)];
        let streaming = rnd(2) == 0;
        let pledged = streaming && rnd(3) == 0;
        // Without a known size, table sizes are not capped by the input.
        let big_ok = !streaming || pledged;
        let wmax = if big_ok { 31 } else { 25 };
        let tmax = if big_ok { 30 } else { 24 };
        let wlog = pick(rnd(3), 10, wmax, 10 + rnd(16) as c_int);
        p.push((WINDOWLOG, wlog));
        if rnd(4) != 0 {
            p.push((102, pick(rnd(3), 6, tmax, 6 + rnd(19) as c_int)));
        }
        if rnd(4) != 0 {
            p.push((103, pick(rnd(3), 6, tmax, 6 + rnd(19) as c_int)));
        }
        if rnd(4) != 0 {
            p.push((104, pick(rnd(3), 1, 30, 1 + rnd(10) as c_int)));
        }
        if rnd(3) != 0 {
            p.push((MINMATCH, 3 + rnd(5) as c_int));
        }
        if rnd(3) != 0 {
            p.push((106, pick(rnd(3), 0, 131072, rnd(1000) as c_int)));
        }
        if rnd(3) == 0 {
            p.push((LDM, 1));
            if rnd(2) == 0 {
                p.push((161, pick(rnd(3), 6, if big_ok { 24 } else { 22 }, 6 + rnd(16) as c_int)));
            }
            if rnd(2) == 0 {
                p.push((162, pick(rnd(3), 4, 4096, 4 + rnd(200) as c_int)));
            }
            if rnd(2) == 0 {
                p.push((163, pick(rnd(3), 1, 8, 1 + rnd(8) as c_int)));
            }
            if rnd(2) == 0 {
                p.push((164, pick(rnd(3), 0, 25, rnd(25) as c_int)));
            }
        }
        if rnd(3) == 0 {
            p.push((ROWMF, rnd(3) as c_int));
        }
        if rnd(4) == 0 {
            p.push((SRCSIZEHINT, pick(rnd(2), 1, 1 << 30, 0)));
        }
        if rnd(5) == 0 {
            p.push((FORCEMAXWINDOW, 1));
        }
        if rnd(6) == 0 {
            p.push((MAXBLOCK, pick(rnd(2), 1 << 10, 1 << 17, 0)));
        }
        if rnd(6) == 0 {
            p.push((BLOCKSPLITTER, 1 + rnd(6) as c_int));
        }
        if rnd(6) == 0 {
            p.push((TARGETCBLOCK, pick(rnd(3), 1340, 131072, 1340 + rnd(5000) as c_int)));
        }
        if rnd(6) == 0 {
            p.push((LITMODE, rnd(3) as c_int));
        }
        if rnd(5) == 0 {
            p.push((CHECKSUM, 1));
        }
        if rnd(6) == 0 {
            p.push((NBWORKERS, 1 + rnd(3) as c_int));
            if rnd(2) == 0 {
                p.push((JOBSIZE, pick(rnd(2), 512 * 1024, 1 << 20, 0)));
            }
            if rnd(2) == 0 {
                p.push((OVERLAP, rnd(10) as c_int));
            }
        }
        let dict = match rnd(6) {
            0 => DictMode::Load(raw_dict.clone()),
            1 => DictMode::Load(full_dict.clone()),
            2 => DictMode::CDict(full_dict.clone(), 1 + rnd(19) as c_int),
            3 => DictMode::Prefix(raw_dict.clone()),
            _ => DictMode::None,
        };
        if !matches!(dict, DictMode::None) {
            if rnd(2) == 0 {
                p.push((FORCEATTACH, rnd(4) as c_int));
            }
            if rnd(3) == 0 {
                p.push((DDS, 1));
            }
        }
        // Long searches (up to 2^searchLog candidates per position) over a
        // long input take hours on both sides: keep those inputs short.
        let mut data = data;
        if p.iter().any(|&(q, v)| q == 104 && v > 12) {
            data.truncate(20_000);
        }
        if pledged {
            p.push((PLEDGED, data.len() as c_int));
        }
        let api = if streaming {
            let inc = match rnd(4) {
                0 => 1,
                1 => 1 + rnd(100) as usize,
                2 => 1 + rnd(70_000) as usize,
                _ => 1 << 20,
            };
            let outc = match rnd(3) {
                0 => 1 + rnd(50) as usize,
                _ => 1 << 20,
            };
            // 1-byte chunks over large inputs take long on both sides.
            let inc = if inc < 64 && data.len() > 100_000 { 64 + inc } else { inc };
            // Upstream's multi-threaded output depends on thread timing when
            // flushing (a flush cuts the job wherever the input reached).
            let mt = cfg_has(&p, NBWORKERS);
            Api::Stream { inc, outc, flush: rnd(4) == 0 && !mt }
        } else {
            Api::OneShot
        };
        let cfg = Config { name: format!("{p:?}"), params: p, big: false };
        let label = format!(
            "extreme#{iter} seed {seed} {} {} len {} {}",
            dict.name(),
            api.name(),
            data.len(),
            cfg.name
        );
        if let Some(f) = &filter {
            if !label.contains(f.as_str()) {
                continue;
            }
        }
        if std::env::var_os("EXTREME_VERBOSE").is_some() {
            eprintln!("{label}");
        }
        let cres = c_compress(&cfg, &dict, api, &data);
        let rres = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            rs_compress(&cfg, &dict, api, &data)
        }))
        .unwrap_or_else(|_| Err("Rust PANIC".into()));
        match (&cres, &rres) {
            (Ok(a), Ok(b)) if a == b => {
                let (_, dec) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    rs_decode_trace(b, &dict, false, usize::MAX / 2, 1 << 24)
                }))
                .unwrap_or_else(|_| (Vec::new(), Err("Rust PANIC".into())));
                if dec.as_deref() != Ok(data.as_slice()) {
                    failures += 1;
                    println!("ROUNDTRIP FAILED {label}: {:?}", dec.map(|v| v.len()));
                }
            }
            (Ok(a), Ok(b)) => {
                failures += 1;
                let (_, dec) = c_decode_trace(b, &dict, false, usize::MAX / 2, 1 << 24);
                let valid = dec.as_deref() == Ok(data.as_slice());
                println!(
                    "COMPRESS MISMATCH {label}: {}{}",
                    first_diff(a, b),
                    if valid { " (Rust frame decodes correctly)" } else { " ** RUST FRAME CORRUPT **" }
                );
            }
            (Err(a), Err(_)) => {
                both_err += 1;
                if std::env::var_os("EXTREME_VERBOSE").is_some() {
                    eprintln!("both error: {a}");
                }
            }
            _ => {
                failures += 1;
                let short = |r: &Result<Vec<u8>, String>| match r {
                    Ok(v) => format!("Ok({} bytes)", v.len()),
                    Err(e) => format!("Err({e})"),
                };
                println!("COMPRESS RESULT MISMATCH {label}: C {} Rust {}", short(&cres), short(&rres));
            }
        }
        if iter % 20 == 19 {
            eprintln!("extreme: {} done, {failures} failures", iter + 1);
        }
    }
    println!("extreme seed {seed}: {count} cases ({both_err} rejected by both), {failures} failures");
    failures
}

fn main() {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("bench") => {
            let rest: Vec<String> = args.collect();
            std::process::exit(bench_cmd(&rest));
        }
        Some("capiseq") => {
            let rest: Vec<String> = args.collect();
            std::process::exit(capiseq::main(&rest));
        }
        Some("contprof") => {
            // `contprof <level> <chunk> <reps>`: Rust block-level API only,
            // for profiling the window-copy cost.
            let rest: Vec<String> = args.collect();
            let level: c_int = rest[0].parse().unwrap();
            let chunk: usize = rest[1].parse().unwrap();
            let reps: usize = rest[2].parse().unwrap();
            let input = big_input();
            let mut out = vec![0u8; ZSTD_compressBound(chunk) + 32];
            for _ in 0..reps {
                let mut cctx = ZSTD_createCCtx().unwrap();
                ZSTD_compressBegin(&mut cctx, level);
                let chunks: Vec<&[u8]> = input.data.chunks(chunk).collect();
                for (i, ch) in chunks.iter().enumerate() {
                    let n = if i + 1 == chunks.len() {
                        ZSTD_compressEnd(&mut cctx, &mut out, ch)
                    } else {
                        ZSTD_compressContinue(&mut cctx, &mut out, ch)
                    };
                    assert!(!ZSTD_isError(n));
                }
            }
        }
        Some("compprof") => {
            // `compprof <level> <reps> <rust|c>`: one-shot compression of
            // the bench input only, for profiling.
            let rest: Vec<String> = args.collect();
            let level: c_int = rest[0].parse().unwrap();
            let reps: usize = rest[1].parse().unwrap();
            let input = big_input();
            let cfg = cfg(format!("level{level}"), &[(LEVEL, level)]);
            let t = Instant::now();
            let mut best = f64::MAX;
            for _ in 0..reps {
                let t1 = Instant::now();
                if rest[2] == "c" {
                    c_compress(&cfg, &DictMode::None, Api::OneShot, &input.data).unwrap();
                } else {
                    rs_compress(&cfg, &DictMode::None, Api::OneShot, &input.data).unwrap();
                }
                best = best.min(t1.elapsed().as_secs_f64());
            }
            println!(
                "{:.1} MB/s average, {:.1} MB/s best",
                (input.data.len() * reps) as f64 / t.elapsed().as_secs_f64() / 1e6,
                input.data.len() as f64 / best / 1e6
            );
        }
        Some("decprof") => {
            // `decprof <level> <reps> <rust|c>`: decompress the bench input
            // only, for profiling.
            let rest: Vec<String> = args.collect();
            let level: c_int = rest[0].parse().unwrap();
            let reps: usize = rest[1].parse().unwrap();
            let input = big_input();
            let cfg = cfg(format!("level{level}"), &[(LEVEL, level)]);
            let frame = c_compress(&cfg, &DictMode::None, Api::OneShot, &input.data).unwrap();
            let mut out = vec![0u8; input.data.len()];
            let t = Instant::now();
            let mut best = f64::MAX;
            for _ in 0..reps {
                let t1 = Instant::now();
                if rest[2] == "c" {
                    unsafe {
                        let d = c::ZSTD_createDCtx();
                        c::ZSTD_decompressDCtx(d, out.as_mut_ptr().cast(), out.len(), frame.as_ptr().cast(), frame.len());
                        c::ZSTD_freeDCtx(d);
                    }
                } else {
                    let mut d = ZSTD_createDCtx();
                    ZSTD_decompressDCtx(&mut d, &mut out, &frame);
                }
                best = best.min(t1.elapsed().as_secs_f64());
            }
            println!(
                "{:.1} MB/s average, {:.1} MB/s best",
                (input.data.len() * reps) as f64 / t.elapsed().as_secs_f64() / 1e6,
                input.data.len() as f64 / best / 1e6
            );
        }
        Some("dapiseq") => {
            let rest: Vec<String> = args.collect();
            std::process::exit(dapiseq::main(&rest));
        }
        Some("decparams") => std::process::exit(if decparams() == 0 { 0 } else { 1 }),
        Some("mtfuzz") => {
            let rest: Vec<String> = args.collect();
            let seed = rest.first().map_or(1, |s| s.parse().unwrap());
            let count = rest.get(1).map_or(100, |s| s.parse().unwrap());
            let max = rest.get(2).map_or(6_000_000, |s| s.parse().unwrap());
            std::process::exit(if mtfuzz::mtfuzz(seed, count, max) == 0 { 0 } else { 1 });
        }
        Some("mtone") => {
            let rest: Vec<String> = args.collect();
            let seed = rest[0].parse().unwrap();
            let reps = rest.get(1).map_or(3, |s| s.parse().unwrap());
            let max = rest.get(2).map_or(6_000_000, |s| s.parse().unwrap());
            mtfuzz::mtone(seed, reps, max);
        }
        Some("dictfuzz") => {
            let rest: Vec<String> = args.collect();
            let seed = rest.first().map_or(1, |s| s.parse().unwrap());
            let count = rest.get(1).map_or(200, |s| s.parse().unwrap());
            std::process::exit(if dictfuzz::dictfuzz(seed, count) == 0 { 0 } else { 1 });
        }
        Some("mtmem") => {
            let rest: Vec<String> = args.collect();
            mtfuzz::mtmem(rest[0].parse().unwrap(), rest[1].parse().unwrap(), rest[2].parse().unwrap(), &rest[3]);
        }
        Some("dictcheck") => dictfuzz::dictcheck(),
        Some("dicttrain") => std::process::exit(if dictlegacy() == 0 { 0 } else { 1 }),
        Some("blkdiff") => {
            let rest: Vec<String> = args.collect();
            blkdiff(&rest);
        }
        Some("seqdiff") => {
            let rest: Vec<String> = args.collect();
            seqdiff(&rest);
        }
        Some("extreme") => {
            let seed = args.next().map_or(1, |s| s.parse().unwrap());
            let count = args.next().map_or(500, |s| s.parse().unwrap());
            let failures = extreme(seed, count, args.next());
            std::process::exit(if failures == 0 { 0 } else { 1 });
        }
        Some("parity") | None => {
            let failures = parity(args.next());
            std::process::exit(if failures == 0 { 0 } else { 1 });
        }
        Some(other) => panic!("unknown command {other}"),
    }
}
