//! `dapiseq`: random seeded call sequences on the stateful decoder API,
//! driven identically on one upstream `ZSTD_DCtx` pair and one Rust pair.
//!
//! Every call's return value, positions and produced bytes are compared.
//! Inputs are valid frames of many shapes (dictionaries, checksums,
//! unknown/known content size, magicless, skippable, concatenations, raw /
//! RLE / compressed blocks, large windows, LDM, both encoders), block-level
//! sequences, and mutated / truncated versions of them.
//!
//! The harness keeps every buffer upstream may reference (dictionaries,
//! DDicts, the bufferless history arena, the stable output buffer) alive and
//! unmodified for the whole sequence, and avoids the call orders whose
//! divergence is documented in `docs/PARITY_STATUS.md` (a stream resumed
//! after a bufferless call, bufferless calls after a session reset or a
//! format switch without `ZSTD_decompressBegin`). One-shot calls on a
//! context reset its streaming session first (upstream S82), so the
//! stream starts over after them on both sides.
//!
//! `dapiseq [first_seed] [count] [threads]` runs sequences in parallel;
//! `dapiseq -v <seed>` prints the call log of one sequence, `-min <seed>`
//! reduces a diverging one to the calls that matter, `-bl <frame> <cap>
//! [dict]` feeds one frame through the bufferless API on both sides.

use super::*;
use core::ffi::c_uint;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

// ---------------------------------------------------------------- FFI

#[repr(C)]
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct CFrameHeader {
    pub fcs: u64,
    pub window: u64,
    pub bsm: c_uint,
    pub ftype: c_int,
    pub hsize: c_uint,
    pub dictid: c_uint,
    pub cksum: c_uint,
    pub r1: c_uint,
    pub r2: c_uint,
}

#[repr(C)]
pub struct CustomMem {
    pub a: *mut c_void,
    pub f: *mut c_void,
    pub o: *mut c_void,
}

use c::{DCtx, DDict};

mod cx {
use super::*;
extern "C" {
    pub fn ZSTD_decompress(dst: *mut c_void, cap: usize, src: *const c_void, n: usize) -> usize;
    pub fn ZSTD_decompress_usingDict(
        d: *mut DCtx, dst: *mut c_void, cap: usize, src: *const c_void, n: usize,
        dict: *const c_void, dn: usize,
    ) -> usize;
    pub fn ZSTD_decompress_usingDDict(
        d: *mut DCtx, dst: *mut c_void, cap: usize, src: *const c_void, n: usize,
        dd: *const DDict,
    ) -> usize;
    pub fn ZSTD_DCtx_reset(d: *mut DCtx, r: c_int) -> usize;
    pub fn ZSTD_DCtx_getParameter(d: *mut DCtx, p: c_int, v: *mut c_int) -> usize;
    pub fn ZSTD_DCtx_setMaxWindowSize(d: *mut DCtx, m: usize) -> usize;
    pub fn ZSTD_DCtx_loadDictionary_advanced(
        d: *mut DCtx, dict: *const c_void, n: usize, m: c_int, t: c_int,
    ) -> usize;
    pub fn ZSTD_DCtx_loadDictionary_byReference(d: *mut DCtx, dict: *const c_void, n: usize) -> usize;
    pub fn ZSTD_DCtx_refPrefix_advanced(d: *mut DCtx, p: *const c_void, n: usize, t: c_int) -> usize;
    pub fn ZSTD_initDStream(d: *mut DCtx) -> usize;
    pub fn ZSTD_initDStream_usingDict(d: *mut DCtx, dict: *const c_void, n: usize) -> usize;
    pub fn ZSTD_initDStream_usingDDict(d: *mut DCtx, dd: *const DDict) -> usize;
    pub fn ZSTD_resetDStream(d: *mut DCtx) -> usize;
    /// csrc/parity_dctx.c: the stream is mid-load with a stale skippable-frame
    /// `inPos` after a foreign `ZSTD_decompressBegin` (misuse only); the next
    /// `ZSTD_decompressStream` would write past upstream's input buffer.
    pub fn zstd_parity_dstream_stale_skip_load(d: *const DCtx) -> c_int;
    pub fn ZSTD_decompressBegin(d: *mut DCtx) -> usize;
    pub fn ZSTD_decompressBegin_usingDict(d: *mut DCtx, dict: *const c_void, n: usize) -> usize;
    pub fn ZSTD_decompressBegin_usingDDict(d: *mut DCtx, dd: *const DDict) -> usize;
    pub fn ZSTD_decompressContinue(
        d: *mut DCtx, dst: *mut c_void, cap: usize, src: *const c_void, n: usize,
    ) -> usize;
    pub fn ZSTD_nextSrcSizeToDecompress(d: *mut DCtx) -> usize;
    pub fn ZSTD_nextInputType(d: *mut DCtx) -> c_int;
    pub fn ZSTD_decompressBlock(
        d: *mut DCtx, dst: *mut c_void, cap: usize, src: *const c_void, n: usize,
    ) -> usize;
    pub fn ZSTD_insertBlock(d: *mut DCtx, b: *const c_void, n: usize) -> usize;
    pub fn ZSTD_getFrameHeader(h: *mut CFrameHeader, src: *const c_void, n: usize) -> usize;
    pub fn ZSTD_getFrameHeader_advanced(h: *mut CFrameHeader, src: *const c_void, n: usize, f: c_int) -> usize;
    pub fn ZSTD_findFrameCompressedSize(src: *const c_void, n: usize) -> usize;
    pub fn ZSTD_decompressBound(src: *const c_void, n: usize) -> u64;
    pub fn ZSTD_getDictID_fromFrame(src: *const c_void, n: usize) -> c_uint;
    pub fn ZSTD_getDictID_fromDict(d: *const c_void, n: usize) -> c_uint;
    pub fn ZSTD_getDictID_fromDDict(dd: *const DDict) -> c_uint;
    pub fn ZSTD_getFrameContentSize(src: *const c_void, n: usize) -> u64;
    pub fn ZSTD_getDecompressedSize(src: *const c_void, n: usize) -> u64;
    pub fn ZSTD_findDecompressedSize(src: *const c_void, n: usize) -> u64;
    pub fn ZSTD_decompressionMargin(src: *const c_void, n: usize) -> usize;
    pub fn ZSTD_isFrame(src: *const c_void, n: usize) -> c_uint;
    pub fn ZSTD_isSkippableFrame(src: *const c_void, n: usize) -> c_uint;
    pub fn ZSTD_readSkippableFrame(
        dst: *mut c_void, cap: usize, variant: *mut c_uint, src: *const c_void, n: usize,
    ) -> usize;
    pub fn ZSTD_estimateDStreamSize_fromFrame(src: *const c_void, n: usize) -> usize;
    pub fn ZSTD_createDDict_advanced(
        d: *const c_void, n: usize, m: c_int, t: c_int, cm: CustomMem,
    ) -> *mut DDict;
}
}

// ---------------------------------------------------------------- rng

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 { 0 } else { (self.next() % n as u64) as usize }
    }
    fn chance(&mut self, pct: u32) -> bool {
        (self.next() % 100) < pct as u64
    }
    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.below(v.len())]
    }
}

// ---------------------------------------------------------------- corpus

#[derive(Clone)]
struct Frame {
    name: String,
    bytes: Vec<u8>,
    magicless: bool,
    dict: Option<usize>,
}

#[derive(Clone)]
enum Blk {
    Comp(Vec<u8>),
    Raw(Vec<u8>),
}

struct BlkSeq {
    name: String,
    dict: Option<usize>,
    items: Vec<Blk>,
}

struct Corpus {
    dicts: Vec<(String, Vec<u8>)>,
    frames: Vec<Frame>,
    blkseqs: Vec<BlkSeq>,
}

const D_FULL0: usize = 0;
const D_FULL1: usize = 1;
const D_RAW: usize = 2;
const D_RAWBIG: usize = 3;

fn train(samples: &[u8], chunk: usize, cap: usize) -> Vec<u8> {
    let sizes: Vec<usize> = samples.chunks(chunk).map(|c| c.len()).collect();
    let mut dst = vec![0u8; cap];
    let n = unsafe {
        c::ZDICT_trainFromBuffer(
            dst.as_mut_ptr().cast(), cap, samples.as_ptr().cast(), sizes.as_ptr(), sizes.len() as c_uint,
        )
    };
    assert!(!c::is_error(n), "train: {}", c::err_name(n));
    dst.truncate(n);
    dst
}

fn build_corpus() -> Corpus {
    let csrc_all = cat_dir("zstd/lib/compress", "c");
    let csrc = csrc_all[..600_000.min(csrc_all.len())].to_vec();
    let lorem = repo("tests/fixtures/lorem.txt");
    let fastq = repo("tests/fixtures/small.fastq").repeat(4);
    let binary = repo("tests/fixtures/binary.bin");
    let dsrc = cat_dir("zstd/lib/decompress", "c");
    let d0 = train(&dsrc, 2048, 16 * 1024);
    let d1 = train(&fastq.repeat(3), 600, 8 * 1024);
    let mut d5 = d0.clone();
    for b in &mut d5[8..60] {
        *b ^= 0x5a;
    }
    let dicts: Vec<(String, Vec<u8>)> = vec![
        ("full0".into(), d0.clone()),
        ("full1".into(), d1.clone()),
        ("raw".into(), lorem[..3000.min(lorem.len())].to_vec()),
        ("rawbig".into(), csrc_all[20_000..60_000].to_vec()),
        ("tiny".into(), b"abcde".to_vec()),
        ("badtables".into(), d5),
        ("trunc".into(), d0[..100].to_vec()),
        ("empty".into(), Vec::new()),
        ("magiconly".into(), d0[..8].to_vec()),
    ];
    let mut mixed = csrc[..100_000].to_vec();
    mixed.extend(&binary);
    mixed.extend(xorshift(30_000, 7));
    mixed.extend(vec![b'z'; 20_000]);
    mixed.extend(&fastq);
    let sources: Vec<(&str, Vec<u8>)> = vec![
        ("empty", Vec::new()),
        ("one", b"x".to_vec()),
        ("lorem", lorem.clone()),
        ("fastq", fastq.clone()),
        ("binary", binary.clone()),
        ("zeros", vec![0u8; 300_000]),
        ("random", xorshift(150_000, 3)),
        ("csrc", csrc.clone()),
        ("mixed", mixed),
        ("dsrc", dsrc[..200_000.min(dsrc.len())].to_vec()),
    ];
    // (name, params, dict, api, magicless)
    let st = |inc, outc| Api::Stream { inc, outc, flush: false };
    let stf = |inc, outc| Api::Stream { inc, outc, flush: true };
    let cfgs: Vec<(&str, Vec<(c_int, c_int)>, Option<(usize, u8)>, Api, bool)> = vec![
        ("l3", vec![(LEVEL, 3)], None, Api::OneShot, false),
        ("l1ck-stream", vec![(LEVEL, 1), (CHECKSUM, 1)], None, st(7000, 3000), false),
        ("l19ck-w18", vec![(LEVEL, 19), (CHECKSUM, 1), (WINDOWLOG, 18)], None, Api::OneShot, false),
        ("l-5-noflags", vec![(LEVEL, -5), (CSIZEFLAG, 0), (DICTID, 0)], None, Api::OneShot, false),
        ("magicless", vec![(LEVEL, 3), (FORMAT, 1), (CHECKSUM, 1)], None, Api::OneShot, false),
        ("magicless-stream", vec![(LEVEL, 5), (FORMAT, 1)], None, st(50_000, 9000), true),
        ("ldm-w24", vec![(LEVEL, 4), (LDM, 1), (WINDOWLOG, 24)], None, st(100_000, 70_000), false),
        ("w27-stream", vec![(LEVEL, 1), (WINDOWLOG, 27)], None, st(40_000, 70_000), false),
        ("tcb", vec![(LEVEL, 6), (TARGETCBLOCK, 1340)], None, Api::OneShot, false),
        ("dict0", vec![(LEVEL, 9)], Some((D_FULL0, 0)), Api::OneShot, false),
        ("dict0-stream", vec![(LEVEL, 3), (CHECKSUM, 1)], Some((D_FULL0, 0)), stf(30_000, 9000), false),
        ("dict1ck", vec![(LEVEL, 3), (CHECKSUM, 1)], Some((D_FULL1, 0)), Api::OneShot, false),
        ("prefix", vec![(LEVEL, 5)], Some((D_RAWBIG, 2)), Api::OneShot, false),
        ("rawdict", vec![(LEVEL, 1)], Some((D_RAW, 0)), Api::OneShot, false),
        ("cdict0-noid", vec![(LEVEL, 7), (DICTID, 0)], Some((D_FULL0, 1)), Api::OneShot, false),
        ("w10", vec![(LEVEL, 3), (WINDOWLOG, 10)], None, st(5000, 5000), false),
        ("maxblock4k", vec![(LEVEL, 2), (MAXBLOCK, 4096)], None, Api::OneShot, false),
        ("dict0-magicless", vec![(LEVEL, 4), (FORMAT, 1)], Some((D_FULL0, 0)), Api::OneShot, false),
        ("l12-w15", vec![(LEVEL, 12), (WINDOWLOG, 15)], None, st(100_000, 100_000), false),
    ];
    let mut frames = Vec::new();
    let mut k = 0usize;
    for (ci, (cname, params, dict, api, _)) in cfgs.iter().enumerate() {
        for (si, (sname, src)) in sources.iter().enumerate() {
            // each config on ~4 sources (plus the tiny ones)
            if !(si < 2 || (si + ci) % 3 == 0) {
                continue;
            }
            let magicless = params.contains(&(FORMAT, 1));
            let dm = match dict {
                None => DictMode::None,
                Some((d, 0)) => DictMode::Load(dicts[*d].1.clone()),
                Some((d, 1)) => DictMode::CDict(dicts[*d].1.clone(), 3),
                Some((d, _)) => DictMode::Prefix(dicts[*d].1.clone()),
            };
            let config = Config { name: cname.to_string(), params: params.clone(), big: false };
            k += 1;
            let (bytes, who) = if k % 2 == 0 {
                (c_compress(&config, &dm, *api, src).unwrap(), "c")
            } else {
                (rs_compress(&config, &dm, *api, src).unwrap(), "rs")
            };
            frames.push(Frame {
                name: format!("{cname}/{sname}/{who}"),
                bytes,
                magicless,
                dict: dict.map(|d| d.0),
            });
        }
    }
    // Skippable frames and concatenations.
    let mut skip = vec![0u8; 108];
    let n = ZSTD_writeSkippableFrame(&mut skip, &xorshift(100, 9), 5);
    skip.truncate(n);
    let mut skip0 = vec![0u8; 8];
    let n = ZSTD_writeSkippableFrame(&mut skip0, &[], 15);
    skip0.truncate(n);
    frames.push(Frame { name: "skippable".into(), bytes: skip.clone(), magicless: false, dict: None });
    let plain: Vec<Frame> = frames.iter().filter(|f| !f.magicless).cloned().collect();
    let ml: Vec<Frame> = frames.iter().filter(|f| f.magicless).cloned().collect();
    let mut rng = Rng(12345);
    for i in 0..40 {
        let a = &plain[rng.below(plain.len())];
        let b = &plain[rng.below(plain.len())];
        let mut bytes = Vec::new();
        let name;
        match i % 4 {
            0 => {
                bytes.extend(&a.bytes);
                bytes.extend(&b.bytes);
                name = format!("cat({}+{})", a.name, b.name);
            }
            1 => {
                bytes.extend(&skip);
                bytes.extend(&a.bytes);
                bytes.extend(&skip0);
                name = format!("cat(skip+{}+skip0)", a.name);
            }
            2 => {
                bytes.extend(&a.bytes);
                bytes.extend(&a.bytes);
                bytes.extend(&skip);
                name = format!("cat({}x2+skip)", a.name);
            }
            _ => {
                if ml.is_empty() {
                    continue;
                }
                let m1 = &ml[rng.below(ml.len())];
                let m2 = &ml[rng.below(ml.len())];
                bytes.extend(&m1.bytes);
                bytes.extend(&m2.bytes);
                frames.push(Frame {
                    name: format!("mlcat({}+{})", m1.name, m2.name),
                    bytes,
                    magicless: true,
                    dict: m1.dict.or(m2.dict),
                });
                continue;
            }
        }
        let dict = a.dict.or(b.dict);
        frames.push(Frame { name, bytes, magicless: false, dict });
    }
    // Block-level sequences (ZSTD_compressBlock).
    let mut blkseqs = Vec::new();
    let bsrc: Vec<(&str, Vec<u8>)> = vec![
        ("lorem", lorem.clone()),
        ("csrc", csrc[..300_000].to_vec()),
        ("random", xorshift(60_000, 4)),
        ("zeros", vec![0u8; 50_000]),
        ("fastq", fastq.clone()),
    ];
    for (bi, (sname, src)) in bsrc.iter().enumerate() {
        for (li, &level) in [1, 5, 19].iter().enumerate() {
            for dict in [None, Some(D_FULL0), Some(D_RAWBIG)] {
                if (bi + li) % 2 == 1 && dict.is_some() {
                    continue;
                }
                let mut cctx = ZSTD_createCCtx().unwrap();
                let rc = match dict {
                    None => ZSTD_compressBegin(&mut cctx, level),
                    Some(d) => ZSTD_compressBegin_usingDict(&mut cctx, &dicts[d].1, level),
                };
                assert!(!ERR_isError(rc));
                let bmax = ZSTD_getBlockSize(&cctx);
                let mut items = Vec::new();
                let mut pos = 0;
                let mut r = Rng((bi * 100 + li * 10) as u64 + dict.unwrap_or(9) as u64);
                while pos < src.len() && items.len() < 40 {
                    let lim = r.pick(&[100, 5000, 40_000, bmax]);
                    let n = (1 + r.below(lim)).min(bmax).min(src.len() - pos);
                    let chunk = &src[pos..pos + n];
                    let mut dst = vec![0u8; ZSTD_compressBound(n) + 64];
                    let c = ZSTD_compressBlock(&mut cctx, &mut dst, chunk);
                    assert!(!ERR_isError(c), "compressBlock {}", ERR_getErrorName(c));
                    if c == 0 {
                        items.push(Blk::Raw(chunk.to_vec()));
                    } else {
                        dst.truncate(c);
                        items.push(Blk::Comp(dst));
                    }
                    pos += n;
                }
                blkseqs.push(BlkSeq { name: format!("blk/{sname}/l{level}/d{dict:?}"), dict, items });
            }
        }
    }
    Corpus { dicts, frames, blkseqs }
}

const WINDOW_SHRUNK: &str = " (window shrunk)";

/// Whether the mutation `m` of frame `orig` declares a smaller window than
/// `orig` (window descriptor, or the content size of a single-segment frame).
fn window_shrunk(orig: &[u8], m: &[u8], magicless: bool) -> bool {
    let f = if magicless { ZSTD_format_e::ZSTD_f_zstd1_magicless } else { ZSTD_format_e::ZSTD_f_zstd1 };
    let (mut a, mut b) = (ZSTD_FrameHeader::default(), ZSTD_FrameHeader::default());
    ZSTD_getFrameHeader_advanced(&mut a, orig, f) == 0
        && ZSTD_getFrameHeader_advanced(&mut b, m, f) == 0
        && a.frameType == ZSTD_FrameType_e::ZSTD_frame
        && b.frameType == ZSTD_FrameType_e::ZSTD_frame
        && b.windowSize < a.windowSize
}

fn corrupt_desc(corrupt: bool, desc: &str) -> String {
    match (corrupt, desc.ends_with(WINDOW_SHRUNK)) {
        (false, _) => String::new(),
        (true, false) => "corrupt".into(),
        (true, true) => "window".into(),
    }
}

fn mutate(rng: &mut Rng, v: &[u8]) -> (Vec<u8>, String) {
    let mut m = v.to_vec();
    if m.is_empty() {
        return (vec![rng.next() as u8; 1 + rng.below(20)], "garbage".into());
    }
    let what = rng.below(7);
    let desc;
    match what {
        0 | 1 => {
            let n = 1 + rng.below(3);
            let mut ps = Vec::new();
            for _ in 0..n {
                let p = if rng.chance(30) { rng.below(m.len().min(24)) } else { rng.below(m.len()) };
                let b = rng.below(8);
                m[p] ^= 1 << b;
                ps.push((p, b));
            }
            desc = format!("flip{ps:?}");
        }
        2 => {
            let n = rng.below(m.len());
            m.truncate(n);
            desc = format!("trunc{n}");
        }
        3 => {
            let p = rng.below(m.len());
            let b = rng.next() as u8;
            m[p] = b;
            desc = format!("set[{p}]={b}");
        }
        4 => {
            let p = rng.below(m.len());
            let n = 1 + rng.below(16.min(m.len() - p));
            m.drain(p..p + n);
            desc = format!("del{p}+{n}");
        }
        5 => {
            let n = 1 + rng.below(40);
            for _ in 0..n {
                m.push(rng.next() as u8);
            }
            desc = format!("append{n}");
        }
        _ => {
            // overwrite a run with a byte pattern (exercise block headers)
            let p = rng.below(m.len());
            let n = 1 + rng.below(8.min(m.len() - p));
            let b = rng.pick(&[0u8, 0xff, 0x01, 0x80]);
            for x in &mut m[p..p + n] {
                *x = b;
            }
            desc = format!("fill{p}+{n}={b}");
        }
    }
    (m, desc)
}

// ---------------------------------------------------------------- observations

#[derive(Clone, PartialEq, Debug)]
enum Obs {
    Ret(usize),
    Val(u64),
    Out(Vec<u8>),
    ErrOut(Vec<u8>),
    Panic(String),
}

fn fmt_obs(o: &Obs) -> String {
    match o {
        Obs::Ret(r) if ERR_isError(*r) => format!("Err({})", ERR_getErrorName(*r)),
        Obs::Ret(r) => format!("Ret({r})"),
        Obs::Val(v) => format!("Val({v})"),
        Obs::Out(b) => format!("Out(len {})", b.len()),
        Obs::ErrOut(b) => format!("ErrOut(len {})", b.len()),
        Obs::Panic(s) => format!("PANIC({s})"),
    }
}

fn first_diff_at(a: &[u8], b: &[u8]) -> String {
    match a.iter().zip(b).position(|(x, y)| x != y) {
        Some(i) => {
            let e = |v: &[u8]| String::from_utf8_lossy(&v[i..(i + 24).min(v.len())]).escape_debug().to_string();
            format!("first diff at {i} (C {:#x} Rust {:#x}; C \"{}\" Rust \"{}\")", a[i], b[i], e(a), e(b))
        }
        None => format!("lengths C {} Rust {}", a.len(), b.len()),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, PartialOrd, Ord)]
enum Sev {
    Panic,
    Status,
    Value,
    Output,
    ErrCode,
    ErrState,
    /// Documented: offsets beyond a window shrunk by the corruption.
    Window,
    /// Misuse mode only: upstream would corrupt its heap on this call (see
    /// `Pair::c_ub`); the C call is skipped and the sequence ends.
    UpstreamUb,
}

fn classify(c: &[Obs], r: &[Obs]) -> Option<(Sev, String)> {
    if c == r {
        return None;
    }
    let all_err = c.iter().zip(r).all(|(a, b)| match (a, b) {
        (Obs::Ret(x), Obs::Ret(y)) => !(ERR_isError(*x) ^ ERR_isError(*y)),
        _ => true,
    });
    let mut worst: Option<(Sev, String)> = None;
    let mut bump = |s: Sev, msg: String| {
        if worst.as_ref().map_or(true, |w| s < w.0) {
            worst = Some((s, msg));
        }
    };
    if c.len() != r.len() {
        bump(Sev::Value, format!("obs count C {} Rust {}", c.len(), r.len()));
    }
    let any_err = c.iter().any(|o| matches!(o, Obs::Ret(x) if ERR_isError(*x)));
    for (i, (a, b)) in c.iter().zip(r).enumerate() {
        if a == b {
            continue;
        }
        let msg = format!("obs#{i}: C {} Rust {}", fmt_obs(a), fmt_obs(b));
        match (a, b) {
            (_, Obs::Panic(_)) => bump(Sev::Panic, msg),
            (Obs::Ret(x), Obs::Ret(y)) => {
                let (ex, ey) = (ERR_isError(*x), ERR_isError(*y));
                if ex != ey {
                    bump(Sev::Status, msg)
                } else if ex {
                    bump(Sev::ErrCode, msg)
                } else {
                    bump(Sev::Value, msg)
                }
            }
            (Obs::Out(x), Obs::Out(y)) => {
                let s = if any_err && all_err { Sev::ErrState } else { Sev::Output };
                bump(s, format!("obs#{i}: output {}", first_diff_at(x, y)))
            }
            (Obs::ErrOut(x), Obs::ErrOut(y)) => {
                bump(Sev::ErrState, format!("obs#{i}: bytes written before error {}", first_diff_at(x, y)))
            }
            _ => {
                let s = if any_err && all_err { Sev::ErrState } else { Sev::Value };
                bump(s, msg)
            }
        }
    }
    worst
}

// ---------------------------------------------------------------- the two sides

const SBUF: usize = 4 << 20;
const ARENA: usize = 24 << 20;

struct CSide {
    d: [*mut DCtx; 2],
    dd: Vec<*mut DDict>,
    sbuf: [Vec<u8>; 2],
    arena: Vec<u8>,
}

struct RSide {
    d: [Box<ZSTD_DCtx>; 2],
    dd: Vec<Option<Box<ZSTD_DDict>>>,
    sbuf: [Vec<u8>; 2],
    arena: Vec<u8>,
}

impl Drop for CSide {
    fn drop(&mut self) {
        unsafe {
            for d in self.d {
                c::ZSTD_freeDCtx(d);
            }
            for &dd in &self.dd {
                if !dd.is_null() {
                    c::ZSTD_freeDDict(dd);
                }
            }
        }
    }
}

fn rs_dct(t: c_int) -> ZSTD_dictContentType_e {
    match t {
        0 => ZSTD_dictContentType_e::ZSTD_dct_auto,
        1 => ZSTD_dictContentType_e::ZSTD_dct_rawContent,
        _ => ZSTD_dictContentType_e::ZSTD_dct_fullDict,
    }
}
fn rs_dlm(m: c_int) -> ZSTD_dictLoadMethod_e {
    if m == 0 { ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy } else { ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef }
}
fn rs_reset(r: c_int) -> ZSTD_DResetDirective {
    match r {
        1 => ZSTD_DResetDirective::ZSTD_reset_session_only,
        2 => ZSTD_DResetDirective::ZSTD_reset_parameters,
        _ => ZSTD_DResetDirective::ZSTD_reset_session_and_parameters,
    }
}

fn rs_hdr(h: &ZSTD_FrameHeader) -> CFrameHeader {
    CFrameHeader {
        fcs: h.frameContentSize,
        window: h.windowSize,
        bsm: h.blockSizeMax,
        ftype: h.frameType as c_int,
        hsize: h.headerSize,
        dictid: h.dictID,
        cksum: h.checksumFlag,
        r1: h._reserved1,
        r2: h._reserved2,
    }
}

fn hdr_obs(o: &mut Vec<Obs>, rc: usize, h: &CFrameHeader) {
    o.push(Obs::Ret(rc));
    if rc == 0 {
        o.extend([
            Obs::Val(h.fcs), Obs::Val(h.window), Obs::Val(h.bsm as u64), Obs::Val(h.ftype as u64),
            Obs::Val(h.hsize as u64), Obs::Val(h.dictid as u64), Obs::Val(h.cksum as u64),
        ]);
    }
}

/// One fully specified call; both sides execute exactly this.
#[derive(Clone, Debug)]
enum Op {
    SetParam { i: usize, p: c_int, v: c_int },
    GetParam { i: usize, p: c_int },
    SetMaxWindow { i: usize, v: usize },
    Load { i: usize, d: usize, how: u8, m: c_int, t: c_int },
    RefPrefix { i: usize, d: usize, t: c_int },
    CreateDDict { d: usize, m: c_int, t: c_int },
    RefDDict { i: usize, k: usize },
    Reset { i: usize, r: c_int },
    Init { i: usize, kind: u8, arg: usize },
    Stream { i: usize, in_size: usize, in_pos: usize, out_size: usize, out_pos: usize },
    OneShot { i: usize, kind: u8, arg: usize, cap: usize },
    Begin { i: usize, kind: u8, arg: usize },
    NextQ { i: usize },
    Continue { i: usize, from: usize, n: usize, at: usize, cap: usize },
    Block { i: usize, at: usize, cap: usize },
    Insert { i: usize, at: usize, n: usize },
    Query { cap: usize },
    DictIds,
}

/// One recorded step of a sequence, for replay / minimization.
#[derive(Clone)]
enum Step {
    Op(Op, bool),
    Oin(Vec<u8>),
    Sin(usize, Vec<u8>),
    Bin(usize, Vec<u8>),
}

impl Step {
    fn as_op(self) -> Op {
        match self {
            Step::Op(op, _) => op,
            _ => panic!("not an op"),
        }
    }
}

struct Pair<'a> {
    corpus: &'a Corpus,
    c: CSide,
    r: RSide,
    /// Stream input (per context) and bufferless input / blocks.
    sin: [Vec<u8>; 2],
    bin: [Vec<u8>; 2],
    /// Input of the current one-shot / query / block op.
    oin: Vec<u8>,
}

impl<'a> Pair<'a> {
    fn new(corpus: &'a Corpus) -> Self {
        unsafe {
            Pair {
                corpus,
                c: CSide {
                    d: [c::ZSTD_createDCtx(), c::ZSTD_createDCtx()],
                    dd: Vec::new(),
                    sbuf: [vec![0; SBUF], vec![0; SBUF]],
                    arena: vec![0; ARENA],
                },
                r: RSide {
                    d: [ZSTD_createDCtx(), ZSTD_createDCtx()],
                    dd: Vec::new(),
                    sbuf: [vec![0; SBUF], vec![0; SBUF]],
                    arena: vec![0; ARENA],
                },
                sin: [Vec::new(), Vec::new()],
                bin: [Vec::new(), Vec::new()],
                oin: Vec::new(),
            }
        }
    }

    /// Whether `op` can run with the current inputs and DDicts (replay of a
    /// reduced sequence may have dropped what it refers to).
    fn valid(&self, op: &Op) -> bool {
        let dd = |k: usize| k < self.c.dd.len() && !self.c.dd[k].is_null() && self.r.dd[k].is_some();
        match *op {
            Op::RefDDict { k, .. } => dd(k),
            Op::Init { kind: 2, arg, .. } | Op::OneShot { kind: 3, arg, .. } | Op::Begin { kind: 2, arg, .. } => dd(arg),
            Op::Stream { i, in_size, in_pos, out_size, out_pos } => {
                in_pos <= in_size && in_size <= self.sin[i].len() && out_size <= SBUF && out_pos <= SBUF
            }
            Op::Continue { i, from, n, .. } => from + n <= self.bin[i].len(),
            Op::Insert { n, .. } => n <= self.oin.len(),
            _ => true,
        }
    }

    /// Whether running `op` on the C side is upstream memory corruption
    /// rather than a result to compare: a `ZSTD_decompressStream` whose
    /// stream was left loading a skippable frame and whose context then went
    /// through `ZSTD_decompressBegin` (bufferless or block-level call; a
    /// one-shot call resets the stream first since upstream S82) without a
    /// reset. Its stale `inPos` exceeds the input buffer and
    /// the bound check underflows (docs/PARITY_STATUS.md). Unreachable in
    /// valid usage. `DAPISEQ_C_UB=1` makes the C call anyway (to reproduce
    /// the overflow, e.g. under AddressSanitizer).
    fn c_ub(&self, op: &Op) -> bool {
        static RUN_ANYWAY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *RUN_ANYWAY.get_or_init(|| std::env::var_os("DAPISEQ_C_UB").is_some()) {
            return false;
        }
        match *op {
            Op::Stream { i, .. } => unsafe { cx::zstd_parity_dstream_stale_skip_load(self.c.d[i]) != 0 },
            _ => false,
        }
    }

    fn exec_c(&mut self, op: &Op) -> Vec<Obs> {
        use cx::*;
        let s = &mut self.c;
        let dicts = &self.corpus.dicts;
        let mut o = Vec::new();
        unsafe {
            match *op {
                Op::SetParam { i, p, v } => o.push(Obs::Ret(c::ZSTD_DCtx_setParameter(s.d[i], p, v))),
                Op::GetParam { i, p } => {
                    let mut v: c_int = -12345;
                    let rc = ZSTD_DCtx_getParameter(s.d[i], p, &mut v);
                    o.push(Obs::Ret(rc));
                    if !c::is_error(rc) {
                        o.push(Obs::Val(v as i64 as u64));
                    }
                }
                Op::SetMaxWindow { i, v } => o.push(Obs::Ret(ZSTD_DCtx_setMaxWindowSize(s.d[i], v))),
                Op::Load { i, d, how, m, t } => {
                    let dd = &dicts[d].1;
                    let rc = match how {
                        0 => c::ZSTD_DCtx_loadDictionary(s.d[i], dd.as_ptr().cast(), dd.len()),
                        1 => ZSTD_DCtx_loadDictionary_byReference(s.d[i], dd.as_ptr().cast(), dd.len()),
                        _ => ZSTD_DCtx_loadDictionary_advanced(s.d[i], dd.as_ptr().cast(), dd.len(), m, t),
                    };
                    o.push(Obs::Ret(rc));
                }
                Op::RefPrefix { i, d, t } => {
                    let dd = &dicts[d].1;
                    o.push(Obs::Ret(ZSTD_DCtx_refPrefix_advanced(s.d[i], dd.as_ptr().cast(), dd.len(), t)));
                }
                Op::CreateDDict { d, m, t } => {
                    let dd = &dicts[d].1;
                    let cm = CustomMem { a: core::ptr::null_mut(), f: core::ptr::null_mut(), o: core::ptr::null_mut() };
                    let p = ZSTD_createDDict_advanced(dd.as_ptr().cast(), dd.len(), m, t, cm);
                    o.push(Obs::Val(p.is_null() as u64));
                    if !p.is_null() {
                        o.push(Obs::Val(ZSTD_getDictID_fromDDict(p) as u64));
                    }
                    s.dd.push(p);
                }
                Op::RefDDict { i, k } => o.push(Obs::Ret(c::ZSTD_DCtx_refDDict(s.d[i], s.dd[k]))),
                Op::Reset { i, r } => o.push(Obs::Ret(ZSTD_DCtx_reset(s.d[i], r))),
                Op::Init { i, kind, arg } => {
                    let rc = match kind {
                        0 => ZSTD_initDStream(s.d[i]),
                        1 => {
                            let dd = &dicts[arg].1;
                            ZSTD_initDStream_usingDict(s.d[i], dd.as_ptr().cast(), dd.len())
                        }
                        2 => ZSTD_initDStream_usingDDict(s.d[i], s.dd[arg]),
                        _ => ZSTD_resetDStream(s.d[i]),
                    };
                    o.push(Obs::Ret(rc));
                }
                Op::Stream { i, in_size, in_pos, out_size, out_pos } => {
                    let input = &self.sin[i];
                    let mut inb = c::ZSTD_inBuffer { src: input.as_ptr().cast(), size: in_size, pos: in_pos };
                    let mut out = c::ZSTD_outBuffer { dst: s.sbuf[i].as_mut_ptr().cast(), size: out_size, pos: out_pos };
                    let rc = c::ZSTD_decompressStream(s.d[i], &mut out, &mut inb);
                    o.push(Obs::Ret(rc));
                    o.push(Obs::Val(inb.pos as u64));
                    o.push(Obs::Val(out.pos as u64));
                    if c::is_error(rc) {
                        let e = (out_pos + (128 << 10)).min(out_size).max(out_pos);
                        o.push(Obs::ErrOut(s.sbuf[i][out_pos.min(e)..e].to_vec()));
                    } else if out.pos >= out_pos && out.pos <= out_size {
                        o.push(Obs::Out(s.sbuf[i][out_pos..out.pos].to_vec()));
                    }
                }
                Op::OneShot { i, kind, arg, cap } => {
                    let src = &self.oin;
                    let mut dst = vec![0u8; cap];
                    let (dp, sp) = (dst.as_mut_ptr().cast(), src.as_ptr().cast());
                    let rc = match kind {
                        0 => ZSTD_decompress(dp, cap, sp, src.len()),
                        1 => c::ZSTD_decompressDCtx(s.d[i], dp, cap, sp, src.len()),
                        2 => {
                            let dd = &dicts[arg].1;
                            ZSTD_decompress_usingDict(s.d[i], dp, cap, sp, src.len(), dd.as_ptr().cast(), dd.len())
                        }
                        _ => ZSTD_decompress_usingDDict(s.d[i], dp, cap, sp, src.len(), s.dd[arg]),
                    };
                    o.push(Obs::Ret(rc));
                    if c::is_error(rc) {
                        dst.truncate(128 << 10);
                        o.push(Obs::ErrOut(dst));
                    } else {
                        o.push(Obs::Out(dst[..rc.min(cap)].to_vec()));
                    }
                }
                Op::Begin { i, kind, arg } => {
                    let rc = match kind {
                        0 => ZSTD_decompressBegin(s.d[i]),
                        1 => {
                            let dd = &dicts[arg].1;
                            ZSTD_decompressBegin_usingDict(s.d[i], dd.as_ptr().cast(), dd.len())
                        }
                        _ => ZSTD_decompressBegin_usingDDict(s.d[i], s.dd[arg]),
                    };
                    o.push(Obs::Ret(rc));
                }
                Op::NextQ { i } => {
                    o.push(Obs::Val(ZSTD_nextSrcSizeToDecompress(s.d[i]) as u64));
                    o.push(Obs::Val(ZSTD_nextInputType(s.d[i]) as u64));
                }
                Op::Continue { i, from, n, at, cap } => {
                    let src = &self.bin[i][from..from + n];
                    let z = cap.min(128 << 10);
                    s.arena[at..at + z].fill(0);
                    let rc = ZSTD_decompressContinue(
                        s.d[i], s.arena.as_mut_ptr().add(at).cast(), cap, src.as_ptr().cast(), n,
                    );
                    o.push(Obs::Ret(rc));
                    if c::is_error(rc) {
                        o.push(Obs::ErrOut(s.arena[at..at + z].to_vec()));
                    } else {
                        o.push(Obs::Out(s.arena[at..at + rc.min(cap)].to_vec()));
                    }
                }
                Op::Block { i, at, cap } => {
                    let src = &self.oin;
                    let z = cap.min(128 << 10);
                    s.arena[at..at + z].fill(0);
                    let rc = ZSTD_decompressBlock(
                        s.d[i], s.arena.as_mut_ptr().add(at).cast(), cap, src.as_ptr().cast(), src.len(),
                    );
                    o.push(Obs::Ret(rc));
                    if c::is_error(rc) {
                        o.push(Obs::ErrOut(s.arena[at..at + z].to_vec()));
                    } else {
                        o.push(Obs::Out(s.arena[at..at + rc.min(cap)].to_vec()));
                    }
                }
                Op::Insert { i, at, n } => {
                    s.arena[at..at + n].copy_from_slice(&self.oin[..n]);
                    o.push(Obs::Ret(ZSTD_insertBlock(s.d[i], s.arena.as_ptr().add(at).cast(), n)));
                }
                Op::Query { cap } => {
                    let src = &self.oin;
                    let (sp, n) = (src.as_ptr().cast(), src.len());
                    let mut h = CFrameHeader::default();
                    let rc = ZSTD_getFrameHeader(&mut h, sp, n);
                    hdr_obs(&mut o, rc, &h);
                    let mut h = CFrameHeader::default();
                    let rc = ZSTD_getFrameHeader_advanced(&mut h, sp, n, 1);
                    hdr_obs(&mut o, rc, &h);
                    o.push(Obs::Ret(ZSTD_findFrameCompressedSize(sp, n)));
                    o.push(Obs::Val(ZSTD_decompressBound(sp, n)));
                    o.push(Obs::Val(ZSTD_getDictID_fromFrame(sp, n) as u64));
                    o.push(Obs::Val(ZSTD_getFrameContentSize(sp, n)));
                    o.push(Obs::Val(ZSTD_getDecompressedSize(sp, n)));
                    o.push(Obs::Val(ZSTD_findDecompressedSize(sp, n)));
                    o.push(Obs::Ret(ZSTD_decompressionMargin(sp, n)));
                    o.push(Obs::Val(ZSTD_isFrame(sp, n) as u64));
                    o.push(Obs::Val(ZSTD_isSkippableFrame(sp, n) as u64));
                    // estimateDStreamSize_fromFrame: only its error status is comparable
                    o.push(Obs::Val(c::is_error(ZSTD_estimateDStreamSize_fromFrame(sp, n)) as u64));
                    let mut dst = vec![0u8; cap];
                    let mut variant: c_uint = 99;
                    let rc = ZSTD_readSkippableFrame(dst.as_mut_ptr().cast(), cap, &mut variant, sp, n);
                    o.push(Obs::Ret(rc));
                    if !c::is_error(rc) {
                        o.push(Obs::Val(variant as u64));
                        o.push(Obs::Out(dst[..rc].to_vec()));
                    }
                }
                Op::DictIds => {
                    for (_, d) in dicts {
                        o.push(Obs::Val(ZSTD_getDictID_fromDict(d.as_ptr().cast(), d.len()) as u64));
                    }
                }
            }
        }
        o
    }

    fn exec_r(&mut self, op: &Op) -> Vec<Obs> {
        let s = &mut self.r;
        let dicts = &self.corpus.dicts;
        let mut o = Vec::new();
        match *op {
            Op::SetParam { i, p, v } => {
                o.push(Obs::Ret(ZSTD_DCtx_setParameter(&mut s.d[i], rs_dparam_any(p), v)))
            }
            Op::GetParam { i, p } => {
                let mut v: i32 = -12345;
                let rc = ZSTD_DCtx_getParameter(&s.d[i], rs_dparam_any(p), &mut v);
                o.push(Obs::Ret(rc));
                if !ERR_isError(rc) {
                    o.push(Obs::Val(v as i64 as u64));
                }
            }
            Op::SetMaxWindow { i, v } => o.push(Obs::Ret(ZSTD_DCtx_setMaxWindowSize(&mut s.d[i], v))),
            Op::Load { i, d, how, m, t } => {
                let dd = &dicts[d].1;
                let rc = match how {
                    0 => ZSTD_DCtx_loadDictionary(&mut s.d[i], dd),
                    1 => ZSTD_DCtx_loadDictionary_byReference(&mut s.d[i], dd),
                    _ => ZSTD_DCtx_loadDictionary_advanced(&mut s.d[i], dd, rs_dlm(m), rs_dct(t)),
                };
                o.push(Obs::Ret(rc));
            }
            Op::RefPrefix { i, d, t } => {
                o.push(Obs::Ret(ZSTD_DCtx_refPrefix_advanced(&mut s.d[i], &dicts[d].1, rs_dct(t))))
            }
            Op::CreateDDict { d, m, t } => {
                let p = ZSTD_createDDict_advanced(&dicts[d].1, rs_dlm(m), rs_dct(t));
                o.push(Obs::Val(p.is_none() as u64));
                if let Some(p) = &p {
                    o.push(Obs::Val(ZSTD_getDictID_fromDDict(p) as u64));
                }
                s.dd.push(p);
            }
            Op::RefDDict { i, k } => {
                let dd = s.dd[k].as_ref().expect("refDDict of a failed DDict");
                o.push(Obs::Ret(ZSTD_DCtx_refDDict(&mut s.d[i], dd)))
            }
            Op::Reset { i, r } => o.push(Obs::Ret(ZSTD_DCtx_reset(&mut s.d[i], rs_reset(r)))),
            Op::Init { i, kind, arg } => {
                let rc = match kind {
                    0 => ZSTD_initDStream(&mut s.d[i]),
                    1 => ZSTD_initDStream_usingDict(&mut s.d[i], &dicts[arg].1),
                    2 => ZSTD_initDStream_usingDDict(&mut s.d[i], s.dd[arg].as_ref().unwrap()),
                    _ => ZSTD_resetDStream(&mut s.d[i]),
                };
                o.push(Obs::Ret(rc));
            }
            Op::Stream { i, in_size, in_pos, out_size, out_pos } => {
                let (mut ip, mut op) = (in_pos, out_pos);
                let rc = ZSTD_decompressStream(
                    &mut s.d[i], &mut s.sbuf[i][..out_size], &mut op, &self.sin[i][..in_size], &mut ip,
                );
                o.push(Obs::Ret(rc));
                o.push(Obs::Val(ip as u64));
                o.push(Obs::Val(op as u64));
                if ERR_isError(rc) {
                    let e = (out_pos + (128 << 10)).min(out_size).max(out_pos);
                    o.push(Obs::ErrOut(s.sbuf[i][out_pos.min(e)..e].to_vec()));
                } else if op >= out_pos && op <= out_size {
                    o.push(Obs::Out(s.sbuf[i][out_pos..op].to_vec()));
                }
            }
            Op::OneShot { i, kind, arg, cap } => {
                let src = &self.oin;
                let mut dst = vec![0u8; cap];
                let rc = match kind {
                    0 => ZSTD_decompress(&mut dst, src),
                    1 => ZSTD_decompressDCtx(&mut s.d[i], &mut dst, src),
                    2 => ZSTD_decompress_usingDict(&mut s.d[i], &mut dst, src, &dicts[arg].1),
                    _ => ZSTD_decompress_usingDDict(&mut s.d[i], &mut dst, src, s.dd[arg].as_ref().unwrap()),
                };
                o.push(Obs::Ret(rc));
                if ERR_isError(rc) {
                    dst.truncate(128 << 10);
                    o.push(Obs::ErrOut(dst));
                } else {
                    o.push(Obs::Out(dst[..rc.min(cap)].to_vec()));
                }
            }
            Op::Begin { i, kind, arg } => {
                let rc = match kind {
                    0 => ZSTD_decompressBegin(&mut s.d[i]),
                    1 => ZSTD_decompressBegin_usingDict(&mut s.d[i], &dicts[arg].1),
                    _ => ZSTD_decompressBegin_usingDDict(&mut s.d[i], s.dd[arg].as_ref().unwrap()),
                };
                o.push(Obs::Ret(rc));
            }
            Op::NextQ { i } => {
                o.push(Obs::Val(ZSTD_nextSrcSizeToDecompress(&s.d[i]) as u64));
                o.push(Obs::Val(ZSTD_nextInputType(&s.d[i]) as u64));
            }
            Op::Continue { i, from, n, at, cap } => {
                let z = cap.min(128 << 10);
                s.arena[at..at + z].fill(0);
                let src = &self.bin[i][from..from + n];
                let rc = ZSTD_decompressContinue(&mut s.d[i], &mut s.arena[at..at + cap], src);
                o.push(Obs::Ret(rc));
                if ERR_isError(rc) {
                    o.push(Obs::ErrOut(s.arena[at..at + z].to_vec()));
                } else {
                    o.push(Obs::Out(s.arena[at..at + rc.min(cap)].to_vec()));
                }
            }
            Op::Block { i, at, cap } => {
                let z = cap.min(128 << 10);
                s.arena[at..at + z].fill(0);
                let rc = ZSTD_decompressBlock(&mut s.d[i], &mut s.arena[at..at + cap], &self.oin);
                o.push(Obs::Ret(rc));
                if ERR_isError(rc) {
                    o.push(Obs::ErrOut(s.arena[at..at + z].to_vec()));
                } else {
                    o.push(Obs::Out(s.arena[at..at + rc.min(cap)].to_vec()));
                }
            }
            Op::Insert { i, at, n } => {
                s.arena[at..at + n].copy_from_slice(&self.oin[..n]);
                o.push(Obs::Ret(ZSTD_insertBlock(&mut s.d[i], &s.arena[at..at + n])));
            }
            Op::Query { cap } => {
                let src = &self.oin;
                let mut h = ZSTD_FrameHeader::default();
                let rc = ZSTD_getFrameHeader(&mut h, src);
                hdr_obs(&mut o, rc, &rs_hdr(&h));
                let mut h = ZSTD_FrameHeader::default();
                let rc = ZSTD_getFrameHeader_advanced(&mut h, src, ZSTD_format_e::ZSTD_f_zstd1_magicless);
                hdr_obs(&mut o, rc, &rs_hdr(&h));
                o.push(Obs::Ret(ZSTD_findFrameCompressedSize(src)));
                o.push(Obs::Val(ZSTD_decompressBound(src)));
                o.push(Obs::Val(ZSTD_getDictID_fromFrame(src) as u64));
                o.push(Obs::Val(ZSTD_getFrameContentSize(src)));
                o.push(Obs::Val(ZSTD_getDecompressedSize(src)));
                o.push(Obs::Val(ZSTD_findDecompressedSize(src)));
                o.push(Obs::Ret(ZSTD_decompressionMargin(src)));
                o.push(Obs::Val(ZSTD_isFrame(src) as u64));
                o.push(Obs::Val(ZSTD_isSkippableFrame(src) as u64));
                o.push(Obs::Val(ERR_isError(ZSTD_estimateDStreamSize_fromFrame(src)) as u64));
                let mut dst = vec![0u8; cap];
                let mut variant: u32 = 99;
                let rc = ZSTD_readSkippableFrame(&mut dst, Some(&mut variant), src);
                o.push(Obs::Ret(rc));
                if !ERR_isError(rc) {
                    o.push(Obs::Val(variant as u64));
                    o.push(Obs::Out(dst[..rc].to_vec()));
                }
            }
            Op::DictIds => {
                for (_, d) in dicts {
                    o.push(Obs::Val(ZSTD_getDictID_fromDict(d) as u64));
                }
            }
        }
        o
    }
}

fn rs_dparam_any(p: c_int) -> ZSTD_dParameter {
    use ZSTD_dParameter::*;
    const ALL: &[ZSTD_dParameter] = &[
        ZSTD_d_windowLogMax, ZSTD_d_format, ZSTD_d_stableOutBuffer, ZSTD_d_forceIgnoreChecksum,
        ZSTD_d_refMultipleDDicts, ZSTD_d_disableHuffmanAssembly, ZSTD_d_maxBlockSize,
    ];
    *ALL.iter().find(|x| **x as c_int == p).unwrap_or_else(|| panic!("dparam {p}"))
}

// ---------------------------------------------------------------- sequence driver

#[derive(Clone, Default)]
struct CtxState {
    magicless: bool,
    stable: bool,
    refmulti: bool,
    stable_size: usize,
    stable_pos: usize,
    has_local: bool,
    has_set: bool,
    stream_touched: bool,
    stream_active: bool,
    poisoned: bool,
    bl_live: bool,
    /// 1: bufferless frame, 2: block-level (not mixed after one begin)
    bl_mode: u8,
    dict_hint: Option<usize>,
    sin_pos: usize,
    sin_size: usize,
    sin_done: bool,
    sin_desc: String,
    bin_pos: usize,
    bin_desc: String,
}

struct SeqResult {
    steps: Vec<Step>,
    ops: usize,
    hard: Option<String>,
    soft: Vec<(Sev, String)>,
}

const P_WLOGMAX: c_int = 100;
const P_FORMAT: c_int = 1000;
const P_STABLE: c_int = 1001;
const P_IGNCK: c_int = 1002;
const P_MULTI: c_int = 1003;
const P_HUFASM: c_int = 1004;
const P_MAXBLK: c_int = 1005;

struct Driver<'a> {
    pair: Pair<'a>,
    rng: Rng,
    st: [CtxState; 2],
    /// (dictionary, created, dictID)
    ddicts: Vec<(usize, bool, u64)>,
    arena_pos: usize,
    cur: usize,
    log: Vec<String>,
    steps: Vec<Step>,
    verbose: bool,
    soft: Vec<(Sev, String)>,
    hard: Option<String>,
    nops: usize,
    tainted: bool,
    /// The next op decodes an input whose corruption shrank the window.
    window_shrunk: bool,
}

impl<'a> Driver<'a> {
    fn note(&mut self, s: String) {
        if self.verbose {
            println!("{s}");
        }
        self.log.push(s);
    }

    /// Runs one op on both sides; returns C's observations, or None when the
    /// sequence must stop (hard divergence).
    fn set_oin(&mut self, v: Vec<u8>) {
        self.steps.push(Step::Oin(v.clone()));
        self.pair.oin = v;
    }
    fn set_sin(&mut self, i: usize, v: Vec<u8>) {
        self.steps.push(Step::Sin(i, v.clone()));
        self.pair.sin[i] = v;
    }
    fn set_bin(&mut self, i: usize, v: Vec<u8>) {
        self.steps.push(Step::Bin(i, v.clone()));
        self.pair.bin[i] = v;
    }

    fn run(&mut self, op: Op, corrupt: bool) -> Option<Vec<Obs>> {
        let window_shrunk = std::mem::take(&mut self.window_shrunk);
        self.nops += 1;
        self.steps.push(Step::Op(op.clone(), corrupt));
        let rust_only = std::env::var_os("DAPISEQ_RUST_ONLY").is_some();
        let c_ub = !rust_only && self.pair.c_ub(&op);
        let co = if rust_only || c_ub { Vec::new() } else { self.pair.exec_c(&op) };
        let ro = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.pair.exec_r(&op))) {
            Ok(v) => v,
            Err(e) => {
                let msg = e
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default();
                vec![Obs::Panic(msg)]
            }
        };
        if c_ub {
            // Upstream would write past its input buffer here: skip the C
            // call, still check the Rust side for a panic, end the sequence
            // (the two contexts are no longer comparable).
            let panicked = matches!(ro.first(), Some(Obs::Panic(_)));
            let full = format!(
                "UpstreamUb at op #{} {:?}: C skipped (stale skippable-frame stream after decompressBegin); Rust [{}]",
                self.log.len(),
                op,
                ro.iter().map(fmt_obs).collect::<Vec<_>>().join(", ")
            );
            if self.verbose {
                println!("#{} {:?} -> C skipped (upstream UB)\n  DIFF {full}", self.log.len(), op);
            }
            self.log.push(full.clone());
            if panicked {
                self.hard = Some(format!("Panic {full}"));
            } else if !misuse() {
                // the harness only reaches this state by misuse
                self.hard = Some(format!("harness bug: {full}"));
            } else {
                self.soft.push((Sev::UpstreamUb, full));
            }
            return None;
        }
        let co = if rust_only { ro.clone() } else { co };
        let line = format!(
            "#{} {:?}{} -> C [{}]",
            self.log.len(),
            op,
            if corrupt { " (corrupt input)" } else { "" },
            co.iter().map(fmt_obs).collect::<Vec<_>>().join(", ")
        );
        if self.verbose {
            println!("{line}");
        }
        self.log.push(line);
        if let Some((sev, msg)) = classify(&co, &ro) {
            // Documented (PARITY_STATUS.md, "Offsets beyond the frame's
            // window"): the corruption shrank the frame's window (window
            // descriptor or single-segment content size), so offsets beyond
            // it read upstream's whole history but only `windowSize` bytes
            // (preceded by the dictionary) here. Soft, and the sequence
            // ends: the two streams are no longer in the same state.
            let window_class = window_shrunk
                && matches!(op, Op::Stream { .. } | Op::Continue { .. })
                && match sev {
                    Sev::Output => true,
                    Sev::Status => matches!(
                        (&co[0], &ro[0]),
                        (Obs::Ret(x), Obs::Ret(y)) if !ERR_isError(*x)
                            && ZSTD_getErrorCode(*y) == ErrorCode::CorruptionDetected
                    ),
                    _ => false,
                };
            let sev = if window_class { Sev::Window } else { sev };
            let ro_s = ro.iter().map(fmt_obs).collect::<Vec<_>>().join(", ");
            let full = format!(
                "{sev:?}{}{} at op #{} {:?}: {msg}; Rust [{ro_s}]",
                if corrupt { " corrupt" } else { " VALID" },
                if self.tainted { " (after earlier soft diff)" } else { "" },
                self.log.len() - 1,
                op
            );
            if self.verbose {
                println!("  DIFF {full}");
                if let Some(dir) = std::env::var_os("DAPISEQ_DUMP") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let _ = std::fs::write(dir.join("oin.bin"), &self.pair.oin);
                    for k in 0..2 {
                        let _ = std::fs::write(dir.join(format!("sin{k}.bin")), &self.pair.sin[k]);
                        let _ = std::fs::write(dir.join(format!("bin{k}.bin")), &self.pair.bin[k]);
                    }
                    for (k, (_, d)) in self.pair.corpus.dicts.iter().enumerate() {
                        let _ = std::fs::write(dir.join(format!("dict{k}.bin")), d);
                    }
                }
            }
            match sev {
                _ if misuse() && sev != Sev::Panic => {}
                Sev::Window => {
                    self.soft.push((sev, full));
                    return None;
                }
                Sev::ErrCode | Sev::ErrState => {
                    self.soft.push((sev, full));
                    self.tainted = true;
                }
                _ => {
                    self.hard = Some(full);
                    return None;
                }
            }
        }
        Some(co)
    }

    fn pick_frame(&mut self, i: usize) -> (Vec<u8>, bool, String) {
        let fr = &self.pair.corpus.frames;
        let st = &self.st[i];
        let want_ml = if self.rng.chance(85) { Some(st.magicless) } else { None };
        let want_dict = if self.rng.chance(70) { Some(st.dict_hint) } else { None };
        let mut cands: Vec<&Frame> = fr
            .iter()
            .filter(|f| want_ml.map_or(true, |m| f.magicless == m))
            .filter(|f| want_dict.map_or(true, |d| f.dict.is_none() || f.dict == d))
            .collect();
        if cands.is_empty() {
            cands = fr.iter().collect();
        }
        let f = cands[self.rng.below(cands.len())];
        if self.rng.chance(30) {
            let (m, d) = mutate(&mut self.rng, &f.bytes);
            let w = if window_shrunk(&f.bytes, &m, f.magicless) { WINDOW_SHRUNK } else { "" };
            (m, true, format!("{} {d}{w}", f.name))
        } else {
            (f.bytes.clone(), false, f.name.clone())
        }
    }

    fn ok_ddicts(&self) -> Vec<usize> {
        self.ddicts.iter().enumerate().filter(|(_, d)| d.1).map(|(k, _)| k).collect()
    }

    /// DDicts that may be referenced by `i`. (Before upstream S41, with
    /// refMultipleDDicts, upstream's lookup returned a registered DDict with
    /// dictID 0 for any unknown dictID; those were excluded.)
    fn ref_ddicts(&self, i: usize) -> Vec<usize> {
        let _ = i;
        self.ok_ddicts()
    }

    fn dict_for_load(&mut self) -> usize {
        if self.rng.chance(70) {
            self.rng.pick(&[D_FULL0, D_FULL1, D_RAW, D_RAWBIG])
        } else {
            self.rng.below(self.pair.corpus.dicts.len())
        }
    }

    /// Something that internally calls ZSTD_decompressBegin happened on `i`.
    fn begin_side_effects(&mut self, i: usize) {
        let s = &mut self.st[i];
        if s.stream_active {
            s.poisoned = true;
        }
    }

    fn dict_changed(&mut self, i: usize) {
        let s = &mut self.st[i];
        s.bl_live = false;
    }

    fn step(&mut self) -> bool {
        let i = self.cur;
        let roll = self.rng.below(975);
        match roll {
            0..=79 => {
                // setParameter
                let p = self.rng.pick(&[P_WLOGMAX, P_FORMAT, P_STABLE, P_IGNCK, P_MULTI, P_HUFASM, P_MAXBLK]);
                let v = match p {
                    P_WLOGMAX => self.rng.pick(&[0, 9, 10, 11, 15, 17, 20, 24, 27, 30, 31, 32]),
                    P_MAXBLK => self.rng.pick(&[0, 1, 1023, 1024, 1025, 4096, 65536, 131072, 131073]),
                    _ => self.rng.pick(&[0, 1, 1, 2, -1]),
                };
                let co = self.run(Op::SetParam { i, p, v }, false);
                let Some(co) = co else { return false };
                if co[0] == Obs::Ret(0) {
                    let s = &mut self.st[i];
                    match p {
                        P_FORMAT => s.magicless = v == 1,
                        P_STABLE => s.stable = v == 1,
                        P_MULTI => {
                            // upstream S43: disabling the mode clears the DDict set
                            if v == 0 {
                                s.has_set = false;
                            }
                            s.refmulti = v == 1
                        }
                        _ => {}
                    }
                    s.bl_live = false;
                }
            }
            80..=94 => {
                let p = self.rng.pick(&[P_WLOGMAX, P_FORMAT, P_STABLE, P_IGNCK, P_MULTI, P_HUFASM, P_MAXBLK]);
                if self.run(Op::GetParam { i, p }, false).is_none() {
                    return false;
                }
            }
            95..=104 => {
                let v = self.rng.pick(&[0usize, 1, 1023, 1024, 1 << 17, (1 << 20) + 1, 1 << 27, usize::MAX]);
                let Some(co) = self.run(Op::SetMaxWindow { i, v }, false) else { return false };
                let _ = co;
            }
            105..=164 => {
                let d = self.dict_for_load();
                let how = self.rng.below(3) as u8;
                let m = self.rng.below(2) as c_int;
                let t = self.rng.pick(&[0, 0, 1, 2]);
                let Some(co) = self.run(Op::Load { i, d, how, m, t }, false) else { return false };
                if co[0] == Obs::Ret(0) {
                    let s = &mut self.st[i];
                    s.has_local = !self.pair.corpus.dicts[d].1.is_empty();
                    s.has_set = false; // upstream S44: a load discards the DDict set
                    s.dict_hint = if s.has_local { Some(d) } else { None };
                }
                self.dict_changed(i);
            }
            165..=189 => {
                let d = self.dict_for_load();
                let t = self.rng.pick(&[0, 1, 1, 2]);
                let Some(co) = self.run(Op::RefPrefix { i, d, t }, false) else { return false };
                if co[0] == Obs::Ret(0) {
                    let s = &mut self.st[i];
                    s.has_local = !self.pair.corpus.dicts[d].1.is_empty();
                    s.has_set = false; // upstream S44: a load discards the DDict set
                    s.dict_hint = if s.has_local { Some(d) } else { None };
                }
                self.dict_changed(i);
            }
            190..=214 => {
                if self.ddicts.len() > 12 {
                    return true;
                }
                let d = self.dict_for_load();
                let m = self.rng.below(2) as c_int;
                let t = self.rng.pick(&[0, 0, 1, 2]);
                let Some(co) = self.run(Op::CreateDDict { d, m, t }, false) else { return false };
                let id = if let Some(Obs::Val(id)) = co.get(1) { *id } else { 0 };
                self.ddicts.push((d, co[0] == Obs::Val(0), id));
            }
            215..=254 => {
                let ok = self.ref_ddicts(i);
                if ok.is_empty() {
                    return true;
                }
                let k = ok[self.rng.below(ok.len())];
                let Some(co) = self.run(Op::RefDDict { i, k }, false) else { return false };
                if co[0] == Obs::Ret(0) {
                    let s = &mut self.st[i];
                    s.has_local = false;
                    if s.refmulti {
                        s.has_set = true;
                    }
                    s.dict_hint = Some(self.ddicts[k].0);
                }
                self.dict_changed(i);
            }
            255..=304 => {
                let r = self.rng.pick(&[1, 1, 2, 3]);
                let Some(co) = self.run(Op::Reset { i, r }, false) else { return false };
                let ok = co[0] == Obs::Ret(0);
                let s = &mut self.st[i];
                if r != 2 {
                    s.stream_active = false;
                    s.stream_touched = false;
                    s.poisoned = false;
                    s.sin_done = true;
                    s.bl_live = false;
                }
                if r != 1 && ok {
                    s.has_local = false;
                    s.has_set = false;
                    s.magicless = false;
                    s.stable = false;
                    s.refmulti = false;
                    s.dict_hint = None;
                    s.bl_live = false;
                }
            }
            305..=344 => {
                let kind = self.rng.below(4) as u8;
                let arg = match kind {
                    1 => self.dict_for_load(),
                    2 => {
                        let ok = self.ref_ddicts(i);
                        if ok.is_empty() {
                            return true;
                        }
                        ok[self.rng.below(ok.len())]
                    }
                    _ => 0,
                };
                let Some(co) = self.run(Op::Init { i, kind, arg }, false) else { return false };
                let ok = !matches!(co[0], Obs::Ret(x) if ERR_isError(x));
                let s = &mut self.st[i];
                s.stream_active = false;
                s.stream_touched = false;
                s.poisoned = false;
                s.sin_done = true;
                s.bl_live = false;
                if ok {
                    match kind {
                        0 => {
                            s.has_local = false;
                            s.has_set = false;
                            s.dict_hint = None;
                        }
                        1 => {
                            s.has_local = !self.pair.corpus.dicts[arg].1.is_empty();
                            s.has_set = false;
                            s.dict_hint = if s.has_local { Some(arg) } else { None };
                        }
                        2 => {
                            s.has_local = false;
                            s.has_set = s.refmulti;
                            s.dict_hint = Some(self.ddicts[arg].0);
                        }
                        _ => {}
                    }
                }
            }
            345..=644 => return self.stream_burst(i),
            645..=744 => {
                let (input, corrupt, desc) = self.pick_frame(i);
                let kind = self.rng.below(4) as u8;
                let arg = match kind {
                    2 => self.dict_for_load(),
                    3 => {
                        let ok = self.ok_ddicts();
                        if ok.is_empty() {
                            return true;
                        }
                        ok[self.rng.below(ok.len())]
                    }
                    _ => 0,
                };
                // (Before upstream S44/S46, ZSTD_decompressDCtx with a local
                // dictionary and a refMultipleDDicts set freed the local DDict
                // while its tables were in use; the two cannot coexist now.)
                debug_assert!(!(self.st[i].has_set && self.st[i].has_local));
                let bound = ZSTD_decompressBound(&input);
                let base = if bound > (3 << 20) { 3 << 20 } else { bound as usize };
                let cap = match self.rng.below(6) {
                    0 => 0,
                    1 => self.rng.below(base + 1),
                    2 => base.saturating_sub(1),
                    3 => base + 32,
                    _ => base,
                };
                self.note(format!("   one-shot input: {desc} (len {})", input.len()));
                self.set_oin(input);
                if kind != 0 {
                    // ZSTD_decompressDCtx / _usingDict / _usingDDict reset
                    // the streaming session first (upstream S82), as
                    // ZSTD_DCtx_reset(session_only) does, then run
                    // ZSTD_decompressBegin per frame.
                    let s = &mut self.st[i];
                    s.stream_active = false;
                    s.stream_touched = false;
                    s.poisoned = false;
                    s.sin_done = true;
                    s.bl_live = false;
                }
                if self.run(Op::OneShot { i, kind, arg, cap }, corrupt).is_none() {
                    return false;
                }
            }
            745..=834 => return self.bufferless(i),
            835..=884 => return self.blocks(i),
            885..=914 => {
                self.cur = 1 - self.cur;
            }
            915..=964 => {
                let (input, corrupt, desc) = self.pick_frame(i);
                let cap = self.rng.pick(&[0usize, 10, 100, 1000]);
                self.note(format!("   query input: {desc} (len {})", input.len()));
                self.set_oin(input);
                if self.run(Op::Query { cap }, corrupt).is_none() {
                    return false;
                }
            }
            _ => {
                if self.run(Op::DictIds, false).is_none() {
                    return false;
                }
            }
        }
        true
    }

    fn stream_burst(&mut self, i: usize) -> bool {
        if self.st[i].poisoned && !misuse() {
            // documented: a stream does not resume after a bufferless call
            // on the same context; zstd.h: a stream must be reset after an
            // error
            if self.run(Op::Reset { i, r: 1 }, false).is_none() {
                return false;
            }
            let s = &mut self.st[i];
            s.poisoned = false;
            s.stream_active = false;
            s.sin_done = true;
        }
        if self.st[i].sin_done || self.pair.sin[i].is_empty() || self.rng.chance(3) {
            let (input, corrupt, desc) = self.pick_frame(i);
            self.note(format!("   stream input ctx{i}: {desc} (len {})", input.len()));
            self.set_sin(i, input);
            let s = &mut self.st[i];
            s.sin_pos = 0;
            s.sin_size = 0;
            s.sin_done = false;
            s.sin_desc = corrupt_desc(corrupt, &desc);
        }
        let calls = 1 + self.rng.below(60);
        for _ in 0..calls {
            let len = self.pair.sin[i].len();
            let s = self.st[i].clone();
            let chunk = self.rng.pick(&[0usize, 1, 3, 100, 4096, 70_000, 1 << 20, usize::MAX]);
            let in_size = s.sin_size.max((s.sin_pos.saturating_add(chunk)).min(len));
            let (out_size, out_pos) = if s.stable {
                if !s.stream_active || s.stable_size == 0 {
                    let size = self.rng.pick(&[SBUF, SBUF, 1 << 20, 200_000, 1000, 0]);
                    let pos = if self.rng.chance(20) { self.rng.below(size.min(5000) + 1) } else { 0 };
                    (size, pos)
                } else if self.rng.chance(3) {
                    (self.rng.below(SBUF + 1), self.rng.below(1000).min(s.stable_size))
                } else {
                    (s.stable_size, s.stable_pos)
                }
            } else {
                let size = self.rng.pick(&[0usize, 1, 7, 100, 1000, 65536, 131072, 1 << 20, SBUF]);
                let pos = if self.rng.chance(15) { self.rng.below(size + 1) } else { 0 };
                (size, pos)
            };
            let corrupt = !s.sin_desc.is_empty();
            self.window_shrunk = s.sin_desc == "window";
            let Some(co) = self.run(Op::Stream { i, in_size, in_pos: s.sin_pos, out_size, out_pos }, corrupt) else {
                return false;
            };
            self.st[i].bl_live = false;
            self.st[i].stream_touched = true;
            self.st[i].stream_active = true;
            let rc = match co[0] {
                Obs::Ret(x) => x,
                _ => unreachable!(),
            };
            let (Obs::Val(ip), Obs::Val(op)) = (&co[1], &co[2]) else { unreachable!() };
            let s = &mut self.st[i];
            s.sin_size = in_size;
            s.stable_size = out_size;
            if ERR_isError(rc) {
                // zstd.h: after an error the stream must be reset
                s.sin_done = true;
                s.poisoned = true;
                return true;
            }
            s.sin_pos = *ip as usize;
            s.stable_pos = *op as usize;
            if rc == 0 {
                s.stream_active = false;
                if s.sin_pos == len {
                    s.sin_done = true;
                    return true;
                }
            }
        }
        true
    }

    fn arena_room(&self) -> usize {
        ARENA - self.arena_pos
    }

    fn begin_op(&mut self, i: usize, dict: Option<usize>) -> Option<bool> {
        let (kind, arg) = match dict {
            Some(d) if self.rng.chance(85) => {
                let ok: Vec<usize> =
                    self.ok_ddicts().into_iter().filter(|&k| self.ddicts[k].0 == d).collect();
                if !ok.is_empty() && self.rng.chance(50) {
                    (2u8, ok[self.rng.below(ok.len())])
                } else {
                    (1u8, d)
                }
            }
            _ => match self.rng.below(4) {
                0 => (1u8, self.dict_for_load()),
                1 => {
                    let ok = self.ok_ddicts();
                    if ok.is_empty() { (0, 0) } else { (2, ok[self.rng.below(ok.len())]) }
                }
                _ => (0u8, 0),
            },
        };
        self.begin_side_effects(i);
        let co = self.run(Op::Begin { i, kind, arg }, false)?;
        let ok = co[0] == Obs::Ret(0);
        self.st[i].bl_live = ok;
        self.st[i].bl_mode = 0;
        Some(ok)
    }

    fn bufferless(&mut self, i: usize) -> bool {
        if self.arena_room() < (6 << 20) {
            return true;
        }
        let start_new = !(self.st[i].bl_live && self.st[i].bl_mode == 1) || self.rng.chance(60);
        if start_new {
            if self.st[i].stream_active {
                // documented: bufferless calls mixed into a stream in progress
                self.begin_side_effects(i);
            }
            let (input, corrupt, desc) = self.pick_frame(i);
            self.note(format!("   bufferless input ctx{i}: {desc} (len {})", input.len()));
            let dict = self.pair.corpus.frames.iter().find(|f| desc.starts_with(&f.name)).and_then(|f| f.dict);
            self.set_bin(i, input);
            self.st[i].bin_pos = 0;
            self.st[i].bin_desc = corrupt_desc(corrupt, &desc);
            match self.begin_op(i, dict) {
                None => return false,
                Some(false) => return true,
                Some(true) => self.st[i].bl_mode = 1,
            }
        }
        if !self.st[i].bl_live {
            return true;
        }
        let steps = 1 + self.rng.below(400);
        for _ in 0..steps {
            if self.arena_room() < (2 << 20) {
                self.st[i].bl_live = false;
                return true;
            }
            let Some(co) = self.run(Op::NextQ { i }, false) else { return false };
            let Obs::Val(n) = co[0] else { unreachable!() };
            let Obs::Val(nit) = co[1] else { unreachable!() };
            let n = n as usize;
            let s = &self.st[i];
            let avail = self.pair.bin[i].len() - s.bin_pos;
            if n == 0 && avail == 0 {
                self.st[i].bl_live = false;
                return true;
            }
            let mut take = n;
            if (nit == 2 || nit == 3) && self.rng.chance(10) && n > 1 {
                take = 1 + self.rng.below(n); // raw blocks may be fed in parts
            }
            if self.rng.chance(2) {
                take = take.wrapping_add(self.rng.pick(&[1usize, usize::MAX])).min(avail);
            }
            if n == 0 {
                // frame finished but input remains: the caller has to begin again
                if self.rng.chance(90) {
                    let dict = self.st[i].dict_hint;
                    match self.begin_op(i, dict) {
                        None => return false,
                        Some(false) => return true,
                        Some(true) => {
                            self.st[i].bl_mode = 1;
                            continue;
                        }
                    }
                }
                // Since upstream S39 every size (0 too) is stage_wrong here;
                // before, srcSize 0 asserted and read the magic past `src`.
                take = self.rng.below(avail.min(8) + 1);
            }
            let take = take.min(avail);
            if self.rng.chance(3) {
                self.arena_pos += self.rng.pick(&[1usize, 64, 4096]);
            }
            let cap = match self.rng.below(10) {
                0 => self.rng.below(1000),
                1 => 1 << 17,
                _ => self.arena_room().min(4 << 20),
            };
            let at = self.arena_pos;
            let corrupt = !self.st[i].bin_desc.is_empty();
            self.window_shrunk = self.st[i].bin_desc == "window";
            let from = self.st[i].bin_pos;
            let Some(co) = self.run(Op::Continue { i, from, n: take, at, cap }, corrupt) else { return false };
            let Obs::Ret(rc) = co[0] else { unreachable!() };
            if ERR_isError(rc) {
                self.st[i].bl_live = false;
                return true;
            }
            self.arena_pos += rc;
            self.st[i].bin_pos += take;
        }
        true
    }

    fn blocks(&mut self, i: usize) -> bool {
        if self.arena_room() < (8 << 20) {
            return true;
        }
        let corpus = self.pair.corpus;
        let seq = &corpus.blkseqs[self.rng.below(corpus.blkseqs.len())];
        let continue_live = self.st[i].bl_live && self.st[i].bl_mode == 2 && self.rng.chance(20);
        self.note(format!("   blocks ctx{i}: {} ({} items){}", seq.name, seq.items.len(),
            if continue_live { " without begin" } else { "" }));
        if !continue_live {
            if self.st[i].stream_active {
                self.begin_side_effects(i);
            }
            match self.begin_op(i, seq.dict) {
                None => return false,
                Some(false) => return true,
                Some(true) => self.st[i].bl_mode = 2,
            }
        }
        let n = 1 + self.rng.below(seq.items.len());
        for item in &seq.items[..n] {
            if self.arena_room() < (1 << 20) {
                break;
            }
            if self.rng.chance(3) {
                self.arena_pos += self.rng.pick(&[1usize, 64, 4096]);
            }
            let at = self.arena_pos;
            match item {
                Blk::Raw(b) => {
                    self.set_oin(b.clone());
                    let Some(co) = self.run(Op::Insert { i, at, n: b.len() }, false) else { return false };
                    let Obs::Ret(rc) = co[0] else { unreachable!() };
                    if !ERR_isError(rc) {
                        self.arena_pos += b.len();
                    }
                }
                Blk::Comp(b) => {
                    let (src, corrupt) = if self.rng.chance(8) {
                        let (m, d) = mutate(&mut self.rng, b);
                        self.note(format!("   mutated block: {d}"));
                        (m, true)
                    } else {
                        (b.clone(), false)
                    };
                    self.set_oin(src);
                    let cap = match self.rng.below(12) {
                        0 => self.rng.below(2000),
                        _ => 1 << 17,
                    };
                    let Some(co) = self.run(Op::Block { i, at, cap }, corrupt) else { return false };
                    let Obs::Ret(rc) = co[0] else { unreachable!() };
                    if ERR_isError(rc) {
                        break;
                    }
                    self.arena_pos += rc;
                }
            }
        }
        true
    }
}

fn run_seed(corpus: &Corpus, seed: u64, verbose: bool) -> SeqResult {
    let mut d = Driver {
        pair: Pair::new(corpus),
        rng: Rng(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0xA5A5),
        st: Default::default(),
        ddicts: Vec::new(),
        arena_pos: 0,
        cur: 0,
        log: Vec::new(),
        steps: Vec::new(),
        verbose,
        soft: Vec::new(),
        hard: None,
        nops: 0,
        tainted: false,
        window_shrunk: false,
    };
    let nsteps = 20 + d.rng.below(150);
    for _ in 0..nsteps {
        if !d.step() {
            break;
        }
    }
    let hard = d.hard.take().map(|h| {
        if verbose {
            h
        } else {
            let tail: Vec<&String> = d.log.iter().rev().take(12).collect();
            let tail: Vec<String> = tail.into_iter().rev().cloned().collect();
            format!("{h}\n    last calls:\n      {}", tail.join("\n      "))
        }
    });
    SeqResult { steps: std::mem::take(&mut d.steps), ops: d.nops, hard, soft: std::mem::take(&mut d.soft) }
}

/// Replays `steps` on a fresh pair; returns the index of the first step
/// with a hard divergence and its description.
fn replay(corpus: &Corpus, steps: &[Step], verbose: bool, soft: bool) -> Option<(usize, Sev, String)> {
    let mut pair = Pair::new(corpus);
    for (k, st) in steps.iter().enumerate() {
        match st {
            Step::Oin(v) => pair.oin = v.clone(),
            Step::Sin(i, v) => pair.sin[*i] = v.clone(),
            Step::Bin(i, v) => pair.bin[*i] = v.clone(),
            Step::Op(op, corrupt) => {
                if !pair.valid(op) {
                    continue;
                }
                if pair.c_ub(op) {
                    break;
                }
                let co = pair.exec_c(op);
                let ro = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pair.exec_r(op))) {
                    Ok(v) => v,
                    Err(_) => vec![Obs::Panic("panic".into())],
                };
                if verbose {
                    println!(
                        "{op:?}{} -> C [{}]",
                        if *corrupt { " (corrupt)" } else { "" },
                        co.iter().map(fmt_obs).collect::<Vec<_>>().join(", ")
                    );
                }
                if let Some((sev, msg)) = classify(&co, &ro) {
                    if verbose {
                        println!("  DIFF {sev:?}: {msg}; Rust [{}]", ro.iter().map(fmt_obs).collect::<Vec<_>>().join(", "));
                    }
                    if soft || !matches!(sev, Sev::ErrCode | Sev::ErrState) {
                        // Leak the C contexts: a reduced sequence may share a
                        // DDict between copied contexts.
                        std::mem::forget(pair);
                        return Some((k, sev, msg));
                    }
                }
            }
        }
    }
    std::mem::forget(pair);
    None
}

/// Delta-debugging reduction of a diverging sequence: keeps the steps
/// needed for a hard divergence of the same severity on the same op kind.
fn minimize(corpus: &Corpus, steps: Vec<Step>) -> Vec<Step> {
    let mut soft = false;
    let first = match replay(corpus, &steps, false, false) {
        Some(x) => Some(x),
        None => {
            soft = std::env::var("DAPISEQ_SOFT").is_ok();
            replay(corpus, &steps, false, soft)
        }
    };
    let Some((k, sev, msg0)) = first else { return steps };
    let shape = |m: &str| -> String {
        let m = m.split("; C \"").next().unwrap_or(m);
        m.chars().filter(|c| !c.is_ascii_digit()).collect()
    };
    let shape0 = shape(&msg0);
    let mut cur: Vec<Step> = steps[..=k].to_vec();
    let kind = |s: &Step| if let Step::Op(op, _) = s { format!("{op:?}").split([' ', '{']).next().unwrap().to_string() } else { String::new() };
    let target = kind(&cur[k]);
    let still = |c: &[Step]| match replay(corpus, c, false, soft) {
        Some((k2, s2, m2)) => k2 == c.len() - 1 && s2 == sev && kind(&c[k2]) == target && shape(&m2) == shape0,
        None => false,
    };
    let mut chunk = cur.len() / 2;
    while chunk >= 1 {
        let mut i = 0;
        let mut changed = false;
        while i + 1 < cur.len() {
            let end = (i + chunk).min(cur.len() - 1);
            let mut cand = cur[..i].to_vec();
            cand.extend_from_slice(&cur[end..]);
            if still(&cand) {
                cur = cand;
                changed = true;
            } else {
                i = end;
            }
        }
        if !changed {
            chunk /= 2;
        }
    }
    cur
}

pub fn main(args: &[String]) -> i32 {
    std::panic::set_hook(Box::new(|info| {
        if std::env::var_os("DAPISEQ_PANIC_TRACE").is_some() {
            eprintln!("panic: {info}\n{}", std::backtrace::Backtrace::force_capture());
        }
    }));
    let t0 = std::time::Instant::now();
    let corpus: &'static Corpus = Box::leak(Box::new(build_corpus()));
    eprintln!(
        "corpus: {} frames, {} block sequences, {} dictionaries ({:.1}s)",
        corpus.frames.len(), corpus.blkseqs.len(), corpus.dicts.len(), t0.elapsed().as_secs_f64()
    );
    if args.first().map(|s| s.as_str()) == Some("-bl") {
        // `-bl <frame file> <cap> [dict index]`: begin(+dict), then feed the
        // frame through decompressContinue with dst capacity <cap>.
        let frame = std::fs::read(&args[1]).unwrap();
        let cap: usize = args[2].parse().unwrap();
        let mut steps = vec![Step::Bin(0, frame.clone())];
        steps.push(Step::Op(match args.get(3) { Some(d) => Op::Begin { i: 0, kind: 1, arg: d.parse().unwrap() }, None => Op::Begin { i: 0, kind: 0, arg: 0 } }, false));
        // header sizes: replay asks C for the sizes as it goes
        let mut pair = Pair::new(corpus);
        pair.bin[0] = frame.clone();
        let _ = pair.exec_c(&steps[1].clone().as_op());
        let mut from = 0;
        let mut at = 0;
        loop {
            let n = unsafe { cx::ZSTD_nextSrcSizeToDecompress(pair.c.d[0]) };
            if n == 0 || from + n > frame.len() { break; }
            let op = Op::Continue { i: 0, from, n, at, cap };
            let co = pair.exec_c(&op);
            steps.push(Step::Op(op, true));
            match co[0] { Obs::Ret(r) if !ERR_isError(r) => { at += r; from += n; } _ => break }
        }
        std::mem::forget(pair);
        replay(corpus, &steps, true, true);
        return 0;
    }
    if args.first().map(|s| s.as_str()) == Some("-min") {
        // `-min <seed>`: reduce the sequence to the calls that matter
        // (`DAPISEQ_SOFT=1`: also for an error-code-only difference;
        // `DAPISEQ_DUMP=dir`: write the inputs of the reduced sequence).
        let seed: u64 = args[1].parse().unwrap();
        let r = run_seed(corpus, seed, false);
        let m = minimize(corpus, r.steps);
        let ops = m.iter().filter(|s| matches!(s, Step::Op(..))).count();
        println!("minimized to {ops} calls:");
        for st in &m {
            match st {
                Step::Oin(v) => println!("  oin = {} bytes {}", v.len(), hex_head(v)),
                Step::Sin(i, v) => println!("  sin[{i}] = {} bytes {}", v.len(), hex_head(v)),
                Step::Bin(i, v) => println!("  bin[{i}] = {} bytes {}", v.len(), hex_head(v)),
                Step::Op(..) => {}
            }
        }
        replay(corpus, &m, true, std::env::var("DAPISEQ_SOFT").is_ok());
        if let Some(dir) = std::env::var_os("DAPISEQ_DUMP") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            for (k, st) in m.iter().enumerate() {
                let (name, v) = match st {
                    Step::Oin(v) => (format!("step{k}_oin.bin"), v),
                    Step::Sin(i, v) => (format!("step{k}_sin{i}.bin"), v),
                    Step::Bin(i, v) => (format!("step{k}_bin{i}.bin"), v),
                    Step::Op(..) => continue,
                };
                let _ = std::fs::write(dir.join(name), v);
            }
        }
        return 0;
    }
    if args.first().map(|s| s.as_str()) == Some("-v") {
        let seed: u64 = args[1].parse().unwrap();
        let r = run_seed(corpus, seed, true);
        println!("ops {} hard {:?}", r.ops, r.hard);
        for s in &r.soft {
            println!("soft {:?}: {}", s.0, s.1);
        }
        return r.hard.is_some() as i32;
    }
    let first: u64 = args.first().map_or(0, |s| s.parse().unwrap());
    let count: u64 = args.get(1).map_or(1000, |s| s.parse().unwrap());
    let threads: usize = args.get(2).map_or(8, |s| s.parse().unwrap());
    let next = AtomicU64::new(first);
    let ops = AtomicUsize::new(0);
    let hard = Mutex::new(Vec::<(u64, String)>::new());
    let soft = Mutex::new(std::collections::BTreeMap::<String, (usize, u64, String)>::new());
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let seed = next.fetch_add(1, Ordering::Relaxed);
                if seed >= first + count {
                    break;
                }
                if std::env::var_os("DAPISEQ_TRACE_SEED").is_some() {
                    eprintln!("seed {seed}");
                }
                let r = run_seed(corpus, seed, false);
                ops.fetch_add(r.ops, Ordering::Relaxed);
                if let Some(h) = r.hard {
                    println!("HARD seed {seed}: {h}");
                    hard.lock().unwrap().push((seed, h));
                }
                let mut sm = soft.lock().unwrap();
                for (sev, msg) in r.soft {
                    // bucket by severity + op kind + the differing observation
                    let opk = msg.split(" at op #").nth(1).and_then(|x| x.split_whitespace().nth(1)).unwrap_or("?");
                    let opk: String = opk.chars().take_while(|c| c.is_alphanumeric()).collect();
                    let what = msg.split(": ").nth(1).unwrap_or("").split(';').next().unwrap_or("");
                    let what: String = what.split(" (").next().unwrap_or("").into();
                    let key = format!("{sev:?} {opk} {}", what.replace(|c: char| c.is_ascii_digit(), ""));
                    let e = sm.entry(key).or_insert((0, seed, msg.clone()));
                    e.0 += 1;
                }
            });
        }
    });
    let hard = hard.into_inner().unwrap();
    let soft = soft.into_inner().unwrap();
    println!(
        "\n{count} sequences, {} calls, {} hard divergences, {:.0}s",
        ops.load(Ordering::Relaxed),
        hard.len(),
        t0.elapsed().as_secs_f64()
    );
    for (k, (n, seed, msg)) in &soft {
        println!("soft x{n}: {k}  (e.g. seed {seed}: {msg})");
    }
    if hard.is_empty() { 0 } else { 1 }
}

fn hex_head(v: &[u8]) -> String {
    v.iter().take(16).map(|b| format!("{b:02x}")).collect::<String>()
}

/// `DAPISEQ_MISUSE=1`: also continue streams after errors and after
/// bufferless calls without a reset (upstream: undefined state); only Rust
/// panics count then.
fn misuse() -> bool {
    static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var_os("DAPISEQ_MISUSE").is_some())
}
