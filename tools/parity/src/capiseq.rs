//! `capiseq`: random, seeded sequences of stateful compression API calls on
//! one context, run identically on a Rust `ZSTD_CCtx` and an upstream C
//! `ZSTD_CCtx`. Every return value (including error codes), every output
//! byte, stream positions and frame progression are compared, and every
//! frame either side produces must decode back to its input with both
//! decoders.
//!
//! `capiseq [start] [count] [threads]` runs seeds `start..start+count`;
//! `capiseq one <seed> [min]` replays one seed verbosely and, with `min`,
//! greedily drops calls while the first failure stays the same.
//!
//! Known, documented divergences (`docs/PARITY_STATUS.md`) are avoided by
//! the generator or the executor; each such place says which one.
#![allow(clippy::all)]

use crate::c;
use core::ffi::{c_int, c_void};
use std::cell::{Cell, RefCell};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use zstd_pure_rs::prelude::*;

// ---------------------------------------------------------------- rng
#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn new(s: u64) -> Self {
        Rng(s.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03 | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() % n as u64) as usize
        }
    }
    fn pct(&mut self, p: u32) -> bool {
        (self.next() % 100) < p as u64
    }
    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.below(v.len())]
    }
}

// ---------------------------------------------------------------- data
const WORDS: &[&str] = &[
    "the ", "zstd ", "frame ", "block ", "literal ", "match ", "offset ", "huffman ", "entropy ",
    "window ", "\n", "0123", "{\"id\":", "\"name\":", "},", "compress ", "stream ",
];

fn gen_data(r: &mut Rng, len: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(len);
    match r.below(7) {
        0 => (0..len).for_each(|_| v.push(r.next() as u8)),
        1 => {
            while v.len() < len {
                v.extend_from_slice(WORDS[r.below(WORDS.len())].as_bytes());
            }
        }
        2 => {
            while v.len() < len {
                let b = r.next() as u8;
                let n = 1 + r.below(300);
                v.extend(std::iter::repeat(b).take(n));
            }
        }
        3 => (0..len).for_each(|_| v.push(b"ACGT"[r.below(4)])),
        4 => {
            let rec: Vec<u8> = (0..(8 + r.below(200))).map(|_| r.next() as u8).collect();
            while v.len() < len {
                let mut x = rec.clone();
                for _ in 0..r.below(4) {
                    let i = r.below(x.len());
                    x[i] = r.next() as u8;
                }
                v.extend_from_slice(&x);
            }
        }
        5 => {
            while v.len() < len {
                let n = 1 + r.below(5000);
                let mut sub = gen_data(r, n.min(len - v.len()));
                v.append(&mut sub);
            }
        }
        _ => {
            let mut base = Vec::new();
            while base.len() < 3000 {
                base.extend_from_slice(WORDS[r.below(WORDS.len())].as_bytes());
            }
            while v.len() < len {
                if r.pct(50) {
                    let s = r.below(base.len());
                    let n = r.below(base.len() - s) + 1;
                    v.extend_from_slice(&base[s..s + n]);
                } else {
                    v.push(r.next() as u8);
                }
            }
        }
    }
    v.truncate(len);
    v
}

fn pick_len(r: &mut Rng, small: bool) -> usize {
    let l = match r.below(20) {
        0 => 0,
        1 => 1 + r.below(8),
        2..=6 => r.below(1000),
        7..=11 => 1000 + r.below(20000),
        12..=14 => 20000 + r.below(120000),
        15 => 131072 + r.below(3) - 1,
        16..=17 => 130000 + r.below(200000),
        18 => 1024 * (1 + r.below(64)),
        _ => 300000 + r.below(500000),
    };
    if small {
        l.min(200000)
    } else {
        l
    }
}

/// How a CDict is created (identically on both sides).
#[derive(Clone, Debug)]
enum CdKind {
    Level(i32),
    ByRef(i32),
    /// `ZSTD_createCDict_advanced(dlm, dct, ZSTD_getCParams(level, hint, dictSize) + tweak)`
    Adv { dlm: i32, dct: i32, level: i32, hint: u64, tweak: u64 },
    /// `ZSTD_createCDict_advanced2(dlm, dct, params)`
    Adv2 { dlm: i32, dct: i32, params: Vec<(i32, i32)> },
}

struct Scn {
    srcs: Vec<Vec<u8>>,
    dicts: Vec<Vec<u8>>,
    cdicts: Vec<(usize, CdKind)>,
}

fn train(r: &mut Rng) -> Vec<u8> {
    let mut samples = Vec::new();
    let mut sizes = Vec::new();
    for _ in 0..(20 + r.below(40)) {
        let l = 50 + r.below(800);
        let mut d = Vec::new();
        while d.len() < l {
            d.extend_from_slice(WORDS[r.below(WORDS.len())].as_bytes());
        }
        d.truncate(l);
        sizes.push(d.len());
        samples.extend_from_slice(&d);
    }
    let cap = 1024 + r.below(8000);
    let mut out = vec![0u8; cap];
    let n = ZDICT_trainFromBuffer(&mut out, cap, &samples, &sizes, sizes.len() as u32);
    if ERR_isError(n) {
        samples.truncate(4000);
        samples
    } else {
        out.truncate(n);
        out
    }
}

const LEVELS: &[i32] = &[-7, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 16, 17, 18, 19, 20, 22, 23, -131072, -200000];

fn gen_params(r: &mut Rng, n: usize) -> Vec<(i32, i32)> {
    (0..n)
        .map(|_| {
            let (p, vals) = PARAMS[r.below(PARAMS.len())];
            (p, r.pick(vals))
        })
        .filter(|&(p, _)| p != 1006 && p != 1007)
        .collect()
}

fn gen_scn(seed: u64, small: bool) -> Scn {
    let mut r = Rng::new(seed ^ 0xABCDEF);
    let nsrc = 2 + r.below(4);
    let srcs: Vec<Vec<u8>> = (0..nsrc)
        .map(|_| {
            let l = pick_len(&mut r, small);
            gen_data(&mut r, l)
        })
        .collect();
    let mut dicts = Vec::new();
    {
        let l = 50 + r.below(30000);
        dicts.push(gen_data(&mut r, l)); // 0: raw content
    }
    dicts.push(train(&mut r)); // 1: trained (full) dictionary
    dicts.push(vec![1, 2, 3, 4, 5, 6, 7, 8][..r.below(9)].to_vec()); // 2: tiny
    {
        // 3: dictionary magic followed by garbage
        let mut d = vec![0x37, 0xA4, 0x30, 0xEC];
        d.extend((0..r.below(300)).map(|_| r.next() as u8));
        dicts.push(d);
    }
    {
        // 4: a slice of the first source (a good prefix)
        let s = &srcs[0];
        let n = s.len().min(1 + r.below(50000));
        dicts.push(s[..n].to_vec());
    }
    {
        // 5: trained dictionary with a damaged entropy section or truncated
        let mut d = dicts[1].clone();
        if d.len() > 16 && d[..4] == [0x37, 0xA4, 0x30, 0xEC] {
            if r.pct(50) {
                let i = 8 + r.below(d.len().min(200) - 8);
                d[i] ^= 1 << r.below(8);
            } else {
                let n = 8 + r.below(d.len() - 8);
                d.truncate(n);
            }
        }
        dicts.push(d);
    }
    let nd = dicts.len();
    let cdicts = (0..4)
        .map(|_| {
            let di = r.below(nd);
            let k = match r.below(4) {
                0 => CdKind::Level(r.pick(LEVELS)),
                1 => CdKind::ByRef(r.pick(LEVELS)),
                2 => CdKind::Adv {
                    dlm: r.below(2) as i32,
                    dct: r.below(3) as i32,
                    level: r.pick(LEVELS),
                    hint: r.pick(&[0u64, u64::MAX, 100, 5000, 1 << 20]),
                    tweak: if r.pct(40) { r.next() } else { 0 },
                },
                _ => {
                    let n = r.below(5);
                    let mut params = gen_params(&mut r, n);
                    if r.pct(40) {
                        params.push((1005, 1));
                    }
                    CdKind::Adv2 { dlm: r.below(2) as i32, dct: r.below(3) as i32, params }
                }
            };
            (di, k)
        })
        .collect();
    Scn { srcs, dicts, cdicts }
}

// ---------------------------------------------------------------- ops
const UNK: u64 = u64::MAX;
const BOUND: usize = usize::MAX;

#[derive(Clone, Debug)]
enum Op {
    SetParam(i32, i32),
    /// Several parameters through a `ZSTD_CCtx_params` and
    /// `ZSTD_CCtx_setParametersUsingCCtxParams`.
    SetViaParams(Vec<(i32, i32)>),
    /// 0: setCParams, 1: setFParams, 2: setParams
    SetStruct { kind: u8, level: i32, hint: u64, tweak: u64, fp: u8 },
    Reset(i32),
    Pledged(u64),
    LoadDict(usize),
    LoadDictAdv { dict: usize, dlm: i32, dct: i32 },
    RefPrefix(usize),
    RefPrefixAdv { dict: usize, dct: i32 },
    RefCDict(usize),
    Compress2 { src: usize, cap: usize },
    CompressCCtx { src: usize, level: i32, cap: usize },
    UsingDict { src: usize, dict: usize, level: i32, cap: usize },
    UsingCDict { src: usize, cd: usize, cap: usize },
    UsingCDictAdv { src: usize, cd: usize, fp: u8, cap: usize },
    CompressAdv { src: usize, dict: usize, level: i32, tweak: u64, fp: u8, cap: usize },
    /// begin: 0 plain, 1 usingDict, 2 usingCDict, 3 advanced, 4 usingCDict_advanced
    Bufferless {
        begin: u8,
        arg: usize,
        level: i32,
        tweak: u64,
        fp: u8,
        pledged: u64,
        chunks: Vec<(usize, usize, usize, usize)>,
        block_api: bool,
    },
    Stream { src: usize, steps: Vec<(usize, usize, u8)>, grow_out: bool, fin_out: usize, old_end: bool },
    /// kind: 0 plain, 1 srcSize, 2 usingDict, 3 usingCDict, 4 advanced, 5 usingCDict_advanced
    InitCStream { kind: u8, level: i32, arg: u64, pss: u64, tweak: u64, fp: u8 },
    ResetCStream(u64),
    Copy(u64),
    Seqs { src: usize, level: i32, delims: i32, validate: i32, mutate: u64, cap: usize },
    SeqLits { src: usize, level: i32, mutate: u64, cap: usize, litcap: i64, dsize: i64 },
    GenSeqs { src: usize, frac: u8 },
}

const PARAMS: &[(i32, &[i32])] = &[
    (100, LEVELS),
    (101, &[0, 10, 11, 12, 15, 17, 18, 20, 22, 9, 32, 31, 24, 27]),
    (102, &[0, 6, 8, 12, 16, 20, 22, 5, 31, 26]),
    (103, &[0, 6, 8, 12, 16, 20, 22, 5, 31, 26]),
    (104, &[0, 1, 2, 4, 6, 9, 10, 26, 30, 31]),
    (105, &[0, 3, 4, 5, 6, 7, 2, 8]),
    (106, &[0, 1, 8, 32, 256, 999, 131072, 131073]),
    (107, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, -1]),
    (130, &[0, 1, 1339, 1340, 2048, 4096, 50000, 131072, 131073]),
    (160, &[0, 1, 2, 3, -1]),
    (161, &[0, 6, 10, 16, 20, 5, 31, 30]),
    (162, &[0, 4, 16, 64, 4096, 3, 4097]),
    (163, &[0, 1, 3, 8, 9]),
    (164, &[0, 1, 4, 7, 25, 26]),
    (200, &[0, 1, 2, -1]),
    (201, &[0, 1, 2, -1]),
    (202, &[0, 1, 2, -1]),
    // nbWorkers: single-threaded only here (-1 clamps to 0).
    (400, &[0, 0, -1]),
    (401, &[0, 1, 524288, 1048576, 1048577, -1]),
    (402, &[0, 1, 5, 9, 10, -1]),
    (500, &[0, 1, 2, -1]),
    (10, &[0, 1, 2, -1]),
    (1000, &[0, 1, 2]),
    (1001, &[0, 1, 2, 3, 4, -1]),
    (1002, &[0, 1, 2, 3, -1]),
    (1004, &[0, 1, 100, 10000, 1048576, -1, 1 << 30, i32::MAX]),
    (1005, &[0, 1, 2]),
    (1006, &[0, 1, 2]),
    (1007, &[0, 1, 2]),
    (1008, &[0, 1, 2]),
    (1009, &[0, 1, 2]),
    (1010, &[0, 1, 2, 3]),
    (1011, &[0, 1, 2, 3]),
    (1012, &[0, 1]),
    (1013, &[0, 1, 2, 3]),
    (1014, &[0, 1]),
    (1015, &[0, 1023, 1024, 4096, 65536, 131072, 131073]),
    (1016, &[0, 1, 2, 3]),
    (1017, &[0, 1, 2, 3, 6, 7]),
];

fn rparam(p: c_int) -> ZSTD_cParameter {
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

fn gen_cap(r: &mut Rng) -> usize {
    match r.below(10) {
        0 => r.below(20),
        1 => r.below(3000),
        _ => BOUND,
    }
}

fn gen_ops(seed: u64, scn: &Scn) -> Vec<Op> {
    let mut r = Rng::new(seed);
    let n = 3 + r.below(40);
    let ns = scn.srcs.len();
    let nd = scn.dicts.len();
    let ncd = scn.cdicts.len();
    let mut ops = Vec::new();
    let dictarg = |r: &mut Rng| if r.pct(8) { usize::MAX } else { r.below(nd) };
    for _ in 0..n {
        let op = match r.below(110) {
            0..=27 => {
                let (p, vals) = PARAMS[r.below(PARAMS.len())];
                let v = if r.pct(4) && p != 400 { (r.next() as i32) >> r.below(31) } else { r.pick(vals) };
                Op::SetParam(p, v)
            }
            28..=29 => {
                let k = 1 + r.below(5);
                Op::SetViaParams(gen_params(&mut r, k))
            }
            30..=31 => Op::SetStruct {
                kind: r.below(3) as u8,
                level: r.pick(LEVELS),
                hint: r.pick(&[0u64, UNK, 1000, 1 << 20]),
                tweak: if r.pct(40) { r.next() } else { 0 },
                fp: r.next() as u8,
            },
            32..=37 => Op::Reset(r.pick(&[1, 2, 3, 3, 0, 4])),
            38..=41 => {
                let s = &scn.srcs[r.below(ns)];
                let v = match r.below(6) {
                    0 => UNK,
                    1 => 0,
                    2 => s.len() as u64 + 1,
                    3 => (s.len() as u64).saturating_sub(1),
                    _ => s.len() as u64,
                };
                Op::Pledged(v)
            }
            42..=44 => Op::LoadDict(dictarg(&mut r)),
            45..=46 => Op::LoadDictAdv { dict: dictarg(&mut r), dlm: r.below(2) as i32, dct: r.below(3) as i32 },
            47..=48 => Op::RefPrefix(dictarg(&mut r)),
            49 => Op::RefPrefixAdv { dict: dictarg(&mut r), dct: r.below(3) as i32 },
            50..=53 => Op::RefCDict(r.below(ncd)),
            54..=62 => Op::Compress2 { src: r.below(ns), cap: gen_cap(&mut r) },
            63..=64 => Op::CompressCCtx { src: r.below(ns), level: r.pick(LEVELS), cap: gen_cap(&mut r) },
            65..=66 => Op::UsingDict { src: r.below(ns), dict: dictarg(&mut r), level: r.pick(LEVELS), cap: gen_cap(&mut r) },
            67..=68 => Op::UsingCDict { src: r.below(ns), cd: r.below(ncd), cap: gen_cap(&mut r) },
            69 => Op::UsingCDictAdv { src: r.below(ns), cd: r.below(ncd), fp: r.next() as u8, cap: gen_cap(&mut r) },
            70 => Op::CompressAdv {
                src: r.below(ns),
                dict: dictarg(&mut r),
                level: r.pick(LEVELS),
                tweak: if r.pct(40) { r.next() } else { 0 },
                fp: r.next() as u8,
                cap: gen_cap(&mut r),
            },
            71..=78 => {
                let nchunks = 1 + r.below(6);
                let mut chunks = Vec::new();
                let mut si = r.below(ns);
                let mut off = 0usize;
                let mut maxend = vec![0usize; ns];
                for _ in 0..nchunks {
                    let (b, mut o) = if r.pct(20) {
                        let b = r.below(ns);
                        (b, r.below(scn.srcs[b].len() + 1))
                    } else {
                        (si, off)
                    };
                    // Documented: input overlapping earlier input in memory
                    // (upstream drops the overwritten history).
                    if o < maxend[b] {
                        o = maxend[b];
                    }
                    si = b;
                    let avail = scn.srcs[b].len() - o.min(scn.srcs[b].len());
                    let len = if r.pct(50) { r.below(avail.min(140000) + 1) } else { r.below(avail.min(5000) + 1) };
                    off = o + len;
                    if len > 0 {
                        maxend[b] = maxend[b].max(off);
                    }
                    chunks.push((b, o, len, if r.pct(85) { BOUND } else { r.below(2000) }));
                }
                let total: usize = chunks.iter().map(|c| c.2).sum();
                let block_api = r.pct(10);
                // Upstream: ZSTD_compressBlock with more input than the
                // pledged size sizes its buffers for the pledged size and
                // crashes (NULL write in ZSTD_compressBlock_opt2): not compared.
                let pledged = if block_api {
                    r.pick(&[UNK, total as u64])
                } else {
                    r.pick(&[UNK, 0, total as u64, total as u64 + 1, (total as u64).saturating_sub(1)])
                };
                Op::Bufferless {
                    begin: r.below(5) as u8,
                    arg: r.below(nd.max(ncd) + 1),
                    level: r.pick(LEVELS),
                    tweak: if r.pct(40) { r.next() } else { 0 },
                    fp: r.next() as u8,
                    pledged,
                    chunks,
                    block_api,
                }
            }
            79..=93 => {
                let si = r.below(ns);
                let len = scn.srcs[si].len();
                let nsteps = 1 + r.below(12);
                let steps = (0..nsteps)
                    .map(|_| {
                        let ia = match r.below(4) {
                            0 => 0,
                            1 => r.below(64),
                            2 => r.below(len / 3 + 1),
                            _ => r.below(140000),
                        };
                        let oa = match r.below(5) {
                            0 => 0,
                            1 => r.below(16),
                            2 => r.below(2000),
                            3 => 1 + r.below(3),
                            _ => 1 << 17,
                        };
                        let d = if r.pct(15) { 3 + r.below(3) as u8 } else { r.pick(&[0u8, 0, 0, 1, 1, 2]) };
                        (ia, oa, d)
                    })
                    .collect();
                Op::Stream {
                    src: si,
                    steps,
                    grow_out: r.pct(60),
                    fin_out: r.pick(&[1usize, 7, 100, 4096, 1 << 17]),
                    old_end: r.pct(20),
                }
            }
            94..=97 => {
                let kind = r.below(6) as u8;
                let s = &scn.srcs[r.below(ns)];
                let arg = match kind {
                    2 | 4 => dictarg(&mut r) as u64,
                    3 | 5 => r.below(ncd) as u64,
                    _ => 0,
                };
                Op::InitCStream {
                    kind,
                    level: r.pick(LEVELS),
                    arg,
                    pss: r.pick(&[0, s.len() as u64, s.len() as u64 + 1, UNK]),
                    tweak: if r.pct(40) { r.next() } else { 0 },
                    fp: r.next() as u8,
                }
            }
            98 => Op::ResetCStream(r.pick(&[0, UNK, scn.srcs[0].len() as u64])),
            99..=100 => Op::Copy(r.pick(&[0, UNK, scn.srcs[0].len() as u64, 1])),
            101..=103 => Op::Seqs {
                src: r.below(ns),
                level: r.pick(&[1, 3, 5, 9, 16, 19, -1]),
                delims: r.pick(&[0, 1]),
                validate: r.pick(&[0, 1]),
                mutate: if r.pct(30) { r.next() | 1 } else { 0 },
                cap: {
                    let c = gen_cap(&mut r);
                    if c == BOUND {
                        c
                    } else {
                        c.max(18)
                    }
                },
            },
            104..=106 => Op::SeqLits {
                src: r.below(ns),
                level: r.pick(&[1, 3, 5, 9, 16, 19, -1]),
                mutate: if r.pct(30) { r.next() | 1 } else { 0 },
                cap: {
                    let c = gen_cap(&mut r);
                    if c == BOUND {
                        c
                    } else {
                        c.max(18)
                    }
                },
                litcap: r.pick(&[8, 8, 8, 0, 3, -1]),
                dsize: r.pick(&[0, 0, 0, 0, 1, -1]),
            },
            _ => {
                // Upstream leaves the context collecting into the caller's
                // (by then freed) array (documented divergence): last call.
                ops.push(Op::GenSeqs { src: r.below(ns), frac: r.pick(&[0u8, 1, 2]) });
                break;
            }
        };
        ops.push(op);
    }
    ops
}

// ---------------------------------------------------------------- structs
fn tweak_cp(cp: &mut c::ZSTD_compressionParameters, t: u64) {
    if t == 0 {
        return;
    }
    let mut r = Rng::new(t);
    for _ in 0..1 + r.below(2) {
        match r.below(7) {
            0 => cp.windowLog = r.pick(&[10, 11, 17, 24, 27, 31, 9, 32]),
            1 => cp.chainLog = r.pick(&[6, 7, 12, 20, 24, 5, 31]),
            2 => cp.hashLog = r.pick(&[6, 7, 12, 20, 24, 5, 31]),
            3 => cp.searchLog = r.pick(&[1, 2, 5, 10, 26, 0, 31]),
            4 => cp.minMatch = r.pick(&[3, 4, 5, 6, 7, 2, 8]),
            5 => cp.targetLength = r.pick(&[0, 1, 16, 999, 131072, 131073]),
            _ => cp.strategy = r.pick(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 10]),
        }
    }
}

fn c_cp(level: i32, hint: u64, dict_size: usize, tweak: u64) -> c::ZSTD_compressionParameters {
    let mut cp = unsafe { c::ZSTD_getCParams(level, hint, dict_size) };
    let r = ZSTD_getCParams(level, hint, dict_size);
    assert_eq!(
        (cp.windowLog, cp.chainLog, cp.hashLog, cp.searchLog, cp.minMatch, cp.targetLength, cp.strategy as u32),
        (r.windowLog, r.chainLog, r.hashLog, r.searchLog, r.minMatch, r.targetLength, r.strategy),
        "ZSTD_getCParams({level}, {hint}, {dict_size})"
    );
    tweak_cp(&mut cp, tweak);
    cp
}

fn r_cp(cp: &c::ZSTD_compressionParameters) -> ZSTD_compressionParameters {
    ZSTD_compressionParameters {
        windowLog: cp.windowLog,
        chainLog: cp.chainLog,
        hashLog: cp.hashLog,
        searchLog: cp.searchLog,
        minMatch: cp.minMatch,
        targetLength: cp.targetLength,
        strategy: cp.strategy as u32,
    }
}

fn c_fp(fp: u8) -> c::ZSTD_frameParameters {
    c::ZSTD_frameParameters {
        contentSizeFlag: (fp & 1 == 0) as c_int,
        checksumFlag: (fp >> 1 & 1) as c_int,
        noDictIDFlag: (fp >> 2 & 1) as c_int,
    }
}

fn r_fp(fp: u8) -> ZSTD_FrameParameters {
    let c = c_fp(fp);
    ZSTD_FrameParameters {
        contentSizeFlag: c.contentSizeFlag as u32,
        checksumFlag: c.checksumFlag as u32,
        noDictIDFlag: c.noDictIDFlag as u32,
    }
}

fn r_params(cp: &c::ZSTD_compressionParameters, fp: u8) -> ZSTD_parameters {
    ZSTD_parameters { cParams: r_cp(cp), fParams: r_fp(fp) }
}

fn c_params(cp: &c::ZSTD_compressionParameters, fp: u8) -> c::ZSTD_parameters {
    c::ZSTD_parameters { cParams: *cp, fParams: c_fp(fp) }
}

fn r_dlm(v: i32) -> ZSTD_dictLoadMethod_e {
    if v == 0 {
        ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy
    } else {
        ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef
    }
}

fn r_dct(v: i32) -> ZSTD_dictContentType_e {
    match v {
        0 => ZSTD_dictContentType_e::ZSTD_dct_auto,
        1 => ZSTD_dictContentType_e::ZSTD_dct_rawContent,
        _ => ZSTD_dictContentType_e::ZSTD_dct_fullDict,
    }
}

const NOMEM: c::ZSTD_customMem = c::ZSTD_customMem {
    customAlloc: core::ptr::null(),
    customFree: core::ptr::null(),
    opaque: core::ptr::null(),
};

// ---------------------------------------------------------------- exec
thread_local! { static PANIC_MSG: RefCell<String> = RefCell::new(String::new()); }

macro_rules! rc {
    ($e:expr) => {
        match catch_unwind(AssertUnwindSafe(|| $e)) {
            Ok(v) => v,
            Err(_) => {
                let m = PANIC_MSG.with(|p| p.borrow().clone());
                return Err(format!("RUST PANIC: {}", m));
            }
        }
    };
}

fn ename(x: usize) -> String {
    if ERR_isError(x) {
        format!("ERR({})", ERR_getErrorName(x))
    } else {
        format!("{}", x)
    }
}

fn cmpv(what: &str, r: usize, c: usize) -> Result<(), String> {
    if r != c {
        Err(format!("{}: rust={} c={} (c name {})", what, ename(r), ename(c), c::err_name(c)))
    } else {
        Ok(())
    }
}

fn cmpb(what: &str, r: &[u8], c: &[u8]) -> Result<(), String> {
    if r != c {
        let first = r.iter().zip(c).position(|(a, b)| a != b).unwrap_or(r.len().min(c.len()));
        Err(format!("{}: BYTES DIFFER rlen={} clen={} first diff at {}", what, r.len(), c.len(), first))
    } else {
        Ok(())
    }
}

fn eff_cap(cap: usize, len: usize) -> usize {
    if cap == BOUND {
        ZSTD_compressBound(len)
    } else {
        cap
    }
}

/// Dictionary candidates for decoding: (dict index or none, dct).
fn candidates(dicts: &[Vec<u8>], hint: Option<(usize, i32)>) -> Vec<(Option<usize>, i32)> {
    let mut v = Vec::new();
    if let Some((d, t)) = hint {
        v.push((Some(d), if t == 1 { 1 } else { 0 }));
    }
    v.push((None, 0));
    for i in 0..dicts.len() {
        v.push((Some(i), 0));
        v.push((Some(i), 1));
    }
    v
}

fn c_decode(frame: &[u8], fmt: i32, dict: Option<&[u8]>, dct: i32, cap: usize) -> Option<Vec<u8>> {
    unsafe {
        let dctx = c::ZSTD_createDCtx();
        c::ZSTD_DCtx_setParameter(dctx, 1000, fmt);
        c::ZSTD_DCtx_setParameter(dctx, 100, 31);
        if let Some(d) = dict {
            if c::is_error(c::ZSTD_DCtx_loadDictionary_advanced(dctx, d.as_ptr() as _, d.len(), 0, dct)) {
                c::ZSTD_freeDCtx(dctx);
                return None;
            }
        }
        let mut out = vec![0u8; cap];
        let n = c::ZSTD_decompressDCtx(dctx, out.as_mut_ptr() as _, cap, frame.as_ptr() as _, frame.len());
        c::ZSTD_freeDCtx(dctx);
        if c::is_error(n) {
            return None;
        }
        out.truncate(n);
        Some(out)
    }
}

fn r_decode(frame: &[u8], fmt: i32, dict: Option<&[u8]>, dct: i32, cap: usize) -> Result<Option<Vec<u8>>, String> {
    let mut dctx = ZSTD_createDCtx();
    ZSTD_DCtx_setFormat(
        &mut dctx,
        if fmt == 0 { ZSTD_format_e::ZSTD_f_zstd1 } else { ZSTD_format_e::ZSTD_f_zstd1_magicless },
    );
    ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_windowLogMax, 31);
    if let Some(d) = dict {
        let e = rc!(ZSTD_DCtx_loadDictionary_advanced(&mut dctx, d, ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy, r_dct(dct)));
        if ERR_isError(e) {
            return Ok(None);
        }
    }
    let mut out = vec![0u8; cap];
    let n = rc!(ZSTD_decompressDCtx(&mut dctx, &mut out, frame));
    if ERR_isError(n) {
        return Ok(None);
    }
    out.truncate(n);
    Ok(Some(out))
}

/// The frame must decode to `expect` with both decoders (with one of the
/// scenario dictionaries, or none).
fn check_decodes(what: &str, frame: &[u8], expect: &[u8], dicts: &[Vec<u8>], hint: Option<(usize, i32)>) -> Result<(), String> {
    if std::env::var("CAPISEQ_NODECODE").is_ok() {
        return Ok(());
    }
    let cap = expect.len() + 1;
    for fmt in [0, 1] {
        // A frame of the other format fails on its first bytes.
        if fmt == 0 && frame.len() >= 4 && frame[..4] != [0x28, 0xB5, 0x2F, 0xFD] {
            continue;
        }
        for (d, dct) in candidates(dicts, hint) {
            let dict = d.map(|i| &dicts[i][..]);
            if c_decode(frame, fmt, dict, dct, cap).as_deref() == Some(expect) {
                return match r_decode(frame, fmt, dict, dct, cap)? {
                    Some(v) if v == expect => Ok(()),
                    _ => Err(format!("{}: frame decodes with the C decoder (fmt {} dict {:?}/{}) but not with Rust's", what, fmt, d, dct)),
                };
            }
        }
    }
    if what.starts_with("compressSequences") {
        // External sequences (validation off) may break the window limit;
        // the frame is upstream's too (bytes compared), and no C decoding
        // was found either.
        return Ok(());
    }
    Err(format!("{}: FRAME DOES NOT DECODE ({} bytes, src {} bytes)", what, frame.len(), expect.len()))
}

struct Ctx {
    r: Box<ZSTD_CCtx>,
    c: *mut c::CCtx,
}

fn gen_seqs_both(src: &[u8], level: i32) -> Result<Option<Vec<ZSTD_Sequence>>, String> {
    let mut z = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut z, ZSTD_cParameter::ZSTD_c_compressionLevel, level);
    let bound = ZSTD_sequenceBound(src.len());
    let mut out = vec![ZSTD_Sequence::default(); bound];
    let n = rc!(ZSTD_generateSequences(&mut z, &mut out, src));
    let mut cout = vec![c::ZSTD_Sequence::default(); bound];
    let cn = unsafe {
        let cz = c::ZSTD_createCCtx();
        c::ZSTD_CCtx_setParameter(cz, 100, level);
        let cn = c::ZSTD_generateSequences(cz, cout.as_mut_ptr(), bound, src.as_ptr() as _, src.len());
        c::ZSTD_freeCCtx(cz);
        cn
    };
    cmpv("aux generateSequences", n, cn)?;
    if ERR_isError(n) {
        return Ok(None);
    }
    out.truncate(n);
    if to_c(&out)[..] != cout[..n] {
        return Err("aux generateSequences: sequences differ".into());
    }
    Ok(Some(out))
}

fn mutate_seqs(seqs: &mut Vec<ZSTD_Sequence>, m: u64, allow_len: bool) {
    let mut r = Rng::new(m);
    for _ in 0..(1 + r.below(3)) {
        if seqs.is_empty() {
            return;
        }
        let i = r.below(seqs.len());
        if seqs[i].matchLength == 0 {
            continue;
        }
        match r.below(if allow_len { 6 } else { 2 }) {
            0 => seqs[i].offset = 1 + r.below(1 << 20) as u32,
            1 => seqs[i].offset = seqs[i].offset.saturating_add(1 + r.below(100) as u32),
            2 => seqs[i].litLength = seqs[i].litLength.saturating_add(1),
            3 => {
                if seqs[i].matchLength > 3 {
                    seqs[i].matchLength -= 1
                } else {
                    seqs[i].matchLength += 1
                }
            }
            4 => {
                seqs.remove(i);
            }
            _ => seqs[i].rep = r.below(4) as u32,
        }
    }
}

fn to_c(s: &[ZSTD_Sequence]) -> Vec<c::ZSTD_Sequence> {
    s.iter()
        .map(|a| c::ZSTD_Sequence { offset: a.offset, litLength: a.litLength, matchLength: a.matchLength, rep: a.rep })
        .collect()
}

fn rend(d: u8) -> ZSTD_EndDirective {
    match d {
        0 => ZSTD_EndDirective::ZSTD_e_continue,
        1 => ZSTD_EndDirective::ZSTD_e_flush,
        _ => ZSTD_EndDirective::ZSTD_e_end,
    }
}

fn rreset(k: i32) -> Option<ZSTD_ResetDirective> {
    match k {
        1 => Some(ZSTD_ResetDirective::ZSTD_reset_session_only),
        2 => Some(ZSTD_ResetDirective::ZSTD_reset_parameters),
        3 => Some(ZSTD_ResetDirective::ZSTD_reset_session_and_parameters),
        _ => None,
    }
}

fn mk_rcdict(scn: &Scn, di: usize, k: &CdKind) -> Result<(Option<Box<ZSTD_CDict>>, *mut c::CDict), String> {
    let d = &scn.dicts[di];
    Ok(match k {
        CdKind::Level(l) => (rc!(ZSTD_createCDict(d, *l)), unsafe { c::ZSTD_createCDict(d.as_ptr() as _, d.len(), *l) }),
        CdKind::ByRef(l) => (rc!(ZSTD_createCDict_byReference(d, *l)), unsafe {
            c::ZSTD_createCDict_byReference(d.as_ptr() as _, d.len(), *l)
        }),
        CdKind::Adv { dlm, dct, level, hint, tweak } => {
            let cp = c_cp(*level, *hint, d.len(), *tweak);
            let r = rc!(ZSTD_createCDict_advanced(d, r_dlm(*dlm), r_dct(*dct), r_cp(&cp)));
            if ERR_isError(ZSTD_checkCParams(r_cp(&cp))) {
                // Invalid cParams: upstream asserts (UB without asserts);
                // Rust adjusts or rejects (documented). Not compared.
                return Ok((None, core::ptr::null_mut()));
            }
            (r, unsafe { c::ZSTD_createCDict_advanced(d.as_ptr() as _, d.len(), *dlm, *dct, cp, NOMEM) })
        }
        CdKind::Adv2 { dlm, dct, params } => {
            let mut rp = ZSTD_createCCtxParams().unwrap();
            let cp = unsafe { c::ZSTD_createCCtxParams() };
            for &(p, v) in params {
                let a = rc!(ZSTD_CCtxParams_setParameter(&mut rp, rparam(p), v));
                let b = unsafe { c::ZSTD_CCtxParams_setParameter(cp, p, v) };
                cmpv(&format!("CCtxParams_setParameter({p}, {v})"), a, b)?;
            }
            let r = rc!(ZSTD_createCDict_advanced2(d, r_dlm(*dlm), r_dct(*dct), &rp));
            let c = unsafe { c::ZSTD_createCDict_advanced2(d.as_ptr() as _, d.len(), *dlm, *dct, cp, NOMEM) };
            unsafe { c::ZSTD_freeCCtxParams(cp) };
            (r, c)
        }
    })
}

fn run(scn: &Scn, ops: &[Op], verbose: bool) -> Result<(), String> {
    let mut rcd: Vec<Option<Box<ZSTD_CDict>>> = Vec::new();
    let mut ccd: Vec<*mut c::CDict> = Vec::new();
    let mut res = Ok(());
    if verbose {
        eprintln!("srcs {:?} dicts {:?}", scn.srcs.iter().map(|s| s.len()).collect::<Vec<_>>(), scn.dicts.iter().map(|s| s.len()).collect::<Vec<_>>());
        eprintln!("cdicts {:?}", scn.cdicts);
    }
    for (i, (di, k)) in scn.cdicts.iter().enumerate() {
        match mk_rcdict(scn, *di, k) {
            Ok((r, c)) => {
                if r.is_some() != !c.is_null() {
                    res = Err(format!("cdict {i} create(dict{di} {:?}) rust={} c={}", k, r.is_some(), !c.is_null()));
                }
                if let (Some(a), false) = (&r, c.is_null()) {
                    let ra = rc!(ZSTD_getDictID_fromCDict(a));
                    let ca = unsafe { c::ZSTD_getDictID_fromCDict(c) };
                    if ra != ca {
                        res = Err(format!("cdict {i} dictID rust={ra} c={ca}"));
                    }
                }
                rcd.push(r);
                ccd.push(c);
            }
            Err(e) => {
                res = Err(format!("cdict {i} creation: {e}"));
                rcd.push(None);
                ccd.push(core::ptr::null_mut());
            }
        }
    }
    if res.is_ok() {
        let mut x = Ctx { r: ZSTD_createCCtx().unwrap(), c: unsafe { c::ZSTD_createCCtx() } };
        res = run_ops(scn, ops, &mut x, &rcd, &ccd, verbose);
        unsafe { c::ZSTD_freeCCtx(x.c) };
    }
    for p in ccd {
        if !p.is_null() {
            unsafe { c::ZSTD_freeCDict(p) };
        }
    }
    res
}

fn getp(x: &Ctx, p: i32) -> i32 {
    let mut v = 0;
    ZSTD_CCtx_getParameter(&x.r, rparam(p), &mut v);
    v
}

fn run_ops(
    scn: &Scn,
    ops: &[Op],
    x: &mut Ctx,
    rcd: &[Option<Box<ZSTD_CDict>>],
    ccd: &[*mut c::CDict],
    verbose: bool,
) -> Result<(), String> {
    let empty: Vec<u8> = Vec::new();
    let dict = |i: usize| -> &Vec<u8> {
        if i == usize::MAX {
            &empty
        } else {
            &scn.dicts[i % scn.dicts.len()]
        }
    };
    // A stream (or failed compress2) left mid-frame: a one-shot or
    // bufferless call then abandons it in Rust and resumes it upstream
    // (documented); reset the session first on both sides.
    let dirty = Cell::new(false);
    // Documented: ZSTD_generateSequences switches collection off after the call.
    let seqdirty = Cell::new(false);
    // A failed ZSTD_compress2 leaves upstream's applied parameters in
    // stable-input mode: a later flushStream / endStream re-reads the
    // failed call's input (documented); call compressStream2 instead
    // until the next stream call (a successful one-shot call would also
    // reset them, a failed one not).
    let c2fail = Cell::new(false);
    // Upstream keeps stable input it pretended to consume across a session
    // reset and later reads it relative to the next caller buffer (out of
    // bounds; documented). After an unfinished stable-input stream the
    // sequence ends.
    let poisoned = Cell::new(false);
    // Dictionary hint for decoding (dict index, dct) of the context's
    // sticky dictionary.
    let hint: Cell<Option<(usize, i32)>> = Cell::new(None);
    let cd_hint = |i: usize| -> Option<(usize, i32)> {
        let (di, k) = &scn.cdicts[i];
        let dct = match k {
            CdKind::Adv { dct, .. } | CdKind::Adv2 { dct, .. } => *dct,
            _ => 0,
        };
        Some((*di, dct))
    };
    for (oi, op) in ops.iter().enumerate() {
        if poisoned.get() {
            break;
        }
        if verbose {
            eprintln!("op {}: {:?}", oi, op);
        }
        if let Op::Stream { .. } = op {
            if seqdirty.get() || dirty.get() {
                // A frame left unfinished by an earlier call would be
                // continued with this input; start a new one.
                if verbose {
                    eprintln!("  (implicit session reset after seqs)");
                }
                ZSTD_CCtx_reset(&mut x.r, ZSTD_ResetDirective::ZSTD_reset_session_only);
                unsafe { c::ZSTD_CCtx_reset(x.c, 1) };
            }
        }
        // An InitCStream with a CDict that failed to create is not run.
        let noop = matches!(op, Op::InitCStream { kind: 3 | 5, arg, .. } if rcd[*arg as usize].is_none());
        match op {
            _ if noop => {}
            Op::Compress2 { .. } | Op::InitCStream { .. } | Op::ResetCStream(_) | Op::Stream { .. } => seqdirty.set(false),
            Op::Reset(k) if *k != 2 => seqdirty.set(false),
            _ => {}
        }
        match op {
            _ if noop => {}
            Op::Compress2 { .. } | Op::InitCStream { .. } | Op::ResetCStream(_) | Op::GenSeqs { .. } => dirty.set(false),
            Op::Reset(k) if *k == 1 || *k == 3 => dirty.set(false),
            Op::CompressCCtx { .. }
            | Op::UsingDict { .. }
            | Op::UsingCDict { .. }
            | Op::UsingCDictAdv { .. }
            | Op::CompressAdv { .. }
            | Op::Bufferless { .. }
            | Op::Copy(_)
            | Op::Seqs { .. }
            | Op::SeqLits { .. }
                if dirty.get() =>
            {
                if verbose {
                    eprintln!("  (implicit session reset)");
                }
                ZSTD_CCtx_reset(&mut x.r, ZSTD_ResetDirective::ZSTD_reset_session_only);
                unsafe { c::ZSTD_CCtx_reset(x.c, 1) };
                dirty.set(false);
            }
            _ => {}
        }
        let tag = |s: &str| {
            let d = format!("{:?}", op);
            format!("op#{} {} [{}]", oi, s, &d[..d.len().min(200)])
        };
        let res: Result<(), String> = (|| {
            match op {
                Op::SetParam(p, v) => {
                    let r = rc!(ZSTD_CCtx_setParameter(&mut x.r, rparam(*p), *v));
                    let c = unsafe { c::ZSTD_CCtx_setParameter(x.c, *p, *v) };
                    cmpv("setParameter", r, c)?;
                    let (mut rv, mut cv) = (0i32, 0i32);
                    let r = rc!(ZSTD_CCtx_getParameter(&x.r, rparam(*p), &mut rv));
                    let c = unsafe { c::ZSTD_CCtx_getParameter(x.c, *p, &mut cv) };
                    cmpv("getParameter", r, c)?;
                    if rv != cv {
                        return Err(format!("getParameter value rust={} c={}", rv, cv));
                    }
                }
                Op::SetViaParams(ps) => {
                    let mut rp = ZSTD_createCCtxParams().unwrap();
                    let cp = unsafe { c::ZSTD_createCCtxParams() };
                    let mut out = Ok(());
                    for &(p, v) in ps {
                        let a = rc!(ZSTD_CCtxParams_setParameter(&mut rp, rparam(p), v));
                        let b = unsafe { c::ZSTD_CCtxParams_setParameter(cp, p, v) };
                        if out.is_ok() {
                            out = cmpv(&format!("CCtxParams_setParameter({p},{v})"), a, b);
                        }
                    }
                    let a = rc!(ZSTD_CCtx_setParametersUsingCCtxParams(&mut x.r, &rp));
                    let b = unsafe { c::ZSTD_CCtx_setParametersUsingCCtxParams(x.c, cp) };
                    unsafe { c::ZSTD_freeCCtxParams(cp) };
                    out?;
                    cmpv("setParametersUsingCCtxParams", a, b)?;
                }
                Op::SetStruct { kind, level, hint: h, tweak, fp } => {
                    let cp = c_cp(*level, *h, 0, *tweak);
                    let (a, b) = match kind {
                        0 => (rc!(ZSTD_CCtx_setCParams(&mut x.r, r_cp(&cp))), unsafe { c::ZSTD_CCtx_setCParams(x.c, cp) }),
                        1 => (rc!(ZSTD_CCtx_setFParams(&mut x.r, r_fp(*fp))), unsafe { c::ZSTD_CCtx_setFParams(x.c, c_fp(*fp)) }),
                        _ => (rc!(ZSTD_CCtx_setParams(&mut x.r, r_params(&cp, *fp))), unsafe {
                            c::ZSTD_CCtx_setParams(x.c, c_params(&cp, *fp))
                        }),
                    };
                    cmpv("setCParams/FParams/Params", a, b)?;
                    for p in [101, 102, 103, 104, 105, 106, 107, 200, 201, 202] {
                        let (mut rv, mut cv) = (0i32, 0i32);
                        ZSTD_CCtx_getParameter(&x.r, rparam(p), &mut rv);
                        unsafe { c::ZSTD_CCtx_getParameter(x.c, p, &mut cv) };
                        if rv != cv {
                            return Err(format!("after set*Params: getParameter({p}) rust={rv} c={cv}"));
                        }
                    }
                }
                Op::Reset(k) => {
                    let r = match rreset(*k) {
                        Some(d) => rc!(ZSTD_CCtx_reset(&mut x.r, d)),
                        None => return Ok(()), // invalid directive: not expressible in Rust
                    };
                    let c = unsafe { c::ZSTD_CCtx_reset(x.c, *k) };
                    cmpv("reset", r, c)?;
                    if *k >= 2 && !ERR_isError(r) {
                        hint.set(None);
                    }
                }
                Op::Pledged(v) => {
                    let r = rc!(ZSTD_CCtx_setPledgedSrcSize(&mut x.r, *v));
                    let c = unsafe { c::ZSTD_CCtx_setPledgedSrcSize(x.c, *v) };
                    cmpv("setPledgedSrcSize", r, c)?;
                }
                Op::LoadDict(i) => {
                    let d = dict(*i);
                    let r = rc!(ZSTD_CCtx_loadDictionary(&mut x.r, d));
                    let c = unsafe { c::ZSTD_CCtx_loadDictionary(x.c, d.as_ptr() as _, d.len()) };
                    cmpv("loadDictionary", r, c)?;
                    if !ERR_isError(r) && *i != usize::MAX {
                        hint.set(Some((*i, 0)));
                    }
                }
                Op::LoadDictAdv { dict: i, dlm, dct } => {
                    let d = dict(*i);
                    let r = rc!(ZSTD_CCtx_loadDictionary_advanced(&mut x.r, d, r_dlm(*dlm), r_dct(*dct)));
                    let c = unsafe { c::ZSTD_CCtx_loadDictionary_advanced(x.c, d.as_ptr() as _, d.len(), *dlm, *dct) };
                    cmpv("loadDictionary_advanced", r, c)?;
                    if !ERR_isError(r) && *i != usize::MAX {
                        hint.set(Some((*i, *dct)));
                    }
                }
                Op::RefPrefix(i) => {
                    let d = dict(*i);
                    let r = rc!(ZSTD_CCtx_refPrefix(&mut x.r, d));
                    let c = unsafe { c::ZSTD_CCtx_refPrefix(x.c, d.as_ptr() as _, d.len()) };
                    cmpv("refPrefix", r, c)?;
                    if !ERR_isError(r) && *i != usize::MAX {
                        hint.set(Some((*i, 1)));
                    }
                }
                Op::RefPrefixAdv { dict: i, dct } => {
                    let d = dict(*i);
                    let r = rc!(ZSTD_CCtx_refPrefix_advanced(&mut x.r, d, r_dct(*dct)));
                    let c = unsafe { c::ZSTD_CCtx_refPrefix_advanced(x.c, d.as_ptr() as _, d.len(), *dct) };
                    cmpv("refPrefix_advanced", r, c)?;
                    if !ERR_isError(r) && *i != usize::MAX {
                        hint.set(Some((*i, if *dct == 0 { 1 } else { *dct })));
                    }
                }
                Op::RefCDict(i) => {
                    if let Some(cd) = &rcd[*i] {
                        let r = rc!(ZSTD_CCtx_refCDict(&mut x.r, cd));
                        let c = unsafe { c::ZSTD_CCtx_refCDict(x.c, ccd[*i]) };
                        cmpv("refCDict", r, c)?;
                        if !ERR_isError(r) {
                            hint.set(cd_hint(*i));
                        }
                    }
                }
                Op::Compress2 { src, cap } => {
                    let s = &scn.srcs[*src];
                    // Upstream bug: with targetCBlockSize, a small dst lets
                    // ZSTD_compressSubBlock_literal write the Huffman
                    // description past dstCapacity (heap overflow).
                    let cap = if getp(x, 130) != 0 { BOUND } else { *cap };
                    let cap = eff_cap(cap, s.len());
                    let mut rb = vec![0u8; cap];
                    let mut cb = vec![0u8; cap];
                    let r = rc!(ZSTD_compress2(&mut x.r, &mut rb, s));
                    let c = unsafe { c::ZSTD_compress2(x.c, cb.as_mut_ptr() as _, cap, s.as_ptr() as _, s.len()) };
                    if ERR_isError(c) {
                        dirty.set(true);
                    }
                    c2fail.set(ERR_isError(c));
                    cmpv("compress2", r, c)?;
                    if !ERR_isError(r) {
                        frame_out("compress2", &rb[..r], &cb[..c], s, &scn.dicts, hint.get())?;
                    }
                }
                Op::CompressCCtx { src, level, cap } => {
                    let s = &scn.srcs[*src];
                    let cap = eff_cap(*cap, s.len());
                    let mut rb = vec![0u8; cap];
                    let mut cb = vec![0u8; cap];
                    let r = rc!(ZSTD_compressCCtx(&mut x.r, &mut rb, s, *level));
                    let c = unsafe { c::ZSTD_compressCCtx(x.c, cb.as_mut_ptr() as _, cap, s.as_ptr() as _, s.len(), *level) };
                    cmpv("compressCCtx", r, c)?;
                    if !ERR_isError(r) {
                        frame_out("compressCCtx", &rb[..r], &cb[..c], s, &scn.dicts, None)?;
                    }
                }
                Op::UsingDict { src, dict: di, level, cap } => {
                    let s = &scn.srcs[*src];
                    let d = dict(*di);
                    let cap = eff_cap(*cap, s.len());
                    let mut rb = vec![0u8; cap];
                    let mut cb = vec![0u8; cap];
                    let r = rc!(ZSTD_compress_usingDict(&mut x.r, &mut rb, s, d, *level));
                    let c = unsafe {
                        c::ZSTD_compress_usingDict(x.c, cb.as_mut_ptr() as _, cap, s.as_ptr() as _, s.len(), d.as_ptr() as _, d.len(), *level)
                    };
                    cmpv("compress_usingDict", r, c)?;
                    if !ERR_isError(r) {
                        frame_out("compress_usingDict", &rb[..r], &cb[..c], s, &scn.dicts, Some((*di % scn.dicts.len(), 0)))?;
                    }
                }
                Op::UsingCDict { src, cd, cap } | Op::UsingCDictAdv { src, cd, cap, .. } => {
                    if let Some(rd) = &rcd[*cd] {
                        let s = &scn.srcs[*src];
                        let cap = eff_cap(*cap, s.len());
                        let mut rb = vec![0u8; cap];
                        let mut cb = vec![0u8; cap];
                        let (r, c) = if let Op::UsingCDictAdv { fp, .. } = op {
                            (rc!(ZSTD_compress_usingCDict_advanced(&mut x.r, &mut rb, s, rd, r_fp(*fp))), unsafe {
                                c::ZSTD_compress_usingCDict_advanced(x.c, cb.as_mut_ptr() as _, cap, s.as_ptr() as _, s.len(), ccd[*cd], c_fp(*fp))
                            })
                        } else {
                            (rc!(ZSTD_compress_usingCDict(&mut x.r, &mut rb, s, rd)), unsafe {
                                c::ZSTD_compress_usingCDict(x.c, cb.as_mut_ptr() as _, cap, s.as_ptr() as _, s.len(), ccd[*cd])
                            })
                        };
                        cmpv("compress_usingCDict*", r, c)?;
                        if !ERR_isError(r) {
                            frame_out("compress_usingCDict*", &rb[..r], &cb[..c], s, &scn.dicts, cd_hint(*cd))?;
                        }
                    }
                }
                Op::CompressAdv { src, dict: di, level, tweak, fp, cap } => {
                    let s = &scn.srcs[*src];
                    let d = dict(*di);
                    let cp = c_cp(*level, s.len() as u64, d.len(), *tweak);
                    let cap = eff_cap(*cap, s.len());
                    let mut rb = vec![0u8; cap];
                    let mut cb = vec![0u8; cap];
                    let r = rc!(ZSTD_compress_advanced(&mut x.r, &mut rb, s, d, r_params(&cp, *fp)));
                    let c = unsafe {
                        c::ZSTD_compress_advanced(x.c, cb.as_mut_ptr() as _, cap, s.as_ptr() as _, s.len(), d.as_ptr() as _, d.len(), c_params(&cp, *fp))
                    };
                    cmpv("compress_advanced", r, c)?;
                    if !ERR_isError(r) {
                        frame_out("compress_advanced", &rb[..r], &cb[..c], s, &scn.dicts, Some((*di % scn.dicts.len(), 0)))?;
                    }
                }
                Op::Bufferless { begin, arg, level, tweak, fp, pledged, chunks, block_api } => {
                    let mut dh = None;
                    let (r, c) = match begin {
                        0 => (rc!(ZSTD_compressBegin(&mut x.r, *level)), unsafe { c::ZSTD_compressBegin(x.c, *level) }),
                        1 | 3 => {
                            let d = dict(*arg);
                            dh = Some((*arg % scn.dicts.len(), 0));
                            if *begin == 1 {
                                (rc!(ZSTD_compressBegin_usingDict(&mut x.r, d, *level)), unsafe {
                                    c::ZSTD_compressBegin_usingDict(x.c, d.as_ptr() as _, d.len(), *level)
                                })
                            } else {
                                let cp = c_cp(*level, *pledged, d.len(), *tweak);
                                (rc!(ZSTD_compressBegin_advanced(&mut x.r, d, r_params(&cp, *fp), *pledged)), unsafe {
                                    c::ZSTD_compressBegin_advanced(x.c, d.as_ptr() as _, d.len(), c_params(&cp, *fp), *pledged)
                                })
                            }
                        }
                        _ => {
                            let i = *arg % rcd.len();
                            dh = cd_hint(i);
                            match &rcd[i] {
                                Some(cd) if *begin == 2 => (rc!(ZSTD_compressBegin_usingCDict(&mut x.r, cd)), unsafe {
                                    c::ZSTD_compressBegin_usingCDict(x.c, ccd[i])
                                }),
                                Some(cd) => (rc!(ZSTD_compressBegin_usingCDict_advanced(&mut x.r, cd, r_fp(*fp), *pledged)), unsafe {
                                    c::ZSTD_compressBegin_usingCDict_advanced(x.c, ccd[i], c_fp(*fp), *pledged)
                                }),
                                None => return Ok(()),
                            }
                        }
                    };
                    cmpv("compressBegin*", r, c)?;
                    // Upstream continues with a partially loaded dictionary
                    // after a failed begin; not compared.
                    if ERR_isError(r) {
                        return Ok(());
                    }
                    let total: usize = chunks.iter().map(|c| c.2).sum::<usize>() + 1000;
                    let bufsz = ZSTD_compressBound(total) + 64;
                    let mut rb = vec![0u8; bufsz];
                    let mut cb = vec![0u8; bufsz];
                    let (mut opr, mut opc) = (0usize, 0usize);
                    let mut expect = Vec::new();
                    let mut ended = false;
                    for (ci, &(b, o, len, cap)) in chunks.iter().enumerate() {
                        let s = &scn.srcs[b][o..o + len];
                        let last = ci + 1 == chunks.len() && !*block_api;
                        let capr = eff_cap(cap, len).min(bufsz - opr);
                        let capc = eff_cap(cap, len).min(bufsz - opc);
                        let (r, c) = if *block_api {
                            let rbs = rc!(ZSTD_getBlockSize(&x.r));
                            let cbs = unsafe { c::ZSTD_getBlockSize(x.c) };
                            cmpv("getBlockSize", rbs, cbs)?;
                            (rc!(ZSTD_compressBlock(&mut x.r, &mut rb[opr..opr + capr], s)), unsafe {
                                c::ZSTD_compressBlock(x.c, cb[opc..].as_mut_ptr() as _, capc, s.as_ptr() as _, s.len())
                            })
                        } else if last {
                            (rc!(ZSTD_compressEnd(&mut x.r, &mut rb[opr..opr + capr], s)), unsafe {
                                c::ZSTD_compressEnd(x.c, cb[opc..].as_mut_ptr() as _, capc, s.as_ptr() as _, s.len())
                            })
                        } else {
                            (rc!(ZSTD_compressContinue(&mut x.r, &mut rb[opr..opr + capr], s)), unsafe {
                                c::ZSTD_compressContinue(x.c, cb[opc..].as_mut_ptr() as _, capc, s.as_ptr() as _, s.len())
                            })
                        };
                        cmpv(&format!("bufferless chunk {} (last={} block={})", ci, last, block_api), r, c)?;
                        if ERR_isError(r) {
                            // Upstream keeps going after an error with
                            // whatever state the failed call left; stop.
                            return Ok(());
                        }
                        cmpb(&format!("bufferless chunk {}", ci), &rb[opr..opr + r], &cb[opc..opc + c])?;
                        opr += r;
                        opc += c;
                        expect.extend_from_slice(s);
                        ended = last;
                    }
                    if ended && !*block_api {
                        check_decodes("bufferless frame (rust)", &rb[..opr], &expect, &scn.dicts, dh)?;
                    }
                }
                Op::Stream { src, steps, grow_out, fin_out, old_end } => {
                    let s = &scn.srcs[*src];
                    dirty.set(true);
                    let stable_in = getp(x, 1006) != 0 || c2fail.get();
                    c2fail.set(false);
                    // Cleared once the frame completes.
                    poisoned.set(getp(x, 1006) != 0);
                    let bufsz = ZSTD_compressBound(s.len()) * 2 + 4096;
                    let mut rb = vec![0u8; bufsz];
                    let mut cb = vec![0u8; bufsz];
                    let (mut rip, mut cip, mut rop, mut cop) = (0usize, 0usize, 0usize, 0usize);
                    let mut in_end = 0usize;
                    let mut out_end = 0usize;
                    let call = |x: &mut Ctx,
                                kind: u8,
                                in_end: usize,
                                out_end: usize,
                                rip: &mut usize,
                                cip: &mut usize,
                                rop: &mut usize,
                                cop: &mut usize,
                                rb: &mut [u8],
                                cb: &mut [u8]|
                     -> Result<(usize, usize), String> {
                        // Documented: with a stable input buffer, flushStream /
                        // endStream cannot finish unconsumed input; use
                        // compressStream2 with the same buffer instead.
                        let kind = if stable_in && kind == 4 { 1 } else if stable_in && kind == 5 { 2 } else { kind };
                        let mut ib = c::ZSTD_inBuffer { src: s.as_ptr() as *const c_void, size: in_end, pos: *cip };
                        let mut ob = c::ZSTD_outBuffer { dst: cb.as_mut_ptr() as *mut c_void, size: out_end, pos: *cop };
                        let (r, c) = match kind {
                            0 | 1 | 2 => (
                                rc!(ZSTD_compressStream2(&mut x.r, &mut rb[..out_end], rop, &s[..in_end], rip, rend(kind))),
                                unsafe { c::ZSTD_compressStream2(x.c, &mut ob, &mut ib, kind as i32) },
                            ),
                            3 => (rc!(ZSTD_compressStream(&mut x.r, &mut rb[..out_end], rop, &s[..in_end], rip)), unsafe {
                                c::ZSTD_compressStream(x.c, &mut ob, &mut ib)
                            }),
                            4 => (rc!(ZSTD_flushStream(&mut x.r, &mut rb[..out_end], rop)), unsafe { c::ZSTD_flushStream(x.c, &mut ob) }),
                            _ => (rc!(ZSTD_endStream(&mut x.r, &mut rb[..out_end], rop)), unsafe { c::ZSTD_endStream(x.c, &mut ob) }),
                        };
                        *cip = ib.pos;
                        *cop = ob.pos;
                        Ok((r, c))
                    };
                    let progress = |x: &Ctx, what: &str| -> Result<(), String> {
                        let a = rc!(ZSTD_getFrameProgression(&x.r));
                        let b = unsafe { c::ZSTD_getFrameProgression(x.c) };
                        let a = c::ZSTD_frameProgression {
                            ingested: a.ingested,
                            consumed: a.consumed,
                            produced: a.produced,
                            flushed: a.flushed,
                            currentJobID: a.currentJobID,
                            nbActiveWorkers: a.nbActiveWorkers,
                        };
                        if a != b {
                            return Err(format!("{what}: getFrameProgression rust={a:?} c={b:?}"));
                        }
                        let a = rc!(ZSTD_toFlushNow(&x.r));
                        let b = unsafe { c::ZSTD_toFlushNow(x.c) };
                        cmpv(&format!("{what}: toFlushNow"), a, b)
                    };
                    for (si, &(ia, oa, kind)) in steps.iter().enumerate() {
                        in_end = (in_end + ia).min(s.len()).max(rip);
                        out_end = if *grow_out { (out_end + oa).min(bufsz) } else { bufsz };
                        let (r, c) = call(x, kind, in_end, out_end, &mut rip, &mut cip, &mut rop, &mut cop, &mut rb, &mut cb)?;
                        cmpv(&format!("stream step {} kind {} in_end {} out_end {}", si, kind, in_end, out_end), r, c)?;
                        if verbose {
                            eprintln!("  step {} kind {} -> {} in {}/{} out {}", si, kind, ename(r), rip, in_end, rop);
                        }
                        if rip != cip || rop != cop {
                            return Err(format!("stream step {} kind {}: pos rust in/out {}/{} c {}/{}", si, kind, rip, rop, cip, cop));
                        }
                        cmpb(&format!("stream step {}", si), &rb[..rop], &cb[..cop])?;
                        if ERR_isError(r) {
                            return Ok(());
                        }
                        progress(x, &format!("stream step {si}"))?;
                    }
                    in_end = s.len().max(rip);
                    let mut done = false;
                    for it in 0..4000 {
                        let grow = if it < 200 { *fin_out } else { fin_out << (it / 200).min(20) };
                        out_end = if *grow_out { (out_end + grow).min(bufsz) } else { bufsz };
                        let kind = if *old_end {
                            if rip < in_end {
                                3
                            } else {
                                5
                            }
                        } else {
                            2
                        };
                        let (r, c) = call(x, kind, in_end, out_end, &mut rip, &mut cip, &mut rop, &mut cop, &mut rb, &mut cb)?;
                        cmpv(&format!("stream finish it {} kind {}", it, kind), r, c)?;
                        if verbose && (it < 3 || r == 0 || ERR_isError(r)) {
                            eprintln!("  fin {} kind {} -> {} in {} out {}", it, kind, ename(r), rip, rop);
                        }
                        if rip != cip || rop != cop {
                            return Err(format!("stream finish it {}: pos rust in/out {}/{} c {}/{}", it, rip, rop, cip, cop));
                        }
                        if ERR_isError(r) {
                            break;
                        }
                        progress(x, &format!("stream finish it {it}"))?;
                        if r == 0 && kind != 3 {
                            dirty.set(false);
                            poisoned.set(false);
                            done = true;
                            break;
                        }
                    }
                    cmpb("stream output", &rb[..rop], &cb[..cop])?;
                    if done && rip == s.len() {
                        check_decodes("stream frame", &rb[..rop], s, &scn.dicts, hint.get())?;
                    }
                }
                Op::InitCStream { kind, level, arg, pss, tweak, fp } => {
                    let (r, c) = match kind {
                        0 => (rc!(ZSTD_initCStream(&mut x.r, *level)), unsafe { c::ZSTD_initCStream(x.c, *level) }),
                        1 => (rc!(ZSTD_initCStream_srcSize(&mut x.r, *level, *pss)), unsafe {
                            c::ZSTD_initCStream_srcSize(x.c, *level, *pss)
                        }),
                        2 | 4 => {
                            let d = dict(*arg as usize);
                            let (r, c) = if *kind == 2 {
                                (rc!(ZSTD_initCStream_usingDict(&mut x.r, d, *level)), unsafe {
                                    c::ZSTD_initCStream_usingDict(x.c, d.as_ptr() as _, d.len(), *level)
                                })
                            } else {
                                let cp = c_cp(*level, *pss, d.len(), *tweak);
                                (rc!(ZSTD_initCStream_advanced(&mut x.r, d, r_params(&cp, *fp), *pss)), unsafe {
                                    c::ZSTD_initCStream_advanced(x.c, d.as_ptr() as _, d.len(), c_params(&cp, *fp), *pss)
                                })
                            };
                            if !ERR_isError(r) && *arg as usize != usize::MAX {
                                hint.set(Some((*arg as usize, 0)));
                            }
                            (r, c)
                        }
                        _ => match &rcd[*arg as usize] {
                            Some(cd) => {
                                let (r, c) = if *kind == 3 {
                                    (rc!(ZSTD_initCStream_usingCDict(&mut x.r, cd)), unsafe {
                                        c::ZSTD_initCStream_usingCDict(x.c, ccd[*arg as usize])
                                    })
                                } else {
                                    (rc!(ZSTD_initCStream_usingCDict_advanced(&mut x.r, cd, r_fp(*fp), *pss)), unsafe {
                                        c::ZSTD_initCStream_usingCDict_advanced(x.c, ccd[*arg as usize], c_fp(*fp), *pss)
                                    })
                                };
                                if !ERR_isError(r) {
                                    hint.set(cd_hint(*arg as usize));
                                }
                                (r, c)
                            }
                            None => return Ok(()),
                        },
                    };
                    cmpv("initCStream*", r, c)?;
                }
                Op::ResetCStream(p) => {
                    let r = rc!(ZSTD_resetCStream(&mut x.r, *p));
                    let c = unsafe { c::ZSTD_resetCStream(x.c, *p) };
                    cmpv("resetCStream", r, c)?;
                }
                Op::Copy(p) => {
                    let mut nr = ZSTD_createCCtx().unwrap();
                    let nc = unsafe { c::ZSTD_createCCtx() };
                    let r = rc!(ZSTD_copyCCtx(&mut nr, &x.r, *p));
                    let c = unsafe { c::ZSTD_copyCCtx(nc, x.c, *p) };
                    cmpv("copyCCtx", r, c)?;
                    if !ERR_isError(r) {
                        // Continue on the copy.
                        unsafe { c::ZSTD_freeCCtx(x.c) };
                        x.r = nr;
                        x.c = nc;
                    } else {
                        unsafe { c::ZSTD_freeCCtx(nc) };
                    }
                }
                Op::Seqs { src, level, delims, validate, mutate, cap } => {
                    let s = &scn.srcs[*src];
                    let Some(mut seqs) = gen_seqs_both(s, *level)? else { return Ok(()) };
                    dirty.set(true);
                    seqdirty.set(true);
                    let r = rc!(ZSTD_CCtx_setParameter(&mut x.r, ZSTD_cParameter::ZSTD_c_blockDelimiters, *delims));
                    let c = unsafe { c::ZSTD_CCtx_setParameter(x.c, 1008, *delims) };
                    cmpv("set delims", r, c)?;
                    let validate = if *mutate != 0 { 1 } else { *validate };
                    let r = rc!(ZSTD_CCtx_setParameter(&mut x.r, ZSTD_cParameter::ZSTD_c_validateSequences, validate));
                    let c = unsafe { c::ZSTD_CCtx_setParameter(x.c, 1009, validate) };
                    cmpv("set validate", r, c)?;
                    if *delims == 0 {
                        let n = ZSTD_mergeBlockDelimiters(&mut seqs);
                        seqs.truncate(n);
                    }
                    if *mutate != 0 {
                        mutate_seqs(&mut seqs, *mutate, true);
                    }
                    let cs = to_c(&seqs);
                    let cap = eff_cap(*cap, s.len());
                    let mut rb = vec![0u8; cap];
                    let mut cb = vec![0u8; cap];
                    let r = rc!(ZSTD_compressSequences(&mut x.r, &mut rb, &seqs, s));
                    let c = unsafe {
                        c::ZSTD_compressSequences(x.c, cb.as_mut_ptr() as _, cap, cs.as_ptr(), cs.len(), s.as_ptr() as _, s.len())
                    };
                    cmpv("compressSequences", r, c)?;
                    if !ERR_isError(r) {
                        cmpb("compressSequences", &rb[..r], &cb[..c])?;
                        if *mutate == 0 {
                            check_decodes("compressSequences", &rb[..r], s, &scn.dicts, hint.get())?;
                        }
                    }
                }
                Op::SeqLits { src, level, mutate, cap, litcap, dsize } => {
                    let s = &scn.srcs[*src];
                    let Some(mut seqs) = gen_seqs_both(s, *level)? else { return Ok(()) };
                    dirty.set(true);
                    seqdirty.set(true);
                    let mut lits = Vec::new();
                    let mut pos = 0usize;
                    for q in &seqs {
                        lits.extend_from_slice(&s[pos..pos + q.litLength as usize]);
                        pos += (q.litLength + q.matchLength) as usize;
                    }
                    if *mutate != 0 {
                        mutate_seqs(&mut seqs, *mutate, false);
                    }
                    let r = rc!(ZSTD_CCtx_setParameter(&mut x.r, ZSTD_cParameter::ZSTD_c_blockDelimiters, 1));
                    let c = unsafe { c::ZSTD_CCtx_setParameter(x.c, 1008, 1) };
                    cmpv("set delims", r, c)?;
                    let r = rc!(ZSTD_CCtx_setParameter(&mut x.r, ZSTD_cParameter::ZSTD_c_validateSequences, 0));
                    let c = unsafe { c::ZSTD_CCtx_setParameter(x.c, 1009, 0) };
                    cmpv("set validate", r, c)?;
                    let lit_size = lits.len();
                    let mut litbuf = lits.clone();
                    litbuf.resize(lit_size + 64, 0xAA);
                    let lit_cap = (lit_size as i64 + *litcap).max(0) as usize;
                    let dsz = (s.len() as i64 + *dsize).max(0) as usize;
                    let cs = to_c(&seqs);
                    let cap = eff_cap(*cap, s.len()).max(18);
                    let mut rb = vec![0u8; cap];
                    let mut cb = vec![0u8; cap];
                    let r = rc!(ZSTD_compressSequencesAndLiterals(&mut x.r, &mut rb, &seqs, &litbuf[..lit_size], lit_cap, dsz));
                    if *mutate != 0 {
                        // This API cannot validate sequences; upstream reads
                        // and writes out of bounds on invalid ones. Rust only
                        // (no panic), and the sequence ends: the contexts
                        // no longer match.
                        poisoned.set(true);
                        return Ok(());
                    }
                    let c = unsafe {
                        c::ZSTD_compressSequencesAndLiterals(
                            x.c,
                            cb.as_mut_ptr() as _,
                            cap,
                            cs.as_ptr(),
                            cs.len(),
                            litbuf.as_ptr() as _,
                            lit_size,
                            lit_cap,
                            dsz,
                        )
                    };
                    cmpv("compressSequencesAndLiterals", r, c)?;
                    if !ERR_isError(r) {
                        cmpb("compressSequencesAndLiterals", &rb[..r], &cb[..c])?;
                        if *mutate == 0 && dsz == s.len() {
                            check_decodes("compressSequencesAndLiterals", &rb[..r], s, &scn.dicts, hint.get())?;
                        }
                    }
                }
                Op::GenSeqs { src, frac } => {
                    let s = &scn.srcs[*src];
                    let bound = ZSTD_sequenceBound(s.len());
                    let n = match frac {
                        0 => bound,
                        1 => bound / 2,
                        _ => 1,
                    };
                    let mut out = vec![ZSTD_Sequence::default(); n];
                    let mut cout = vec![c::ZSTD_Sequence::default(); n];
                    let r = rc!(ZSTD_generateSequences(&mut x.r, &mut out, s));
                    let c = unsafe { c::ZSTD_generateSequences(x.c, cout.as_mut_ptr(), n, s.as_ptr() as _, s.len()) };
                    cmpv("generateSequences(main ctx)", r, c)?;
                    if !ERR_isError(r) && to_c(&out[..r])[..] != cout[..c] {
                        return Err("generateSequences(main ctx) sequences differ".into());
                    }
                }
            }
            Ok(())
        })();
        res.map_err(|e| tag(&e))?;
    }
    Ok(())
}

/// Both sides produced a frame of `src`: compare and check it decodes.
fn frame_out(what: &str, r: &[u8], c: &[u8], src: &[u8], dicts: &[Vec<u8>], hint: Option<(usize, i32)>) -> Result<(), String> {
    if r != c {
        if let Ok(d) = std::env::var("DUMPOUT") {
            let _ = std::fs::write(format!("{}/r.zst", d), r);
            let _ = std::fs::write(format!("{}/c.zst", d), c);
        }
        let rd = check_decodes("rust frame", r, src, dicts, hint).err();
        return Err(format!("{} | rust frame decode problem: {:?}", cmpb(what, r, c).unwrap_err(), rd));
    }
    check_decodes(what, r, src, dicts, hint)
}

// ---------------------------------------------------------------- driver
fn key_of(e: &str) -> String {
    // "op#N <what>: ..." -> "<what>"
    e.splitn(2, ' ').nth(1).unwrap_or("").split(':').next().unwrap_or("").to_string()
}

fn small() -> bool {
    std::env::var("CAPISEQ_SMALL").is_ok() || cfg!(debug_assertions) && std::env::var("CAPISEQ_BIG").is_err()
}

pub fn main(args: &[String]) -> i32 {
    std::panic::set_hook(Box::new(|info| {
        let loc = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
        let msg = if let Some(s) = info.payload().downcast_ref::<&str>() {
            s.to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            String::new()
        };
        PANIC_MSG.with(|p| *p.borrow_mut() = format!("{} at {}", msg, loc));
    }));
    // Upstream's optimal parser reads uninitialized CDict workspace with the
    // damaged dictionary (dictionary 5; ZSTD_rescaleFreqs, see
    // docs/PARITY_STATUS.md), so its output would depend on what earlier
    // sequences left in the heap. Compare against upstream with zeroed
    // allocations, the state Rust reproduces. CAPISEQ_DIRTY_HEAP=1 keeps
    // upstream's plain malloc.
    if std::env::var("CAPISEQ_DIRTY_HEAP").is_err() {
        unsafe { c::zstd_parity_zero_alloc = 1 };
    }
    if args.first().map(|s| s.as_str()) == Some("one") {
        let seed: u64 = args[1].parse().unwrap();
        let scn = gen_scn(seed, small());
        let mut ops = gen_ops(seed, &scn);
        if let Ok(only) = std::env::var("CAPISEQ_ONLY") {
            // Keep only the listed call indices (e.g. "3,7,8").
            let keep: Vec<usize> = only.split(',').map(|x| x.parse().unwrap()).collect();
            ops = keep.iter().map(|&i| ops[i].clone()).collect();
        }
        let res = run(&scn, &ops, std::env::var("V").is_ok());
        println!("result: {:?}", res);
        if let (Err(target), Some("min")) = (&res, args.get(2).map(|s| s.as_str())) {
            let key = key_of(target);
            let mut keep = ops.clone();
            let mut changed = true;
            while changed {
                changed = false;
                let mut i = 0;
                while i < keep.len() {
                    let mut t = keep.clone();
                    t.remove(i);
                    match run(&scn, &t, false) {
                        Err(e) if key_of(&e) == key => {
                            keep = t;
                            changed = true;
                        }
                        _ => i += 1,
                    }
                }
            }
            println!("minimized ({} ops):", keep.len());
            for o in &keep {
                println!("  {:?}", o);
            }
            println!("srcs lens: {:?}", scn.srcs.iter().map(|s| s.len()).collect::<Vec<_>>());
            println!("dict lens: {:?} cdicts {:?}", scn.dicts.iter().map(|s| s.len()).collect::<Vec<_>>(), scn.cdicts);
            println!("min result: {:?}", run(&scn, &keep, true));
        }
        if let Some(dir) = args.get(3) {
            std::fs::create_dir_all(dir).unwrap();
            for (i, d) in scn.srcs.iter().enumerate() {
                std::fs::write(format!("{}/src{}", dir, i), d).unwrap();
            }
            for (i, d) in scn.dicts.iter().enumerate() {
                std::fs::write(format!("{}/dict{}", dir, i), d).unwrap();
            }
        }
        return res.is_err() as i32;
    }
    let start: u64 = args.first().map(|s| s.parse().unwrap()).unwrap_or(0);
    let count: u64 = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(1000);
    let threads: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(8);
    let next = Arc::new(AtomicU64::new(start));
    let fails = Arc::new(AtomicUsize::new(0));
    let current: Arc<Mutex<Vec<Option<(u64, Instant)>>>> = Arc::new(Mutex::new(vec![None; threads]));
    let done = Arc::new(AtomicUsize::new(0));
    let small = small();
    let trace = std::env::var("CAPISEQ_TRACE").is_ok();
    {
        // Watchdog: report seeds running for more than 5 minutes.
        let current = current.clone();
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs(30));
            for (t, c) in current.lock().unwrap().iter().enumerate() {
                if let Some((seed, t0)) = c {
                    if t0.elapsed().as_secs() > 300 {
                        println!("SLOW seed {} on thread {} ({} s)", seed, t, t0.elapsed().as_secs());
                    }
                }
            }
        });
    }
    let hs: Vec<_> = (0..threads)
        .map(|t| {
            let (next, fails, current, done) = (next.clone(), fails.clone(), current.clone(), done.clone());
            std::thread::spawn(move || loop {
                let seed = next.fetch_add(1, Ordering::Relaxed);
                if seed >= start + count {
                    break;
                }
                current.lock().unwrap()[t] = Some((seed, Instant::now()));
                if trace {
                    eprintln!("start {seed}");
                }
                let scn = gen_scn(seed, small);
                let ops = gen_ops(seed, &scn);
                let res = run(&scn, &ops, false);
                if trace {
                    eprintln!("end {seed}");
                }
                if let Err(e) = res {
                    fails.fetch_add(1, Ordering::Relaxed);
                    println!("SEED {} FAIL: {}", seed, e);
                }
                current.lock().unwrap()[t] = None;
                let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                if d % 1000 == 0 {
                    eprintln!("{} sequences done", d);
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    let f = fails.load(Ordering::Relaxed);
    println!("capiseq: {} sequences, {} failures", count, f);
    (f > 0) as i32
}
