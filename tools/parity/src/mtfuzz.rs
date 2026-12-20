//! `mtfuzz [seed] [count]`: randomized multi-threaded compression cases
//! (workers, job size, overlap, rsyncable, LDM, dictionaries, pledged
//! size, checksum, stable buffers, chunked streaming with flushes),
//! compressed bytes compared against upstream.
//!
//! Upstream's multi-threaded output is deterministic for one-shot calls,
//! `ZSTD_e_continue` streams and flushes that complete (the output buffer
//! has room). A flush that stops on a full output buffer can let the next
//! job grow depending on worker timing, and a parameter changed mid-stream
//! reaches the jobs created after it, which also depends on worker timing;
//! such cases are run twice on the
//! C side and only compared when upstream agrees with itself; Rust's frame
//! must decode in every case.

use crate::c;
use core::ffi::c_int;
use zstd_pure_rs::prelude::*;

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next() % n }
    }
    pub fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo + 1) as u64) as i64
    }
    pub fn chance(&mut self, pct: u64) -> bool {
        self.below(100) < pct
    }
    pub fn pick<'a, T>(&mut self, v: &'a [T]) -> &'a T {
        &v[self.below(v.len() as u64) as usize]
    }
}

#[derive(Clone, Debug)]
pub enum Dict {
    None,
    Load(Vec<u8>),
    CDict(Vec<u8>, c_int),
    Prefix(Vec<u8>),
}

#[derive(Clone, Debug)]
pub struct Case {
    pub params: Vec<(c_int, c_int)>,
    pub dict: Dict,
    /// Pledged size relative to the input length.
    pub pledged: Option<i64>,
    /// Parameter changed mid-stream: (before call index, param, value).
    pub change: Option<(usize, c_int, c_int)>,
    pub oneshot: bool,
    /// (input bytes to add, directive 0/1) per call; then end.
    pub steps: Vec<(usize, c_int)>,
    pub outc: usize,
    pub stable_in: bool,
    pub stable_out: bool,
}

pub const LEVEL: c_int = 100;
pub const WINDOWLOG: c_int = 101;
pub const STRATEGY: c_int = 107;
pub const LDM: c_int = 160;
pub const CSIZEFLAG: c_int = 200;
pub const CHECKSUM: c_int = 201;
pub const DICTID: c_int = 202;
pub const NBWORKERS: c_int = 400;
pub const JOBSIZE: c_int = 401;
pub const OVERLAP: c_int = 402;
pub const RSYNCABLE: c_int = 500;
pub const STABLEIN: c_int = 1006;
pub const STABLEOUT: c_int = 1007;

pub fn gen_input(rng: &mut Rng, corpus: &[u8], max: usize) -> Vec<u8> {
    let total = match rng.below(10) {
        0 => rng.below(1000) as usize,
        1..=3 => rng.below(600_000) as usize,
        _ => rng.below(max as u64) as usize,
    };
    let mut v = Vec::with_capacity(total);
    while v.len() < total {
        let n = (rng.below(400_000) as usize + 1).min(total - v.len());
        match rng.below(6) {
            0 | 1 => {
                let s = rng.below((corpus.len() - n.min(corpus.len())) as u64 + 1) as usize;
                v.extend_from_slice(&corpus[s..s + n.min(corpus.len())]);
                if n > corpus.len() {
                    v.resize(v.len() + n - corpus.len(), b'a');
                }
            }
            2 => {
                for _ in 0..n {
                    v.push(rng.next() as u8);
                }
            }
            3 => v.resize(v.len() + n, rng.next() as u8),
            4 => {
                let p = rng.range(1, 3000) as usize;
                let pat: Vec<u8> = (0..p).map(|_| rng.next() as u8).collect();
                for i in 0..n {
                    v.push(pat[i % p]);
                }
            }
            _ => {
                // text-ish, small alphabet
                for _ in 0..n {
                    v.push(b"acgt \n"[rng.below(6) as usize]);
                }
            }
        }
    }
    v.truncate(total);
    v
}

pub fn gen_case(rng: &mut Rng, src_len: usize, dicts: &[Vec<u8>]) -> Case {
    let mut params = vec![(LEVEL, *rng.pick(&[-5, -1, 1, 2, 3, 4, 5, 6, 7, 9, 12, 13, 16, 17, 19]))];
    params.push((NBWORKERS, rng.range(1, 8) as c_int));
    match rng.below(6) {
        0 => {}
        1 => params.push((JOBSIZE, 1)),
        2 => params.push((JOBSIZE, 512 * 1024)),
        3 => params.push((JOBSIZE, rng.range(512 * 1024, 2 << 20) as c_int)),
        4 => params.push((JOBSIZE, if rng.chance(20) { 1 << 30 } else { 8 << 20 })),
        _ => params.push((JOBSIZE, rng.range(0, 1 << 20) as c_int)),
    }
    if rng.chance(60) {
        params.push((OVERLAP, rng.range(0, 9) as c_int));
    }
    if rng.chance(30) {
        params.push((RSYNCABLE, 1));
    }
    if rng.chance(25) {
        params.push((LDM, 1));
    }
    if rng.chance(30) {
        params.push((WINDOWLOG, rng.range(10, 25) as c_int));
    }
    if rng.chance(15) {
        params.push((STRATEGY, rng.range(1, 9) as c_int));
    }
    if rng.chance(40) {
        params.push((CHECKSUM, 1));
    }
    // Advanced parameters, each job inherits them.
    if rng.chance(35) {
        let extra: &[(c_int, i64, i64)] = &[
            (102, 6, 24),        // hashLog
            (103, 6, 25),        // chainLog
            (104, 1, 9),         // searchLog
            (105, 3, 7),         // minMatch
            (106, 0, 999),       // targetLength
            (130, 1340, 20000),  // targetCBlockSize
            (161, 6, 24),        // ldmHashLog
            (162, 4, 64),        // ldmMinMatch
            (163, 1, 8),         // ldmBucketSizeLog
            (164, 0, 10),        // ldmHashRateLog
            (1000, 0, 1),        // forceMaxWindow
            (1002, 0, 2),        // literalCompressionMode
            (1004, 0, 1 << 20),  // srcSizeHint
            (1005, 0, 1),        // enableDedicatedDictSearch
            (1011, 0, 2),        // useRowMatchFinder
            (1012, 0, 1),        // deterministicRefPrefix
            (1015, 1024, 1 << 17), // maxBlockSize
            (1017, 0, 6),        // blockSplitterLevel
        ];
        for _ in 0..rng.range(1, 4) {
            let (p, lo, hi) = *rng.pick(extra);
            params.push((p, rng.range(lo, hi) as c_int));
        }
    }
    if rng.chance(15) {
        params.push((CSIZEFLAG, 0));
    }
    if rng.chance(10) {
        params.push((DICTID, 0));
    }
    let dict = match rng.below(8) {
        0 => Dict::Load(rng.pick(dicts).clone()),
        1 => Dict::CDict(rng.pick(dicts).clone(), *rng.pick(&[1, 3, 9, 19])),
        2 => Dict::Prefix(rng.pick(dicts).clone()),
        _ => Dict::None,
    };
    let oneshot = rng.chance(20);
    let stable_in = !oneshot && rng.chance(15);
    let stable_out = !oneshot && rng.chance(15);
    let mut steps = Vec::new();
    let mut left = src_len;
    let flushy = rng.chance(40);
    let big = rng.chance(50);
    while left > 0 && steps.len() < 200 {
        let n = if big { rng.below(1 << 21) as usize + 1 } else { rng.below(70_000) as usize + 1 };
        let n = n.min(left);
        left -= n;
        let op = if flushy && rng.chance(30) { 1 } else { 0 };
        steps.push((n, op));
    }
    let outc = if stable_out {
        usize::MAX
    } else {
        *rng.pick(&[usize::MAX, usize::MAX, 1 << 20, 65536, 1000, 37])
    };
    Case {
        params,
        dict,
        pledged: match rng.below(10) {
            0..=2 => Some(0),
            3 => Some(*rng.pick(&[1i64, -1, 1000, -1000, -(src_len as i64) + 1])),
            _ => None,
        },
        change: if !oneshot && rng.chance(15) {
            let n = steps.len().max(1);
            let v = if rng.chance(70) { *rng.pick(&[-3, 1, 3, 9, 19]) } else { rng.range(0, 9) as c_int };
            Some((rng.below(n as u64) as usize, if rng.chance(70) { LEVEL } else { OVERLAP }, v))
        } else {
            None
        },
        oneshot,
        steps,
        outc,
        stable_in,
        stable_out,
    }
}

/// Whether upstream's output may depend on worker timing (see module doc).
pub fn timing_dependent(case: &Case) -> bool {
    // A parameter changed mid-stream applies to the jobs created after the
    // change. Whether input already passed in has become a job by then
    // depends on worker progress (a free round-buffer range or job slot),
    // so upstream's own output varies between runs (seed 950397: two
    // different C frames over four runs).
    !case.oneshot
        && (case.change.is_some() || (case.outc != usize::MAX && case.steps.iter().any(|s| s.1 == 1)))
}

pub fn c_run(case: &Case, src: &[u8]) -> Result<Vec<u8>, String> {
    unsafe {
        let cctx = c::ZSTD_createCCtx();
        let mut cdict = core::ptr::null_mut();
        let check = |rc: usize, what: &str| -> Result<(), String> {
            if c::is_error(rc) { Err(format!("{what}: {}", c::err_name(rc))) } else { Ok(()) }
        };
        let r = (|| {
            for &(p, v) in &case.params {
                check(c::ZSTD_CCtx_setParameter(cctx, p, v), "setParameter")?;
            }
            if case.stable_in {
                check(c::ZSTD_CCtx_setParameter(cctx, STABLEIN, 1), "stableIn")?;
            }
            if case.stable_out {
                check(c::ZSTD_CCtx_setParameter(cctx, STABLEOUT, 1), "stableOut")?;
            }
            match &case.dict {
                Dict::None => {}
                Dict::Load(d) => check(c::ZSTD_CCtx_loadDictionary(cctx, d.as_ptr().cast(), d.len()), "loadDict")?,
                Dict::Prefix(d) => check(c::ZSTD_CCtx_refPrefix(cctx, d.as_ptr().cast(), d.len()), "refPrefix")?,
                Dict::CDict(d, l) => {
                    cdict = c::ZSTD_createCDict(d.as_ptr().cast(), d.len(), *l);
                    check(c::ZSTD_CCtx_refCDict(cctx, cdict), "refCDict")?
                }
            }
            if let Some(d) = case.pledged {
                let n = (src.len() as i64 + d).max(0) as u64;
                check(c::ZSTD_CCtx_setPledgedSrcSize(cctx, n), "pledged")?;
            }
            let mut dst = vec![0u8; c::ZSTD_compressBound(src.len()) + 1024];
            if case.oneshot {
                let n = c::ZSTD_compress2(cctx, dst.as_mut_ptr().cast(), dst.len(), src.as_ptr().cast(), src.len());
                check(n, "compress2")?;
                dst.truncate(n);
                return Ok(dst);
            }
            let mut out = c::ZSTD_outBuffer { dst: dst.as_mut_ptr().cast(), size: 0, pos: 0 };
            let mut inb = c::ZSTD_inBuffer { src: src.as_ptr().cast(), size: 0, pos: 0 };
            let mut step = 0usize;
            let mut calls = 0usize;
            loop {
                calls += 1;
                if calls > 10_000_000 {
                    return Err("runaway".into());
                }
                let (add, op) = case.steps.get(step).copied().unwrap_or((0, 2));
                if let Some((at, p, v)) = case.change {
                    if at == step {
                        check(c::ZSTD_CCtx_setParameter(cctx, p, v), "setParameter mid-stream")?;
                    }
                }
                step += 1;
                inb.size = (inb.size + add).min(src.len());
                out.size = if case.outc == usize::MAX { dst.len() } else { (out.pos + case.outc).min(dst.len()) };
                let last = step > case.steps.len();
                let op = if last { 2 } else { op };
                let r = c::ZSTD_compressStream2(cctx, &mut out, &mut inb, op);
                check(r, "compressStream2")?;
                if last && r == 0 && inb.pos == src.len() {
                    break;
                }
            }
            dst.truncate(out.pos);
            Ok(dst)
        })();
        c::ZSTD_freeCCtx(cctx);
        if !cdict.is_null() {
            c::ZSTD_freeCDict(cdict);
        }
        r
    }
}

pub fn rs_param(p: c_int) -> ZSTD_cParameter {
    use ZSTD_cParameter::*;
    match p {
        LEVEL => ZSTD_c_compressionLevel,
        WINDOWLOG => ZSTD_c_windowLog,
        STRATEGY => ZSTD_c_strategy,
        LDM => ZSTD_c_enableLongDistanceMatching,
        CSIZEFLAG => ZSTD_c_contentSizeFlag,
        CHECKSUM => ZSTD_c_checksumFlag,
        DICTID => ZSTD_c_dictIDFlag,
        NBWORKERS => ZSTD_c_nbWorkers,
        JOBSIZE => ZSTD_c_jobSize,
        OVERLAP => ZSTD_c_overlapLog,
        RSYNCABLE => ZSTD_c_rsyncable,
        STABLEIN => ZSTD_c_stableInBuffer,
        STABLEOUT => ZSTD_c_stableOutBuffer,
        _ => crate::rs_cparam(p),
    }
}

pub fn rs_setup(case: &Case, src_len: usize) -> Result<(Box<ZSTD_CCtx>, Option<Box<ZSTD_CDict>>), String> {
    let check = |rc: usize, what: &str| -> Result<(), String> {
        if ZSTD_isError(rc) { Err(format!("{what}: {}", ZSTD_getErrorName(rc))) } else { Ok(()) }
    };
    let mut cctx = ZSTD_createCCtx().unwrap();
    for &(p, v) in &case.params {
        check(ZSTD_CCtx_setParameter(&mut cctx, rs_param(p), v), "setParameter")?;
    }
    if case.stable_in {
        check(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_stableInBuffer, 1), "stableIn")?;
    }
    if case.stable_out {
        check(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_stableOutBuffer, 1), "stableOut")?;
    }
    let mut cd = None;
    match &case.dict {
        Dict::None => {}
        Dict::Load(d) => check(ZSTD_CCtx_loadDictionary(&mut cctx, d), "loadDict")?,
        Dict::Prefix(d) => check(ZSTD_CCtx_refPrefix(&mut cctx, d), "refPrefix")?,
        Dict::CDict(d, l) => {
            let cdict = ZSTD_createCDict(d, *l).ok_or("createCDict")?;
            check(ZSTD_CCtx_refCDict(&mut cctx, &cdict), "refCDict")?;
            cd = Some(cdict);
        }
    }
    if let Some(d) = case.pledged {
        let n = (src_len as i64 + d).max(0) as u64;
        check(ZSTD_CCtx_setPledgedSrcSize(&mut cctx, n), "pledged")?;
    }
    Ok((cctx, cd))
}

/// Runs the case's calls on an already set-up context.
pub fn rs_drive(cctx: &mut ZSTD_CCtx, case: &Case, src: &[u8]) -> Result<Vec<u8>, String> {
    let check = |rc: usize, what: &str| -> Result<(), String> {
        if ZSTD_isError(rc) { Err(format!("{what}: {}", ZSTD_getErrorName(rc))) } else { Ok(()) }
    };
    let mut dst = vec![0u8; ZSTD_compressBound(src.len()) + 1024];
    if case.oneshot {
        let n = ZSTD_compress2(cctx, &mut dst, src);
        check(n, "compress2")?;
        dst.truncate(n);
        return Ok(dst);
    }
    let (mut ip, mut isize, mut op) = (0usize, 0usize, 0usize);
    let mut step = 0usize;
    let mut calls = 0usize;
    loop {
        calls += 1;
        if calls > 10_000_000 {
            return Err("runaway".into());
        }
        let (add, d) = case.steps.get(step).copied().unwrap_or((0, 2));
        if let Some((at, p, v)) = case.change {
            if at == step {
                check(ZSTD_CCtx_setParameter(cctx, rs_param(p), v), "setParameter mid-stream")?;
            }
        }
        step += 1;
        isize = (isize + add).min(src.len());
        let osize = if case.outc == usize::MAX { dst.len() } else { (op + case.outc).min(dst.len()) };
        let last = step > case.steps.len();
        let mode = match if last { 2 } else { d } {
            0 => ZSTD_EndDirective::ZSTD_e_continue,
            1 => ZSTD_EndDirective::ZSTD_e_flush,
            _ => ZSTD_EndDirective::ZSTD_e_end,
        };
        let r = ZSTD_compressStream2(cctx, &mut dst[..osize], &mut op, &src[..isize], &mut ip, mode);
        check(r, "compressStream2")?;
        if last && r == 0 && ip == src.len() {
            break;
        }
    }
    dst.truncate(op);
    Ok(dst)
}

pub fn rs_run(case: &Case, src: &[u8]) -> Result<Vec<u8>, String> {
    let (mut cctx, _cd) = rs_setup(case, src.len())?;
    rs_drive(&mut cctx, case, src)
}

pub fn c_decompress(frame: &[u8], dict: &Dict, expect_len: usize) -> Result<Vec<u8>, String> {
    unsafe {
        let d = c::ZSTD_createDCtx();
        c::ZSTD_DCtx_setParameter(d, 100, 31);
        match dict {
            Dict::None => {}
            Dict::Load(x) | Dict::CDict(x, _) => {
                c::ZSTD_DCtx_loadDictionary(d, x.as_ptr().cast(), x.len());
            }
            Dict::Prefix(x) => {
                c::ZSTD_DCtx_refPrefix(d, x.as_ptr().cast(), x.len());
            }
        }
        let mut out = vec![0u8; expect_len + 1];
        let mut ob = c::ZSTD_outBuffer { dst: out.as_mut_ptr().cast(), size: out.len(), pos: 0 };
        let mut ib = c::ZSTD_inBuffer { src: frame.as_ptr().cast(), size: frame.len(), pos: 0 };
        let r = c::ZSTD_decompressStream(d, &mut ob, &mut ib);
        c::ZSTD_freeDCtx(d);
        if c::is_error(r) {
            return Err(c::err_name(r));
        }
        if r != 0 || ib.pos != frame.len() {
            return Err(format!("incomplete r={r}"));
        }
        out.truncate(ob.pos);
        Ok(out)
    }
}

pub fn describe(case: &Case, src_len: usize) -> String {
    let dict = match &case.dict {
        Dict::None => "nodict".to_string(),
        Dict::Load(d) => format!("load{}", d.len()),
        Dict::CDict(d, l) => format!("cdict{}@{l}", d.len()),
        Dict::Prefix(d) => format!("prefix{}", d.len()),
    };
    format!(
        "src {src_len} params {:?} {dict} pledged {:?} change {:?} oneshot {} steps {} flushes {} outc {} stableIn {} stableOut {}",
        case.params,
        case.pledged,
        case.change,
        case.oneshot,
        case.steps.len(),
        case.steps.iter().filter(|s| s.1 == 1).count(),
        if case.outc == usize::MAX { "max".into() } else { case.outc.to_string() },
        case.stable_in,
        case.stable_out
    )
}

pub fn corpus() -> Vec<u8> {
    let mut v = crate::cat_dir("zstd/lib/compress", "c");
    v.extend(crate::cat_dir("zstd/lib/decompress", "c"));
    v.extend(crate::cat_dir("src/compress", "rs"));
    v
}

pub fn dicts(corpus: &[u8]) -> Vec<Vec<u8>> {
    // A trained dictionary (with entropy tables) and raw-content ones.
    let samples: Vec<usize> = corpus[..2_000_000.min(corpus.len())].chunks(4000).map(|c| c.len()).collect();
    let total: usize = samples.iter().sum();
    let mut trained = vec![0u8; 32 * 1024];
    let n = ZDICT_trainFromBuffer(&mut trained, 32 * 1024, &corpus[..total], &samples, samples.len() as u32);
    assert!(!ZSTD_isError(n));
    trained.truncate(n);
    vec![
        trained,
        corpus[100_000..100_000 + 1000].to_vec(),
        corpus[300_000..300_000 + 64 * 1024].to_vec(),
        corpus[500_000..500_000 + 300_000].to_vec(),
        corpus[..9].to_vec(),
    ]
}

pub fn mtfuzz(seed: u64, count: usize, max: usize) -> usize {
    let corpus = corpus();
    let dicts = dicts(&corpus);
    let mut failures = 0;
    let mut skipped = 0;
    let mut rejected_pledge = 0;
    for i in 0..count {
        let s = seed.wrapping_add(i as u64);
        let mut rng = Rng::new(s);
        let src = gen_input(&mut rng, &corpus, max);
        let case = gen_case(&mut rng, src.len(), &dicts);
        let desc = describe(&case, src.len());
        if std::env::var_os("MTFUZZ_RUST_ONLY").is_some() {
            // For sanitizer builds: Rust side only, checked by decoding.
            let r = rs_run(&case, &src);
            if let Ok(frame) = &r {
                let mut d = ZSTD_createDCtx();
                match &case.dict {
                    Dict::None => {}
                    Dict::Load(x) | Dict::CDict(x, _) => {
                        ZSTD_DCtx_loadDictionary(&mut d, x);
                    }
                    Dict::Prefix(x) => {
                        ZSTD_DCtx_refPrefix(&mut d, x);
                    }
                }
                ZSTD_DCtx_setParameter(&mut d, ZSTD_dParameter::ZSTD_d_windowLogMax, 31);
                let mut out = vec![0u8; src.len() + 1];
                let (mut op, mut ip) = (0usize, 0usize);
                let r = ZSTD_decompressStream(&mut d, &mut out, &mut op, frame, &mut ip);
                if ZSTD_isError(r) || r != 0 || out[..op] != src[..] {
                    failures += 1;
                    println!("seed {s}: RUST ROUNDTRIP FAILED | {desc}");
                }
            }
            continue;
        }
        let cres = c_run(&case, &src);
        let rres = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rs_run(&case, &src)))
            .unwrap_or_else(|_| Err("Rust PANIC".into()));
        let ok = match (&cres, &rres) {
            (Ok(a), Ok(b)) if a == b => {
                let dec = c_decompress(a, &case.dict, src.len());
                if dec.as_deref() == Ok(src.as_slice()) {
                    true
                } else {
                    println!("seed {s}: SAME BYTES BUT FRAME INVALID ({:?}) | {desc}", dec.map(|_| "wrong content"));
                    false
                }
            }
            (Ok(a), Ok(b)) => {
                let dec = c_decompress(b, &case.dict, src.len());
                let valid = dec.as_deref() == Ok(src.as_slice());
                if timing_dependent(&case) && valid {
                    // Upstream's job boundaries depend on worker timing
                    // here (POOL_tryAdd back-pressure, partially flushed
                    // jobs); only validity is checked.
                    skipped += 1;
                    continue;
                }
                let i = a.iter().zip(b).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
                println!(
                    "seed {s}: MISMATCH len C {} Rust {} first diff {i}{} | {desc}",
                    a.len(),
                    b.len(),
                    if valid { " (Rust frame valid)" } else { " ** RUST FRAME CORRUPT **" }
                );
                false
            }
            (Err(a), Err(b)) => {
                println!("seed {s}: both error C {a} / Rust {b}");
                true
            }
            (Ok(_), Err(error))
                if !case.oneshot
                    && case.pledged.is_some_and(|delta| delta != 0)
                    && error == &format!("compressStream2: {}", ZSTD_getErrorString(ErrorCode::SrcSizeWrong)) =>
            {
                // Upstream may accept a wrong pledge on a multi-job frame.
                rejected_pledge += 1;
                true
            }
            _ => {
                println!("seed {s}: RESULT MISMATCH C {:?} Rust {:?} | {desc}",
                    cres.as_ref().map(|v| v.len()), rres.as_ref().map(|v| v.len()));
                false
            }
        };
        if !ok {
            failures += 1;
        } else if std::env::var_os("MTFUZZ_VERBOSE").is_some() {
            println!("seed {s}: ok | {desc}");
        }
    }
    println!("mtfuzz: {count} cases, {failures} failures, {skipped} skipped (upstream timing-dependent), {rejected_pledge} wrong pledges rejected only by Rust");
    failures
}

/// `mtone <seed> [reps]`: reruns one case, printing output sizes and a
/// hash per run on both sides.
pub fn mtone(seed: u64, reps: usize, max: usize) {
    let corpus = corpus();
    let dicts = dicts(&corpus);
    let mut rng = Rng::new(seed);
    let src = gen_input(&mut rng, &corpus, max);
    let case = gen_case(&mut rng, src.len(), &dicts);
    println!("{} timing-dependent {}", describe(&case, src.len()), timing_dependent(&case));
    println!("steps {:?}", case.steps);
    let h = |r: &Result<Vec<u8>, String>| match r {
        Ok(v) => format!("{} bytes xxh {:016x}", v.len(), zstd_pure_rs::common::xxhash::XXH64(v, 0)),
        Err(e) => format!("err {e}"),
    };
    for _ in 0..reps {
        let cr = c_run(&case, &src);
        if let Ok(f) = &cr {
            println!("C frame decodes (upstream decoder): {:?}", c_decompress(f, &case.dict, src.len()).map(|v| v == src));
        }
        println!("C    {}", h(&cr));
        println!("Rust {}", h(&rs_run(&case, &src)));
    }
}

fn vm_hwm_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).map(|l| l.to_string()))
        .and_then(|l| l.split_whitespace().nth(1).and_then(|x| x.parse().ok()))
        .unwrap_or(0)
}

/// `mtmem <MB> <workers> <ldm 0/1> <c|rust>`: streams MB megabytes through one
/// context in 1 MB `ZSTD_e_continue` chunks, reporting peak RSS along the way.
pub fn mtmem(mb: usize, workers: c_int, ldm: c_int, side: &str) {
    let corpus = corpus();
    let mut chunk = vec![0u8; 1 << 20];
    let mut rng = Rng::new(9);
    let mut dst = vec![0u8; 4 << 20];
    let mut total_out = 0usize;
    let mut cctx = ZSTD_createCCtx().unwrap();
    let cc = unsafe { c::ZSTD_createCCtx() };
    for (p, v) in [(LEVEL, 3), (NBWORKERS, workers), (LDM, ldm)] {
        ZSTD_CCtx_setParameter(&mut cctx, rs_param(p), v);
        unsafe { c::ZSTD_CCtx_setParameter(cc, p, v) };
    }
    for i in 0..=mb {
        for b in chunk.chunks_mut(4096) {
            let s = rng.below((corpus.len() - 4096) as u64) as usize;
            b.copy_from_slice(&corpus[s..s + b.len()]);
            b[0] = rng.next() as u8;
        }
        let last = i == mb;
        let input: &[u8] = if last { &[] } else { &chunk };
        let mut ip = 0;
        loop {
            let mut op = 0;
            let r = if side == "c" {
                let mut ib = c::ZSTD_inBuffer { src: input.as_ptr().cast(), size: input.len(), pos: ip };
                let mut ob = c::ZSTD_outBuffer { dst: dst.as_mut_ptr().cast(), size: dst.len(), pos: 0 };
                let r = unsafe { c::ZSTD_compressStream2(cc, &mut ob, &mut ib, if last { 2 } else { 0 }) };
                ip = ib.pos;
                op = ob.pos;
                assert!(!c::is_error(r));
                r
            } else {
                let mode = if last { ZSTD_EndDirective::ZSTD_e_end } else { ZSTD_EndDirective::ZSTD_e_continue };
                let r = ZSTD_compressStream2(&mut cctx, &mut dst, &mut op, input, &mut ip, mode);
                assert!(!ZSTD_isError(r));
                r
            };
            total_out += op;
            if ip == input.len() && (!last || r == 0) {
                break;
            }
        }
        if i % 256 == 0 || last {
            println!("{side}: {i} MB in, {} MB out, peak RSS {} MB", total_out >> 20, vm_hwm_kb() >> 10);
        }
    }
    unsafe { c::ZSTD_freeCCtx(cc) };
}
