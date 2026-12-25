#![no_main]
//! Stateful compression-API fuzzing (memory safety first): one context,
//! owned or static, is reused across a random sequence of frames with
//! changing parameters (the matchers' tables and window are reused or
//! regrown between frames), dictionaries, prefixes and CDicts (attached or
//! copied), streaming with flushes and stable buffers, the bufferless API
//! with non-contiguous inputs (external-dictionary matching), the block
//! API, and the sequence API with arbitrary sequences. Built with
//! AddressSanitizer by cargo-fuzz: any out-of-bounds access, use after
//! free or panic is a finding. Every frame that compresses successfully
//! must decode back to its input.
use libfuzzer_sys::fuzz_target;
use std::sync::OnceLock;
use zstd_pure_rs::prelude::*;

struct Ops<'a> {
    d: &'a [u8],
    i: usize,
}
impl Ops<'_> {
    fn byte(&mut self) -> u8 {
        let b = self.d.get(self.i).copied().unwrap_or(0);
        self.i += 1;
        b
    }
    fn u16(&mut self) -> u16 {
        u16::from(self.byte()) | (u16::from(self.byte()) << 8)
    }
    fn u32(&mut self) -> u32 {
        u32::from(self.u16()) | (u32::from(self.u16()) << 16)
    }
    fn done(&self) -> bool {
        self.i >= self.d.len()
    }
}

/// Pseudo-text with long repeats, so that every matcher finds matches,
/// repcodes and long-distance matches.
fn content(o: &mut Ops) -> Vec<u8> {
    let len = match o.byte() % 8 {
        0 => o.byte() as usize,
        1..=4 => o.u16() as usize,
        5 | 6 => (o.u16() as usize) * 4,
        _ => 1 << 18 | (o.u16() as usize),
    };
    let mut s = o.u32() | 1;
    let mut out = Vec::with_capacity(len);
    let words: [&[u8]; 5] = [b"alpha ", b"beta ", b"gamma\n", b"0123456789", b"the quick brown fox "];
    while out.len() < len {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        match s % 16 {
            0..=5 => out.extend_from_slice(words[(s >> 8) as usize % 5]),
            6..=8 => out.push((s >> 8) as u8),
            9..=11 if out.len() > 16 => {
                let back = 1 + (s >> 4) as usize % out.len();
                let n = 3 + (s >> 24) as usize % 300;
                let start = out.len() - back;
                for k in 0..n {
                    let b = out[start + k % back];
                    out.push(b);
                }
            }
            12 => out.extend(core::iter::repeat((s >> 8) as u8).take((s >> 16) as usize % 2000)),
            _ => out.extend_from_slice(&s.to_le_bytes()),
        }
    }
    out.truncate(len);
    out
}

fn dicts() -> &'static Vec<Vec<u8>> {
    static D: OnceLock<Vec<Vec<u8>>> = OnceLock::new();
    D.get_or_init(|| {
        let mut ops = Ops { d: &[3, 0x40, 0x9c, 1, 2, 3, 4], i: 0 };
        let raw = content(&mut ops);
        let mut v = vec![raw[..raw.len().min(3000)].to_vec(), raw.clone()];
        let samples: Vec<u8> = raw.iter().copied().cycle().take(200 * 400).collect();
        let sizes = vec![400usize; 200];
        let mut zd = vec![0u8; 16384];
        let n = ZDICT_trainFromBuffer(&mut zd, 16384, &samples, &sizes, 200);
        if ZDICT_isError(n) == 0 {
            zd.truncate(n);
            v.push(zd);
        }
        v
    })
}

const PARAMS: [ZSTD_cParameter; 30] = {
    use ZSTD_cParameter::*;
    [
        ZSTD_c_compressionLevel,
        ZSTD_c_windowLog,
        ZSTD_c_hashLog,
        ZSTD_c_chainLog,
        ZSTD_c_searchLog,
        ZSTD_c_minMatch,
        ZSTD_c_targetLength,
        ZSTD_c_strategy,
        ZSTD_c_targetCBlockSize,
        ZSTD_c_enableLongDistanceMatching,
        ZSTD_c_ldmHashLog,
        ZSTD_c_ldmMinMatch,
        ZSTD_c_ldmBucketSizeLog,
        ZSTD_c_ldmHashRateLog,
        ZSTD_c_checksumFlag,
        ZSTD_c_contentSizeFlag,
        ZSTD_c_dictIDFlag,
        ZSTD_c_nbWorkers,
        ZSTD_c_jobSize,
        ZSTD_c_overlapLog,
        ZSTD_c_rsyncable,
        ZSTD_c_forceMaxWindow,
        ZSTD_c_forceAttachDict,
        ZSTD_c_literalCompressionMode,
        ZSTD_c_srcSizeHint,
        ZSTD_c_enableDedicatedDictSearch,
        ZSTD_c_useRowMatchFinder,
        ZSTD_c_maxBlockSize,
        ZSTD_c_repcodeResolution,
        ZSTD_c_blockSplitterLevel,
    ]
};

fn set_params(o: &mut Ops, cctx: &mut ZSTD_CCtx, mt_ok: bool) {
    use ZSTD_cParameter::*;
    let n = o.byte() % 6;
    for _ in 0..n {
        let p = PARAMS[o.byte() as usize % PARAMS.len()];
        let b = ZSTD_cParam_getBounds(p);
        if b.error != 0 {
            continue;
        }
        let (lo, mut hi) = (b.lowerBound as i64, b.upperBound as i64);
        // Keep allocations reasonable.
        match p {
            ZSTD_c_windowLog | ZSTD_c_hashLog | ZSTD_c_chainLog | ZSTD_c_ldmHashLog => hi = hi.min(23),
            ZSTD_c_nbWorkers => hi = if mt_ok { 2 } else { 0 },
            ZSTD_c_jobSize => hi = hi.min(1 << 21),
            _ => {}
        }
        let span = (hi - lo + 1).max(1);
        let v = lo + (o.u32() as i64 % span);
        ZSTD_CCtx_setParameter(cctx, p, v as i32);
    }
}

fn check(frame: &[u8], src: &[u8], dict: Option<&[u8]>, what: &str) {
    check_raw(frame, src, dict, false, what)
}

/// `raw`: the dictionary is a prefix (raw content, even if it looks like a
/// zstd-format dictionary).
fn check_raw(frame: &[u8], src: &[u8], dict: Option<&[u8]>, raw: bool, what: &str) {
    let mut d = ZSTD_createDCtx();
    let mut out = vec![0u8; src.len() + 64];
    let n = match dict {
        Some(dict) if raw => {
            assert_eq!(ZSTD_DCtx_refPrefix(&mut d, dict), 0);
            ZSTD_decompressDCtx(&mut d, &mut out, frame)
        }
        Some(dict) => ZSTD_decompress_usingDict(&mut d, &mut out, frame, dict),
        None => ZSTD_decompressDCtx(&mut d, &mut out, frame),
    };
    assert!(
        !ZSTD_isError(n) && &out[..n] == src,
        "{what}: frame does not decode back to its input: {}",
        if ZSTD_isError(n) { ZSTD_getErrorName(n) } else { "content differs" }
    );
}

/// Dictionary state the next frame of the context uses (for checking).
enum Dict {
    None,
    Sticky(usize),
    Prefix(usize),
}

fn streaming(o: &mut Ops, cctx: &mut ZSTD_CCtx, dict: &mut Dict, static_ctx: bool) {
    let src = content(o);
    let stable_in = o.byte() % 4 == 0;
    let stable_out = o.byte() % 4 == 0;
    ZSTD_CCtx_setParameter(cctx, ZSTD_cParameter::ZSTD_c_stableInBuffer, stable_in as i32);
    ZSTD_CCtx_setParameter(cctx, ZSTD_cParameter::ZSTD_c_stableOutBuffer, stable_out as i32);
    if o.byte() % 3 == 0 {
        ZSTD_CCtx_setPledgedSrcSize(cctx, src.len() as u64);
    }
    let inc = 1 + o.u16() as usize % 70_000;
    let outc = 1 + o.u16() as usize % 70_000;
    let flush_every = o.byte() % 5;
    let mut dst = vec![0u8; ZSTD_compressBound(src.len()) + 4096];
    let (mut ip, mut isize, mut op, mut calls) = (0usize, 0usize, 0usize, 0u32);
    let ok = loop {
        isize = if stable_in { src.len() } else { (ip + inc).min(src.len()).max(isize) };
        if op == dst.len() {
            if stable_out {
                break false;
            }
            dst.resize(dst.len() * 2, 0);
        }
        let osize = if stable_out { dst.len() } else { (op + outc).min(dst.len()) };
        calls += 1;
        let last = isize == src.len();
        let mode = if last {
            ZSTD_EndDirective::ZSTD_e_end
        } else if flush_every != 0 && calls % flush_every as u32 == 0 {
            ZSTD_EndDirective::ZSTD_e_flush
        } else {
            ZSTD_EndDirective::ZSTD_e_continue
        };
        let r = ZSTD_compressStream2(cctx, &mut dst[..osize], &mut op, &src[..isize], &mut ip, mode);
        if ZSTD_isError(r) {
            break false;
        }
        if last && r == 0 && ip == src.len() {
            break true;
        }
        if calls > 2_000_000 {
            break false;
        }
        // Changing parameters mid-frame must be refused or deferred.
        if o.byte() == 0xA5 {
            set_params(o, cctx, !static_ctx);
        }
    };
    if ok {
        let d = dicts();
        match *dict {
            Dict::None => check(&dst[..op], &src, None, "stream"),
            Dict::Sticky(i) => check(&dst[..op], &src, Some(&d[i]), "stream+dict"),
            Dict::Prefix(i) => check_raw(&dst[..op], &src, Some(&d[i]), true, "stream+prefix"),
        }
    } else {
        ZSTD_CCtx_reset(cctx, ZSTD_ResetDirective::ZSTD_reset_session_only);
        // A prefix the failed frame did not consume would apply to the next.
        if let Dict::Prefix(_) = dict {
            ZSTD_CCtx_refPrefix(cctx, &[]);
        }
    }
    if let Dict::Prefix(_) = dict {
        *dict = Dict::None;
    }
    ZSTD_CCtx_setParameter(cctx, ZSTD_cParameter::ZSTD_c_stableInBuffer, 0);
    ZSTD_CCtx_setParameter(cctx, ZSTD_cParameter::ZSTD_c_stableOutBuffer, 0);
}

/// Bufferless API: the input arrives in separate allocations, so the
/// matchers see a prefix and an external dictionary.
fn bufferless(o: &mut Ops, cctx: &mut ZSTD_CCtx) {
    let d = dicts();
    let level = (o.byte() % 26) as i32 - 3;
    let di = o.byte() as usize % (d.len() + 1);
    let rc = if di == d.len() {
        ZSTD_compressBegin(cctx, level)
    } else {
        ZSTD_compressBegin_usingDict(cctx, &d[di], level)
    };
    if ZSTD_isError(rc) {
        return;
    }
    let pieces = 1 + o.byte() % 5;
    let mut all = Vec::new();
    let mut frame = Vec::new();
    let mut keep: Vec<Vec<u8>> = Vec::new();
    for k in 0..pieces {
        let mut src = content(o);
        if o.byte() % 4 == 0 && !all.is_empty() {
            // Repeat earlier content, in a new allocation.
            let from = o.u16() as usize % all.len();
            src.extend_from_slice(&all[from..]);
        }
        let mut dst = vec![0u8; ZSTD_compressBound(src.len()) + 64];
        let r = if k + 1 == pieces {
            ZSTD_compressEnd(cctx, &mut dst, &src)
        } else {
            ZSTD_compressContinue(cctx, &mut dst, &src)
        };
        if ZSTD_isError(r) {
            return;
        }
        frame.extend_from_slice(&dst[..r]);
        all.extend_from_slice(&src);
        // Earlier inputs stay alive or are freed (the context must not
        // read freed inputs either way).
        if o.byte() % 2 == 0 {
            keep.push(src);
        }
    }
    check(&frame, &all, if di == d.len() { None } else { Some(&d[di]) }, "bufferless");
}

/// Block API: blocks without frame headers.
fn blocks(o: &mut Ops, cctx: &mut ZSTD_CCtx) {
    let d = dicts();
    let level = (o.byte() % 26) as i32 - 3;
    let di = o.byte() as usize % (d.len() + 1);
    let rc = if di == d.len() {
        ZSTD_compressBegin(cctx, level)
    } else {
        ZSTD_compressBegin_usingDict(cctx, &d[di], level)
    };
    if ZSTD_isError(rc) {
        return;
    }
    let mut dctx = ZSTD_createDCtx();
    let rc = if di == d.len() {
        ZSTD_decompressBegin(&mut dctx)
    } else {
        ZSTD_decompressBegin_usingDict(&mut dctx, &d[di])
    };
    assert!(!ZSTD_isError(rc));
    let mut ring = vec![0u8; 1 << 20];
    let mut rpos = 0usize;
    for _ in 0..1 + o.byte() % 6 {
        let mut src = content(o);
        src.truncate(ZSTD_getBlockSize(cctx));
        let mut dst = vec![0u8; ZSTD_compressBound(src.len())];
        let r = ZSTD_compressBlock(cctx, &mut dst, &src);
        if ZSTD_isError(r) {
            return;
        }
        if rpos + src.len() > ring.len() {
            return;
        }
        let out = if r == 0 {
            ring[rpos..rpos + src.len()].copy_from_slice(&src);
            ZSTD_insertBlock(&mut dctx, &ring[rpos..rpos + src.len()])
        } else {
            ZSTD_decompressBlock(&mut dctx, &mut ring[rpos..], &dst[..r])
        };
        assert!(!ZSTD_isError(out), "block does not decode: {}", ZSTD_getErrorName(out));
        if r != 0 {
            assert!(out == src.len() && ring[rpos..rpos + out] == src[..], "block decodes wrong");
        }
        rpos += src.len();
    }
}

/// Sequence API with arbitrary (mostly invalid) sequences.
fn sequences(o: &mut Ops, cctx: &mut ZSTD_CCtx) {
    use ZSTD_cParameter::*;
    let src = content(o);
    let n = o.byte() as usize % 64;
    let mut seqs = Vec::with_capacity(n + 1);
    for _ in 0..n {
        let kind = o.byte();
        seqs.push(ZSTD_Sequence {
            offset: if kind & 1 != 0 { o.u16() as u32 } else { o.u32() },
            litLength: if kind & 2 != 0 { o.byte() as u32 } else { o.u32() % 200_000 },
            matchLength: if kind & 4 != 0 { o.byte() as u32 } else { o.u32() % 200_000 },
            rep: (kind >> 4) as u32 % 4,
        });
    }
    if o.byte() % 2 == 0 {
        seqs.push(ZSTD_Sequence { offset: 0, litLength: src.len() as u32, matchLength: 0, rep: 0 });
    }
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_blockDelimiters, (o.byte() % 2) as i32);
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_validateSequences, (o.byte() % 2) as i32);
    let mut dst = vec![0u8; ZSTD_compressBound(src.len()) + 1024];
    if o.byte() % 2 == 0 {
        let r = ZSTD_compressSequences(cctx, &mut dst, &seqs, &src);
        if !ZSTD_isError(r) {
            // Without validation, invalid sequences may make an invalid
            // frame; decoding it must still be memory-safe.
            let mut d = ZSTD_createDCtx();
            let mut out = vec![0u8; src.len() + 64];
            let _ = ZSTD_decompressDCtx(&mut d, &mut out, &dst[..r]);
        }
    } else {
        let lits: Vec<u8> = src.iter().copied().take(o.u16() as usize).collect();
        let cap = lits.len() + o.byte() as usize;
        let mut litbuf = lits.clone();
        litbuf.resize(cap, 0);
        let _ = ZSTD_compressSequencesAndLiterals(cctx, &mut dst, &seqs, &litbuf[..lits.len()], cap.min(lits.len() + 32), src.len());
    }
    ZSTD_CCtx_reset(cctx, ZSTD_ResetDirective::ZSTD_reset_session_only);
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_blockDelimiters, 0);
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_validateSequences, 0);
}

fuzz_target!(|data: &[u8]| {
    let mut o = Ops { d: data, i: 0 };
    let d = dicts();
    let static_ctx = o.byte() % 4 == 0;
    let mut ws: Vec<u64> = Vec::new();
    let mut owned = ZSTD_createCCtx().unwrap();
    let cctx: &mut ZSTD_CCtx = if static_ctx {
        let size = ZSTD_estimateCStreamSize(19).max(ZSTD_estimateCCtxSize(19)) + (1 << 20);
        ws = vec![0u64; size / 8];
        let bytes = unsafe { std::slice::from_raw_parts_mut(ws.as_mut_ptr() as *mut u8, ws.len() * 8) };
        match ZSTD_initStaticCCtx(bytes) {
            Some(c) => c,
            None => &mut owned,
        }
    } else {
        &mut owned
    };
    let cdicts: Vec<Box<ZSTD_CDict>> =
        d.iter().enumerate().filter_map(|(i, x)| ZSTD_createCDict(x, [1, 5, 19][i % 3])).collect();
    let mut dict = Dict::None;
    let mut steps = 0;
    while !o.done() && steps < 10 {
        steps += 1;
        match o.byte() % 10 {
            0 | 1 => set_params(&mut o, cctx, !static_ctx),
            2 | 3 => streaming(&mut o, cctx, &mut dict, static_ctx),
            4 => {
                let i = o.byte() as usize % d.len();
                match o.byte() % 4 {
                    0 => {
                        ZSTD_CCtx_loadDictionary(cctx, &d[i]);
                        dict = Dict::Sticky(i);
                    }
                    1 if i < cdicts.len() => {
                        ZSTD_CCtx_refCDict(cctx, &cdicts[i]);
                        dict = Dict::Sticky(i);
                    }
                    2 => {
                        ZSTD_CCtx_refPrefix(cctx, &d[i]);
                        dict = Dict::Prefix(i);
                    }
                    _ => {
                        ZSTD_CCtx_loadDictionary(cctx, &[]);
                        dict = Dict::None;
                    }
                }
            }
            5 => bufferless(&mut o, cctx),
            6 => blocks(&mut o, cctx),
            7 => {
                sequences(&mut o, cctx);
                if let Dict::Prefix(_) = dict {
                    ZSTD_CCtx_refPrefix(cctx, &[]);
                    dict = Dict::None;
                }
            }
            8 => {
                let src = content(&mut o);
                let mut dst = vec![0u8; ZSTD_compressBound(src.len())];
                let r = ZSTD_compress2(cctx, &mut dst, &src);
                if ZSTD_isError(r) {
                    if let Dict::Prefix(_) = dict {
                        ZSTD_CCtx_refPrefix(cctx, &[]);
                    }
                } else {
                    match dict {
                        Dict::None => check(&dst[..r], &src, None, "compress2"),
                        Dict::Sticky(i) => check(&dst[..r], &src, Some(&d[i]), "compress2+dict"),
                        Dict::Prefix(i) => check_raw(&dst[..r], &src, Some(&d[i]), true, "compress2+prefix"),
                    }
                }
                if let Dict::Prefix(_) = dict {
                    dict = Dict::None;
                }
            }
            _ => {
                let both = o.byte() % 2 == 0;
                ZSTD_CCtx_reset(
                    cctx,
                    if both {
                        ZSTD_ResetDirective::ZSTD_reset_session_and_parameters
                    } else {
                        ZSTD_ResetDirective::ZSTD_reset_session_only
                    },
                );
                if both {
                    dict = Dict::None;
                }
            }
        }
    }
    drop(cdicts);
    let _ = &ws;
});
