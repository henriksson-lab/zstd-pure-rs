#![no_main]
//! Stateful decoder-API fuzzing (memory safety, no differential): real
//! frames and blocks, optionally mutated, decoded through random sequences
//! of the bufferless API (`ZSTD_decompressContinue`, `_into_history`), the
//! block API with scattered or contiguous output, stable-output and
//! buffered streaming, static contexts, interleaved with dictionary and
//! DDict changes and resets in the middle of frames. Built with
//! AddressSanitizer by cargo-fuzz: any out-of-bounds access, use after
//! free or panic is a finding. Valid unmutated frames decoded without
//! interference must also decode to their content.
use libfuzzer_sys::fuzz_target;
use std::sync::OnceLock;
use zstd_pure_rs::prelude::*;

struct Corpus {
    contents: Vec<Vec<u8>>,
    dicts: Vec<Vec<u8>>,
    ddicts: Vec<Box<ZSTD_DDict>>,
    /// (frame, content index, dict index or usize::MAX)
    frames: Vec<(Vec<u8>, usize, usize)>,
    /// (blocks, content index, dict index): block-API compressed blocks
    blocks: Vec<(Vec<Vec<u8>>, usize, usize)>,
}

fn content(seed: u32, len: usize) -> Vec<u8> {
    let words: [&[u8]; 6] = [b"alpha ", b"beta ", b"gamma\n", b"0123456789", b"zstd ", b"the quick brown fox "];
    let mut s = seed.wrapping_mul(2654435761) | 1;
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        if s % 9 == 0 {
            out.push(s as u8);
        } else {
            out.extend_from_slice(words[(s % 6) as usize]);
        }
    }
    out.truncate(len);
    out
}

fn corpus() -> &'static Corpus {
    static C: OnceLock<Corpus> = OnceLock::new();
    C.get_or_init(|| {
        let contents = vec![content(1, 3000), content(2, 300_000), content(3, 70_000), Vec::new()];
        let mut dicts = vec![content(7, 4000), content(8, 40_000)];
        // a zstd-format dictionary
        let samples: Vec<u8> = (0..200u32).flat_map(|i| content(100 + i, 300)).collect();
        let sizes = vec![300usize; 200];
        let mut zd = vec![0u8; 8192];
        let n = ZDICT_trainFromBuffer(&mut zd, 8192, &samples, &sizes, 200);
        if ZDICT_isError(n) == 0 {
            zd.truncate(n);
            dicts.push(zd);
        }
        let ddicts = dicts.iter().map(|d| ZSTD_createDDict(d).unwrap()).collect();
        let mut frames = Vec::new();
        let mut blocks = Vec::new();
        for (ci, c) in contents.iter().enumerate() {
            for di in [usize::MAX, 0, 1, dicts.len() - 1] {
                for (level, checksum, wlog) in [(1, 0, 0), (3, 1, 17), (19, 1, 0), (-3, 0, 10)] {
                    let mut cctx = ZSTD_createCCtx().unwrap();
                    use ZSTD_cParameter::*;
                    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_compressionLevel, level);
                    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_checksumFlag, checksum);
                    if wlog != 0 {
                        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_windowLog, wlog);
                    }
                    if di != usize::MAX {
                        ZSTD_CCtx_loadDictionary(&mut cctx, &dicts[di]);
                    }
                    let mut dst = vec![0u8; ZSTD_compressBound(c.len())];
                    let n = ZSTD_compress2(&mut cctx, &mut dst, c);
                    if !ZSTD_isError(n) {
                        dst.truncate(n);
                        frames.push((dst, ci, di));
                    }
                }
                // block API
                let mut cctx = ZSTD_createCCtx().unwrap();
                let rc = if di == usize::MAX {
                    ZSTD_compressBegin(&mut cctx, 3)
                } else {
                    ZSTD_compressBegin_usingDict(&mut cctx, &dicts[di], 3)
                };
                if !ZSTD_isError(rc) {
                    let mut bl = Vec::new();
                    for chunk in c.chunks(20_000).take(8) {
                        let mut out = vec![0u8; 140_000];
                        let n = ZSTD_compressBlock(&mut cctx, &mut out, chunk);
                        if ZSTD_isError(n) {
                            break;
                        }
                        out.truncate(n);
                        bl.push(out);
                    }
                    blocks.push((bl, ci, di));
                }
            }
        }
        Corpus { contents, dicts, ddicts, frames, blocks }
    })
}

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
    fn done(&self) -> bool {
        self.i >= self.d.len()
    }
}

/// A random context-level action that may happen between calls.
fn interfere(o: &mut Ops, dctx: &mut ZSTD_DCtx, c: &Corpus) -> bool {
    let b = o.byte();
    if b < 200 {
        return false;
    }
    match b % 9 {
        0 => {
            let i = o.byte() as usize % c.ddicts.len();
            ZSTD_DCtx_refDDict(dctx, &c.ddicts[i]);
        }
        1 => {
            let i = o.byte() as usize % c.dicts.len();
            ZSTD_DCtx_loadDictionary(dctx, &c.dicts[i]);
        }
        2 => {
            let i = o.byte() as usize % c.dicts.len();
            ZSTD_DCtx_refPrefix(dctx, &c.dicts[i][..c.dicts[i].len().min(1000)]);
        }
        3 => {
            ZSTD_DCtx_reset(dctx, ZSTD_DResetDirective::ZSTD_reset_session_only);
        }
        4 => {
            ZSTD_DCtx_reset(dctx, ZSTD_DResetDirective::ZSTD_reset_parameters);
        }
        5 => {
            ZSTD_DCtx_reset(dctx, ZSTD_DResetDirective::ZSTD_reset_session_and_parameters);
        }
        6 => {
            ZSTD_DCtx_loadDictionary(dctx, &[]);
        }
        7 => {
            let v = o.byte() as i32 % 2;
            ZSTD_DCtx_setParameter(dctx, ZSTD_dParameter::ZSTD_d_refMultipleDDicts, v);
        }
        _ => {
            let v = 10 + o.byte() as i32 % 18;
            ZSTD_DCtx_setParameter(dctx, ZSTD_dParameter::ZSTD_d_windowLogMax, v);
        }
    }
    true
}

fn mutate(o: &mut Ops, mut v: Vec<u8>) -> (Vec<u8>, bool) {
    let n = o.byte() % 4;
    let mut changed = false;
    for _ in 0..n {
        if v.is_empty() {
            break;
        }
        let pos = o.u16() as usize % v.len();
        let x = o.byte();
        if x != 0 {
            v[pos] ^= x;
            changed = true;
        }
    }
    if o.byte() == 255 && !v.is_empty() {
        let cut = o.u16() as usize % v.len();
        v.truncate(cut);
        changed = true;
    }
    (v, changed)
}

/// Bufferless decoding of one frame.
fn bufferless(o: &mut Ops, dctx: &mut ZSTD_DCtx, c: &Corpus) {
    let fi = o.u16() as usize % c.frames.len();
    let (frame, ci, di) = &c.frames[fi];
    let (frame, mutated) = mutate(o, frame.clone());
    let begin = o.byte() % 3;
    let rc = match (begin, *di) {
        (0, d) if d != usize::MAX => ZSTD_decompressBegin_usingDict(dctx, &c.dicts[d]),
        (1, d) if d != usize::MAX => ZSTD_decompressBegin_usingDDict(dctx, &c.ddicts[d]),
        _ => ZSTD_decompressBegin(dctx),
    };
    if ZSTD_isError(rc) {
        return;
    }
    // Output layout: one ring buffer, or a fresh buffer per call, or the
    // in-history variant.
    let layout = o.byte() % 3;
    let ring_size = [1usize << 17, 1 << 18, 1 << 20, 600_000][o.byte() as usize % 4];
    let mut ring = vec![0u8; ring_size];
    let mut rpos = 0usize;
    let mut out = Vec::new();
    let mut ip = 0usize;
    let mut interfered = false;
    for _ in 0..10_000 {
        let n = ZSTD_nextSrcSizeToDecompress(dctx);
        if n == 0 || ip + n > frame.len() {
            break;
        }
        let src = &frame[ip..ip + n];
        let r = match layout {
            0 => {
                if rpos + (1 << 17) > ring.len() {
                    rpos = 0;
                }
                let r = ZSTD_decompressContinue(dctx, &mut ring[rpos..], src);
                if !ZSTD_isError(r) {
                    out.extend_from_slice(&ring[rpos..rpos + r]);
                    rpos += r;
                }
                r
            }
            1 => {
                let mut buf = vec![0u8; (1 << 17) + o.byte() as usize];
                let r = ZSTD_decompressContinue(dctx, &mut buf, src);
                if !ZSTD_isError(r) {
                    out.extend_from_slice(&buf[..r]);
                }
                r
            }
            _ => match ZSTD_decompressContinue_into_history(dctx, src) {
                Ok(p) => {
                    out.extend_from_slice(p);
                    p.len()
                }
                Err(e) => e,
            },
        };
        if ZSTD_isError(r) {
            return;
        }
        ip += n;
        if out.len() > 1 << 21 {
            return;
        }
        interfered |= interfere(o, dctx, c);
    }
    if !mutated && !interfered && begin < 2 && ip == frame.len() {
        assert!(out == c.contents[*ci], "bufferless decode of a valid frame differs");
    }
}

/// Block-level API on a block session.
fn blockapi(o: &mut Ops, dctx: &mut ZSTD_DCtx, c: &Corpus) {
    if c.blocks.is_empty() {
        return;
    }
    let bi = o.u16() as usize % c.blocks.len();
    let (blocks, _ci, di) = &c.blocks[bi];
    let rc = match (o.byte() % 2, *di) {
        (0, d) if d != usize::MAX => ZSTD_decompressBegin_usingDict(dctx, &c.dicts[d]),
        (1, d) if d != usize::MAX => ZSTD_decompressBegin_usingDDict(dctx, &c.ddicts[d]),
        _ => ZSTD_decompressBegin(dctx),
    };
    if ZSTD_isError(rc) {
        return;
    }
    let mut big = vec![0u8; 1 << 20];
    let mut pos = 0usize;
    for b in blocks {
        let (b, _) = mutate(o, b.clone());
        let mode = o.byte() % 4;
        let r = match mode {
            0 | 1 => {
                if pos + (1 << 17) > big.len() {
                    pos = 0;
                }
                let r = ZSTD_decompressBlock(dctx, &mut big[pos..pos + (1 << 17)], &b);
                if !ZSTD_isError(r) {
                    pos += r;
                }
                r
            }
            2 => {
                let mut buf = vec![0u8; 1 << 17];
                ZSTD_decompressBlock(dctx, &mut buf, &b)
            }
            _ => {
                let n = (o.u16() as usize).min(b.len());
                ZSTD_insertBlock(dctx, &b[..n])
            }
        };
        if ZSTD_isError(r) {
            return;
        }
        interfere(o, dctx, c);
    }
}

/// Streaming, buffered or stable output.
fn streaming(o: &mut Ops, dctx: &mut ZSTD_DCtx, c: &Corpus, stable_allowed: bool) {
    let fi = o.u16() as usize % c.frames.len();
    let (frame, _ci, di) = &c.frames[fi];
    let (frame, _) = mutate(o, frame.clone());
    let stable = stable_allowed && o.byte() % 2 == 0;
    ZSTD_DCtx_reset(dctx, ZSTD_DResetDirective::ZSTD_reset_session_only);
    ZSTD_DCtx_setParameter(dctx, ZSTD_dParameter::ZSTD_d_stableOutBuffer, stable as i32);
    if *di != usize::MAX && o.byte() % 4 != 0 {
        if o.byte() % 2 == 0 {
            ZSTD_DCtx_refDDict(dctx, &c.ddicts[*di]);
        } else {
            ZSTD_DCtx_loadDictionary(dctx, &c.dicts[*di]);
        }
    }
    let inc = 1 + o.u16() as usize % 5000;
    let outc = 1 + o.u16() as usize % 70_000;
    let mut out = vec![0u8; if stable { 400_000 } else { outc }];
    let (mut ip, mut isize, mut op) = (0usize, 0usize, 0usize);
    for _ in 0..200_000 {
        isize = (ip + inc).min(frame.len()).max(isize);
        if !stable {
            op = 0;
        }
        let r = ZSTD_decompressStream(dctx, &mut out, &mut op, &frame[..isize], &mut ip);
        if ZSTD_isError(r) {
            return;
        }
        if r == 0 && ip == frame.len() {
            return;
        }
        if ip == frame.len() && isize == frame.len() && (op == 0 || (stable && op == out.len())) {
            return;
        }
        if !stable && o.byte() == 7 {
            // Interference while a frame is in progress is refused or
            // applies to the next frame.
            interfere(o, dctx, c);
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let c = corpus();
    let mut o = Ops { d: data, i: 0 };
    let static_ctx = o.byte() % 4 == 0;
    let mut ws = vec![0u64; ZSTD_estimateDStreamSize(1 << 20) / 8 + 1];
    let mut owned = ZSTD_createDCtx();
    let dctx: &mut ZSTD_DCtx = if static_ctx {
        let bytes = unsafe { std::slice::from_raw_parts_mut(ws.as_mut_ptr() as *mut u8, ws.len() * 8) };
        match ZSTD_initStaticDCtx(bytes) {
            Some(d) => d,
            None => &mut owned,
        }
    } else {
        &mut owned
    };
    let mut steps = 0;
    while !o.done() && steps < 12 {
        steps += 1;
        match o.byte() % 5 {
            0 | 1 => bufferless(&mut o, dctx, c),
            2 => blockapi(&mut o, dctx, c),
            3 => streaming(&mut o, dctx, c, true),
            _ => {
                interfere(&mut o, dctx, c);
            }
        }
    }
});
