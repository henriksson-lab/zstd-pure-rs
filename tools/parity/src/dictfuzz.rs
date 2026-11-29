//! `dictfuzz [seed] [count]`: dictionary trainers and finalization on
//! adversarial sample sets (empty, single, identical, tiny, periodic,
//! random, many tiny samples, zero-length samples) with parameter
//! extremes; return codes and dictionary bytes compared against upstream.

use crate::c;
use crate::mtfuzz::Rng;
use zstd_pure_rs::prelude::*;

fn gen_samples(rng: &mut Rng, corpus: &[u8]) -> (Vec<u8>, Vec<usize>) {
    let nb = match rng.below(8) {
        0 => rng.below(3) as usize,
        1 => 1,
        2 => rng.range(2, 10) as usize,
        3 => rng.range(500, 3000) as usize,
        _ => rng.range(5, 400) as usize,
    };
    let shape = rng.below(9);
    let base: Vec<u8> = {
        let n = rng.range(0, 5000) as usize;
        let s = rng.below((corpus.len() - n) as u64) as usize;
        corpus[s..s + n].to_vec()
    };
    let maxlen = *rng.pick(&[1usize, 4, 8, 16, 100, 1000, 5000, 20000]);
    let mut data = Vec::new();
    let mut sizes = Vec::new();
    for _ in 0..nb {
        let len = if rng.chance(10) { 0 } else { rng.below(maxlen as u64 + 1) as usize };
        let start = data.len();
        match shape {
            0 => data.extend((0..len).map(|_| rng.next() as u8)),
            1 => data.extend(base.iter().cycle().take(len.min(base.len()))),
            2 => data.resize(start + len, 0),
            3 => {
                let p = rng.range(1, 64) as usize;
                data.extend((0..len).map(|i| (i % p) as u8));
            }
            4 => data.extend((0..len).map(|_| b"ab"[rng.below(2) as usize])),
            _ => {
                let s = rng.below((corpus.len() - len.min(corpus.len())) as u64) as usize;
                data.extend_from_slice(&corpus[s..s + len.min(corpus.len())]);
            }
        }
        sizes.push(data.len() - start);
    }
    // Keep the slow trainers bounded.
    let mut total = 0;
    let mut keep = 0;
    for &s in &sizes {
        if total + s > 1_500_000 {
            break;
        }
        total += s;
        keep += 1;
    }
    sizes.truncate(keep);
    data.truncate(total);
    (data, sizes)
}

fn zp(rng: &mut Rng) -> (c::ZDICT_params_t, ZDICT_params_t) {
    let level = *rng.pick(&[0, 0, 1, 3, 19, 22, -5, 100, -100000]);
    let id = if rng.chance(50) { 0 } else { rng.next() as u32 };
    let note = if rng.chance(15) { *rng.pick(&[1u32, 2, 3, 4, 1 << 31, u32::MAX]) } else { 0 };
    (
        c::ZDICT_params_t { compressionLevel: level, notificationLevel: note, dictID: id },
        ZDICT_params_t { compressionLevel: level, notificationLevel: note, dictID: id },
    )
}

fn pick_u32(rng: &mut Rng, vals: &[u32]) -> u32 {
    if rng.chance(15) { rng.next() as u32 } else { *rng.pick(vals) }
}

/// Whether upstream's context init would pass its total-size check but
/// compute a wrapped d-mer count from the training samples (documented
/// divergence; upstream then fails on an allocation, reads out of bounds or
/// divides by zero, so it is not run).
fn training_wraps(sizes: &[usize], d: u32, sp: f64, default_sp: f64) -> bool {
    let sp = if sp <= 0.0 { default_sp } else { sp };
    if sp >= 1.0 {
        return false;
    }
    let d = if d == 0 { 6 } else { d } as usize;
    let nb = sizes.len();
    let train = (nb as f64 * sp) as usize;
    let total: usize = sizes.iter().sum();
    let training: usize = sizes[..train.min(nb)].iter().sum();
    total >= d.max(8) && training < d.max(8)
}

pub fn dictfuzz(seed: u64, count: usize) -> usize {
    let corpus = crate::mtfuzz::corpus();
    let mut failures = 0;
    let mut stats = [0usize; 9];
    for i in 0..count {
        let s = seed.wrapping_add(i as u64);
        let mut rng = Rng::new(s);
        let (data, sizes) = gen_samples(&mut rng, &corpus);
        let nb = sizes.len() as u32;
        let cap = *rng.pick(&[0usize, 1, 100, 255, 256, 257, 1000, 4096, 16384, 65536, 200_000, 1 << 20]);
        let which = rng.below(9);
        let which = std::env::var("DICTFUZZ_ONLY").ok().and_then(|w| w.parse().ok()).unwrap_or(which);
        let (mut cd, mut rd) = (vec![0u8; cap], vec![0u8; cap]);
        let (cn, rn, what);
        match which {
            0 => {
                what = "default".to_string();
                cn = unsafe {
                    c::ZDICT_trainFromBuffer(cd.as_mut_ptr().cast(), cap, data.as_ptr().cast(), sizes.as_ptr(), nb)
                };
                rn = ZDICT_trainFromBuffer(&mut rd, cap, &data, &sizes, nb);
            }
            1 => {
                let sel = pick_u32(&mut rng, &[0, 1, 5, 9, 15, 31]);
                let (czp, rzp) = zp(&mut rng);
                what = format!("legacy sel{sel}");
                cn = unsafe {
                    c::ZDICT_trainFromBuffer_legacy(cd.as_mut_ptr().cast(), cap, data.as_ptr().cast(), sizes.as_ptr(), nb,
                        c::ZDICT_legacy_params_t { selectivityLevel: sel, zParams: czp })
                };
                rn = ZDICT_trainFromBuffer_legacy(&mut rd, cap, &data, &sizes, nb,
                    ZDICT_legacy_params_t { selectivityLevel: sel, zParams: rzp });
            }
            2 => {
                let k = pick_u32(&mut rng, &[0, 1, 6, 16, 50, 200, 1024, 2048, 100_000]);
                let d = pick_u32(&mut rng, &[0, 1, 4, 6, 8, 12, 16, 100]);
                let (czp, rzp) = zp(&mut rng);
                what = format!("cover k{k} d{d}");
                cn = unsafe {
                    c::ZDICT_trainFromBuffer_cover(cd.as_mut_ptr().cast(), cap, data.as_ptr().cast(), sizes.as_ptr(), nb,
                        c::ZDICT_cover_params_t { k, d, steps: 0, nbThreads: 1, splitPoint: 0.0, shrinkDict: 0,
                            shrinkDictMaxRegression: 0, zParams: czp })
                };
                rn = ZDICT_trainFromBuffer_cover(&mut rd, cap, &data, &sizes, nb,
                    ZDICT_cover_params_t { k, d, nbThreads: 1, zParams: rzp, ..Default::default() });
            }
            3 => {
                let k = pick_u32(&mut rng, &[0, 1, 6, 16, 50, 200, 1024, 2048, 100_000]);
                let d = pick_u32(&mut rng, &[0, 1, 4, 6, 8, 12, 16]);
                let f = *rng.pick(&[0u32, 1, 5, 10, 20, 31, 32]);
                let accel = pick_u32(&mut rng, &[0, 1, 2, 10, 11]);
                let sp = *rng.pick(&[0.0, 0.5, 0.75, 1.0, 1.5, -1.0, 0.01]);
                let (czp, rzp) = zp(&mut rng);
                what = format!("fastCover k{k} d{d} f{f} accel{accel} sp{sp}");
                cn = unsafe {
                    c::ZDICT_trainFromBuffer_fastCover(cd.as_mut_ptr().cast(), cap, data.as_ptr().cast(), sizes.as_ptr(), nb,
                        c::ZDICT_fastCover_params_t { k, d, f, steps: 0, nbThreads: 1, splitPoint: sp, accel,
                            shrinkDict: 0, shrinkDictMaxRegression: 0, zParams: czp })
                };
                rn = ZDICT_trainFromBuffer_fastCover(&mut rd, cap, &data, &sizes, nb,
                    ZDICT_fastCover_params_t { k, d, f, accel, splitPoint: sp, nbThreads: 1, zParams: rzp, ..Default::default() });
            }
            4 => {
                let k = pick_u32(&mut rng, &[0, 0, 8, 50, 200, 1024]);
                let d = pick_u32(&mut rng, &[0, 0, 6, 8, 16]);
                let steps = pick_u32(&mut rng, &[1, 2, 3, 4, 8]);
                let sp = *rng.pick(&[0.0, 0.5, 1.0, 0.01, 2.0]);
                let threads = *rng.pick(&[1u32, 1, 4]);
                let (czp, rzp) = zp(&mut rng);
                let mut cp = c::ZDICT_cover_params_t { k, d, steps, nbThreads: 1, splitPoint: sp, shrinkDict: rng.below(2) as u32,
                    shrinkDictMaxRegression: rng.below(20) as u32, zParams: czp };
                let mut rp = ZDICT_cover_params_t { k, d, steps, nbThreads: threads, splitPoint: sp, shrinkDict: cp.shrinkDict,
                    shrinkDictMaxRegression: cp.shrinkDictMaxRegression, zParams: rzp };
                rn = ZDICT_optimizeTrainFromBuffer_cover(&mut rd, cap, &data, &sizes, nb, &mut rp);
                cn = if training_wraps(&sizes, d, sp, 1.0) && ZSTD_isError(rn) {
                    rn
                } else {
                    unsafe {
                        c::ZDICT_optimizeTrainFromBuffer_cover(cd.as_mut_ptr().cast(), cap, data.as_ptr().cast(), sizes.as_ptr(), nb, &mut cp)
                    }
                };
                what = format!("optimize cover k{k} d{d} steps{steps} sp{sp} -> C k{} d{} / Rust k{} d{}", cp.k, cp.d, rp.k, rp.d);
            }
            5 => {
                let k = pick_u32(&mut rng, &[0, 0, 8, 50, 200, 1024]);
                let d = pick_u32(&mut rng, &[0, 0, 6, 8]);
                let f = *rng.pick(&[0u32, 0, 5, 20, 31]);
                let accel = pick_u32(&mut rng, &[0, 1, 5, 10]);
                let steps = pick_u32(&mut rng, &[1, 2, 4, 8]);
                let sp = *rng.pick(&[0.0, 0.5, 1.0, 0.01]);
                let threads = *rng.pick(&[1u32, 1, 4]);
                let (czp, rzp) = zp(&mut rng);
                let mut cp = c::ZDICT_fastCover_params_t { k, d, f, steps, nbThreads: 1, splitPoint: sp, accel,
                    shrinkDict: rng.below(2) as u32, shrinkDictMaxRegression: rng.below(20) as u32, zParams: czp };
                let mut rp = ZDICT_fastCover_params_t { k, d, f, steps, nbThreads: threads, splitPoint: sp, accel,
                    shrinkDict: cp.shrinkDict, shrinkDictMaxRegression: cp.shrinkDictMaxRegression, zParams: rzp };
                rn = ZDICT_optimizeTrainFromBuffer_fastCover(&mut rd, cap, &data, &sizes, nb, &mut rp);
                cn = if training_wraps(&sizes, d, sp, 0.75) && ZSTD_isError(rn) {
                    rn
                } else {
                    unsafe {
                        c::ZDICT_optimizeTrainFromBuffer_fastCover(cd.as_mut_ptr().cast(), cap, data.as_ptr().cast(), sizes.as_ptr(), nb, &mut cp)
                    }
                };
                what = format!("optimize fastCover k{k} d{d} f{f} a{accel} steps{steps} sp{sp} -> C k{} d{} f{} / Rust k{} d{} f{}",
                    cp.k, cp.d, cp.f, rp.k, rp.d, rp.f);
            }
            8 => {
                // addEntropyTablesFromBuffer: content at the end of the buffer
                let n = (*rng.pick(&[0usize, 1, 8, 100, 1000, 5000, 70000])).min(cap);
                let st = rng.below((corpus.len() - n) as u64) as usize;
                cd[cap - n..].copy_from_slice(&corpus[st..st + n]);
                rd[cap - n..].copy_from_slice(&corpus[st..st + n]);
                what = format!("addEntropyTables content{n}");
                if cap < 8 {
                    // Upstream writes the 8-byte header past such a buffer.
                    cn = 0;
                    rn = 0;
                } else {
                    cn = unsafe {
                        c::ZDICT_addEntropyTablesFromBuffer(cd.as_mut_ptr().cast(), n, cap, data.as_ptr().cast(),
                            sizes.as_ptr(), nb)
                    };
                    rn = ZDICT_addEntropyTablesFromBuffer(&mut rd, n, cap, &data, &sizes, nb);
                }
            }
            _ => {
                // finalizeDictionary with arbitrary content (possibly larger than capacity)
                let n = *rng.pick(&[0usize, 1, 7, 8, 100, 1000, 5000, 70000]);
                let st = rng.below((corpus.len() - n) as u64) as usize;
                let content = corpus[st..st + n].to_vec();
                let (czp, rzp) = zp(&mut rng);
                what = format!("finalize content{n}");
                cn = unsafe {
                    c::ZDICT_finalizeDictionary(cd.as_mut_ptr().cast(), cap, content.as_ptr().cast(), content.len(),
                        data.as_ptr().cast(), sizes.as_ptr(), nb, czp)
                };
                rn = ZDICT_finalizeDictionary(&mut rd, cap, &content, content.len(), &data, &sizes, nb, rzp);
            }
        }
        stats[which as usize] += 1;
        let ok = cn == rn && (c::is_error(cn) || cd[..cn] == rd[..rn]);
        let show = |n: usize| if c::is_error(n) { c::err_name(n) } else { n.to_string() };
        // Documented divergences (docs/PARITY_STATUS.md), both sides fail:
        // f > FASTCOVER_MAX_F in the optimizer (upstream allocates 2^f
        // counters, UB past 63), and COVER/FASTCOVER context init checking
        // the training part of the samples (upstream checks the total, then
        // wraps). Upstream's error depends on its allocator there.
        let rname = ZSTD_getErrorName(rn);
        let known = !ok
            && c::is_error(cn)
            && ZSTD_isError(rn)
            && ((rname == "Parameter is out of bound" && what.contains(" f") && what.split(" f").nth(1)
                    .and_then(|x| x.split(' ').next()).and_then(|x| x.parse::<u64>().ok()).is_some_and(|f| f > 31))
                || rname == "Src size is incorrect");
        if known {
            if std::env::var_os("DICTFUZZ_VERBOSE").is_some() {
                println!("seed {s}: known divergence {what}: C {} Rust {}", show(cn), show(rn));
            }
        } else if !ok {
            failures += 1;
            let first = cd.iter().zip(rd.iter()).position(|(a, b)| a != b);
            println!("seed {s}: DIFF {what} cap {cap} nb {nb} total {}: C {} Rust {} first diff {first:?}",
                data.len(), show(cn), show(rn));
        } else if std::env::var_os("DICTFUZZ_VERBOSE").is_some() {
            println!("seed {s}: ok {what} cap {cap} nb {nb} total {}: {}", data.len(), show(cn));
        }
    }
    println!("dictfuzz: {count} cases {stats:?}, {failures} failures");
    failures
}

/// Fixed regression inputs (tests/audit_round7_mtdict.rs): upstream's results.
pub fn dictcheck() {
    let mut data = Vec::new();
    let mut sizes = Vec::new();
    for i in 0..200usize {
        let s = format!("{{\"id\": {i}, \"name\": \"user{}\", \"tags\": [\"alpha\", \"beta{}\"], \"score\": {}}}",
            i * 7 % 13, i % 5, i * 31 % 97);
        data.extend_from_slice(s.as_bytes());
        sizes.push(s.len());
    }
    let nb = sizes.len() as u32;
    let zc = || c::ZDICT_params_t { compressionLevel: 0, notificationLevel: 0, dictID: 0 };
    for (cap, k, d, sp) in [(100usize, 200u32, 8u32, 0.0), (1000, 1024, 8, 0.0), (1000, 1024, 8, 0.01), (4096, 0, 8, 0.01)] {
        let mut buf = vec![0u8; cap];
        let mut cp = c::ZDICT_cover_params_t { k, d, steps: 1, nbThreads: 1, splitPoint: sp, shrinkDict: 0, shrinkDictMaxRegression: 0, zParams: zc() };
        let n = unsafe { c::ZDICT_optimizeTrainFromBuffer_cover(buf.as_mut_ptr().cast(), cap, data.as_ptr().cast(), sizes.as_ptr(), nb, &mut cp) };
        println!("cover cap {cap} k {k} d {d} sp {sp}: {}", if c::is_error(n) { c::err_name(n) } else { n.to_string() });
        let mut fp = c::ZDICT_fastCover_params_t { k, d, f: 0, steps: 1, nbThreads: 1, splitPoint: sp, accel: 0, shrinkDict: 0, shrinkDictMaxRegression: 0, zParams: zc() };
        let n = unsafe { c::ZDICT_optimizeTrainFromBuffer_fastCover(buf.as_mut_ptr().cast(), cap, data.as_ptr().cast(), sizes.as_ptr(), nb, &mut fp) };
        println!("fastCover cap {cap} k {k} d {d} sp {sp}: {}", if c::is_error(n) { c::err_name(n) } else { n.to_string() });
    }
}
