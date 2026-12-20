//! Regressions for the eighth audit: multi-threaded compression and the
//! dictionary trainers with unusual public inputs.
#![allow(non_snake_case)]
use zstd_pure_rs::prelude::*;

fn samples(n: usize, seed: u32) -> (Vec<u8>, Vec<usize>) {
    let mut data = Vec::new();
    let mut sizes = Vec::new();
    let mut x = seed | 1;
    for i in 0..n {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let s = format!("{{\"id\":{i},\"k\":\"v{}\",\"t\":[{}, {}]}}", x % 97, x % 13, i % 7);
        let len = if i % 9 == 0 { 0 } else { s.len() - (x as usize % 5) };
        data.extend_from_slice(&s.as_bytes()[..len]);
        sizes.push(len);
    }
    (data, sizes)
}

/// Odd but representable trainer parameters (NaN / infinite split
/// points, huge k/d/steps/accel, zero-sized samples, tiny capacities)
/// return a result or an error code; none may panic.
#[test]
fn dict_trainers_survive_odd_parameters() {
    let (data, sizes) = samples(300, 7);
    let nb = sizes.len() as u32;
    let splits = [0.0, -1.0, 0.5, 1.0, 1.5, f64::NAN, f64::INFINITY, f64::MIN_POSITIVE, 1e-300];
    let ks = [0u32, 16, 200, u32::MAX];
    let ds = [0u32, 1, 5, 6, 8, 9, 16, u32::MAX];
    for cap in [0usize, 8, 256, 8192] {
        let mut dict = vec![0u8; cap];
        for &split in &splits {
            for &k in &ks {
                for &d in &ds {
                    let p = ZDICT_cover_params_t { k, d, steps: 2, splitPoint: split, ..Default::default() };
                    let _ = ZDICT_trainFromBuffer_cover(&mut dict, cap, &data, &sizes, nb, p);
                    let p = ZDICT_fastCover_params_t {
                        k,
                        d,
                        f: 12,
                        steps: 2,
                        accel: (k % 11) as u32,
                        splitPoint: split,
                        ..Default::default()
                    };
                    let _ = ZDICT_trainFromBuffer_fastCover(&mut dict, cap, &data, &sizes, nb, p);
                }
            }
            let mut p = ZDICT_cover_params_t { d: 8, steps: 3, splitPoint: split, ..Default::default() };
            let _ = ZDICT_optimizeTrainFromBuffer_cover(&mut dict, cap, &data, &sizes, nb, &mut p);
            let mut p = ZDICT_fastCover_params_t { d: 8, steps: 3, splitPoint: split, shrinkDict: 1, ..Default::default() };
            let _ = ZDICT_optimizeTrainFromBuffer_fastCover(&mut dict, cap, &data, &sizes, nb, &mut p);
        }
        for sel in [0u32, 1, 9, u32::MAX] {
            let p = ZDICT_legacy_params_t { selectivityLevel: sel, ..Default::default() };
            let _ = ZDICT_trainFromBuffer_legacy(&mut dict, cap, &data, &sizes, nb, p);
        }
        let _ = ZDICT_trainFromBuffer(&mut dict, cap, &data, &sizes, nb);
        let content = data[..cap.min(data.len())].to_vec();
        for level in [i32::MIN, -5, 0, 3, 22, i32::MAX] {
            let zp = ZDICT_params_t { compressionLevel: level, notificationLevel: 0, dictID: 0 };
            for size in [content.len(), content.len() + 5, usize::MAX, 0] {
                let _ = ZDICT_finalizeDictionary(&mut dict, cap, &content, size, &data, &sizes, nb, zp);
            }
        }
    }
}
