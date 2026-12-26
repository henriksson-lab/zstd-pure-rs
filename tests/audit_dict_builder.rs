//! Dictionary training entry points must validate caller-supplied lengths.
use zstd_pure_rs::prelude::*;

#[test]
fn optimizers_treat_nan_split_point_as_one() {
    // Upstream checks `splitPoint <= 0 || splitPoint > 1`, which NaN passes,
    // and then uses all samples for training (as `splitPoint == 1.0`).
    let samples: Vec<u8> = (0..4096u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8 % 17).collect();
    let sizes = [512; 8];
    let cover = |split: f64| {
        let mut dict = [0; 1024];
        let mut params = ZDICT_cover_params_t { k: 64, d: 8, splitPoint: split, ..Default::default() };
        let n = ZDICT_optimizeTrainFromBuffer_cover(&mut dict, 1024, &samples, &sizes, 8, &mut params);
        (n, dict)
    };
    let fast = |split: f64| {
        let mut dict = [0; 1024];
        let mut params =
            ZDICT_fastCover_params_t { k: 64, d: 8, f: 8, splitPoint: split, ..Default::default() };
        let n = ZDICT_optimizeTrainFromBuffer_fastCover(&mut dict, 1024, &samples, &sizes, 8, &mut params);
        (n, dict)
    };
    for (nan, one) in [(cover(f64::NAN), cover(1.0)), (fast(f64::NAN), fast(1.0))] {
        assert!(!ZSTD_isError(nan.0), "{}", ZSTD_getErrorName(nan.0));
        assert_eq!(nan.0, one.0);
        assert_eq!(nan.1[..nan.0], one.1[..one.0]);
    }
}

#[test]
fn fastcover_rejects_sample_extents_outside_input() {
    let mut dict = [0u8; 256];
    let result = ZDICT_trainFromBuffer_fastCover(
        &mut dict,
        256,
        &[1],
        &[8; 5],
        5,
        ZDICT_fastCover_params_t {
            k: 8,
            d: 6,
            f: 6,
            ..Default::default()
        },
    );
    assert!(ZSTD_isError(result));
}

#[test]
fn legacy_trainer_on_noise_periodic_samples_stays_in_bounds() {
    // Samples repeating the trainer's own 32-byte guard noise made
    // ZDICT_count read past the buffer (as upstream does). Recreate the
    // noise as ZDICT_fillNoise does.
    let mut noise = [0u8; 32];
    let prime1: u32 = 2654435761;
    let prime2: u32 = 2246822519;
    let mut acc = prime1;
    for b in noise.iter_mut() {
        acc = acc.wrapping_mul(prime2);
        *b = (acc >> 21) as u8;
    }
    let samples = noise.repeat(20);
    let mut dict = [0u8; 1024];
    // No panic either (upstream reads out of bounds while scanning the
    // suffix array past its sentinels).
    let _ = ZDICT_trainFromBuffer_legacy(&mut dict, 1024, &samples, &[64; 10], 10, Default::default());
}
