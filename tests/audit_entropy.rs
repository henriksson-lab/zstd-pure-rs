//! Public-interface regressions for the entropy and checksum safety audit.
use zstd_pure_rs::common::xxhash::*;

#[test]
fn xxhash_update_rejects_invalid_public_buffer_lengths_without_mutating_state() {
    for memsize in [33, 32, u32::MAX] {
        for input in [&b""[..], &b"x"[..], &[42u8; 40][..]] {
            let mut state = XXH64_state_t::default();
            XXH64_reset(&mut state, 7);
            state.memsize = memsize;
            let before = state.clone();

            assert_eq!(XXH64_update(&mut state, input), XXH_ERROR);
            assert_eq!(state.total_len, before.total_len);
            assert_eq!(state.memsize, before.memsize);
            assert_eq!(state.mem64, before.mem64);
            assert_eq!(
                (state.v1, state.v2, state.v3, state.v4),
                (before.v1, before.v2, before.v3, before.v4)
            );

            // A reset must recover the state after rejection.
            XXH64_reset(&mut state, 7);
            assert_eq!(XXH64_update(&mut state, b"valid input"), XXH_OK);
            assert_eq!(XXH64_digest(&state), XXH64(b"valid input", 7));
        }
    }
}

#[test]
fn xxhash_digest_accepts_arbitrary_public_state_fields() {
    for total_len in [0, 1, 31, 32, u64::MAX] {
        for memsize in [0, 31, 32, u32::MAX] {
            let state = XXH64_state_t {
                total_len,
                memsize,
                v1: u64::MAX,
                v2: u64::MAX,
                v3: u64::MAX,
                v4: u64::MAX,
                mem64: [255; 32],
            };
            let _ = XXH64_digest(&state);
        }
    }
}
