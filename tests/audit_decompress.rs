//! Deterministic malformed-input smoke coverage for public decoder APIs.
//! These cases check bounded results and panic-free error handling; they
//! complement, rather than replace, the sanitizer fuzz targets.
use zstd_pure_rs::prelude::*;

#[test]
fn malformed_frames_do_not_panic() {
    let mut x = 7u32;
    let src: Vec<u8> = (0..16000)
        .map(|i| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            if i % 13 == 0 {
                (x >> 24) as u8
            } else {
                b"lorem ipsum zstandard "[(x as usize >> 16) % 21]
            }
        })
        .collect();
    let mut c = vec![0; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress(&mut c, &src, 3);
    assert!(!ZSTD_isError(n));
    c.truncate(n);
    let mut out = vec![0; src.len() + 300000];
    for k in 0..20000 {
        let mut frame = c.clone();
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        let pos = x as usize % frame.len();
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        frame[pos] ^= (x >> 16) as u8;
        if k % 3 == 0 {
            frame.truncate((x as usize >> 8) % (frame.len() + 1));
        }
        let capacity = [0, 1, 63, src.len(), out.len()][k % 5];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ZSTD_decompress(&mut out[..capacity], &frame)
        }));
        assert!(
            result.is_ok(),
            "mutation {k}, pos {pos}, len {}, capacity {capacity}",
            frame.len()
        );
        let decoded = result.unwrap();
        assert!(ZSTD_isError(decoded) || decoded <= capacity);
        if k % 10 == 0 {
            let mut dctx = ZSTD_createDCtx();
            ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_windowLogMax, 20);
            let mut input_pos = 0;
            let mut buf = [0u8; 257];
            for _ in 0..256 {
                let mut output_pos = 0;
                let before = input_pos;
                let rc = ZSTD_decompressStream(
                    &mut dctx,
                    &mut buf,
                    &mut output_pos,
                    &frame,
                    &mut input_pos,
                );
                assert!(output_pos <= buf.len() && input_pos <= frame.len());
                if ZSTD_isError(rc) || rc == 0 || (before == input_pos && output_pos == 0) {
                    break;
                }
            }
        }
    }
}

#[test]
fn short_block_bodies_and_dictionary_headers_do_not_panic() {
    let mut out = [0u8; 256];
    for first in 0..=u8::MAX {
        let bytes = [first, 0, 0, 0, 0, 0, 0, 0];
        for len in 0..=bytes.len() {
            let mut dctx = ZSTD_createDCtx();
            let result = ZSTD_decompressBlock(&mut dctx, &mut out, &bytes[..len]);
            assert!(ZSTD_isError(result) || result <= out.len());
        }
        // A real dictionary magic prefix makes the decoder parse entropy
        // tables rather than accepting this as an arbitrary raw dictionary.
        let mut dict = [0u8; 40];
        dict[..4].copy_from_slice(&ZSTD_MAGIC_DICTIONARY.to_le_bytes());
        dict[4..8].copy_from_slice(&1u32.to_le_bytes());
        dict[8] = first;
        for len in [4, 8, 9, 16, 40] {
            let _ = ZSTD_createDDict(&dict[..len]);
            let mut dctx = ZSTD_createDCtx();
            let _ = ZSTD_decompressBegin_usingDict(&mut dctx, &dict[..len]);
        }
    }
}
