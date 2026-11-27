//! Static contexts under Miri. They are leaked by design (upstream never
//! frees them either), so run this file with leak checks off:
//! `MIRIFLAGS=-Zmiri-ignore-leaks cargo +nightly miri test --test miri_static`
use zstd_pure_rs::prelude::*;

fn data(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed;
    (0..n)
        .map(|i| {
            x = x.wrapping_mul(1103515245).wrapping_add(12345);
            if i % 5 == 0 { (x >> 16) as u8 } else { b"static workspace "[i % 17] }
        })
        .collect()
}

fn roundtrip_with(cctx: &mut ZSTD_CCtx, src: &[u8]) {
    let mut comp = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compressCCtx(cctx, &mut comp, src, 1);
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
    let mut out = vec![0u8; src.len()];
    assert_eq!(ZSTD_decompress(&mut out, &comp[..n]), src.len());
    assert_eq!(out, src);
}

#[test]
fn miri_static_contexts() {
    let mut ws = vec![0u64; (1 << 20) / 8];
    // SAFETY: any bytes are valid u8; the u64 buffer provides alignment.
    let bytes: &mut [u8] =
        unsafe { std::slice::from_raw_parts_mut(ws.as_mut_ptr() as *mut u8, ws.len() * 8) };
    {
        let cctx = ZSTD_initStaticCCtx(bytes).expect("static cctx");
        roundtrip_with(cctx, &data(800, 7));
    }
    // The caller may read its workspace again once the context's borrow ends.
    assert!(bytes.iter().map(|&b| b as u64).sum::<u64>() < u64::MAX);
    {
        let dctx = ZSTD_initStaticDCtx(bytes).expect("static dctx");
        let src = data(800, 8);
        let mut comp = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress(&mut comp, &src, 3);
        let mut out = vec![0u8; src.len()];
        assert_eq!(ZSTD_decompressDCtx(dctx, &mut out, &comp[..n]), src.len());
    }
    assert!(bytes.iter().map(|&b| b as u64).sum::<u64>() < u64::MAX);
}
