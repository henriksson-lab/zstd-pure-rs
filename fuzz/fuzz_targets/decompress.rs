#![no_main]
//! Differential decoder fuzzing against upstream: for any input, one-shot
//! and streaming decoding must agree with upstream on success/failure and,
//! on success, on the bytes. Built with AddressSanitizer by cargo-fuzz, so
//! out-of-bounds accesses in the port's unsafe code are caught too.
use libfuzzer_sys::fuzz_target;
use zstd_pure_rs::prelude::*;

#[path = "c.rs"]
mod c;

const CAP: usize = 1 << 20;

fuzz_target!(|data: &[u8]| {
    if data.is_empty() {
        return;
    }
    let chunk = 1 + data[0] as usize * 37;
    let src = &data[1..];
    let expect = c::decode(src, CAP, None);

    // One-shot.
    let mut d = ZSTD_createDCtx();
    ZSTD_DCtx_setParameter(&mut d, ZSTD_dParameter::ZSTD_d_windowLogMax, 20);
    let mut out = vec![0u8; CAP];
    let n = ZSTD_decompressDCtx(&mut d, &mut out, src);
    let got = if ERR_isError(n) { Err(()) } else { Ok(out[..n].to_vec()) };
    assert_eq!(got.is_ok(), expect.is_ok(), "one-shot success differs from upstream");
    if let (Ok(a), Ok(b)) = (&got, &expect) {
        assert!(a == b, "one-shot output differs from upstream");
    }

    // Streaming in chunks; must not panic, and a full success must match.
    let mut d = ZSTD_createDCtx();
    ZSTD_DCtx_setParameter(&mut d, ZSTD_dParameter::ZSTD_d_windowLogMax, 20);
    let mut buf = vec![0u8; 4096];
    let mut streamed = Vec::new();
    let (mut ip, mut isize) = (0usize, 0usize);
    let mut done = false;
    for _ in 0..100_000 {
        isize = (ip + chunk).min(src.len()).max(isize);
        let mut op = 0usize;
        let r = ZSTD_decompressStream(&mut d, &mut buf, &mut op, &src[..isize], &mut ip);
        if ERR_isError(r) {
            break;
        }
        streamed.extend_from_slice(&buf[..op]);
        if streamed.len() > CAP {
            break;
        }
        if r == 0 && ip == src.len() {
            done = true;
            break;
        }
        if op == 0 && ip == src.len() && isize == src.len() {
            break; // truncated input
        }
    }
    if done {
        if let Ok(b) = &expect {
            assert!(&streamed == b, "streaming output differs from upstream one-shot");
        }
    }
});
