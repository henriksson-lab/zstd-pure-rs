#![no_main]
//! Compression correctness fuzzing: compress arbitrary data with arbitrary
//! parameters, chunking and flushes; the frame must decode back to the input
//! with upstream's decoder and with the port's own.
use libfuzzer_sys::fuzz_target;
use zstd_pure_rs::prelude::*;

#[path = "c.rs"]
mod c;

fuzz_target!(|data: &[u8]| {
    if data.len() < 8 {
        return;
    }
    let (cfg, src) = data.split_at(8);
    let level = (cfg[0] as i32 % 27) - 4; // -4..=22
    let use_dict = cfg[1] & 1 != 0;
    let checksum = (cfg[1] >> 1) & 1;
    let window = if cfg[1] & 4 != 0 { 10 + (cfg[2] as i32 % 10) } else { 0 };
    let strategy = if cfg[1] & 8 != 0 { 1 + (cfg[3] as i32 % 9) } else { 0 };
    let ldm = if cfg[1] & 16 != 0 { 1 } else { 0 };
    let inc = 1 + (cfg[4] as usize) * 97;
    let outc = 1 + (cfg[5] as usize) * 61;
    let flush_every = cfg[6] as usize % 4; // 0 = never
    let dict_len = (cfg[7] as usize * 64).min(src.len() / 2);
    let (dict, src) = if use_dict && dict_len > 8 { src.split_at(dict_len) } else { (&[][..], src) };

    use ZSTD_cParameter::*;
    let mut cctx = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_compressionLevel, level);
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_checksumFlag, checksum as i32);
    if window != 0 {
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_windowLog, window);
    }
    if strategy != 0 {
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_strategy, strategy);
    }
    ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_enableLongDistanceMatching, ldm);
    if !dict.is_empty() {
        assert!(!ERR_isError(ZSTD_CCtx_loadDictionary(&mut cctx, dict)));
    }
    let mut dst = vec![0u8; ZSTD_compressBound(src.len()) + 1024];
    let (mut ip, mut isize, mut op, mut calls) = (0usize, 0usize, 0usize, 0usize);
    loop {
        isize = (ip + inc).min(src.len()).max(isize);
        // Flushing after tiny chunks can legitimately exceed ZSTD_compressBound
        // (each flush adds a block header); grow the buffer when it is full.
        if op == dst.len() {
            dst.resize(dst.len() * 2, 0);
        }
        let osize = (op + outc).min(dst.len());
        let last = isize == src.len();
        calls += 1;
        let mode = if last {
            ZSTD_EndDirective::ZSTD_e_end
        } else if flush_every != 0 && calls % flush_every == 0 {
            ZSTD_EndDirective::ZSTD_e_flush
        } else {
            ZSTD_EndDirective::ZSTD_e_continue
        };
        let r = ZSTD_compressStream2(&mut cctx, &mut dst[..osize], &mut op, &src[..isize], &mut ip, mode);
        if ERR_isError(r) {
            // Acceptable only if upstream rejects the same setup too.
            let mut params = vec![(100, level), (201, checksum as i32), (160, ldm)];
            if window != 0 {
                params.push((101, window));
            }
            if strategy != 0 {
                params.push((107, strategy));
            }
            assert!(
                !c::compress_ok(&params, dict, src),
                "compressStream2 failed where upstream succeeds: {}",
                ERR_getErrorName(r)
            );
            return;
        }
        if last && r == 0 && ip == src.len() {
            break;
        }
        assert!(calls < 10_000_000, "no progress");
    }
    let frame = &dst[..op];
    let dict_opt = if dict.is_empty() { None } else { Some(dict) };
    let up = c::decode(frame, src.len() + 64, dict_opt);
    if up.as_deref() != Ok(src) {
        if let Some(dir) = std::env::var_os("FUZZ_DUMP") {
            let dir = std::path::PathBuf::from(dir);
            std::fs::write(dir.join("frame.zst"), frame).unwrap();
            std::fs::write(dir.join("src.bin"), src).unwrap();
            std::fs::write(dir.join("dict.bin"), dict).unwrap();
        }
    }
    assert!(up.as_deref() == Ok(src), "upstream cannot decode our frame back to the input");
    let mut d = ZSTD_createDCtx();
    let mut out = vec![0u8; src.len() + 64];
    let n = match dict_opt {
        Some(dict) => ZSTD_decompress_usingDict(&mut d, &mut out, frame, dict),
        None => ZSTD_decompressDCtx(&mut d, &mut out, frame),
    };
    assert!(!ERR_isError(n) && &out[..n] == src, "own decoder cannot decode our frame");
});
