//! Exercises public compression with post-compression splitting enabled.
use zstd_pure_rs::prelude::*;

#[test]
fn post_splitter_context_borrows() {
    let src = b"a small repeated input for the post compression block splitter. ".repeat(16);
    let mut cctx = ZSTD_createCCtx().unwrap();
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(
        &mut cctx,
        ZSTD_cParameter::ZSTD_c_splitAfterSequences,
        ZSTD_ParamSwitch_e::ZSTD_ps_enable as i32,
    )));
    let mut encoded = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut cctx, &mut encoded, &src);
    assert!(!ZSTD_isError(n));
    let mut decoded = vec![0; src.len()];
    assert_eq!(ZSTD_decompress(&mut decoded, &encoded[..n]), src.len());
    assert_eq!(decoded, src);
}

#[test]
fn post_splitter_estimates_owned_sequence_chunks() {
    let words: [&[u8]; 6] = [
        b"lorem ", b"ipsum ", b"dolor ", b"sit ", b"amet, ", b"zstd ",
    ];
    let mut src = Vec::new();
    let mut state = 7u32;
    while src.len() < 6000 {
        state = state.wrapping_mul(1103515245).wrapping_add(12345);
        if state >> 28 == 0 {
            src.push((state >> 16) as u8);
        } else {
            src.extend_from_slice(words[((state >> 16) % 6) as usize]);
        }
    }
    src.truncate(6000);
    let mut cctx = ZSTD_createCCtx().unwrap();
    // Confirm the fixture reaches recursive estimation (threshold 300)
    // instead of only exercising the no-split shortcut.
    let mut sequences = vec![ZSTD_Sequence::default(); ZSTD_sequenceBound(src.len())];
    let nseq = ZSTD_generateSequences(&mut cctx, &mut sequences, &src);
    assert!(!ZSTD_isError(nseq) && nseq > 300, "sequences: {nseq}");
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(
        &mut cctx,
        ZSTD_cParameter::ZSTD_c_splitAfterSequences,
        ZSTD_ParamSwitch_e::ZSTD_ps_enable as i32,
    )));
    let mut encoded = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut cctx, &mut encoded, &src);
    assert!(!ZSTD_isError(n));
    let mut decoded = vec![0u8; src.len()];
    assert_eq!(ZSTD_decompress(&mut decoded, &encoded[..n]), src.len());
    assert_eq!(decoded, src);
}

#[test]
fn post_splitter_partition_context_borrows() {
    let mut state = 23u32;
    let src: Vec<u8> = (0..12000)
        .map(|i| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            if i < 6000 {
                b"repeated words with changing literal bytes "[(state >> 16) as usize % 42]
            } else {
                (state >> 24) as u8 & 15
            }
        })
        .collect();
    let mut cctx = ZSTD_createCCtx().unwrap();
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(
        &mut cctx,
        ZSTD_cParameter::ZSTD_c_splitAfterSequences,
        ZSTD_ParamSwitch_e::ZSTD_ps_enable as i32,
    )));
    let mut encoded = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress2(&mut cctx, &mut encoded, &src);
    assert!(!ZSTD_isError(n));
    let header = ZSTD_frameHeaderSize(&encoded[..n]);
    assert!(!ZSTD_isError(header));
    // The input fits one ordinary block; an unfinished first output block
    // proves partition compression ran rather than the no-split shortcut.
    assert_eq!(encoded[header] & 1, 0);
    let mut decoded = vec![0u8; src.len()];
    assert_eq!(ZSTD_decompress(&mut decoded, &encoded[..n]), src.len());
    assert_eq!(decoded, src);
}
