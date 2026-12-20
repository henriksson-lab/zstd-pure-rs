//! Regressions for the eighth audit (frame, stream and API decoder).
//! Expected values are upstream's results for the same calls.
#![allow(non_snake_case)]
use zstd_pure_rs::prelude::*;

struct Xs32(u32);
impl Xs32 {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

fn sample(rng: &mut Xs32, n: usize) -> Vec<u8> {
    const WORDS: &[&str] = &[
        "the ", "quick ", "brown ", "fox ", "jumps ", "over ", "lazy ", "dog ", "and ",
        "runs ", "away ", "from ", "a ", "big ", "red ", "barn\n",
    ];
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        let w = WORDS[(rng.next() % WORDS.len() as u32) as usize].as_bytes();
        let k = w.len().min(n - v.len());
        v.extend_from_slice(&w[..k]);
    }
    v
}

/// A trained dictionary and a block compressed with it whose literals
/// reuse the dictionary's Huffman table (treeless, `set_repeat`).
fn dict_and_treeless_block() -> (Vec<u8>, Vec<u8>) {
    let mut rng = Xs32(0x2545_F491);
    let mut samples = Vec::new();
    let mut sizes = Vec::new();
    for _ in 0..300 {
        let n = 200 + (rng.next() % 300) as usize;
        samples.extend_from_slice(&sample(&mut rng, n));
        sizes.push(n);
    }
    let mut dict = vec![0u8; 4096];
    let dsize = ZDICT_trainFromBuffer(&mut dict, 4096, &samples, &sizes, sizes.len() as u32);
    assert_eq!(ZDICT_isError(dsize), 0);
    dict.truncate(dsize);
    for _ in 0..64 {
        let src = sample(&mut rng, 600);
        let mut cctx = ZSTD_createCCtx().unwrap();
        assert_eq!(ZSTD_compressBegin_usingDict(&mut cctx, &dict, 3), 0);
        let mut block = vec![0u8; 2048];
        let size = ZSTD_compressBlock(&mut cctx, &mut block, &src);
        assert!(!ZSTD_isError(size));
        if size > 0 && block[0] & 3 == 3 {
            block.truncate(size);
            return (dict, block);
        }
    }
    panic!("no treeless block");
}

/// `ZSTD_DCtx_reset(session_only)` leaves upstream's literal state alone: a
/// block-level call after it still decodes treeless literals with the
/// dictionary's Huffman table (Rust dropped the table and failed with
/// `dictionary_corrupted`).
#[test]
fn session_reset_keeps_dictionary_huffman_table() {
    let (dict, block) = dict_and_treeless_block();
    let ddict = ZSTD_createDDict(&dict).unwrap();
    let mut dctx = ZSTD_createDCtx();
    let mut expected = vec![0u8; 1 << 17];
    assert_eq!(ZSTD_decompressBegin_usingDDict(&mut dctx, &ddict), 0);
    let n = ZSTD_decompressBlock(&mut dctx, &mut expected, &block);
    assert_eq!(n, 600);

    assert_eq!(ZSTD_decompressBegin_usingDDict(&mut dctx, &ddict), 0);
    drop(ddict);
    assert_eq!(ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_session_only), 0);
    let mut out = vec![0u8; 1 << 17];
    assert_eq!(ZSTD_decompressBlock(&mut dctx, &mut out, &block), n);
    assert_eq!(out[..n], expected[..n]);
}
