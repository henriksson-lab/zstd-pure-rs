//! Regressions for the upstream sync (`docs/UPSTREAM_SYNC.md`): upstream
//! tests ported with the steps they belong to, and one test per behaviour
//! change. Expected values are upstream's results for the same calls.
#![allow(non_snake_case)]
use zstd_pure_rs::common::xxhash::XXH64;
use zstd_pure_rs::prelude::*;

/// A formatted dictionary with the given dictID, from fixed content.
fn dict_with_id(dictID: u32) -> Vec<u8> {
    let content: Vec<u8> = (0..4000u32)
        .flat_map(|i| format!("entry {} value {}; ", i % 97, (i * 7) % 13).into_bytes())
        .take(4000)
        .collect();
    let samples: Vec<u8> = content.iter().rev().copied().collect();
    let mut dict = vec![0u8; 8000];
    let params = ZDICT_params_t { compressionLevel: 3, notificationLevel: 0, dictID };
    let n = ZDICT_finalizeDictionary(
        &mut dict, 8000, &content, content.len(), &samples, &[500; 8], 8, params,
    );
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
    dict.truncate(n);
    assert_eq!(ZSTD_getDictID_fromDict(&dict), dictID);
    dict
}

/// Writes `dictID` into the frame header's (non-empty) dictID field.
fn patch_frame_dictID(frame: &mut [u8], dictID: u32) {
    let fhd = frame[4];
    let nb = match fhd & 3 {
        3 => 4,
        n => n as usize,
    };
    assert!(nb > 0, "frame has no dictID field");
    let singleSegment = (fhd >> 5) & 1;
    let pos = 4 + 1 + if singleSegment != 0 { 0 } else { 1 };
    for i in 0..nb {
        frame[pos + i] = (dictID >> (8 * i)) as u8;
    }
}

/// S1 (upstream `c6f91a41a`, T283341343): the DDict hash set's linear probe
/// must wrap from the last slot to slot 0. DictIDs 3 and 47 both hash to
/// slot 63 of the initial 64-slot table. Ports both upstream tests: the
/// lookup of an absent colliding ID (read path) and the insertion of a
/// second colliding DDict (write path). Before the fix, both indexed slot 64.
#[test]
fn S1_ddict_hashset_probe_wraps_to_slot_zero() {
    let (victimID, attackerID) = (3u32, 47u32);
    assert_eq!(XXH64(&victimID.to_le_bytes(), 0) & 63, 63);
    assert_eq!(XXH64(&attackerID.to_le_bytes(), 0) & 63, 63);

    let victimDict = dict_with_id(victimID);
    let attackerDict = dict_with_id(attackerID);
    let src: Vec<u8> = (0..1024u32).map(|i| b"entry value; "[(i % 13) as usize]).collect();
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut frame = vec![0u8; ZSTD_compressBound(src.len())];
    let cSize = ZSTD_compress_usingDict(&mut cctx, &mut frame, &src, &victimDict, 3);
    assert!(!ZSTD_isError(cSize));
    frame.truncate(cSize);
    let mut out = vec![0u8; src.len() + 64];

    // Read path: only dict 3 is registered; the frame names dict 47.
    let victimDDict = ZSTD_createDDict(&victimDict).unwrap();
    let mut dctx = ZSTD_createDCtx();
    assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_refMultipleDDicts, 1), 0);
    assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &victimDDict), 0);
    let r = ZSTD_decompressDCtx(&mut dctx, &mut out, &frame);
    assert_eq!(r, src.len(), "{}", ZSTD_getErrorName(r));
    let mut patched = frame.clone();
    patch_frame_dictID(&mut patched, attackerID);
    let r = ZSTD_decompressDCtx(&mut dctx, &mut out, &patched);
    assert!(ZSTD_isError(r), "unexpected success {r}");

    // Write path: the second colliding DDict goes to slot 0; both resolve.
    let attackerDDict = ZSTD_createDDict(&attackerDict).unwrap();
    let mut dctx = ZSTD_createDCtx();
    assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_refMultipleDDicts, 1), 0);
    assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &victimDDict), 0);
    assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &attackerDDict), 0);
    let r = ZSTD_decompressDCtx(&mut dctx, &mut out, &frame);
    assert_eq!(r, src.len(), "{}", ZSTD_getErrorName(r));
    assert_eq!(&out[..r], &src[..]);
    let mut frame47 = vec![0u8; ZSTD_compressBound(src.len())];
    let n = ZSTD_compress_usingDict(&mut cctx, &mut frame47, &src, &attackerDict, 3);
    assert!(!ZSTD_isError(n));
    let r = ZSTD_decompressDCtx(&mut dctx, &mut out, &frame47[..n]);
    assert_eq!(r, src.len(), "{}", ZSTD_getErrorName(r));
    assert_eq!(&out[..r], &src[..]);
}

// ---------------------------------------------------------------------
// W2 (S9–S17)
// ---------------------------------------------------------------------

/// Size of the literals of the block built by `write_split_lit_block()`.
/// Larger than the decoder's 64 KB extra literal buffer, so upstream stores
/// the first `SPLIT_LIT_IN_DST` literals at the end of the block's area in dst.
const SPLIT_LIT_SIZE: usize = 64 * 1024 + 112;
const SPLIT_LIT_IN_DST: usize = SPLIT_LIT_SIZE - 64 * 1024;

/// Upstream `FUZ_writeSplitLitBlock()`: a compressed block (without block
/// header) with raw literals and 2 sequences, which decodes to 48 literals,
/// a match of 65539+seq1MLExtra bytes at offset 1, 49 literals, a match of 3
/// bytes at offset 1, and the remaining literals. Returns the block and the
/// expected output.
fn write_split_lit_block(seq1MLExtra: u32) -> (Vec<u8>, Vec<u8>) {
    let seq1ML = 65539 + seq1MLExtra as usize;
    let mut block = Vec::new();
    // Literals section header: raw literals, 3 byte header.
    let lh = ((SPLIT_LIT_SIZE as u32) << 4) | (3 << 2);
    block.extend_from_slice(&lh.to_le_bytes()[..3]);
    for i in 0..SPLIT_LIT_SIZE {
        block.push(if i < SPLIT_LIT_IN_DST { (i + 1) as u8 } else { 0xCC });
    }
    // Sequences section header: 2 sequences, LL & OF RLE, ML predefined.
    // LL code 24 (base 48, 4 extra bits), OF code 0 (repcode 1 = offset 1).
    block.extend_from_slice(&[2, 0x50, 24, 0]);
    // Bitstream, read from the top down: ML initial state 57 (ML code 52:
    // base 65539, 16 extra bits), sequence 1 ML extra bits, LL extra bits 0
    // (LL 48), ML state update to state 0 (ML 3), sequence 2 LL extra bits 1
    // (LL 49).
    let bitStream: u64 = (1u64 << 36) | (57u64 << 30) | ((seq1MLExtra as u64) << 14) | 1;
    block.extend_from_slice(&bitStream.to_le_bytes()[..5]);

    let lit = &block[3..3 + SPLIT_LIT_SIZE];
    let mut expected = Vec::new();
    expected.extend_from_slice(&lit[..48]);
    expected.resize(expected.len() + seq1ML, 48);
    expected.extend_from_slice(&lit[48..97]);
    expected.resize(expected.len() + 3, 97);
    expected.extend_from_slice(&lit[97..]);
    assert_eq!(expected.len(), SPLIT_LIT_SIZE + seq1ML + 3);
    (block, expected)
}

/// S13 (upstream `75aeac489`, `test_decompressSplitLitBuffer`): a block whose
/// output runs into its split literals. The block API (no blockSizeMax limit
/// on the decoded size) must reject it or decode it correctly, and not reject
/// both; a frame must reject it, since it decodes to more than blockSizeMax.
/// Upstream decodes the first block and rejects the second (the match
/// overwrites literals it stores in dst); the port stages split literals
/// outside dst (PARITY_STATUS) and decodes both correctly.
#[test]
fn S13_split_literals_overrun_by_output() {
    let dstCapacity = ZSTD_BLOCKSIZE_MAX + SPLIT_LIT_SIZE + 64;
    let mut dst = vec![0u8; dstCapacity];
    let mut dctx = ZSTD_createDCtx();
    let mut anySucceeded = false;
    // 65371: the first match ends 18 bytes before the next literals.
    // 65460: the first match overwrites the next literals.
    for seq1MLExtra in [65371u32, 65460] {
        let (block, expected) = write_split_lit_block(seq1MLExtra);
        assert!(expected.len() <= dstCapacity);
        assert_eq!(ZSTD_decompressBegin(&mut dctx), 0);
        let r = ZSTD_decompressBlock(&mut dctx, &mut dst, &block);
        if !ZSTD_isError(r) {
            assert_eq!(r, expected.len());
            assert!(dst[..r] == expected[..], "wrong output for {seq1MLExtra}");
            anySucceeded = true;
        }

        // Frame with windowLog 17, so blockSizeMax = ZSTD_BLOCKSIZE_MAX.
        let mut frame = ZSTD_MAGICNUMBER.to_le_bytes().to_vec();
        frame.push(0x00); // no content size, no checksum, no dictID
        frame.push(0x38); // windowLog 17
        let bh = 1u32 | (2 << 1) | ((block.len() as u32) << 3); // last, bt_compressed
        frame.extend_from_slice(&bh.to_le_bytes()[..3]);
        frame.extend_from_slice(&block);
        let r = ZSTD_decompress(&mut dst, &frame);
        assert!(ZSTD_isError(r), "frame accepted for {seq1MLExtra}");
    }
    assert!(anySucceeded, "must not reject all blocks");
}

/// S13 (upstream `75aeac489`, fuzzer.c "maxBlockSize rejects raw & RLE
/// blocks"): one-shot decompression bounds raw and RLE blocks by
/// ZSTD_d_maxBlockSize too.
#[test]
fn S13_maxBlockSize_rejects_raw_and_rle_blocks() {
    let srcSize = 8 * 1024;
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut dctx = ZSTD_createDCtx();
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_maxBlockSize, 2048)));
    assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_maxBlockSize, 1024), 0);
    let mut seed = 0x9E37_79B9u32;
    // incompressible data (raw blocks), then one repeated byte (RLE blocks)
    let random: Vec<u8> = (0..srcSize)
        .map(|_| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 24) as u8
        })
        .collect();
    for src in [random, vec![b'a'; srcSize]] {
        let mut compressed = vec![0u8; ZSTD_compressBound(srcSize)];
        let cSize = ZSTD_compress2(&mut cctx, &mut compressed, &src);
        assert!(!ZSTD_isError(cSize), "{}", ZSTD_getErrorName(cSize));
        let mut decoded = vec![0u8; srcSize];
        let r = ZSTD_decompressDCtx(&mut dctx, &mut decoded, &compressed[..cSize]);
        assert!(ZSTD_isError(r), "block larger than maxBlockSize accepted");
    }
}

/// S15 (upstream `81c441487`, fuzzer.c "DDict hashset is dropped by reset
/// and refDDict(NULL)"): after a parameter reset, a frame must not select a
/// DDict referenced before. (The refDDict(NULL) half is
/// `S15_refDDict_null_and_parameter_reset_drop_ddict_hash_set` in
/// `src/decompress/zstd_ddict.rs`: NULL is not part of the Rust API.)
#[test]
fn S15_ddict_hash_set_is_dropped_by_reset() {
    let dictB = dict_with_id(1000);
    let ddictB = ZSTD_createDDict(&dictB).unwrap();
    let mut dictA = dictB.clone();
    dictA[ZSTD_FRAMEIDSIZE..ZSTD_FRAMEIDSIZE + 4]
        .copy_from_slice(&(ZSTD_getDictID_fromDDict(&ddictB) + 1).to_le_bytes());
    let src: Vec<u8> = (0..100u32).map(|i| b"entry value; "[(i % 13) as usize]).collect();
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut frame = vec![0u8; ZSTD_compressBound(src.len())];
    let frameSize = ZSTD_compress_usingDict(&mut cctx, &mut frame, &src, &dictA, 1);
    assert!(!ZSTD_isError(frameSize));
    frame.truncate(frameSize);
    let mut out = vec![0u8; 1024];

    let mut dctx = ZSTD_createDCtx();
    let ddictA = ZSTD_createDDict(&dictA).unwrap();
    assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_refMultipleDDicts, 1), 0);
    assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &ddictA), 0);
    assert_eq!(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), src.len());
    assert_eq!(
        ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_session_and_parameters),
        0
    );
    drop(ddictA);
    // only ddictB is referenced now: the frame needs ddictA, so it must fail
    assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_refMultipleDDicts, 1), 0);
    assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &ddictB), 0);
    let r = ZSTD_decompressDCtx(&mut dctx, &mut out, &frame);
    assert!(ZSTD_isError(r), "frame decoded with a DDict referenced before the reset");
}

/// S16 (upstream `ed26f948c`, `54ade3a78`, `a8af53bb3`, zstreamtest.c
/// "abandon a multi-threaded frame with a job in progress"): freeing or
/// resetting a context waits for the jobs still running. Scenarios: free
/// with a job running (0), on a shared pool (1), with an empty frame's job
/// (2); session reset, new dictionary and new frame (3), the same with a
/// second job prepared while the worker is busy (4). Jobs here own what
/// they use, so the port could not fail these; the new frames must also
/// decode. Sizes halved (jobSize 512 KB, the minimum).
#[cfg(feature = "mt")]
#[test]
fn S16_abandon_mt_frame_with_job_in_progress() {
    let jobSize = 512 * 1024;
    let cn: Vec<u8> = (0..3 * jobSize as u32)
        .map(|i| b"abandoned frame payload, "[(i % 25) as usize] ^ ((i / 4096) as u8 & 7))
        .collect();
    let dict = &cn[2 * jobSize..];
    let mut compressed = vec![0u8; ZSTD_compressBound(cn.len())];
    for scenario in 0..5 {
        let mut cctx = ZSTD_createCCtx().unwrap();
        let pool = if scenario == 1 { ZSTD_createThreadPool(1) } else { None };
        let mut inSize = if scenario == 2 { 0 } else { jobSize };
        let (mut inPos, mut outPos) = (0usize, 0usize);
        assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, 10)));
        assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_nbWorkers, 1)));
        assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_jobSize, jobSize as i32)));
        if pool.is_some() {
            assert_eq!(ZSTD_CCtx_refThreadPool(&mut cctx, pool.as_deref()), 0);
        }
        assert_eq!(ZSTD_CCtx_loadDictionary(&mut cctx, &dict[..jobSize]), 0); // makes the first job slow
        let r = ZSTD_compressStream2(
            &mut cctx, &mut compressed, &mut outPos, &cn[..inSize], &mut inPos,
            ZSTD_EndDirective::ZSTD_e_continue,
        );
        assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
        if scenario == 2 {
            // empty frame: its only job is empty, and still runs when
            // ZSTD_e_end returns because the output buffer is full
            let r = ZSTD_compressStream2(
                &mut cctx, &mut compressed[..outPos], &mut outPos, &cn[..inSize], &mut inPos,
                ZSTD_EndDirective::ZSTD_e_end,
            );
            assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
        }
        if scenario == 4 {
            // the second job is prepared, and waits until the worker is free
            inSize = 2 * jobSize;
            let r = ZSTD_compressStream2(
                &mut cctx, &mut compressed, &mut outPos, &cn[..inSize], &mut inPos,
                ZSTD_EndDirective::ZSTD_e_continue,
            );
            assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
        }
        if scenario >= 3 {
            // abandon the frame, change the dictionary, and compress a new frame
            assert_eq!(ZSTD_CCtx_reset(&mut cctx, ZSTD_ResetDirective::ZSTD_reset_session_only), 0);
            assert_eq!(ZSTD_CCtx_loadDictionary(&mut cctx, &dict[..256 * 1024]), 0);
            let cSize = ZSTD_compress2(&mut cctx, &mut compressed, &cn[..jobSize]);
            assert!(!ZSTD_isError(cSize), "{}", ZSTD_getErrorName(cSize));
            let mut dctx = ZSTD_createDCtx();
            let mut out = vec![0u8; jobSize];
            let r = ZSTD_decompress_usingDict(&mut dctx, &mut out, &compressed[..cSize], &dict[..256 * 1024]);
            assert_eq!(r, jobSize, "{}", ZSTD_getErrorName(r));
            assert!(out == cn[..jobSize]);
        }
        drop(cctx); // scenarios 0 to 2 free it with a job in progress
        ZSTD_freeThreadPool(pool);
    }
}

/// Port of upstream's `RDG_genBuffer` (`programs/datagen.c`), which the
/// upstream dictionary-builder tests use for their training data.
fn RDG_genBuffer(size: usize, matchProba: f64, litProba: f64, seed: u32) -> Vec<u8> {
    const LTLOG: u32 = 13;
    const LTSIZE: usize = 1 << LTLOG;
    const LTMASK: u32 = (LTSIZE - 1) as u32;
    fn rand(src: &mut u32) -> u32 {
        let mut r = src.wrapping_mul(2654435761);
        r ^= 2246822519;
        r = r.rotate_left(13);
        *src = r;
        r >> 5
    }
    fn randLength(seed: &mut u32) -> u32 {
        if rand(seed) & 7 != 0 {
            return rand(seed) & 0xF;
        }
        (rand(seed) & 0x1FF) + 0xF
    }
    let mut seed32 = seed;
    let mut ldt = [b'0'; LTSIZE];
    let litProba = if litProba <= 0.0 { matchProba / 4.5 } else { litProba };
    // RDG_fillLiteralDistrib
    {
        let ld = (litProba * 256.0 + 0.001) as u32;
        let (firstChar, lastChar, mut character) =
            if ld == 0 { (0u8, 255u8, 0u8) } else { (b'(', b'}', b'0') };
        let mut u = 0usize;
        while u < LTSIZE {
            let weight = ((((LTSIZE - u) as u32).wrapping_mul(ld)) >> 8) as usize + 1;
            let end = (u + weight).min(LTSIZE);
            while u < end {
                ldt[u] = character;
                u += 1;
            }
            character = character.wrapping_add(1);
            if character > lastChar {
                character = firstChar;
            }
        }
    }
    // RDG_genBlock, prefixSize 0
    assert!(matchProba < 1.0, "sparse content not ported");
    let mut buf = vec![0u8; size];
    let matchProba32 = (32768.0 * matchProba) as u32;
    let mut prevOffset = 1u32;
    buf[0] = ldt[(rand(&mut seed32) & LTMASK) as usize];
    let mut pos = 1usize;
    while pos < size {
        if rand(&mut seed32) & 0x7FFF < matchProba32 {
            let length = randLength(&mut seed32) + 4;
            let d = (pos + length as usize).min(size);
            let repeatOffset = (rand(&mut seed32) & 15) == 2;
            let randOffset = (rand(&mut seed32) & 0x7FFF) + 1;
            let offset = if repeatOffset { prevOffset } else { (randOffset as usize).min(pos) as u32 };
            let mut m = pos - offset as usize;
            while pos < d {
                buf[pos] = buf[m];
                pos += 1;
                m += 1;
            }
            prevOffset = offset;
        } else {
            let length = randLength(&mut seed32);
            let d = (pos + length as usize).min(size);
            while pos < d {
                buf[pos] = ldt[(rand(&mut seed32) & LTMASK) as usize];
                pos += 1;
            }
        }
    }
    buf
}

/// S18 (upstream `c3e2c0d4c`, issue #4499): when the 0.75 training split of
/// the samples is smaller than a dmer, FASTCOVER returns `srcSize_wrong`
/// instead of underflowing `nbDmers` (and reading past the samples in C).
/// The first case is upstream's test (`ZDICT_trainFromBuffer` optimizes
/// FASTCOVER with d=8, splitPoint 0.75); the second sets k and d.
#[test]
fn S18_fastcover_rejects_training_set_smaller_than_a_dmer() {
    let mut dict = vec![0u8; 16 * 1024];
    let smallData = *b"ABCDEFGH";
    let r = ZDICT_trainFromBuffer(&mut dict, 16 * 1024, &smallData, &[1; 8], 8);
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::SrcSizeWrong);

    let cn = RDG_genBuffer(4096, 0.5, 0.5, 0);
    let mut params = ZDICT_fastCover_params_t { k: 16, d: 8, splitPoint: 0.75, ..Default::default() };
    let r = ZDICT_optimizeTrainFromBuffer_fastCover(
        &mut dict, 16 * 1024, &cn, &[1, 1, 1, 1, 1, 1, 1, 1, 8], 9, &mut params,
    );
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::SrcSizeWrong);
}

/// S19/S22/S23 (upstream `39ec35413`, reverted by `35a056ae0`, re-applied
/// as `01136999e` + `8fcf03f95`, issue #4682): the same for COVER, whose
/// partial suffix array size `trainingSamplesSize - MAX(d, 8) + 1` would
/// underflow. The first case is upstream's test; the second sets k and d.
#[test]
fn S22_cover_rejects_training_set_smaller_than_a_dmer() {
    let mut dict = vec![0u8; 16 * 1024];
    let cn = RDG_genBuffer(4096, 0.5, 0.5, 0);
    let mut params = ZDICT_cover_params_t { steps: 4, splitPoint: 0.75, ..Default::default() };
    let r = ZDICT_optimizeTrainFromBuffer_cover(
        &mut dict, 16 * 1024, &cn, &[1, 1, 1, 1, 1, 1, 100, 100], 8, &mut params,
    );
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::SrcSizeWrong);

    let mut params = ZDICT_cover_params_t { k: 16, d: 8, splitPoint: 0.75, ..Default::default() };
    let r = ZDICT_optimizeTrainFromBuffer_cover(
        &mut dict, 16 * 1024, &cn, &[1, 1, 1, 1, 1, 1, 1, 1, 8], 9, &mut params,
    );
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::SrcSizeWrong);
}

/// S20 (upstream `ac5660ce3`): COVER orders equal dmers by sample position.
/// Upstream's test: train on low-entropy samples, where ties are frequent,
/// and compare the dictionary hash for both comparator paths (d=8 uses
/// `COVER_cmp8`, d=16 `COVER_cmp`). Hashes are upstream's, updated for
/// S145's suffix-preserving truncation as upstream's `22b038168` did (they
/// were `0x77EB0C1D595FF7A3` and `0xE02EC0FD3A5BBF6D` before).
#[test]
fn S20_cover_orders_equal_dmers_by_position() {
    let totalSampleSize = 1 << 20;
    let sampleUnitSize = 8 << 10;
    let nbSamples = totalSampleSize / sampleUnitSize;
    let samples = RDG_genBuffer(totalSampleSize, 0.5, 0.05, 1);
    assert_eq!(XXH64(&samples, 0), 0x14864262F44257BE); // same data as upstream's
    let samplesSizes = vec![sampleUnitSize; nbSamples];
    let mut dict = vec![0u8; 16 * 1024];
    for (d, expectedHash) in [(8, 0xEB65A69F477627E9u64), (16, 0xDEE361B685E0019B)] {
        let params = ZDICT_cover_params_t { k: 256, d, ..Default::default() };
        let size = ZDICT_trainFromBuffer_cover(
            &mut dict, 16 * 1024, &samples, &samplesSizes, nbSamples as u32, params,
        );
        assert!(!ZSTD_isError(size), "{}", ZSTD_getErrorName(size));
        assert_eq!(XXH64(&dict[..size], 0), expectedHash, "d={d}");
    }
}

/// Number of blocks of a single frame, which must end at its last block.
fn count_blocks(frame: &[u8]) -> usize {
    let mut header = ZSTD_FrameHeader::default();
    assert_eq!(ZSTD_getFrameHeader(&mut header, frame), 0);
    let mut pos = header.headerSize as usize;
    let mut nbBlocks = 0;
    loop {
        assert!(pos + ZSTD_BLOCKHEADERSIZE <= frame.len());
        let blockHeader = u32::from_le_bytes([frame[pos], frame[pos + 1], frame[pos + 2], 0]);
        pos += ZSTD_BLOCKHEADERSIZE;
        pos += if (blockHeader >> 1) & 3 == 1 { 1 } else { (blockHeader >> 3) as usize };
        assert!(pos <= frame.len());
        nbBlocks += 1;
        if blockHeader & 1 != 0 {
            break;
        }
    }
    assert_eq!(pos, frame.len());
    nbBlocks
}

fn FUZ_blockSplitHash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}

/// The input is all zeroes, so all these offsets are valid matches. Groups
/// of 150 sequences have distinct offset-code distributions, making enough
/// dyadic splits beneficial to exhaust the block splitter's budget.
fn FUZ_blockSplitSequenceProducer(
    _state: usize,
    out: &mut [ZSTD_Sequence],
    src: &[u8],
    _dict: &[u8],
    _compressionLevel: i32,
    _windowSize: usize,
) -> usize {
    assert_eq!(src.len(), 128000);
    assert!(out.len() >= 38401);
    for i in 0..38400u32 {
        let code = 3 + FUZ_blockSplitHash(i / 150) % 10;
        out[i as usize] = ZSTD_Sequence {
            offset: (1 << code) + i % 4,
            litLength: if i == 0 { 12800 } else { 0 },
            matchLength: 3,
            rep: 0,
        };
    }
    out[38400] = ZSTD_Sequence { offset: 0, litLength: 0, matchLength: 0, rep: 0 };
    38401
}

/// S25 (upstream `974238ca9`, `test_blockSplitLimit`): 38,400 valid
/// external sequences exhaust the block splitter's budget. The split count
/// stops at `ZSTD_MAX_NB_BLOCK_SPLITS` (196), so 197 blocks, and the
/// terminating boundary has its own partition slot (the old code indexed
/// past the 196-entry array; upstream emitted 200 blocks).
#[test]
fn S25_external_sequences_exhaust_the_block_split_budget() {
    let src = vec![0u8; 128000];
    let mut dst = vec![0u8; ZSTD_compressBound(src.len())];
    let mut cctx = ZSTD_createCCtx().unwrap();
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, 19)));
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_minMatch, 3)));
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(
        &mut cctx,
        ZSTD_cParameter::ZSTD_c_splitAfterSequences,
        1
    )));
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_validateSequences, 1)));
    ZSTD_registerSequenceProducer(&mut cctx, 0, Some(FUZ_blockSplitSequenceProducer));
    let cSize = ZSTD_compress2(&mut cctx, &mut dst, &src);
    assert!(!ZSTD_isError(cSize), "{}", ZSTD_getErrorName(cSize));
    assert_eq!(count_blocks(&dst[..cSize]), 196 + 1);
    let mut decoded = vec![1u8; src.len()];
    assert_eq!(ZSTD_decompress(&mut decoded, &dst[..cSize]), src.len());
    assert!(decoded == src);
}

/// S26 (upstream `7d777bbfe`, fuzzer.c "ZSTD_compressSequencesAndLiterals :
/// reject a too large block"): one block of `ZSTD_BLOCKSIZE_MAX + 1` bytes
/// (16 literals and a match, then the block delimiter).
#[test]
fn S26_compressSequencesAndLiterals_rejects_a_too_large_block() {
    let seqs = [
        ZSTD_Sequence { offset: 1, litLength: 16, matchLength: (ZSTD_BLOCKSIZE_MAX + 1 - 16) as u32, rep: 0 },
        ZSTD_Sequence { offset: 0, litLength: 0, matchLength: 0, rep: 0 },
    ];
    let lits = RDG_genBuffer(64, 0.5, 0.5, 0);
    let mut cctx = ZSTD_createCCtx().unwrap();
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_blockDelimiters, 1)));
    let mut dst = vec![0u8; 1 << 20];
    let r = ZSTD_compressSequencesAndLiterals(&mut cctx, &mut dst, &seqs, &lits[..16], 64, ZSTD_BLOCKSIZE_MAX + 1);
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::ExternalSequencesInvalid);
}

/// S28 (upstream `61da23ab4`): `litCapacity` must be at least 8 bytes larger
/// than the literals (upstream's fuzzer.c cases: +7 fails with
/// `workSpace_tooSmall`, +8 compresses).
#[test]
fn S28_compressSequencesAndLiterals_literal_capacity_margin() {
    let src = RDG_genBuffer(64 << 10, 0.5, 0.5, 3);
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut seqs = vec![ZSTD_Sequence::default(); ZSTD_sequenceBound(src.len())];
    let nbSeqs = ZSTD_generateSequences(&mut cctx, &mut seqs, &src);
    assert!(!ZSTD_isError(nbSeqs), "{}", ZSTD_getErrorName(nbSeqs));
    seqs.truncate(nbSeqs);
    let mut lits = Vec::new();
    let mut pos = 0usize;
    for s in &seqs {
        lits.extend_from_slice(&src[pos..pos + s.litLength as usize]);
        pos += (s.litLength + s.matchLength) as usize;
    }
    assert_eq!(pos, src.len());
    let litSize = lits.len();
    let mut cctx = ZSTD_createCCtx().unwrap();
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_blockDelimiters, 1)));
    let mut dst = vec![0u8; ZSTD_compressBound(src.len())];
    let r = ZSTD_compressSequencesAndLiterals(&mut cctx, &mut dst, &seqs, &lits, litSize + 7, src.len());
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::WorkSpaceTooSmall);
    let r = ZSTD_compressSequencesAndLiterals(&mut cctx, &mut dst, &seqs, &lits, litSize + 8, src.len());
    assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
    let mut decoded = vec![0u8; src.len()];
    assert_eq!(ZSTD_decompress(&mut decoded, &dst[..r]), src.len());
    assert!(decoded == src);
}

/// `largeDict` with repcode slot `r` set to `rep` and the others at their
/// start values.
fn set_dict_repcodes(largeDict: &mut [u8], headerSize: usize, r: usize, rep: u32) {
    for (u, start) in [1u32, 4, 8].into_iter().enumerate() {
        let v = if u == r { rep } else { start };
        largeDict[headerSize - 12 + 4 * u..headerSize - 8 + 4 * u].copy_from_slice(&v.to_le_bytes());
    }
}

/// S27 (upstream `719e52875`, `test_largeDictionaryRepcodes`): a formatted
/// dictionary whose repcode points into content a CDict does not retain
/// (short-cache fast/dfast CDicts keep the last `(1 << 24) - 2` bytes) is
/// rejected as `dictionary_corrupted`, by every CDict constructor and by
/// deferred and streaming local-dictionary loading, while the non-CDict
/// path still round-trips. Repcodes inside the retained content, and
/// strategies that retain everything, still work, also attached and
/// streaming. A subset of upstream's 4 cases x 6 levels x 3 slots
/// (each dictionary is 10 to 20 MiB).
#[test]
fn S27_dictionary_repcodes_beyond_retained_content() {
    const MB: usize = 1 << 20;
    let shortCacheMaxDictSize = (1u32 << 24) - 2;
    let small = dict_with_id(1234);
    let headerSize = ZDICT_getDictHeaderSize(&small);
    assert!(!ZSTD_isError(headerSize) && headerSize >= 12);
    let mut largeDict = small[..headerSize].to_vec();
    largeDict.extend_from_slice(&RDG_genBuffer(20 * MB, 0.5, 0.0, 0));
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut dctx = ZSTD_createDCtx();
    let mut compressed = vec![0u8; 8 << 10];
    let mut decoded = vec![0u8; 4 << 10];
    // (content size, rep, level, slot)
    let cases: [(usize, u32, i32, usize); 7] = [
        (20 * MB, shortCacheMaxDictSize + 1, 1, 0),
        (20 * MB, (20 * MB - 16) as u32, 3, 1),
        (20 * MB, shortCacheMaxDictSize + 1, -5, 2),
        (20 * MB, (20 * MB - 16) as u32, 5, 0),
        (20 * MB, shortCacheMaxDictSize, 1, 1),
        (20 * MB, shortCacheMaxDictSize, 2, 2),
        (10 * MB, (10 * MB - 16) as u32, 4, 0),
    ];
    for (contentSize, rep, level, r) in cases {
        let largeDictSize = headerSize + contentSize;
        set_dict_repcodes(&mut largeDict, headerSize, r, rep);
        let dict = &largeDict[..largeDictSize];
        // Make the large repcode a possible match in the full dictionary.
        let src = dict[largeDictSize - rep as usize..][..4 << 10].to_vec();
        let cParams = ZSTD_getCParams(level, ZSTD_CONTENTSIZE_UNKNOWN, largeDictSize);
        let reject = (cParams.strategy == ZSTD_fast as u32 || cParams.strategy == ZSTD_dfast as u32)
            && rep > shortCacheMaxDictSize;
        let ctx = format!("contentSize {contentSize} rep {rep} level {level} slot {r}");
        let cSize;
        if reject {
            assert!(ZSTD_createCDict_byReference(dict, level).is_none(), "{ctx}");
            assert!(ZSTD_createCDict(dict, level).is_none(), "{ctx}");
            assert!(ZSTD_createCDict_advanced(
                dict,
                ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef,
                ZSTD_dictContentType_e::ZSTD_dct_fullDict,
                cParams,
            )
            .is_none());
            // Local CDict creation is deferred until compression starts.
            assert_eq!(ZSTD_CCtx_reset(&mut cctx, ZSTD_ResetDirective::ZSTD_reset_session_and_parameters), 0);
            assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, level)));
            assert_eq!(ZSTD_CCtx_loadDictionary(&mut cctx, dict), 0);
            let e = ZSTD_compress2(&mut cctx, &mut compressed, &src);
            assert_eq!(ZSTD_getErrorCode(e), ErrorCode::DictionaryCorrupted, "{ctx}");
            assert_eq!(ZSTD_CCtx_reset(&mut cctx, ZSTD_ResetDirective::ZSTD_reset_session_and_parameters), 0);
            assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, level)));
            assert_eq!(ZSTD_CCtx_loadDictionary_byReference(&mut cctx, dict), 0);
            let (mut opos, mut ipos) = (0, 0);
            let e = ZSTD_compressStream2(
                &mut cctx, &mut compressed, &mut opos, &src, &mut ipos, ZSTD_EndDirective::ZSTD_e_continue,
            );
            assert_eq!(ZSTD_getErrorCode(e), ErrorCode::DictionaryCorrupted, "{ctx}");
            // The dictionary is format-valid. The non-CDict path retains
            // all of its content, so it must still round-trip.
            cSize = ZSTD_compress_usingDict(&mut cctx, &mut compressed, &src, dict, level);
            assert!(!ZSTD_isError(cSize), "{ctx}: {}", ZSTD_getErrorName(cSize));
        } else {
            let cdict = ZSTD_createCDict_byReference(dict, level).expect(&ctx);
            let n = ZSTD_compress_usingCDict(&mut cctx, &mut compressed, &src, &cdict);
            assert!(!ZSTD_isError(n), "{ctx}: {}", ZSTD_getErrorName(n));
            let d = ZSTD_decompress_usingDict(&mut dctx, &mut decoded, &compressed[..n], dict);
            assert_eq!(d, src.len(), "{ctx}");
            assert!(decoded == src);
            // Start with unknown input size to exercise attached streaming.
            assert_eq!(ZSTD_CCtx_reset(&mut cctx, ZSTD_ResetDirective::ZSTD_reset_session_and_parameters), 0);
            assert_eq!(ZSTD_CCtx_refCDict(&mut cctx, &cdict), 0);
            let (mut opos, mut ipos) = (0, 0);
            let rc = ZSTD_compressStream2(
                &mut cctx, &mut compressed, &mut opos, &src, &mut ipos, ZSTD_EndDirective::ZSTD_e_continue,
            );
            assert!(!ZSTD_isError(rc), "{ctx}: {}", ZSTD_getErrorName(rc));
            assert_eq!(ipos, src.len());
            let rc = ZSTD_compressStream2(
                &mut cctx, &mut compressed, &mut opos, &src, &mut ipos, ZSTD_EndDirective::ZSTD_e_end,
            );
            assert_eq!(rc, 0, "{ctx}");
            cSize = opos;
        }
        decoded.fill(0);
        let d = ZSTD_decompress_usingDict(&mut dctx, &mut decoded, &compressed[..cSize], dict);
        assert_eq!(d, src.len(), "{ctx}: {}", ZSTD_getErrorName(d));
        assert!(decoded == src, "{ctx}");
    }
}

/// S27 (upstream `719e52875`, `test_dictionaryLoadErrors`): a failed local
/// CDict initialization reports its own error (here `dictionary_corrupted`
/// for a header without entropy tables, before: `memory_allocation`), and
/// the context can retry with a valid dictionary.
#[test]
fn S27_local_dictionary_load_errors() {
    let dict = dict_with_id(77);
    let src = [0u8; 32];
    let mut compressed = vec![0u8; ZSTD_compressBound(src.len())];
    let mut cctx = ZSTD_createCCtx().unwrap();
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, 1)));
    let mut cdictParams = ZSTD_CCtx_params::default();
    assert_eq!(ZSTD_CCtxParams_init(&mut cdictParams, 1), 0);
    assert!(ZSTD_createCDict_advanced2(
        &dict[..8],
        ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef,
        ZSTD_dictContentType_e::ZSTD_dct_fullDict,
        &cdictParams,
    )
    .is_none());
    assert_eq!(ZSTD_CCtx_loadDictionary_byReference(&mut cctx, &dict[..8]), 0);
    for _ in 0..2 {
        let e = ZSTD_compress2(&mut cctx, &mut compressed, &src);
        assert_eq!(ZSTD_getErrorCode(e), ErrorCode::DictionaryCorrupted);
    }
    assert_eq!(ZSTD_CCtx_loadDictionary_byReference(&mut cctx, &dict), 0);
    let cSize = ZSTD_compress2(&mut cctx, &mut compressed, &src);
    assert!(!ZSTD_isError(cSize), "{}", ZSTD_getErrorName(cSize));
    let mut dctx = ZSTD_createDCtx();
    let mut decoded = [1u8; 32];
    assert_eq!(ZSTD_decompress_usingDict(&mut dctx, &mut decoded, &compressed[..cSize], &dict), 32);
    assert_eq!(decoded, src);
}

/// A byte buffer of `size` bytes starting at a 64-byte boundary.
fn aligned_workspace(storage: &mut Vec<u8>, size: usize) -> &mut [u8] {
    storage.clear();
    storage.resize(size + 64, 0);
    let off = storage.as_ptr().align_offset(64);
    &mut storage[off..off + size]
}

/// S30 (upstream `56cb18011`, invalidDictionaries.c `testCDictSizeOverflow`):
/// the CDict size estimates return an error for dictionary sizes whose
/// workspace size overflows, by-reference estimates exclude the dictionary,
/// and a static CDict fits in the estimated size. Rust's constructors take
/// slices, so the sizes upstream claims for a short buffer cannot be passed
/// to them.
#[test]
fn S30_cdict_workspace_size_overflow() {
    let dict = b"a small raw content dictionary\0";
    let mut cParams = ZSTD_getCParams(1, 0, 0);
    cParams.windowLog = ZSTD_WINDOWLOG_MIN;
    cParams.hashLog = ZSTD_HASHLOG_MIN;
    cParams.chainLog = ZSTD_CHAINLOG_MIN;
    let byCopy = ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy;
    let byRef = ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef;
    let baseSize = ZSTD_estimateCDictSize_advanced(0, cParams, byCopy);
    assert!(!ZSTD_isError(baseSize));
    let workspaceSize = ZSTD_estimateCDictSize_advanced(dict.len(), cParams, byCopy);
    assert!(!ZSTD_isError(workspaceSize));
    let maxSize = usize::MAX;
    let ptr = core::mem::size_of::<usize>();
    for dictSize in [maxSize, maxSize - 1, maxSize - (ptr - 1), maxSize - baseSize / 2] {
        assert!(ZSTD_isError(ZSTD_estimateCDictSize(dictSize, 1)), "{dictSize}");
        let e = ZSTD_estimateCDictSize_advanced(dictSize, cParams, byCopy);
        assert_eq!(ZSTD_getErrorCode(e), ErrorCode::MemoryAllocation, "{dictSize}");
        assert_eq!(ZSTD_estimateCDictSize_advanced(dictSize, cParams, byRef), baseSize);
    }
    let mut storage = Vec::new();
    for dictSize in [0, 1, ptr - 1, ptr, dict.len()] {
        let neededSize = ZSTD_estimateCDictSize_advanced(dictSize, cParams, byCopy);
        assert!(!ZSTD_isError(neededSize));
        assert!(neededSize <= workspaceSize);
        assert!(ZSTD_createCDict(&dict[..dictSize], 1).is_some());
        let ws = aligned_workspace(&mut storage, neededSize);
        assert!(ZSTD_initStaticCDict(ws, &dict[..dictSize], byCopy, ZSTD_dictContentType_e::ZSTD_dct_auto, cParams).is_some());
        let ws = aligned_workspace(&mut storage, baseSize);
        assert!(ZSTD_initStaticCDict(ws, &dict[..dictSize], byRef, ZSTD_dictContentType_e::ZSTD_dct_auto, cParams).is_some());
    }
}

/// S31 (upstream `7d4671262`, invalidDictionaries.c `testDDictSizeOverflow`):
/// the same for the DDict estimate (before: `srcSize_wrong`), whose large
/// representable values are unchanged, and static DDicts need exactly the
/// estimated size.
#[test]
fn S31_ddict_workspace_size_overflow() {
    let dict = b"a small raw content dictionary\0";
    let byCopy = ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy;
    let byRef = ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef;
    let auto = ZSTD_dictContentType_e::ZSTD_dct_auto;
    let maxSize = usize::MAX;
    let baseSize = ZSTD_estimateDDictSize(0, byCopy);
    let workspaceSize = ZSTD_estimateDDictSize(dict.len(), byCopy);
    assert!(!ZSTD_isError(baseSize));
    assert_eq!(workspaceSize, baseSize + dict.len());
    for dictSize in [maxSize, maxSize - 1, maxSize - baseSize + 1] {
        let e = ZSTD_estimateDDictSize(dictSize, byCopy);
        assert_eq!(ZSTD_getErrorCode(e), ErrorCode::MemoryAllocation, "{dictSize}");
        assert_eq!(ZSTD_estimateDDictSize(dictSize, byRef), baseSize);
    }
    assert_eq!(ZSTD_estimateDDictSize(maxSize - 2 * baseSize, byCopy), maxSize - baseSize);
    let mut storage = Vec::new();
    let ptr = core::mem::size_of::<usize>();
    for dictSize in [0, 1, ptr - 1, ptr, dict.len()] {
        let d = &dict[..dictSize];
        let neededSize = ZSTD_estimateDDictSize(dictSize, byCopy);
        assert_eq!(neededSize, baseSize + dictSize);
        assert_eq!(ZSTD_estimateDDictSize(dictSize, byRef), baseSize);
        assert!(ZSTD_initStaticDDict(aligned_workspace(&mut storage, neededSize - 1), d, byCopy, auto).is_none());
        assert!(ZSTD_initStaticDDict(aligned_workspace(&mut storage, neededSize), d, byCopy, auto).is_some());
        assert!(ZSTD_initStaticDDict(aligned_workspace(&mut storage, baseSize - 1), d, byRef, auto).is_none());
        assert!(ZSTD_initStaticDDict(aligned_workspace(&mut storage, baseSize), d, byRef, auto).is_some());
        let ddict = ZSTD_createDDict(d).unwrap();
        assert_eq!(ZSTD_sizeof_DDict(Some(&ddict)), neededSize);
    }
}

/// S32 (upstream `eb1c85884`, fuzzer.c "static DCtx dictionary
/// allocation"): a static DCtx or DStream can't create an internal DDict, so
/// loading a non-empty dictionary or prefix fails with `memory_allocation`
/// (before: it allocated one). Clearing a dictionary still works, and a
/// caller-owned static DDict decodes one-shot and streaming.
#[test]
fn S32_static_dctx_rejects_internal_ddict() {
    let dict = b"static DCtx dictionary regression test\0";
    let byRef = ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef;
    let byCopy = ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy;
    let raw = ZSTD_dictContentType_e::ZSTD_dct_rawContent;
    let auto = ZSTD_dictContentType_e::ZSTD_dct_auto;
    let dctxSize = ZSTD_estimateDCtxSize();
    let dstreamSize = ZSTD_estimateDStreamSize(1 << 10);
    let ddictSize = ZSTD_estimateDDictSize(dict.len(), byRef);
    let mut ddictStorage = Vec::new();
    let ddict = ZSTD_initStaticDDict(aligned_workspace(&mut ddictStorage, ddictSize), dict, byRef, raw).unwrap();
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut compressed = vec![0u8; ZSTD_compressBound(dict.len())];
    let cSize = ZSTD_compress_usingDict(&mut cctx, &mut compressed, dict, dict, 1);
    assert!(!ZSTD_isError(cSize));
    let compressed = &compressed[..cSize];
    let mem = ErrorCode::MemoryAllocation;
    let mut storage = Vec::new();
    for fill in [0u8, 0xA5] {
        for stream in [false, true] {
            let ws = aligned_workspace(&mut storage, dstreamSize);
            ws.fill(fill);
            let dctx = if stream {
                ZSTD_initStaticDStream(ws).unwrap()
            } else {
                ZSTD_initStaticDCtx(&mut ws[..dctxSize]).unwrap()
            };
            assert_eq!(ZSTD_getErrorCode(ZSTD_DCtx_loadDictionary(dctx, dict)), mem);
            assert_eq!(ZSTD_getErrorCode(ZSTD_DCtx_loadDictionary_byReference(dctx, dict)), mem);
            assert_eq!(ZSTD_getErrorCode(ZSTD_DCtx_loadDictionary_advanced(dctx, dict, byCopy, raw)), mem);
            assert_eq!(ZSTD_getErrorCode(ZSTD_DCtx_loadDictionary_advanced(dctx, dict, byRef, raw)), mem);
            assert_eq!(ZSTD_getErrorCode(ZSTD_DCtx_refPrefix(dctx, dict)), mem);
            assert_eq!(ZSTD_getErrorCode(ZSTD_DCtx_refPrefix_advanced(dctx, dict, auto)), mem);
            assert_eq!(ZSTD_getErrorCode(ZSTD_initDStream_usingDict(dctx, dict)), mem);

            // Clearing a dictionary does not allocate.
            assert_eq!(ZSTD_DCtx_loadDictionary(dctx, &[]), 0);
            assert_eq!(ZSTD_DCtx_loadDictionary_byReference(dctx, &[]), 0);
            assert_eq!(ZSTD_DCtx_refPrefix(dctx, &[]), 0);
            assert!(!ZSTD_isError(ZSTD_initDStream_usingDict(dctx, &[])));

            // A caller-owned DDict remains usable without allocation.
            assert_eq!(ZSTD_DCtx_refDDict(dctx, ddict), 0);
            let mut decoded = [0u8; 39];
            assert_eq!(ZSTD_decompressDCtx(dctx, &mut decoded, compressed), dict.len());
            assert_eq!(&decoded, dict);
            assert_eq!(ZSTD_DCtx_reset(dctx, ZSTD_DResetDirective::ZSTD_reset_session_and_parameters), 0);
            if stream {
                decoded.fill(0);
                assert!(!ZSTD_isError(ZSTD_initDStream_usingDDict(dctx, ddict)));
                let (mut opos, mut ipos) = (0, 0);
                assert_eq!(ZSTD_decompressStream(dctx, &mut decoded, &mut opos, compressed, &mut ipos), 0);
                assert_eq!(ipos, compressed.len());
                assert_eq!(opos, dict.len());
                assert_eq!(&decoded, dict);
            }
            assert_eq!(ZSTD_DCtx_reset(dctx, ZSTD_DResetDirective::ZSTD_reset_session_and_parameters), 0);
        }
    }
}

/// S33 (upstream `7c2b35973`, zstreamtest.c, issue #4843): a session reset
/// after a frame was started drops a single-use prefix that was never
/// consumed (here: the frame header is rejected), so it does not apply to
/// the next frame; a reset before any input keeps it.
#[test]
fn S33_session_reset_drops_unconsumed_prefix_after_frame_start() {
    let prefix = RDG_genBuffer(64 << 10, 0.5, 0.5, 7);
    let src: Vec<u8> = prefix[1000..1000 + (32 << 10)].to_vec();
    let mut cctx = ZSTD_createCCtx().unwrap();
    assert_eq!(ZSTD_CCtx_refPrefix(&mut cctx, &prefix), 0);
    let mut compressed = vec![0u8; ZSTD_compressBound(src.len())];
    let cSize = ZSTD_compress2(&mut cctx, &mut compressed, &src);
    assert!(!ZSTD_isError(cSize));
    let compressed = &compressed[..cSize];
    let mut decoded = vec![0u8; src.len()];
    let mut zd = ZSTD_createDCtx();
    let session = ZSTD_DResetDirective::ZSTD_reset_session_only;

    let badHeader = [0x28u8, 0xB5, 0x2F, 0xFD, 0x08, 0x00]; // reserved bit set
    assert_eq!(ZSTD_DCtx_refPrefix(&mut zd, &prefix), 0);
    let (mut opos, mut ipos) = (0, 0);
    let r = ZSTD_decompressStream(&mut zd, &mut decoded, &mut opos, &badHeader, &mut ipos);
    assert!(ZSTD_isError(r));
    assert_eq!(ZSTD_DCtx_reset(&mut zd, session), 0);
    let (mut opos, mut ipos) = (0, 0);
    let r = ZSTD_decompressStream(&mut zd, &mut decoded, &mut opos, compressed, &mut ipos);
    assert!(ZSTD_isError(r), "prefix must be gone");
    assert_eq!(ZSTD_DCtx_reset(&mut zd, session), 0);

    assert_eq!(ZSTD_DCtx_refPrefix(&mut zd, &prefix), 0);
    assert_eq!(ZSTD_DCtx_reset(&mut zd, session), 0);
    let (mut opos, mut ipos) = (0, 0);
    let r = ZSTD_decompressStream(&mut zd, &mut decoded, &mut opos, compressed, &mut ipos);
    assert_eq!(r, 0, "{}", ZSTD_getErrorName(r));
    assert_eq!(opos, src.len());
    assert!(decoded == src);
}

/// S37 (upstream `f40479334`, fuzzer.c "loading a dictionary containing
/// only header should return dictionary_corrupted"): a failed dictionary
/// load reports the DDict's error (it was `memory_allocation`), and the
/// context remains usable.
#[test]
fn S37_load_dictionary_reports_corrupted_dictionary() {
    let headerOnly = b"\x37\xa4\x30\xec\x11\x22\x33\x44";
    let mut dctx = ZSTD_createDCtx();
    assert_eq!(
        ZSTD_getErrorCode(ZSTD_DCtx_loadDictionary(&mut dctx, headerOnly)),
        ErrorCode::DictionaryCorrupted
    );
    assert_eq!(
        ZSTD_getErrorCode(ZSTD_DCtx_loadDictionary_byReference(&mut dctx, headerOnly)),
        ErrorCode::DictionaryCorrupted
    );
    let dict = dict_with_id(4321);
    let src: Vec<u8> = (0..5000u32).map(|i| b"entry value; "[(i % 13) as usize]).collect();
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut frame = vec![0u8; ZSTD_compressBound(src.len())];
    let cSize = ZSTD_compress_usingDict(&mut cctx, &mut frame, &src, &dict, 3);
    assert!(!ZSTD_isError(cSize));
    assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, &dict), 0);
    let mut out = vec![0u8; src.len()];
    assert_eq!(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame[..cSize]), src.len());
    assert!(out == src);
}

/// S39 (upstream `13192827d`, `test_decompressContinueWithoutBegin`):
/// `ZSTD_decompressContinue()` on a new context, or after a finished
/// frame, returns `stage_wrong`. A session reset does not replace
/// `ZSTD_decompressBegin()` (S38; the reset cases checked against upstream
/// with `w5_check.c`).
#[test]
fn S39_decompressContinue_requires_decompressBegin() {
    let src = [b'a'; 1000];
    let mut compressed = vec![0u8; ZSTD_compressBound(src.len())];
    let cSize = ZSTD_compress(&mut compressed, &src, 1);
    assert!(!ZSTD_isError(cSize));
    let mut decoded = [0u8; 1000];
    let mut dctx = ZSTD_createDCtx();

    // new context
    assert_eq!(ZSTD_nextSrcSizeToDecompress(&dctx), 0);
    assert_eq!(
        ZSTD_getErrorCode(ZSTD_decompressContinue(&mut dctx, &mut decoded, &[])),
        ErrorCode::StageWrong
    );

    // finished frame
    assert_eq!(ZSTD_decompressBegin(&mut dctx), 0);
    let (mut cPos, mut dPos) = (0, 0);
    while ZSTD_nextSrcSizeToDecompress(&dctx) != 0 {
        let inSize = ZSTD_nextSrcSizeToDecompress(&dctx);
        let outSize =
            ZSTD_decompressContinue(&mut dctx, &mut decoded[dPos..], &compressed[cPos..cPos + inSize]);
        assert!(!ZSTD_isError(outSize), "{}", ZSTD_getErrorName(outSize));
        cPos += inSize;
        dPos += outSize;
    }
    assert_eq!(cPos, cSize);
    assert_eq!(dPos, src.len());
    assert_eq!(
        ZSTD_getErrorCode(ZSTD_decompressContinue(&mut dctx, &mut decoded, &[])),
        ErrorCode::StageWrong
    );
    // A session reset does not initialize the decoder.
    assert_eq!(ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_session_only), 0);
    assert_eq!(ZSTD_nextSrcSizeToDecompress(&dctx), 0);
    assert_eq!(
        ZSTD_getErrorCode(ZSTD_decompressContinue(&mut dctx, &mut decoded, &compressed[..5])),
        ErrorCode::StageWrong
    );
    // Nor does a finished stream.
    let (mut op, mut ip) = (0, 0);
    let r = ZSTD_decompressStream(&mut dctx, &mut decoded, &mut op, &compressed[..cSize], &mut ip);
    assert_eq!((r, op), (0, src.len()));
    assert_eq!(
        ZSTD_getErrorCode(ZSTD_decompressContinue(&mut dctx, &mut decoded, &compressed[..5])),
        ErrorCode::StageWrong
    );
    // A frame interrupted by a session reset keeps its bufferless state
    // (upstream: the next size is still the rest of the header, and the
    // frame can be resumed).
    assert_eq!(ZSTD_decompressBegin(&mut dctx), 0);
    assert_eq!(ZSTD_decompressContinue(&mut dctx, &mut decoded, &compressed[..5]), 0);
    assert_eq!(ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_session_only), 0);
    assert_eq!(ZSTD_nextSrcSizeToDecompress(&dctx), 2);
    let (mut cPos, mut dPos) = (5, 0);
    while ZSTD_nextSrcSizeToDecompress(&dctx) != 0 {
        let inSize = ZSTD_nextSrcSizeToDecompress(&dctx);
        let outSize =
            ZSTD_decompressContinue(&mut dctx, &mut decoded[dPos..], &compressed[cPos..cPos + inSize]);
        assert!(!ZSTD_isError(outSize), "{}", ZSTD_getErrorName(outSize));
        cPos += inSize;
        dPos += outSize;
    }
    assert_eq!((cPos, dPos), (cSize, src.len()));
}

/// Input for the S40 stable-buffer tests (upstream's `CNBuffer`).
fn stable_input_buffer() -> Vec<u8> {
    RDG_genBuffer((1 << 20) + (64 << 10), 0.5, 0.0, 0x1234)
}

/// S40 (upstream `308bfb66d`, zstreamtest.c "ZSTD_c_stableInBuffer : a new
/// session ignores input pending in the abandoned frame", issue #4868):
/// input left pending by `ZSTD_e_continue` belongs to the abandoned frame.
/// Before upstream's fix, the next frame started that many bytes before the
/// new input. (Already: the port's session reset dropped it.)
#[test]
fn S40_new_session_ignores_pending_stable_input() {
    let cn = stable_input_buffer();
    let src2 = &cn[1 << 20..(1 << 20) + (50 << 10)];
    let mut compressed = vec![0u8; ZSTD_compressBound(cn.len())];
    let mut decoded = vec![0u8; cn.len()];
    let mut cctx = ZSTD_createCCtx().unwrap();
    // 0: pending before initialization, 1: pending within a frame,
    // 2: multi-threaded, 3: new session started by ZSTD_compress2()
    for pendingCase in 0..4 {
        if pendingCase == 2 && !cfg!(feature = "mt") {
            continue;
        }
        let inSize = if pendingCase == 1 { 200 << 10 } else { 1 << 10 };
        assert_eq!(
            ZSTD_CCtx_reset(&mut cctx, ZSTD_ResetDirective::ZSTD_reset_session_and_parameters),
            0
        );
        assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_stableInBuffer, 1)));
        if pendingCase == 2 {
            assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_nbWorkers, 2)));
        }
        let (mut op, mut ip) = (0, 0);
        let r = ZSTD_compressStream2(
            &mut cctx, &mut compressed, &mut op, &cn[..inSize], &mut ip,
            ZSTD_EndDirective::ZSTD_e_continue,
        );
        assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
        let frameSize = if pendingCase == 3 {
            let n = ZSTD_compress2(&mut cctx, &mut compressed, src2);
            assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
            n
        } else {
            assert_eq!(ZSTD_CCtx_reset(&mut cctx, ZSTD_ResetDirective::ZSTD_reset_session_only), 0);
            let (mut op, mut ip) = (0, 0);
            // unknown size : keeps multi-threading enabled
            if pendingCase == 2 {
                let r = ZSTD_compressStream2(
                    &mut cctx, &mut compressed, &mut op, src2, &mut ip, ZSTD_EndDirective::ZSTD_e_flush,
                );
                assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
            }
            let r = ZSTD_compressStream2(
                &mut cctx, &mut compressed, &mut op, src2, &mut ip, ZSTD_EndDirective::ZSTD_e_end,
            );
            assert_eq!(r, 0, "case {pendingCase}: compression should be successful and fully flushed");
            op
        };
        let decSize = ZSTD_decompress(&mut decoded, &compressed[..frameSize]);
        assert_eq!(decSize, src2.len(), "case {pendingCase}");
        assert!(decoded[..decSize] == *src2, "case {pendingCase}");
    }
}

/// S40 (upstream `35eb4e691`, zstreamtest.c "ZSTD_c_stableInBuffer : pending
/// input is checked when compression starts"): a different src pointer, or
/// `ZSTD_c_stableInBuffer` disabled while input is pending, is rejected
/// also by a call that starts compression.
#[test]
fn S40_pending_stable_input_is_checked_when_compression_starts() {
    let cn = stable_input_buffer();
    let mut compressed = vec![0u8; ZSTD_compressBound(cn.len())];
    let mut cctx = ZSTD_createCCtx().unwrap();
    // 0: different src pointer, 1: ZSTD_c_stableInBuffer disabled
    for violation in 0..2 {
        assert_eq!(
            ZSTD_CCtx_reset(&mut cctx, ZSTD_ResetDirective::ZSTD_reset_session_and_parameters),
            0
        );
        assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_stableInBuffer, 1)));
        let (mut op, mut ip) = (0, 0);
        let r = ZSTD_compressStream2(
            &mut cctx, &mut compressed, &mut op, &cn[..1 << 10], &mut ip,
            ZSTD_EndDirective::ZSTD_e_continue,
        );
        assert!(!ZSTD_isError(r));
        let input: &[u8] = if violation == 0 {
            ip = 0;
            &cn[1 << 20..(1 << 20) + (1 << 10)]
        } else {
            assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_stableInBuffer, 0)));
            &cn[..2 << 10]
        };
        let r = ZSTD_compressStream2(
            &mut cctx, &mut compressed, &mut op, input, &mut ip, ZSTD_EndDirective::ZSTD_e_end,
        );
        assert_eq!(
            ZSTD_getErrorCode(r),
            ErrorCode::StabilityConditionNotRespected,
            "case {violation}"
        );
    }
}

/// S40 (upstream `c55665add`, zstreamtest.c "ZSTD_c_stableInBuffer :
/// ZSTD_endStream() on pending input, new context"): upstream's
/// `ZSTD_endStream()` now finishes input still pending before the frame's
/// parameters are applied, by re-reading the caller's stable buffer. Rust
/// keeps no reference to that buffer (documented divergence): it returns
/// `stabilityCondition_notRespected`, and the caller finishes the frame
/// with `ZSTD_compressStream2()` and the same buffer.
#[test]
fn S40_endStream_on_pending_stable_input() {
    let cn = stable_input_buffer();
    let src = &cn[..1 << 10];
    let mut compressed = vec![0u8; ZSTD_compressBound(cn.len())];
    let mut cctx = ZSTD_createCCtx().unwrap();
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_stableInBuffer, 1)));
    let (mut op, mut ip) = (0, 0);
    let r = ZSTD_compressStream2(
        &mut cctx, &mut compressed, &mut op, src, &mut ip, ZSTD_EndDirective::ZSTD_e_continue,
    );
    assert!(!ZSTD_isError(r));
    assert_eq!(
        ZSTD_getErrorCode(ZSTD_endStream(&mut cctx, &mut compressed, &mut op)),
        ErrorCode::StabilityConditionNotRespected
    );
    let r = ZSTD_compressStream2(
        &mut cctx, &mut compressed, &mut op, src, &mut ip, ZSTD_EndDirective::ZSTD_e_end,
    );
    assert_eq!(r, 0, "compression should be successful and fully flushed");
    let mut decoded = vec![0u8; src.len()];
    assert_eq!(ZSTD_decompress(&mut decoded, &compressed[..op]), src.len());
    assert!(decoded == src);
}

// ---------------------------------------------------------------------
// S41 to S46: the multi-DDict (`ZSTD_d_refMultipleDDicts`) series. Port of
// upstream's `test_multipleDDicts` fixtures (fuzzer.c). The DDicts share
// entropy tables but have different content; the handcrafted frame always
// copies eight dictionary bytes, so it cannot pass with the wrong
// dictionary. Rust's DDicts are shared handles (GH #2), so "freeing" a
// DDict only drops the caller's handle; the context's own handles are
// released with the set (checked in `src/decompress/zstd_ddict.rs`).
// ---------------------------------------------------------------------

const MDICT_KNOWN_SIZE: u32 = 1;
const MDICT_CHECKSUM: u32 = 2;

fn mdict_make_dict(id: u32, fill: u8) -> [u8; 44] {
    const HEADER: [u8; 28] = [
        0x37, 0xa4, 0x30, 0xec, 0, 0, 0, 0, // magic and dictionary ID
        128, 0x10, // Huffman table
        0x10, 0x3f, 0x10, 0x3f, 0x10, 0x3f, // FSE tables: symbols 0 and 1
        4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, // repeat offsets
    ];
    let mut d = [fill; 44];
    d[..28].copy_from_slice(&HEADER);
    d[4..8].copy_from_slice(&id.to_le_bytes());
    d
}

/// ID 0 creates a raw-content DDict; other IDs create formatted DDicts.
fn mdict_create_dict(id: u32, fill: u8) -> Box<ZSTD_DDict> {
    let bytes = mdict_make_dict(id, fill);
    let ddict = if id != 0 { ZSTD_createDDict(&bytes) } else { ZSTD_createDDict(&bytes[28..]) }
        .unwrap();
    assert_eq!(ZSTD_getDictID_fromDDict(&ddict), id);
    ddict
}

/// One compressed block, no literals, one match of length 8 at offset 4.
/// ID 0 omits the frame's dictID. A known content size permits the
/// streaming shortcut; the optional checksum is for "AAAAAAAA".
fn mdict_make_frame(id: u32, flags: u32) -> Vec<u8> {
    const BLOCK: [u8; 10] = [
        0x3d, 0, 0, // last compressed block, seven-byte payload
        0, 1, 0x54, // no literals; one sequence; RLE sequence tables
        0, 0, 5, 1, // LL=0, repeat offset, ML=8, bitstream
    ];
    let knownSize = flags & MDICT_KNOWN_SIZE != 0;
    let checksum = flags & MDICT_CHECKSUM != 0;
    let mut v = ZSTD_MAGICNUMBER.to_le_bytes().to_vec();
    v.push((if id != 0 { 3 } else { 0 }) | (if knownSize { 32 } else { 0 }) | (if checksum { 4 } else { 0 }));
    if !knownSize {
        v.push(0); // 1 KiB window
    }
    if id != 0 {
        v.extend_from_slice(&id.to_le_bytes());
    }
    if knownSize {
        v.push(8);
    }
    v.extend_from_slice(&BLOCK);
    if checksum {
        v.extend_from_slice(&(XXH64(b"AAAAAAAA", 0) as u32).to_le_bytes());
    }
    v
}

fn mdict_make_skip(variant: u32) -> Vec<u8> {
    let mut v = (ZSTD_MAGIC_SKIPPABLE_START + variant).to_le_bytes().to_vec();
    v.extend_from_slice(&[0; 4]); // empty skippable frame
    v
}

/// Register one or two DDicts in a new multiple-DDict context.
fn mdict_create_context(first: Option<&ZSTD_DDict>, second: Option<&ZSTD_DDict>) -> Box<ZSTD_DCtx> {
    let mut dctx = ZSTD_createDCtx();
    assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_refMultipleDDicts, 1), 0);
    for d in [first, second].into_iter().flatten() {
        assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, d), 0);
    }
    dctx
}

/// Feed complete frames in chunks, returning the first error or the total
/// output. There is enough output space, so every call must make progress.
fn mdict_decompress_stream(dctx: &mut ZSTD_DCtx, dst: &mut [u8], src: &[u8], chunk: usize) -> usize {
    assert!(chunk != 0);
    let (mut op, mut pos, mut ret) = (0, 0, 1);
    while pos < src.len() {
        let n = (src.len() - pos).min(chunk);
        let input = &src[pos..pos + n];
        let mut ip = 0;
        while ip < n {
            let (oldIn, oldOut) = (ip, op);
            ret = ZSTD_decompressStream(dctx, dst, &mut op, input, &mut ip);
            if ZSTD_isError(ret) {
                return ret;
            }
            assert!(ip > oldIn || op > oldOut);
        }
        pos += n;
    }
    assert_eq!(ret, 0);
    op
}

/// The bufferless API requires exactly the input size requested.
fn mdict_decompress_continue(dctx: &mut ZSTD_DCtx, dst: &mut [u8], src: &[u8]) -> usize {
    let (mut ip, mut op) = (0, 0);
    loop {
        let n = ZSTD_nextSrcSizeToDecompress(dctx);
        if n == 0 {
            break;
        }
        assert!(n <= src.len() - ip);
        let r = ZSTD_decompressContinue(dctx, &mut dst[op..], &src[ip..ip + n]);
        if ZSTD_isError(r) {
            return r;
        }
        ip += n;
        op += r;
    }
    assert_eq!(ip, src.len());
    op
}

#[track_caller]
fn mdict_check_output(r: usize, out: &[u8], expected: &str) {
    assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
    assert_eq!(r, expected.len());
    assert_eq!(&out[..r], expected.as_bytes());
}

#[track_caller]
fn mdict_check_error(r: usize, expected: ErrorCode) {
    assert!(ZSTD_isError(r), "expected {expected:?}, got {r}");
    assert_eq!(ZSTD_getErrorCode(r), expected);
}

fn session_reset(dctx: &mut ZSTD_DCtx) {
    assert_eq!(ZSTD_DCtx_reset(dctx, ZSTD_DResetDirective::ZSTD_reset_session_only), 0);
}

fn set_multi(dctx: &mut ZSTD_DCtx, on: i32) {
    assert_eq!(ZSTD_DCtx_setParameter(dctx, ZSTD_dParameter::ZSTD_d_refMultipleDDicts, on), 0);
}

fn set_magicless(dctx: &mut ZSTD_DCtx) {
    let magicless = ZSTD_format_e::ZSTD_f_zstd1_magicless as i32;
    assert_eq!(ZSTD_DCtx_setParameter(dctx, ZSTD_dParameter::ZSTD_d_format, magicless), 0);
}

/// S41 (upstream `e34256124`, `FUZ_mdict_testZeroID`, extended by S46): a
/// registered raw-content DDict (ID 0) is not an empty slot, and a frame
/// whose ID shares its bucket must probe past it. (The probe already ended
/// at empty slots, since S1.)
#[test]
fn S41_multi_ddict_raw_dictionary_id_zero() {
    let zero = 0u32;
    let mut id = 1u32;
    let raw = mdict_create_dict(0, b'R');
    let mut dctx = mdict_create_context(Some(&raw), None);
    let mut out = [0u8; 32];
    // A nonzero ID in raw dictionary 0's initial 64-slot hash bucket.
    while XXH64(&id.to_le_bytes(), 0) & 63 != XXH64(&zero.to_le_bytes(), 0) & 63 {
        id += 1;
    }
    let full = mdict_create_dict(id, b'A');
    let frame = mdict_make_frame(id, 0);

    // An occupied ID-0 slot is not a match for the missing nonzero ID.
    mdict_check_error(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), ErrorCode::DictionaryWrong);
    session_reset(&mut dctx);
    mdict_check_error(mdict_decompress_stream(&mut dctx, &mut out, &frame, 1), ErrorCode::DictionaryWrong);
    session_reset(&mut dctx);

    // After insertion, lookup must probe past raw dictionary 0 to find A.
    // An actual ID-less frame must still find the raw dictionary itself.
    assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &full), 0);
    assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &raw), 0);
    mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), &out, "AAAAAAAA");
    mdict_check_output(mdict_decompress_stream(&mut dctx, &mut out, &frame, 1), &out, "AAAAAAAA");
    let frame = mdict_make_frame(0, 0);
    mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), &out, "RRRRRRRR");
    mdict_check_output(mdict_decompress_stream(&mut dctx, &mut out, &frame, 1), &out, "RRRRRRRR");
}

/// S42 (upstream `f8936f645`, `FUZ_mdict_testGrowth`): after the table
/// grows (at 75% load, when inserting the 49th DDict), rehashing keeps the
/// first entry. The growth point is checked in
/// `src/decompress/zstd_ddict.rs` (upstream counts allocations; Rust's
/// allocator hooks are never invoked).
#[test]
fn S42_multi_ddict_lookup_after_growth() {
    let ddicts: Vec<_> = (0..49u32).map(|i| mdict_create_dict(10000 + i, b'A' + (i % 26) as u8)).collect();
    let mut dctx = ZSTD_createDCtx();
    set_multi(&mut dctx, 1);
    for d in &ddicts {
        assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, d), 0);
    }
    let frame = mdict_make_frame(10000, 0);
    let mut out = [0u8; 32];
    mdict_check_output(mdict_decompress_stream(&mut dctx, &mut out, &frame, 1), &out, "AAAAAAAA");
}

/// S43 (upstream `91f8d02e4`, `FUZ_mdict_testClearReferences`): a
/// parameter reset, an empty dictionary or prefix and disabling
/// multiple-DDict mode (also after A was used) clear the set; A is not
/// consulted afterwards. (`refDDict(NULL)` is
/// `S15_refDDict_null_and_parameter_reset_drop_ddict_hash_set` in
/// `src/decompress/zstd_ddict.rs`: NULL is not part of the Rust API.)
#[test]
fn S43_multi_ddict_clear_references() {
    for mode in 0..4 {
        let a = mdict_create_dict(1111, b'A');
        let b = mdict_create_dict(2222, b'B');
        let mut dctx = mdict_create_context(Some(&a), None);
        let frame = mdict_make_frame(1111, 0);
        let mut out = [0u8; 32];
        match mode {
            0 => assert_eq!(ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_parameters), 0),
            1 => assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, &[]), 0),
            2 => assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, &[]), 0),
            _ => {
                // Even a dictionary already selected for decoding is released.
                mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), &out, "AAAAAAAA");
                set_multi(&mut dctx, 0);
            }
        }
        drop(a);
        mdict_check_error(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), ErrorCode::DictionaryWrong);
        set_multi(&mut dctx, 1);
        assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &b), 0);
        mdict_check_error(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), ErrorCode::DictionaryWrong);
    }
}

/// S44 (upstream `b7ea60678`, `FUZ_mdict_testDictionaryReplacement`, with
/// S45's correction): every local dictionary or prefix discards the DDict
/// set (the mode stays enabled), and referencing a DDict discards the local
/// dictionary or prefix, used or not.
#[test]
fn S44_multi_ddict_local_dictionary_replacement() {
    for mode in 0..5 {
        for used in [false, true] {
            let a = mdict_create_dict(1111, b'A');
            let b = mdict_create_dict(2222, b'B');
            let d = mdict_create_dict(4444, b'D');
            let mut dctx = mdict_create_context(Some(&a), Some(&b));
            let dict = mdict_make_dict(3333, b'C');
            let mut out = [0u8; 32];
            let rc = match mode {
                0 => ZSTD_DCtx_loadDictionary(&mut dctx, &dict),
                1 => ZSTD_DCtx_loadDictionary_byReference(&mut dctx, &dict),
                2 => ZSTD_DCtx_loadDictionary_advanced(
                    &mut dctx,
                    &dict[28..],
                    ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
                    ZSTD_dictContentType_e::ZSTD_dct_rawContent,
                ),
                3 => ZSTD_DCtx_refPrefix(&mut dctx, &dict[28..]),
                _ => ZSTD_DCtx_refPrefix_advanced(&mut dctx, &dict, ZSTD_dictContentType_e::ZSTD_dct_fullDict),
            };
            assert_eq!(rc, 0, "mode {mode}");
            drop(a);
            drop(b);
            if used {
                let frame = mdict_make_frame(0, 0);
                mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), &out, "CCCCCCCC");
            }
            // Going back to the set discards both an unused and an already
            // consumed prefix, as well as a sticky local dictionary.
            assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &d), 0);
            let frame = mdict_make_frame(1111, 0);
            mdict_check_error(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), ErrorCode::DictionaryWrong);
            let frame = mdict_make_frame(4444, 0);
            mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), &out, "DDDDDDDD");
        }
    }
}

/// S45 (upstream `924411448`, `FUZ_mdict_testStreaming`): skippable frames
/// select no dictionary; ordinary frames select their exact match on the
/// buffered and single-pass streaming paths; incomplete and rejected
/// headers trigger no lookup.
#[test]
fn S45_multi_ddict_streaming_frame_selection() {
    let a = mdict_create_dict(1111, b'A');
    let b = mdict_create_dict(7, b'B');
    let mut out = [0u8; 32];
    let cases = [(0, 1), (MDICT_KNOWN_SIZE, 64), (MDICT_KNOWN_SIZE | MDICT_CHECKSUM, 64)];

    for (flags, chunk) in cases {
        let mut dctx = mdict_create_context(Some(&b), Some(&a));
        let skip = mdict_make_skip(7);
        assert_eq!(mdict_decompress_stream(&mut dctx, &mut out, &skip, chunk), 0);
        let frame = mdict_make_frame(1111, flags);
        mdict_check_output(mdict_decompress_stream(&mut dctx, &mut out, &frame, chunk), &out, "AAAAAAAA");
    }
    for (flags, chunk) in cases {
        let mut dctx = mdict_create_context(Some(&a), Some(&b));
        let frame = mdict_make_frame(1111, flags);
        mdict_check_output(mdict_decompress_stream(&mut dctx, &mut out, &frame, chunk), &out, "AAAAAAAA");
    }
    // This set deliberately has no ID-0 entry.
    for invalid in [false, true] {
        let mut dctx = mdict_create_context(Some(&a), Some(&b));
        let mut data = mdict_make_frame(1111, 0);
        if invalid {
            data[..5].fill(0xff);
        }
        let (mut op, mut ip) = (0, 0);
        let r = ZSTD_decompressStream(&mut dctx, &mut out, &mut op, &data[..5], &mut ip);
        if invalid {
            mdict_check_error(r, ErrorCode::PrefixUnknown);
        } else {
            assert!(!ZSTD_isError(r) && r != 0);
            assert_eq!(ip, 5);
        }
        session_reset(&mut dctx);
        let frame = mdict_make_frame(1111, 0);
        mdict_check_output(mdict_decompress_stream(&mut dctx, &mut out, &frame, 1), &out, "AAAAAAAA");
    }
}

/// S45/S46 (upstream `924411448`, `9eabb4c8c`,
/// `FUZ_mdict_testStrictMatching`): neither a missing nonzero ID
/// (`dictionary_wrong`) nor an omitted ID (no dictionary, here
/// `corruption_detected`) falls back to the last DDict; ID 0 is a real key.
/// Frames compressed without a dictionary decode with or without an empty
/// ID-0 DDict.
#[test]
fn S45_multi_ddict_strict_dictionary_id_matching() {
    let a = mdict_create_dict(1111, b'A');
    let b = mdict_create_dict(2222, b'B');
    let raw = mdict_create_dict(0, b'R');
    let mut out = [0u8; 32];
    for mode in 0..4 {
        let magicless = mode >> 1 != 0;
        let shortcut = mode & 1 != 0;
        let mut dctx = mdict_create_context(Some(&a), Some(&b));
        let flags = if shortcut { MDICT_KNOWN_SIZE } else { 0 };
        let chunk = if shortcut { 32 } else { 1 };
        let skip = if magicless { 4 } else { 0 };
        if magicless {
            set_magicless(&mut dctx);
        }
        let frame = |id: u32| mdict_make_frame(id, flags)[skip..].to_vec();
        for missing in [0u32, 3333] {
            let expected =
                if missing == 0 { ErrorCode::CorruptionDetected } else { ErrorCode::DictionaryWrong };
            mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame(2222)), &out, "BBBBBBBB");
            mdict_check_error(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame(missing)), expected);
            session_reset(&mut dctx);
            mdict_check_output(mdict_decompress_stream(&mut dctx, &mut out, &frame(2222), chunk), &out, "BBBBBBBB");
            mdict_check_error(mdict_decompress_stream(&mut dctx, &mut out, &frame(missing), chunk), expected);
            session_reset(&mut dctx);
        }
        // ID 0 is a real key: registering raw R makes an ID-less frame use
        // R, even when a different DDict was most recently referenced.
        assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &raw), 0);
        assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &a), 0);
        mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame(0)), &out, "RRRRRRRR");
        assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &a), 0);
        mdict_check_output(mdict_decompress_stream(&mut dctx, &mut out, &frame(0), chunk), &out, "RRRRRRRR");
        mdict_check_output(mdict_decompress_stream(&mut dctx, &mut out, &frame(1111), chunk), &out, "AAAAAAAA");
        mdict_check_output(mdict_decompress_stream(&mut dctx, &mut out, &frame(0), chunk), &out, "RRRRRRRR");
    }

    let empty = ZSTD_createDDict(&[]).unwrap();
    assert_eq!(ZSTD_getDictID_fromDDict(&empty), 0);
    let mut dctx = mdict_create_context(Some(&a), None);
    let mut plain = [0u8; 128];
    let n = ZSTD_compress(&mut plain, b"no dictionary", 1);
    assert!(!ZSTD_isError(n));
    let plain = &plain[..n];
    mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, plain), &out, "no dictionary");
    session_reset(&mut dctx);
    mdict_check_output(mdict_decompress_stream(&mut dctx, &mut out, plain, 1), &out, "no dictionary");
    session_reset(&mut dctx);
    assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &empty), 0);
    assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &a), 0);
    mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, plain), &out, "no dictionary");
    assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &a), 0);
    mdict_check_output(mdict_decompress_stream(&mut dctx, &mut out, plain, 1), &out, "no dictionary");
}

/// S45/S46 (upstream `FUZ_mdict_testNoDictionary`): dictionary-free frames
/// neither inherit the preceding dictionary nor prevent the following
/// frame from selecting its own match, one-shot and streaming.
#[test]
fn S45_multi_ddict_dictionary_free_frames() {
    let a = mdict_create_dict(1111, b'A');
    let b = mdict_create_dict(2222, b'B');
    let mut plain = [0u8; 128];
    let plainSize = ZSTD_compress(&mut plain, b"no dictionary", 1);
    assert!(!ZSTD_isError(plainSize));
    let plain = &plain[..plainSize];
    assert_eq!(ZSTD_getDictID_fromFrame(plain), 0);
    assert_eq!(ZSTD_getFrameContentSize(plain), 13);
    let mut out = [0u8; 128];
    let expected = "BBBBBBBBno dictionaryAAAAAAAAno dictionary";
    for mode in 0..4 {
        let magicless = mode >> 1 != 0;
        let shortcut = mode & 1 != 0;
        let mut dctx = mdict_create_context(Some(&a), Some(&b));
        let flags = if shortcut { MDICT_KNOWN_SIZE } else { 0 };
        let chunk = if shortcut { 256 } else { 1 };
        let skip = if magicless { 4 } else { 0 };
        if magicless {
            set_magicless(&mut dctx);
        }
        let mut data = Vec::new();
        for id in [2222, 1111] {
            data.extend_from_slice(&mdict_make_frame(id, flags)[skip..]);
            data.extend_from_slice(&plain[skip..]);
        }
        mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &data), &out, expected);
        mdict_check_output(mdict_decompress_stream(&mut dctx, &mut out, &data, chunk), &out, expected);
    }
}

/// S46 (upstream `9eabb4c8c`, `FUZ_mdict_testOneShot`): every frame of a
/// one-shot call installs its own exact match, also after a reset, within
/// concatenated input, and after a failed header.
#[test]
fn S46_multi_ddict_one_shot_frame_selection() {
    let a = mdict_create_dict(1111, b'A');
    let b = mdict_create_dict(2222, b'B');
    let raw = mdict_create_dict(0, b'R');
    let mut out = [0u8; 32];
    for magicless in [false, true] {
        let mut dctx = mdict_create_context(Some(&raw), Some(&a));
        let skip = if magicless { 4 } else { 0 };
        assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &b), 0);
        if magicless {
            set_magicless(&mut dctx);
        }
        let frame = mdict_make_frame(1111, 0);
        mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame[skip..]), &out, "AAAAAAAA");
        session_reset(&mut dctx);
        let frame = mdict_make_frame(2222, 0);
        mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame[skip..]), &out, "BBBBBBBB");

        let mut data = if magicless { Vec::new() } else { mdict_make_skip(7) };
        for (i, id) in [1111, 2222, 0].into_iter().enumerate() {
            let f = mdict_make_frame(id, if i == 1 { MDICT_KNOWN_SIZE } else { 0 });
            data.extend_from_slice(&f[skip..]);
        }
        mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &data), &out, "AAAAAAAABBBBBBBBRRRRRRRR");
    }
    // Failed headers must not prevent the next frame from finding its match.
    for invalid in [false, true] {
        let mut dctx = mdict_create_context(Some(&raw), Some(&a));
        let mut frame = mdict_make_frame(1111, 0);
        if invalid {
            frame[..5].fill(0xff);
        }
        assert!(ZSTD_isError(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame[..5])));
        let frame = mdict_make_frame(1111, 0);
        mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), &out, "AAAAAAAA");
    }
}

/// S46 (upstream `FUZ_mdict_testExplicitDictionary`): entry points taking
/// an explicit dictionary (one-shot and bufferless) use it, not the set;
/// they do not change the set or the context's own dictionary.
#[test]
fn S46_multi_ddict_explicit_dictionary_apis() {
    let a = mdict_create_dict(1111, b'A');
    let b = mdict_create_dict(2222, b'B');
    let mut out = [0u8; 32];
    for local in [false, true] {
        let mut dctx = mdict_create_context(Some(&b), None);
        let mut dict = mdict_make_dict(2222, b'B');
        if local {
            assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, &dict), 0);
        }
        let frame = mdict_make_frame(1111, 0);
        mdict_check_error(ZSTD_decompress_usingDDict(&mut dctx, &mut out, &frame, &b), ErrorCode::DictionaryWrong);
        mdict_check_output(ZSTD_decompress_usingDDict(&mut dctx, &mut out, &frame, &a), &out, "AAAAAAAA");
        mdict_check_error(ZSTD_decompress_usingDict(&mut dctx, &mut out, &frame, &dict), ErrorCode::DictionaryWrong);
        dict = mdict_make_dict(1111, b'A');
        mdict_check_output(ZSTD_decompress_usingDict(&mut dctx, &mut out, &frame, &dict), &out, "AAAAAAAA");

        assert_eq!(ZSTD_decompressBegin_usingDDict(&mut dctx, &b), 0);
        mdict_check_error(mdict_decompress_continue(&mut dctx, &mut out, &frame), ErrorCode::DictionaryWrong);
        assert_eq!(ZSTD_decompressBegin_usingDDict(&mut dctx, &a), 0);
        mdict_check_output(mdict_decompress_continue(&mut dctx, &mut out, &frame), &out, "AAAAAAAA");

        let frame = mdict_make_frame(2222, 0);
        mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), &out, "BBBBBBBB");
        if !local {
            set_multi(&mut dctx, 0);
        }
        let frame = mdict_make_frame(0, 0);
        let r = ZSTD_decompressDCtx(&mut dctx, &mut out, &frame);
        if local {
            mdict_check_output(r, &out, "BBBBBBBB");
        } else {
            mdict_check_error(r, ErrorCode::CorruptionDetected);
        }
    }
}

/// S46 (upstream `FUZ_mdict_testPrefixCompatibility`): a prefix keeps its
/// single-dictionary behaviour (one-shot resolves it once per call, also
/// over concatenated and skippable frames; streaming consumes it on the
/// first frame), also when multiple-DDict mode is on with an empty set.
#[test]
fn S46_multi_ddict_prefix_compatibility() {
    let b = mdict_create_dict(2222, b'B');
    let prefix = [b'A'; 16];
    let mut out = [0u8; 32];
    for multiple in [false, true] {
        let mut dctx = if multiple { mdict_create_context(Some(&b), None) } else { ZSTD_createDCtx() };
        assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, &prefix), 0);
        let one = mdict_make_frame(0, 0);
        let two = [one.clone(), one.clone()].concat();
        mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &two), &out, "AAAAAAAAAAAAAAAA");
        mdict_check_error(ZSTD_decompressDCtx(&mut dctx, &mut out, &one), ErrorCode::CorruptionDetected);

        assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, &prefix), 0);
        mdict_check_output(mdict_decompress_stream(&mut dctx, &mut out, &one, 1), &out, "AAAAAAAA");
        mdict_check_error(mdict_decompress_stream(&mut dctx, &mut out, &one, 1), ErrorCode::CorruptionDetected);
        session_reset(&mut dctx);

        assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, &prefix), 0);
        let skip = mdict_make_skip(7);
        let data = [skip.clone(), one.clone()].concat();
        mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &data), &out, "AAAAAAAA");
        assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, &prefix), 0);
        assert_eq!(ZSTD_decompressDCtx(&mut dctx, &mut out, &skip), 0);
        mdict_check_error(ZSTD_decompressDCtx(&mut dctx, &mut out, &one), ErrorCode::CorruptionDetected);
        assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, &prefix), 0);
        mdict_check_error(mdict_decompress_stream(&mut dctx, &mut out, &data, 1), ErrorCode::CorruptionDetected);
    }
}

/// S46 (upstream `FUZ_mdict_testDisableSet`): disabling multiple-DDict
/// mode discards the whole set, used or not, and no dictionary from it is
/// kept; with no set, toggling the mode keeps a local dictionary, prefix or
/// single DDict.
#[test]
fn S46_multi_ddict_disabling_the_set() {
    let mut out = [0u8; 32];
    for mode in 0..4 {
        let a = mdict_create_dict(1111, b'A');
        let b = mdict_create_dict(2222, b'B');
        let raw = mdict_create_dict(0, b'R');
        let d = mdict_create_dict(3333, b'D');
        let mut dctx = mdict_create_context(Some(&a), Some(&b));
        assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &raw), 0);
        let frame = mdict_make_frame(1111, if mode == 3 { MDICT_KNOWN_SIZE } else { 0 });
        if mode != 0 {
            let r = if mode == 1 {
                ZSTD_decompressDCtx(&mut dctx, &mut out, &frame)
            } else {
                mdict_decompress_stream(&mut dctx, &mut out, &frame, if mode == 2 { 1 } else { 32 })
            };
            mdict_check_output(r, &out, "AAAAAAAA");
        }
        set_multi(&mut dctx, 0);
        drop((a, b, raw));
        let frame = mdict_make_frame(0, 0);
        mdict_check_error(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), ErrorCode::CorruptionDetected);
        set_multi(&mut dctx, 1);
        let frame = mdict_make_frame(1111, 0);
        mdict_check_error(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), ErrorCode::DictionaryWrong);
        assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &d), 0);
        mdict_check_error(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), ErrorCode::DictionaryWrong);
        let frame = mdict_make_frame(3333, 0);
        mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), &out, "DDDDDDDD");
    }
    for mode in 0..3 {
        let a = mdict_create_dict(1111, b'A');
        let mut dctx = ZSTD_createDCtx();
        let dict = mdict_make_dict(1111, b'A');
        let rc = match mode {
            0 => ZSTD_DCtx_loadDictionary(&mut dctx, &dict),
            1 => ZSTD_DCtx_refPrefix_advanced(&mut dctx, &dict, ZSTD_dictContentType_e::ZSTD_dct_fullDict),
            _ => ZSTD_DCtx_refDDict(&mut dctx, &a),
        };
        assert_eq!(rc, 0);
        set_multi(&mut dctx, 1);
        set_multi(&mut dctx, 0);
        let frame = mdict_make_frame(1111, 0);
        mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), &out, "AAAAAAAA");
    }
}

/// S46 (upstream `FUZ_mdict_testEmptyDDict`): an empty DDict (ID 0)
/// replaces the previous frame's history; the explicit and bufferless
/// APIs accept it; empty frames decode into an empty output buffer.
#[test]
fn S46_multi_ddict_empty_dictionaries() {
    let a = mdict_create_dict(1111, b'A');
    let mut plain = [0u8; 128];
    let plainSize = ZSTD_compress(&mut plain, b"no dictionary", 1);
    assert!(!ZSTD_isError(plainSize));
    let plain = &plain[..plainSize];
    let mut emptyFrame = [0u8; 32];
    let emptySize = ZSTD_compress(&mut emptyFrame, &[], 1);
    assert!(!ZSTD_isError(emptySize));
    let emptyFrame = &emptyFrame[..emptySize];
    let mut out = [0u8; 32];
    for empty in [ZSTD_createDDict(&[]).unwrap(), ZSTD_createDDict_byReference(&[]).unwrap()] {
        assert_eq!(ZSTD_getDictID_fromDDict(&empty), 0);
        let mut dctx = mdict_create_context(Some(&empty), Some(&a));
        let frame = mdict_make_frame(1111, 0);
        mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, &frame), &out, "AAAAAAAA");
        mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, plain), &out, "no dictionary");
        mdict_check_output(mdict_decompress_stream(&mut dctx, &mut out, plain, 1), &out, "no dictionary");
        mdict_check_output(mdict_decompress_stream(&mut dctx, &mut out, plain, plainSize), &out, "no dictionary");

        mdict_check_output(ZSTD_decompress_usingDDict(&mut dctx, &mut out, plain, &empty), &out, "no dictionary");
        assert_eq!(ZSTD_decompressBegin_usingDDict(&mut dctx, &empty), 0);
        mdict_check_output(mdict_decompress_continue(&mut dctx, &mut out, plain), &out, "no dictionary");

        assert_eq!(ZSTD_decompressDCtx(&mut dctx, &mut [], emptyFrame), 0);
        assert_eq!(mdict_decompress_stream(&mut dctx, &mut [], emptyFrame, 1), 0);
        assert_eq!(mdict_decompress_stream(&mut dctx, &mut [], emptyFrame, emptySize), 0);
        assert_eq!(ZSTD_decompress_usingDDict(&mut dctx, &mut [], emptyFrame, &empty), 0);
        assert_eq!(ZSTD_decompressBegin_usingDDict(&mut dctx, &empty), 0);
        assert_eq!(mdict_decompress_continue(&mut dctx, &mut [], emptyFrame), 0);

        set_multi(&mut dctx, 0);
        assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &empty), 0);
        mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut out, plain), &out, "no dictionary");
    }
}

// ---------------------------------------------------------------- W6

/// S47 (upstream test "oversized round buffer must fail cleanly on
/// 32-bit"): on 32-bit the round buffer size can exceed 4 GiB and wrapped in
/// `size_t`; the first `ZSTD_compressStream2()` call must fail with
/// `memory_allocation` instead. Unreachable on 64-bit (where these
/// configurations get a real, multi-GiB buffer, so the test does nothing
/// there, as upstream's). Run it with
/// `cargo +nightly miri test --target i686-unknown-linux-gnu --features mt
/// --test upstream_sync S47`.
/// - case 0: windowLog 30 with btultra2 (level 22) and LDM disabled makes
///   the overlap prefix 1 GiB, which bumps the job size to 1 GiB; 1 worker
///   needs 4 GiB, which wraps to 0.
/// - case 1: 16 workers with 256 MB jobs need 4.75 GiB, which wraps to
///   768 MB.
#[test]
#[cfg(feature = "mt")]
fn S47_oversized_round_buffer_fails_cleanly_on_32bit() {
    if core::mem::size_of::<usize>() != 4 {
        return;
    }
    let src = vec![b'a'; 1000];
    let mut out = vec![0u8; ZSTD_compressBound(src.len())];
    for (nbWorkers, windowLog, jobSize) in [(1, 30, 0), (16, 27, 256 << 20)] {
        let mut cctx = ZSTD_createCCtx().unwrap();
        for (p, v) in [
            (ZSTD_cParameter::ZSTD_c_nbWorkers, nbWorkers),
            (ZSTD_cParameter::ZSTD_c_compressionLevel, ZSTD_maxCLevel()),
            (ZSTD_cParameter::ZSTD_c_windowLog, windowLog),
            (ZSTD_cParameter::ZSTD_c_jobSize, jobSize),
            (ZSTD_cParameter::ZSTD_c_enableLongDistanceMatching, ZSTD_ParamSwitch_e::ZSTD_ps_disable as i32),
        ] {
            let r = ZSTD_CCtx_setParameter(&mut cctx, p, v);
            assert!(!ZSTD_isError(r), "{p:?}: {}", ZSTD_getErrorName(r));
        }
        let (mut inPos, mut outPos) = (0usize, 0usize);
        let r = ZSTD_compressStream2(
            &mut cctx, &mut out, &mut outPos, &src, &mut inPos,
            ZSTD_EndDirective::ZSTD_e_continue,
        );
        assert_eq!(ZSTD_getErrorCode(r), ErrorCode::MemoryAllocation, "case {nbWorkers}/{windowLog}");
        assert_eq!(inPos, 0);
    }
}

/// S48: the maximum MT job size is 256 MB on 32-bit (it was 512 MB, whose
/// level 22 round buffer of 4 x 512 MB a 32-bit address space cannot hold),
/// 1 GiB on 64-bit.
#[test]
#[cfg(feature = "mt")]
fn S48_mt_job_size_max() {
    let max = if core::mem::size_of::<usize>() == 4 { 256 << 20 } else { 1024 << 20 };
    let b = ZSTD_cParam_getBounds(ZSTD_cParameter::ZSTD_c_jobSize);
    assert_eq!((b.error, b.lowerBound, b.upperBound), (0, 0, max));
    // larger requests are clamped to the maximum
    let mut cctx = ZSTD_createCCtx().unwrap();
    let r = ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_jobSize, max + 1);
    assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
    let mut v = 0;
    assert_eq!(ZSTD_CCtx_getParameter(&cctx, ZSTD_cParameter::ZSTD_c_jobSize, &mut v), 0);
    assert_eq!(v, max);
}

// ---------------------------------------------------------------- W7

/// A frame with an 8-byte content size and one empty last raw block
/// (upstream `FUZ_contentSizeFrame`). Size APIs trust the declared size.
const CONTENT_SIZE_FRAME: [u8; 16] = [
    0x28, 0xB5, 0x2F, 0xFD, 0xE0, 0, 0, 0, 0, 0, 0, 0, 0, 0x01, 0x00, 0x00,
];

fn write_content_size_frame(dst: &mut [u8], contentSize: u64) {
    dst[..16].copy_from_slice(&CONTENT_SIZE_FRAME);
    dst[ZSTD_FRAMEIDSIZE + 1..ZSTD_FRAMEIDSIZE + 9].copy_from_slice(&contentSize.to_le_bytes());
}

/// S59 (upstream `64047114e`, fuzzer.c `test_decompressBoundOverflow`):
/// `ZSTD_decompressBound` rejects a sum of frame bounds that reaches the
/// reserved values instead of wrapping (the port saturated to
/// `ZSTD_CONTENTSIZE_UNKNOWN`).
#[test]
fn S59_decompressBound_rejects_unrepresentable_sums() {
    let tails: [u64; 8] = [0, 1, 0xFC, 0xFD, 0xFE, 0xFF, 0x100, 0x110];
    let skippable: [u8; 8] = [0x50, 0x2A, 0x4D, 0x18, 0, 0, 0, 0];
    let unknownSize: [u8; 9] = [0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x00, 0x01, 0x00, 0x00];
    let first: u64 = 0xFFFF_FFFF_FFFF_FF00;
    let maxBound = ZSTD_CONTENTSIZE_ERROR - 1;
    let frameSize = CONTENT_SIZE_FRAME.len();
    let skippableEnd = frameSize + skippable.len();
    let mut frames = [0u8; 2 * 16 + 8];

    assert_eq!(ZSTD_decompressBound(&[]), 0);
    write_content_size_frame(&mut frames, maxBound);
    assert_eq!(ZSTD_decompressBound(&frames[..frameSize]), maxBound);
    write_content_size_frame(&mut frames, ZSTD_CONTENTSIZE_ERROR);
    assert_eq!(ZSTD_decompressBound(&frames[..frameSize]), ZSTD_CONTENTSIZE_ERROR);
    write_content_size_frame(&mut frames, ZSTD_CONTENTSIZE_UNKNOWN);
    // A numeric bound or ERROR, never UNKNOWN.
    assert_ne!(ZSTD_decompressBound(&frames[..frameSize]), ZSTD_CONTENTSIZE_UNKNOWN);
    write_content_size_frame(&mut frames, first);
    assert_eq!(ZSTD_decompressBound(&frames[..frameSize]), first);
    for tail in tails {
        let expected = if tail <= maxBound - first { first + tail } else { ZSTD_CONTENTSIZE_ERROR };
        write_content_size_frame(&mut frames[frameSize..], tail);
        assert_eq!(ZSTD_decompressBound(&frames[..2 * frameSize]), expected, "tail {tail:#x}");
    }

    // The third addition must use the accumulated total, not the first size.
    let mut threeFrames = [0u8; 3 * 16];
    write_content_size_frame(&mut threeFrames, first);
    write_content_size_frame(&mut threeFrames[frameSize..], 0x80);
    write_content_size_frame(&mut threeFrames[2 * frameSize..], 0x7D);
    assert_eq!(ZSTD_decompressBound(&threeFrames), maxBound);
    write_content_size_frame(&mut threeFrames[2 * frameSize..], 0x7E);
    assert_eq!(ZSTD_decompressBound(&threeFrames), ZSTD_CONTENTSIZE_ERROR);

    // A skippable frame contributes zero, including at the largest result.
    write_content_size_frame(&mut frames, first);
    frames[frameSize..skippableEnd].copy_from_slice(&skippable);
    write_content_size_frame(&mut frames[skippableEnd..], maxBound - first);
    assert_eq!(ZSTD_decompressBound(&frames), maxBound);
    write_content_size_frame(&mut frames[skippableEnd..], 0x100);
    assert_eq!(ZSTD_decompressBound(&frames), ZSTD_CONTENTSIZE_ERROR);
    assert_eq!(ZSTD_decompressBound(&skippable), 0);

    // Unknown-size frames have a numeric bound, not an UNKNOWN sentinel.
    assert_eq!(ZSTD_getFrameContentSize(&unknownSize), ZSTD_CONTENTSIZE_UNKNOWN);
    assert_eq!(ZSTD_decompressBound(&unknownSize), 1024);
    write_content_size_frame(&mut frames, maxBound - 1024);
    frames[frameSize..frameSize + unknownSize.len()].copy_from_slice(&unknownSize);
    assert_eq!(ZSTD_decompressBound(&frames[..frameSize + unknownSize.len()]), maxBound);
    write_content_size_frame(&mut frames, maxBound - 1023);
    assert_eq!(
        ZSTD_decompressBound(&frames[..frameSize + unknownSize.len()]),
        ZSTD_CONTENTSIZE_ERROR
    );

    // Zero-sized frames remain valid; malformed trailing data does not.
    write_content_size_frame(&mut frames, 0);
    frames[frameSize..skippableEnd].copy_from_slice(&skippable);
    assert_eq!(ZSTD_decompressBound(&frames[..skippableEnd]), 0);
    assert_eq!(ZSTD_decompressBound(&frames[..skippableEnd - 1]), ZSTD_CONTENTSIZE_ERROR);
    frames[skippableEnd] = 0;
    assert_eq!(ZSTD_decompressBound(&frames[..skippableEnd + 1]), ZSTD_CONTENTSIZE_ERROR);
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum HistoryKind {
    None,
    Dictionary,
    DDict,
    InsertedPrefix,
    DecodedPrefix,
}

/// Picks upstream's `emptyDsts[n]` (`NULL`, `output1`, `output2` with
/// capacity 0): the port's slices are never NULL, an empty slice has a
/// dangling address.
fn empty_dst<'a>(n: usize, output1: &'a mut [u8], output2: &'a mut [u8]) -> &'a mut [u8] {
    match n {
        0 => &mut [],
        1 => &mut output1[..0],
        _ => &mut output2[..0],
    }
}

/// S60 (upstream `06e948c68`, fuzzer.c `test_decompressZeroByteHistory`):
/// a zero-byte output (empty frame header/block in `ZSTD_decompressContinue`,
/// an empty `ZSTD_insertBlock` or `ZSTD_decompressBlock`) must not move the
/// history endpoint, so a following match into the dictionary or prefix
/// still decodes, and one without history is still rejected. Upstream also
/// compares the context's history pointers; that half is the unit test
/// `zstd_decompress.rs` `S60_zero_byte_output_keeps_history_pointers`.
#[test]
fn S60_zero_byte_output_preserves_history() {
    // Magic, no checksum/content size/dictionary ID, and a 1 KiB window.
    let frameHeader: [u8; 6] = [0x28, 0xB5, 0x2F, 0xFD, 0, 0];
    let emptyBlocks: [&[u8]; 3] = [
        &[0, 0, 0],          // empty raw block
        &[2, 0, 0, b'A'],    // empty RLE block
        &[0x14, 0, 0, 0, 0], // compressed block: no literals or sequences
    ];
    let matchHeader: [u8; 3] = [0x3D, 0, 0];
    // No literals, one four-byte match at repeat offset 4.
    let matchBlock: [u8; 7] = [0, 1, 0x54, 0, 0, 1, 1];
    let emptyCompressedBlock: [u8; 2] = [0, 0];
    let literalsBlock: [u8; 6] = [0x20, b'w', b'x', b'y', b'z', 0];
    let dictionary = b"0123456789abcdef";
    let insertedPrefix = b"wxyz";
    let mut output1 = [0u8; 64];
    let mut output2 = [0u8; 64];
    let mut decodedPrefix = [0u8; 64];
    let mut dctx = ZSTD_createDCtx();
    let ddict = ZSTD_createDDict(dictionary).unwrap();
    let begin = |dctx: &mut ZSTD_DCtx, kind: HistoryKind| {
        let rc = match kind {
            HistoryKind::DDict => ZSTD_decompressBegin_usingDDict(dctx, &ddict),
            HistoryKind::Dictionary => ZSTD_decompressBegin_usingDict(dctx, dictionary),
            _ => ZSTD_decompressBegin(dctx),
        };
        assert_eq!(rc, 0);
    };
    let check = |result: usize, out: &[u8], kind: HistoryKind, expected: &[u8], what: &str| {
        if kind != HistoryKind::None {
            assert_eq!(result, 4, "{what}: {}", ZSTD_getErrorName(result));
            assert_eq!(&out[..4], expected, "{what}");
        } else {
            assert_eq!(ZSTD_getErrorCode(result), ErrorCode::CorruptionDetected, "{what}");
        }
    };

    // Bufferless frame decoding: headers and empty raw/RLE/compressed blocks
    // with any zero-capacity destination neither invent history nor discard
    // a real dictionary.
    for kind in [HistoryKind::None, HistoryKind::Dictionary, HistoryKind::DDict] {
        for (blockType, emptyBlock) in emptyBlocks.iter().enumerate() {
            let prefix = [&frameHeader[..], emptyBlock].concat();
            for emptyDstNb in 0..3 {
                for outputDstNb in 0..2 {
                    let what =
                        format!("continue {kind:?} block {blockType} empty {emptyDstNb} out {outputDstNb}");
                    begin(&mut dctx, kind);
                    let mut pos = 0;
                    while pos < prefix.len() {
                        let next = ZSTD_nextSrcSizeToDecompress(&dctx);
                        assert!(next != 0 && next <= prefix.len() - pos, "{what}");
                        let dst = empty_dst(emptyDstNb, &mut output1, &mut output2);
                        let r = ZSTD_decompressContinue(&mut dctx, dst, &prefix[pos..pos + next]);
                        assert_eq!(r, 0, "{what}");
                        pos += next;
                    }
                    assert_eq!(ZSTD_nextSrcSizeToDecompress(&dctx), matchHeader.len(), "{what}");
                    let out = if outputDstNb == 0 { &mut output1 } else { &mut output2 };
                    assert_eq!(ZSTD_decompressContinue(&mut dctx, out, &matchHeader), 0, "{what}");
                    let result = ZSTD_decompressContinue(&mut dctx, out, &matchBlock);
                    check(result, out, kind, b"cdef", &what);
                }
            }
        }
    }

    // The block APIs have the same invariant: empty insertion and empty
    // compressed blocks with no history, raw and prepared dictionaries, an
    // inserted raw prefix, and a previously decoded prefix.
    for kind in [
        HistoryKind::None,
        HistoryKind::Dictionary,
        HistoryKind::DDict,
        HistoryKind::InsertedPrefix,
        HistoryKind::DecodedPrefix,
    ] {
        for emptyInsertion in [true, false] {
            for emptyDstNb in 0..3 {
                for outputDstNb in 0..2 {
                    let what = format!(
                        "block {kind:?} insertion {emptyInsertion} empty {emptyDstNb} out {outputDstNb}"
                    );
                    begin(&mut dctx, kind);
                    if kind == HistoryKind::InsertedPrefix {
                        assert_eq!(ZSTD_insertBlock(&mut dctx, insertedPrefix), 4);
                    }
                    if kind == HistoryKind::DecodedPrefix {
                        assert_eq!(ZSTD_decompressBlock(&mut dctx, &mut decodedPrefix, &literalsBlock), 4);
                    }
                    let dst = empty_dst(emptyDstNb, &mut output1, &mut output2);
                    if emptyInsertion {
                        assert_eq!(ZSTD_insertBlock(&mut dctx, dst), 0, "{what}");
                    } else {
                        let r = ZSTD_decompressBlock(&mut dctx, dst, &emptyCompressedBlock);
                        assert_eq!(r, 0, "{what}");
                    }
                    let out = if outputDstNb == 0 { &mut output1 } else { &mut output2 };
                    let result = ZSTD_decompressBlock(&mut dctx, out, &matchBlock);
                    let expected: &[u8] = if matches!(kind, HistoryKind::Dictionary | HistoryKind::DDict) {
                        b"cdef"
                    } else {
                        b"wxyz"
                    };
                    check(result, out, kind, expected, &what);
                }
            }
        }
    }
}

fn check_empty_ddict(ddict: &ZSTD_DDict) {
    let frame: [u8; 13] = [0x28, 0xB5, 0x2F, 0xFD, 0x20, 4, 0x21, 0, 0, b'T', b'E', b'S', b'T'];
    let mut dst = [0u8; 4];
    let mut dctx = ZSTD_createDCtx();
    assert!(ZSTD_DDict_dictContent(ddict).is_empty());
    assert_eq!(ZSTD_DDict_dictSize(ddict), 0);
    assert_eq!(ZSTD_decompressBegin_usingDDict(&mut dctx, ddict), 0);
    assert_eq!(ZSTD_decompress_usingDDict(&mut dctx, &mut dst, &frame, ddict), 4);
    assert_eq!(&dst, b"TEST");
    dst = [0; 4];
    assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, ddict), 0);
    let (mut inPos, mut outPos) = (0, 0);
    assert_eq!(ZSTD_decompressStream(&mut dctx, &mut dst, &mut outPos, &frame, &mut inPos), 0);
    assert_eq!(inPos, frame.len());
    assert_eq!(outPos, dst.len());
    assert_eq!(&dst, b"TEST");
}

/// S70 (upstream `fa7136c49`, fuzzer.c `test_decoderPointerBoundaries`,
/// library-level half): empty DDicts (by copy or by reference, heap or
/// static) have no content and decode frames; nonempty raw dictionaries
/// keep their content; a frame of empty blocks decodes into an empty
/// output with the bufferless API and with a stable empty output buffer.
/// The history pointers of an empty DDict are checked by `zstd_ddict.rs`
/// `S70_empty_ddict_has_no_history`, the bitstream and Huffman boundaries
/// by the `S70_*` tests in `bitstream.rs` and `huf_decompress.rs`. The
/// pointer identity of by-reference DDicts is not checked: the port copies
/// (GH #2).
#[test]
fn S70_decoder_pointer_boundaries() {
    let emptyFrame: [u8; 10] = [0x28, 0xB5, 0x2F, 0xFD, 0, 0, 3, 0, 0, b'A'];
    let input = [0xA5u8; 16];
    let auto = ZSTD_dictContentType_e::ZSTD_dct_auto;
    for method in [ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy, ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef] {
        // Upstream passes NULL or a real buffer with size 0.
        for dict in [&[][..], &input[..0]] {
            let ddict = ZSTD_createDDict_advanced(dict, method, auto).unwrap();
            check_empty_ddict(&ddict);
            let workspaceSize = ZSTD_estimateDDictSize(0, method);
            let mut storage = Vec::new();
            let workspace = aligned_workspace(&mut storage, workspaceSize);
            let staticDDict = ZSTD_initStaticDDict(workspace, dict, method, auto).unwrap();
            check_empty_ddict(staticDDict);
        }
        // Nonempty raw dictionaries keep their content.
        let input = [0x5Au8; 16];
        let raw = ZSTD_dictContentType_e::ZSTD_dct_rawContent;
        let ddict = ZSTD_createDDict_advanced(&input, method, raw).unwrap();
        assert_eq!(ZSTD_DDict_dictSize(&ddict), input.len());
        assert_eq!(ZSTD_DDict_dictContent(&ddict), &input);
    }

    let mut dctx = ZSTD_createDCtx();
    assert_eq!(ZSTD_decompressBegin(&mut dctx), 0);
    let mut pos = 0;
    while ZSTD_nextSrcSizeToDecompress(&dctx) != 0 {
        let next = ZSTD_nextSrcSizeToDecompress(&dctx);
        assert!(next <= emptyFrame.len() - pos);
        assert_eq!(ZSTD_decompressContinue(&mut dctx, &mut [], &emptyFrame[pos..pos + next]), 0);
        pos += next;
    }
    assert_eq!(pos, emptyFrame.len());
    let reset = ZSTD_DResetDirective::ZSTD_reset_session_and_parameters;
    assert_eq!(ZSTD_DCtx_reset(&mut dctx, reset), 0);
    assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_stableOutBuffer, 1), 0);
    // One empty output buffer for both calls (upstream's `{ NULL, 0, 0 }`):
    // a stable output buffer must not move.
    let mut out: [u8; 0] = [];
    let mut outPos = 0;
    let mut inPos = 0;
    let r = ZSTD_decompressStream(&mut dctx, &mut out, &mut outPos, &emptyFrame[..6], &mut inPos);
    assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
    let mut inPos = 0;
    let r = ZSTD_decompressStream(&mut dctx, &mut out, &mut outPos, &emptyFrame[6..], &mut inPos);
    assert_eq!(r, 0);
    assert_eq!(outPos, 0);
}

// ---------------------------------------------------------------- W8

/// Upstream `FUZ_checkFrameCompletion`: one small frame through every frame
/// decompression entry point (one-shot, bufferless, streaming with the whole
/// input and byte by byte, the same two with a stable output buffer).
/// Byte-at-a-time input keeps `ZSTD_decompressStream` off its single-pass
/// shortcut. The trace assertions are left out (no tracing in the port).
#[track_caller]
fn check_frame_completion(frame: &[u8], expectedError: ErrorCode, ignoreChecksum: bool) {
    let mut dctx = ZSTD_createDCtx();
    for api in 0..6 {
        let mut out = [0u8; 16];
        let (mut r, mut consumed, mut produced) = (0usize, 0usize, 0usize);
        // Buffered streaming can exhaust its FCS-sized internal output
        // buffer before reaching the final size check.
        let apiError = if api == 3 && frame[4] & 0x20 != 0 && frame[5] == 4 {
            ErrorCode::DstSizeTooSmall
        } else {
            expectedError
        };
        let reset = ZSTD_DResetDirective::ZSTD_reset_session_and_parameters;
        assert_eq!(ZSTD_DCtx_reset(&mut dctx, reset), 0);
        let p = ZSTD_dParameter::ZSTD_d_forceIgnoreChecksum;
        assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, p, ignoreChecksum as i32), 0);
        if api >= 4 {
            let p = ZSTD_dParameter::ZSTD_d_stableOutBuffer;
            assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, p, 1), 0);
        }
        if api == 0 {
            r = ZSTD_decompressDCtx(&mut dctx, &mut out, frame);
            if !ZSTD_isError(r) {
                consumed = frame.len();
                produced = r;
            }
        } else if api == 1 {
            assert_eq!(ZSTD_decompressBegin(&mut dctx), 0);
            while ZSTD_nextSrcSizeToDecompress(&dctx) != 0 {
                let needed = ZSTD_nextSrcSizeToDecompress(&dctx);
                assert!(needed <= frame.len() - consumed, "truncated bufferless test frame");
                r = ZSTD_decompressContinue(
                    &mut dctx, &mut out[produced..], &frame[consumed..consumed + needed],
                );
                consumed += needed;
                if ZSTD_isError(r) {
                    break;
                }
                produced += r;
            }
        } else {
            let mut size = if api == 2 || api == 4 { frame.len() } else { 0 };
            let (mut ip, mut op) = (0usize, 0usize);
            loop {
                let (oldInput, oldOutput) = (ip, op);
                if size < frame.len() {
                    size += 1;
                }
                r = ZSTD_decompressStream(&mut dctx, &mut out, &mut op, &frame[..size], &mut ip);
                assert!(
                    !(!ZSTD_isError(r) && r != 0 && size == frame.len()
                        && ip == oldInput && op == oldOutput),
                    "API {api}: streaming made no progress"
                );
                if ZSTD_isError(r) || r == 0 {
                    break;
                }
            }
            consumed = ip;
            produced = op;
        }
        assert_eq!(
            ZSTD_getErrorCode(r), apiError,
            "API {api}: expected {apiError:?}, got {}", ZSTD_getErrorName(r)
        );
        if expectedError == ErrorCode::NoError {
            assert!(
                consumed == frame.len() && produced == 5 && &out[..5] == b"hello",
                "API {api}: incomplete or incorrect frame"
            );
        }
    }
}

/// S74 + S75 (upstream `5f919857d`, `24a1aff15`, `FUZ_testFrameCompletion`):
/// the bufferless and streaming decoders check the content size when an
/// empty last block ends the frame, and reject a compressed block with an
/// empty payload, as the one-shot decoder does.
#[test]
fn S75_frame_completion() {
    // Two raw blocks decode to "hello". Each fits even when FCS is 4, so
    // the overflow case reaches the frame-content-size check at frame end.
    const PREFIX: [u8; 17] =
        [0x28, 0xb5, 0x2f, 0xfd, 0x20, 0x05, 0x10, 0, 0, b'h', b'e', 0x18, 0, 0, b'l', b'l', b'o'];
    let cases: [(&[u8], bool); 9] = [
        (&[0x01, 0, 0], false),                   // empty last raw
        (&[0x03, 0, 0, b'x'], false),             // empty last RLE
        (&[0x15, 0, 0, 0, 0], false),             // valid empty compressed
        (&[0x00, 0, 0, 0x01, 0, 0], false),       // empty non-last raw
        (&[0x02, 0, 0, b'x', 0x01, 0, 0], false), // empty non-last RLE
        (&[0x14, 0, 0, 0, 0, 0x01, 0, 0], false), // empty non-last compressed
        (&[0x05, 0, 0], true),                    // missing compressed payload
        (&[0x04, 0, 0, 0x01, 0, 0], true),        // same, non-last
        (&[0x0d, 0, 0, 0], true),                 // truncated compressed payload
    ];
    for (i, &(tail, corrupt)) in cases.iter().enumerate() {
        // 3 selects unknown FCS; 4 and 6 mismatch the actual size of 5.
        for contentSize in 3..=6u8 {
            // Miri: a subset (unknown and too small FCS; no and corrupt checksum).
            if cfg!(miri) && contentSize > 4 {
                continue;
            }
            // No checksum, valid checksum, corrupt checksum, or ignore it.
            for checksum in 0..4u32 {
                if cfg!(miri) && checksum % 2 == 1 {
                    continue;
                }
                let mut frame = PREFIX.to_vec();
                frame[4] = (if contentSize == 3 { 0 } else { 0x20 }) | (if checksum != 0 { 4 } else { 0 });
                frame[5] = if contentSize == 3 { 0 } else { contentSize };
                frame.extend_from_slice(tail);
                if checksum != 0 {
                    let hash = XXH64(b"hello", 0) as u32;
                    frame.extend_from_slice(&(hash ^ (checksum >= 2) as u32).to_le_bytes());
                }
                let expectedError = if corrupt || contentSize == 4 || contentSize == 6 {
                    ErrorCode::CorruptionDetected
                } else if checksum == 2 {
                    ErrorCode::ChecksumWrong
                } else {
                    ErrorCode::NoError
                };
                eprintln!("case {i}, FCS {contentSize}, checksum {checksum}");
                check_frame_completion(&frame, expectedError, checksum == 3);
            }
        }
    }
}

/// S74 (upstream `5f919857d`): a frame that declares 1,000,000 bytes but
/// ends with an empty last block after 5 bytes is corrupt for streaming too.
#[test]
fn S74_empty_last_block_underflows_content_size() {
    let frame: [u8; 20] = [
        0x28, 0xb5, 0x2f, 0xfd, 0xa0, 0x40, 0x42, 0x0f, 0x00, 0x28, 0x00, 0x00, b'h', b'e',
        b'l', b'l', b'o', 0x01, 0x00, 0x00,
    ];
    let mut dctx = ZSTD_createDCtx();
    let mut out = [0u8; 16];
    let (mut ip, mut op) = (0, 0);
    let r = ZSTD_decompressStream(&mut dctx, &mut out, &mut op, &frame, &mut ip);
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::CorruptionDetected);
}

/// Upstream `FUZ_decompressStreamSplit`: decodes `src` with two calls, the
/// first one limited to `split` bytes of input.
fn decompress_stream_split(
    dctx: &mut ZSTD_DCtx,
    src: &[u8],
    split: usize,
    dst: &mut [u8],
) -> (usize, usize) {
    let reset = ZSTD_DResetDirective::ZSTD_reset_session_and_parameters;
    assert_eq!(ZSTD_DCtx_reset(dctx, reset), 0);
    let (mut ip, mut op) = (0, 0);
    let mut result = ZSTD_decompressStream(dctx, dst, &mut op, &src[..split], &mut ip);
    if !ZSTD_isError(result) && split < src.len() {
        result = ZSTD_decompressStream(dctx, dst, &mut op, src, &mut ip);
    }
    (result, op)
}

/// Upstream `FUZ_checkStreamSplits`: every split point must behave like no
/// split. `expected == None`: the stream must be rejected.
fn check_stream_splits(src: &[u8], expected: Option<&[u8]>) {
    // Large enough for the content size claimed by EMBEDDED_FRAME.
    const OUT_CAPACITY: usize = 128 << 10;
    let mut dctx = ZSTD_createDCtx();
    let mut refOut = vec![0u8; OUT_CAPACITY];
    let mut out = vec![0u8; OUT_CAPACITY];
    let (reference, refSize) = decompress_stream_split(&mut dctx, src, src.len(), &mut refOut);
    match expected {
        None => assert!(ZSTD_isError(reference)),
        Some(e) => {
            assert_eq!(reference, 0);
            assert_eq!(&refOut[..refSize], e);
        }
    }
    for split in 0..src.len() {
        let (result, outSize) = decompress_stream_split(&mut dctx, src, split, &mut out);
        assert_eq!(ZSTD_getErrorCode(result), ZSTD_getErrorCode(reference), "split {split}");
        if !ZSTD_isError(result) {
            assert_eq!(result, reference, "split {split}");
        }
        assert_eq!(outSize, refSize, "split {split}");
        assert_eq!(out[..refSize], refOut[..refSize], "split {split}");
    }
}

/// S77 (upstream `c0523aa5f`, `test_decompressStreamSplitHeader`): the
/// streaming single-pass shortcut starts at the current input, so it is
/// only taken when the whole frame header came from this call.
#[test]
fn S77_stream_split_frame_header() {
    // Needs a dictionary that is not provided; bytes 5.. form a valid
    // empty frame, which a shortcut from the middle would accept.
    const EMBEDDED_FRAME: [u8; 17] = [
        0x28, 0xB5, 0x2F, 0xFD, 0xE3, 0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x00, 0x01, 0x00, 0x00,
        0x00, 0x00, 0x00,
    ];
    // Reserved FHD bit; bytes 5.. start with a v0.7 legacy magic number.
    const EMBEDDED_LEGACY: [u8; 13] =
        [0x28, 0xB5, 0x2F, 0xFD, 0x08, 0x27, 0xB5, 0x2F, 0xFD, 0x00, 0x00, 0x00, 0x00];
    check_stream_splits(&EMBEDDED_FRAME, None);
    check_stream_splits(&EMBEDDED_LEGACY, None);

    let source: Vec<u8> = (0..257u32).map(|i| (i * 23) as u8).collect();
    let mut compressed = vec![0u8; ZSTD_compressBound(source.len())];
    let n = ZSTD_compress(&mut compressed, &source, 1);
    assert!(!ZSTD_isError(n), "{}", ZSTD_getErrorName(n));
    check_stream_splits(&compressed[..n], Some(&source));
}

/// Upstream `FUZ_compressWithPledgedSrcSize`: streams `src` with
/// `ZSTD_e_continue`, then ends; returns the first error (or 0) and the
/// compressed size.
#[cfg(feature = "mt")]
fn compress_with_pledged_src_size(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    src: &[u8],
    pledgedSrcSize: u64,
) -> (usize, usize) {
    let (mut ip, mut op) = (0, 0);
    let mut r = ZSTD_CCtx_reset(cctx, ZSTD_ResetDirective::ZSTD_reset_session_only);
    if !ZSTD_isError(r) {
        r = ZSTD_CCtx_setPledgedSrcSize(cctx, pledgedSrcSize);
    }
    while ip < src.len() && !ZSTD_isError(r) {
        r = ZSTD_compressStream2(cctx, dst, &mut op, src, &mut ip, ZSTD_EndDirective::ZSTD_e_continue);
    }
    loop {
        if ZSTD_isError(r) {
            break;
        }
        r = ZSTD_compressStream2(cctx, dst, &mut op, src, &mut ip, ZSTD_EndDirective::ZSTD_e_end);
        if r == 0 {
            break;
        }
    }
    (r, op)
}

#[cfg(feature = "mt")]
fn mt_stream(
    cctx: &mut ZSTD_CCtx,
    dst: &mut [u8],
    op: &mut usize,
    src: &[u8],
    ip: &mut usize,
    endOp: ZSTD_EndDirective,
) -> usize {
    let r = ZSTD_compressStream2(cctx, dst, op, src, ip, endOp);
    assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
    r
}

/// S78 (upstream `7ecc5bea9`, zstreamtest MT block): multithreaded
/// streaming checks the pledged size before input is handed to the
/// workers; a rejected call consumes and emits nothing and does not reset
/// the session. New input given while the end of a frame is being flushed
/// belongs to the next frame.
#[cfg(feature = "mt")]
#[test]
fn S78_mt_pledged_src_size() {
    use ZSTD_EndDirective::{ZSTD_e_continue, ZSTD_e_end, ZSTD_e_flush};
    const JOB_SIZE: usize = 1 << 20;
    const SRC_SIZE: usize = 4 * JOB_SIZE;
    let cn = RDG_genBuffer(SRC_SIZE, 0.5, 0.0, 78);
    let mut compressed = vec![0u8; ZSTD_compressBound(2 * SRC_SIZE)];
    let mut decoded = vec![0u8; 2 * SRC_SIZE];
    let mut mtctx = ZSTD_createCCtx().unwrap();
    for (p, v) in [
        (ZSTD_cParameter::ZSTD_c_nbWorkers, 2),
        (ZSTD_cParameter::ZSTD_c_jobSize, JOB_SIZE as i32),
    ] {
        assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut mtctx, p, v)));
    }

    // too large: must fail, and must not emit a complete frame
    let (r, cSize) =
        compress_with_pledged_src_size(&mut mtctx, &mut compressed, &cn, SRC_SIZE as u64 + 1);
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::SrcSizeWrong);
    assert!(ZSTD_isError(ZSTD_findFrameCompressedSize(&compressed[..cSize])));

    // New input while flushing the end of a frame: empty last job, the same
    // with a pledged size, last job with data.
    for variant in 0..3 {
        let lastChunkSize = if variant == 2 { JOB_SIZE } else { 0 };
        let (mut ip, mut op) = (0usize, 0usize);
        let firstSize = SRC_SIZE - lastChunkSize;
        assert_eq!(ZSTD_CCtx_reset(&mut mtctx, ZSTD_ResetDirective::ZSTD_reset_session_only), 0);
        if variant == 1 {
            assert_eq!(ZSTD_CCtx_setPledgedSrcSize(&mut mtctx, SRC_SIZE as u64), 0);
        }
        while ip < firstSize {
            mt_stream(&mut mtctx, &mut compressed, &mut op, &cn[..firstSize], &mut ip, ZSTD_e_continue);
        }
        // posts every job
        while mt_stream(&mut mtctx, &mut compressed, &mut op, &cn[..firstSize], &mut ip, ZSTD_e_flush) != 0 {}
        // last chunk, if any; no room: the frame ends, and stays unfinished
        let outSize = op;
        let r = mt_stream(&mut mtctx, &mut compressed[..outSize], &mut op, &cn, &mut ip, ZSTD_e_end);
        assert!(r != 0 && ip == SRC_SIZE, "variant {variant}");
        ip = 0; // new input, for the next frame
        // must not block
        while mt_stream(&mut mtctx, &mut compressed, &mut op, &cn, &mut ip, ZSTD_e_end) != 0 {}
        assert_eq!(ip, 0, "variant {variant}: input left for the next frame");
        // exactly the first frame
        assert_eq!(ZSTD_decompress(&mut decoded, &compressed[..op]), SRC_SIZE);
        assert!(decoded[..SRC_SIZE] == cn[..]);
        // the next frame
        while mt_stream(&mut mtctx, &mut compressed, &mut op, &cn, &mut ip, ZSTD_e_end) != 0 {}
        assert_eq!(ZSTD_decompress(&mut decoded, &compressed[..op]), 2 * SRC_SIZE);
        assert!(decoded[SRC_SIZE..] == cn[..]);
    }

    // too small: must fail before emitting anything, like the single-thread path
    let (r, cSize) =
        compress_with_pledged_src_size(&mut mtctx, &mut compressed, &cn, SRC_SIZE as u64 - 1);
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::SrcSizeWrong);
    assert_eq!(cSize, 0);

    // exact
    let (r, cSize) =
        compress_with_pledged_src_size(&mut mtctx, &mut compressed, &cn, SRC_SIZE as u64);
    assert_eq!(r, 0);
    assert_eq!(ZSTD_findDecompressedSize(&compressed[..cSize]), SRC_SIZE as u64);
    assert_eq!(ZSTD_decompress(&mut decoded, &compressed[..cSize]), SRC_SIZE);
    assert!(decoded[..SRC_SIZE] == cn[..]);
}

/// S79 (upstream `cfd06da02`, fuzzer.c "dictionary IDs in the encoded error
/// range"): dictionary IDs that read as error codes in a 32-bit `size_t`
/// load through every dictionary route. Run it under Miri with
/// `--target i686-unknown-linux-gnu` for the 32-bit case.
#[test]
fn S79_dictionary_ids_in_the_error_range() {
    let dictIDs = [1u32, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FF88, 0xFFFF_FF89, 0xFFFF_FFFF];
    let src = RDG_genBuffer(if cfg!(miri) { 2 << 10 } else { 16 << 10 }, 0.5, 0.0, 79);
    let mut dict = dict_with_id(1);
    let mut compressed = vec![0u8; ZSTD_compressBound(src.len())];
    let mut decoded = vec![0u8; src.len()];
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut dctx = ZSTD_createDCtx();
    for &dictID in &dictIDs {
        dict[4..8].copy_from_slice(&dictID.to_le_bytes()); // after the magic number
        assert_eq!(ZSTD_getDictID_fromDict(&dict), dictID);
        for mode in 0..3 {
            let cSize = match mode {
                0 => ZSTD_compress_usingDict(&mut cctx, &mut compressed, &src, &dict, 3),
                1 => {
                    let cdict = ZSTD_createCDict(&dict, 3).expect("CDict");
                    assert_eq!(ZSTD_getDictID_fromCDict(&cdict), dictID);
                    ZSTD_compress_usingCDict(&mut cctx, &mut compressed, &src, &cdict)
                }
                _ => {
                    let reset = ZSTD_ResetDirective::ZSTD_reset_session_and_parameters;
                    assert_eq!(ZSTD_CCtx_reset(&mut cctx, reset), 0);
                    assert_eq!(ZSTD_CCtx_loadDictionary(&mut cctx, &dict), 0);
                    ZSTD_compress2(&mut cctx, &mut compressed, &src)
                }
            };
            assert!(!ZSTD_isError(cSize), "{dictID:#x} mode {mode}: {}", ZSTD_getErrorName(cSize));
            assert_eq!(ZSTD_getDictID_fromFrame(&compressed[..cSize]), dictID);
            let r = ZSTD_decompress_usingDict(&mut dctx, &mut decoded, &compressed[..cSize], &dict);
            assert_eq!(r, src.len(), "{}", ZSTD_getErrorName(r));
            assert!(decoded == src);
        }
    }
}

/// S80 (upstream `98e7b6ac7`, `test_targetCBlockSize_dstCapacity`): with
/// `ZSTD_c_targetCBlockSize`, every destination capacity up to the bound
/// either fails with `dstSize_tooSmall` (below the bound) or round-trips.
/// Rust cannot write past the slice, so upstream's guard bytes are implied.
#[test]
fn S80_targetCBlockSize_dst_capacity() {
    let src = RDG_genBuffer(8 << 10, 0.5, 0.0, 0);
    let mut dst = vec![0u8; ZSTD_compressBound(src.len())];
    let mut decoded = vec![0u8; src.len()];
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut dctx = ZSTD_createDCtx();
    for (p, v) in [
        (ZSTD_cParameter::ZSTD_c_compressionLevel, 1),
        (ZSTD_cParameter::ZSTD_c_targetCBlockSize, 1340),
    ] {
        assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, p, v)));
    }
    for srcSize in [1300usize, 8 << 10] {
        let bound = ZSTD_compressBound(srcSize);
        for capacity in 0..=bound {
            let cSize = ZSTD_compress2(&mut cctx, &mut dst[..capacity], &src[..srcSize]);
            if ZSTD_isError(cSize) {
                assert_eq!(ZSTD_getErrorCode(cSize), ErrorCode::DstSizeTooSmall, "capacity {capacity}");
                assert!(capacity < bound);
            } else {
                assert!(cSize <= capacity);
                assert_eq!(ZSTD_decompressDCtx(&mut dctx, &mut decoded, &dst[..cSize]), srcSize);
                assert!(decoded[..srcSize] == src[..srcSize]);
            }
        }
    }
}

// ---------------------------------------------------------------------
// S82 (upstream `ae0791674`, fuzzer.c `test_sessionReset`): the prefix
// lifetime and one-shot calls on a dirty streaming session. `FUZ_pfx`:
// formatted dictionary "A" (its last 16 bytes are the raw content) and a
// frame that decodes to "AAAAAAAA" only when dictionary A is available.
// ---------------------------------------------------------------------

struct Pfx {
    dctx: Box<ZSTD_DCtx>,
    dict: [u8; 44],
    frame: Vec<u8>,
    asFullDict: bool,
}

impl Pfx {
    fn new(asFullDict: bool) -> Self {
        Pfx {
            dctx: ZSTD_createDCtx(),
            dict: mdict_make_dict(1111, b'A'),
            frame: mdict_make_frame(0, 0),
            asFullDict,
        }
    }

    fn reference(&mut self) {
        let r = if self.asFullDict {
            ZSTD_DCtx_refPrefix_advanced(&mut self.dctx, &self.dict, ZSTD_dictContentType_e::ZSTD_dct_fullDict)
        } else {
            ZSTD_DCtx_refPrefix(&mut self.dctx, &self.dict[28..])
        };
        assert_eq!(r, 0);
    }

    /// Is the prefix still referenced? Probes with `ZSTD_decompressDCtx`,
    /// which consumes it.
    fn is_set(&mut self) -> bool {
        let mut out = [0u8; 8];
        let r = ZSTD_decompressDCtx(&mut self.dctx, &mut out, &self.frame);
        r == 8 && &out == b"AAAAAAAA"
    }
}

/// Begin streaming a frame, but stop after `size` bytes of input.
fn pfx_start_stream(dctx: &mut ZSTD_DCtx, src: &[u8], size: usize) {
    let mut out = [0u8; 32];
    let (mut op, mut ip) = (0, 0);
    let r = ZSTD_decompressStream(dctx, &mut out, &mut op, &src[..size], &mut ip);
    assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
    assert!(r != 0, "frame not finished");
}

/// `ZSTD_decompressDCtx` uses the prefix for exactly one call, whatever the
/// input; the explicit-dictionary functions don't consume it.
fn pfx_test_one_shot(mode: bool) {
    let mut p = Pfx::new(mode);
    let b = mdict_create_dict(0, b'B');
    let rawB = [b'B'; 16];
    let mut out = [0u8; 32];

    // Every frame of a single call, including after a skippable frame, uses the prefix.
    let mut input = mdict_make_skip(0);
    input.extend_from_slice(&p.frame);
    input.extend_from_slice(&p.frame);
    p.reference();
    let r = ZSTD_decompressDCtx(&mut p.dctx, &mut out, &input);
    mdict_check_output(r, &out, "AAAAAAAAAAAAAAAA");
    assert!(!p.is_set());

    // Consumed even when there is no frame to decode, or the call fails.
    for i in 0..3 {
        let input = match i {
            0 => Vec::new(),
            1 => mdict_make_skip(0),
            _ => vec![0xff; 8],
        };
        p.reference();
        let r = ZSTD_decompressDCtx(&mut p.dctx, &mut out, &input);
        assert_eq!(ZSTD_isError(r), i == 2);
        assert!(!p.is_set());
    }

    // Explicit dictionaries take precedence and do not consume the prefix.
    p.reference();
    let r = ZSTD_decompress_usingDict(&mut p.dctx, &mut out, &p.frame, &rawB);
    mdict_check_output(r, &out, "BBBBBBBB");
    let r = ZSTD_decompress_usingDDict(&mut p.dctx, &mut out, &p.frame, &b);
    mdict_check_output(r, &out, "BBBBBBBB");
    assert!(p.is_set());
}

/// `ZSTD_decompressStream` uses the prefix until the first frame is complete.
fn pfx_test_streaming(mode: bool) {
    let skipEmpty: &[u8] = &[0x50, 0x2a, 0x4d, 0x18, 0, 0, 0, 0];
    let skipData: &[u8] = &[0x5f, 0x2a, 0x4d, 0x18, 5, 0, 0, 0, 1, 2, 3, 4, 5];
    let emptyFrame: &[u8] = &[0x28, 0xb5, 0x2f, 0xfd, 0x20, 0, 1, 0, 0]; // no content
    let mut p = Pfx::new(mode);
    let mut out = [0u8; 32];

    // Frames with and without a known size, which can be decoded in one pass.
    for flags in [0, MDICT_KNOWN_SIZE] {
        let frame = mdict_make_frame(0, flags);
        for chunk in 1..=frame.len() {
            p.reference();
            let r = mdict_decompress_stream(&mut p.dctx, &mut out, &frame, chunk);
            mdict_check_output(r, &out, "AAAAAAAA");
            assert!(!p.is_set());
        }
    }

    // Frames that produce no output also consume the prefix.
    for src in [skipEmpty, skipData, emptyFrame] {
        for chunk in 1..=src.len() {
            p.reference();
            assert_eq!(mdict_decompress_stream(&mut p.dctx, &mut out, src, chunk), 0);
            assert!(!p.is_set());
        }
    }
}

/// Interaction with `ZSTD_DCtx_reset` and with one-shot calls after a
/// stream is abandoned.
fn pfx_test_reset(mode: bool) {
    let mut p = Pfx::new(mode);
    let b = mdict_create_dict(0, b'B');
    let rawB = [b'B'; 16];
    let mut out = [0u8; 32];

    // A session reset keeps a prefix that streaming has not touched yet.
    p.reference();
    session_reset(&mut p.dctx);
    assert!(p.is_set());

    // Once streaming has started, even with an incomplete header,
    // abandoning the frame discards the prefix.
    for how in 0..5 {
        for size in [1, p.frame.len() - 1] {
            p.reference();
            let frame = p.frame.clone();
            pfx_start_stream(&mut p.dctx, &frame, size);
            match how {
                0 => session_reset(&mut p.dctx),
                1 => assert_eq!(
                    ZSTD_DCtx_reset(&mut p.dctx, ZSTD_DResetDirective::ZSTD_reset_session_and_parameters),
                    0
                ),
                2 => {} // is_set() is itself a one-shot call
                3 => {
                    let r = ZSTD_decompress_usingDict(&mut p.dctx, &mut out, &frame, &rawB);
                    mdict_check_output(r, &out, "BBBBBBBB");
                }
                _ => {
                    let r = ZSTD_decompress_usingDDict(&mut p.dctx, &mut out, &frame, &b);
                    mdict_check_output(r, &out, "BBBBBBBB");
                }
            }
            assert!(!p.is_set(), "how {how} size {size}");
        }
    }

    // Resetting the parameters discards the prefix when no frame is active ...
    p.reference();
    assert_eq!(ZSTD_DCtx_reset(&mut p.dctx, ZSTD_DResetDirective::ZSTD_reset_parameters), 0);
    assert!(!p.is_set());

    // ... and is rejected, with no effect, while a frame is being decompressed.
    p.reference();
    let frame = p.frame.clone();
    pfx_start_stream(&mut p.dctx, &frame, 1);
    mdict_check_error(
        ZSTD_DCtx_reset(&mut p.dctx, ZSTD_DResetDirective::ZSTD_reset_parameters),
        ErrorCode::StageWrong,
    );
    let r = mdict_decompress_stream(&mut p.dctx, &mut out, &frame[1..], frame.len());
    mdict_check_output(r, &out, "AAAAAAAA");
}

/// Referencing any prefix or dictionary (including an empty one) replaces
/// the prefix. Upstream's `ZSTD_DCtx_refDDict(dctx, NULL)` case has no
/// public counterpart (the reference is a `&ZSTD_DDict`).
fn pfx_test_replacement(mode: bool) {
    let mut p = Pfx::new(mode);
    let b = mdict_create_dict(0, b'B');
    let rawB = [b'B'; 16];
    let mut out = [0u8; 32];

    // Replaced by something else: only the new dictionary is used.
    for i in 0..3 {
        p.reference();
        let r = match i {
            0 => ZSTD_DCtx_refPrefix(&mut p.dctx, &rawB),
            1 => ZSTD_DCtx_loadDictionary(&mut p.dctx, &rawB),
            _ => ZSTD_DCtx_refDDict(&mut p.dctx, &b),
        };
        assert_eq!(r, 0);
        let r = ZSTD_decompressDCtx(&mut p.dctx, &mut out, &p.frame);
        mdict_check_output(r, &out, "BBBBBBBB");
    }

    // Replaced by nothing.
    for i in 0..3 {
        p.reference();
        let r = match i {
            0 => ZSTD_DCtx_refPrefix(&mut p.dctx, &[]),
            1 => ZSTD_DCtx_loadDictionary(&mut p.dctx, &[]),
            _ => ZSTD_initDStream(&mut p.dctx),
        };
        assert!(!ZSTD_isError(r));
        assert!(!p.is_set(), "case {i}");
    }
}

/// One-shot functions reset the streaming session first: they work on a
/// DCtx left in any dirty streaming state, and leave it clean for streaming.
fn reset_test_dirty_stream(api: u32) {
    let ddict = mdict_create_dict(1111, b'A');
    let mut dctx = if api == 3 { mdict_create_context(Some(&ddict), None) } else { ZSTD_createDCtx() };
    if api != 3 {
        assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &ddict), 0);
    }
    let dict = mdict_make_dict(1111, b'A');
    let frame = mdict_make_frame(1111, 0);
    let mut bad = frame.clone();
    let n = bad.len();
    bad[n - 10] = 0x3f; // block header (last 10 bytes): reserved block type
    let mut out = [0u8; 32];

    for dirty in 0..3 {
        // 0: incomplete frame header, 1: inside the block, 2: streaming error
        let src: &[u8] = if dirty == 2 { &bad } else { &frame };
        let size = match dirty {
            0 => 3,
            1 => frame.len() - 1,
            _ => frame.len(),
        };
        let (mut op, mut ip) = (0, 0);
        let r = ZSTD_decompressStream(&mut dctx, &mut out, &mut op, &src[..size], &mut ip);
        assert_eq!(ZSTD_isError(r), dirty == 2, "api {api} dirty {dirty}");

        let r = match api {
            1 => ZSTD_decompress_usingDict(&mut dctx, &mut out, &frame, &dict),
            2 => ZSTD_decompress_usingDDict(&mut dctx, &mut out, &frame, &ddict),
            _ => ZSTD_decompressDCtx(&mut dctx, &mut out, &frame),
        };
        mdict_check_output(r, &out, "AAAAAAAA");

        let r = mdict_decompress_stream(&mut dctx, &mut out, &frame, frame.len());
        mdict_check_output(r, &out, "AAAAAAAA");
    }
}

#[test]
fn S82_prefix_lifetime_one_shot_calls() {
    for mode in [false, true] {
        pfx_test_one_shot(mode);
    }
}

#[test]
fn S82_prefix_lifetime_streaming() {
    for mode in [false, true] {
        pfx_test_streaming(mode);
    }
}

#[test]
fn S82_prefix_lifetime_reset_and_abandoned_streams() {
    for mode in [false, true] {
        pfx_test_reset(mode);
    }
}

#[test]
fn S82_prefix_lifetime_replacement() {
    for mode in [false, true] {
        pfx_test_replacement(mode);
    }
}

#[test]
fn S82_one_shot_decompression_resets_the_streaming_session() {
    for api in 0..4 {
        reset_test_dirty_stream(api);
    }
}

/// `ZSTD_resetDStream` is a session reset (upstream routes it through
/// `ZSTD_DCtx_reset`), so it also drops a prefix abandoned by a started
/// stream; the port's version skipped that step before S82.
#[test]
fn S82_resetDStream_drops_an_abandoned_prefix() {
    let mut p = Pfx::new(false);
    p.reference();
    let frame = p.frame.clone();
    pfx_start_stream(&mut p.dctx, &frame, 1);
    assert!(!ZSTD_isError(ZSTD_resetDStream(&mut p.dctx)));
    let mut out = [0u8; 32];
    // The prefix is gone, so streaming the frame now fails.
    let r = mdict_decompress_stream(&mut p.dctx, &mut out, &frame, frame.len());
    assert!(ZSTD_isError(r));
}

/// S86 (upstream `35f14d320`, fuzzer.c `test_optimalParserDictEntropy`):
/// the optimal parser seeds its statistics from a dictionary with a skewed
/// Huffman table and FSE tables at the maximum table log with an absent
/// symbol (offsets: symbols 0..=MaxOff; ML and LL: symbols 0..=2 only).
/// Upstream builds the dictionary with its entropy writers, which are
/// crate-internal here, so the header bytes were generated by the same code
/// against upstream C (`w9_check.c` at S90, `p21_check.c` on v1.6.0-sec).
/// The Huffman table was 12-bit; since S154 the compressor cannot build one
/// and does not reuse one, so upstream uses the deepest valid (11-bit,
/// `LitHufLog`) table. Both dictionaries are checked. Upstream checks the
/// round trip; the frames are also compared with upstream's (size, XXH64),
/// with a second source that does not match the dictionary content.
#[test]
fn S86_optimal_parser_dictionary_entropy() {
    const HEADER12: &str = "37a430ec010000001d10c00a92a4d00133300333300333300333300333307d22fadf36b2\
        650a331e10428888888888888888489224e9e47f0ce47f0c010000000200000003000000";
    const HEADER11: &str = "37a430ec010000001710d049920c07ffffffffffffffffffff27f8d636b2650a331e1042\
        8888888888888888489224e9e47f0ce47f0c010000000200000003000000";
    for (header, headerSize) in [(HEADER12, 72), (HEADER11, 66)] {
        s86_check_dictionary(header, headerSize);
    }
}

fn s86_check_dictionary(header: &str, headerSize: usize) {
    let mut dict: Vec<u8> =
        (0..header.len() / 2).map(|i| u8::from_str_radix(&header[2 * i..2 * i + 2], 16).unwrap()).collect();
    assert_eq!(dict.len(), headerSize);
    dict.extend(0..=255u8);

    let src: Vec<u8> = (0..1024u32).map(|i| (i % 251) as u8).collect();
    let mut src2 = vec![0u8; 4096];
    let mut x: u32 = 12345;
    for i in 0..src2.len() {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        src2[i] = if i >= 64 && (x >> 16) & 7 == 0 {
            src2[i - 1 - ((x >> 20) & 31) as usize]
        } else {
            b'a' + ((x >> 16) % 20) as u8
        };
    }
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut dctx = ZSTD_createDCtx();
    let cases = [(&src, (23usize, 0xc656fbe63a24cea8u64), false), (&src2, (2273, 0xb9df5383d93cf380), true)];
    for (src, expected, reset) in cases {
        let mut compressed = vec![0u8; ZSTD_compressBound(src.len())];
        let mut decoded = vec![0u8; src.len()];
        for strategy in [ZSTD_btopt, ZSTD_btultra, ZSTD_btultra2] {
            if reset {
                let r = ZSTD_CCtx_reset(&mut cctx, ZSTD_ResetDirective::ZSTD_reset_session_and_parameters);
                assert_eq!(r, 0);
            }
            let r = ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_strategy, strategy as i32);
            assert!(!ZSTD_isError(r));
            assert_eq!(ZSTD_CCtx_loadDictionary(&mut cctx, &dict), 0);
            let cSize = ZSTD_compress2(&mut cctx, &mut compressed, src);
            assert!(!ZSTD_isError(cSize), "{}", ZSTD_getErrorName(cSize));
            assert_eq!((cSize, XXH64(&compressed[..cSize], 0)), expected, "strategy {strategy}");
            let dSize = ZSTD_decompress_usingDict(&mut dctx, &mut decoded, &compressed[..cSize], &dict);
            assert_eq!(dSize, src.len(), "{}", ZSTD_getErrorName(dSize));
            assert!(decoded == *src);
        }
    }
}

/// S86, a case the upstream test does not distinguish: ML/LL tables at log
/// 6 that list symbols 0..=2 only, as trained dictionaries usually do
/// (`FSE_writeNCount` stops at the last nonzero count). The omitted symbols
/// now cost tableLog+1 bits where the port read 0 (frequency 8, not 1), so
/// the first block's prices change. Frames compared with upstream at S90
/// (`w9_check.c`); this fails on the pre-S86 port.
#[test]
fn S86_omitted_ml_ll_symbols_are_priced() {
    const HEADER: &str = "37a430ec030000001710d049920c07ffffffffffffffffffff27f8d636b2650a310684\
        1022222222222222229224493ae18f01e18f01010000000200000003000000";
    let mut dict: Vec<u8> =
        (0..HEADER.len() / 2).map(|i| u8::from_str_radix(&HEADER[2 * i..2 * i + 2], 16).unwrap()).collect();
    dict.extend((0..=255u8).rev());
    assert_eq!(dict.len(), 322);
    let mut src = vec![0u8; 4096];
    let mut x: u32 = 777;
    for i in 0..src.len() {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        src[i] = if i >= 64 && (x >> 16) & 3 != 0 {
            src[i - 1 - ((x >> 20) & 63) as usize]
        } else {
            b'a' + ((x >> 16) % 26) as u8
        };
    }
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut dctx = ZSTD_createDCtx();
    let mut compressed = vec![0u8; ZSTD_compressBound(src.len())];
    let mut decoded = vec![0u8; src.len()];
    for (strategy, expected) in [
        (ZSTD_btopt, (2172usize, 0x01246b0578ad62fau64)),
        (ZSTD_btultra, (2168, 0x77815234c810e5f1)),
        (ZSTD_btultra2, (2168, 0x77815234c810e5f1)),
    ] {
        for level in [16, 19, 22] {
            let reset = ZSTD_ResetDirective::ZSTD_reset_session_and_parameters;
            assert_eq!(ZSTD_CCtx_reset(&mut cctx, reset), 0);
            for (p, v) in [
                (ZSTD_cParameter::ZSTD_c_compressionLevel, level),
                (ZSTD_cParameter::ZSTD_c_strategy, strategy as i32),
            ] {
                assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, p, v)));
            }
            assert_eq!(ZSTD_CCtx_loadDictionary(&mut cctx, &dict), 0);
            let cSize = ZSTD_compress2(&mut cctx, &mut compressed, &src);
            assert!(!ZSTD_isError(cSize), "{}", ZSTD_getErrorName(cSize));
            assert_eq!((cSize, XXH64(&compressed[..cSize], 0)), expected, "strategy {strategy} level {level}");
            let dSize = ZSTD_decompress_usingDict(&mut dctx, &mut decoded, &compressed[..cSize], &dict);
            assert_eq!(dSize, src.len(), "{}", ZSTD_getErrorName(dSize));
            assert!(decoded == src);
        }
    }
}

/// S87 (upstream `47dc19bfd`, zstreamtest.c "Sequence length overflow"): a
/// sequence whose lengths sum past `u32` (offset 1, ll 0x80000000,
/// ml 0x80000008) over a 16-byte source. With block delimiters the explicit
/// block is too large (`externalSequences_invalid`); without, the block is
/// split and emitted as literals (the port rejected it before). Frames
/// compared with upstream at S90.
#[test]
fn S87_sequence_length_overflow() {
    let sequences = [
        ZSTD_Sequence { offset: 1, litLength: 0x8000_0000, matchLength: 0x8000_0008, rep: 0 },
        ZSTD_Sequence { offset: 0, litLength: 0, matchLength: 0, rep: 0 },
    ];
    let src: Vec<u8> = (0..16u32).map(|i| (i * 37 + 1) as u8).collect();
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut compressed = vec![0u8; ZSTD_compressBound(src.len()) + 64];
    let mut decoded = [0u8; 16];
    for validate in 0..=1 {
        for delimiters in 0..=1 {
            let reset = ZSTD_ResetDirective::ZSTD_reset_session_and_parameters;
            assert_eq!(ZSTD_CCtx_reset(&mut cctx, reset), 0);
            assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_validateSequences, validate)));
            assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_blockDelimiters, delimiters)));
            let n = if delimiters != 0 { 2 } else { 1 };
            let cSize = ZSTD_compressSequences(&mut cctx, &mut compressed, &sequences[..n], &src);
            if delimiters != 0 {
                mdict_check_error(cSize, ErrorCode::ExternalSequencesInvalid);
            } else {
                assert!(!ZSTD_isError(cSize), "{}", ZSTD_getErrorName(cSize));
                assert_eq!((cSize, XXH64(&compressed[..cSize], 0)), (25, 0xc988f3a1f2d48935));
                assert_eq!(ZSTD_decompress(&mut decoded, &compressed[..cSize]), src.len());
                assert!(decoded[..] == src[..]);
            }
        }
    }
}

// ---------------------------------------------------------------------
// S88 (upstream `56b0b168b`, fuzzer.c `test_decompressDDictHeader`): a
// formatted DDict's header (magic, entropy tables, repeat offsets) is not
// match history. Layout of `mdict_make_dict`: 28-byte header, then 16
// bytes of content.
// ---------------------------------------------------------------------

const DH_HEADER: usize = 28;
const DH_CONTENT: usize = 16;
const DH_DICT: usize = DH_HEADER + DH_CONTENT;

fn highbit32(v: u32) -> u32 {
    31 - v.leading_zeros()
}

/// A frame whose only sequence is a four-byte match at `offset`.
fn ddict_header_make_frame(dictID: u32, offset: u32) -> Vec<u8> {
    let ofCode = highbit32(offset + 3); // ZSTD_REP_NUM
    let mut f = ZSTD_MAGICNUMBER.to_le_bytes().to_vec();
    f.extend_from_slice(&[0x83, 0x38]); // 4-byte dictID and size, 128 KiB window
    f.extend_from_slice(&dictID.to_le_bytes());
    f.extend_from_slice(&4u32.to_le_bytes());
    let block = [
        0, // no literals
        1,
        0x54, // one sequence, three RLE tables
        0,
        ofCode as u8,
        1, // LL=0, ML=4
        ((1u32 << ofCode) | (offset + 3 - (1u32 << ofCode))) as u8,
    ];
    let header = ((block.len() as u32) << 3) | (2 << 1) | 1; // last compressed block
    f.extend_from_slice(&header.to_le_bytes()[..3]);
    f.extend_from_slice(&block);
    f
}

/// Matches into the header must be rejected; all others must decode.
#[track_caller]
fn ddict_header_check(r: usize, out: &[u8], dict: &[u8], offset: usize, raw: bool) {
    if !raw && offset > DH_CONTENT {
        mdict_check_error(r, ErrorCode::CorruptionDetected);
    } else {
        assert_eq!(r, 4, "{}", ZSTD_getErrorName(r));
        assert_eq!(&out[..4], &dict[DH_DICT - offset..DH_DICT - offset + 4]);
    }
}

fn ddict_header_test_offset(dctx: &mut ZSTD_DCtx, ddict: &ZSTD_DDict, dict: &[u8], offset: u32, raw: bool) {
    let ty = if raw {
        ZSTD_dictContentType_e::ZSTD_dct_rawContent
    } else {
        ZSTD_dictContentType_e::ZSTD_dct_fullDict
    };
    let frame = ddict_header_make_frame(ZSTD_getDictID_fromDDict(ddict), offset);
    let mut out = [0u8; 4];
    // Every way of installing a dictionary reaches the same decoder state.
    for mode in 0..(if raw { 5 } else { 6 }) {
        assert_eq!(ZSTD_DCtx_reset(dctx, ZSTD_DResetDirective::ZSTD_reset_session_and_parameters), 0);
        let r = match mode {
            0 => ZSTD_decompress_usingDDict(dctx, &mut out, &frame, ddict),
            1 | 2 => {
                assert_eq!(ZSTD_DCtx_refDDict(dctx, ddict), 0);
                mdict_decompress_stream(dctx, &mut out, &frame, if mode == 1 { 1 } else { frame.len() })
            }
            3 => {
                let r = ZSTD_DCtx_loadDictionary_advanced(dctx, dict, ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy, ty);
                assert_eq!(r, 0);
                ZSTD_decompressDCtx(dctx, &mut out, &frame)
            }
            4 => {
                assert_eq!(ZSTD_DCtx_refPrefix_advanced(dctx, dict, ty), 0);
                ZSTD_decompressDCtx(dctx, &mut out, &frame)
            }
            // Control: the non-DDict API, which already rejected these.
            _ => ZSTD_decompress_usingDict(dctx, &mut out, &frame, dict),
        };
        ddict_header_check(r, &out, dict, offset as usize, raw);
    }
}

#[test]
fn S88_ddict_header_is_not_match_history() {
    // The last valid offset, the first header byte, and the dictionary magic.
    let offsets = [DH_CONTENT as u32, DH_CONTENT as u32 + 1, DH_DICT as u32];
    let mut dict = mdict_make_dict(1, 0);
    for i in 0..DH_CONTENT {
        dict[DH_HEADER + i] = 0x80 + i as u8;
    }
    let ddicts = [
        ZSTD_createDDict(&dict).unwrap(),
        ZSTD_createDDict_advanced(
            &dict,
            ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
            ZSTD_dictContentType_e::ZSTD_dct_rawContent,
        )
        .unwrap(),
    ];
    let mut dctx = ZSTD_createDCtx();
    for (raw, ddict) in [false, true].into_iter().zip(ddicts.iter()) {
        // The DDict keeps the complete dictionary, header included.
        assert_eq!(ZSTD_DDict_dictSize(ddict), dict.len());
        assert_eq!(ZSTD_DDict_dictContent(ddict), &dict[..]);
        for &offset in &offsets {
            ddict_header_test_offset(&mut dctx, ddict, &dict, offset, raw);
        }
    }
}

/// S94 (upstream `c6415ed16`): both sequence APIs forward the frame header's
/// `dstSize_tooSmall` (upstream added the missing `FORWARD_IF_ERROR`; before,
/// it advanced `op` by the error code). The header needs
/// `ZSTD_FRAMEHEADERSIZE_MAX` (18) bytes of room.
#[test]
fn S94_sequence_apis_forward_the_frame_header_error() {
    let src = RDG_genBuffer(1000, 0.5, 0.5, 94);
    let seqs = [ZSTD_Sequence { offset: 0, litLength: 1000, matchLength: 0, rep: 0 }];
    for cap in [0usize, 4, 17] {
        let mut cctx = ZSTD_createCCtx().unwrap();
        assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_blockDelimiters, 1)));
        let mut dst = vec![0u8; cap];
        let r = ZSTD_compressSequences(&mut cctx, &mut dst, &seqs, &src);
        assert_eq!(ZSTD_getErrorCode(r), ErrorCode::DstSizeTooSmall, "compressSequences cap {cap}");
        let mut cctx = ZSTD_createCCtx().unwrap();
        assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_blockDelimiters, 1)));
        let r = ZSTD_compressSequencesAndLiterals(&mut cctx, &mut dst, &seqs, &src, src.len() + 8, src.len());
        assert_eq!(ZSTD_getErrorCode(r), ErrorCode::DstSizeTooSmall, "compressSequencesAndLiterals cap {cap}");
    }
}

/// S108 (upstream `2b9c78315`, fuzzer.c "MT input ring keeps source alive
/// behind an external prefix"): the first job's raw prefix is not in the
/// input ring, so the job's own source is what must stay protected. Only the
/// first job is compressible, so later jobs finish quickly and the ring wraps
/// while the first job runs. The port protected the source already (Rust-only
/// guard, now upstream's `ZSTDMT_getJobInputRange`). Sizes divided by 4
/// (jobSize 1 MB, 8 MB of input) to keep the debug-build run short.
#[cfg(feature = "mt")]
#[test]
fn S108_mt_input_ring_keeps_source_behind_external_prefix() {
    let prefixSize = 1 << 20;
    let jobSize = 1 << 20;
    let srcSize = 8 << 20;
    let mut prefix = RDG_genBuffer(prefixSize, 0.5, 0.5, 108);
    prefix[..4].fill(0); // not a dictionary: no ZSTD_MAGIC_NUMBER
    let mut src = vec![0u8; srcSize];
    src[..jobSize].copy_from_slice(&RDG_genBuffer(jobSize, 0.5, 0.5, 109));
    let mut cctx = ZSTD_createCCtx().unwrap();
    for (p, v) in [
        (ZSTD_cParameter::ZSTD_c_nbWorkers, 2),
        (ZSTD_cParameter::ZSTD_c_compressionLevel, 19),
        (ZSTD_cParameter::ZSTD_c_windowLog, 17),
        (ZSTD_cParameter::ZSTD_c_jobSize, jobSize as i32),
        (ZSTD_cParameter::ZSTD_c_checksumFlag, 1),
    ] {
        let r = ZSTD_CCtx_setParameter(&mut cctx, p, v);
        assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
    }
    assert_eq!(ZSTD_CCtx_refPrefix(&mut cctx, &prefix), 0);
    let mut dst = vec![0u8; ZSTD_compressBound(srcSize)];
    let cSize = ZSTD_compress2(&mut cctx, &mut dst, &src);
    assert!(!ZSTD_isError(cSize), "{}", ZSTD_getErrorName(cSize));
    let mut dctx = ZSTD_createDCtx();
    assert!(!ZSTD_isError(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_windowLogMax, 17)));
    assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, &prefix), 0);
    let mut out = vec![0u8; srcSize];
    let dSize = ZSTD_decompressDCtx(&mut dctx, &mut out, &dst[..cSize]);
    assert_eq!(dSize, srcSize, "{}", ZSTD_getErrorName(dSize));
    assert!(out == src);
}

// ---------------------------------------------------------------------
// S110 (upstream `0c9d29753`): once `windowSize` bytes of a frame have been
// decoded, the dictionary, the earlier output and the prefix share the
// window, so the dictionary is no longer reachable from streaming and
// bufferless decoding (one-shot decoding checks no window). Upstream added
// no test; the expectations come from upstream at v1.6.0 (`w10b_check.c`;
// the four dictionary cases decoded before S110).
// ---------------------------------------------------------------------

const S110_DICT_SIZE: usize = 2048;

fn s110_dict() -> Vec<u8> {
    let mut dict: Vec<u8> = (0..S110_DICT_SIZE).map(|c| (c * 151 + 89 + (c >> 7)) as u8).collect();
    dict[0] = 0; // not ZSTD_MAGIC_DICTIONARY
    dict
}

/// windowLog 10 (1 KiB window), no content size: `pre` bytes in raw blocks
/// of up to 512 bytes, then a last compressed block with one sequence,
/// LL=0 ML=4 at `offset`.
fn s110_make_frame(pre: usize, offset: u32) -> Vec<u8> {
    let offBase = offset + 3; // ZSTD_REP_NUM
    let ofCode = highbit32(offBase);
    let mut f = ZSTD_MAGICNUMBER.to_le_bytes().to_vec();
    f.extend_from_slice(&[0x00, 0x00]); // FHD, window descriptor
    for i in (0..pre).step_by(512) {
        let bs = (pre - i).min(512);
        f.extend_from_slice(&((bs as u32) << 3).to_le_bytes()[..3]); // raw, not last
        f.extend((i..i + bs).map(|j| (j * 13 + 7) as u8));
    }
    // raw literals of size 0, one sequence, RLE tables (LL 0, OF, ML 1)
    let mut block = vec![0, 1, 0x54, 0, ofCode as u8, 1];
    // bitstream: offBase (end mark + ofCode extra bits), little endian
    block.extend_from_slice(&offBase.to_le_bytes()[..ofCode as usize / 8 + 1]);
    let header = ((block.len() as u32) << 3) | (2 << 1) | 1; // last compressed block
    f.extend_from_slice(&header.to_le_bytes()[..3]);
    f.extend_from_slice(&block);
    f
}

#[test]
fn S110_dictionary_leaves_the_window_after_window_size_bytes() {
    // (pre, offset, frame XXH64, one-shot result, streaming/bufferless result);
    // results are (size, XXH64 of the output) or None for corruption_detected.
    type R = Option<(usize, u64)>;
    let cases: [(usize, u32, u64, R, R); 9] = [
        // first block: the whole dictionary is reachable
        (0, 2048, 0xa522d69412dbe9f2, Some((4, 0xa7964d59b6a97762)), Some((4, 0xa7964d59b6a97762))),
        // 512 bytes decoded: still the whole dictionary
        (512, 2560, 0xdfcd37cb197dff44, Some((516, 0xbdab17c75d3960d6)), Some((516, 0xbdab17c75d3960d6))),
        // window decoded: last byte of the prefix
        (1024, 1024, 0xd7d94c5c2852b07d, Some((1028, 0x78f6f8f145219848)), Some((1028, 0x78f6f8f145219848))),
        // last and first byte of the dictionary
        (1024, 1025, 0x28c8083a563141b2, Some((1028, 0xc9e3e597bfc7071e)), None),
        (1024, 3072, 0x51431ef3fafa373b, Some((1028, 0x0265d7c325761e76)), None),
        // before the dictionary
        (1024, 3073, 0x64e2021682552af7, None, None),
        // beyond the window: in the window, then the dictionary
        (1536, 1024, 0xe9c6e2adb0c242da, Some((1540, 0x0e75c0c50eacc0a3)), Some((1540, 0x0e75c0c50eacc0a3))),
        (1536, 1537, 0xe51357854f5104f2, Some((1540, 0xd49cd183b8677e4d)), None),
        (1536, 3584, 0xed5d652b12eafc30, Some((1540, 0xc987f712593ae4d0)), None),
    ];
    let dict = s110_dict();
    let mut dctx = ZSTD_createDCtx();
    let mut out = vec![0u8; 4096];
    for (pre, offset, frameHash, oneShot, windowed) in cases {
        let frame = s110_make_frame(pre, offset);
        assert_eq!(XXH64(&frame, 0), frameHash, "frame pre {pre} offset {offset}");
        for mode in 0..5 {
            assert_eq!(ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_session_and_parameters), 0);
            out.fill(0);
            let r = match mode {
                0 => ZSTD_decompress_usingDict(&mut dctx, &mut out, &frame, &dict),
                1 => {
                    assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, &dict), 0);
                    mdict_decompress_stream(&mut dctx, &mut out, &frame, frame.len())
                }
                2 => {
                    assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, &dict), 0);
                    mdict_decompress_stream(&mut dctx, &mut out, &frame, frame.len())
                }
                3 => {
                    let r = ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_stableOutBuffer, 1);
                    assert_eq!(r, 0);
                    assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, &dict), 0);
                    mdict_decompress_stream(&mut dctx, &mut out, &frame, frame.len())
                }
                _ => {
                    assert_eq!(ZSTD_decompressBegin_usingDict(&mut dctx, &dict), 0);
                    mdict_decompress_continue(&mut dctx, &mut out, &frame)
                }
            };
            let expected = if mode == 0 { oneShot } else { windowed };
            match expected {
                Some((size, hash)) => {
                    assert_eq!(r, size, "pre {pre} offset {offset} mode {mode}: {}", ZSTD_getErrorName(r));
                    assert_eq!(XXH64(&out[..size], 0), hash, "pre {pre} offset {offset} mode {mode}");
                }
                None => {
                    assert!(ZSTD_isError(r), "pre {pre} offset {offset} mode {mode}: decoded {r}");
                    assert_eq!(
                        ZSTD_getErrorCode(r),
                        ErrorCode::CorruptionDetected,
                        "pre {pre} offset {offset} mode {mode}"
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------
// Phase 2, group P2-1: decoder and entropy security fixes after v1.6.0.
// Expected values are upstream's (fuzzer.c) or were checked with C
// programs against v1.6.0-sec (`p21_check.c`, `p21_golden.c`). The tests
// of crate-internal functions (HUF_*, FSE_readNCount, BIT_initDStream) are
// unit tests next to them (`upstream_sync_p21_tests` modules).
// ---------------------------------------------------------------------

/// S154 (upstream `9c4a5eab7`, fuzzer.c `test_huffmanCodeLength`): RFC 8878
/// section 4.2.1 limits Huffman codes to 11 bits. Frames with a 12-bit tree
/// description are corrupted; dictionaries may still have one (the zstd v0.7
/// trainer made them), and frames may reuse it, but the compressor no longer
/// does. Upstream's DTable-reader part is in `huf_decompress.rs`.
#[test]
fn S154_huffman_codes_are_at_most_11_bits_in_frames() {
    // 4-bit weights 11, 10, ..., 1 and 12, 11, ..., 1, then an implicit last
    // weight of 1: codes of 1 to 11 bits, and of 1 to 12 bits.
    const TREES: [[u8; 7]; 2] =
        [[0x8a, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10], [0x8b, 0xcb, 0xa9, 0x87, 0x65, 0x43, 0x21]];
    // A last compressed block with 4 literals in one stream (the tree, then
    // the bits 1111: symbol 0, a 1-bit code, 4 times) and no sequences.
    const FRAME_HEADER: [u8; 12] = [0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x00, 0x65, 0x00, 0x00, 0x42, 0x00, 0x02];
    const FRAME_FOOTER: [u8; 2] = [0x1f, 0x00];
    // Two blocks of 4 literals each that reuse the dictionary's tree.
    const REUSE_FRAME: [u8; 22] = [
        0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x00, 0x2C, 0x00, 0x00, 0x43, 0x40, 0x00, 0x1f, 0x00, 0x2D, 0x00, 0x00, 0x43,
        0x40, 0x00, 0x1f, 0x00,
    ];
    const DICT_HEADER: [u8; 8] = [0x37, 0xA4, 0x30, 0xEC, 0x00, 0x00, 0x00, 0x00];
    let mut dictFooter = vec![0x10, 0x3f, 0x10, 0x3f, 0x10, 0x3f, 1, 0, 0, 0, 4, 0, 0, 0, 8, 0, 0, 0];
    dictFooter.extend_from_slice(&[b'A'; 16]);
    let mut dctx = ZSTD_createDCtx();
    for (tree, treeBytes) in TREES.iter().enumerate() {
        let valid = tree == 0;
        let frame = [&FRAME_HEADER[..], treeBytes, &FRAME_FOOTER].concat();
        let mut dst = [0u8; 8];
        let dSize = ZSTD_decompress(&mut dst, &frame);
        if valid {
            assert_eq!(dSize, 4, "{}", ZSTD_getErrorName(dSize));
            assert_eq!(&dst[..4], &[0; 4]);
        } else {
            mdict_check_error(dSize, ErrorCode::CorruptionDetected);
        }

        let dict = [&DICT_HEADER[..], treeBytes, &dictFooter].concat();
        assert!(ZSTD_createDDict(&dict).is_some());
        let cdict = ZSTD_createCDict(&dict, 1).unwrap();
        let r = ZSTD_decompress_usingDict(&mut dctx, &mut dst, &REUSE_FRAME, &dict);
        assert_eq!(r, 8, "{}", ZSTD_getErrorName(r));
        assert_eq!(dst, [0; 8]);

        // Compression with the dictionary over 3 blocks of its 13 symbols.
        // Upstream checks that the frame decodes without the dictionary for
        // the 12-bit tree; both frames are compared with v1.6.0-sec (v1.6.0
        // reused the 12-bit tree: 2652 bytes, not decodable).
        let mut src = [0u8; 3000];
        let mut seed = 1u32;
        for b in src.iter_mut() {
            seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
            *b = ((seed >> 16) % 13) as u8;
        }
        let mut cctx = ZSTD_createCCtx().unwrap();
        assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_maxBlockSize, 1024)));
        assert_eq!(ZSTD_CCtx_refCDict(&mut cctx, &cdict), 0);
        let mut compressed = vec![0u8; ZSTD_compressBound(src.len())];
        let cSize = ZSTD_compress2(&mut cctx, &mut compressed, &src);
        assert_eq!((cSize, XXH64(&compressed[..cSize], 0)), (1477, 0x6ecc76e7cc23f6c2), "tree {tree}");
        let mut decoded = [0u8; 3000];
        assert_eq!(ZSTD_decompress(&mut decoded, &compressed[..cSize]), src.len());
        assert!(decoded == src);
    }
}

/// S154: a dictionary whose 12-bit Huffman table lists every literal was
/// `HUF_repeat_valid`, so v1.6.0 reused it for frames; v1.6.0-sec builds a
/// new table instead (C: v1.6.0 gives 1914 and 1590 bytes at levels 10 and
/// 19). The 12-bit dictionary is S86's (`test_optimalParserDictEntropy`
/// before S154); the literals follow its table's skew, without matches.
#[test]
fn S154_compressor_does_not_reuse_a_12_bit_dictionary_table() {
    const HEADER: &str = "37a430ec010000001d10c00a92a4d00133300333300333300333300333307d22fadf36b2\
        650a331e10428888888888888888489224e9e47f0ce47f0c010000000200000003000000";
    let mut dict: Vec<u8> =
        (0..HEADER.len() / 2).map(|i| u8::from_str_radix(&HEADER[2 * i..2 * i + 2], 16).unwrap()).collect();
    dict.extend(0..=255u8);
    let mut src = vec![0u8; 8192];
    let mut x: u32 = 99;
    for b in src.iter_mut() {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        let r = (x >> 8) & 0xFFFF;
        let mut s = 0;
        while s < 15 && r & (1 << s) != 0 {
            s += 1;
        }
        *b = if s == 15 { 16 + ((x >> 24) % 240) as u8 } else { s as u8 };
    }
    let mut compressed = vec![0u8; ZSTD_compressBound(src.len())];
    let mut decoded = vec![0u8; src.len()];
    let mut dctx = ZSTD_createDCtx();
    for (level, expected) in
        [(1, (1759usize, 0x62b5e7ac352ce020u64)), (10, (1921, 0xcbfefd2efaf6d25f)), (19, (1375, 0xc3bf91634d7c5256))]
    {
        let mut cctx = ZSTD_createCCtx().unwrap();
        assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, level)));
        assert_eq!(ZSTD_CCtx_loadDictionary(&mut cctx, &dict), 0);
        let cSize = ZSTD_compress2(&mut cctx, &mut compressed, &src);
        assert_eq!((cSize, XXH64(&compressed[..cSize], 0)), expected, "level {level}");
        let dSize = ZSTD_decompress_usingDict(&mut dctx, &mut decoded, &compressed[..cSize], &dict);
        assert_eq!(dSize, src.len(), "{}", ZSTD_getErrorName(dSize));
        assert!(decoded == src);
    }
}

/// S157 (upstream `d1296a2bb`, fuzzer.c `test_fseTableWithOneSymbol`): an
/// FSE table description needs two or more symbols with nonzero
/// probability, in a frame and in a dictionary. The `FSE_readNCount` part
/// is in `entropy_common.rs`.
#[test]
fn S157_fse_table_descriptions_need_two_symbols() {
    // Window 1 KB; a raw block "abcd"; a last compressed block of 8 bytes: no
    // literals, one sequence, Literals_Length FSE_Compressed (Accuracy_Log 5:
    // 16 and 16), Offset and Match_Length RLE; it copies 3 bytes from offset 1.
    let mut frame = [
        0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x00, 0x20, 0x00, 0x00, b'a', b'b', b'c', b'd', 0x45, 0x00, 0x00, 0x00, 0x01,
        0x94, 0x10, 0x3f, 0x02, 0x00, 0x80,
    ];
    const TABLE_OFFSET: usize = 19;
    const ONE_SYMBOL: [u8; 2] = [0xf0, 0x03]; // Accuracy_Log 5: 32
    let mut dst = [0u8; 32];
    let mut dctx = ZSTD_createDCtx();

    mdict_check_output(ZSTD_decompressDCtx(&mut dctx, &mut dst, &frame), &dst, "abcdddd");
    let r = mdict_decompress_stream(&mut dctx, &mut dst, &frame, 1);
    mdict_check_output(r, &dst, "abcdddd");
    frame[TABLE_OFFSET..TABLE_OFFSET + 2].copy_from_slice(&ONE_SYMBOL);
    mdict_check_error(ZSTD_decompressDCtx(&mut dctx, &mut dst, &frame), ErrorCode::CorruptionDetected);
    session_reset(&mut dctx);
    mdict_check_error(mdict_decompress_stream(&mut dctx, &mut dst, &frame, 1), ErrorCode::CorruptionDetected);

    // Dictionary tables, in the order: offsets, match lengths, literals lengths.
    for i in 0..3 {
        let mut dict = mdict_make_dict(1, b'A');
        dict[10 + 2 * i..12 + 2 * i].copy_from_slice(&ONE_SYMBOL);
        session_reset(&mut dctx);
        assert!(ZSTD_createDDict(&dict).is_none());
        mdict_check_error(ZSTD_DCtx_loadDictionary(&mut dctx, &dict), ErrorCode::DictionaryCorrupted);
        let r = ZSTD_decompress_usingDict(&mut dctx, &mut dst, &frame, &dict);
        mdict_check_error(r, ErrorCode::DictionaryCorrupted);
        // The compressor's dictionary loader reads the tables too.
        assert!(ZSTD_createCDict(&dict, 3).is_none());
    }
}

/// S193 (upstream `b8ec98084`): `ZSTD_loadDEntropy` compares the remaining
/// size with the 12 bytes of repcodes instead of forming `dictPtr + 12`.
/// No upstream test; the port used indices already. A dictionary that ends
/// inside its repcodes is corrupted; repcodes of 4 need 4 bytes of content.
#[test]
fn S193_dictionary_ending_inside_its_repcodes() {
    let dict = mdict_make_dict(1, b'A');
    for len in 16..28 {
        assert!(ZSTD_createDDict(&dict[..len]).is_none(), "len {len}");
    }
    assert!(ZSTD_createDDict(&dict[..31]).is_none());
    assert!(ZSTD_createDDict(&dict[..32]).is_some());
}

/// S196 / S198 (upstream `8c24c160a`, `da39a838e`): the golden error frames
/// they add to `tests/golden-decompression-errors`. v1.6.0 decoded them
/// (to 4, 4, 1 and 28 bytes); v1.6.0-sec rejects all four with
/// `corruption_detected`. They are not in `tests/upstream_golden.rs`,
/// whose cross-check runs the system `zstd`, which may predate the fixes.
#[test]
fn S196_S198_golden_decompression_errors() {
    const FRAMES: [(&str, &[u8]); 4] = [
        (
            "huf_weights_symbol12",
            &[
                0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x00, 0x6d, 0x00, 0x00, 0x42, 0x40, 0x02, 0x06, 0x10, 0xf0, 0xfb, 0x01,
                0x42, 0x04, 0x00, 0x10, 0x00,
            ],
        ),
        (
            "huf_weights_symbol20",
            &[
                0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x00, 0x6d, 0x00, 0x00, 0x42, 0x40, 0x02, 0x06, 0x10, 0xf0, 0xfb, 0x5f,
                0x42, 0x04, 0x00, 0x10, 0x00,
            ],
        ),
        (
            "truncated_fse_huffman_weights",
            &[
                0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x00, 0x7d, 0x00, 0x00, 0x12, 0xc0, 0x02, 0x09, 0x11, 0x30, 0x04, 0x38,
                0x01, 0x27, 0xf0, 0x02, 0xd6, 0x03, 0x00,
            ],
        ),
        (
            "truncated_fse_sequence_table",
            &[
                0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x00, 0x20, 0x00, 0x00, 0x61, 0x62, 0x63, 0x64, 0x75, 0x00, 0x00, 0x00,
                0x01, 0x94, 0x80, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x00, 0x15, 0x2a,
            ],
        ),
    ];
    let mut dctx = ZSTD_createDCtx();
    for (name, frame) in FRAMES {
        let mut dst = [0u8; 4096];
        assert_eq!(ZSTD_getFrameContentSize(frame), ZSTD_CONTENTSIZE_UNKNOWN, "{name}");
        let r = ZSTD_decompress(&mut dst, frame);
        assert!(ZSTD_isError(r), "{name}: decoded {r}");
        assert_eq!(ZSTD_getErrorCode(r), ErrorCode::CorruptionDetected, "{name}");
        session_reset(&mut dctx);
        let r = mdict_decompress_stream(&mut dctx, &mut dst, frame, 1);
        assert_eq!(ZSTD_getErrorCode(r), ErrorCode::CorruptionDetected, "{name} streaming");
    }
}

// ---------------------------------------------------------------------------
// Phase 2, group P2-2 (input validation and limits). Expected values are
// upstream's at v1.6.0-sec after the P2-2 picks (`p22_check.c`, which also
// gives the values before them, quoted where they differ).

/// A result as `p22_check.c` prints it: the size, or the error name.
fn p22_res(r: usize) -> String {
    if ZSTD_isError(r) {
        format!("err {}", ZSTD_getErrorName(r))
    } else {
        r.to_string()
    }
}

fn p22_res64(r: u64) -> String {
    match r {
        ZSTD_CONTENTSIZE_ERROR => "CONTENTSIZE_ERROR".into(),
        ZSTD_CONTENTSIZE_UNKNOWN => "CONTENTSIZE_UNKNOWN".into(),
        n => n.to_string(),
    }
}

/// Decompresses one frame with `ZSTD_decompressStream()`, giving `chunk`
/// more input bytes per call (fuzzer.c `FUZ_decompressStreamBytewise` for
/// `chunk == 1`). Returns the decompressed size, or an error, or
/// `usize::MAX` for an incomplete frame (upstream's test returns `(size_t)-1`).
fn p22_stream(dctx: &mut ZSTD_DCtx, dst: &mut [u8], src: &[u8], chunk: usize) -> usize {
    session_reset(dctx);
    let (mut op, mut size, mut ip, mut ret) = (0, 0, 0, 1);
    while size < src.len() {
        size = (size + chunk).min(src.len());
        ret = ZSTD_decompressStream(dctx, dst, &mut op, &src[..size], &mut ip);
        if ZSTD_isError(ret) {
            return ret;
        }
    }
    if ret == 0 {
        op
    } else {
        usize::MAX
    }
}

/// S130 (upstream `d395b7486`, fuzzer.c "skippable frames don't require a
/// dictionary"): `ZSTD_getDictID_fromFrame` is 0 for every skippable magic
/// variant. Before, it returned the variant.
#[test]
fn S130_skippable_frames_have_no_dictionary_id() {
    let mut buf = [0u8; 64];
    for magicVariant in 0..16u32 {
        let n = ZSTD_writeSkippableFrame(&mut buf, b"0123456789", magicVariant);
        assert_eq!(n, 18);
        assert_eq!(ZSTD_getDictID_fromFrame(&buf[..n]), 0, "variant {magicVariant}");
    }
}

/// S149 (upstream `539a64c42`, fuzzer.c "ZSTD_frameHeaderSize on skippable
/// frame"): `ZSTD_frameHeaderSize` returns `ZSTD_SKIPPABLEHEADERSIZE` for a
/// skippable frame, from `ZSTD_FRAMEHEADERSIZE_PREFIX` bytes on. Before, it
/// read byte 4 (the frame size) as a frame header descriptor: 6 for an
/// empty frame, 18 for one of 0xC3 bytes (and 8 for 10 bytes, by chance).
#[test]
fn S149_frameHeaderSize_of_a_skippable_frame() {
    let mut buf = [0u8; 512];
    let payload = [7u8; 0xC3];
    for (size, variant) in [(10usize, 3u32), (0, 0), (0xC3, 15)] {
        let n = ZSTD_writeSkippableFrame(&mut buf, &payload[..size], variant);
        assert_eq!(n, ZSTD_SKIPPABLEHEADERSIZE + size);
        assert_eq!(ZSTD_frameHeaderSize(&buf[..n]), ZSTD_SKIPPABLEHEADERSIZE, "size {size}");
        let prefix = ZSTD_FRAMEHEADERSIZE_PREFIX(ZSTD_format_e::ZSTD_f_zstd1);
        assert_eq!(ZSTD_frameHeaderSize(&buf[..prefix]), ZSTD_SKIPPABLEHEADERSIZE, "size {size}");
        assert_eq!(p22_res(ZSTD_frameHeaderSize(&buf[..4])), "err Src size is incorrect");
        assert_eq!(p22_res(ZSTD_frameHeaderSize(&buf[..0])), "err Src size is incorrect");
    }
    // Ordinary frames are unchanged.
    let mut frame = [0u8; 64];
    let n = ZSTD_compress(&mut frame, b"hello hello hello", 1);
    assert!(!ZSTD_isError(n));
    assert_eq!(ZSTD_frameHeaderSize(&frame[..n]), 6);
    assert_eq!(ZSTD_frameHeaderSize(&frame[..5]), 6);
    assert_eq!(p22_res(ZSTD_frameHeaderSize(&frame[..4])), "err Src size is incorrect");
}

/// S156 (upstream `b5645df97`, fuzzer.c `test_decompressBlockMaximumSize`):
/// one-shot decoding checks a block's compressed size against
/// Block_Maximum_Size, as streaming does. An RLE block of 1 byte in a frame
/// with Window_Size 0 (Frame_Content_Size 0) was accepted one-shot before
/// (and by streaming when the frame came whole, via the single-pass
/// shortcut), decoding 0 bytes.
#[test]
fn S156_block_compressed_size_is_limited_by_block_maximum_size() {
    // Magic number, then a header with only a Window_Descriptor: Window_Size = 1 KB
    const WINDOW_1KB: [u8; 6] = [0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x00];
    // A single segment header with Frame_Content_Size = 0: Window_Size = 0
    const WINDOW_0: [u8; 6] = [0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x00];
    let frames: [(&[u8; 6], [u8; 4], Option<usize>); 4] = [
        // RLE block that regenerates exactly Block_Maximum_Size
        (&WINDOW_1KB, [0x03, 0x20, 0x00, b'a'], Some(1024)),
        // RLE block that regenerates more than Block_Maximum_Size
        (&WINDOW_1KB, [0x0B, 0x20, 0x00, b'a'], None),
        // Block_Maximum_Size is 0, so a block with 1 byte of payload is too large
        (&WINDOW_0, [0x03, 0x00, 0x00, b'a'], None),
        // The same block, in a frame where it is allowed
        (&WINDOW_1KB, [0x03, 0x00, 0x00, b'a'], Some(0)),
    ];
    let mut dctx = ZSTD_createDCtx();
    let mut dst = [0u8; 2048];
    for (i, (header, block, want)) in frames.iter().enumerate() {
        let mut frame = header.to_vec();
        frame.extend_from_slice(block);
        let results = [
            ZSTD_decompressDCtx(&mut dctx, &mut dst, &frame),
            p22_stream(&mut dctx, &mut dst, &frame, 1),
            p22_stream(&mut dctx, &mut dst, &frame, frame.len()),
            ZSTD_decompress(&mut dst, &frame),
        ];
        for (j, r) in results.into_iter().enumerate() {
            match want {
                Some(n) => assert_eq!(r, *n, "frame {i} api {j}"),
                None => {
                    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::CorruptionDetected, "frame {i} api {j}")
                }
            }
        }
    }
    // A smaller ZSTD_d_maxBlockSize also limits the compressed size: a raw
    // block of 1025 bytes in a 2 KB window.
    let mut frame = vec![0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x08];
    let bh = (1025u32 << 3) | 1;
    frame.extend_from_slice(&bh.to_le_bytes()[..3]);
    frame.extend_from_slice(&[b'r'; 1025]);
    let mut dst = [0u8; 4096];
    assert_eq!(ZSTD_decompressDCtx(&mut dctx, &mut dst, &frame), 1025);
    assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_maxBlockSize, 1024), 0);
    let r = ZSTD_decompressDCtx(&mut dctx, &mut dst, &frame);
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::CorruptionDetected);
    let r = p22_stream(&mut dctx, &mut dst, &frame, frame.len());
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::CorruptionDetected);
}

/// S164 (upstream `38853a77c`, fuzzer.c "skippable frame with Frame_Size >=
/// 0xFFFFFFF8"): User_Data can be up to 0xFFFFFFFF bytes. On 64-bit such a
/// frame is valid, here truncated: `srcSize_wrong`, as for 0xFFFFFFF7.
/// Before, the one-shot APIs returned `frameParameter_unsupported`. On
/// 32-bit, the frame size doesn't fit in a size_t.
#[test]
fn S164_skippable_frame_sizes_up_to_0xFFFFFFFF() {
    let expected = if usize::BITS == 64 {
        ErrorCode::SrcSizeWrong
    } else {
        ErrorCode::FrameParameterUnsupported
    };
    let skippable8 = [0x50, 0x2a, 0x4d, 0x18, 0xf8, 0xff, 0xff, 0xff];
    assert_eq!(ZSTD_getErrorCode(ZSTD_findFrameCompressedSize(&skippable8)), expected);
    assert_eq!(ZSTD_getErrorCode(ZSTD_decompress(&mut [], &skippable8)), expected);
    let mut dst = [0u8; 64];
    let mut variant = 99;
    let r = ZSTD_readSkippableFrame(&mut dst, Some(&mut variant), &skippable8);
    assert_eq!(ZSTD_getErrorCode(r), expected);
    assert_eq!(ZSTD_findDecompressedSize(&skippable8), ZSTD_CONTENTSIZE_ERROR);
    assert_eq!(ZSTD_decompressBound(&skippable8), ZSTD_CONTENTSIZE_ERROR);
    assert_eq!(ZSTD_getFrameContentSize(&skippable8), 0);
    // Streaming skips the frame: it waits for more input.
    let mut dctx = ZSTD_createDCtx();
    assert_eq!(p22_stream(&mut dctx, &mut dst, &skippable8, 8), usize::MAX);
    for last in [0xf7u8, 0xff] {
        let mut frame = skippable8;
        frame[4] = last;
        assert_eq!(ZSTD_getErrorCode(ZSTD_findFrameCompressedSize(&frame)), expected, "{last:#x}");
    }
}

/// S167 (upstream `fc21513f4`, fuzzer.c `test_reservedFrameContentSize`,
/// the educational decoder's `reserved_content_size` frames and cli-tests
/// `decompression/reserved-content-size.sh`): an 8-byte Frame_Content_Size
/// of 2^64-1 (ZSTD_CONTENTSIZE_UNKNOWN) or 2^64-2 (ZSTD_CONTENTSIZE_ERROR)
/// is `corruption_detected`, and the compressor rejects a pledged size of
/// 2^64-2. Before, 2^64-1 read as "unknown" and the frames decoded (the
/// single-segment one only one-shot: streaming took 2^64-1 as its window).
#[test]
fn S167_reserved_frame_content_sizes() {
    let mut dctx = ZSTD_createDCtx();
    let mut dst = [0u8; 16];
    for which in 0..4 {
        // An 8-byte Frame_Content_Size of 2^64-1 or 2^64-2, then a last raw block of 3 bytes
        let mut frame = vec![
            0x28, 0xb5, 0x2f, 0xfd, 0xc0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x19, 0, 0,
            b'A', b'B', b'C',
        ];
        if which & 2 != 0 {
            frame[6] = 0xfe;
        }
        if which & 1 != 0 {
            frame.remove(5);
            frame[4] = 0xe0;
        }
        let corruption = "err Data corruption detected";
        let mut zfh = ZSTD_FrameHeader::default();
        assert_eq!(p22_res(ZSTD_decompress(&mut dst, &frame)), corruption, "{which}");
        assert_eq!(p22_res(ZSTD_getFrameHeader(&mut zfh, &frame)), corruption, "{which}");
        assert_eq!(p22_res64(ZSTD_getFrameContentSize(&frame)), "CONTENTSIZE_ERROR", "{which}");
        assert_eq!(p22_res64(ZSTD_findDecompressedSize(&frame)), "CONTENTSIZE_ERROR", "{which}");
        assert_eq!(p22_res64(ZSTD_decompressBound(&frame)), "CONTENTSIZE_ERROR", "{which}");
        assert_eq!(p22_res(ZSTD_findFrameCompressedSize(&frame)), corruption, "{which}");
        assert_eq!(ZSTD_getDictID_fromFrame(&frame), 0, "{which}");
        assert_eq!(p22_res(p22_stream(&mut dctx, &mut dst, &frame, frame.len())), corruption, "{which}");
        assert_eq!(p22_res(p22_stream(&mut dctx, &mut dst, &frame, 1)), corruption, "{which}");
    }
    // A valid size in the same 8-byte field is accepted
    let mut frame = [
        0x28, 0xb5, 0x2f, 0xfd, 0xc0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0x19, 0, 0, b'A', b'B', b'C',
    ];
    assert_eq!(ZSTD_decompress(&mut dst, &frame), 3);
    // 2^64-3 is a size (a wrong one for this frame)
    frame[6] = 0xfd;
    frame[7..14].fill(0xff);
    assert_eq!(ZSTD_getFrameContentSize(&frame), ZSTD_CONTENTSIZE_ERROR - 1);
    assert_eq!(ZSTD_getErrorCode(ZSTD_decompress(&mut dst, &frame)), ErrorCode::CorruptionDetected);

    // The compressor rejects a pledged size of 2^64-2, and accepts 2^64-1 (unknown) and 2^64-3
    let mut cctx = ZSTD_createCCtx().unwrap();
    let outOfBound = "err Parameter is out of bound";
    assert_eq!(p22_res(ZSTD_CCtx_setPledgedSrcSize(&mut cctx, ZSTD_CONTENTSIZE_ERROR)), outOfBound);
    assert_eq!(ZSTD_CCtx_setPledgedSrcSize(&mut cctx, ZSTD_CONTENTSIZE_UNKNOWN), 0);
    assert_eq!(ZSTD_CCtx_setPledgedSrcSize(&mut cctx, ZSTD_CONTENTSIZE_ERROR - 1), 0);
    assert_eq!(p22_res(ZSTD_initCStream_srcSize(&mut cctx, 3, ZSTD_CONTENTSIZE_ERROR)), outOfBound);
    // ZSTD_resetCCtx_internal rejects it too
    let params = ZSTD_getParams(3, 0, 0);
    assert_eq!(ZSTD_CCtx_reset(&mut cctx, ZSTD_ResetDirective::ZSTD_reset_session_and_parameters), 0);
    let r = ZSTD_compressBegin_advanced(&mut cctx, &[], params, ZSTD_CONTENTSIZE_ERROR);
    assert_eq!(p22_res(r), outOfBound);
    assert_eq!(ZSTD_compressBegin_advanced(&mut cctx, &[], params, ZSTD_CONTENTSIZE_ERROR - 1), 0);
}

/// S197 (upstream `b65d2f634`, zstreamtest.c "maxWindowSize applies to a
/// whole frame in one call"): `ZSTD_decompressStream` checks the window
/// against `ZSTD_d_windowLogMax` before the single-pass shortcut. Before, a
/// frame given whole bypassed the limit (1025 and 256 bytes decoded).
/// One-shot `ZSTD_decompressDCtx` still ignores the limit, as upstream.
#[test]
fn S197_window_limit_holds_for_the_single_pass_shortcut() {
    // Single_Segment_flag, Frame_Content_Size = Window_Size = 1025, one RLE block of 1025 'A'
    const SINGLE_SEGMENT: &[u8] = &[0x28, 0xb5, 0x2f, 0xfd, 0x60, 0x01, 0x03, 0x0b, 0x20, 0x00, 0x41];
    // Window_Size = 2 GB (windowLog 31), Frame_Content_Size = 256, one RLE block of 256 'B'
    const LARGE_WINDOW: &[u8] = &[0x28, 0xb5, 0x2f, 0xfd, 0x40, 0xa8, 0x00, 0x00, 0x03, 0x08, 0x00, 0x42];
    let tooLarge = "err Frame requires too much memory for decoding";
    // (frame, limit 10, whole, bytewise, small output, one-shot)
    let cases: [(&[u8], bool, &str, &str, &str, &str); 4] = [
        (SINGLE_SEGMENT, false, "1025", "1025", "1", "1025"),
        (SINGLE_SEGMENT, true, tooLarge, tooLarge, tooLarge, "1025"),
        // windowLog 31 is above the default limit (27) too
        (LARGE_WINDOW, false, tooLarge, tooLarge, tooLarge, "256"),
        (LARGE_WINDOW, true, tooLarge, tooLarge, tooLarge, "256"),
    ];
    let mut zd = ZSTD_createDCtx();
    let mut dst = vec![0u8; 4096];
    for (i, (frame, limit, whole, bytewise, small, oneShot)) in cases.into_iter().enumerate() {
        assert_eq!(ZSTD_DCtx_reset(&mut zd, ZSTD_DResetDirective::ZSTD_reset_session_and_parameters), 0);
        if limit {
            assert_eq!(ZSTD_DCtx_setParameter(&mut zd, ZSTD_dParameter::ZSTD_d_windowLogMax, 10), 0);
        }
        assert_eq!(p22_res(p22_stream(&mut zd, &mut dst, frame, frame.len())), whole, "case {i}");
        assert_eq!(p22_res(p22_stream(&mut zd, &mut dst, frame, 1)), bytewise, "case {i}");
        session_reset(&mut zd);
        let (mut op, mut ip) = (0, 0);
        let r = ZSTD_decompressStream(&mut zd, &mut dst[..100], &mut op, frame, &mut ip);
        assert_eq!(p22_res(r), small, "case {i}");
        assert_eq!(p22_res(ZSTD_decompressDCtx(&mut zd, &mut dst, frame)), oneShot, "case {i}");
    }
    // A skippable frame passes the limit (Window_Size 0 counts as 1 KB).
    let mut buf = [0u8; 32];
    let n = ZSTD_writeSkippableFrame(&mut buf, b"0123456789", 0);
    assert_eq!(ZSTD_DCtx_reset(&mut zd, ZSTD_DResetDirective::ZSTD_reset_session_and_parameters), 0);
    assert_eq!(ZSTD_DCtx_setParameter(&mut zd, ZSTD_dParameter::ZSTD_d_windowLogMax, 10), 0);
    assert_eq!(p22_stream(&mut zd, &mut dst, &buf[..n], n), 0);
}

// ---------------------------------------------------------------------
// P2-3: compressor security and robustness fixes (S168, S174, S185, S186,
// S187). Expected values from the C reference (v1.6.0-sec `b351c75d2`).
// ---------------------------------------------------------------------

/// S168 (upstream `ec54f30ac`, fuzzer.c "ZSTD_generateSequences doesn't
/// affect later compressions"): the sequence collector is reset after
/// `ZSTD_generateSequences`, so a later `ZSTD_compress2` on the same context
/// compresses normally and does not write into the sequence array. (Already
/// in the port: the collector and its buffer are reset after the call.)
/// Before the fix, upstream's second `ZSTD_compress2` emitted raw blocks
/// (153615 bytes here) and appended to the caller's array.
#[test]
fn S168_generateSequences_does_not_affect_later_compressions() {
    let srcSize = 150 << 10;
    let src = RDG_genBuffer(srcSize, 0.5, 0.0, 1);
    let seqsCapacity = ZSTD_sequenceBound(srcSize);
    let mut seqs = vec![ZSTD_Sequence::default(); seqsCapacity];
    let mut compressed = vec![0u8; ZSTD_compressBound(srcSize)];
    let mut cctx = ZSTD_createCCtx().unwrap();

    let before = ZSTD_compress2(&mut cctx, &mut compressed, &src);
    assert!(!ZSTD_isError(before), "{}", ZSTD_getErrorName(before));
    assert_eq!((before, XXH64(&compressed[..before], 0)), (53707, 0xfec1bd4013237a83));
    let nbSeqs = ZSTD_generateSequences(&mut cctx, &mut seqs, &src);
    assert_eq!(nbSeqs, 9189, "{}", ZSTD_getErrorName(nbSeqs));
    assert_eq!((seqs[0].offset, seqs[0].litLength, seqs[0].matchLength), (1, 2, 7));
    let seqsCopy = seqs.clone();
    let after = ZSTD_compress2(&mut cctx, &mut compressed, &src);
    assert_eq!(after, before);
    assert_eq!(XXH64(&compressed[..after], 0), 0xfec1bd4013237a83);
    let fields = |v: &[ZSTD_Sequence]| -> Vec<(u32, u32, u32, u32)> {
        v.iter().map(|s| (s.offset, s.litLength, s.matchLength, s.rep)).collect()
    };
    assert!(fields(&seqs) == fields(&seqsCopy));
}

/// One step of fuzzer.c `FUZ_reset_testDirtyCompressStream`.
fn reset_test_dirty_compress_stream(api: u32) {
    let mut cctx = ZSTD_createCCtx().unwrap();
    let mut dctx = ZSTD_createDCtx();
    let dict = mdict_make_dict(2222, b'B');
    let cdict = ZSTD_createCDict(&dict, 1).unwrap();
    let dirtySrc = b"abandoned-stream-input";
    let oneShotSrc = b"one-shot-payload";
    let streamSrc = b"stream-payload";
    let mut cBuf = [0u8; 256];
    let mut dBuf = [0u8; 256];

    // Sticky parameter should survive the session-only reset.
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_checksumFlag, 1)));

    for dirty in 0..5 {
        // 0: clean CCtx (the one-shot pledged size must not leak)
        // 1: mid-stream buffered zcss_load
        // 2: mid-stream zcss_flush (tiny output buffer)
        // 3: mid-stream stableInBuffer (stableIn_notConsumed > 0)
        // 4: mid-stream multithreaded (with the `mt` feature)
        if dirty == 3 {
            assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_stableInBuffer, 1)));
        } else if dirty == 4
            && ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_nbWorkers, 2))
        {
            assert!(!cfg!(feature = "mt"));
            continue;
        }

        let (mut op, mut ip) = (0, 0);
        if dirty == 2 {
            let r = ZSTD_compressStream2(
                &mut cctx, &mut cBuf[..1], &mut op, dirtySrc, &mut ip, ZSTD_EndDirective::ZSTD_e_flush,
            );
            assert_eq!((r, op, ip), (30, 1, 22), "api {api} dirty {dirty}"); // C
        } else if dirty != 0 {
            let r = ZSTD_compressStream2(
                &mut cctx, &mut cBuf, &mut op, dirtySrc, &mut ip, ZSTD_EndDirective::ZSTD_e_continue,
            );
            let expected = [0, 0, 0, 6, 1][dirty]; // C
            assert_eq!((r, op, ip), (expected, 0, 22), "api {api} dirty {dirty}");
        }

        let r = match api {
            1 => ZSTD_compress_usingDict(&mut cctx, &mut cBuf, oneShotSrc, &dict, 1),
            2 => ZSTD_compress_usingCDict(&mut cctx, &mut cBuf, oneShotSrc, &cdict),
            3 => {
                let params = ZSTD_getParams(1, oneShotSrc.len() as u64, dict.len());
                ZSTD_compress_advanced(&mut cctx, &mut cBuf, oneShotSrc, &dict, params)
            }
            4 => {
                let fParams = ZSTD_FrameParameters { contentSizeFlag: 1, checksumFlag: 0, noDictIDFlag: 0 };
                ZSTD_compress_usingCDict_advanced(&mut cctx, &mut cBuf, oneShotSrc, &cdict, fParams)
            }
            _ => ZSTD_compressCCtx(&mut cctx, &mut cBuf, oneShotSrc, 1),
        };
        assert!(!ZSTD_isError(r), "api {api} dirty {dirty}: {}", ZSTD_getErrorName(r));
        let expected = if api == 0 { (25, 0x68281f0a9b0b3d5e) } else { (27, 0x04317f56e882fc8e) }; // C
        assert_eq!((r, XXH64(&cBuf[..r], 0)), expected, "api {api} dirty {dirty}");

        // Verify the one-shot frame decompresses cleanly.
        let d = if api == 0 {
            ZSTD_decompressDCtx(&mut dctx, &mut dBuf, &cBuf[..r])
        } else {
            ZSTD_decompress_usingDict(&mut dctx, &mut dBuf, &cBuf[..r], &dict)
        };
        assert_eq!(d, oneShotSrc.len(), "api {api} dirty {dirty}: {}", ZSTD_getErrorName(d));
        assert!(dBuf[..d] == oneShotSrc[..]);

        // Sticky parameters remain intact after session-only reset.
        let mut checksumFlag = 0;
        assert_eq!(ZSTD_CCtx_getParameter(&cctx, ZSTD_cParameter::ZSTD_c_checksumFlag, &mut checksumFlag), 0);
        assert_eq!(checksumFlag, 1);

        // Start a fresh streaming frame immediately with no explicit reset.
        let (mut op, mut ip) = (0, 0);
        let r = ZSTD_compressStream2(
            &mut cctx, &mut cBuf, &mut op, &streamSrc[..7], &mut ip, ZSTD_EndDirective::ZSTD_e_continue,
        );
        let expected = [0, 0, 0, 6, 1][dirty]; // C
        assert_eq!((r, op, ip), (expected, 0, 7), "api {api} dirty {dirty}: {}", ZSTD_getErrorName(r));
        loop {
            let r = ZSTD_compressStream2(
                &mut cctx, &mut cBuf, &mut op, streamSrc, &mut ip, ZSTD_EndDirective::ZSTD_e_end,
            );
            assert!(!ZSTD_isError(r), "api {api} dirty {dirty}: {}", ZSTD_getErrorName(r));
            if r == 0 {
                break;
            }
        }
        // C: the stable-input frame differs from the buffered one
        let expected = if dirty == 3 { 0xa9091d01db16cabb } else { 0x798c7b93fc18df63 };
        assert_eq!((op, XXH64(&cBuf[..op], 0)), (27, expected), "api {api} dirty {dirty}");
        let d = ZSTD_decompressDCtx(&mut dctx, &mut dBuf, &cBuf[..op]);
        assert_eq!(d, streamSrc.len(), "api {api} dirty {dirty}: {}", ZSTD_getErrorName(d));
        assert!(dBuf[..d] == streamSrc[..]);

        if dirty == 3 {
            assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_c_stableInBuffer, 0)));
        } else if dirty == 4 {
            assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_nbWorkers, 0)));
        }
    }
}

/// S174 (upstream `a1afcaade`, fuzzer.c "one-shot compression resets the
/// streaming session"): the one-shot functions start with a session reset
/// and clear the pledged size when done, on a clean or a dirty context.
/// Before the fix, a stream after a one-shot call inherited its pledged size
/// (`srcSize_wrong`, in C and in the port), and C crashed on a context left
/// mid-stream.
#[test]
fn S174_one_shot_compression_resets_the_streaming_session() {
    for api in 0..5 {
        reset_test_dirty_compress_stream(api);
    }
}

/// S174: the pledged size of a one-shot frame does not leak into the next
/// stream, whether or not the lengths match.
#[test]
fn S174_one_shot_pledged_size_does_not_leak_into_a_stream() {
    let src = [b'x'; 100];
    let mut dst = [0u8; 256];
    let mut cctx = ZSTD_createCCtx().unwrap();
    for streamSize in [30, 50] {
        let r = ZSTD_compressCCtx(&mut cctx, &mut dst, &src[..50], 3);
        assert_eq!((r, XXH64(&dst[..r], 0)), (17, 0xc2e1eafd017b44a6)); // C
        let (mut op, mut ip) = (0, 0);
        let r = ZSTD_compressStream2(
            &mut cctx, &mut dst, &mut op, &src[..streamSize], &mut ip, ZSTD_EndDirective::ZSTD_e_end,
        );
        assert_eq!(r, 0, "{}", ZSTD_getErrorName(r));
        // C: at 50 bytes the stream frame is the one-shot frame
        let expected = if streamSize == 30 { 0xbaf946932a620543 } else { 0xc2e1eafd017b44a6 };
        assert_eq!((op, XXH64(&dst[..op], 0)), (17, expected));
    }
}

/// S185 (upstream `f7219934b`, fuzzer.c `test_hashLogUpperBounds`): at the
/// largest accepted hashLog and ldmHashLog, the match-state (4-byte entries)
/// and LDM (8-byte entries) hash table sizes fit in `size_t`. The bounds are
/// 29 and 28 on 32-bit targets (30 and 30 on 64-bit).
#[test]
fn S185_hash_table_sizes_fit_at_the_hashLog_upper_bounds() {
    let h = ZSTD_cParam_getBounds(ZSTD_cParameter::ZSTD_c_hashLog);
    let ldm = ZSTD_cParam_getBounds(ZSTD_cParameter::ZSTD_c_ldmHashLog);
    assert!(!ZSTD_isError(h.error));
    assert!(!ZSTD_isError(ldm.error));
    assert!((1usize << h.upperBound) <= usize::MAX / 4);
    assert!((1usize << ldm.upperBound) <= usize::MAX / 8);
    let expected = if usize::BITS == 32 { (29, 28) } else { (30, 30) };
    assert_eq!((h.upperBound, ldm.upperBound), expected);
    assert_eq!((ZSTD_HASHLOG_MAX as i32, ZSTD_LDM_HASHLOG_MAX as i32), expected);
    assert_eq!((ZSTD_HASHLOG_MAX_32, ZSTD_HASHLOG_MAX_64, ZSTD_LDM_HASHLOG_MAX_32), (29, 30, 28));

    // One above the bound is rejected.
    let mut cctx = ZSTD_createCCtx().unwrap();
    let r = ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_hashLog, h.upperBound + 1);
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::ParameterOutOfBound);
    let r = ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_ldmHashLog, ldm.upperBound + 1);
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::ParameterOutOfBound);
    let r = ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_ldmHashLog, ldm.upperBound);
    assert!(!ZSTD_isError(r));
}

fn s186_compress_sequences(
    cctx: &mut ZSTD_CCtx,
    delim: bool,
    repSearch: bool,
    seqs: &[ZSTD_Sequence],
    dst: &mut [u8],
    src: &[u8],
) -> usize {
    let reset = ZSTD_ResetDirective::ZSTD_reset_session_and_parameters;
    assert_eq!(ZSTD_CCtx_reset(cctx, reset), 0);
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(cctx, ZSTD_c_blockDelimiters, delim as i32)));
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(cctx, ZSTD_c_validateSequences, 1)));
    let ps = if repSearch { 1 } else { 2 }; // ZSTD_ps_enable / ZSTD_ps_disable
    assert!(!ZSTD_isError(ZSTD_CCtx_setParameter(cctx, ZSTD_c_repcodeResolution, ps)));
    let n = if delim { 2 } else { 1 }; // without delimiters, the last literals are implicit
    ZSTD_compressSequences(cctx, dst, &seqs[..n], src)
}

/// S186 + S187 (upstream `92ab1b09c`, `b092c919a`, fuzzer.c
/// `test_validateSequencesOffsetOverflow`): with `ZSTD_c_validateSequences`,
/// the raw offset is validated before its conversion to offBase: 0 and
/// offsets above `u32::MAX - 3` are rejected in both delimiter modes, with
/// and without repcode resolution. (The port rejected them already, with or
/// without validation.) A valid offset still round-trips.
#[test]
fn S186_S187_validated_sequences_reject_overflowing_offsets() {
    let src = [b'a'; 100];
    let mut dst = [0u8; 1024];
    let mut decoded = [0u8; 100];
    let mut cctx = ZSTD_createCCtx().unwrap();
    for delim in [false, true] {
        for repSearch in [false, true] {
            let mut seqs = [
                ZSTD_Sequence { offset: 0, litLength: 10, matchLength: 10, rep: 0 },
                ZSTD_Sequence { offset: 0, litLength: 80, matchLength: 0, rep: 0 },
            ];
            for offset in [0, 0xFFFF_FFFD, 0xFFFF_FFFE, 0xFFFF_FFFF] {
                seqs[0].offset = offset;
                let r = s186_compress_sequences(&mut cctx, delim, repSearch, &seqs, &mut dst, &src);
                mdict_check_error(r, ErrorCode::ExternalSequencesInvalid);
                assert_eq!(ZSTD_CCtx_reset(&mut cctx, ZSTD_ResetDirective::ZSTD_reset_session_only), 0);
            }
            seqs[0].offset = 1;
            let r = s186_compress_sequences(&mut cctx, delim, repSearch, &seqs, &mut dst, &src);
            assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
            // C
            let expected = if delim && !repSearch { 0x1a1c89a2e0440a7c } else { 0x0c5f058db4eadade };
            assert_eq!((r, XXH64(&dst[..r], 0)), (17, expected), "delim {delim} rep {repSearch}");
            assert_eq!(ZSTD_decompress(&mut decoded, &dst[..r]), src.len());
            assert!(decoded == src);
        }
    }
}

/// S186 behaviour change: with validation, a raw offset beyond the bound is
/// rejected even when it equals a repcode. The first sequence (ll 0, ml 4)
/// has posInSrc 4, so offset 8 (rep[2], REPCODE2 with ll0) is out of bound;
/// before S186 its offBase 2 passed the check. Offsets 4 and 3 are in bound
/// (the bound counts the match itself, as upstream's does), so they compress,
/// and the frames do not decode (C: `corruption_detected` too).
#[test]
fn S186_raw_offset_beyond_the_bound_equal_to_a_repcode() {
    let src = [b'a'; 100];
    let mut dst = [0u8; 1024];
    let mut decoded = [0u8; 100];
    let mut cctx = ZSTD_createCCtx().unwrap();
    for delim in [false, true] {
        for repSearch in [false, true] {
            for offset in [8u32, 4, 3, 5] {
                let seqs = [
                    ZSTD_Sequence { offset, litLength: 0, matchLength: 4, rep: 0 },
                    ZSTD_Sequence { offset: 0, litLength: 96, matchLength: 0, rep: 0 },
                ];
                let r = s186_compress_sequences(&mut cctx, delim, repSearch, &seqs, &mut dst, &src);
                if offset == 8 || offset == 5 {
                    mdict_check_error(r, ErrorCode::ExternalSequencesInvalid);
                    continue;
                }
                assert!(!ZSTD_isError(r), "{}", ZSTD_getErrorName(r));
                // C
                let expected = match (offset, delim && !repSearch) {
                    (3, _) => 0x4c2831f0623b4a11,
                    (_, true) => 0x32f38ea961e7d491,
                    _ => 0xb60ae82593b578ad,
                };
                let what = format!("delim {delim} rep {repSearch} offset {offset}");
                assert_eq!((r, XXH64(&dst[..r], 0)), (17, expected), "{what}");
                mdict_check_error(ZSTD_decompress(&mut decoded, &dst[..r]), ErrorCode::CorruptionDetected);
            }
        }
    }
}

/// S145 (upstream `2737692a9`, fuzzer.c
/// `test_finalizeDictionaryTruncationKeepsSuffix`): when the header and the
/// content do not fit, `ZDICT_finalizeDictionary` keeps the end of the
/// content, as zdict.h documents. Before, it kept the start. The dictionary
/// hash is upstream's (v1.6.0-sec `b351c75d2` gave `bd4701677d2aa184`, with
/// the prefix).
#[test]
fn S145_finalizeDictionary_truncation_keeps_the_content_suffix() {
    let content: Vec<u8> = (0..101u32).map(|i| (i * 37 + 11) as u8).collect();
    let mut samples = vec![0u8; 8 * 1024];
    for i in 0..8 {
        for j in 0..1024 {
            samples[i * 1024 + j] = (32 + ((j * 7 + i * 13) % 95)) as u8;
        }
    }
    let mut dst = [0u8; 256];
    let params = ZDICT_params_t { compressionLevel: 0, notificationLevel: 0, dictID: 32768 };
    let result = ZDICT_finalizeDictionary(
        &mut dst, 256, &content, content.len(), &samples, &[1024; 8], 8, params,
    );
    assert!(ZDICT_isError(result) == 0, "{}", ZDICT_getErrorName(result));
    let headerSize = ZDICT_getDictHeaderSize(&dst[..result]);
    assert!(ZDICT_isError(headerSize) == 0 && headerSize <= result);
    let kept = result - headerSize;
    assert!(kept > 0 && kept < content.len());
    assert_eq!(dst[headerSize..result], content[content.len() - kept..]);
    assert_eq!((result, headerSize, kept), (256, 165, 91));
    assert_eq!(XXH64(&dst[..result], 0), 0x5f9a7f8d9d664d1d);
}

/// S145 and S160 (upstream `2737692a9`, `7c1d37c3b`): trained dictionaries
/// change. COVER and fastCover (and the default trainer, which optimizes
/// fastCover) finalize their content with truncation, which now keeps the
/// end of the content. The legacy trainer's merge fixpoint no longer
/// deletes an unrelated segment (its `debug_assert!`s run here too).
/// Hashes are upstream's on v1.6.0-sec with both fixes (`p24_check.c`);
/// all but the 4 KB legacy dictionary differ from v1.6.0-sec `b351c75d2`.
#[test]
fn S145_S160_trained_dictionaries_match_upstream() {
    // (capacity, sample size, sample count, matchProba, seed), then the
    // expected (size, hash) of default, COVER, fastCover and legacy.
    let cases: [((usize, usize, usize, f64, u32), [(usize, u64); 4]); 3] = [
        (
            (16 << 10, 8 << 10, 128, 0.5, 0),
            [
                (16384, 0x8f1632328b1c7d2e),
                (16384, 0x33bb102322340cc9),
                (16384, 0xa3507d1d7e16e4d1),
                (16384, 0x33c3374d87309483),
            ],
        ),
        (
            (4 << 10, 1 << 10, 100, 0.3, 1),
            [
                (4096, 0x6b1db5e46de578db),
                (4096, 0x9adc00ae4e6c5b16),
                (4096, 0x5177dbb195ba4f5d),
                (1880, 0x01f4cc2a96eb1934),
            ],
        ),
        (
            (110 << 10, 4 << 10, 200, 0.5, 2),
            [
                (112640, 0xb45da916f1a8d2c5),
                (112640, 0x6d6434a4fffe1832),
                (112640, 0x02589d279eced1cd),
                (40858, 0xb259faa634f26bd2),
            ],
        ),
    ];
    for ((cap, unit, nb, prob, seed), expected) in cases {
        let samples = RDG_genBuffer(unit * nb, prob, 0.0, seed);
        let sizes = vec![unit; nb];
        let mut dict = vec![0u8; cap];
        let mut got = Vec::new();
        let r = ZDICT_trainFromBuffer(&mut dict, cap, &samples, &sizes, nb as u32);
        got.push((r, XXH64(&dict[..r.min(cap)], 0)));
        let p = ZDICT_cover_params_t { k: 200, d: 8, ..Default::default() };
        let r = ZDICT_trainFromBuffer_cover(&mut dict, cap, &samples, &sizes, nb as u32, p);
        got.push((r, XXH64(&dict[..r.min(cap)], 0)));
        let p = ZDICT_fastCover_params_t { k: 200, d: 8, ..Default::default() };
        let r = ZDICT_trainFromBuffer_fastCover(&mut dict, cap, &samples, &sizes, nb as u32, p);
        got.push((r, XXH64(&dict[..r.min(cap)], 0)));
        let p = ZDICT_legacy_params_t::default();
        let r = ZDICT_trainFromBuffer_legacy(&mut dict, cap, &samples, &sizes, nb as u32, p);
        got.push((r, XXH64(&dict[..r.min(cap)], 0)));
        assert_eq!(got, expected, "cap {cap} unit {unit} nb {nb} p {prob} seed {seed}");
    }
}

/// S195 (upstream `8fd1b8163`, fuzzer.c "COVER_map_init rejects overflowing
/// dmer map sizes"): a `k` whose active-dmer map would need a shift by 32
/// or more fails with `memory_allocation` from `COVER_map_init`, before the
/// dictionary buffer is touched. Before, the port refused these parameters
/// in `COVER_checkParameters` (`parameter_outOfBound`). Context-init errors
/// now come first (upstream: `srcSize_wrong` for one 4-byte sample). The
/// dictionary buffers are zeroed allocations that are never written, as
/// upstream's test relies on. 64-bit only (the capacity is `k` bytes).
#[test]
#[cfg(target_pointer_width = "64")]
#[cfg_attr(miri, ignore)]
fn S195_cover_map_sizes_that_overflow_are_allocation_errors() {
    let samples = RDG_genBuffer(128, 0.5, 0.0, 0);
    let tiny = [16usize; 8];
    for (k, d) in [((1u32 << 30) + 8, 8), (u32::MAX, 1), ((1 << 30) + 7, 8), ((1 << 31) + 7, 8)] {
        let mut dict = vec![0u8; k as usize];
        let p = ZDICT_cover_params_t { k, d, ..Default::default() };
        let r = ZDICT_trainFromBuffer_cover(&mut dict, k as usize, &samples, &tiny, 8, p);
        assert_eq!(ZSTD_getErrorCode(r), ErrorCode::MemoryAllocation, "k {k} d {d}");
    }
    let k = (1u32 << 30) + 8;
    let mut dict = vec![0u8; k as usize];
    let p = ZDICT_cover_params_t { k, d: 8, ..Default::default() };
    let r = ZDICT_trainFromBuffer_cover(&mut dict, k as usize, &samples, &[4], 1, p);
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::SrcSizeWrong);
}
