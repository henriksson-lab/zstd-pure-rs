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
/// `COVER_cmp8`, d=16 `COVER_cmp`). Hashes are upstream's.
#[test]
fn S20_cover_orders_equal_dmers_by_position() {
    let totalSampleSize = 1 << 20;
    let sampleUnitSize = 8 << 10;
    let nbSamples = totalSampleSize / sampleUnitSize;
    let samples = RDG_genBuffer(totalSampleSize, 0.5, 0.05, 1);
    assert_eq!(XXH64(&samples, 0), 0x14864262F44257BE); // same data as upstream's
    let samplesSizes = vec![sampleUnitSize; nbSamples];
    let mut dict = vec![0u8; 16 * 1024];
    for (d, expectedHash) in [(8, 0x77EB0C1D595FF7A3u64), (16, 0xE02EC0FD3A5BBF6D)] {
        let params = ZDICT_cover_params_t { k: 256, d, ..Default::default() };
        let size = ZDICT_trainFromBuffer_cover(
            &mut dict, 16 * 1024, &samples, &samplesSizes, nbSamples as u32, params,
        );
        assert!(!ZSTD_isError(size), "{}", ZSTD_getErrorName(size));
        assert_eq!(XXH64(&dict[..size], 0), expectedHash, "d={d}");
    }
}
