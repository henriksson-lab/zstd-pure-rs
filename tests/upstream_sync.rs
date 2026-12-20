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
