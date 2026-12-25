//! Audit round 10: public API contract (panics, return values vs upstream).

use zstd_pure_rs::prelude::*;

#[cfg(feature = "mt")]
fn text(n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| b"lorem ipsum dolor sit amet, consectetur "[(i * 7 + i / 11) % 40])
        .collect()
}

/// A clone of a context in the middle of a multi-threaded frame has no MT
/// context; continuing the frame on the clone unwrapped `None` and panicked.
/// It now reports `stage_wrong`, and works again after a session reset.
#[cfg(feature = "mt")]
#[test]
fn clone_mid_multithreaded_frame_reports_stage_wrong() {
    let src = text(if cfg!(miri) { 600 } else { 300_000 });
    let mut c = ZSTD_createCCtx().unwrap();
    ZSTD_CCtx_setParameter(&mut c, ZSTD_cParameter::ZSTD_c_nbWorkers, 1);
    let mut out = vec![0u8; ZSTD_compressBound(src.len())];
    let (mut o, mut i) = (0, 0);
    let r = ZSTD_compressStream2(
        &mut c,
        &mut out,
        &mut o,
        &src[..src.len() / 2],
        &mut i,
        ZSTD_EndDirective::ZSTD_e_continue,
    );
    assert!(!ZSTD_isError(r));

    let mut c2: ZSTD_CCtx = (*c).clone();
    let mut out2 = vec![0u8; ZSTD_compressBound(src.len())];
    let (mut o2, mut i2) = (0, i);
    let r = ZSTD_compressStream2(
        &mut c2,
        &mut out2,
        &mut o2,
        &src,
        &mut i2,
        ZSTD_EndDirective::ZSTD_e_end,
    );
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::StageWrong);
    let r = ZSTD_endStream(&mut c2, &mut out2, &mut o2);
    assert_eq!(ZSTD_getErrorCode(r), ErrorCode::StageWrong);

    // After a session reset the clone compresses normally.
    ZSTD_CCtx_reset(&mut c2, ZSTD_ResetDirective::ZSTD_reset_session_only);
    let n = ZSTD_compress2(&mut c2, &mut out2, &src);
    assert!(!ZSTD_isError(n));
    let mut dec = vec![0u8; src.len()];
    assert_eq!(ZSTD_decompress(&mut dec, &out2[..n]), src.len());
    assert_eq!(dec, src);

    // The original finishes its frame.
    loop {
        let r = ZSTD_compressStream2(
            &mut c,
            &mut out,
            &mut o,
            &src,
            &mut i,
            ZSTD_EndDirective::ZSTD_e_end,
        );
        assert!(!ZSTD_isError(r));
        if r == 0 {
            break;
        }
    }
    let mut dec = vec![0u8; src.len()];
    assert_eq!(ZSTD_decompress(&mut dec, &out[..o]), src.len());
    assert_eq!(dec, src);
}

/// Upstream `ZSTD_getErrorString` switches on the numeric code, so a raw
/// value equal to a named code gets that code's message. `ErrorCode::Unknown`
/// carrying such a value got "Unspecified error code".
#[test]
fn error_string_of_unknown_with_a_named_value() {
    // Expected strings from upstream `ZSTD_getErrorString((ZSTD_ErrorCode)n)`.
    let cases: &[(i32, &str)] = &[
        (0, "No error detected"),
        (1, "Error (generic)"),
        (20, "Data corruption detected"),
        (42, "Parameter is out of bound"),
        (70, "Destination buffer is too small"),
        (107, "External sequences are not valid"),
        (2, "Unspecified error code"),
        (120, "Unspecified error code"),
        (-1, "Unspecified error code"),
    ];
    for &(raw, s) in cases {
        assert_eq!(ZSTD_getErrorString(ErrorCode::Unknown(raw)), s, "raw {raw}");
        assert_eq!(
            ZSTD_getErrorString(ErrorCode::from_raw(raw)),
            s,
            "raw {raw}"
        );
        assert_eq!(
            ZstdError(ErrorCode::Unknown(raw)).to_string(),
            s,
            "raw {raw}"
        );
    }
}
