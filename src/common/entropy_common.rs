//! Translation of `lib/common/entropy_common.c`.
//!
//! Covers:
//! - `FSE_readNCount` (parses an FSE normalized-count header)
//! - `HUF_readStats` / `HUF_readStats_wksp` — parses a HUF tree
//!   descriptor; the FSE-compressed branch routes through
//!   `fse_decompress::FSE_decompress_wksp_bmi2`, the raw branch
//!   (`iSize >= 128`) handles short headers in-module.
//! - thin version/error accessors

use crate::common::bits::{ZSTD_countTrailingZeros32, ZSTD_highbit32};
use crate::common::error::{ErrorCode, ERROR};
use crate::common::mem::MEM_readLE32;

pub const FSE_VERSION_NUMBER: u32 = 900;

/// Re-exports — canonical definitions live in `fse_decompress`.
pub use crate::common::fse_decompress::{
    FSE_MAX_SYMBOL_VALUE, FSE_MIN_TABLELOG, FSE_TABLELOG_ABSOLUTE_MAX,
};

/// Upstream `FSE_DTABLE_SIZE_U32(maxTableLog)` (`fse.h:241`). Number of
/// u32 entries a DTable of `maxTableLog` occupies (including the
/// 1-entry header).
#[inline]
pub const fn FSE_DTABLE_SIZE_U32(maxTableLog: u32) -> usize {
    1 + (1usize << maxTableLog)
}

/// Upstream `FSE_DTABLE_SIZE` — DTable size in bytes.
#[inline]
pub const fn FSE_DTABLE_SIZE(maxTableLog: u32) -> usize {
    FSE_DTABLE_SIZE_U32(maxTableLog) * 4
}

/// Upstream `FSE_BUILD_DTABLE_WKSP_SIZE` (`fse.h:267`). Scratch
/// required by `FSE_buildDTable_wksp`. Upstream formula:
/// `sizeof(short) * (maxSymbolValue + 1) + (1ULL << maxTableLog) + 8`.
#[inline]
pub const fn FSE_BUILD_DTABLE_WKSP_SIZE(maxTableLog: u32, maxSymbolValue: u32) -> usize {
    2 * (maxSymbolValue as usize + 1) + (1usize << maxTableLog) + 8
}

/// Upstream `FSE_BUILD_DTABLE_WKSP_SIZE_U32`. Same in u32 counts.
#[inline]
pub const fn FSE_BUILD_DTABLE_WKSP_SIZE_U32(maxTableLog: u32, maxSymbolValue: u32) -> usize {
    FSE_BUILD_DTABLE_WKSP_SIZE(maxTableLog, maxSymbolValue).div_ceil(4)
}

/// Upstream `FSE_DECOMPRESS_WKSP_SIZE_U32` (`fse.h:272`). Total
/// workspace needed by `FSE_decompress_wksp` — DTable + build
/// scratch + symbol-bitmap + slack.
#[inline]
pub const fn FSE_DECOMPRESS_WKSP_SIZE_U32(maxTableLog: u32, maxSymbolValue: u32) -> usize {
    FSE_DTABLE_SIZE_U32(maxTableLog)
        + 1
        + FSE_BUILD_DTABLE_WKSP_SIZE_U32(maxTableLog, maxSymbolValue)
        + ((FSE_MAX_SYMBOL_VALUE + 1) as usize) / 2
        + 1
}

/// Upstream `FSE_DECOMPRESS_WKSP_SIZE` — byte count of the above.
#[inline]
pub const fn FSE_DECOMPRESS_WKSP_SIZE(maxTableLog: u32, maxSymbolValue: u32) -> usize {
    FSE_DECOMPRESS_WKSP_SIZE_U32(maxTableLog, maxSymbolValue) * 4
}

// Re-exports — canonical definitions live in huf_decompress.
pub use crate::decompress::huf_decompress::{
    HUF_flags_allowLongCodes, HUF_flags_bmi2, HUF_TABLELOG_ABSOLUTEMAX, HUF_TABLELOG_MAX,
};

/// Upstream `HUF_READ_STATS_WORKSPACE_SIZE_U32` (`huf.h`). Scratch
/// u32 count required by `HUF_readStats_wksp`. Upstream folds through
/// `FSE_DECOMPRESS_WKSP_SIZE_U32(6, HUF_TABLELOG_ABSOLUTEMAX)`.
pub const HUF_READ_STATS_WORKSPACE_SIZE_U32: usize =
    FSE_DECOMPRESS_WKSP_SIZE_U32(6, HUF_TABLELOG_ABSOLUTEMAX);

/// Upstream `HUF_READ_STATS_WORKSPACE_SIZE` — byte count.
pub const HUF_READ_STATS_WORKSPACE_SIZE: usize = HUF_READ_STATS_WORKSPACE_SIZE_U32 * 4;

/// Port of `FSE_versionNumber`. Returns the FSE library version constant.
pub fn FSE_versionNumber() -> u32 {
    FSE_VERSION_NUMBER
}

/// Port of `FSE_isError`. Forwards to the common `ERR_isError` test.
pub fn FSE_isError(code: usize) -> u32 {
    crate::common::error::ERR_isError(code) as u32
}

/// Port of `FSE_getErrorName`. Forwards to `ERR_getErrorName`.
pub fn FSE_getErrorName(code: usize) -> &'static str {
    crate::common::error::ERR_getErrorName(code)
}

/// Port of `HUF_isError`. Forwards to the common `ERR_isError` test.
pub fn HUF_isError(code: usize) -> u32 {
    crate::common::error::ERR_isError(code) as u32
}

/// Port of `HUF_getErrorName`. Forwards to `ERR_getErrorName`.
pub fn HUF_getErrorName(code: usize) -> &'static str {
    crate::common::error::ERR_getErrorName(code)
}

/// Port of `FSE_readNCount_body` (and thus `FSE_readNCount` /
/// `FSE_readNCount_bmi2`). Decodes an FSE normalized-count header
/// starting at `src`, writing the counts into `normalizedCounter`,
/// updating `*maxSVPtr` and `*tableLogPtr`. Returns bytes consumed, or
/// an error code testable with `ERR_isError`.
pub fn FSE_readNCount(
    normalizedCounter: &mut [i16],
    maxSVPtr: &mut u32,
    tableLogPtr: &mut u32,
    src: &[u8],
) -> usize {
    FSE_readNCount_body(normalizedCounter, maxSVPtr, tableLogPtr, src, true)
}

/// Rust-only helper: `FSE_readNCount` with `clear_counts=false` so the
/// caller can reuse a pre-zeroed counter buffer across calls.
pub(crate) fn FSE_readNCount_no_clear(
    normalizedCounter: &mut [i16],
    maxSVPtr: &mut u32,
    tableLogPtr: &mut u32,
    src: &[u8],
) -> usize {
    FSE_readNCount_body(normalizedCounter, maxSVPtr, tableLogPtr, src, false)
}

/// Port of `FSE_readNCount_body`. Shared implementation behind
/// `FSE_readNCount` and `FSE_readNCount_no_clear`; `clear_counts`
/// toggles the initial zero-fill of `normalizedCounter`.
fn FSE_readNCount_body(
    normalizedCounter: &mut [i16],
    maxSVPtr: &mut u32,
    tableLogPtr: &mut u32,
    headerBuffer: &[u8],
    clear_counts: bool,
) -> usize {
    let mut charnum: usize = 0;
    let maxSV1: usize = *maxSVPtr as usize + 1;
    let mut previous0 = false;
    // The body below only works when hbSize >= 8. For a smaller input, run
    // it on a zero-padded copy, and reject below if the description needs
    // any of the padded bytes.
    let mut buffer = [0u8; 8];
    let inputSize = headerBuffer.len();

    let istart: &[u8] = if inputSize < 8 {
        buffer[..inputSize].copy_from_slice(headerBuffer);
        &buffer
    } else {
        headerBuffer
    };
    let hbSize = istart.len();
    let iend = hbSize;
    let ilimit = iend - 4;
    let mut ip: usize = 0;
    debug_assert!(hbSize >= 8);

    if normalizedCounter.len() < maxSV1 {
        return ERROR(ErrorCode::MaxSymbolValueTooSmall);
    }

    // init: all symbols not present in NCount have a frequency of 0.
    if clear_counts {
        normalizedCounter[..maxSV1].fill(0);
    }

    let mut bitStream: u32 = MEM_readLE32(&istart[ip..]);
    let mut nbBits = ((bitStream & 0xF) + FSE_MIN_TABLELOG) as i32; // extract tableLog
    if nbBits > FSE_TABLELOG_ABSOLUTE_MAX as i32 {
        return ERROR(ErrorCode::TableLogTooLarge);
    }
    bitStream >>= 4;
    let mut bitCount: i32 = 4;
    *tableLogPtr = nbBits as u32;
    let mut remaining: i32 = (1 << nbBits) + 1;
    let mut threshold: i32 = 1 << nbBits;
    nbBits += 1;

    loop {
        if previous0 {
            // Count repeats: each time the 2-bit code is 0b11, another
            // triple-zero repeat is encoded. Setting the high bit
            // avoids UB on ~0u32.
            let mut repeats = (ZSTD_countTrailingZeros32(!bitStream | 0x8000_0000) >> 1) as i32;
            let mut repeatOverflow = false;
            while repeats >= 12 {
                charnum += 3 * 12;
                // Stop once the repeat run passes the symbol limit.
                if charnum >= maxSV1 {
                    repeatOverflow = true;
                    break;
                }
                if ip + 3 <= ilimit {
                    ip += 3;
                } else {
                    bitCount -= 8 * (ilimit as i32 - 3 - ip as i32);
                    ip = ilimit;
                }
                bitStream = if bitCount < 32 { MEM_readLE32(&istart[ip..]) >> bitCount } else { 0 };
                repeats = (ZSTD_countTrailingZeros32(!bitStream | 0x8000_0000) >> 1) as i32;
            }
            if repeatOverflow {
                break;
            }
            charnum += 3 * repeats as usize;
            bitStream >>= 2 * repeats;
            bitCount += 2 * repeats;

            // Add the final repeat which is NOT 0b11.
            debug_assert!(bitStream & 3 < 3);
            charnum += (bitStream & 3) as usize;
            bitCount += 2;

            // This is an error, but break and return an error at the end,
            // because returning out of a loop makes it harder for the
            // compiler to optimize.
            if charnum >= maxSV1 {
                break;
            }

            // We don't need to set the normalized count to 0 because we
            // already memset the whole buffer to 0.

            debug_assert!(ip <= ilimit);
            if ip + 3 <= ilimit || (ilimit - ip) >= (bitCount >> 3) as usize {
                debug_assert!((bitCount >> 3) <= 3); // For first condition to work
                ip += (bitCount >> 3) as usize;
                bitCount &= 7;
            } else {
                bitCount -= 8 * (ilimit - ip) as i32;
                ip = ilimit;
            }
            bitStream = if bitCount < 32 { MEM_readLE32(&istart[ip..]) >> bitCount } else { 0 };
        }

        let max = (2 * threshold - 1) - remaining;
        let mut count;
        if (bitStream & (threshold as u32 - 1)) < max as u32 {
            count = (bitStream & (threshold as u32 - 1)) as i32;
            bitCount += nbBits - 1;
        } else {
            count = (bitStream & (2 * threshold as u32 - 1)) as i32;
            if count >= threshold {
                count -= max;
            }
            bitCount += nbBits;
        }

        count -= 1; // extra accuracy
        // When it matters (small blocks), this is a predictable branch,
        // because we don't use -1.
        if count >= 0 {
            remaining -= count;
        } else {
            debug_assert_eq!(count, -1);
            remaining += count;
        }
        if charnum >= normalizedCounter.len() {
            return ERROR(ErrorCode::MaxSymbolValueTooSmall);
        }
        normalizedCounter[charnum] = count as i16;
        charnum += 1;
        previous0 = count == 0;

        debug_assert!(threshold > 1);
        if remaining < threshold {
            // This branch can be folded into the threshold update
            // condition because we know that threshold > 1.
            if remaining <= 1 {
                break;
            }
            nbBits = ZSTD_highbit32(remaining as u32) as i32 + 1;
            threshold = 1 << (nbBits - 1);
        }
        if charnum >= maxSV1 {
            break;
        }

        debug_assert!(ip <= ilimit);
        if ip + 3 <= ilimit || (ilimit - ip) >= (bitCount >> 3) as usize {
            ip += (bitCount >> 3) as usize;
            bitCount &= 7;
        } else {
            bitCount -= 8 * (ilimit - ip) as i32;
            ip = ilimit;
        }
        bitStream = if bitCount < 32 { MEM_readLE32(&istart[ip..]) >> bitCount } else { 0 };
    }

    if remaining != 1 {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    // Only possible when there are too many zeros.
    if charnum > maxSV1 {
        return ERROR(ErrorCode::MaxSymbolValueTooSmall);
    }
    if bitCount > 32 {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    // The last count read brought `remaining` down to 1. It is the entire
    // table only if no other symbol has a nonzero probability, which is
    // invalid: "there must be two or more symbols with nonzero probability".
    if normalizedCounter[charnum - 1] == (1i32 << *tableLogPtr) as i16 {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    *maxSVPtr = (charnum - 1) as u32;

    let bytesRead = ip + ((bitCount + 7) >> 3) as usize;
    debug_assert!(bytesRead <= hbSize);
    // This can happen in the hbSize < 8 case
    if bytesRead > inputSize {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    bytesRead
}

/// Port of `FSE_readNCount_bmi2`. Our scalar path does not benefit from
/// BMI2 compiler hints at this stage; we keep the same signature for
/// code-complexity-comparator parity.
pub fn FSE_readNCount_bmi2(
    normalizedCounter: &mut [i16],
    maxSVPtr: &mut u32,
    tableLogPtr: &mut u32,
    src: &[u8],
    _bmi2: i32,
) -> usize {
    FSE_readNCount(normalizedCounter, maxSVPtr, tableLogPtr, src)
}

/// Port of `HUF_readStats`. Uses an in-function workspace sized for
/// `HUF_TABLELOG_MAX`.
pub fn HUF_readStats(
    huffWeight: &mut [u8],
    hwSize: usize,
    rankStats: &mut [u32],
    nbSymbolsPtr: &mut u32,
    tableLogPtr: &mut u32,
    src: &[u8],
) -> usize {
    let mut wksp = [0u32; HUF_READ_STATS_WORKSPACE_SIZE_U32];
    HUF_readStats_wksp(
        huffWeight,
        hwSize,
        rankStats,
        nbSymbolsPtr,
        tableLogPtr,
        src,
        &mut wksp,
        0,
    )
}

/// Port of `HUF_readStats_body` (and its BMI2 wrapper). Handles both
/// the raw layout (`iSize >= 128`, weights packed as half-bytes) and
/// the FSE-compressed layout (routed through
/// `fse_decompress::FSE_decompress_wksp_bmi2`). Returns the total
/// header size consumed. `rankStats` must hold at least
/// `HUF_TABLELOG_ABSOLUTEMAX + 1` entries. Weights and the tableLog are
/// limited to `HUF_TABLELOG_MAX` (11, frames), or to
/// `HUF_TABLELOG_ABSOLUTEMAX` (12, dictionaries) with
/// `HUF_flags_allowLongCodes`.
pub fn HUF_readStats_wksp(
    huffWeight: &mut [u8],
    hwSize: usize,
    rankStats: &mut [u32],
    nbSymbolsPtr: &mut u32,
    tableLogPtr: &mut u32,
    src: &[u8],
    workSpace: &mut [u32],
    flags: i32,
) -> usize {
    let maxTableLog = if (flags & HUF_flags_allowLongCodes) != 0 {
        HUF_TABLELOG_ABSOLUTEMAX
    } else {
        HUF_TABLELOG_MAX
    };
    if src.is_empty() {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    let mut iSize = src[0] as usize;
    let oSize;
    let mut read_from_fse = 0usize;

    if iSize >= 128 {
        // Raw (non-FSE-compressed) layout.
        oSize = iSize - 127;
        iSize = oSize.div_ceil(2);
        if iSize + 1 > src.len() {
            return ERROR(ErrorCode::SrcSizeWrong);
        }
        if oSize >= hwSize {
            return ERROR(ErrorCode::CorruptionDetected);
        }
        if huffWeight.len() < hwSize {
            return ERROR(ErrorCode::CorruptionDetected);
        }
        let payload = &src[1..];
        let mut n = 0;
        while n < oSize {
            huffWeight[n] = payload[n / 2] >> 4;
            huffWeight[n + 1] = payload[n / 2] & 0x0F;
            n += 2;
        }
    } else {
        // FSE-compressed header. Requires `FSE_decompress_wksp_bmi2`.
        if iSize + 1 > src.len() {
            return ERROR(ErrorCode::SrcSizeWrong);
        }
        if hwSize == 0 || huffWeight.len() < hwSize {
            return ERROR(ErrorCode::CorruptionDetected);
        }
        let bmi2 = (flags & HUF_flags_bmi2) != 0;
        // max (hwSize-1) values decoded, as last one is implied.
        // The FSE symbols are the weights themselves, so the tight
        // bound is maxTableLog (11 in a frame, 12 in a dictionary):
        // a table description naming a larger symbol is corrupted,
        // even if the stream never outputs it.
        oSize = crate::common::fse_decompress::FSE_decompress_wksp_bmi2(
            &mut huffWeight[..hwSize - 1],
            &src[1..1 + iSize],
            6,
            maxTableLog,
            // workspace conversion: re-use the u32 slice as bytes
            bytemuck_u32_as_u8(workSpace),
            bmi2 as i32,
        );
        if crate::common::error::ERR_isError(oSize) {
            return oSize;
        }
        read_from_fse = oSize;
    }

    // Reset rank stats.
    if rankStats.len() < maxTableLog as usize + 1 {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    for r in rankStats.iter_mut().take(maxTableLog as usize + 1) {
        *r = 0;
    }
    let _ = read_from_fse; // consumed below via oSize

    let mut weightTotal: u32 = 0;
    for n in 0..oSize {
        if huffWeight[n] as u32 > maxTableLog {
            return ERROR(ErrorCode::CorruptionDetected);
        }
        rankStats[huffWeight[n] as usize] += 1;
        weightTotal += (1u32 << huffWeight[n]) >> 1;
    }
    if weightTotal == 0 {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    // Derive tableLog and last symbol weight (implied).
    let tableLog = ZSTD_highbit32(weightTotal) + 1;
    if tableLog > maxTableLog {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    *tableLogPtr = tableLog;

    let total = 1u32 << tableLog;
    let rest = total - weightTotal;
    let verif = 1u32 << ZSTD_highbit32(rest);
    let lastWeight = ZSTD_highbit32(rest) + 1;
    if verif != rest {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    huffWeight[oSize] = lastWeight as u8;
    rankStats[lastWeight as usize] += 1;

    // At least 2 even-count rank-1 weights required.
    if rankStats[1] < 2 || (rankStats[1] & 1) != 0 {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    *nbSymbolsPtr = (oSize + 1) as u32;
    iSize + 1
}

/// Rust-only helper: view a `&mut [u32]` as `&mut [u8]` for passing to
/// byte-oriented FSE workspaces. Endianness is irrelevant because the
/// workspace is opaque scratch.
fn bytemuck_u32_as_u8(words: &mut [u32]) -> &mut [u8] {
    let len = words.len() * 4;
    // SAFETY: u32 has stricter alignment than u8; contiguous storage.
    unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, len) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_forwarders_mirror_zstd_errors() {
        let err = ERROR(ErrorCode::CorruptionDetected);
        assert_eq!(FSE_isError(err), 1);
        assert_eq!(HUF_isError(err), 1);
        assert_eq!(FSE_isError(0), 0);
        assert_eq!(HUF_isError(0), 0);
        assert!(FSE_getErrorName(err).contains("corruption"));
        assert!(HUF_getErrorName(err).contains("corruption"));
    }

    #[test]
    fn fse_version_matches_upstream() {
        assert_eq!(FSE_versionNumber(), 900);
    }

    #[test]
    fn fse_workspace_sizes_match_upstream_macros() {
        assert_eq!(FSE_DTABLE_SIZE_U32(6), 65);
        assert_eq!(FSE_DTABLE_SIZE(6), 260);

        assert_eq!(FSE_BUILD_DTABLE_WKSP_SIZE(0, 0), 11);
        assert_eq!(FSE_BUILD_DTABLE_WKSP_SIZE_U32(0, 0), 3);
        assert_eq!(FSE_BUILD_DTABLE_WKSP_SIZE(6, HUF_TABLELOG_MAX - 1), 94);
        assert_eq!(FSE_BUILD_DTABLE_WKSP_SIZE_U32(6, HUF_TABLELOG_MAX - 1), 24);
        assert_eq!(
            FSE_BUILD_DTABLE_WKSP_SIZE(FSE_TABLELOG_ABSOLUTE_MAX, FSE_MAX_SYMBOL_VALUE),
            33_288
        );
        assert_eq!(
            FSE_BUILD_DTABLE_WKSP_SIZE_U32(FSE_TABLELOG_ABSOLUTE_MAX, FSE_MAX_SYMBOL_VALUE),
            8_322
        );

        assert_eq!(HUF_READ_STATS_WORKSPACE_SIZE_U32, 220); // C v1.6.0-sec (S196: HUF_TABLELOG_ABSOLUTEMAX)
        assert_eq!(HUF_READ_STATS_WORKSPACE_SIZE, 880);
    }

    #[test]
    fn fse_readncount_rejects_tablelog_too_large() {
        // Construct a header whose first 4 bits (tableLog - MIN) produce
        // a resulting tableLog > FSE_TABLELOG_ABSOLUTE_MAX (15).
        // Trick: low nibble = 0xB → tableLog = 0xB + 5 = 16 > 15.
        let src = [0x0B, 0, 0, 0, 0, 0, 0, 0];
        let mut counts = [0i16; 256];
        let mut maxSV: u32 = 255;
        let mut tl: u32 = 0;
        let rc = FSE_readNCount(&mut counts, &mut maxSV, &mut tl, &src);
        assert!(crate::common::error::ERR_isError(rc));
        assert_eq!(
            crate::common::error::ERR_getErrorCode(rc),
            ErrorCode::TableLogTooLarge
        );
    }

    #[test]
    fn fse_readncount_rejects_counter_buffer_too_small() {
        let src = [0x00, 0, 0, 0, 0, 0, 0, 0];
        let mut counts = [0i16; 1];
        let mut maxSV: u32 = 255;
        let mut tl: u32 = 0;
        let rc = FSE_readNCount(&mut counts, &mut maxSV, &mut tl, &src);
        assert!(crate::common::error::ERR_isError(rc));
        assert_eq!(
            crate::common::error::ERR_getErrorCode(rc),
            ErrorCode::MaxSymbolValueTooSmall
        );
    }

    #[test]
    fn fse_readncount_no_clear_still_rejects_counter_buffer_too_small() {
        let src = [0x00, 0, 0, 0, 0, 0, 0, 0];
        let mut counts = [0i16; 1];
        let mut maxSV: u32 = 255;
        let mut tl: u32 = 0;
        let rc = FSE_readNCount_no_clear(&mut counts, &mut maxSV, &mut tl, &src);
        assert!(crate::common::error::ERR_isError(rc));
        assert_eq!(
            crate::common::error::ERR_getErrorCode(rc),
            ErrorCode::MaxSymbolValueTooSmall
        );
    }

    #[test]
    fn fse_readncount_short_header_recursion_preserves_clear_counts() {
        let src = [0x0B];
        let mut counts = [7i16; 4];
        let mut maxSV: u32 = 3;
        let mut tl: u32 = 0;
        let rc = FSE_readNCount_no_clear(&mut counts, &mut maxSV, &mut tl, &src);
        assert!(crate::common::error::ERR_isError(rc));
        assert_eq!(counts, [7i16; 4]);

        let mut counts = [7i16; 4];
        let mut maxSV: u32 = 3;
        let mut tl: u32 = 0;
        let rc = FSE_readNCount(&mut counts, &mut maxSV, &mut tl, &src);
        assert!(crate::common::error::ERR_isError(rc));
        assert_eq!(counts, [0i16; 4]);
    }

    #[test]
    fn huf_readstats_rejects_empty_input() {
        let mut hw = [0u8; 256];
        let mut rs = [0u32; 16];
        let mut ns: u32 = 0;
        let mut tl: u32 = 0;
        let mut wksp = [0u32; 64];
        let rc = HUF_readStats_wksp(&mut hw, 256, &mut rs, &mut ns, &mut tl, &[], &mut wksp, 0);
        assert!(crate::common::error::ERR_isError(rc));
    }

    #[test]
    fn huf_readstats_rejects_truncated_raw_header() {
        // First byte ≥ 128 selects the raw branch; claim oSize=10 → iSize=6,
        // need srcSize ≥ 7. Provide only 2 bytes.
        let src = [128 + 10, 0u8];
        let mut hw = [0u8; 256];
        let mut rs = [0u32; 16];
        let mut ns: u32 = 0;
        let mut tl: u32 = 0;
        let mut wksp = [0u32; 64];
        let rc = HUF_readStats_wksp(&mut hw, 256, &mut rs, &mut ns, &mut tl, &src, &mut wksp, 0);
        assert!(crate::common::error::ERR_isError(rc));
    }

    #[test]
    fn huf_readstats_rejects_invalid_output_capacity() {
        let src = [128 + 2, 0x11, 0x11];
        let mut hw = [0u8; 1];
        let mut rs = [0u32; 16];
        let mut ns: u32 = 0;
        let mut tl: u32 = 0;
        let mut wksp = [0u32; HUF_READ_STATS_WORKSPACE_SIZE_U32];
        let rc = HUF_readStats_wksp(&mut hw, 0, &mut rs, &mut ns, &mut tl, &src, &mut wksp, 0);
        assert!(crate::common::error::ERR_isError(rc));
        assert_eq!(
            crate::common::error::ERR_getErrorCode(rc),
            ErrorCode::CorruptionDetected
        );
    }
}

/// Upstream tests of phase-2 group P2-1 (`docs/UPSTREAM_SYNC.md`) that
/// call `FSE_readNCount` and `HUF_readStats` directly. The frame-level
/// parts are in `tests/upstream_sync.rs`.
#[cfg(test)]
mod upstream_sync_p21_tests {
    use super::*;
    use crate::common::error::{ERR_getErrorCode, ERR_isError, ErrorCode};
    use crate::compress::fse_compress::FSE_writeNCount;

    /// S157 (upstream `d1296a2bb`, fuzzer.c `test_fseTableWithOneSymbol`,
    /// the `FSE_readNCount` part): a description with a single symbol of
    /// probability 1 is corrupted ("there must be two or more symbols with
    /// nonzero probability"), with zero probabilities before it (none, a
    /// short run, a long run); another symbol, even with the lowest
    /// probability, makes it valid.
    #[test]
    fn S157_fse_readNCount_rejects_a_single_symbol() {
        for tableLog in 5..=9u32 {
            for symbol in [0usize, 1, 2, 3, 20, 37] {
                let mut norm = [0i16; 64];
                let mut readNorm = [0i16; 64];
                let mut description = [0u8; 64];
                let (mut maxSymbol, mut readLog) = (63u32, 0u32);
                norm[symbol] = 1 << tableLog;
                let size = FSE_writeNCount(&mut description, &norm, symbol as u32, tableLog);
                assert!(!ERR_isError(size));
                let r = FSE_readNCount(&mut readNorm, &mut maxSymbol, &mut readLog, &description[..size]);
                assert_eq!(ERR_getErrorCode(r), ErrorCode::CorruptionDetected, "log {tableLog} symbol {symbol}");

                norm[symbol] -= 1;
                norm[symbol + 1] = -1;
                let size = FSE_writeNCount(&mut description, &norm, symbol as u32 + 1, tableLog);
                assert!(!ERR_isError(size));
                maxSymbol = 63;
                let r = FSE_readNCount(&mut readNorm, &mut maxSymbol, &mut readLog, &description[..size]);
                assert_eq!(r, size);
                assert_eq!(maxSymbol, symbol as u32 + 1);
                assert_eq!(readLog, tableLog);
                assert_eq!(&readNorm[..symbol + 2], &norm[..symbol + 2]);
            }
        }
    }

    /// S198 (upstream `da39a838e`, fuzzer.c `test_fseTruncatedTableDescription`):
    /// an FSE table description must fit in the bytes available for it
    /// (RFC 8878, section 4.1.1). Every truncation of two full descriptions
    /// is corrupted. A repeat run that passes the symbol limit in a single
    /// chunk, with ones following it, is an error too (`charnum` overflow).
    #[test]
    fn S198_fse_readNCount_must_not_read_past_the_end() {
        let descriptions: [(&[u8], u32, u32); 2] = [
            // Accuracy_Log 5: count 7 for symbol 0, count 1 for symbols 1 to 25
            (&[0x80, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x24, 0x49, 0x92, 0x74], 25, 5),
            // Accuracy_Log 9: count 0 for symbols 0 to 199, count 256 for symbols 200 and 201
            (
                &[
                    0x14, 0xE0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                    0xFF, 0xFF, 0x0B, 0xF8, 0x1F,
                ],
                201,
                9,
            ),
        ];
        let mut readNorm = [0i16; 256];
        for (bytes, maxSymbol, tableLog) in descriptions {
            let (mut readMax, mut readLog) = (255u32, 0u32);
            assert_eq!(FSE_readNCount(&mut readNorm, &mut readMax, &mut readLog, bytes), bytes.len());
            assert_eq!(readMax, maxSymbol);
            assert_eq!(readLog, tableLog);
            for trunc in 0..bytes.len() {
                readMax = 255;
                let r = FSE_readNCount(&mut readNorm, &mut readMax, &mut readLog, &bytes[..trunc]);
                assert_eq!(ERR_getErrorCode(r), ErrorCode::CorruptionDetected, "trunc {trunc}");
            }
        }

        let description = [
            0x50u8, 0x2B, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
            0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        ];
        let (mut readMax, mut readLog) = (crate::decompress::zstd_decompress_block::MaxML, 0u32);
        let r = FSE_readNCount(&mut readNorm, &mut readMax, &mut readLog, &description);
        assert_eq!(ERR_getErrorCode(r), ErrorCode::CorruptionDetected);
    }

    /// S199 (upstream `5a241e625`, fuzzer.c `test_fseTruncatedTableDescription`):
    /// reading FSE-compressed weights into a 0-sized buffer is an error
    /// (upstream passed `hwSize - 1` underflowed). Rust: already, the
    /// `hwSize == 0` check in `HUF_readStats_wksp`.
    #[test]
    fn S199_huf_readStats_into_a_zero_sized_buffer() {
        let mut huffWeight = [0u8; 1];
        let mut rankStats = [0u32; (HUF_TABLELOG_ABSOLUTEMAX + 1) as usize];
        // A valid FSE Huffman weights header.
        let header = [0x06u8, 0x11, 0xE0, 0xEF, 0x05, 0x82, 0x10];
        let (mut nbSymbols, mut tableLog) = (0u32, 0u32);
        let r = HUF_readStats(&mut huffWeight, 0, &mut rankStats, &mut nbSymbols, &mut tableLog, &header);
        assert_eq!(ERR_getErrorCode(r), ErrorCode::CorruptionDetected);
    }
}
