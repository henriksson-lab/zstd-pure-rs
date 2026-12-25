//! Translation of `lib/decompress/zstd_decompress.c`. The frame-level
//! decoder: magic number, frame header, block loop, checksum validation.

use crate::common::error::{ErrorCode, ERROR};
use crate::common::mem::{MEM_readLE16, MEM_readLE32, MEM_readLE64};

pub const ZSTD_MAGICNUMBER: u32 = 0xFD2FB528;
pub const ZSTD_MAGIC_DICTIONARY: u32 = 0xEC30A437;
pub const ZSTD_MAGIC_SKIPPABLE_START: u32 = 0x184D2A50;
pub const ZSTD_MAGIC_SKIPPABLE_MASK: u32 = 0xFFFFFFF0;

pub const ZSTD_FRAMEIDSIZE: usize = 4;
pub const ZSTD_SKIPPABLEHEADERSIZE: usize = 8;
pub const ZSTD_WINDOWLOG_ABSOLUTEMIN: u32 = 10;
pub const ZSTD_WINDOWLOG_MAX_64: u32 = 31;
pub const ZSTD_WINDOWLOG_MAX_32: u32 = 30;

pub const ZSTD_CONTENTSIZE_UNKNOWN: u64 = u64::MAX;
pub const ZSTD_CONTENTSIZE_ERROR: u64 = u64::MAX - 1;

pub const ZSTD_fcs_fieldSize: [usize; 4] = [0, 2, 4, 8];
pub const ZSTD_did_fieldSize: [usize; 4] = [0, 1, 2, 4];
const ZSTD_HISTORY_COMPACT_SLACK_BLOCKS: usize = 12;

#[inline]
const fn ZSTD_maxWindowSize_default() -> u64 {
    (1u64 << ZSTD_WINDOWLOG_LIMIT_DEFAULT) + 1
}

#[inline]
fn ZSTD_highbit64(v: u64) -> i32 {
    if v == 0 {
        0
    } else {
        (u64::BITS - 1 - v.leading_zeros()) as i32
    }
}

/// Port of `ZSTD_format_e`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZSTD_format_e {
    #[default]
    ZSTD_f_zstd1,
    ZSTD_f_zstd1_magicless,
}

/// Port of `ZSTD_FrameType_e`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZSTD_FrameType_e {
    #[default]
    ZSTD_frame,
    ZSTD_skippableFrame,
}

/// Mirror of `ZSTD_FrameHeader` (upstream public struct).
///
/// For skippable frames, `frameContentSize` is the payload length and
/// `dictID` is the magic variant (0–15). The convenience functions
/// `ZSTD_getFrameContentSize` and `ZSTD_getDictID_fromFrame` both return
/// zero for these frames.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZSTD_FrameHeader {
    pub frameContentSize: u64,
    pub windowSize: u64,
    pub blockSizeMax: u32,
    pub frameType: ZSTD_FrameType_e,
    pub headerSize: u32,
    pub dictID: u32,
    pub checksumFlag: u32,
    pub _reserved1: u32,
    pub _reserved2: u32,
}

/// Upstream `ZSTD_NO_FORWARD_PROGRESS_MAX`.
pub const ZSTD_NO_FORWARD_PROGRESS_MAX: i32 = 16;

/// Port of `ZSTD_dStreamStage` (`zstd_decompress_internal.h:94`). The
/// streaming-decoder's ingest sub-stage, distinct from `ZSTD_dStage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZSTD_dStreamStage {
    #[default]
    zdss_init = 0,
    zdss_loadHeader = 1,
    zdss_read = 2,
    zdss_load = 3,
    zdss_flush = 4,
}

/// Port of `ZSTD_dictUses_e` (`zstd_decompress_internal.h:97`). Tracks
/// how long a dict remains bound to a DCtx: indefinitely, once, or
/// not at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZSTD_dictUses_e {
    ZSTD_use_indefinitely = -1,
    #[default]
    ZSTD_dont_use = 0,
    ZSTD_use_once = 1,
}

/// Port of `ZSTD_dStage` (`zstd_decompress_internal.h:89`). Lifecycle
/// state of the streaming DCtx; consumed by `ZSTD_nextInputType` /
/// `ZSTD_nextSrcSizeToDecompressWithInputSize` / `ZSTD_isSkipFrame`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZSTD_dStage {
    #[default]
    ZSTDds_getFrameHeaderSize = 0,
    ZSTDds_decodeFrameHeader = 1,
    ZSTDds_decodeBlockHeader = 2,
    ZSTDds_decompressBlock = 3,
    ZSTDds_decompressLastBlock = 4,
    ZSTDds_checkChecksum = 5,
    ZSTDds_decodeSkippableHeader = 6,
    ZSTDds_skipFrame = 7,
    ZSTDds_frameComplete = 8,
}

/// Port of `ZSTD_FRAMEHEADERSIZE_PREFIX` (`zstd.h:1257`). Minimum input
/// size required to query frame-header size: 5 for zstd1, 1 for the
/// magicless variant.
#[inline]
pub const fn ZSTD_FRAMEHEADERSIZE_PREFIX(format: ZSTD_format_e) -> usize {
    match format {
        ZSTD_format_e::ZSTD_f_zstd1 => 5,
        ZSTD_format_e::ZSTD_f_zstd1_magicless => 1,
    }
}

/// Port of `ZSTD_FRAMEHEADERSIZE_MIN` (`zstd.h:1258`). Minimum size of
/// a valid frame header: 6 bytes for zstd1 (4B magic + 1B FHD + 1B
/// window), 2 for magicless.
#[inline]
pub const fn ZSTD_FRAMEHEADERSIZE_MIN(format: ZSTD_format_e) -> usize {
    match format {
        ZSTD_format_e::ZSTD_f_zstd1 => 6,
        ZSTD_format_e::ZSTD_f_zstd1_magicless => 2,
    }
}

/// Port of `ZSTD_startingInputLength` / `ZSTD_FRAMEHEADERSIZE_PREFIX`.
/// Minimum bytes needed to read the frame-header's Frame Header
/// Descriptor (FHD) byte. For zstd1 this is 5 (4-byte magic + FHD);
/// for the magicless variant it's 1.
#[inline]
pub fn ZSTD_startingInputLength(format: ZSTD_format_e) -> usize {
    match format {
        ZSTD_format_e::ZSTD_f_zstd1 => ZSTD_FRAMEIDSIZE + 1,
        ZSTD_format_e::ZSTD_f_zstd1_magicless => 1,
    }
}

/// Port of `ZSTD_frameHeaderSize_internal` / `ZSTD_frameHeaderSize`.
/// Reads only the Frame Header Descriptor byte, returns the full
/// header size (inclusive of magic, FHD, window descriptor, dictID,
/// FCS).
pub fn ZSTD_frameHeaderSize_internal(src: &[u8], format: ZSTD_format_e) -> usize {
    let minInputSize = ZSTD_startingInputLength(format);
    if src.len() < minInputSize {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    let fhd = src[minInputSize - 1];
    let dictID = (fhd & 3) as usize;
    let singleSegment = ((fhd >> 5) & 1) as usize;
    let fcsId = (fhd >> 6) as usize;
    minInputSize
        + (1 - singleSegment)               // window descriptor byte (absent when singleSegment)
        + ZSTD_did_fieldSize[dictID]
        + ZSTD_fcs_fieldSize[fcsId]
        + (singleSegment & (fcsId == 0) as usize) // extra byte for FCS when singleSegment and fcsId==0
}

/// Port of `ZSTD_frameHeaderSize` (`zstd.h:1118`). `src.len()` must be
/// `>= ZSTD_FRAMEHEADERSIZE_PREFIX`.
/// Returns the size of the Frame Header (`ZSTD_SKIPPABLEHEADERSIZE` for
/// a skippable frame), or an error code (if `src` is too small). Always
/// assumes the default `ZSTD_f_zstd1` format — callers who need
/// magicless support should use `ZSTD_frameHeaderSize_internal` with an
/// explicit `format`.
pub fn ZSTD_frameHeaderSize(src: &[u8]) -> usize {
    if src.len() < ZSTD_FRAMEHEADERSIZE_PREFIX(ZSTD_format_e::ZSTD_f_zstd1) {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    if ZSTD_isSkippableFrame(src) != 0 {
        return ZSTD_SKIPPABLEHEADERSIZE; /* magic number + frame size */
    }
    ZSTD_frameHeaderSize_internal(src, ZSTD_format_e::ZSTD_f_zstd1)
}

/// Port of `ZSTD_getFrameHeader_advanced`. Returns:
///   - 0 on success; `zfh` is populated.
///   - >0 : `src` was too small; value is the needed byte count.
///   - ERR_isError(rc): malformed/unsupported header.
pub fn ZSTD_getFrameHeader_advanced(
    zfh: &mut ZSTD_FrameHeader,
    src: &[u8],
    format: ZSTD_format_e,
) -> usize {
    let srcSize = src.len();
    let minInputSize = ZSTD_startingInputLength(format);

    if srcSize < minInputSize {
        // Short-read handling: validate magic prefix if we have anything.
        if srcSize > 0 && format != ZSTD_format_e::ZSTD_f_zstd1_magicless {
            let toCopy = 4.min(srcSize);
            let mut hbuf = ZSTD_MAGICNUMBER.to_le_bytes();
            hbuf[..toCopy].copy_from_slice(&src[..toCopy]);
            if MEM_readLE32(&hbuf) != ZSTD_MAGICNUMBER {
                let mut hbuf2 = ZSTD_MAGIC_SKIPPABLE_START.to_le_bytes();
                hbuf2[..toCopy].copy_from_slice(&src[..toCopy]);
                if (MEM_readLE32(&hbuf2) & ZSTD_MAGIC_SKIPPABLE_MASK) != ZSTD_MAGIC_SKIPPABLE_START
                {
                    return ERROR(ErrorCode::PrefixUnknown);
                }
            }
        }
        return minInputSize;
    }

    *zfh = ZSTD_FrameHeader::default();

    if format != ZSTD_format_e::ZSTD_f_zstd1_magicless
        && MEM_readLE32(&src[..4]) != ZSTD_MAGICNUMBER
    {
        if (MEM_readLE32(&src[..4]) & ZSTD_MAGIC_SKIPPABLE_MASK) == ZSTD_MAGIC_SKIPPABLE_START {
            if srcSize < ZSTD_SKIPPABLEHEADERSIZE {
                return ZSTD_SKIPPABLEHEADERSIZE;
            }
            zfh.frameType = ZSTD_FrameType_e::ZSTD_skippableFrame;
            zfh.dictID = MEM_readLE32(&src[..4]) - ZSTD_MAGIC_SKIPPABLE_START;
            zfh.headerSize = ZSTD_SKIPPABLEHEADERSIZE as u32;
            zfh.frameContentSize =
                MEM_readLE32(&src[ZSTD_FRAMEIDSIZE..ZSTD_FRAMEIDSIZE + 4]) as u64;
            return 0;
        }
        return ERROR(ErrorCode::PrefixUnknown);
    }

    let fhsize = ZSTD_frameHeaderSize_internal(src, format);
    if crate::common::error::ERR_isError(fhsize) {
        return fhsize;
    }
    if srcSize < fhsize {
        return fhsize;
    }
    zfh.headerSize = fhsize as u32;

    let fhdByte = src[minInputSize - 1];
    let mut pos = minInputSize;
    let dictIDSizeCode = (fhdByte & 3) as u32;
    let checksumFlag = ((fhdByte >> 2) & 1) as u32;
    let singleSegment = ((fhdByte >> 5) & 1) as u32;
    let fcsID = (fhdByte >> 6) as u32;
    if (fhdByte & 0x08) != 0 {
        // Reserved bit must be zero.
        return ERROR(ErrorCode::FrameParameterUnsupported);
    }

    let mut windowSize: u64 = 0;
    let mut dictID: u32 = 0;
    let mut frameContentSize: u64 = ZSTD_CONTENTSIZE_UNKNOWN;

    if singleSegment == 0 {
        let wlByte = src[pos];
        pos += 1;
        let windowLog = ((wlByte >> 3) as u32) + ZSTD_WINDOWLOG_ABSOLUTEMIN;
        let winLogMax = if core::mem::size_of::<usize>() == 8 {
            ZSTD_WINDOWLOG_MAX_64
        } else {
            ZSTD_WINDOWLOG_MAX_32
        };
        if windowLog > winLogMax {
            return ERROR(ErrorCode::FrameParameterWindowTooLarge);
        }
        windowSize = 1u64 << windowLog;
        windowSize += (windowSize >> 3) * (wlByte & 7) as u64;
    }
    match dictIDSizeCode {
        0 => {}
        1 => {
            dictID = src[pos] as u32;
            pos += 1;
        }
        2 => {
            dictID = MEM_readLE16(&src[pos..pos + 2]) as u32;
            pos += 2;
        }
        _ => {
            // 3
            dictID = MEM_readLE32(&src[pos..pos + 4]);
            pos += 4;
        }
    }
    match fcsID {
        0 => {
            if singleSegment != 0 {
                frameContentSize = src[pos] as u64;
            }
        }
        1 => frameContentSize = MEM_readLE16(&src[pos..pos + 2]) as u64 + 256,
        2 => frameContentSize = MEM_readLE32(&src[pos..pos + 4]) as u64,
        _ => {
            frameContentSize = MEM_readLE64(&src[pos..pos + 8]);
            /* ZSTD_CONTENTSIZE_UNKNOWN and ZSTD_CONTENTSIZE_ERROR are not sizes */
            if frameContentSize >= ZSTD_CONTENTSIZE_ERROR {
                return ERROR(ErrorCode::CorruptionDetected);
            }
        }
    }
    if singleSegment != 0 {
        windowSize = frameContentSize;
    }

    zfh.frameType = ZSTD_FrameType_e::ZSTD_frame;
    zfh.frameContentSize = frameContentSize;
    zfh.windowSize = windowSize;
    zfh.blockSizeMax =
        windowSize.min(crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX as u64) as u32;
    zfh.dictID = dictID;
    zfh.checksumFlag = checksumFlag;
    0
}

/// Port of `ZSTD_getFrameHeader` (`zstd.h:1154`). Parses `src` as the
/// start of a default `ZSTD_f_zstd1` frame and populates `zfh`.
/// Returns 0 on success, a positive byte-count hint when `src` is
/// short, or an error code when the header is malformed. For
/// magicless callers use `ZSTD_getFrameHeader_advanced`.
pub fn ZSTD_getFrameHeader(zfh: &mut ZSTD_FrameHeader, src: &[u8]) -> usize {
    ZSTD_getFrameHeader_advanced(zfh, src, ZSTD_format_e::ZSTD_f_zstd1)
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;

    /// Hand-build a minimal valid zstd-format dictionary:
    /// 4-byte magic + 4-byte dictID + serialized HUF CTable + FSE OF/ML/LL + 3×u32 rep + raw content.
    /// Uses the compressor-side serializers so the test exercises the
    /// real writers; we verify the decoder-side parsers accept it.
    /// The content of the dictionary the context references (empty if none).
    fn dict_of(dctx: &ZSTD_DCtx) -> Vec<u8> {
        dctx.ddict
            .as_ref()
            .map(|d| crate::decompress::zstd_ddict::ZSTD_DDict_dictContent(d).to_vec())
            .unwrap_or_default()
    }

    /// Start a frame with the referenced dictionary, as the decoders do.
    fn begin_with_ref(dctx: &mut ZSTD_DCtx) {
        let d = dctx.ddict.clone();
        assert_eq!(ZSTD_decompressBegin_usingOptDDict(dctx, d.as_ref()), 0);
    }

    fn build_minimal_zstd_dict(dictID: u32, content: &[u8]) -> Vec<u8> {
        use crate::common::mem::MEM_writeLE32;
        use crate::compress::fse_compress::{
            FSE_buildCTable_wksp, FSE_normalizeCount, FSE_writeNCount,
        };
        use crate::compress::huf_compress::{
            HUF_buildCTable_wksp, HUF_writeCTable, HUF_CTABLE_WORKSPACE_SIZE_U32,
        };
        use crate::decompress::zstd_decompress_block::{
            LL_defaultNorm, LL_defaultNormLog, ML_defaultNorm, ML_defaultNormLog, MaxLL, MaxML,
            MaxOff, OF_defaultNorm, OF_defaultNormLog,
        };

        let mut out = Vec::new();
        // Magic + dictID.
        let mut magic_bytes = [0u8; 4];
        MEM_writeLE32(&mut magic_bytes, ZSTD_MAGICNUMBER_DICTIONARY);
        out.extend_from_slice(&magic_bytes);
        let mut id_bytes = [0u8; 4];
        MEM_writeLE32(&mut id_bytes, dictID);
        out.extend_from_slice(&id_bytes);

        // HUF CTable — seed from content bytes so writeCTable has real weights.
        let mut count = [0u32; 256];
        for &b in content.iter() {
            count[b as usize] += 1;
        }
        // Pad single-symbol content to avoid degenerate table.
        for (i, c) in count.iter_mut().enumerate().take(16) {
            if *c == 0 {
                *c = 1;
                let _ = i;
            }
        }
        let maxSymbolValue = count
            .iter()
            .enumerate()
            .rposition(|(_, &c)| c > 0)
            .unwrap_or(0) as u32;
        let totalCount: usize = count.iter().sum::<u32>() as usize;
        let tableLog =
            crate::compress::huf_compress::HUF_optimalTableLog(11, totalCount, maxSymbolValue);
        let mut ct = vec![crate::compress::huf_compress::HUF_CElt::default(); 257];
        let mut wksp = vec![0u32; HUF_CTABLE_WORKSPACE_SIZE_U32];
        FSE_buildCTable_wksp(
            &mut [0u32; 512], // dummy to avoid unused import
            &[0i16; 1],
            0,
            5,
            &mut [0u8; 1024],
        );
        let _ = HUF_buildCTable_wksp(&mut ct, &count, maxSymbolValue, tableLog, &mut wksp);
        let mut huf_hdr = vec![0u8; 512];
        let w = HUF_writeCTable(&mut huf_hdr, &ct, maxSymbolValue, tableLog);
        assert!(!crate::common::error::ERR_isError(w));
        out.extend_from_slice(&huf_hdr[..w]);

        // FSE OF/ML/LL tables using default distributions.
        let mut fse_buf = vec![0u8; 256];
        // OF
        let w = FSE_writeNCount(&mut fse_buf, &OF_defaultNorm, MaxOff, OF_defaultNormLog);
        assert!(!crate::common::error::ERR_isError(w));
        out.extend_from_slice(&fse_buf[..w]);
        // ML
        let w = FSE_writeNCount(&mut fse_buf, &ML_defaultNorm, MaxML, ML_defaultNormLog);
        assert!(!crate::common::error::ERR_isError(w));
        out.extend_from_slice(&fse_buf[..w]);
        // LL
        let w = FSE_writeNCount(&mut fse_buf, &LL_defaultNorm, MaxLL, LL_defaultNormLog);
        assert!(!crate::common::error::ERR_isError(w));
        out.extend_from_slice(&fse_buf[..w]);
        // Silence unused-import warnings.
        let _ = FSE_normalizeCount;

        // 3 × rep values — upstream requires nonzero and strictly
        // smaller than the content size.
        assert!(content.len() > 1);
        let safe = ((content.len() as u32) - 1).clamp(1, 8);
        for r in [safe, safe.saturating_sub(1).max(1), 1u32] {
            let mut rb = [0u8; 4];
            MEM_writeLE32(&mut rb, r);
            out.extend_from_slice(&rb);
        }

        // Raw content.
        out.extend_from_slice(content);
        out
    }

    #[test]
    fn insertDictionary_roundtrips_magic_prefix_dict() {
        // Build a real zstd-format dict with a known dictID + raw
        // content. Call `ZSTD_decompress_insertDictionary` and verify:
        //   - dictID parsed from bytes 4..8 lands on dctx.dictID
        //   - stream_dict holds the raw content portion
        //   - litEntropy + fseEntropy flags turn on
        use crate::decompress::zstd_decompress_block::ZSTD_DCtx;
        let content = b"zstd-dict-content-bytes-for-compression-context";
        let dict = build_minimal_zstd_dict(0x1234_5678, content);

        let mut dctx = ZSTD_DCtx::new();
        let rc = ZSTD_decompress_insertDictionary(&mut dctx, &dict);
        assert!(
            !crate::common::error::ERR_isError(rc),
            "insertDictionary failed: {}",
            crate::common::error::ERR_getErrorName(rc)
        );
        assert_eq!(dctx.dictID, 0x1234_5678);
        assert_eq!(dctx.stream_dict, content);
        assert_eq!(dctx.litEntropy, 1);
        assert_eq!(dctx.fseEntropy, 1);
    }

    #[test]
    fn insertDictionary_accepts_repcode_equal_to_content_size() {
        use crate::common::mem::MEM_writeLE32;
        use crate::decompress::zstd_decompress_block::ZSTD_DCtx;

        let content = b"12345678";
        let mut dict = build_minimal_zstd_dict(0x1020_3040, content);
        let rep_pos = dict.len() - content.len() - 12;
        MEM_writeLE32(&mut dict[rep_pos..rep_pos + 4], content.len() as u32);

        let mut dctx = ZSTD_DCtx::new();
        let rc = ZSTD_decompress_insertDictionary(&mut dctx, &dict);

        assert!(
            !crate::common::error::ERR_isError(rc),
            "repcode equal to content size must be accepted: {}",
            crate::common::error::ERR_getErrorName(rc)
        );
        assert_eq!(dctx.ddict_rep[0], content.len() as u32);
        assert_eq!(dctx.stream_dict, content);
    }

    #[test]
    fn insertDictionary_raw_content_stashes_bytes() {
        // Dict with no magic prefix → raw content path.
        use crate::decompress::zstd_decompress_block::ZSTD_DCtx;
        let raw = b"this is not a zstd dict, just arbitrary bytes";
        let mut dctx = ZSTD_DCtx::new();
        let rc = ZSTD_decompress_insertDictionary(&mut dctx, raw);
        assert!(!crate::common::error::ERR_isError(rc));
        assert_eq!(dctx.dictID, 0);
        assert_eq!(dctx.stream_dict, raw);
    }

    #[test]
    fn zstd_sizeof_dctx_includes_owned_tables() {
        use crate::decompress::zstd_decompress_block::ZSTD_DCtx;
        let dctx = ZSTD_DCtx::new();
        let sz = ZSTD_sizeof_DCtx(&dctx);
        // Must include at least the seq DTables (3 × ~4 KB for LL/OF/ML default).
        assert!(sz > 4096, "sizeof_DCtx unexpectedly small: {sz}");
        // DStream alias is the same.
        assert_eq!(ZSTD_sizeof_DStream(&dctx), sz);
    }

    #[test]
    fn zstd_sizeof_dctx_counts_owned_ddict_slots_only() {
        use crate::decompress::zstd_ddict::{ZSTD_DDict, ZSTD_createDDict};
        let mut dctx = ZSTD_DCtx::new();
        let mode = ZSTD_dParameter::ZSTD_d_refMultipleDDicts;
        assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, mode, 1), 0);
        let before = ZSTD_sizeof_DCtx(&dctx);
        let dict = ZSTD_createDDict(b"shared dictionary").unwrap();
        assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &dict), 0);
        let slots = dctx.ddictSet.as_ref().unwrap().ddictPtrTable.capacity();
        assert_eq!(
            ZSTD_sizeof_DStream(&dctx),
            before + slots * core::mem::size_of::<Option<ZSTD_DDict>>()
        );
        assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, mode, 0), 0);
        assert_eq!(ZSTD_sizeof_DCtx(&dctx), before);
    }

    #[test]
    fn zstd_sizeof_dctx_grows_when_dict_loaded() {
        // Loading a 4 KB dict must bump the reported size by >= the
        // dict's capacity — otherwise callers that size allocation
        // pools from this helper will under-provision.
        use crate::decompress::zstd_decompress_block::ZSTD_DCtx;
        let mut dctx = ZSTD_DCtx::new();
        let before = ZSTD_sizeof_DCtx(&dctx);
        let dict = vec![0xABu8; 4096];
        ZSTD_DCtx_loadDictionary(&mut dctx, &dict);
        let after = ZSTD_sizeof_DCtx(&dctx);
        assert!(
            after >= before + dict.len(),
            "sizeof_DCtx did not reflect loaded dict: before={before} after={after}"
        );
    }

    #[test]
    fn zstd_dParam_getBounds_windowLogMax_range() {
        // Upstream: [ZSTD_WINDOWLOG_ABSOLUTEMIN, ZSTD_WINDOWLOG_MAX].
        // That's [10, 31] on 64-bit and [10, 30] on 32-bit — NOT the
        // 27-byte `ZSTD_WINDOWLOG_LIMIT_DEFAULT` which is merely the
        // streaming-decoder's default cap, not the absolute bound.
        let b = ZSTD_dParam_getBounds(ZSTD_dParameter::ZSTD_d_windowLogMax);
        assert_eq!(b.error, 0);
        let expected_upper = if crate::common::mem::MEM_32bits() != 0 {
            30
        } else {
            31
        };
        assert_eq!((b.lowerBound, b.upperBound), (10, expected_upper));
    }

    #[test]
    fn fresh_DCtx_getParameter_windowLogMax_returns_LIMIT_DEFAULT() {
        // Upstream (zstd_decompress.c:244) initializes `maxWindowSize`
        // to `(1 << ZSTD_WINDOWLOG_LIMIT_DEFAULT) + 1`; `getParameter`
        // therefore returns 27 on a fresh DCtx. Previously Rust port
        // returned 0 — diverged from C-compat callers that use
        // getParameter to decide whether to override the cap.
        let dctx = ZSTD_DCtx::default();
        let mut got = -999i32;
        ZSTD_DCtx_getParameter(&dctx, ZSTD_dParameter::ZSTD_d_windowLogMax, &mut got);
        assert_eq!(got, ZSTD_WINDOWLOG_LIMIT_DEFAULT as i32);
    }

    #[test]
    fn DCtx_setParameter_windowLogMax_maps_zero_to_LIMIT_DEFAULT() {
        // Upstream contract: `ZSTD_DCtx_setParameter(d_windowLogMax, 0)`
        // substitutes `ZSTD_WINDOWLOG_LIMIT_DEFAULT` (27) before
        // bounds-checking and storing. C callers rely on this — 0 is
        // the documented way to request "default cap".
        let mut dctx = ZSTD_DCtx::default();
        let rc = ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_windowLogMax, 0);
        assert_eq!(rc, 0);
        let mut got = -1i32;
        ZSTD_DCtx_getParameter(&dctx, ZSTD_dParameter::ZSTD_d_windowLogMax, &mut got);
        assert_eq!(got, 27);
    }

    #[test]
    fn DCtx_setParameter_windowLogMax_rejects_out_of_range() {
        // Previously stored any value unchecked — now must emit
        // `ParameterOutOfBound` to match upstream CHECK_DBOUNDS.
        use crate::common::error::{ERR_getErrorCode, ERR_isError};
        let mut dctx = ZSTD_DCtx::default();
        for oor in [-1, 9, 40, 100] {
            let rc = ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_windowLogMax, oor);
            assert!(ERR_isError(rc), "expected error for value={oor}");
            assert_eq!(ERR_getErrorCode(rc), ErrorCode::ParameterOutOfBound);
        }
    }

    #[test]
    fn dParam_bounds_accept_windowLog_at_upper_edge_via_setMaxWindowSize() {
        // Regression: previously `ZSTD_dParam_getBounds` reported the
        // LIMIT_DEFAULT (27) as the upper bound, rejecting any attempt
        // to permit a window larger than 128 MB. Upstream's bound is
        // the absolute WINDOWLOG_MAX — callers legitimately need to
        // raise the cap for oversized frames. Pinning both edges:
        //   - 1 << ABSOLUTEMIN (10) must be accepted
        //   - 1 << MAX (31 on 64-bit / 30 on 32-bit) must be accepted
        //   - 1 << (MAX+1) would overflow on 32-bit and exceeds
        //     usize on most build configs, so the upper-edge accept
        //     is the tightest usable pin.
        let mut dctx = ZSTD_DCtx::default();
        let min_size = 1usize << 10;
        assert_eq!(ZSTD_DCtx_setMaxWindowSize(&mut dctx, min_size), 0);
        let upper = if crate::common::mem::MEM_32bits() != 0 {
            30
        } else {
            31
        };
        let max_size = 1usize << upper;
        assert_eq!(ZSTD_DCtx_setMaxWindowSize(&mut dctx, max_size), 0);
    }

    #[test]
    fn zstd_dstream_buffer_sizes_nonzero() {
        assert!(ZSTD_DStreamInSize() > 0);
        assert!(ZSTD_DStreamOutSize() > 0);
    }

    #[test]
    fn zstd_dctx_setParameter_windowLogMax_roundtrips() {
        use crate::decompress::zstd_decompress_block::ZSTD_DCtx;
        let mut dctx = ZSTD_DCtx::new();
        let rc = ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_windowLogMax, 20);
        assert_eq!(rc, 0);
        let mut v = 0i32;
        ZSTD_DCtx_getParameter(&dctx, ZSTD_dParameter::ZSTD_d_windowLogMax, &mut v);
        assert_eq!(v, 20);
    }

    #[test]
    fn zstd_dctx_reset_clears_streaming_state() {
        use crate::decompress::zstd_decompress_block::ZSTD_DCtx;
        let mut dctx = ZSTD_DCtx::new();
        dctx.streamStage = ZSTD_dStreamStage::zdss_load;
        dctx.noForwardProgress = 2;
        ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_session_only);
        assert_eq!(dctx.streamStage, ZSTD_dStreamStage::zdss_init);
        assert_eq!(dctx.noForwardProgress, 0);
    }

    #[test]
    fn zstd_estimate_dctx_size_positive() {
        let s = ZSTD_estimateDCtxSize();
        assert!(s > 0);
        // Streaming needs more than DCtx alone.
        assert!(ZSTD_estimateDStreamSize(1 << 17) > s);
    }

    #[test]
    fn zstd_estimate_dstream_size_from_frame_reflects_window() {
        // A small-window frame (level 1 on small input) should need
        // less than a maxed-out 128 KB window estimate.
        let src: Vec<u8> = b"small src for small window".to_vec();
        let mut dst = vec![0u8; 256];
        let n = crate::compress::zstd_compress::ZSTD_compress(&mut dst, &src, 1);
        dst.truncate(n);
        let from_frame = ZSTD_estimateDStreamSize_fromFrame(&dst);
        // Bogus input mirrors upstream: return the parse error.
        let err = ZSTD_estimateDStreamSize_fromFrame(&[0xFF, 0xFF, 0xFF, 0xFF]);
        assert!(from_frame > 0);
        assert!(crate::common::error::ERR_isError(err));
    }

    #[test]
    fn estimateDStreamSize_fromFrame_rejects_single_segment_window_above_max() {
        use crate::common::error::{ERR_getErrorCode, ERR_isError};

        let mut src = Vec::new();
        src.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
        src.push(0xE0); // singleSegment=1, fcsID=3, no dict/checksum
        src.extend_from_slice(&(1u64 << 40).to_le_bytes());

        let rc = ZSTD_estimateDStreamSize_fromFrame(&src);
        assert!(ERR_isError(rc));
        assert_eq!(
            ERR_getErrorCode(rc),
            ErrorCode::FrameParameterWindowTooLarge
        );
    }

    #[test]
    fn zstd_decompressBlock_roundtrips_a_compressed_block_body() {
        use crate::decompress::zstd_decompress_block::{
            blockProperties_t, blockType_e, ZSTD_DCtx, ZSTD_blockHeaderSize, ZSTD_getcBlockSize,
        };
        // Produce a single compressed block via our compressor, then
        // decode just its body (no frame header) through the public
        // ZSTD_decompressBlock entry point.
        let src: Vec<u8> = b"hello block api. "
            .iter()
            .cycle()
            .take(200)
            .copied()
            .collect();

        // Compress the whole thing as a frame, then extract the
        // compressed block body by parsing the frame header manually.
        let mut frame = vec![0u8; 1024];
        let n = crate::compress::zstd_compress::ZSTD_compress(&mut frame, &src, 1);
        frame.truncate(n);

        // Parse frame header.
        let mut zfh = super::ZSTD_FrameHeader::default();
        let rc = super::ZSTD_getFrameHeader(&mut zfh, &frame);
        assert_eq!(rc, 0);
        let body_start = zfh.headerSize as usize;

        // Parse block header.
        let mut bp = blockProperties_t {
            blockType: blockType_e::bt_raw,
            lastBlock: 0,
            origSize: 0,
        };
        let body_size = ZSTD_getcBlockSize(&frame[body_start..], &mut bp);

        // Only test when block is actually compressed (not raw/RLE).
        if bp.blockType == blockType_e::bt_compressed {
            let body = &frame
                [body_start + ZSTD_blockHeaderSize..body_start + ZSTD_blockHeaderSize + body_size];
            let mut dctx = ZSTD_DCtx::new();
            dctx.isFrameDecompression = 1;
            let mut out = vec![0u8; src.len() + 64];
            let d = ZSTD_decompressBlock(&mut dctx, &mut out, body);
            assert!(!crate::common::error::ERR_isError(d));
            assert_eq!(&out[..d], &src[..]);
            assert_eq!(dctx.isFrameDecompression, 0);
            assert_eq!(dctx.prefixStart, Some(out.as_ptr() as usize));
            assert_eq!(dctx.previousDstEnd, Some(out.as_ptr() as usize + d));
        }
    }

    #[test]
    fn decompressBlock_rotates_continuity_between_dst_buffers() {
        use crate::decompress::zstd_decompress_block::{
            blockProperties_t, blockType_e, ZSTD_DCtx, ZSTD_blockHeaderSize, ZSTD_getcBlockSize,
        };

        let src: Vec<u8> = b"standalone block continuity "
            .iter()
            .cycle()
            .take(256)
            .copied()
            .collect();
        let mut frame = vec![0u8; 1024];
        let n = crate::compress::zstd_compress::ZSTD_compress(&mut frame, &src, 1);
        assert!(!crate::common::error::ERR_isError(n));
        frame.truncate(n);

        let mut zfh = super::ZSTD_FrameHeader::default();
        assert_eq!(super::ZSTD_getFrameHeader(&mut zfh, &frame), 0);
        let body_start = zfh.headerSize as usize;
        let mut bp = blockProperties_t {
            blockType: blockType_e::bt_raw,
            lastBlock: 0,
            origSize: 0,
        };
        let body_size = ZSTD_getcBlockSize(&frame[body_start..], &mut bp);
        assert_eq!(bp.blockType, blockType_e::bt_compressed);
        let body = &frame
            [body_start + ZSTD_blockHeaderSize..body_start + ZSTD_blockHeaderSize + body_size];

        let mut dctx = ZSTD_DCtx::new();
        let mut first = vec![0u8; src.len() + 64];
        let decoded = ZSTD_decompressBlock(&mut dctx, &mut first, body);
        assert!(!crate::common::error::ERR_isError(decoded));
        let first_end = first.as_ptr() as usize + decoded;
        assert_eq!(dctx.previousDstEnd, Some(first_end));

        let mut second = vec![0u8; src.len() + 64];
        let decoded = ZSTD_decompressBlock(&mut dctx, &mut second, body);
        assert!(!crate::common::error::ERR_isError(decoded));
        assert_eq!(dctx.dictEnd, Some(first_end));
        assert_eq!(dctx.prefixStart, Some(second.as_ptr() as usize));
        assert_eq!(
            dctx.previousDstEnd,
            Some(second.as_ptr() as usize + decoded)
        );
    }

    #[test]
    fn decompressBlock_updates_previous_dst_end_after_zero_output() {
        use crate::decompress::zstd_decompress_block::ZSTD_DCtx;

        let mut dctx = ZSTD_DCtx::new();
        let previous = vec![0u8; 8];
        dctx.prefixStart = Some(previous.as_ptr() as usize);
        dctx.previousDstEnd = Some(previous.as_ptr() as usize + previous.len());

        let mut dst = vec![0u8; 16];
        let decoded = ZSTD_decompressBlock(&mut dctx, &mut dst, &[0, 0]);
        assert!(
            !crate::common::error::ERR_isError(decoded),
            "decompressBlock failed: {}",
            crate::common::error::ERR_getErrorName(decoded)
        );
        assert_eq!(decoded, 0);
        assert_eq!(dctx.prefixStart, Some(dst.as_ptr() as usize));
        assert_eq!(dctx.previousDstEnd, Some(dst.as_ptr() as usize));
    }

    #[test]
    fn windowlog_and_contentsize_constants_match_upstream() {
        // Pin the remaining format-level constants.
        assert_eq!(ZSTD_WINDOWLOG_ABSOLUTEMIN, 10);
        assert_eq!(ZSTD_WINDOWLOG_MAX_64, 31);
        assert_eq!(ZSTD_WINDOWLOG_MAX_32, 30);
        // Content-size sentinels: UNKNOWN = -1 (u64::MAX),
        // ERROR = -2 (u64::MAX - 1). Ordering matters so the
        // `ret >= ZSTD_CONTENTSIZE_ERROR` check in
        // `ZSTD_getDecompressedSize` covers both sentinels.
        assert_eq!(ZSTD_CONTENTSIZE_UNKNOWN, u64::MAX);
        assert_eq!(ZSTD_CONTENTSIZE_ERROR, u64::MAX - 1);
        // UNKNOWN is strictly greater than ERROR — the ordering is
        // what lets callers collapse both sentinels with a single
        // `ret >= ZSTD_CONTENTSIZE_ERROR` check.
        assert_eq!(ZSTD_CONTENTSIZE_UNKNOWN - ZSTD_CONTENTSIZE_ERROR, 1);
    }

    #[test]
    fn frame_format_magic_and_size_constants_match_spec() {
        // Pin the format-level constants that must match the
        // Zstandard format specification byte-for-byte for cross-
        // compatibility with upstream and with the file format.
        assert_eq!(ZSTD_MAGICNUMBER, 0xFD2FB528);
        assert_eq!(ZSTD_MAGIC_DICTIONARY, 0xEC30A437);
        assert_eq!(ZSTD_MAGIC_SKIPPABLE_START, 0x184D2A50);
        assert_eq!(ZSTD_MAGIC_SKIPPABLE_MASK, 0xFFFFFFF0);
        assert_eq!(ZSTD_FRAMEIDSIZE, 4);
        assert_eq!(ZSTD_SKIPPABLEHEADERSIZE, 8);
        // And the skippable mask + start must cover exactly the
        // 16 valid skippable magics (variants 0..=15).
        for v in 0u32..=15 {
            let magic = ZSTD_MAGIC_SKIPPABLE_START | v;
            assert_eq!(
                magic & ZSTD_MAGIC_SKIPPABLE_MASK,
                ZSTD_MAGIC_SKIPPABLE_START
            );
        }
    }

    #[test]
    fn zstd_isFrame_detects_regular_and_skippable() {
        // Regular frame magic.
        let regular = ZSTD_MAGICNUMBER.to_le_bytes();
        assert_eq!(ZSTD_isFrame(&regular), 1);
        // Skippable frame magic variant 0.
        let skippable = ZSTD_MAGIC_SKIPPABLE_START.to_le_bytes();
        assert_eq!(ZSTD_isFrame(&skippable), 1);
        // Skippable variant 15 (bit 3-0 can be 0..=15).
        let skippable15 = (ZSTD_MAGIC_SKIPPABLE_START | 0x0F).to_le_bytes();
        assert_eq!(ZSTD_isFrame(&skippable15), 1);
        // Garbage.
        assert_eq!(ZSTD_isFrame(&[0xDE, 0xAD, 0xBE, 0xEF]), 0);
        // Too short.
        assert_eq!(ZSTD_isFrame(&[0xFD, 0x2F]), 0);
        assert_eq!(ZSTD_isFrame(&[]), 0);
    }

    #[test]
    fn zstd_isSkippableFrame_rejects_regular_frame() {
        let regular = ZSTD_MAGICNUMBER.to_le_bytes();
        assert_eq!(ZSTD_isSkippableFrame(&regular), 0);
        let skippable = (ZSTD_MAGIC_SKIPPABLE_START | 0x05).to_le_bytes();
        assert_eq!(ZSTD_isSkippableFrame(&skippable), 1);
    }

    #[test]
    fn zstd_isFrame_rejects_dictionary_magic() {
        // The `ZSTD_MAGIC_DICTIONARY` prefix (0xEC30A437) identifies a
        // zstd dictionary file, NOT a compressed frame. `ZSTD_isFrame`
        // must return 0 — otherwise callers that sniff input type
        // would treat a dict as decompressible.
        let dict_magic = ZSTD_MAGIC_DICTIONARY.to_le_bytes();
        assert_eq!(ZSTD_isFrame(&dict_magic), 0);
        // Same magic but padded — still not a frame.
        let mut padded = dict_magic.to_vec();
        padded.extend_from_slice(&[0u8; 4]);
        assert_eq!(ZSTD_isFrame(&padded), 0);
    }

    #[test]
    fn zstd_isSkippableFrame_rejects_dictionary_magic() {
        // Symmetric with `zstd_isFrame_rejects_dictionary_magic`.
        // Dict magic 0xEC30A437 also isn't a skippable frame.
        let dict_magic = ZSTD_MAGIC_DICTIONARY.to_le_bytes();
        assert_eq!(ZSTD_isSkippableFrame(&dict_magic), 0);
    }

    #[test]
    fn zstd_isSkippableFrame_accepts_all_16_variants() {
        // Upstream spec allows skippable magics from
        // ZSTD_MAGIC_SKIPPABLE_START (0x184D2A50) to
        // ZSTD_MAGIC_SKIPPABLE_START + 15 (0x184D2A5F). Verify
        // every variant registers as a skippable frame.
        for v in 0u32..=15 {
            let magic = (ZSTD_MAGIC_SKIPPABLE_START + v).to_le_bytes();
            assert_eq!(
                ZSTD_isSkippableFrame(&magic),
                1,
                "variant {v} didn't register as skippable"
            );
        }
        // Variant 16 wraps into non-skippable territory (0x184D2A60).
        let invalid = (ZSTD_MAGIC_SKIPPABLE_START + 16).to_le_bytes();
        assert_eq!(ZSTD_isSkippableFrame(&invalid), 0);
    }

    #[test]
    fn zstd_isSkippableFrame_rejects_short_src_safely() {
        // Safety: sub-4-byte inputs must return 0 without panicking
        // on OOB slicing. Symmetric with `ZSTD_isFrame`'s coverage.
        assert_eq!(ZSTD_isSkippableFrame(&[]), 0);
        assert_eq!(ZSTD_isSkippableFrame(&[0x50]), 0);
        assert_eq!(ZSTD_isSkippableFrame(&[0x50, 0x2A, 0x4D]), 0);
    }

    #[test]
    fn zstd_getDictID_fromFrame_returns_zero_when_absent() {
        // Compress a small payload without a dict → FHD has no dictID.
        let src: Vec<u8> = b"hello world".to_vec();
        let mut dst = vec![0u8; 128];
        let n = crate::compress::zstd_compress::ZSTD_compress(&mut dst, &src, 1);
        dst.truncate(n);
        assert_eq!(ZSTD_getDictID_fromFrame(&dst), 0);
    }

    #[test]
    fn copyRawBlock_and_setRleBlock_cover_happy_and_dst_too_small_paths() {
        // copyRawBlock: byte-for-byte copy + DstSizeTooSmall.
        let src = b"hello-raw";
        let mut dst = [0u8; 16];
        let n = ZSTD_copyRawBlock(&mut dst, src);
        assert_eq!(n, src.len());
        assert_eq!(&dst[..n], src);

        let mut tiny = [0u8; 4];
        assert!(crate::common::error::ERR_isError(ZSTD_copyRawBlock(
            &mut tiny, src
        )));

        // setRleBlock: fill N copies of a byte + DstSizeTooSmall.
        let mut buf = vec![0u8; 32];
        let rle_n = ZSTD_setRleBlock(&mut buf, 0xAB, 10);
        assert_eq!(rle_n, 10);
        assert!(buf[..10].iter().all(|&b| b == 0xAB));
        // Bytes past regenSize must not have been touched.
        assert!(buf[10..].iter().all(|&b| b == 0));

        let mut short = [0u8; 4];
        assert!(crate::common::error::ERR_isError(ZSTD_setRleBlock(
            &mut short, 0xCD, 10
        )));
    }

    #[test]
    fn findFrameCompressedSize_matches_compressor_output_for_multi_block() {
        // Compress a 200 KB payload → guaranteed multi-block frame
        // (> 128 KB block boundary). `ZSTD_findFrameCompressedSize`
        // must report exactly the compressed byte count, not include
        // trailing garbage or under-report.
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};
        let src: Vec<u8> = b"multi-block frame-size probe. "
            .iter()
            .cycle()
            .take(200_000)
            .copied()
            .collect();
        let bound = ZSTD_compressBound(src.len());
        let mut dst = vec![0u8; bound];
        let n = ZSTD_compress(&mut dst, &src, 1);
        assert!(!crate::common::error::ERR_isError(n));

        // Append trailing garbage to ensure the helper reports the
        // real frame size, not just dst.len().
        let mut with_trailer = dst[..n].to_vec();
        with_trailer.extend_from_slice(&[0xFFu8; 64]);
        let reported = ZSTD_findFrameCompressedSize(&with_trailer);
        assert!(!crate::common::error::ERR_isError(reported));
        assert_eq!(reported, n);
    }

    #[test]
    fn findFrameSizeInfo_reports_skippable_frame_with_zero_decompressed_bound() {
        // For a skippable frame, the returned info must be:
        //   nbBlocks = 0
        //   compressedSize = 8 + user_data_len
        //   decompressedBound = 0
        // This shape lets callers (`decompressBound`, CLI frame-walk)
        // skip past the skippable region without attempting to
        // allocate space for its "content".
        let user_data_len: u32 = 10;
        let mut src = Vec::new();
        src.extend_from_slice(&ZSTD_MAGIC_SKIPPABLE_START.to_le_bytes());
        src.extend_from_slice(&user_data_len.to_le_bytes());
        src.extend(core::iter::repeat_n(0u8, user_data_len as usize));

        let info = ZSTD_findFrameSizeInfo(&src, ZSTD_format_e::ZSTD_f_zstd1);
        assert_eq!(info.nbBlocks, 0);
        assert_eq!(info.compressedSize, 8 + user_data_len as usize);
        assert_eq!(info.decompressedBound, 0);
    }

    #[test]
    fn decompressBound_all_skippable_frames_returns_zero() {
        // Sibling of `findDecompressedSize_all_skippable_frames_returns_zero`:
        // `ZSTD_decompressBound` must also report 0 when all input
        // frames are skippable (they don't contribute to the output
        // stream).
        let mut src = Vec::new();
        for &user_data_len in &[5u32, 12] {
            src.extend_from_slice(&ZSTD_MAGIC_SKIPPABLE_START.to_le_bytes());
            src.extend_from_slice(&user_data_len.to_le_bytes());
            src.extend(core::iter::repeat_n(0u8, user_data_len as usize));
        }
        assert_eq!(ZSTD_decompressBound(&src), 0);
    }

    #[test]
    fn findDecompressedSize_all_skippable_frames_returns_zero() {
        // Stream of two back-to-back skippable frames with no regular
        // frames. `ZSTD_findDecompressedSize` must return 0 since
        // skippable frames contribute nothing to the decompressed
        // output stream.
        let mut src = Vec::new();
        for &user_data_len in &[5u32, 12] {
            src.extend_from_slice(&ZSTD_MAGIC_SKIPPABLE_START.to_le_bytes());
            src.extend_from_slice(&user_data_len.to_le_bytes());
            src.extend(core::iter::repeat_n(0u8, user_data_len as usize));
        }
        assert_eq!(ZSTD_findDecompressedSize(&src), 0);
    }

    #[test]
    fn findDecompressedSize_returns_UNKNOWN_when_any_frame_lacks_fcs() {
        // Contract: `ZSTD_findDecompressedSize` must return
        // CONTENTSIZE_UNKNOWN if any frame in the stream lacks a
        // declared FCS — NOT a silent garbage value. Callers rely
        // on this sentinel to decide whether to pre-allocate.
        let raw = make_raw_hello_frame();

        // Build a frame with singleSegment=0 and fcsID=0 → FCS absent.
        let mut no_fcs = Vec::new();
        no_fcs.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
        no_fcs.push(0x00); // FHD
        no_fcs.push(0x20); // wlByte → windowLog=14
                           // Single raw block: lastBlock=1, bt_raw=0, cSize=3.
        no_fcs.push(((3u32 << 3) | 1) as u8);
        no_fcs.push(0);
        no_fcs.push(0);
        no_fcs.extend_from_slice(b"abc");

        // Stream = raw(FCS=5) + no_fcs_frame. Total must be UNKNOWN
        // because one frame doesn't declare its size.
        let mut stream = raw;
        stream.extend_from_slice(&no_fcs);
        assert_eq!(ZSTD_findDecompressedSize(&stream), ZSTD_CONTENTSIZE_UNKNOWN);
    }

    #[test]
    fn getFrameContentSize_reports_compressed_payload_size_across_fcs_encodings() {
        // `ZSTD_getFrameContentSize` should return the declared
        // decompressed size verbatim across all FCS-code sizes
        // (upstream encodes 1/2/4/8 bytes depending on magnitude).
        // Pin each of the four size regimes the encoder selects.
        let sizes: &[u64] = &[
            1,             // singleSegment=1, fcsCode=0 → 1-byte FCS
            300,           // fcsCode=1 → 2-byte FCS (stored - 256)
            100_000,       // fcsCode=2 → 4-byte FCS
            0x1_0000_0000, // fcsCode=3 → 8-byte FCS
        ];
        for &sz in sizes {
            // For sizes > 128 KB we can't realistically compress and
            // verify, but the header still must declare the FCS —
            // so synthesize a frame directly via ZSTD_writeFrameHeader.
            use crate::compress::zstd_compress::{
                ZSTD_FrameParameters, ZSTD_writeFrameHeader, ZSTD_FRAMEHEADERSIZE_MAX,
            };
            use crate::decompress::zstd_decompress::ZSTD_WINDOWLOG_ABSOLUTEMIN;
            let fp = ZSTD_FrameParameters {
                contentSizeFlag: 1,
                checksumFlag: 0,
                noDictIDFlag: 1,
            };
            let mut hdr = vec![0u8; ZSTD_FRAMEHEADERSIZE_MAX];
            let n = ZSTD_writeFrameHeader(&mut hdr, &fp, ZSTD_WINDOWLOG_ABSOLUTEMIN + 10, sz, 0);
            assert!(!crate::common::error::ERR_isError(n));
            hdr.truncate(n);
            assert_eq!(
                ZSTD_getFrameContentSize(&hdr),
                sz,
                "FCS roundtrip failed for size={sz}",
            );
        }
    }

    #[test]
    fn findDecompressedSize_sums_multiple_concatenated_frames() {
        // Multi-frame streams: `ZSTD_findDecompressedSize` should
        // return the sum of every frame's FCS, treating skippable
        // frames as contributing zero. Pin against three concatenated
        // regular frames of distinct sizes.
        let parts: &[&[u8]] = &[
            b"alpha".as_ref(),
            b"longer-part-here".as_ref(),
            b"c".as_ref(),
        ];
        let expected_total: u64 = parts.iter().map(|p| p.len() as u64).sum();

        let mut stream = Vec::new();
        for part in parts {
            let mut buf = vec![0u8; 256];
            let n = crate::compress::zstd_compress::ZSTD_compress(&mut buf, part, 3);
            assert!(!crate::common::error::ERR_isError(n));
            stream.extend_from_slice(&buf[..n]);
        }
        assert_eq!(ZSTD_findDecompressedSize(&stream), expected_total);

        // Insert a skippable frame in the middle — doesn't contribute
        // to the decompressed-size sum.
        let mut stream_with_skip = Vec::new();
        {
            let mut buf = vec![0u8; 256];
            let n = crate::compress::zstd_compress::ZSTD_compress(&mut buf, parts[0], 3);
            stream_with_skip.extend_from_slice(&buf[..n]);
        }
        stream_with_skip.extend_from_slice(&ZSTD_MAGIC_SKIPPABLE_START.to_le_bytes());
        stream_with_skip.extend_from_slice(&8u32.to_le_bytes());
        stream_with_skip.extend_from_slice(b"SKIPDATA");
        {
            let mut buf = vec![0u8; 256];
            let n = crate::compress::zstd_compress::ZSTD_compress(&mut buf, parts[1], 3);
            stream_with_skip.extend_from_slice(&buf[..n]);
        }
        assert_eq!(
            ZSTD_findDecompressedSize(&stream_with_skip),
            (parts[0].len() + parts[1].len()) as u64,
        );
    }

    #[test]
    fn findDecompressedSize_returns_ERROR_on_trailing_garbage_after_valid_frame() {
        // Upstream contract: a valid frame followed by bytes that don't
        // form a valid frame header is treated as a corrupted stream,
        // not an empty-tail success. `ZSTD_findDecompressedSize` must
        // return `ZSTD_CONTENTSIZE_ERROR` — not `UNKNOWN`, which would
        // wrongly suggest "decodable, just unknown size".
        let mut src = make_raw_hello_frame();
        // Append a few bytes that look like the start of a zstd magic
        // but truncate before the frame header can be parsed.
        src.extend_from_slice(&[0x28, 0xB5, 0x2F]);
        let rc = ZSTD_findDecompressedSize(&src);
        assert_eq!(rc, ZSTD_CONTENTSIZE_ERROR);
    }

    #[test]
    fn zstd_getDictID_fromFrame_reads_dictID_when_present() {
        // Build a synthetic frame with a 4-byte dictID via
        // ZSTD_writeFrameHeader and verify round-trip through
        // ZSTD_getDictID_fromFrame.
        use crate::compress::zstd_compress::{
            ZSTD_FrameParameters, ZSTD_writeFrameHeader, ZSTD_FRAMEHEADERSIZE_MAX,
        };
        let dictID_in = 0xDEAD_BEEFu32;
        let fParams = ZSTD_FrameParameters {
            contentSizeFlag: 0,
            checksumFlag: 0,
            noDictIDFlag: 0,
        };
        let mut buf = [0u8; ZSTD_FRAMEHEADERSIZE_MAX];
        let n = ZSTD_writeFrameHeader(&mut buf, &fParams, 17, 0, dictID_in);
        assert!(!crate::common::error::ERR_isError(n));
        let got = ZSTD_getDictID_fromFrame(&buf[..n]);
        assert_eq!(got, dictID_in);
    }

    #[test]
    fn frame_header_truncated_requests_more() {
        // Only magic bytes — need 5 bytes (magic + FHD) to even start.
        let mut zfh = ZSTD_FrameHeader::default();
        let src = ZSTD_MAGICNUMBER.to_le_bytes();
        let rc = ZSTD_getFrameHeader(&mut zfh, &src);
        assert_eq!(rc, 5);
    }

    #[test]
    fn createDCtx_advanced_and_createDStream_advanced_return_Some() {
        // Symmetric with `ZSTD_createCCtx_advanced`. The advanced
        // creators must return functional decoder objects.
        use crate::compress::zstd_compress::ZSTD_customMem;
        let _dctx = ZSTD_createDCtx_advanced(ZSTD_customMem::default()).unwrap();
        let _dstream = ZSTD_createDStream_advanced(ZSTD_customMem::default()).unwrap();

        // And prove the returned DCtx actually decodes: compress a
        // payload, feed into _advanced-created DCtx, verify roundtrip.
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};
        let src: Vec<u8> = b"DCtx_advanced functional probe ".repeat(20);
        let bound = ZSTD_compressBound(src.len());
        let mut compressed = vec![0u8; bound];
        let n = ZSTD_compress(&mut compressed, &src, 1);
        let mut out = vec![0u8; src.len() + 64];
        let d = ZSTD_decompress(&mut out, &compressed[..n]);
        assert_eq!(&out[..d], &src[..]);
    }

    #[test]
    fn decompresses_upstream_level10_large_real_text_frame() {
        use crate::decompress::zstd_decompress_block::{
            active_ll_table, active_ml_table, active_of_table, blockProperties_t, blockType_e,
            streaming_operation, ZSTD_DCtx, ZSTD_blockHeaderSize, ZSTD_buildDefaultSeqTables,
            ZSTD_decodeLiteralsBlock, ZSTD_decodeSeqHeaders, ZSTD_decoder_entropy_rep,
            ZSTD_decompressSequences_body, ZSTD_getcBlockSize,
        };
        use std::fs;
        use std::io::Write;
        use std::path::PathBuf;
        use std::process::{Command, Stdio};

        let which = Command::new("which")
            .arg("zstd")
            .output()
            .expect("which zstd");
        if !which.status.success() {
            eprintln!("upstream zstd not on $PATH; skipping");
            return;
        }
        let zstd = PathBuf::from(String::from_utf8(which.stdout).unwrap().trim());

        let seed = fs::read("tests/fixtures/zstd_h.txt").expect("read zstd_h.txt");
        let src: Vec<u8> = seed.repeat(20);

        let mut child = Command::new(&zstd)
            .args(["-q", "--no-check", "-10", "-c", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn upstream zstd");
        child.stdin.as_mut().unwrap().write_all(&src).unwrap();
        let out = child.wait_with_output().expect("wait upstream zstd");
        assert!(
            out.status.success(),
            "upstream compression failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let mut dctx = ZSTD_DCtx::new();
        ZSTD_buildDefaultSeqTables(&mut dctx);
        let mut decoded = vec![0u8; src.len()];
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut zfh = ZSTD_FrameHeader::default();
        let hdr = ZSTD_getFrameHeader_advanced(&mut zfh, &out.stdout, dctx.format);
        assert_eq!(hdr, 0);
        let mut ip = zfh.headerSize as usize;
        let mut op = 0usize;
        let mut block_idx = 0usize;
        loop {
            let mut bp = blockProperties_t {
                blockType: blockType_e::bt_raw,
                lastBlock: 0,
                origSize: 0,
            };
            let cblock = ZSTD_getcBlockSize(&out.stdout[ip..], &mut bp);
            assert!(
                !crate::common::error::ERR_isError(cblock),
                "block {block_idx}: cblock parse failed: {}",
                crate::common::error::ERR_getErrorName(cblock)
            );
            ip += ZSTD_blockHeaderSize;
            match bp.blockType {
                blockType_e::bt_compressed => {
                    let block = &out.stdout[ip..ip + cblock];
                    let lit_rc = ZSTD_decodeLiteralsBlock(
                        &mut dctx,
                        block,
                        &mut decoded[op..],
                        streaming_operation::not_streaming,
                    );
                    assert!(
                        !crate::common::error::ERR_isError(lit_rc),
                        "block {block_idx}: literals failed: {}",
                        crate::common::error::ERR_getErrorName(lit_rc)
                    );
                    let mut nb_seq = 0i32;
                    let seq_header =
                        ZSTD_decodeSeqHeaders(&mut dctx, &mut nb_seq, &block[lit_rc..]);
                    assert!(
                        !crate::common::error::ERR_isError(seq_header),
                        "block {block_idx}: seq headers failed: {}",
                        crate::common::error::ERR_getErrorName(seq_header)
                    );
                    let lit_snapshot = dctx.litExtraBuffer[..dctx.litSize].to_vec();
                    let ll = active_ll_table(&dctx).to_vec();
                    let of = active_of_table(&dctx).to_vec();
                    let ml = active_ml_table(&dctx).to_vec();
                    let seq_rc = ZSTD_decompressSequences_body(
                        &mut decoded,
                        op,
                        &[],
                        &block[lit_rc + seq_header..],
                        nb_seq,
                        &lit_snapshot,
                        dctx.litSize,
                        &ll,
                        &of,
                        &ml,
                        &mut rep,
                    );
                    assert!(
                        !crate::common::error::ERR_isError(seq_rc),
                        "block {block_idx}: sequence body failed: {}",
                        crate::common::error::ERR_getErrorName(seq_rc)
                    );
                    op += seq_rc;
                }
                blockType_e::bt_raw => {
                    let rc = ZSTD_copyRawBlock(&mut decoded[op..], &out.stdout[ip..ip + cblock]);
                    assert!(
                        !crate::common::error::ERR_isError(rc),
                        "block {block_idx}: raw block failed: {}",
                        crate::common::error::ERR_getErrorName(rc)
                    );
                    op += rc;
                }
                blockType_e::bt_rle => {
                    let rc =
                        ZSTD_setRleBlock(&mut decoded[op..], out.stdout[ip], bp.origSize as usize);
                    assert!(
                        !crate::common::error::ERR_isError(rc),
                        "block {block_idx}: rle block failed: {}",
                        crate::common::error::ERR_getErrorName(rc)
                    );
                    op += rc;
                }
                blockType_e::bt_reserved => panic!("block {block_idx}: reserved block"),
            }
            ip += cblock;
            block_idx += 1;
            if bp.lastBlock != 0 {
                break;
            }
        }
        let d = ZSTD_decompress(&mut decoded, &out.stdout);
        assert!(
            !crate::common::error::ERR_isError(d),
            "rust decompressor rejected upstream frame: {}",
            crate::common::error::ERR_getErrorName(d)
        );
        assert_eq!(&decoded[..op], &src[..]);
        assert_eq!(&decoded[..d], &src[..]);
    }

    #[test]
    fn createDCtx_advanced_rejects_invalid_custommem_pairs() {
        use crate::compress::zstd_compress::ZSTD_customMem;

        fn dummy_alloc(_opaque: usize, _size: usize) -> *mut core::ffi::c_void {
            core::ptr::null_mut()
        }

        let invalid = ZSTD_customMem {
            customAlloc: Some(dummy_alloc),
            customFree: None,
            opaque: 1,
        };

        assert!(ZSTD_createDCtx_advanced(invalid).is_none());
        assert!(ZSTD_createDStream_advanced(invalid).is_none());
    }

    #[test]
    fn advanced_dctx_surfaces_store_but_never_invoke_custom_allocator() {
        use crate::compress::zstd_compress::ZSTD_customMem;
        use core::sync::atomic::{AtomicUsize, Ordering};

        static ALLOCS: AtomicUsize = AtomicUsize::new(0);
        static FREES: AtomicUsize = AtomicUsize::new(0);

        // Since 0.3.0 the descriptor is stored but never invoked (see
        // `ZSTD_customAllocBox`), so these only count calls.
        fn counting_alloc(_opaque: usize, _size: usize) -> *mut core::ffi::c_void {
            ALLOCS.fetch_add(1, Ordering::SeqCst);
            core::ptr::null_mut()
        }
        fn counting_free(_opaque: usize, _address: *mut core::ffi::c_void) {
            FREES.fetch_add(1, Ordering::SeqCst);
        }

        let custom = ZSTD_customMem {
            customAlloc: Some(counting_alloc),
            customFree: Some(counting_free),
            opaque: 11,
        };

        let dctx = ZSTD_createDCtx_advanced(custom).unwrap();
        assert_eq!(dctx.customMem, custom);
        let dstream = ZSTD_createDStream_advanced(custom).unwrap();
        assert_eq!(dstream.customMem, custom);

        assert_eq!(ZSTD_freeDCtx(dctx), 0);
        assert_eq!(ZSTD_freeDStream(Some(dstream)), 0);
        assert_eq!(ALLOCS.load(Ordering::SeqCst), 0);
        assert_eq!(FREES.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn ZSTD_DStream_is_alias_for_ZSTD_DCtx() {
        // Symmetric with the compress-side alias test. Upstream
        // `typedef ZSTD_DCtx ZSTD_DStream`; our `pub type` mirrors.
        assert_eq!(
            core::mem::size_of::<ZSTD_DStream>(),
            core::mem::size_of::<ZSTD_DCtx>()
        );
        let ds: Box<ZSTD_DStream> = ZSTD_createDStream().unwrap();
        assert_eq!(ZSTD_sizeof_DCtx(&ds), ZSTD_sizeof_DStream(&ds));
    }

    #[test]
    fn ZSTD_nextInputType_e_discriminants_match_upstream() {
        // `ZSTD_nextInputType_e` is the return value of the public
        // `ZSTD_nextInputType()`. Upstream declares it as a bare
        // `typedef enum { ... }` so discriminants are the default
        // sequential 0..5 — any drift would mis-signal block/header
        // expectations to C callers consuming this enum.
        assert_eq!(ZSTD_nextInputType_e::ZSTDnit_frameHeader as u32, 0);
        assert_eq!(ZSTD_nextInputType_e::ZSTDnit_blockHeader as u32, 1);
        assert_eq!(ZSTD_nextInputType_e::ZSTDnit_block as u32, 2);
        assert_eq!(ZSTD_nextInputType_e::ZSTDnit_lastBlock as u32, 3);
        assert_eq!(ZSTD_nextInputType_e::ZSTDnit_checksum as u32, 4);
        assert_eq!(ZSTD_nextInputType_e::ZSTDnit_skippableFrame as u32, 5);
    }

    #[test]
    fn decompressStream_simpleArgs_forwards_to_decompressStream() {
        // Parity with upstream's `ZSTD_decompressStream_simpleArgs`:
        // a thin forwarder over `decompressStream`. Verify a basic
        // roundtrip so a future refactor that accidentally decouples
        // them trips this gate.
        use crate::common::error::ERR_isError;
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};

        let src = b"decompressStream_simpleArgs smoke test ".repeat(3);
        let mut framed = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress(&mut framed, &src, 3);
        assert!(!ERR_isError(n));
        framed.truncate(n);

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_initDStream(&mut dctx);
        let mut out = vec![0u8; src.len() + 64];
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let _ = ZSTD_decompressStream_simpleArgs(
            &mut dctx,
            &mut out,
            &mut out_pos,
            &framed,
            &mut in_pos,
        );
        for _ in 0..8 {
            if out_pos >= src.len() {
                break;
            }
            let _ = ZSTD_decompressStream_simpleArgs(
                &mut dctx,
                &mut out,
                &mut out_pos,
                &[],
                &mut 0usize,
            );
        }
        assert_eq!(&out[..out_pos], &src[..]);
    }

    #[test]
    fn decompressStream_rejects_invalid_cursors_without_panicking() {
        use crate::common::error::{ERR_getErrorCode, ERR_isError};

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_initDStream(&mut dctx);
        let mut out = [0u8; 4];
        let mut out_pos = out.len() + 1;
        let mut in_pos = 0usize;
        let rc = ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, b"abc", &mut in_pos);
        assert!(ERR_isError(rc));
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::DstSizeTooSmall);

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_initDStream(&mut dctx);
        let mut out_pos = 0usize;
        let mut in_pos = 4usize;
        let rc = ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, b"abc", &mut in_pos);
        assert!(ERR_isError(rc));
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::SrcSizeWrong);
    }

    #[test]
    fn decompressStream_simpleArgs_rejects_invalid_cursors_without_panicking() {
        use crate::common::error::{ERR_getErrorCode, ERR_isError};

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_initDStream(&mut dctx);
        let mut out = [0u8; 1];
        let mut out_pos = 0usize;
        let mut in_pos = 2usize;
        let rc =
            ZSTD_decompressStream_simpleArgs(&mut dctx, &mut out, &mut out_pos, b"x", &mut in_pos);
        assert!(ERR_isError(rc));
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::SrcSizeWrong);
    }

    #[test]
    fn decompressStream_unknown_fcs_uses_caller_capacity_not_frame_bound() {
        use crate::common::error::ERR_isError;

        let payload = b"unknown-fcs";
        let bh = ((payload.len() as u32) << 3) | 1; // lastBlock=1, bt_raw=0
        let frame = small_window_frame_with_block(bh, payload);

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_initDStream(&mut dctx);
        let mut tiny = [0u8; 4];
        let mut out_pos = 0usize;
        let mut in_pos = 0usize;
        let rc = ZSTD_decompressStream(&mut dctx, &mut tiny, &mut out_pos, &frame, &mut in_pos);
        assert!(
            !ERR_isError(rc),
            "err: {}",
            crate::common::error::ERR_getErrorName(rc)
        );
        // Upstream holds back the frame's last byte until output is flushed.
        assert_eq!(rc, 1);
        assert_eq!(in_pos, frame.len() - 1);
        assert_eq!(out_pos, tiny.len());
        assert_eq!(&tiny, &payload[..tiny.len()]);

        let mut out = [0u8; 32];
        let mut out_pos = 0usize;
        let rc = ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &frame, &mut in_pos);
        assert!(
            !ERR_isError(rc),
            "err: {}",
            crate::common::error::ERR_getErrorName(rc)
        );
        assert_eq!(rc, 0);
        assert_eq!(in_pos, frame.len());
        assert_eq!(&out[..out_pos], &payload[tiny.len()..]);
    }

    #[test]
    fn DCtx_reset_parameters_only_rejects_mid_stream_but_combined_variant_always_accepts() {
        // Mirror of the compressor-side three-way gate. Pure
        // `reset_parameters` must reject mid-stream with `StageWrong`;
        // `reset_session_only` and `reset_session_and_parameters`
        // are always safe since they clear streaming state first.
        use crate::common::error::{ERR_getErrorCode, ERR_isError};
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};

        let src = b"dctx-reset-stage-semantics ".repeat(3);
        let mut framed = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress(&mut framed, &src, 3);
        assert!(!ERR_isError(n));
        framed.truncate(n);

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_initDStream(&mut dctx);
        let mut out = vec![0u8; src.len() + 64];
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let _ = ZSTD_decompressStream(
            &mut dctx,
            &mut out,
            &mut out_pos,
            &framed[..framed.len() / 2],
            &mut in_pos,
        );

        // reset_parameters alone: rejected mid-stream.
        let rc = ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_parameters);
        assert!(ERR_isError(rc));
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::StageWrong);

        // session_only: always OK.
        assert_eq!(
            ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_session_only),
            0,
        );
        // Now back in init, reset_parameters succeeds.
        assert_eq!(
            ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_parameters),
            0,
        );

        // session_and_parameters: always OK mid-stream.
        ZSTD_initDStream(&mut dctx);
        let mut out = vec![0u8; src.len() + 64];
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let _ = ZSTD_decompressStream(
            &mut dctx,
            &mut out,
            &mut out_pos,
            &framed[..framed.len() / 2],
            &mut in_pos,
        );
        assert_eq!(
            ZSTD_DCtx_reset(
                &mut dctx,
                ZSTD_DResetDirective::ZSTD_reset_session_and_parameters,
            ),
            0,
        );
    }

    #[test]
    fn DCtx_session_reset_keeps_bufferless_decode_state() {
        // S38/S39: as upstream, a session reset does not replace
        // `ZSTD_decompressBegin()`: the bufferless stage, expected size and
        // history are left alone (`w5_check.c`: a frame interrupted by a
        // reset resumes; a finished one still needs a begin).
        use crate::decompress::zstd_decompress_block::blockType_e;

        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(
            ZSTD_DCtx_setFormat(&mut dctx, ZSTD_format_e::ZSTD_f_zstd1_magicless),
            0
        );

        dctx.expected = 99;
        dctx.stage = ZSTD_dStage::ZSTDds_decompressBlock;
        dctx.processedCSize = 123;
        dctx.decodedSize = 456;
        dctx.bType = blockType_e::bt_raw;
        dctx.rleSize = 7;
        dctx.historyBuffer.extend_from_slice(b"history");
        dctx.validateChecksum = 1;

        assert_eq!(
            ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_session_only),
            0
        );
        assert_eq!(dctx.expected, 99);
        assert_eq!(dctx.stage, ZSTD_dStage::ZSTDds_decompressBlock);
        assert_eq!(dctx.processedCSize, 123);
        assert_eq!(dctx.decodedSize, 456);
        assert_eq!(dctx.bType, blockType_e::bt_raw);
        assert_eq!(dctx.rleSize, 7);
        assert_eq!(dctx.historyBuffer, b"history");
        assert_eq!(dctx.validateChecksum, 1);
        assert_eq!(dctx.streamStage, ZSTD_dStreamStage::zdss_init);

        // The stream hint uses the format of the new session.
        dctx.expected = 77;
        dctx.stage = ZSTD_dStage::ZSTDds_checkChecksum;
        assert_eq!(ZSTD_resetDStream(&mut dctx), 1);
        assert_eq!(dctx.expected, 77);
        assert_eq!(dctx.stage, ZSTD_dStage::ZSTDds_checkChecksum);

        dctx.expected = 55;
        dctx.stage = ZSTD_dStage::ZSTDds_skipFrame;
        assert_eq!(ZSTD_initDStream(&mut dctx), 1);
        assert_eq!(dctx.expected, 55);
        assert_eq!(dctx.stage, ZSTD_dStage::ZSTDds_skipFrame);
    }

    #[test]
    fn DCtx_param_setters_reject_mid_stream_with_StageWrong() {
        // Upstream contract (zstd_decompress.c:1809, 1908): every
        // DCtx parameter setter rejects mid-stream with `StageWrong`.
        // Unlike the compressor, there's no authorized-subset — the
        // decoder has to see all params up-front since they affect
        // header parsing.
        use crate::common::error::{ERR_getErrorCode, ERR_isError};
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};

        let src = b"dctx-param-stage-gate ".repeat(4);
        let mut framed = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress(&mut framed, &src, 3);
        assert!(!ERR_isError(n));
        framed.truncate(n);

        // setParameter.
        {
            let mut dctx = ZSTD_DCtx::new();
            ZSTD_initDStream(&mut dctx);
            // Init stage: accepted.
            assert_eq!(
                ZSTD_DCtx_setParameter(
                    &mut dctx,
                    ZSTD_dParameter::ZSTD_d_format,
                    ZSTD_format_e::ZSTD_f_zstd1 as i32,
                ),
                0,
            );
            // Stage input.
            let mut out = vec![0u8; src.len() + 64];
            let mut in_pos = 0usize;
            let mut out_pos = 0usize;
            let _ = ZSTD_decompressStream(
                &mut dctx,
                &mut out,
                &mut out_pos,
                &framed[..framed.len() / 2],
                &mut in_pos,
            );
            let rc = ZSTD_DCtx_setParameter(
                &mut dctx,
                ZSTD_dParameter::ZSTD_d_format,
                ZSTD_format_e::ZSTD_f_zstd1_magicless as i32,
            );
            assert!(ERR_isError(rc));
            assert_eq!(ERR_getErrorCode(rc), ErrorCode::StageWrong);
        }
        // setMaxWindowSize.
        {
            let mut dctx = ZSTD_DCtx::new();
            ZSTD_initDStream(&mut dctx);
            assert_eq!(ZSTD_DCtx_setMaxWindowSize(&mut dctx, 1 << 20), 0);
            let mut out = vec![0u8; src.len() + 64];
            let mut in_pos = 0usize;
            let mut out_pos = 0usize;
            let _ = ZSTD_decompressStream(
                &mut dctx,
                &mut out,
                &mut out_pos,
                &framed[..framed.len() / 2],
                &mut in_pos,
            );
            let rc = ZSTD_DCtx_setMaxWindowSize(&mut dctx, 1 << 20);
            assert!(ERR_isError(rc));
            assert_eq!(ERR_getErrorCode(rc), ErrorCode::StageWrong);
        }
    }

    #[test]
    fn DCtx_dict_family_setters_reject_mid_stream_with_StageWrong() {
        // Symmetric to the compressor-side gate. A caller who swaps
        // the dict mid-stream would decouple back-ref history from
        // bytes already buffered in `dctx.stream_in_buffer`,
        // producing a valid-looking but wrong decode.
        use crate::common::error::{ERR_getErrorCode, ERR_isError};
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};

        let dict = b"dctx-dict-family-stage-gate ".repeat(3);
        let src = b"some payload bytes ".repeat(4);
        let mut framed = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress(&mut framed, &src, 3);
        assert!(!ERR_isError(n));
        framed.truncate(n);

        // loadDictionary.
        {
            let mut dctx = ZSTD_DCtx::new();
            ZSTD_initDStream(&mut dctx);
            assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, &dict), 0);
            // Stage input into the DCtx's stream buffer.
            let mut out = vec![0u8; src.len() + 64];
            let mut in_pos = 0usize;
            let mut out_pos = 0usize;
            let _ = ZSTD_decompressStream(
                &mut dctx,
                &mut out,
                &mut out_pos,
                &framed[..framed.len() / 2],
                &mut in_pos,
            );
            let rc = ZSTD_DCtx_loadDictionary(&mut dctx, &dict);
            assert!(ERR_isError(rc));
            assert_eq!(ERR_getErrorCode(rc), ErrorCode::StageWrong);
        }
        // refPrefix.
        {
            let mut dctx = ZSTD_DCtx::new();
            ZSTD_initDStream(&mut dctx);
            assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, &dict), 0);
            let mut out = vec![0u8; src.len() + 64];
            let mut in_pos = 0usize;
            let mut out_pos = 0usize;
            let _ = ZSTD_decompressStream(
                &mut dctx,
                &mut out,
                &mut out_pos,
                &framed[..framed.len() / 2],
                &mut in_pos,
            );
            let rc = ZSTD_DCtx_refPrefix(&mut dctx, &dict);
            assert!(ERR_isError(rc));
            assert_eq!(ERR_getErrorCode(rc), ErrorCode::StageWrong);
        }
    }

    #[test]
    fn DCtx_getParameter_defaults_on_fresh_dctx_match_upstream() {
        // Upstream contract (zstd_decompress.c:244):
        //   - d_windowLogMax: ZSTD_WINDOWLOG_LIMIT_DEFAULT (27)
        //   - d_format:       ZSTD_f_zstd1 (magic-prefixed)
        // Pin the fresh-DCtx defaults — decoder-side mirror of the
        // compressor gate so a future `ZSTD_DCtx::default` refactor
        // can't silently shift the API contract.
        let dctx = ZSTD_DCtx::new();
        let mut v = 0i32;
        assert_eq!(
            ZSTD_DCtx_getParameter(&dctx, ZSTD_dParameter::ZSTD_d_windowLogMax, &mut v),
            0,
        );
        assert_eq!(v, ZSTD_WINDOWLOG_LIMIT_DEFAULT as i32);

        assert_eq!(
            ZSTD_DCtx_getParameter(&dctx, ZSTD_dParameter::ZSTD_d_format, &mut v),
            0,
        );
        assert_eq!(v, ZSTD_format_e::ZSTD_f_zstd1 as i32);
    }

    #[test]
    fn DCtx_reset_parameters_clears_every_dict_slot_via_clearDict_helper() {
        // After the refactor to route `reset(parameters)` through
        // `ZSTD_clearDict` + `ZSTD_DCtx_resetParameters`, the param
        // reset must wipe ALL dict-related slots — `stream_dict`,
        // `dictID`, `ddict_rep`, `dictUses` — not just the subset
        // the earlier field-by-field body reset covered.
        let mut dctx = ZSTD_DCtx::new();
        // Seed the dictionary slots.
        assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, b"reset-wipe-test"), 0);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_indefinitely);

        assert_eq!(
            ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_parameters),
            0,
        );
        assert!(dctx.ddict.is_none());
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);
        // The next frame starts without a dictionary.
        begin_with_ref(&mut dctx);
        assert!(dctx.stream_dict.is_empty());
        assert_eq!(dctx.dictID, 0);
        assert_eq!(dctx.ddict_rep, [1, 4, 8]);
    }

    #[test]
    fn DCtx_loadDictionary_persists_across_decodes() {
        // Complement to the refPrefix one-shot test: loadDictionary
        // marks `use_indefinitely`, so the dict must stay attached
        // across multiple decompress calls. Prevents a future
        // refactor from accidentally widening the auto-clear to
        // also demote `use_indefinitely`.
        use crate::common::error::ERR_isError;
        use crate::common::xxhash::XXH64_state_t;
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};
        use crate::decompress::zstd_decompress_block::{
            ZSTD_buildDefaultSeqTables, ZSTD_decoder_entropy_rep,
        };

        let src = b"loadDictionary-persists-across-decodes-payload ".repeat(2);
        let mut framed = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress(&mut framed, &src, 3);
        framed.truncate(n);

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_buildDefaultSeqTables(&mut dctx);
        let dict = b"persistent-dict-bytes".to_vec();
        assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, &dict), 0);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_indefinitely);

        let mut out = vec![0u8; src.len() + 64];
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut xxh = XXH64_state_t::default();
        // First decode.
        let d1 = ZSTD_decompressDCtx_withState(&mut dctx, &mut rep, &mut xxh, &mut out, &framed);
        assert!(!ERR_isError(d1));
        // Dict must survive.
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_indefinitely);
        assert_eq!(dict_of(&dctx), dict);
        assert_eq!(dctx.stream_dict, dict);

        // Second decode — still attached.
        let d2 = ZSTD_decompressDCtx_withState(&mut dctx, &mut rep, &mut xxh, &mut out, &framed);
        assert!(!ERR_isError(d2));
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_indefinitely);
        assert_eq!(dctx.stream_dict, dict);
    }

    #[test]
    fn decompress_usingDDict_maps_trailing_garbage_to_srcSizeWrong() {
        use crate::common::error::{ERR_getErrorCode, ERR_isError};
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};
        use crate::decompress::zstd_ddict::ZSTD_createDDict;

        let src = b"prepared-ddict-trailing-garbage ".repeat(3);
        let mut framed = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress(&mut framed, &src, 3);
        assert!(!ERR_isError(n));
        framed.truncate(n);
        framed.extend_from_slice(b"garbage");

        let ddict = ZSTD_createDDict(b"raw-ddict").expect("ddict");
        let mut dctx = ZSTD_DCtx::new();
        let mut out = vec![0u8; src.len() + 32];
        let rc = ZSTD_decompress_usingDDict(&mut dctx, &mut out, &framed, &ddict);
        assert!(ERR_isError(rc));
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::SrcSizeWrong);
    }

    #[test]
    fn DCtx_refDDict_empty_content_clears_dict_state() {
        // A DDict with empty content replaces the prior dictionary
        // (upstream `zstd_decompress.c:1783`: `clearDict`, then reference
        // the DDict); frames then decode without dictionary content.
        use crate::decompress::zstd_ddict::ZSTD_DDict;
        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, b"pre-existing"), 0);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_indefinitely);

        // Ref an empty DDict (zero-length content).
        let empty_ddict = ZSTD_DDict::empty();
        assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &empty_ddict), 0);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_indefinitely);
        assert!(dict_of(&dctx).is_empty());
        begin_with_ref(&mut dctx);
        assert!(dctx.stream_dict.is_empty());
        assert_eq!(dctx.dictID, 0);
    }

    #[test]
    fn DCtx_loadDictionary_empty_slice_clears_dict_state() {
        // Symmetric to compressor-side gate: empty-dict load acts
        // as `clearDict`. Matches upstream's `zstd_decompress.c:1710`
        // empty-dict pattern.
        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, b"real-dict"), 0);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_indefinitely);
        assert_eq!(dict_of(&dctx), b"real-dict");

        // Empty reload clears.
        assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, &[]), 0);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);
        assert!(dctx.ddict.is_none());
    }

    #[test]
    fn DCtx_refPrefix_empty_slice_clears_dict_state() {
        // `refPrefix(&[])` clears the referenced dictionary (upstream
        // `zstd_decompress.c:1725`: `loadDictionary_advanced` clears,
        // then installs nothing; `dictUses` is `use_once` with no DDict,
        // which the next frame resolves to no dictionary).
        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, b"pre-existing"), 0);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_once);
        assert!(!dict_of(&dctx).is_empty());

        // Re-bind with empty prefix → clears everything.
        assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, &[]), 0);
        assert!(dctx.ddict.is_none());
        assert!(ZSTD_getDDict(&mut dctx).is_none());
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);
    }

    #[test]
    fn decompressStream_refPrefix_auto_clears_after_one_frame() {
        // Streaming-path sibling of `DCtx_refPrefix_auto_clears_after_one_decode`.
        // A prefix bound via `ZSTD_DCtx_refPrefix` on a streaming dctx
        // must auto-clear after the first frame in the stream, matching
        // the upstream `use_once` contract. Without this, a second
        // frame on the same stream would silently re-apply the stale
        // prefix as back-ref history.
        use crate::common::error::ERR_isError;
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};

        let src = b"streaming-refPrefix-auto-clear-payload ".repeat(2);
        let mut framed = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress(&mut framed, &src, 3);
        framed.truncate(n);

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_initDStream(&mut dctx);
        // Bind a prefix (use_once).
        let prefix = b"streaming-one-shot-prefix".to_vec();
        assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, &prefix), 0);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_once);

        let mut out = vec![0u8; src.len() + 64];
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let _ = ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &framed, &mut in_pos);
        for _ in 0..8 {
            if out_pos >= src.len() {
                break;
            }
            let _ = ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &[], &mut 0usize);
        }
        let decoded_len = out_pos;
        assert!(!ERR_isError(decoded_len));

        // After the first frame the prefix is consumed: the next frame
        // gets no dictionary.
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);
        assert!(
            ZSTD_getDDict(&mut dctx).is_none(),
            "streaming refPrefix dict persisted after one-shot decode",
        );
    }

    #[test]
    fn decompressStream_prepared_dict_state_can_have_empty_raw_content() {
        use crate::common::error::ERR_isError;
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};

        let src = b"streaming-empty-content-prepared-dict-state ".repeat(2);
        let mut framed = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress(&mut framed, &src, 3);
        assert!(!ERR_isError(n));
        framed.truncate(n);

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_initDStream(&mut dctx);
        dctx.stream_dict.clear();
        dctx.dictID = 0xABCD_1234;
        dctx.litEntropy = 1;
        dctx.fseEntropy = 1;
        dctx.ddict_rep = [1, 4, 8];
        dctx.dictUses = ZSTD_dictUses_e::ZSTD_use_once;

        let mut out = vec![0u8; src.len() + 32];
        let mut out_pos = 0usize;
        let mut in_pos = 0usize;
        let hint = ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &framed, &mut in_pos);
        assert!(!ERR_isError(hint));
        for _ in 0..8 {
            if out_pos >= src.len() {
                break;
            }
            let h = ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &[], &mut 0usize);
            assert!(!ERR_isError(h));
            if h == 0 {
                break;
            }
        }

        assert_eq!(&out[..out_pos], src.as_slice());
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);
        assert!(dctx.stream_dict.is_empty());
    }

    #[test]
    fn DCtx_refPrefix_auto_clears_after_one_decode() {
        // Upstream contract: `ZSTD_DCtx_refPrefix` is a one-shot
        // binding. After the next `ZSTD_decompressDCtx` consumes it,
        // the dict must be cleared — a subsequent decode on the same
        // dctx should NOT see the prefix. Previously our port left
        // `stream_dict` set forever, diverging from upstream.
        use crate::common::error::ERR_isError;
        use crate::common::xxhash::XXH64_state_t;
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};
        use crate::decompress::zstd_decompress_block::{
            ZSTD_buildDefaultSeqTables, ZSTD_decoder_entropy_rep,
        };

        // Build a plain (dict-less) frame — decoding it should work
        // regardless of the prefix state.
        let src = b"refPrefix-auto-clear-payload ".repeat(3);
        let mut framed = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress(&mut framed, &src, 3);
        framed.truncate(n);

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_buildDefaultSeqTables(&mut dctx);
        // Attach a prefix via refPrefix (use_once lifetime).
        let prefix = b"one-shot-prefix-bytes".to_vec();
        assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, &prefix), 0);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_once);
        assert_eq!(dict_of(&dctx), prefix);

        // Run one decode — consumes the prefix.
        let mut out = vec![0u8; src.len() + 64];
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut xxh = XXH64_state_t::default();
        let d = ZSTD_decompressDCtx_withState(&mut dctx, &mut rep, &mut xxh, &mut out, &framed);
        assert!(!ERR_isError(d));

        // After the decode, the prefix must be gone and the tracker
        // must be back to `ZSTD_dont_use`.
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);
        assert!(
            ZSTD_getDDict(&mut dctx).is_none(),
            "refPrefix dict persisted after one-shot decode",
        );
    }

    #[test]
    fn DCtx_dict_family_setters_populate_dictUses_lifecycle_tracker() {
        // Upstream (zstd_decompress.c:1703, 1728, 1786) tags the dict
        // lifecycle via `dctx.dictUses`:
        //   - loadDictionary / refDDict → ZSTD_use_indefinitely
        //   - refPrefix → ZSTD_use_once (auto-clear after next frame)
        // Our port's field + setter wiring must mirror this so the
        // future auto-clear logic can read the right disposition.
        use crate::decompress::zstd_ddict::ZSTD_createDDict;
        let dict_bytes = b"dictUses-lifecycle-tracker".to_vec();

        // loadDictionary → use_indefinitely.
        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);
        assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, &dict_bytes), 0);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_indefinitely);

        // clearDict → dont_use.
        ZSTD_clearDict(&mut dctx);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);

        // refPrefix → use_once (single-frame lifetime).
        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, &dict_bytes), 0);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_once);

        // refDDict → use_indefinitely.
        let mut dctx = ZSTD_DCtx::new();
        let ddict = ZSTD_createDDict(&dict_bytes).expect("ddict");
        assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &ddict), 0);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_indefinitely);

        // DCtx_reset(parameters) wipes the tracker back to dont_use.
        ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_parameters);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);
    }

    #[test]
    fn initDStream_usingDDict_parses_magic_prefix_dict_entropy() {
        // Sibling of `initDStream_usingDict` gate: a DDict built from
        // a magic-prefix dict must surface its dictID + entropy
        // flags on the dctx through the `usingDDict` init path.
        use super::tests::build_minimal_zstd_dict;
        use crate::decompress::zstd_ddict::ZSTD_createDDict;
        let content = b"initDStream_usingDDict-magic-dict-content ".repeat(2);
        let dict = build_minimal_zstd_dict(0x12_34_56_78, &content);
        let ddict = ZSTD_createDDict(&dict).expect("ddict create");

        let mut dctx = ZSTD_DCtx::new();
        let rc = ZSTD_initDStream_usingDDict(&mut dctx, &ddict);
        assert!(!crate::common::error::ERR_isError(rc));
        begin_with_ref(&mut dctx);
        assert_eq!(dctx.dictID, 0x12_34_56_78);
        assert_eq!(dctx.litEntropy, 1);
        assert_eq!(dctx.fseEntropy, 1);
    }

    #[test]
    fn prepared_dictionary_huffman_table_survives_failed_fresh_literals() {
        use crate::compress::huf_compress::{HUF_compress1X_usingCTable, HUF_readCTable};
        use crate::decompress::zstd_ddict::ZSTD_createDDict;

        let payload = b"prepared huffman table ".repeat(2);
        let dict = build_minimal_zstd_dict(0x1357_2468, &payload);
        let ddict = ZSTD_createDDict(&dict).unwrap();
        let mut dctx = ZSTD_createDCtx();
        assert_eq!(ZSTD_decompressBegin_usingDDict(&mut dctx, &ddict), 0);

        // A valid fresh Huffman table followed by a missing bitstream
        // end marker. The block fails after building the fresh table.
        let fresh_header = (2u32 | (32 << 4) | (4 << 14)).to_le_bytes();
        let mut failed_block = fresh_header[..3].to_vec();
        failed_block.extend_from_slice(&[130, 0x12, 0x10, 0, 0]);
        let mut output = [0; 128];
        assert_eq!(
            ZSTD_decompressBlock(&mut dctx, &mut output, &failed_block),
            ERROR(ErrorCode::CorruptionDetected),
        );

        let mut ctable = [0; 257];
        let (mut max_symbol, mut zero_weights) = (255, 0);
        assert!(!crate::common::error::ERR_isError(HUF_readCTable(
            &mut ctable, &mut max_symbol, &dict[8..], &mut zero_weights,
        )));
        let mut compressed = [0; 128];
        let size = HUF_compress1X_usingCTable(&mut compressed, &payload, &ctable, 0);
        assert!((1..compressed.len()).contains(&size));
        let repeat_header = (3u32 | ((payload.len() as u32) << 4) | ((size as u32) << 14)).to_le_bytes();
        let mut repeat_block = repeat_header[..3].to_vec();
        repeat_block.extend_from_slice(&compressed[..size]);
        repeat_block.push(0); // no sequences
        let restored = ZSTD_decompressBlock(&mut dctx, &mut output, &repeat_block);
        assert_eq!(restored, payload.len());
        assert_eq!(&output[..restored], payload);
    }

    #[test]
    fn initDStream_usingDict_parses_magic_prefix_dict_entropy() {
        // Upstream contract (zstd_decompress.c:1744): the streaming
        // init helper routes through `ZSTD_DCtx_loadDictionary`, so
        // a magic-prefix zstd-format dict has its entropy tables
        // parsed onto the dctx. Previously our port wrote
        // `stream_dict = dict` directly, bypassing the magic probe —
        // callers seeding a magicless stream with a full-format dict
        // would have entropy flags stuck at 0.
        use super::tests::build_minimal_zstd_dict;
        let content = b"initDStream_usingDict-magic-dict-content ".repeat(2);
        let dict = build_minimal_zstd_dict(0xAB_CD_EF_00, &content);

        let mut dctx = ZSTD_DCtx::new();
        let rc = ZSTD_initDStream_usingDict(&mut dctx, &dict);
        assert!(!crate::common::error::ERR_isError(rc));
        begin_with_ref(&mut dctx);
        // dictID was parsed from the magic prefix.
        assert_eq!(dctx.dictID, 0xAB_CD_EF_00);
        // Entropy flags flipped on — HUF + FSE tables loaded.
        assert_eq!(dctx.litEntropy, 1);
        assert_eq!(dctx.fseEntropy, 1);
    }

    #[test]
    fn decompressStream_preserves_loaded_full_dict_entropy_state() {
        use crate::common::error::ERR_isError;
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};

        let content = b"stream-full-dict-entropy-content ".repeat(3);
        let dict = build_minimal_zstd_dict(0x24_68_AC_E0, &content);
        let src = b"ordinary stream frame while a full dict is attached ".repeat(3);
        let mut frame = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress(&mut frame, &src, 3);
        assert!(!ERR_isError(n));

        let mut dctx = ZSTD_DCtx::new();
        let rc = ZSTD_initDStream_usingDict(&mut dctx, &dict);
        assert!(!ERR_isError(rc));
        begin_with_ref(&mut dctx);
        assert_eq!(dctx.dictID, 0x24_68_AC_E0);
        assert_eq!(dctx.litEntropy, 1);
        assert_eq!(dctx.fseEntropy, 1);
        assert_eq!(dctx.ddict_rep, [8, 7, 1]);

        let mut out = vec![0u8; src.len() + 32];
        let mut out_pos = 0usize;
        let mut in_pos = 0usize;
        let hint =
            ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &frame[..n], &mut in_pos);
        assert!(!ERR_isError(hint));
        while hint != 0 && out_pos < src.len() {
            let h = ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &[], &mut 0usize);
            assert!(!ERR_isError(h));
            if h == 0 {
                break;
            }
        }

        assert_eq!(&out[..out_pos], src.as_slice());
        assert_eq!(dctx.dictID, 0x24_68_AC_E0);
        assert_eq!(dctx.litEntropy, 1);
        assert_eq!(dctx.fseEntropy, 1);
        assert_eq!(dctx.ddict_rep, [8, 7, 1]);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_indefinitely);
    }

    #[test]
    fn DCtx_setMaxWindowSize_preserves_non_power_of_two_byte_cap() {
        // Upstream stores `maxWindowSize` bytes verbatim. Keep the
        // public log slot for getParameter, but enforce the exact
        // byte cap so 1152 permits a 1152-byte window.
        let mut dctx = ZSTD_DCtx::new();
        // Exact power of 2 → the log2 of the power.
        assert_eq!(ZSTD_DCtx_setMaxWindowSize(&mut dctx, 1 << 20), 0);
        assert_eq!(dctx.d_windowLogMax, 20);
        assert_eq!(dctx.d_maxWindowSize, 1 << 20);
        assert!(dctx.d_maxWindowSizeSet);

        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(ZSTD_DCtx_setMaxWindowSize(&mut dctx, 1152), 0);
        assert_eq!(dctx.d_windowLogMax, 10);
        assert_eq!(dctx.d_maxWindowSize, 1152);
        assert!(dctx.d_maxWindowSizeSet);

        let src = frame_with_1152_byte_window_and_empty_block();
        let rc = ZSTD_decodeFrameHeader(&mut dctx, &src, src.len());
        assert_eq!(rc, 0);

        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(ZSTD_DCtx_setMaxWindowSize(&mut dctx, 1151), 0);
        let rc = ZSTD_decodeFrameHeader(&mut dctx, &src, src.len());
        assert_eq!(rc, 0);
    }

    #[test]
    fn internal_decoder_stage_enums_match_upstream() {
        // Upstream `zstd_decompress_internal.h:89-97`:
        //   ZSTD_dStreamStage: zdss_init=0, zdss_loadHeader=1,
        //     zdss_read=2, zdss_load=3, zdss_flush=4
        //   ZSTD_dStage: 0..=7 (getFrameHeaderSize → skipFrame)
        //   ZSTD_dictUses_e: use_indefinitely=-1, dont_use=0, use_once=1
        // These feed the DCtx state machine — `dctx_is_in_init_stage`
        // gate checks, streaming input-type hints, dict-lifetime
        // tracking all consume the raw values.
        assert_eq!(ZSTD_dStreamStage::zdss_init as i32, 0);
        assert_eq!(ZSTD_dStreamStage::zdss_loadHeader as i32, 1);
        assert_eq!(ZSTD_dStreamStage::zdss_read as i32, 2);
        assert_eq!(ZSTD_dStreamStage::zdss_load as i32, 3);
        assert_eq!(ZSTD_dStreamStage::zdss_flush as i32, 4);
        assert_eq!(ZSTD_dStage::ZSTDds_getFrameHeaderSize as i32, 0);
        assert_eq!(ZSTD_dStage::ZSTDds_decodeFrameHeader as i32, 1);
        assert_eq!(ZSTD_dStage::ZSTDds_decodeBlockHeader as i32, 2);
        assert_eq!(ZSTD_dStage::ZSTDds_decompressBlock as i32, 3);
        assert_eq!(ZSTD_dStage::ZSTDds_decompressLastBlock as i32, 4);
        assert_eq!(ZSTD_dStage::ZSTDds_checkChecksum as i32, 5);
        assert_eq!(ZSTD_dStage::ZSTDds_decodeSkippableHeader as i32, 6);
        assert_eq!(ZSTD_dStage::ZSTDds_skipFrame as i32, 7);
        assert_eq!(ZSTD_dictUses_e::ZSTD_use_indefinitely as i32, -1);
        assert_eq!(ZSTD_dictUses_e::ZSTD_dont_use as i32, 0);
        assert_eq!(ZSTD_dictUses_e::ZSTD_use_once as i32, 1);
    }

    #[test]
    fn nextSrcSizeWithInputSize_and_isSkipFrame_match_stage_rules() {
        use crate::decompress::zstd_decompress_block::blockType_e;

        let mut dctx = ZSTD_DCtx::new();
        dctx.expected = 64;
        dctx.stage = ZSTD_dStage::ZSTDds_decodeBlockHeader;
        assert_eq!(ZSTD_nextSrcSizeToDecompressWithInputSize(&dctx, 7), 64);
        assert_eq!(ZSTD_isSkipFrame(&dctx), 0);

        dctx.stage = ZSTD_dStage::ZSTDds_decompressBlock;
        dctx.bType = blockType_e::bt_compressed;
        assert_eq!(ZSTD_nextSrcSizeToDecompressWithInputSize(&dctx, 7), 64);

        dctx.bType = blockType_e::bt_raw;
        assert_eq!(ZSTD_nextSrcSizeToDecompressWithInputSize(&dctx, 7), 7);
        assert_eq!(ZSTD_nextSrcSizeToDecompressWithInputSize(&dctx, 128), 64);

        dctx.stage = ZSTD_dStage::ZSTDds_skipFrame;
        assert_eq!(ZSTD_isSkipFrame(&dctx), 1);
    }

    #[test]
    fn format_e_and_frameType_e_discriminants_match_upstream() {
        // Upstream wire-level values:
        //   ZSTD_f_zstd1 = 0, ZSTD_f_zstd1_magicless = 1 (zstd.h:1385)
        //   ZSTD_frame = 0, ZSTD_skippableFrame = 1     (zstd.h:1510)
        // These show up as `ZSTD_FrameHeader.frameType` fields and
        // `ZSTD_getFrameHeader_advanced` args — FFI callers pass the
        // raw integer values. Lock the discriminants.
        assert_eq!(ZSTD_format_e::ZSTD_f_zstd1 as i32, 0);
        assert_eq!(ZSTD_format_e::ZSTD_f_zstd1_magicless as i32, 1);
        assert_eq!(ZSTD_FrameType_e::ZSTD_frame as i32, 0);
        assert_eq!(ZSTD_FrameType_e::ZSTD_skippableFrame as i32, 1);
    }

    #[test]
    fn DResetDirective_discriminants_match_upstream() {
        // Decoder-side alias of `ZSTD_ResetDirective` — same
        // upstream discriminants (zstd.h:589): 1/2/3.
        assert_eq!(ZSTD_DResetDirective::ZSTD_reset_session_only as i32, 1);
        assert_eq!(ZSTD_DResetDirective::ZSTD_reset_parameters as i32, 2);
        assert_eq!(
            ZSTD_DResetDirective::ZSTD_reset_session_and_parameters as i32,
            3,
        );
    }

    #[test]
    fn dParameter_discriminants_match_upstream_zstd_h() {
        // Pin the `ZSTD_dParameter` C-ABI values. Mirror of the
        // compressor-side gate: drift here silently mis-routes FFI
        // callers.
        assert_eq!(ZSTD_dParameter::ZSTD_d_windowLogMax as i32, 100);
        // `ZSTD_d_format` = `ZSTD_d_experimentalParam1` = 1000.
        assert_eq!(ZSTD_dParameter::ZSTD_d_format as i32, 1000);
        // `ZSTD_d_forceIgnoreChecksum` = `ZSTD_d_experimentalParam3` = 1002.
        assert_eq!(ZSTD_dParameter::ZSTD_d_forceIgnoreChecksum as i32, 1002);
    }

    #[test]
    fn DCtx_setParameter_d_format_round_trips_through_getParameter() {
        // Upstream exposes format as `ZSTD_d_format` — set via
        // `ZSTD_DCtx_setParameter(d_format, value)` and read back via
        // `ZSTD_DCtx_getParameter`. Our port now mirrors that path
        // so callers who use the parametric API (not just the direct
        // `ZSTD_DCtx_setFormat` helper) land on the same state.
        use crate::common::error::{ERR_getErrorCode, ERR_isError, ErrorCode};
        let mut dctx = ZSTD_DCtx::new();
        let mut value = 0i32;

        // Default is zstd1.
        assert_eq!(
            ZSTD_DCtx_getParameter(&dctx, ZSTD_dParameter::ZSTD_d_format, &mut value),
            0,
        );
        assert_eq!(value, ZSTD_format_e::ZSTD_f_zstd1 as i32);

        // Flip to magicless via the parametric setter.
        assert_eq!(
            ZSTD_DCtx_setParameter(
                &mut dctx,
                ZSTD_dParameter::ZSTD_d_format,
                ZSTD_format_e::ZSTD_f_zstd1_magicless as i32,
            ),
            0,
        );
        assert_eq!(dctx.format, ZSTD_format_e::ZSTD_f_zstd1_magicless);

        // Getter reports it back.
        assert_eq!(
            ZSTD_DCtx_getParameter(&dctx, ZSTD_dParameter::ZSTD_d_format, &mut value),
            0,
        );
        assert_eq!(value, ZSTD_format_e::ZSTD_f_zstd1_magicless as i32);

        // Out-of-bounds values must be rejected, not silently clamped.
        let rc = ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_format, 42);
        assert!(ERR_isError(rc));
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::ParameterOutOfBound);
    }

    #[test]
    fn DCtx_reset_parameters_clears_magicless_format() {
        // Symmetric to the compressor-side gate: a dctx `reset(parameters)`
        // must restore the default zstd1 format. session_only must NOT
        // touch it — upstream keeps format as a param, not session state.
        let mut dctx = ZSTD_DCtx::new();
        ZSTD_DCtx_setFormat(&mut dctx, ZSTD_format_e::ZSTD_f_zstd1_magicless);
        assert_eq!(dctx.format, ZSTD_format_e::ZSTD_f_zstd1_magicless);

        // The stream hint follows the format; the bufferless stage needs a
        // `ZSTD_decompressBegin()` (S39: a fresh context expects nothing).
        assert_eq!(ZSTD_resetDStream(&mut dctx), 1);
        assert_eq!(dctx.format, ZSTD_format_e::ZSTD_f_zstd1_magicless);
        assert_eq!(ZSTD_decompressBegin(&mut dctx), 0);
        assert_eq!(ZSTD_nextSrcSizeToDecompress(&dctx), 1);

        ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_parameters);
        assert_eq!(dctx.format, ZSTD_format_e::ZSTD_f_zstd1);

        ZSTD_DCtx_setFormat(&mut dctx, ZSTD_format_e::ZSTD_f_zstd1_magicless);
        ZSTD_DCtx_reset(
            &mut dctx,
            ZSTD_DResetDirective::ZSTD_reset_session_and_parameters,
        );
        assert_eq!(dctx.format, ZSTD_format_e::ZSTD_f_zstd1);
        let frame = [0x28, 0xb5, 0x2f, 0xfd, 0x20, 0, 1, 0, 0];
        let mut pos = 0;
        assert_eq!(ZSTD_decompressBegin(&mut dctx), 0);
        assert_eq!(ZSTD_nextSrcSizeToDecompress(&dctx), 5);
        while pos < frame.len() {
            let size = ZSTD_nextSrcSizeToDecompress(&dctx);
            assert_ne!(size, 0);
            assert_eq!(
                ZSTD_decompressContinue(&mut dctx, &mut [], &frame[pos..pos + size]),
                0,
            );
            pos += size;
        }
        assert_eq!(ZSTD_nextSrcSizeToDecompress(&dctx), 0);
    }

    #[test]
    fn DCtx_setFormat_stashes_format_on_dctx() {
        // `ZSTD_DCtx_setFormat` now stores the format on the DCtx.
        // Contract: setter returns 0 and the field persists for
        // frame-header parsing (which reads `dctx.format` via
        // `ZSTD_startingInputLength`).
        use crate::common::error::ERR_isError;
        let mut dctx = ZSTD_DCtx::default();
        assert_eq!(dctx.format, ZSTD_format_e::ZSTD_f_zstd1);
        let rc = ZSTD_DCtx_setFormat(&mut dctx, ZSTD_format_e::ZSTD_f_zstd1_magicless);
        assert!(!ERR_isError(rc));
        assert_eq!(dctx.format, ZSTD_format_e::ZSTD_f_zstd1_magicless);
    }

    #[test]
    fn initDStream_hint_honors_magicless_format() {
        // `ZSTD_initDStream` / `ZSTD_resetDStream` return
        // `ZSTD_startingInputLength(dctx.format)` — upstream's first-
        // read hint for a streaming decoder. Previously our port
        // hardcoded `ZSTD_f_zstd1` (= 5 bytes: 4-byte magic + 1-byte
        // FHD). A magicless-mode dctx should instead get 1 (FHD only).
        let mut dctx = ZSTD_DCtx::default();
        assert_eq!(ZSTD_initDStream(&mut dctx), 5);
        assert_eq!(ZSTD_resetDStream(&mut dctx), 5);
        dctx.format = ZSTD_format_e::ZSTD_f_zstd1_magicless;
        assert_eq!(ZSTD_initDStream(&mut dctx), 1);
        assert_eq!(ZSTD_resetDStream(&mut dctx), 1);
    }

    #[test]
    fn decompress_usingDict_honors_magicless_format_on_dctx() {
        // Parity gate: when a caller sets `dctx.format = magicless`
        // on the dctx and passes a magicless frame + raw dict to
        // `ZSTD_decompress_usingDict`, the decode must succeed.
        // Before `ZSTD_decompressFrame_withOpStart` learned about
        // format, this path hardcoded zstd1 and a magicless frame
        // would be rejected by the header probe.
        use crate::common::error::ERR_isError;
        use crate::compress::zstd_compress::{
            ZSTD_CCtx_setFormat, ZSTD_createCCtx, ZSTD_endStream, ZSTD_initCStream_usingDict,
        };

        let dict = b"usingDict-magicless-parity-dict-bytes ".repeat(4);
        let src = b"payload-referencing-usingDict-magicless-parity-dict-bytes ".repeat(6);
        let mut cctx = ZSTD_createCCtx().unwrap();
        assert_eq!(
            ZSTD_CCtx_setFormat(&mut cctx, ZSTD_format_e::ZSTD_f_zstd1_magicless),
            ZSTD_format_e::ZSTD_f_zstd1_magicless as usize,
        );
        ZSTD_initCStream_usingDict(&mut cctx, &dict, 3);

        let mut compressed = vec![0u8; 4096];
        let mut cp = 0usize;
        let mut sp = 0usize;
        let _ = crate::compress::zstd_compress::ZSTD_compressStream(
            &mut cctx,
            &mut compressed,
            &mut cp,
            &src,
            &mut sp,
        );
        loop {
            let r = ZSTD_endStream(&mut cctx, &mut compressed, &mut cp);
            assert!(!ERR_isError(r));
            if r == 0 {
                break;
            }
        }
        compressed.truncate(cp);

        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(
            ZSTD_DCtx_setFormat(&mut dctx, ZSTD_format_e::ZSTD_f_zstd1_magicless),
            0,
        );
        let mut out = vec![0u8; src.len() + 128];
        let d = ZSTD_decompress_usingDict(&mut dctx, &mut out, &compressed, &dict);
        assert!(!ERR_isError(d), "decode err: {d:#x}");
        assert_eq!(&out[..d], &src[..]);
    }

    #[test]
    fn decompressStream_honors_magicless_format() {
        // Streaming decoder parity gate: the streaming path measures
        // frame size via `findFrameCompressedSize` — previously that
        // call was hardcoded to the zstd1 format, so magicless-format
        // dctxs would reject valid magicless bytes as malformed. After
        // the fix the streaming path threads `dctx.format` through.
        use crate::common::error::ERR_isError;
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};
        let src = b"streaming-magicless-decode-parity-payload ".repeat(10);
        let mut framed = vec![0u8; ZSTD_compressBound(src.len())];
        let c_sz = ZSTD_compress(&mut framed, &src, 3);
        assert!(!ERR_isError(c_sz));
        framed.truncate(c_sz);
        let magicless = framed[4..].to_vec();

        let mut dctx = ZSTD_DCtx::new();
        let _ = ZSTD_DCtx_setFormat(&mut dctx, ZSTD_format_e::ZSTD_f_zstd1_magicless);
        ZSTD_initDStream(&mut dctx);

        let mut out = vec![0u8; src.len() + 64];
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let _hint =
            ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &magicless, &mut in_pos);
        for _ in 0..8 {
            if out_pos >= src.len() {
                break;
            }
            let _ = ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &[], &mut 0usize);
        }
        assert_eq!(&out[..out_pos], &src[..]);
    }

    fn magicless_rle_frame(content_size: usize, value: u8) -> Vec<u8> {
        use crate::common::mem::MEM_writeLE24;
        use crate::compress::zstd_compress::{
            ZSTD_FrameParameters, ZSTD_writeFrameHeader_advanced, ZSTD_FRAMEHEADERSIZE_MAX,
        };
        use crate::decompress::zstd_decompress_block::blockType_e;

        let fparams = ZSTD_FrameParameters {
            contentSizeFlag: 1,
            checksumFlag: 0,
            noDictIDFlag: 1,
        };
        let mut header = [0u8; ZSTD_FRAMEHEADERSIZE_MAX];
        let hsize = ZSTD_writeFrameHeader_advanced(
            &mut header,
            &fparams,
            17,
            content_size as u64,
            0,
            ZSTD_format_e::ZSTD_f_zstd1_magicless,
        );
        assert!(!crate::common::error::ERR_isError(hsize));

        let mut frame = Vec::with_capacity(hsize + 4);
        frame.extend_from_slice(&header[..hsize]);
        let block_header =
            1u32 | ((blockType_e::bt_rle as u32) << 1) | ((content_size as u32) << 3);
        let mut bh = [0u8; 3];
        MEM_writeLE24(&mut bh, block_header);
        frame.extend_from_slice(&bh);
        frame.push(value);
        frame
    }

    fn no_fcs_rle_frame(content_size: usize, value: u8) -> Vec<u8> {
        use crate::common::mem::MEM_writeLE24;
        use crate::decompress::zstd_decompress_block::blockType_e;

        let mut frame = Vec::new();
        frame.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
        frame.push(0x00); // non-single-segment, fcsID=0 => no FCS field
        frame.push(0x40); // window descriptor large enough for this block
        let block_header =
            1u32 | ((blockType_e::bt_rle as u32) << 1) | ((content_size as u32) << 3);
        let mut bh = [0u8; 3];
        MEM_writeLE24(&mut bh, block_header);
        frame.extend_from_slice(&bh);
        frame.push(value);
        frame
    }

    #[test]
    fn decompressStream_magicless_declared_fcs_allocates_from_format_aware_header() {
        let content_size = 2048usize;
        let frame = magicless_rle_frame(content_size, b'M');
        assert!(content_size > frame.len() * 32);

        let mut dctx = ZSTD_DCtx::new();
        let _ = ZSTD_DCtx_setFormat(&mut dctx, ZSTD_format_e::ZSTD_f_zstd1_magicless);
        ZSTD_initDStream(&mut dctx);

        let mut out = vec![0u8; content_size];
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let hint = ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &frame, &mut in_pos);
        assert!(
            !crate::common::error::ERR_isError(hint),
            "stream decode failed: {}",
            crate::common::error::ERR_getErrorName(hint)
        );
        assert_eq!(in_pos, frame.len());
        assert_eq!(out_pos, content_size);
        assert!(out.iter().all(|&b| b == b'M'));
    }

    #[test]
    fn decompressStream_unknown_fcs_high_ratio_uses_frame_bound_not_32x() {
        let content_size = 4096usize;
        let frame = no_fcs_rle_frame(content_size, b'R');
        assert_eq!(ZSTD_getFrameContentSize(&frame), ZSTD_CONTENTSIZE_UNKNOWN);
        assert!(content_size > frame.len() * 32);

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_initDStream(&mut dctx);
        let mut out = vec![0u8; content_size];
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let hint = ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &frame, &mut in_pos);
        assert!(
            !crate::common::error::ERR_isError(hint),
            "stream decode failed: {}",
            crate::common::error::ERR_getErrorName(hint)
        );
        assert_eq!(in_pos, frame.len());
        assert_eq!(out_pos, content_size);
        assert!(out.iter().all(|&b| b == b'R'));
    }

    #[test]
    fn decompressStream_bad_magic_is_error_not_input_hint() {
        let mut dctx = ZSTD_DCtx::new();
        ZSTD_initDStream(&mut dctx);
        let mut out = [0u8; 16];
        let mut out_pos = 0usize;
        let mut in_pos = 0usize;
        let rc = ZSTD_decompressStream(
            &mut dctx,
            &mut out,
            &mut out_pos,
            &[0xFF, 0x00, 0x00, 0x00, 0x00],
            &mut in_pos,
        );
        assert!(crate::common::error::ERR_isError(rc));
        assert_eq!(
            crate::common::error::ERR_getErrorCode(rc),
            ErrorCode::PrefixUnknown
        );
    }

    #[test]
    fn decompressStream_partial_header_returns_missing_prefix_hint() {
        let mut dctx = ZSTD_DCtx::new();
        ZSTD_initDStream(&mut dctx);
        let mut out = [0u8; 16];
        let mut out_pos = 0usize;
        let mut in_pos = 0usize;
        let rc = ZSTD_decompressStream(
            &mut dctx,
            &mut out,
            &mut out_pos,
            &[0x28, 0xB5],
            &mut in_pos,
        );
        // Upstream hint: remaining minimum header bytes + next block header.
        assert_eq!(
            rc,
            ZSTD_FRAMEHEADERSIZE_MIN(dctx.format) - 2
                + crate::decompress::zstd_decompress_block::ZSTD_blockHeaderSize
        );
        assert_eq!(in_pos, 2);
        assert_eq!(out_pos, 0);
    }

    #[test]
    fn decompress_usingDict_magicless_declared_fcs_allocates_from_format_aware_header() {
        let content_size = 2048usize;
        let frame = magicless_rle_frame(content_size, b'D');
        assert!(content_size > frame.len() * 32);

        let mut dctx = ZSTD_DCtx::new();
        let _ = ZSTD_DCtx_setFormat(&mut dctx, ZSTD_format_e::ZSTD_f_zstd1_magicless);
        let mut out = vec![0u8; content_size];
        let decoded = ZSTD_decompress_usingDict(&mut dctx, &mut out, &frame, &[]);
        assert!(
            !crate::common::error::ERR_isError(decoded),
            "prepared-dict decode failed: {}",
            crate::common::error::ERR_getErrorName(decoded)
        );
        assert_eq!(decoded, content_size);
        assert!(out.iter().all(|&b| b == b'D'));
    }

    #[test]
    fn decompressFrame_honors_magicless_format() {
        // Real parity gate: compress a payload with upstream zstd1
        // format → strip the 4-byte magic → set dctx.format to
        // ZSTD_f_zstd1_magicless → decode. The decoder must accept
        // the magicless bytes and reconstruct the original payload.
        use crate::common::xxhash::XXH64_state_t;
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};
        use crate::decompress::zstd_decompress_block::{
            ZSTD_DCtx, ZSTD_buildDefaultSeqTables, ZSTD_decoder_entropy_rep,
        };

        let src = b"Hello, magicless zstd world! 0123456789";
        let mut zstd_framed = vec![0u8; ZSTD_compressBound(src.len())];
        let c_sz = ZSTD_compress(&mut zstd_framed, src, 1);
        assert!(!crate::common::error::ERR_isError(c_sz));
        zstd_framed.truncate(c_sz);

        // Strip the 4-byte magic to make it magicless.
        let magicless = &zstd_framed[4..];

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_buildDefaultSeqTables(&mut dctx);
        let rc = ZSTD_DCtx_setFormat(&mut dctx, ZSTD_format_e::ZSTD_f_zstd1_magicless);
        assert!(!crate::common::error::ERR_isError(rc));

        let mut out = vec![0u8; src.len()];
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut xxh = XXH64_state_t::default();
        let mut consumed = 0usize;
        let decoded = ZSTD_decompressFrame(
            &mut dctx,
            &mut rep,
            &mut xxh,
            &mut out,
            magicless,
            &mut consumed,
        );
        assert!(
            !crate::common::error::ERR_isError(decoded),
            "decompressFrame failed: {}",
            crate::common::error::ERR_getErrorName(decoded)
        );
        assert_eq!(decoded, src.len());
        assert_eq!(&out[..decoded], src);
        // Consumed must cover the magicless input exactly (no magic bytes).
        assert_eq!(consumed, magicless.len());
    }

    #[test]
    fn decompressContinue_rejects_wrong_chunk_size() {
        let mut dctx = ZSTD_DCtx::default();
        let mut dst = [0u8; 64];
        let src = b"some-input";
        let rc = ZSTD_decompressContinue(&mut dctx, &mut dst, src);
        assert!(crate::common::error::ERR_isError(rc));
        use crate::common::error::ERR_getErrorCode;
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::SrcSizeWrong);
    }

    #[test]
    fn decompressContinue_wrong_chunk_size_preserves_continuity_state() {
        let mut dctx = ZSTD_DCtx::default();
        let prefix = vec![0u8; 8];
        dctx.prefixStart = Some(prefix.as_ptr() as usize);
        dctx.previousDstEnd = Some(prefix.as_ptr() as usize + prefix.len());
        dctx.dictEnd = Some(prefix.as_ptr() as usize);
        dctx.virtualStart = Some(prefix.as_ptr() as usize);

        let before = (
            dctx.prefixStart,
            dctx.previousDstEnd,
            dctx.dictEnd,
            dctx.virtualStart,
        );
        let mut dst = [0u8; 64];
        let rc = ZSTD_decompressContinue(&mut dctx, &mut dst, b"wrong-size");

        assert!(crate::common::error::ERR_isError(rc));
        use crate::common::error::ERR_getErrorCode;
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::SrcSizeWrong);
        assert_eq!(
            (
                dctx.prefixStart,
                dctx.previousDstEnd,
                dctx.dictEnd,
                dctx.virtualStart,
            ),
            before
        );
    }

    fn raw_block_frame_for_continue(payload: &[u8], checksum: bool) -> Vec<u8> {
        use crate::common::mem::{MEM_writeLE24, MEM_writeLE32};
        use crate::common::xxhash::{XXH64_digest, XXH64_reset, XXH64_state_t, XXH64_update};
        use crate::compress::zstd_compress::{
            ZSTD_FrameParameters, ZSTD_writeFrameHeader, ZSTD_FRAMEHEADERSIZE_MAX,
        };

        let fparams = ZSTD_FrameParameters {
            contentSizeFlag: 1,
            checksumFlag: checksum as u32,
            noDictIDFlag: 1,
        };
        let mut header = [0u8; ZSTD_FRAMEHEADERSIZE_MAX];
        let hsize = ZSTD_writeFrameHeader(&mut header, &fparams, 17, payload.len() as u64, 0);
        assert!(!crate::common::error::ERR_isError(hsize));

        let mut frame =
            Vec::with_capacity(hsize + 3 + payload.len() + if checksum { 4 } else { 0 });
        frame.extend_from_slice(&header[..hsize]);
        let block_header = 1u32 | ((payload.len() as u32) << 3);
        let mut bh = [0u8; 3];
        MEM_writeLE24(&mut bh, block_header);
        frame.extend_from_slice(&bh);
        frame.extend_from_slice(payload);

        if checksum {
            let mut xxh = XXH64_state_t::default();
            XXH64_reset(&mut xxh, 0);
            XXH64_update(&mut xxh, payload);
            let mut check = [0u8; 4];
            MEM_writeLE32(&mut check, XXH64_digest(&xxh) as u32);
            frame.extend_from_slice(&check);
        }
        frame
    }

    #[test]
    fn decompressContinue_updates_previous_dst_end_after_zero_output_block() {
        let frame = no_fcs_rle_frame(0, 0x42);
        let mut dctx = ZSTD_DCtx::default();
        let mut out = vec![0u8; 16];
        let mut empty = [];
        let mut ip = 0usize;

        while ip < frame.len() {
            let chunk = ZSTD_nextSrcSizeToDecompress(&dctx);
            assert!(chunk > 0);
            let input_type = ZSTD_nextInputType(&dctx);
            let produced = if matches!(
                input_type,
                ZSTD_nextInputType_e::ZSTDnit_block | ZSTD_nextInputType_e::ZSTDnit_lastBlock
            ) {
                ZSTD_decompressContinue(&mut dctx, &mut out, &frame[ip..ip + chunk])
            } else {
                ZSTD_decompressContinue(&mut dctx, &mut empty, &frame[ip..ip + chunk])
            };
            assert!(
                !crate::common::error::ERR_isError(produced),
                "decompressContinue failed at ip={ip}: {}",
                crate::common::error::ERR_getErrorName(produced)
            );
            ip += chunk;
        }

        assert_eq!(ZSTD_nextSrcSizeToDecompress(&dctx), 0);
        assert_eq!(dctx.previousDstEnd, Some(out.as_ptr() as usize));
    }

    fn drive_continue_frame(frame: &[u8], out_capacity: usize) -> (ZSTD_DCtx, Vec<u8>, usize) {
        let mut dctx = ZSTD_DCtx::default();
        let mut out = vec![0u8; out_capacity];
        let mut ip = 0usize;
        let mut op = 0usize;

        while ip < frame.len() {
            let chunk = ZSTD_nextSrcSizeToDecompress(&dctx);
            assert!(
                chunk > 0,
                "decoder reported completion before consuming frame"
            );
            let produced =
                ZSTD_decompressContinue(&mut dctx, &mut out[op..], &frame[ip..ip + chunk]);
            assert!(
                !crate::common::error::ERR_isError(produced),
                "decompressContinue failed at ip={ip}: {}",
                crate::common::error::ERR_getErrorName(produced)
            );
            ip += chunk;
            op += produced;
        }

        (dctx, out, op)
    }

    #[test]
    fn decompressContinue_roundtrips_single_raw_block_frame() {
        let payload = b"legacy continue raw block";
        let frame = raw_block_frame_for_continue(payload, false);
        let (dctx, out, op) = drive_continue_frame(&frame, payload.len());

        assert_eq!(op, payload.len());
        assert_eq!(&out[..op], payload);
        assert_eq!(ZSTD_nextSrcSizeToDecompress(&dctx), 0);
        assert_eq!(dctx.previousDstEnd, Some(out.as_ptr() as usize + op));
    }

    #[test]
    fn decompressContinue_checksum_completion_reports_zero_next_src_size() {
        let payload = b"legacy continue checksum raw block";
        let frame = raw_block_frame_for_continue(payload, true);
        let (dctx, out, op) = drive_continue_frame(&frame, payload.len());

        assert_eq!(op, payload.len());
        assert_eq!(&out[..op], payload);
        assert_eq!(ZSTD_nextSrcSizeToDecompress(&dctx), 0);
        assert_eq!(dctx.stage, ZSTD_dStage::ZSTDds_getFrameHeaderSize);
        assert_eq!(dctx.previousDstEnd, Some(out.as_ptr() as usize + op));
    }

    #[test]
    fn decompressContinue_accepts_partial_raw_block_input() {
        let payload = b"legacy continue accepts partial raw block chunks";
        let frame = raw_block_frame_for_continue(payload, false);
        let mut dctx = ZSTD_DCtx::default();
        let mut out = vec![0u8; payload.len()];
        let mut ip = 0usize;
        let mut op = 0usize;

        while ZSTD_nextInputType(&dctx) != ZSTD_nextInputType_e::ZSTDnit_lastBlock {
            let chunk = ZSTD_nextSrcSizeToDecompress(&dctx);
            assert!(chunk > 0);
            let produced =
                ZSTD_decompressContinue(&mut dctx, &mut out[op..], &frame[ip..ip + chunk]);
            assert!(
                !crate::common::error::ERR_isError(produced),
                "setup chunk failed: {}",
                crate::common::error::ERR_getErrorName(produced)
            );
            ip += chunk;
            op += produced;
        }

        let first = payload.len() / 3;
        assert_eq!(
            ZSTD_nextSrcSizeToDecompressWithInputSize(&dctx, first),
            first
        );
        let produced = ZSTD_decompressContinue(&mut dctx, &mut out[op..], &frame[ip..ip + first]);
        assert!(
            !crate::common::error::ERR_isError(produced),
            "partial raw chunk failed: {}",
            crate::common::error::ERR_getErrorName(produced)
        );
        assert_eq!(produced, first);
        assert_eq!(
            dctx.previousDstEnd,
            Some(out[op..].as_ptr() as usize + produced)
        );
        ip += first;
        op += produced;

        let remaining = payload.len() - first;
        assert_eq!(
            ZSTD_nextSrcSizeToDecompressWithInputSize(&dctx, remaining),
            remaining
        );
        let produced =
            ZSTD_decompressContinue(&mut dctx, &mut out[op..], &frame[ip..ip + remaining]);
        assert!(
            !crate::common::error::ERR_isError(produced),
            "final raw chunk failed: {}",
            crate::common::error::ERR_getErrorName(produced)
        );
        op += produced;

        assert_eq!(&out[..op], payload);
        assert_eq!(ZSTD_nextSrcSizeToDecompress(&dctx), 0);
        assert_eq!(dctx.stage, ZSTD_dStage::ZSTDds_getFrameHeaderSize);
        assert_eq!(dctx.previousDstEnd, Some(out.as_ptr() as usize + op));
    }

    #[test]
    fn decompressContinue_skippable_completion_reports_zero_next_src_size() {
        let payload = b"metadata payload";
        let mut frame = Vec::new();
        frame.extend_from_slice(&(ZSTD_MAGIC_SKIPPABLE_START | 3).to_le_bytes());
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(payload);

        let (dctx, _out, op) = drive_continue_frame(&frame, 1);
        assert_eq!(op, 0);
        assert_eq!(ZSTD_nextSrcSizeToDecompress(&dctx), 0);
        assert_eq!(dctx.stage, ZSTD_dStage::ZSTDds_getFrameHeaderSize);
    }

    #[test]
    fn decompressContinue_multi_block_with_independent_dst_buffers() {
        // Build a multi-block compressed frame whose later blocks
        // back-reference earlier blocks. Drive it through
        // `ZSTD_decompressContinue` while handing each block a *fresh*
        // `dst` slice — the prior block's bytes do not live in
        // `dst[..op_start]`, so the only way back-references can
        // resolve is via the rolling history buffer in `dctx`.
        //
        // This is the regression gate for the dctx.historyBuffer +
        // ext-dict wiring in `ZSTD_execSequence`.
        use crate::compress::zstd_compress::ZSTD_compress;

        // Strong cross-block repetition: a 64 KB unique preamble
        // followed by 8 copies of itself, total ~576 KB. At standard
        // block size 128 KB, blocks 2..=4 will reference into earlier
        // blocks' bytes. Every block boundary will see at least one
        // long back-reference cross it.
        let chunk: Vec<u8> = (0..65_536u32)
            .map(|i| ((i * 17 + 3) & 0xFF) as u8)
            .collect();
        let mut payload = chunk.clone();
        for _ in 0..8 {
            payload.extend_from_slice(&chunk);
        }

        let mut compressed = vec![0u8; payload.len() + 1024];
        let n = ZSTD_compress(&mut compressed, &payload, 1);
        assert!(
            !crate::common::error::ERR_isError(n),
            "compress failed: {}",
            crate::common::error::ERR_getErrorName(n)
        );
        compressed.truncate(n);

        // Drive ZSTD_decompressContinue chunk-by-chunk; for each
        // decompressBlock stage, allocate a brand-new Vec for the
        // block output so prior-block bytes are NOT visible to the
        // sequence executor through `dst`. Concatenate the per-call
        // outputs to verify the full frame.
        let mut dctx = ZSTD_DCtx::default();
        let mut ip = 0usize;
        let mut decoded: Vec<u8> = Vec::with_capacity(payload.len());

        while ip < compressed.len() {
            let chunk = ZSTD_nextSrcSizeToDecompress(&dctx);
            if chunk == 0 {
                break;
            }
            // Allocate a fresh buffer big enough for any block.
            let block_max = dctx
                .fParams
                .blockSizeMax
                .max(crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX as u32)
                as usize;
            let mut block_dst = vec![0u8; block_max + 64];
            let produced =
                ZSTD_decompressContinue(&mut dctx, &mut block_dst, &compressed[ip..ip + chunk]);
            assert!(
                !crate::common::error::ERR_isError(produced),
                "decompressContinue at ip={ip}, chunk={chunk}: {}",
                crate::common::error::ERR_getErrorName(produced)
            );
            decoded.extend_from_slice(&block_dst[..produced]);
            ip += chunk;
        }

        assert_eq!(decoded.len(), payload.len(), "decoded length mismatch");
        assert_eq!(decoded, payload, "decoded bytes differ from payload");
    }

    #[test]
    fn stream_workspace_shrinks_across_session_resets() {
        use crate::common::zstd_internal::ZSTD_WORKSPACETOOLARGE_MAXDURATION;

        let frame = make_raw_hello_frame();
        let headerSize = ZSTD_FRAMEHEADERSIZE_MIN(ZSTD_format_e::ZSTD_f_zstd1);
        let mut dctx = ZSTD_createDCtx();
        dctx.stream_in_buffer.resize(1024, 0);
        dctx.outBuffSize = 1024;
        dctx.historyBuffer.reserve_exact(1024);
        dctx.oversizedDuration = ZSTD_WORKSPACETOOLARGE_MAXDURATION - 2;

        for _ in 0..2 {
            assert_eq!(ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_session_only), 0);
            let mut out = [0; 5];
            let mut op = 0;
            let mut hp = 0;
            let rc = ZSTD_decompressStream(&mut dctx, &mut out, &mut op, &frame[..headerSize], &mut hp);
            assert!(!crate::common::error::ERR_isError(rc));
            assert_eq!(hp, headerSize);
            let mut ip = 0;
            assert_eq!(ZSTD_decompressStream(&mut dctx, &mut out, &mut op, &frame[headerSize..], &mut ip), 0);
            assert_eq!(&out, b"HELLO");
        }

        assert!(dctx.stream_in_buffer.len() < 1024);
        assert!(dctx.historyBuffer.capacity() < 1024);
    }

    #[test]
    fn stream_workspace_helpers_track_overflow_and_continue_wrapper() {
        use crate::common::mem::MEM_writeLE24;
        use crate::compress::zstd_compress::{
            ZSTD_FrameParameters, ZSTD_writeFrameHeader, ZSTD_FRAMEHEADERSIZE_MAX,
        };

        let mut dctx = ZSTD_DCtx::default();
        dctx.stream_in_buffer = vec![0u8; 128];
        dctx.outBuffSize = 128;
        assert_eq!(ZSTD_DCtx_isOverflow(&dctx, 16, 16), 1);
        ZSTD_DCtx_updateOversizedDuration(&mut dctx, 16, 16);
        assert_eq!(dctx.oversizedDuration, 1);
        ZSTD_DCtx_updateOversizedDuration(&mut dctx, 1024, 1024);
        assert_eq!(dctx.oversizedDuration, 0);
        assert_eq!(ZSTD_checkOutBuffer(&dctx, &[], 0), 0);

        let payload = b"continue-stream wrapper";
        let fparams = ZSTD_FrameParameters {
            contentSizeFlag: 1,
            checksumFlag: 0,
            noDictIDFlag: 1,
        };
        let mut header = [0u8; ZSTD_FRAMEHEADERSIZE_MAX];
        let hsize = ZSTD_writeFrameHeader(&mut header, &fparams, 17, payload.len() as u64, 0);
        assert!(!crate::common::error::ERR_isError(hsize));

        let mut frame = Vec::new();
        frame.extend_from_slice(&header[..hsize]);
        let blockHeader = 1u32 | ((payload.len() as u32) << 3);
        let mut bh = [0u8; 3];
        MEM_writeLE24(&mut bh, blockHeader);
        frame.extend_from_slice(&bh);
        frame.extend_from_slice(payload);

        let mut zds = ZSTD_DCtx::default();
        // The `outBuff` size `zdss_loadHeader` would set for this frame
        // (blocks are decoded with upstream's `outBuffSize - outStart`).
        zds.outBuffSize = payload.len();
        let mut out = vec![0u8; payload.len()];
        let mut ip = 0usize;
        let mut op = 0usize;
        while ip < frame.len() {
            let chunk = ZSTD_nextSrcSizeToDecompress(&zds);
            let rc = ZSTD_decompressContinueStream(
                &mut zds,
                &mut out,
                &mut op,
                &frame[ip..ip + chunk],
                chunk,
            );
            assert!(
                !crate::common::error::ERR_isError(rc),
                "continue stream failed at ip={ip}: {}",
                crate::common::error::ERR_getErrorName(rc)
            );
            ip += chunk;
            if zds.streamStage == ZSTD_dStreamStage::zdss_flush {
                let n = zds.outEnd - zds.outStart;
                out[op..op + n].copy_from_slice(&zds.historyBuffer[zds.outStart..zds.outEnd]);
                op += n;
            }
        }
        assert_eq!(&out[..op], payload);
    }

    #[test]
    fn decodeFrameHeader_sets_checksum_and_rejects_wrong_dict() {
        use crate::common::error::ERR_getErrorCode;
        use crate::compress::zstd_compress::{
            ZSTD_FrameParameters, ZSTD_writeFrameHeader, ZSTD_FRAMEHEADERSIZE_MAX,
        };

        let fparams = ZSTD_FrameParameters {
            contentSizeFlag: 1,
            checksumFlag: 1,
            noDictIDFlag: 0,
        };
        let mut header = [0u8; ZSTD_FRAMEHEADERSIZE_MAX];
        let hsize = ZSTD_writeFrameHeader(&mut header, &fparams, 17, 11, 0x1234);
        assert!(!crate::common::error::ERR_isError(hsize));

        let mut dctx = ZSTD_DCtx::default();
        dctx.dictID = 0x1234;
        let rc = ZSTD_decodeFrameHeader(&mut dctx, &header[..hsize], hsize);
        assert_eq!(rc, 0);
        assert_eq!(dctx.fParams.dictID, 0x1234);
        assert_eq!(dctx.validateChecksum, 1);
        // S75: the frame header is counted by the callers (upstream 24a1aff15).
        assert_eq!(dctx.processedCSize, 0);

        let mut wrong = ZSTD_DCtx::default();
        wrong.dictID = 0x5678;
        let rc = ZSTD_decodeFrameHeader(&mut wrong, &header[..hsize], hsize);
        assert!(crate::common::error::ERR_isError(rc));
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::DictionaryWrong);
    }

    #[test]
    fn getDDict_and_refDictContent_follow_upstream_lifecycle() {
        let mut dctx = ZSTD_DCtx::default();
        let dict = b"raw dictionary bytes";

        assert_eq!(ZSTD_refDictContent(&mut dctx, dict), 0);
        assert_eq!(dctx.prefixStart, Some(dict.as_ptr() as usize));
        assert_eq!(
            dctx.previousDstEnd,
            Some(dict.as_ptr() as usize + dict.len())
        );
        assert_eq!(dctx.stream_dict, dict);

        assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, dict), 0);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_once);
        let used = ZSTD_getDDict(&mut dctx).expect("one-shot dict");
        assert_eq!(crate::decompress::zstd_ddict::ZSTD_DDict_dictContent(&used), dict);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);
        assert!(ZSTD_getDDict(&mut dctx).is_none());
        assert!(dctx.ddict.is_none());
    }

    #[test]
    fn ddict_hashset_inserts_replaces_and_expands() {
        use crate::compress::zstd_compress::ZSTD_customMem;
        use crate::decompress::zstd_ddict::ZSTD_DDict;

        fn make_ddict(dictID: u32, content: &[u8]) -> ZSTD_DDict {
            let mut dict = vec![0u8; ZSTD_FRAMEIDSIZE + 4];
            crate::common::mem::MEM_writeLE32(&mut dict[..4], ZSTD_MAGIC_DICTIONARY);
            crate::common::mem::MEM_writeLE32(
                &mut dict[ZSTD_FRAMEIDSIZE..ZSTD_FRAMEIDSIZE + 4],
                dictID,
            );
            dict.extend_from_slice(content);
            ZSTD_DDict::raw_with_dict_id(dictID, &dict)
        }

        let first = make_ddict(7, b"first");
        let replacement = make_ddict(7, b"replacement");
        let mut set = ZSTD_createDDictHashSet(ZSTD_customMem::default()).unwrap();
        assert_eq!(
            ZSTD_DDictHashSet_addDDict(&mut set, &first, ZSTD_customMem::default()),
            0
        );
        assert_eq!(set.ddictPtrCount, 1);
        assert_eq!(
            crate::decompress::zstd_ddict::ZSTD_DDict_dictContent(
                ZSTD_DDictHashSet_getDDict(&set, 7).expect("first")
            ),
            crate::decompress::zstd_ddict::ZSTD_DDict_dictContent(&first)
        );

        assert_eq!(
            ZSTD_DDictHashSet_addDDict(&mut set, &replacement, ZSTD_customMem::default()),
            0
        );
        assert_eq!(set.ddictPtrCount, 1);
        assert_eq!(
            crate::decompress::zstd_ddict::ZSTD_DDict_dictContent(
                ZSTD_DDictHashSet_getDDict(&set, 7).expect("replacement")
            ),
            crate::decompress::zstd_ddict::ZSTD_DDict_dictContent(&replacement)
        );

        // S42: a 64-slot table grows at 75% load (when inserting entry 49).
        let many: Vec<Box<ZSTD_DDict>> = (100..160)
            .map(|id| Box::new(make_ddict(id, &[id as u8; 3])))
            .collect();
        for ddict in &many {
            assert_eq!(
                ZSTD_DDictHashSet_addDDict(&mut set, ddict.as_ref(), ZSTD_customMem::default()),
                0
            );
        }
        assert!(set.ddictPtrTableSize > DDICT_HASHSET_TABLE_BASE_SIZE);
        for ddict in &many {
            let found = ZSTD_DDictHashSet_getDDict(
                &set,
                crate::decompress::zstd_ddict::ZSTD_getDictID_fromDDict(ddict),
            )
            .expect("present");
            assert_eq!(
                crate::decompress::zstd_ddict::ZSTD_DDict_dictContent(found),
                crate::decompress::zstd_ddict::ZSTD_DDict_dictContent(ddict)
            );
        }
        assert!(ZSTD_DDictHashSet_getDDict(&set, 0xFFFF).is_none());

        let selected = ZSTD_DDictHashSet_getDDict(&set, 117)
            .expect("present")
            .clone();
        let mut dctx = ZSTD_DCtx::default();
        dctx.refMultipleDDicts =
            crate::compress::zstd_compress::ZSTD_refMultipleDDicts_e::ZSTD_rmd_refMultipleDDicts;
        dctx.ddictSet = Some(set);
        // The lookup is per frame: the single-DDict state does not change.
        let mut found = None;
        assert_eq!(ZSTD_DCtx_getFrameDDict(&dctx, 117, &mut found), 0);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);
        assert!(dctx.ddict.is_none());
        assert_eq!(
            crate::decompress::zstd_ddict::ZSTD_DDict_dictContent(&found.expect("selected")),
            crate::decompress::zstd_ddict::ZSTD_DDict_dictContent(&selected)
        );
        // Missing nonzero ID: dictionary_wrong; missing ID 0: no dictionary.
        let mut found = None;
        assert_eq!(
            crate::common::error::ERR_getErrorCode(ZSTD_DCtx_getFrameDDict(&dctx, 0xFFFF, &mut found)),
            ErrorCode::DictionaryWrong
        );
        assert_eq!(ZSTD_DCtx_getFrameDDict(&dctx, 0, &mut found), 0);
        assert!(found.is_none());
    }

    #[test]
    fn decoder_rejects_corrupted_xxh64_trailer_with_checksumWrong() {
        // Compress with a checksum, flip one byte of the XXH64 trailer,
        // and verify the decoder surfaces ChecksumWrong.
        use crate::compress::zstd_compress::{
            ZSTD_CCtx_setParameter, ZSTD_cParameter, ZSTD_compress2, ZSTD_compressBound,
            ZSTD_createCCtx,
        };

        let src: Vec<u8> = b"payload with xxh64 trailer ".repeat(40);
        let mut dst = vec![0u8; ZSTD_compressBound(src.len())];
        let mut cctx = ZSTD_createCCtx().unwrap();
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_checksumFlag, 1);
        let n = ZSTD_compress2(&mut cctx, &mut dst, &src);
        assert!(!crate::common::error::ERR_isError(n));
        dst.truncate(n);

        // Flip the last byte — the low 8 bits of the XXH64 trailer.
        let last = dst.len() - 1;
        dst[last] ^= 0x01;

        let mut out = vec![0u8; src.len() + 64];
        let rc = ZSTD_decompress(&mut out, &dst);
        assert!(
            crate::common::error::ERR_isError(rc),
            "decoder missed corrupted checksum (rc={rc})"
        );
        assert_eq!(
            crate::common::error::ERR_getErrorCode(rc),
            ErrorCode::ChecksumWrong,
        );
    }

    #[test]
    fn resetDStream_clears_streaming_state_and_returns_next_hint() {
        // Upstream `ZSTD_DCtx_reset(session_only)`: stream stage back to
        // `zdss_init`, no-progress counter cleared, returns
        // `ZSTD_startingInputLength(format)`. The dictionary survives.
        use crate::decompress::zstd_decompress_block::ZSTD_DCtx;
        let mut dctx = ZSTD_DCtx::new();
        dctx.streamStage = ZSTD_dStreamStage::zdss_flush;
        dctx.noForwardProgress = 3;
        dctx.stream_dict = b"sticky-dict".to_vec().into();

        let hint = ZSTD_resetDStream(&mut dctx);
        assert_eq!(hint, ZSTD_startingInputLength(ZSTD_format_e::ZSTD_f_zstd1));
        assert_eq!(hint, 5);
        assert_eq!(dctx.streamStage, ZSTD_dStreamStage::zdss_init);
        assert_eq!(dctx.noForwardProgress, 0);
        assert_eq!(dctx.stream_dict, b"sticky-dict");
    }

    #[test]
    fn multi_frame_roundtrip_across_3_frames_with_interleaved_skippables() {
        // Three regular frames with distinct payloads + two
        // skippable frames at start and middle. All five frames
        // must decode in order, skippable frames contributing no
        // output bytes.
        use crate::compress::zstd_compress::{
            ZSTD_compress, ZSTD_compressBound, ZSTD_writeSkippableFrame,
        };

        let payloads: [&[u8]; 3] = [
            b"payload-alpha ",
            b"payload-beta-is-a-bit-longer ",
            b"payload-gamma! ",
        ];

        let mut combined = Vec::new();
        let mut expected = Vec::new();
        // Skippable at start (meta).
        let mut skip = vec![0u8; 32];
        let n = ZSTD_writeSkippableFrame(&mut skip, b"leading", 0);
        combined.extend_from_slice(&skip[..n]);
        // First regular frame.
        for (i, payload) in payloads.iter().enumerate() {
            let bound = ZSTD_compressBound(payload.len());
            let mut c = vec![0u8; bound];
            let n = ZSTD_compress(&mut c, payload, 1);
            assert!(!crate::common::error::ERR_isError(n));
            combined.extend_from_slice(&c[..n]);
            expected.extend_from_slice(payload);
            // Interleave a skippable after frame 1 (between 1 and 2).
            if i == 0 {
                let mut skip2 = vec![0u8; 24];
                let n2 = ZSTD_writeSkippableFrame(&mut skip2, b"mid", 7);
                combined.extend_from_slice(&skip2[..n2]);
            }
        }

        let mut out = vec![0u8; expected.len() + 64];
        let d = ZSTD_decompress(&mut out, &combined);
        assert!(!crate::common::error::ERR_isError(d));
        assert_eq!(d, expected.len());
        assert_eq!(&out[..d], &expected[..]);
    }

    #[test]
    fn zstd_decompress_loops_over_concatenated_frames() {
        // Upstream contract: `ZSTD_decompress` walks multiple frames
        // in `src`, appending each payload into `dst`. Skippable
        // frames are silently advanced past without consuming dst
        // space.
        use crate::compress::zstd_compress::{
            ZSTD_compress, ZSTD_compressBound, ZSTD_writeSkippableFrame,
        };
        let src = b"concat probe content ".to_vec();
        let bound = ZSTD_compressBound(src.len());
        let mut frame = vec![0u8; bound];
        let n = ZSTD_compress(&mut frame, &src, 1);
        frame.truncate(n);

        // Layout: frame || skippable || frame — confirms both
        // skippable-passthrough and per-frame output accumulation.
        let mut combined = frame.clone();
        let mut skip = vec![0u8; 16];
        let skip_n = ZSTD_writeSkippableFrame(&mut skip, b"meta", 1);
        combined.extend_from_slice(&skip[..skip_n]);
        combined.extend_from_slice(&frame);

        let mut out = vec![0u8; src.len() * 2 + 64];
        let d = ZSTD_decompress(&mut out, &combined);
        assert!(!crate::common::error::ERR_isError(d));
        assert_eq!(d, src.len() * 2);
        assert_eq!(&out[..src.len()], &src[..]);
        assert_eq!(&out[src.len()..src.len() * 2], &src[..]);
    }

    #[test]
    fn decompressDCtx_resets_stale_dict_id_between_plain_frames() {
        use crate::common::error::{ERR_getErrorCode, ERR_isError};
        use crate::common::mem::MEM_writeLE32;
        use crate::common::xxhash::XXH64_state_t;
        use crate::decompress::zstd_decompress_block::{
            ZSTD_DCtx, ZSTD_buildDefaultSeqTables, ZSTD_decoder_entropy_rep,
        };

        let mut frame = Vec::new();
        let mut magic = [0u8; 4];
        MEM_writeLE32(&mut magic, ZSTD_MAGICNUMBER);
        frame.extend_from_slice(&magic);
        // FHD: 4-byte dictID, single segment, 1-byte FCS.
        frame.push(0x23);
        let mut dict_id = [0u8; 4];
        MEM_writeLE32(&mut dict_id, 0xAABB_CCDD);
        frame.extend_from_slice(&dict_id);
        frame.push(0);
        // Last raw block, size 0.
        frame.extend_from_slice(&[1, 0, 0]);

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_buildDefaultSeqTables(&mut dctx);
        dctx.dictID = 0xAABB_CCDD;
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut xxh = XXH64_state_t::default();
        let mut out = [0u8; 1];

        let rc = ZSTD_decompressDCtx_withState(&mut dctx, &mut rep, &mut xxh, &mut out, &frame);
        assert!(ERR_isError(rc));
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::DictionaryWrong);
    }

    #[test]
    fn decompress_rejects_truncated_frame_body_with_error() {
        // Compress a payload, chop off some bytes from the MIDDLE of
        // the compressed stream (leaving header intact), and verify
        // the decoder surfaces an error rather than succeeding with
        // partial / corrupted output.
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};
        let src: Vec<u8> = b"truncation probe content ".repeat(30);
        let bound = ZSTD_compressBound(src.len());
        let mut compressed = vec![0u8; bound];
        let n = ZSTD_compress(&mut compressed, &src, 3);
        assert!(!crate::common::error::ERR_isError(n));

        // Truncate to 70% — well past the header but before
        // completing the block body.
        let truncated_len = n * 7 / 10;
        assert!(truncated_len > 10 && truncated_len < n);
        let truncated = &compressed[..truncated_len];

        let mut out = vec![0u8; src.len() + 64];
        let rc = ZSTD_decompress(&mut out, truncated);
        assert!(
            crate::common::error::ERR_isError(rc),
            "decoder accepted truncated input (rc={rc}) — must reject",
        );
    }

    #[test]
    fn two_independent_dctxs_decode_same_frame_to_same_output() {
        // Isolation contract mirror of the CCtx-side test. Two DCtxes
        // decoding the same frame (with different dicts loaded) must
        // produce identical output for the frame — per-DCtx state
        // (stream_dict / windowLogMax / entropy tables) must not
        // leak between DCtx instances.
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};
        let src: Vec<u8> = b"DCtx-isolation test payload. ".repeat(30);
        let bound = ZSTD_compressBound(src.len());
        let mut compressed = vec![0u8; bound];
        let n = ZSTD_compress(&mut compressed, &src, 3);
        assert!(!crate::common::error::ERR_isError(n));
        compressed.truncate(n);

        // DCtx A with one dict loaded; DCtx B with a different dict.
        // Neither dict affects the non-dict frame we compressed above.
        let mut a = ZSTD_DCtx::new();
        let mut b = ZSTD_DCtx::new();
        ZSTD_DCtx_loadDictionary(&mut a, b"some-dict-A");
        ZSTD_DCtx_loadDictionary(&mut b, b"other-dict-B");

        let mut out_a = vec![0u8; src.len() + 64];
        let d_a = ZSTD_decompress(&mut out_a, &compressed);
        assert_eq!(&out_a[..d_a], &src[..]);

        let mut out_b = vec![0u8; src.len() + 64];
        let d_b = ZSTD_decompress(&mut out_b, &compressed);
        assert_eq!(&out_b[..d_b], &src[..]);

        // Neither DCtx should have its dictionary disturbed.
        assert_eq!(dict_of(&a), b"some-dict-A");
        assert_eq!(dict_of(&b), b"other-dict-B");
    }

    #[test]
    fn zstd_decompress_rejects_too_small_dst_buffer() {
        // Symmetric with the compress-side too-small-dst test.
        // `ZSTD_decompress` must return a ZSTD_isError when the dst
        // can't hold the decompressed output, not panic on OOB writes.
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};
        let src: Vec<u8> = b"payload that won't fit in a tiny dst. ".repeat(20);
        let bound = ZSTD_compressBound(src.len());
        let mut compressed = vec![0u8; bound];
        let n = ZSTD_compress(&mut compressed, &src, 1);
        assert!(!crate::common::error::ERR_isError(n));

        // dst far smaller than the real decompressed size.
        let mut tiny_dst = [0u8; 16];
        let rc = ZSTD_decompress(&mut tiny_dst, &compressed[..n]);
        assert!(crate::common::error::ERR_isError(rc));
    }

    #[test]
    fn zstd_decompress_rejects_garbage_without_panicking() {
        // Safety gate: feeding arbitrary bytes into `ZSTD_decompress`
        // must surface a ZSTD_isError return — never panic. This is
        // the contract callers rely on when accepting compressed
        // input from the network / disk.
        let mut dst = vec![0u8; 1024];
        // Empty src is NOT garbage — it's a valid zero-frame stream
        // returning 0 bytes (matches upstream). The garbage inputs
        // below are all malformed and MUST surface an error.
        let test_inputs: Vec<Vec<u8>> = vec![
            vec![0u8],       // 1 byte (below magic)
            vec![0u8; 3],    // below magic size
            vec![0xFFu8; 8], // bogus magic
            {
                // Valid magic but truncated mid-FHD.
                let mut v = ZSTD_MAGICNUMBER.to_le_bytes().to_vec();
                v.push(0x20);
                v
            },
            {
                // Valid magic but FHD reserved bit set — must reject.
                let mut v = ZSTD_MAGICNUMBER.to_le_bytes().to_vec();
                v.extend_from_slice(&[0x28, 100]); // reserved bit 3 set
                v
            },
            (0..200u8).map(|i| i.wrapping_mul(17)).collect(), // pseudo-random
        ];
        // And confirm empty input returns 0 bytes cleanly (not an error).
        let empty_rc = ZSTD_decompress(&mut dst, &[]);
        assert!(!crate::common::error::ERR_isError(empty_rc));
        assert_eq!(empty_rc, 0);
        for (i, input) in test_inputs.iter().enumerate() {
            let rc = ZSTD_decompress(&mut dst, input);
            assert!(
                crate::common::error::ERR_isError(rc),
                "input #{i} (len={}) should have errored but returned {rc}",
                input.len(),
            );
        }
    }

    #[test]
    fn startingInputLength_differs_by_format() {
        // zstd1: 4-byte magic + 1-byte FHD = 5.
        // magicless: just the 1-byte FHD = 1.
        assert_eq!(ZSTD_startingInputLength(ZSTD_format_e::ZSTD_f_zstd1), 5);
        assert_eq!(
            ZSTD_startingInputLength(ZSTD_format_e::ZSTD_f_zstd1_magicless),
            1
        );
    }

    #[test]
    fn getFrameHeader_advanced_magicless_skips_magic_check() {
        // In magicless mode the FHD is at offset 0 (no 4-byte magic).
        // Build a magicless frame: FHD=0x20 (singleSegment=1, fcsID=0)
        // + 1-byte FCS. Parser must accept it without looking for the
        // zstd magic number.
        let src = [0x20u8, 42];
        let mut zfh = ZSTD_FrameHeader::default();
        let rc =
            ZSTD_getFrameHeader_advanced(&mut zfh, &src, ZSTD_format_e::ZSTD_f_zstd1_magicless);
        assert_eq!(rc, 0);
        assert_eq!(zfh.frameContentSize, 42);
        // Header size in magicless mode drops by 4 (no magic).
        assert_eq!(zfh.headerSize, 2);
    }

    #[test]
    fn frameHeaderSize_rejects_too_short_input() {
        // `ZSTD_frameHeaderSize` needs at least magic (4) + FHD (1)
        // bytes to read the FHD. A shorter input must return a
        // ZSTD_isError (specifically SrcSizeWrong), not index OOB.
        assert!(crate::common::error::ERR_isError(ZSTD_frameHeaderSize(&[])));
        assert!(crate::common::error::ERR_isError(ZSTD_frameHeaderSize(&[
            0xFDu8
        ])));
        assert!(crate::common::error::ERR_isError(ZSTD_frameHeaderSize(&[
            0u8, 0, 0, 0
        ])));
    }

    #[test]
    fn frameHeaderSize_returns_exact_size_for_each_layout() {
        // The layout-specific frame header sizes are:
        //   - singleSegment=1, fcsID=0 → 6 bytes (magic + FHD + 1 FCS)
        //   - singleSegment=0, fcsID=0 → 6 bytes (magic + FHD + 1 wlByte + 0 FCS)
        //   - singleSegment=1, fcsID=1 → 7 bytes (magic + FHD + 2 FCS)
        //   - singleSegment=1, fcsID=2 → 9 bytes (magic + FHD + 4 FCS)
        //   - singleSegment=1, fcsID=3 → 13 bytes (magic + FHD + 8 FCS)
        // All numbers match what frame_header_fcs_size_variants observed
        // via the full parser; this test pins the stand-alone helper.
        let magic = ZSTD_MAGICNUMBER.to_le_bytes();

        // fcsID=0, singleSegment=1 → 6 bytes.
        let mut src = magic.to_vec();
        src.push(0x20); // FHD = singleSegment=1, fcsID=0
        src.push(42); // FCS byte
        assert_eq!(ZSTD_frameHeaderSize(&src), 6);

        // fcsID=0, singleSegment=0 → 6 bytes (wlByte in place of FCS).
        let mut src = magic.to_vec();
        src.push(0x00);
        src.push(0x20);
        assert_eq!(ZSTD_frameHeaderSize(&src), 6);

        // fcsID=1, singleSegment=1 → 7 bytes.
        let mut src = magic.to_vec();
        src.push((1 << 6) | (1 << 5));
        src.extend_from_slice(&744u16.to_le_bytes());
        assert_eq!(ZSTD_frameHeaderSize(&src), 7);

        // fcsID=3, singleSegment=1 → 13 bytes.
        let mut src = magic.to_vec();
        src.push((3 << 6) | (1 << 5));
        src.extend_from_slice(&0u64.to_le_bytes());
        assert_eq!(ZSTD_frameHeaderSize(&src), 13);
    }

    #[test]
    fn frame_header_rejects_oversized_windowLog() {
        // Windowlog 32 exceeds ZSTD_WINDOWLOG_MAX_64 (31). Construct
        // a frame with wlByte whose top 5 bits encode windowLog - 10.
        // wlByte high 5 bits = 22 → windowLog = 22 + 10 = 32 → reject.
        let mut src = ZSTD_MAGICNUMBER.to_le_bytes().to_vec();
        src.push(0x00); // FHD: all zero (multi-segment, no dict/checksum)
        src.push(22u8 << 3); // wlByte → windowLog = 22 + 10 = 32
        let mut zfh = ZSTD_FrameHeader::default();
        let rc = ZSTD_getFrameHeader(&mut zfh, &src);
        assert!(crate::common::error::ERR_isError(rc));
        assert_eq!(
            crate::common::error::ERR_getErrorCode(rc),
            ErrorCode::FrameParameterWindowTooLarge
        );
    }

    #[test]
    fn frame_header_accepts_max_windowLog() {
        // windowLog = 31 (exactly at the cap) must still parse.
        // wlByte high 5 bits = 21 → windowLog = 21 + 10 = 31.
        let mut src = ZSTD_MAGICNUMBER.to_le_bytes().to_vec();
        src.push(0x00);
        src.push(21u8 << 3);
        let mut zfh = ZSTD_FrameHeader::default();
        let rc = ZSTD_getFrameHeader(&mut zfh, &src);
        assert_eq!(rc, 0);
        assert_eq!(zfh.windowSize, 1u64 << 31);
    }

    #[test]
    fn decodeFrameHeader_does_not_enforce_dctx_window_limit() {
        use crate::decompress::zstd_decompress_block::ZSTD_DCtx;

        let mut src = ZSTD_MAGICNUMBER.to_le_bytes().to_vec();
        src.push(0x00); // multi-segment, no FCS
        src.push(1); // windowLog=10, mantissa=1 => 1152-byte window

        let mut dctx = ZSTD_DCtx::default();
        dctx.d_windowLogMax = 10; // permits 1024 bytes, not 1152
        dctx.d_maxWindowSize = 1 << 10;
        let rc = ZSTD_decodeFrameHeader(&mut dctx, &src, src.len());
        assert_eq!(rc, 0);
    }

    #[test]
    fn frame_header_bad_magic_errors() {
        let mut zfh = ZSTD_FrameHeader::default();
        let src = [0xFF, 0xFF, 0xFF, 0xFF, 0, 0];
        let rc = ZSTD_getFrameHeader(&mut zfh, &src);
        assert!(crate::common::error::ERR_isError(rc));
        assert_eq!(
            crate::common::error::ERR_getErrorCode(rc),
            ErrorCode::PrefixUnknown
        );
    }

    #[test]
    fn frame_header_skippable_frame() {
        // Magic skippable[0] + 4-byte frame content size.
        let mut src = Vec::new();
        src.extend_from_slice(&ZSTD_MAGIC_SKIPPABLE_START.to_le_bytes());
        src.extend_from_slice(&42u32.to_le_bytes());
        let mut zfh = ZSTD_FrameHeader::default();
        let rc = ZSTD_getFrameHeader(&mut zfh, &src);
        assert_eq!(rc, 0);
        assert_eq!(zfh.frameType, ZSTD_FrameType_e::ZSTD_skippableFrame);
        assert_eq!(zfh.frameContentSize, 42);
        assert_eq!(zfh.dictID, 0);
        assert_eq!(zfh.headerSize, ZSTD_SKIPPABLEHEADERSIZE as u32);
    }

    #[test]
    fn frame_header_single_segment_no_dict_no_fcs() {
        // FHD byte: singleSegment=1, fcsID=0 → FCS field = 1 byte,
        // dictID=0, checksumFlag=0, reserved=0.
        // FHD = (fcsID<<6)|(singleSegment<<5)|(reserved<<3)|(checksumFlag<<2)|dictID
        //     = (0<<6)|(1<<5)|0|0|0 = 0x20.
        let mut src = Vec::new();
        src.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
        src.push(0x20); // FHD
        src.push(100); // FCS byte (singleSegment implies size is this byte)
        let mut zfh = ZSTD_FrameHeader::default();
        let rc = ZSTD_getFrameHeader(&mut zfh, &src);
        assert_eq!(rc, 0);
        assert_eq!(zfh.frameType, ZSTD_FrameType_e::ZSTD_frame);
        assert_eq!(zfh.frameContentSize, 100);
        assert_eq!(zfh.windowSize, 100); // singleSegment: window = FCS
        assert_eq!(zfh.checksumFlag, 0);
        assert_eq!(zfh.dictID, 0);
        assert_eq!(zfh.headerSize, 6);
    }

    #[test]
    fn frame_header_fcs_size_variants() {
        // fcsID encodes the FCS field width: 0 → 1 byte (when
        // singleSegment), 1 → 2 bytes + 256 offset, 2 → 4 bytes,
        // 3 → 8 bytes. Exercise each non-trivial variant so the
        // ranger decode logic (line 204-206) stays byte-exact.
        //
        // FHD layout: (fcsID<<6)|(singleSegment<<5)|(reserved<<3)|(checksumFlag<<2)|dictID

        // --- fcsID=1: FCS = LE16 + 256. Encode FCS=1000 → raw LE16 = 744.
        {
            let mut src = Vec::new();
            src.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
            src.push((1 << 6) | (1 << 5)); // fcsID=1, singleSegment=1
            src.extend_from_slice(&744u16.to_le_bytes());
            let mut zfh = ZSTD_FrameHeader::default();
            let rc = ZSTD_getFrameHeader(&mut zfh, &src);
            assert_eq!(rc, 0);
            assert_eq!(zfh.frameContentSize, 1000);
            assert_eq!(zfh.windowSize, 1000);
            assert_eq!(zfh.headerSize, 7);
        }

        // --- fcsID=2: FCS = LE32.
        {
            let mut src = Vec::new();
            src.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
            src.push((2 << 6) | (1 << 5)); // fcsID=2, singleSegment=1
            src.extend_from_slice(&123_456u32.to_le_bytes());
            let mut zfh = ZSTD_FrameHeader::default();
            let rc = ZSTD_getFrameHeader(&mut zfh, &src);
            assert_eq!(rc, 0);
            assert_eq!(zfh.frameContentSize, 123_456);
            assert_eq!(zfh.windowSize, 123_456);
            assert_eq!(zfh.headerSize, 9);
        }

        // --- fcsID=3: FCS = LE64.
        {
            let mut src = Vec::new();
            src.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
            src.push((3 << 6) | (1 << 5)); // fcsID=3, singleSegment=1
            src.extend_from_slice(&9_999_999_999u64.to_le_bytes());
            let mut zfh = ZSTD_FrameHeader::default();
            let rc = ZSTD_getFrameHeader(&mut zfh, &src);
            assert_eq!(rc, 0);
            assert_eq!(zfh.frameContentSize, 9_999_999_999);
            assert_eq!(zfh.headerSize, 13);
        }
    }

    #[test]
    fn frame_header_window_descriptor() {
        // singleSegment=0, so there's a 1-byte window descriptor.
        // FHD = 0x00 (fcsID=0, singleSeg=0, reserved=0, checksum=0, dictID=0).
        // wlByte: windowLog = (wlByte>>3) + 10; we want windowLog=14 → wlByte>>3 = 4 → wlByte = 0x20.
        let mut src = Vec::new();
        src.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
        src.push(0x00); // FHD
        src.push(0x20); // wl
                        // No dictID, no FCS (fcsID=0 non-single → absent).
        let mut zfh = ZSTD_FrameHeader::default();
        let rc = ZSTD_getFrameHeader(&mut zfh, &src);
        assert_eq!(rc, 0);
        assert_eq!(zfh.windowSize, 1u64 << 14);
        assert_eq!(zfh.frameContentSize, ZSTD_CONTENTSIZE_UNKNOWN);
    }

    fn make_raw_hello_frame() -> Vec<u8> {
        let mut src = Vec::new();
        src.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
        src.push(0x20); // FHD: singleSegment, fcsID=0 (1-byte FCS)
        src.push(5); // FCS byte
        let bh = (5u32 << 3) | (1); // lastBlock=1, bt_raw=0, cSize=5
        src.push((bh & 0xFF) as u8);
        src.push(((bh >> 8) & 0xFF) as u8);
        src.push(((bh >> 16) & 0xFF) as u8);
        src.extend_from_slice(b"HELLO");
        src
    }

    #[test]
    fn get_frame_content_size_returns_declared_fcs() {
        let src = make_raw_hello_frame();
        let fcs = ZSTD_getFrameContentSize(&src);
        assert_eq!(fcs, 5);
    }

    #[test]
    fn get_frame_content_size_unknown_on_absent_fcs() {
        // singleSegment=0, fcsID=0 → FCS absent → CONTENTSIZE_UNKNOWN.
        let mut src = Vec::new();
        src.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
        src.push(0x00); // FHD
        src.push(0x20); // window descriptor
        let fcs = ZSTD_getFrameContentSize(&src);
        assert_eq!(fcs, ZSTD_CONTENTSIZE_UNKNOWN);
    }

    #[test]
    fn get_frame_content_size_error_on_bad_magic() {
        let src = [0xFFu8; 16];
        let fcs = ZSTD_getFrameContentSize(&src);
        assert_eq!(fcs, ZSTD_CONTENTSIZE_ERROR);
    }

    #[test]
    fn get_frame_content_size_zero_for_skippable_frame() {
        // A skippable frame's user data isn't decompressed content
        // per the spec — `ZSTD_getFrameContentSize` must report 0,
        // not the user-data length (which parses into
        // frameContentSize on the skippable path).
        let mut src = Vec::new();
        src.extend_from_slice(&ZSTD_MAGIC_SKIPPABLE_START.to_le_bytes());
        src.extend_from_slice(&12u32.to_le_bytes()); // user-data len
        src.extend_from_slice(&[0u8; 12]);
        assert_eq!(ZSTD_getFrameContentSize(&src), 0);
    }

    #[test]
    fn find_frame_compressed_size_matches_hand_count() {
        let src = make_raw_hello_frame();
        let sz = ZSTD_findFrameCompressedSize(&src);
        assert_eq!(sz, src.len());
    }

    #[test]
    fn decompressionMargin_nonzero_for_valid_frame() {
        // Compress some bytes, then ask for the decomp margin.
        let src = b"the fast brown fox ".repeat(32);
        let mut dst = vec![0u8; 256];
        let n = crate::compress::zstd_compress::ZSTD_compress(&mut dst, &src, 3);
        dst.truncate(n);
        let margin = ZSTD_decompressionMargin(&dst);
        assert!(!crate::common::error::ERR_isError(margin));
        assert!(margin > 0);
        // Upper bound: frame header + a few blocks' overhead +
        // blockSizeMax (128 KB). For a tiny payload we expect
        // margin < 200 KB.
        assert!(margin < 200 * 1024);
    }

    #[test]
    fn decompressionMargin_includes_checksum_bytes_when_flag_is_set() {
        // `ZSTD_decompressionMargin` must account for the 4-byte XXH64
        // trailer when the frame declares `checksumFlag`. Two frames
        // compressed from the same source, one with checksum, one
        // without, should differ by at least 4 bytes of margin.
        let src = b"fast brown fox ".repeat(32);
        let mut cctx_a = crate::compress::zstd_compress::ZSTD_createCCtx().unwrap();
        crate::compress::zstd_compress::ZSTD_CCtx_setParameter(
            &mut cctx_a,
            crate::compress::zstd_compress::ZSTD_cParameter::ZSTD_c_checksumFlag,
            0,
        );
        let mut dst_no_chk = vec![0u8; 256];
        let n_no =
            crate::compress::zstd_compress::ZSTD_compress2(&mut cctx_a, &mut dst_no_chk, &src);
        assert!(!crate::common::error::ERR_isError(n_no));
        dst_no_chk.truncate(n_no);

        let mut cctx_b = crate::compress::zstd_compress::ZSTD_createCCtx().unwrap();
        crate::compress::zstd_compress::ZSTD_CCtx_setParameter(
            &mut cctx_b,
            crate::compress::zstd_compress::ZSTD_cParameter::ZSTD_c_checksumFlag,
            1,
        );
        let mut dst_chk = vec![0u8; 256];
        let n_chk = crate::compress::zstd_compress::ZSTD_compress2(&mut cctx_b, &mut dst_chk, &src);
        assert!(!crate::common::error::ERR_isError(n_chk));
        dst_chk.truncate(n_chk);

        let m_no = ZSTD_decompressionMargin(&dst_no_chk);
        let m_chk = ZSTD_decompressionMargin(&dst_chk);
        assert!(!crate::common::error::ERR_isError(m_no));
        assert!(!crate::common::error::ERR_isError(m_chk));
        // The checksum-bearing margin must exceed the plain margin by
        // at least 4 (the trailer). Block-count overhead is identical
        // for the same source → any excess is just the 4-byte XXH64.
        assert!(
            m_chk >= m_no + 4,
            "checksum margin must include ≥4 bytes over plain margin: chk={m_chk}, no={m_no}"
        );
    }

    #[test]
    fn decompressionMargin_rejects_garbage_input() {
        // Invalid frame header → error sentinel, not a silent 0.
        let rc = ZSTD_decompressionMargin(&[0u8; 32]);
        assert!(crate::common::error::ERR_isError(rc));
    }

    #[test]
    fn decompressBound_empty_input_is_zero() {
        assert_eq!(ZSTD_decompressBound(&[]), 0);
    }

    #[test]
    fn decompressBound_corrupted_input_returns_error_sentinel() {
        // Non-frame bytes can't be parsed → CONTENTSIZE_ERROR.
        let bogus = [0u8, 1, 2, 3, 4, 5, 6, 7];
        assert_eq!(ZSTD_decompressBound(&bogus), ZSTD_CONTENTSIZE_ERROR);
    }

    #[test]
    fn decompressBound_upper_bounds_real_decompressed_size() {
        // Regression gate: `ZSTD_decompressBound` must never return
        // a value smaller than the actual decompressed size across
        // varied (size, level) combos. A bound underrun would let
        // callers allocate too-small buffers.
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};
        for &size in &[0usize, 1, 33, 1024, 65_536, 131_073] {
            let src: Vec<u8> = (0..size as u32).map(|i| (i ^ (i >> 5)) as u8).collect();
            for &level in &[1i32, 3, 10] {
                let bound = ZSTD_compressBound(src.len());
                let mut dst = vec![0u8; bound];
                let n = ZSTD_compress(&mut dst, &src, level);
                assert!(!crate::common::error::ERR_isError(n));
                let db = ZSTD_decompressBound(&dst[..n]);
                assert!(
                    db != ZSTD_CONTENTSIZE_ERROR,
                    "decompressBound flagged error on valid frame size={size} level={level}"
                );
                assert!(
                    db >= size as u64,
                    "bound under-reports: size={size} level={level} bound={db}",
                );
            }
        }
    }

    #[test]
    fn decompressBound_sums_frames() {
        // Build 2 raw-HELLO frames + 1 skippable.
        let mut src = make_raw_hello_frame();
        src.extend_from_slice(&make_raw_hello_frame());
        src.extend_from_slice(&ZSTD_MAGIC_SKIPPABLE_START.to_le_bytes());
        src.extend_from_slice(&4u32.to_le_bytes());
        src.extend_from_slice(&[0u8; 4]);
        let bound = ZSTD_decompressBound(&src);
        // Two raw "HELLO" = 10; skippable doesn't add content.
        assert_eq!(bound, 10);
    }

    #[test]
    fn getDecompressedSize_zero_on_unknown() {
        // Build a tiny "hello" raw frame without content size in header.
        let raw = make_raw_hello_frame();
        let got = ZSTD_getDecompressedSize(&raw);
        // FCS present in raw-hello frame (5) — return it, not 0.
        assert_eq!(got, 5);

        // For random non-frame bytes, returns 0.
        let bogus = [0u8, 1, 2, 3];
        assert_eq!(ZSTD_getDecompressedSize(&bogus), 0);

        // Valid frame WITHOUT FCS (singleSegment=0, fcsID=0) should
        // also collapse UNKNOWN (= u64::MAX sentinel) down to 0 per
        // the deprecated-API convention.
        let mut no_fcs = Vec::new();
        no_fcs.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
        no_fcs.push(0x00); // FHD: no single-segment, no FCS
        no_fcs.push(0x20); // window descriptor
        assert_eq!(ZSTD_getDecompressedSize(&no_fcs), 0);
    }

    #[test]
    fn decodingBufferSize_min_basic() {
        // Small window, small content.
        let sz = ZSTD_decodingBufferSize_min(1024, 1024);
        assert!(!crate::common::error::ERR_isError(sz));
        assert!(sz >= 1024);
    }

    #[test]
    fn decoding_size_estimators_reject_results_in_the_error_range() {
        use crate::common::error::ERR_isError;
        use crate::common::zstd_internal::WILDCOPY_OVERLENGTH;
        use crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX;
        let extra = 2 * ZSTD_BLOCKSIZE_MAX + 2 * WILDCOPY_OVERLENGTH;
        let window = usize::MAX - extra;
        let expected = ERROR(ErrorCode::FrameParameterWindowTooLarge);
        assert_eq!(ZSTD_decodingBufferSize_min(window as u64, ZSTD_CONTENTSIZE_UNKNOWN), expected);

        let window = window - ZSTD_BLOCKSIZE_MAX - ZSTD_estimateDCtxSize();
        assert!(!ERR_isError(ZSTD_decodingBufferSize_min(window as u64, ZSTD_CONTENTSIZE_UNKNOWN)));
        assert_eq!(ZSTD_estimateDStreamSize(window), expected);
        assert_eq!(ZSTD_estimateDStreamSize(window + 1), expected);
    }

    #[test]
    fn decodingBufferSize_min_matches_upstream_formula() {
        // Regression gate for upstream's formula in
        // `ZSTD_decodingBufferSize_internal`:
        //   blockSize     = min(windowSize, ZSTD_BLOCKSIZE_MAX)   (with blockSizeMax = BLOCKSIZE_MAX)
        //   neededRBSize  = windowSize + 2*blockSize + 2*WILDCOPY
        //   return          min(frameContentSize, neededRBSize)
        use crate::common::zstd_internal::WILDCOPY_OVERLENGTH;
        use crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX;

        // Small window: blockSize = windowSize = 1024.
        let w = 1024u64;
        let fcs = u64::MAX; // Take the RB path, not the FCS path.
        let expected = w + 2 * w + (WILDCOPY_OVERLENGTH as u64) * 2;
        assert_eq!(ZSTD_decodingBufferSize_min(w, fcs) as u64, expected);

        // Large window (> BLOCKSIZE_MAX): blockSize = BLOCKSIZE_MAX.
        let w2 = 1u64 << 20;
        let expected2 = w2 + 2 * ZSTD_BLOCKSIZE_MAX as u64 + (WILDCOPY_OVERLENGTH as u64) * 2;
        assert_eq!(ZSTD_decodingBufferSize_min(w2, fcs) as u64, expected2);

        // FCS caps the result: when frameContentSize is tiny, return it.
        let tiny = 200u64;
        assert_eq!(ZSTD_decodingBufferSize_min(w2, tiny) as u64, tiny);
    }

    #[test]
    fn initDStream_family_returns_startingInputLength() {
        // All three `ZSTD_initDStream*` variants must return the
        // starting-input length hint (5 for zstd1), matching upstream
        // (zstd_decompress.c:1746/1755/1766). Silent 0 previously —
        // broke streaming callers that used the return as the initial
        // minimum-bytes-to-read hint.
        use crate::decompress::zstd_ddict::ZSTD_createDDict;
        let expected = ZSTD_startingInputLength(ZSTD_format_e::ZSTD_f_zstd1);
        let mut a = ZSTD_DCtx::default();
        assert_eq!(ZSTD_initDStream(&mut a), expected);
        let mut b = ZSTD_DCtx::default();
        assert_eq!(ZSTD_initDStream_usingDict(&mut b, b"seed-dict"), expected);
        let mut c = ZSTD_DCtx::default();
        let ddict = ZSTD_createDDict(b"seed-ddict").expect("ddict");
        assert_eq!(ZSTD_initDStream_usingDDict(&mut c, &ddict), expected);
    }

    #[test]
    fn initDStream_usingDDict_copies_dict_content() {
        use crate::decompress::zstd_ddict::ZSTD_createDDict;
        let dict = b"test-dict-content".to_vec();
        let ddict = ZSTD_createDDict(&dict).expect("ddict");
        let mut dctx = ZSTD_DCtx::default();
        let rc = ZSTD_initDStream_usingDDict(&mut dctx, &ddict);
        // Upstream (zstd_decompress.c:1766) returns
        // `ZSTD_startingInputLength(format)` = 5 for zstd1. Previously
        // our port returned 0 — masked divergence for C-compat
        // callers that used the return as the initial buffer size.
        assert_eq!(rc, ZSTD_startingInputLength(ZSTD_format_e::ZSTD_f_zstd1));
        assert_eq!(dict_of(&dctx), dict);
    }

    #[test]
    fn nextSrcSizeToDecompress_starts_at_frame_header_prefix() {
        let dctx = ZSTD_DCtx::default();
        assert_eq!(
            ZSTD_nextSrcSizeToDecompress(&dctx),
            ZSTD_startingInputLength(ZSTD_format_e::ZSTD_f_zstd1)
        );
    }

    #[test]
    fn insertBlock_updates_history_end_and_contiguity_state() {
        let mut dctx = ZSTD_DCtx::default();
        let a = vec![1u8; 8];
        let b = vec![2u8; 5];

        let n = ZSTD_insertBlock(&mut dctx, &a);
        assert_eq!(n, a.len());
        assert_eq!(dctx.prefixStart, Some(a.as_ptr() as usize));
        assert_eq!(dctx.previousDstEnd, Some(a.as_ptr() as usize + a.len()));
        assert_eq!(dctx.dictEnd, None);

        let n = ZSTD_insertBlock(&mut dctx, &b);
        assert_eq!(n, b.len());
        assert_eq!(dctx.dictEnd, Some(a.as_ptr() as usize + a.len()));
        assert_eq!(dctx.prefixStart, Some(b.as_ptr() as usize));
        assert_eq!(dctx.previousDstEnd, Some(b.as_ptr() as usize + b.len()));
    }

    #[test]
    fn decompressBlock_contiguous_blocks_use_earlier_blocks_as_history() {
        use crate::compress::zstd_compress::{ZSTD_compressBegin, ZSTD_compressBlock, ZSTD_createCCtx};
        use crate::decompress::zstd_decompress_block::ZSTD_DCtx;

        // Blocks compressed with one context reference earlier blocks;
        // each is decoded right after the previous one in the output
        // buffer (upstream reads earlier blocks by pointer; Rust from its
        // copy of the history). Upstream keeps only one earlier segment
        // when blocks are not contiguous, so contiguous output is the
        // documented use.
        let mut x = 1u32;
        let text: Vec<u8> = (0..40_000)
            .flat_map(|_| {
                x = x.wrapping_mul(1103515245).wrapping_add(12345);
                format!("w{} ", (x >> 16) % 700).into_bytes()
            })
            .collect();
        let mut cctx = ZSTD_createCCtx().expect("cctx");
        assert_eq!(ZSTD_compressBegin(&mut cctx, 3), 0);
        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(ZSTD_decompressBegin(&mut dctx), 0);
        let mut out = vec![0u8; text.len()];
        let mut pos = 0;
        for chunk in text.chunks(50_000) {
            let mut body = vec![0u8; chunk.len() + 1024];
            let c = ZSTD_compressBlock(&mut cctx, &mut body, chunk);
            assert!(!crate::common::error::ERR_isError(c));
            let dst = &mut out[pos..pos + chunk.len()];
            if c == 0 {
                // not compressible: stored by the caller, then inserted
                dst.copy_from_slice(chunk);
                assert_eq!(ZSTD_insertBlock(&mut dctx, dst), chunk.len());
            } else {
                let d = ZSTD_decompressBlock(&mut dctx, dst, &body[..c]);
                assert_eq!(d, chunk.len(), "{}", crate::common::error::ERR_getErrorName(d));
            }
            pos += chunk.len();
        }
        assert!(out == text);
    }

    #[test]
    fn bufferless_large_single_segment_window_keeps_history() {
        use crate::compress::zstd_compress::{
            ZSTD_compressBegin_usingDict, ZSTD_compressBlock, ZSTD_createCCtx,
        };

        let payload: Vec<u8> = (0..=255).collect();
        let mut compressor = ZSTD_createCCtx().unwrap();
        assert_eq!(ZSTD_compressBegin_usingDict(&mut compressor, &payload, 1), 0);
        let mut body = [0; 256];
        let size = ZSTD_compressBlock(&mut compressor, &mut body, &payload);
        assert!((1..body.len()).contains(&size));

        // A prefix of a large single-segment frame, with a raw block
        // followed by a compressed block that references the first.
        let mut header = [0u8; 13];
        header[..4].copy_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
        header[4] = 0xe0;
        header[5..].copy_from_slice(&((1u64 << 32) + 1).to_le_bytes());
        let raw_header = ((payload.len() as u32) << 3).to_le_bytes();
        let compressed_header = (((size as u32) << 3) | (2 << 1)).to_le_bytes();
        let chunks = [
            &header[..5], &header[5..], &raw_header[..3], &payload,
            &compressed_header[..3], &body[..size],
        ];
        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(ZSTD_decompressBegin(&mut dctx), 0);
        let mut out = [0u8; 512];
        let mut pos = 0;
        for chunk in chunks {
            let decoded = ZSTD_decompressContinue(&mut dctx, &mut out[pos..], chunk);
            assert!(!crate::common::error::ERR_isError(decoded));
            pos += decoded;
        }
        assert_eq!(pos, out.len());
        assert_eq!(&out[..256], payload);
        assert_eq!(&out[256..], payload);

        assert_eq!(ZSTD_decompressBegin(&mut dctx), 0);
        for (i, chunk) in chunks.into_iter().enumerate() {
            let result = ZSTD_decompressContinue_into_history_limited(&mut dctx, chunk, 256).unwrap();
            if matches!(i, 3 | 5) {
                assert_eq!(result, payload);
            } else {
                assert!(result.is_empty());
            }
        }
    }

    #[test]
    fn insertBlock_history_feeds_standalone_decompressBlock() {
        use crate::compress::zstd_compress::{ZSTD_compressBlock, ZSTD_createCCtx};
        use crate::decompress::zstd_decompress_block::ZSTD_DCtx;

        let first: Vec<u8> = b"insert-block-standalone-history-"
            .iter()
            .cycle()
            .take(4096)
            .copied()
            .collect();
        let second = first.clone();

        // The first block's bytes are history (a raw-content dictionary on
        // the compression side, `ZSTD_insertBlock` on the decompression
        // side). Compressing both blocks with one context would carry the
        // first block's repcodes, which `ZSTD_insertBlock` can't convey
        // (upstream fails that case too).
        let mut cctx = ZSTD_createCCtx().expect("cctx");
        let rc = crate::compress::zstd_compress::ZSTD_compressBegin_usingDict(&mut cctx, &first, 1);
        assert!(!crate::common::error::ERR_isError(rc));

        let mut second_body = vec![0u8; second.len()];
        let second_csize = ZSTD_compressBlock(&mut cctx, &mut second_body, &second);
        assert!(
            !crate::common::error::ERR_isError(second_csize),
            "second compressBlock failed: {}",
            crate::common::error::ERR_getErrorName(second_csize)
        );
        assert!(
            second_csize > 0,
            "second block was not emitted as a compressed standalone body"
        );

        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(ZSTD_decompressBegin(&mut dctx), 0);
        assert_eq!(ZSTD_insertBlock(&mut dctx, &first), first.len());
        let inserted_end = first.as_ptr() as usize + first.len();

        let mut out = vec![0u8; second.len() + 64];
        let decoded = ZSTD_decompressBlock(&mut dctx, &mut out, &second_body[..second_csize]);
        assert!(
            !crate::common::error::ERR_isError(decoded),
            "decompressBlock failed: {}",
            crate::common::error::ERR_getErrorName(decoded)
        );
        assert_eq!(decoded, second.len());
        assert_eq!(&out[..decoded], &second);
        assert_eq!(dctx.dictEnd, Some(inserted_end));
        assert_eq!(dctx.prefixStart, Some(out.as_ptr() as usize));
        assert_eq!(dctx.previousDstEnd, Some(out.as_ptr() as usize + decoded));
    }

    #[test]
    fn initDStream_clears_configured_dict() {
        // Upstream `ZSTD_initDStream` clears / nulls the attached
        // dictionary reference, so the next frame starts without one.
        let mut dctx = ZSTD_DCtx::default();
        let dict = build_minimal_zstd_dict(0x1234, b"sticky-dict-content");
        assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, &dict), 0);
        begin_with_ref(&mut dctx);
        assert_eq!(dctx.dictID, 0x1234);
        ZSTD_initDStream(&mut dctx);
        assert!(dctx.ddict.is_none());
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);
        begin_with_ref(&mut dctx);
        assert!(dctx.stream_dict.is_empty());
        assert_eq!(dctx.dictID, 0);
        assert_eq!(dctx.litEntropy, 0);
        assert_eq!(dctx.fseEntropy, 0);
        assert_eq!(dctx.ddict_rep, [1, 4, 8]);
    }

    #[test]
    fn initDStream_usingDict_empty_slice_clears_stale_dict() {
        let mut dctx = ZSTD_DCtx::default();
        assert_eq!(ZSTD_initDStream_usingDict(&mut dctx, b"stale-dict"), 5);
        assert_eq!(dict_of(&dctx), b"stale-dict");
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_indefinitely);

        assert_eq!(ZSTD_initDStream_usingDict(&mut dctx, &[]), 5);
        assert!(dctx.ddict.is_none());
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);
        begin_with_ref(&mut dctx);
        assert!(dctx.stream_dict.is_empty());
        assert_eq!(dctx.dictID, 0);
        assert_eq!(dctx.litEntropy, 0);
        assert_eq!(dctx.fseEntropy, 0);
    }

    #[test]
    fn dParam_all_variants_set_get_roundtrip() {
        // Symmetric with CCtx side — every ZSTD_dParameter variant
        // should round-trip via setParameter / getParameter.
        let mut dctx = ZSTD_DCtx::default();
        let cases = [
            (ZSTD_dParameter::ZSTD_d_windowLogMax, 20),
            (
                ZSTD_dParameter::ZSTD_d_forceIgnoreChecksum,
                crate::compress::zstd_compress::ZSTD_forceIgnoreChecksum_e::ZSTD_d_ignoreChecksum
                    as i32,
            ),
        ];
        for &(param, value) in &cases {
            ZSTD_DCtx_setParameter(&mut dctx, param, value);
            let mut got = -1i32;
            ZSTD_DCtx_getParameter(&dctx, param, &mut got);
            assert_eq!(got, value, "param {:?} didn't round-trip", param);
        }
    }

    #[test]
    fn dctx_reset_modes_differ_correctly() {
        let mut dctx = ZSTD_DCtx::default();
        ZSTD_DCtx_loadDictionary(&mut dctx, b"prior-dict");
        dctx.d_windowLogMax = 25;
        dctx.d_maxWindowSize = 1u64 << 25;

        // session_only: keep dict + windowLogMax.
        ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_session_only);
        assert_eq!(dict_of(&dctx), b"prior-dict");
        assert_eq!(dctx.d_windowLogMax, 25);
        assert_eq!(dctx.d_maxWindowSize, 1u64 << 25);

        // parameters: drop them. `d_windowLogMax` resets to
        // `ZSTD_WINDOWLOG_LIMIT_DEFAULT` (27), matching upstream's
        // `maxWindowSize = (1 << 27) + 1` initialization.
        ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_parameters);
        assert!(dctx.ddict.is_none());
        assert_eq!(dctx.d_windowLogMax, ZSTD_WINDOWLOG_LIMIT_DEFAULT);
        assert_eq!(dctx.d_maxWindowSize, ZSTD_maxWindowSize_default());
        assert!(!dctx.d_maxWindowSizeSet);

        // session_and_parameters: superset — does both in one call.
        ZSTD_DCtx_loadDictionary(&mut dctx, b"seed-again");
        dctx.d_windowLogMax = 20;
        dctx.d_maxWindowSize = 1u64 << 20;
        ZSTD_DCtx_reset(
            &mut dctx,
            ZSTD_DResetDirective::ZSTD_reset_session_and_parameters,
        );
        assert!(dctx.ddict.is_none());
        assert_eq!(dctx.d_windowLogMax, ZSTD_WINDOWLOG_LIMIT_DEFAULT);
        assert_eq!(dctx.d_maxWindowSize, ZSTD_maxWindowSize_default());
        assert!(!dctx.d_maxWindowSizeSet);
    }

    #[test]
    fn decompress_side_free_functions_accept_none_without_panic() {
        // Symmetric with the compress-side contract: the two
        // decompression-side Option-taking freers must accept None
        // without panicking. (`ZSTD_freeDCtx` takes `Box<T>` directly
        // and has no None path.)
        assert_eq!(ZSTD_freeDStream(None), 0);
        assert_eq!(crate::decompress::zstd_ddict::ZSTD_freeDDict(None), 0);
    }

    #[test]
    fn decompressBegin_variants_seed_dict_consistently() {
        // Legacy continue-style init entries must all land the same
        // bytes in `stream_dict`:
        //   - _usingDict stashes the raw dict
        //   - _usingDDict extracts the DDict's content, same result
        //   - plain _decompressBegin starts without dictionary content
        use crate::decompress::zstd_ddict::ZSTD_createDDict;
        let dict = b"begin-usingDict-seed".to_vec();

        let mut a = ZSTD_DCtx::default();
        assert_eq!(ZSTD_decompressBegin_usingDict(&mut a, &dict), 0);
        assert_eq!(a.stream_dict, dict);

        let ddict = ZSTD_createDDict(&dict).expect("ddict");
        let mut b = ZSTD_DCtx::default();
        assert_eq!(ZSTD_decompressBegin_usingDDict(&mut b, &ddict), 0);
        assert_eq!(b.stream_dict, dict);

        // Plain decompressBegin drops the previous frame's dictionary
        // content (upstream resets `prefixStart` / `dictEnd`).
        assert_eq!(ZSTD_decompressBegin(&mut b), 0);
        assert!(b.stream_dict.is_empty());
    }

    #[test]
    fn DCtx_refDDict_seeds_stream_dict_and_roundtrips_via_stream_api() {
        // Symmetric with ZSTD_CCtx_refCDict: refDDict wires the
        // DDict's exposed content into the DCtx so a subsequent
        // streaming decompress honors the dict.
        use crate::compress::zstd_compress::{ZSTD_compress_usingDict, ZSTD_createCCtx};
        use crate::decompress::zstd_ddict::ZSTD_createDDict;

        let dict = b"refDDict-test-dict ".repeat(8);
        let ddict = ZSTD_createDDict(&dict).expect("ddict");

        // State check.
        let mut dctx = ZSTD_DCtx::default();
        let rc = ZSTD_DCtx_refDDict(&mut dctx, &ddict);
        assert_eq!(rc, 0);
        assert_eq!(dict_of(&dctx), dict);

        // Roundtrip: compress with the raw-content dict, decompress
        // via the streaming DCtx that was primed via refDDict.
        let src: Vec<u8> = b"payload wearing the refDDict-test-dict ".repeat(18);
        let mut cctx = ZSTD_createCCtx().unwrap();
        let mut cbuf = vec![0u8; 4096];
        let n = ZSTD_compress_usingDict(&mut cctx, &mut cbuf, &src, &dict, 3);
        assert!(!crate::common::error::ERR_isError(n));

        ZSTD_initDStream(&mut dctx);
        let rc = ZSTD_DCtx_refDDict(&mut dctx, &ddict);
        assert_eq!(rc, 0);
        let mut out = vec![0u8; src.len() + 64];
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let drain =
            ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &cbuf[..n], &mut in_pos);
        assert!(!crate::common::error::ERR_isError(drain));
        assert_eq!(&out[..out_pos], &src[..]);
    }

    #[test]
    fn multi_block_frame_reads_dict_and_history_in_place() {
        // A frame of many small blocks referencing both the dictionary and
        // earlier blocks: from the second compressed block on, the history
        // buffer starts with a copy of the dictionary, which the block
        // decoder reads together with the history (`ZSTD_historyEmbedDict`).
        use crate::compress::zstd_compress::{
            ZSTD_CCtx_loadDictionary, ZSTD_CCtx_setParameter, ZSTD_compress2, ZSTD_createCCtx,
            ZSTD_cParameter,
        };
        let dict: Vec<u8> = (0..1500u32).map(|i| (i * 7 % 251) as u8).collect();
        let mut src = Vec::new();
        for i in 0..40u32 {
            src.extend_from_slice(&dict[(i as usize * 37) % 1200..][..120]);
            src.extend_from_slice(format!("block {i} text ").as_bytes());
            let back = src[src.len() / 3..][..60].to_vec();
            src.extend_from_slice(&back);
        }
        let mut cctx = ZSTD_createCCtx().unwrap();
        ZSTD_CCtx_setParameter(&mut cctx, ZSTD_cParameter::ZSTD_c_maxBlockSize, 1024);
        assert_eq!(ZSTD_CCtx_loadDictionary(&mut cctx, &dict), 0);
        let mut frame = vec![0u8; src.len() + 512];
        let n = ZSTD_compress2(&mut cctx, &mut frame, &src);
        assert!(!crate::common::error::ERR_isError(n));
        frame.truncate(n);

        // Streaming, small output steps.
        let mut dctx = ZSTD_DCtx::default();
        assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, &dict), 0);
        let mut out = Vec::new();
        let mut in_pos = 0usize;
        loop {
            let mut chunk = [0u8; 300];
            let mut out_pos = 0usize;
            let rc = ZSTD_decompressStream(&mut dctx, &mut chunk, &mut out_pos, &frame, &mut in_pos);
            assert!(!crate::common::error::ERR_isError(rc));
            out.extend_from_slice(&chunk[..out_pos]);
            if rc == 0 {
                break;
            }
        }
        assert_eq!(out, src);
        // Streaming decodes after the frame's output as a prefix and reads
        // the dictionary in place: no copy of it joins the history.
        assert_eq!(dctx.historyDictLen, 0);

        // Bufferless, contiguous output.
        let mut dctx = ZSTD_DCtx::default();
        assert_eq!(ZSTD_decompressBegin_usingDict(&mut dctx, &dict), 0);
        let mut out = vec![0u8; src.len()];
        let (mut ip, mut op) = (0usize, 0usize);
        loop {
            let next = ZSTD_nextSrcSizeToDecompress(&dctx);
            if next == 0 {
                break;
            }
            let rc = ZSTD_decompressContinue(&mut dctx, &mut out[op..], &frame[ip..ip + next]);
            assert!(!crate::common::error::ERR_isError(rc));
            ip += next;
            op += rc;
        }
        assert_eq!(op, src.len());
        assert_eq!(out, src);
    }

    #[test]
    fn DCtx_refPrefix_roundtrips_with_compressor_using_dict() {
        // End-to-end: compress via ZSTD_compress_usingDict, decompress
        // through a streaming DCtx that was primed with
        // ZSTD_DCtx_refPrefix. refPrefix must be symmetric with the
        // compression-side dict load.
        use crate::compress::zstd_compress::{ZSTD_compress_usingDict, ZSTD_createCCtx};
        let dict = b"shared-dict-content-for-prefix-test ".repeat(8);
        let src = b"payload that uses shared-dict-content-for-prefix-test ".repeat(16);

        let mut cctx = ZSTD_createCCtx().unwrap();
        let mut dst = vec![0u8; 4096];
        let n = ZSTD_compress_usingDict(&mut cctx, &mut dst, &src, &dict, 3);
        assert!(!crate::common::error::ERR_isError(n));

        let mut dctx = ZSTD_DCtx::default();
        ZSTD_initDStream(&mut dctx);
        let rc = ZSTD_DCtx_refPrefix(&mut dctx, &dict);
        assert_eq!(rc, 0);
        let mut out_buf = vec![0u8; src.len() + 64];
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let drain = ZSTD_decompressStream(
            &mut dctx,
            &mut out_buf,
            &mut out_pos,
            &dst[..n],
            &mut in_pos,
        );
        assert!(
            !crate::common::error::ERR_isError(drain),
            "drain err: {drain:#x}"
        );
        assert_eq!(&out_buf[..out_pos], &src[..]);
    }

    #[test]
    fn DCtx_loadDictionary_variants_store_equivalent_state() {
        // loadDictionary, loadDictionary_byReference, and
        // loadDictionary_advanced are thin wrappers that must all
        // land the bytes in `stream_dict`. Regression gate in case
        // someone re-implements one of them without the others.
        use crate::decompress::zstd_ddict::{ZSTD_dictContentType_e, ZSTD_dictLoadMethod_e};
        let dict = b"variant-equivalence-test-dict".to_vec();

        let mut a = ZSTD_DCtx::default();
        ZSTD_DCtx_loadDictionary(&mut a, &dict);

        let mut b = ZSTD_DCtx::default();
        ZSTD_DCtx_loadDictionary_byReference(&mut b, &dict);

        let mut c = ZSTD_DCtx::default();
        ZSTD_DCtx_loadDictionary_advanced(
            &mut c,
            &dict,
            ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
            ZSTD_dictContentType_e::ZSTD_dct_auto,
        );

        assert_eq!(dict_of(&a), dict);
        assert_eq!(dict_of(&b), dict);
        assert_eq!(dict_of(&c), dict);
    }

    #[test]
    fn decompressStream_handles_skippable_then_regular_frame() {
        // Streaming decoder contract: a skippable frame fed first
        // should not poison subsequent decompression of a real frame
        // staged after it. Upstream decoders silently consume the
        // skippable's 8+N bytes and proceed; our port must do the
        // same in streaming mode.
        let src = b"streaming-skip-then-real ".repeat(20);
        let mut frame = vec![0u8; 4096];
        let n = crate::compress::zstd_compress::ZSTD_compress(&mut frame, &src, 3);
        assert!(!crate::common::error::ERR_isError(n));

        let mut skip = Vec::new();
        skip.extend_from_slice(&ZSTD_MAGIC_SKIPPABLE_START.to_le_bytes());
        skip.extend_from_slice(&8u32.to_le_bytes());
        skip.extend_from_slice(b"SKIPDATA");

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_initDStream(&mut dctx);
        assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, b"one-shot-prefix"), 0);
        let mut out = vec![0u8; src.len() + 64];
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let hint = ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &skip, &mut in_pos);
        assert_eq!(hint, 0);
        assert_eq!(in_pos, skip.len());
        assert_eq!(out_pos, 0);
        // Upstream consumes a single-use prefix at the first frame header,
        // skippable frames included.
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);

        in_pos = 0;
        let _hint =
            ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &frame[..n], &mut in_pos);
        // Keep draining until no more progress is expected (simple
        // cap on iterations).
        for _ in 0..8 {
            if out_pos >= src.len() {
                break;
            }
            let _ = ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &[], &mut 0usize);
        }
        assert_eq!(&out[..out_pos], &src[..]);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);
    }

    #[test]
    fn decompressStream_stops_at_each_frame_boundary() {
        let first = b"streaming-first-frame ".repeat(16);
        let second = b"streaming-second-frame ".repeat(16);
        let mut f1 = vec![0u8; 4096];
        let mut f2 = vec![0u8; 4096];
        let n1 = crate::compress::zstd_compress::ZSTD_compress(&mut f1, &first, 3);
        let n2 = crate::compress::zstd_compress::ZSTD_compress(&mut f2, &second, 3);
        assert!(!crate::common::error::ERR_isError(n1));
        assert!(!crate::common::error::ERR_isError(n2));

        let mut stream = Vec::new();
        stream.extend_from_slice(&f1[..n1]);
        stream.extend_from_slice(&f2[..n2]);

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_initDStream(&mut dctx);
        let mut out = vec![0u8; first.len() + second.len() + 64];
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let hint = ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &stream, &mut in_pos);

        assert!(
            !crate::common::error::ERR_isError(hint),
            "stream decode failed: {}",
            crate::common::error::ERR_getErrorName(hint)
        );
        // Upstream decodes at most one frame per call and leaves the input
        // position on the frame boundary.
        assert_eq!(hint, 0);
        assert_eq!(in_pos, n1);
        assert_eq!(&out[..out_pos], first.as_slice());

        let hint = ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &stream, &mut in_pos);
        assert_eq!(hint, 0);
        assert_eq!(in_pos, stream.len());
        assert_eq!(out_pos, first.len() + second.len());
        assert_eq!(&out[first.len()..out_pos], second.as_slice());
    }

    #[test]
    fn decompressStream_staging_is_bounded_by_block_not_frame() {
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};
        use crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX;

        let source = vec![b'q'; 8 * 1024 * 1024 + 123];
        let mut frame = vec![0; ZSTD_compressBound(source.len())];
        let frame_len = ZSTD_compress(&mut frame, &source, 3);
        assert!(!crate::common::error::ERR_isError(frame_len));
        frame.truncate(frame_len);

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_initDStream(&mut dctx);
        let mut input_pos = 0usize;
        let mut decoded = Vec::with_capacity(source.len());
        loop {
            let mut chunk = [0; 997];
            let mut output_pos = 0usize;
            let hint = ZSTD_decompressStream(
                &mut dctx,
                &mut chunk,
                &mut output_pos,
                &frame,
                &mut input_pos,
            );
            assert!(!crate::common::error::ERR_isError(hint));
            decoded.extend_from_slice(&chunk[..output_pos]);
            assert!(dctx.stream_in_buffer.capacity() <= ZSTD_BLOCKSIZE_MAX);
            // Output staging is the window-bounded history, not the frame.
            assert!(dctx.historyBuffer.capacity() < source.len());
            if hint == 0 && input_pos == frame.len() {
                break;
            }
        }
        assert_eq!(decoded, source);
    }

    #[test]
    fn decompressDCtx_truncated_frame_errors_out_cleanly() {
        // Feeding half of a valid frame must return an error (not
        // panic, not produce garbage). Upstream surfaces srcSize_wrong
        // through ZSTD_decompressFrame; ours should do the same.
        use crate::decompress::zstd_decompress_block::{
            ZSTD_buildDefaultSeqTables, ZSTD_decoder_entropy_rep,
        };
        let src = b"full-frame-that-we-then-truncate ".repeat(20);
        let mut frame = vec![0u8; 4096];
        let n = crate::compress::zstd_compress::ZSTD_compress(&mut frame, &src, 3);
        assert!(!crate::common::error::ERR_isError(n));

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_buildDefaultSeqTables(&mut dctx);
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut xxh = crate::common::xxhash::XXH64_state_t::default();
        let mut out = vec![0u8; src.len() + 64];
        let decoded =
            ZSTD_decompressDCtx_withState(&mut dctx, &mut rep, &mut xxh, &mut out, &frame[..n / 2]);
        assert!(
            crate::common::error::ERR_isError(decoded),
            "truncated frame should error, got decoded={}",
            decoded,
        );
    }

    #[test]
    fn decompressDCtx_advances_past_skippable_frames_mid_stream() {
        // Regression gate: `ZSTD_decompressDCtx` must transparently
        // advance past skippable frames when they appear BETWEEN two
        // regular frames. The full decoded byte count is the sum of
        // regular-frame payloads; skippable frames contribute nothing
        // to `dst` but their magic+size+payload must be stepped over.
        use crate::decompress::zstd_decompress_block::{
            ZSTD_buildDefaultSeqTables, ZSTD_decoder_entropy_rep,
        };
        let first = b"alpha-first-frame".as_ref();
        let second = b"omega-second-frame".as_ref();
        let mut stream = Vec::new();
        {
            let mut buf = vec![0u8; 256];
            let n = crate::compress::zstd_compress::ZSTD_compress(&mut buf, first, 3);
            stream.extend_from_slice(&buf[..n]);
        }
        stream.extend_from_slice(&ZSTD_MAGIC_SKIPPABLE_START.to_le_bytes());
        stream.extend_from_slice(&8u32.to_le_bytes());
        stream.extend_from_slice(b"SKIPDATA");
        {
            let mut buf = vec![0u8; 256];
            let n = crate::compress::zstd_compress::ZSTD_compress(&mut buf, second, 3);
            stream.extend_from_slice(&buf[..n]);
        }

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_buildDefaultSeqTables(&mut dctx);
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut xxh = crate::common::xxhash::XXH64_state_t::default();
        let mut out = vec![0u8; first.len() + second.len() + 64];
        let decoded =
            ZSTD_decompressDCtx_withState(&mut dctx, &mut rep, &mut xxh, &mut out, &stream);
        assert!(!crate::common::error::ERR_isError(decoded));
        assert_eq!(decoded, first.len() + second.len());
        assert_eq!(&out[..first.len()], first);
        assert_eq!(&out[first.len()..decoded], second);
    }

    #[test]
    fn decompressDCtx_applies_loaded_stream_dict() {
        // Upstream `ZSTD_decompressDCtx` routes through
        // `ZSTD_decompress_usingDDict(dctx, ..., ZSTD_getDDict(dctx))`,
        // so a dict loaded via `ZSTD_DCtx_loadDictionary` must be
        // honored. Previously our port ignored `dctx.stream_dict` and
        // fed dict-compressed frames through the no-dict decoder,
        // silently producing garbage.
        let dict = b"shared-dict-for-decompressDCtx-apply ".repeat(8);
        let src: Vec<u8> = b"payload referring to shared-dict-for-decompressDCtx-apply ".repeat(15);
        let mut cctx = crate::compress::zstd_compress::ZSTD_createCCtx().unwrap();
        let mut frame = vec![0u8; 4096];
        let n = crate::compress::zstd_compress::ZSTD_compress_usingDict(
            &mut cctx, &mut frame, &src, &dict, 3,
        );
        assert!(!crate::common::error::ERR_isError(n));

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_DCtx_loadDictionary(&mut dctx, &dict);
        use crate::decompress::zstd_decompress_block::{
            ZSTD_buildDefaultSeqTables, ZSTD_decoder_entropy_rep,
        };
        ZSTD_buildDefaultSeqTables(&mut dctx);
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut xxh = crate::common::xxhash::XXH64_state_t::default();
        let mut out = vec![0u8; src.len() + 64];
        let decoded =
            ZSTD_decompressDCtx_withState(&mut dctx, &mut rep, &mut xxh, &mut out, &frame[..n]);
        assert!(!crate::common::error::ERR_isError(decoded));
        assert_eq!(&out[..decoded], &src[..]);
    }

    #[test]
    fn loaded_dict_frame_decode_presents_raw_history_once() {
        // `ZSTD_decompressBegin_usingDDict` puts the dictionary on
        // `stream_dict`. The frame decode must use that history directly,
        // not also prepend the same bytes to the output buffer, and every
        // frame must start from it again.
        let dict = b"prepared-history-once-dictionary ".repeat(12);
        let src: Vec<u8> = b"prepared-history-once-dictionary payload ".repeat(24);
        let mut cctx = crate::compress::zstd_compress::ZSTD_createCCtx().unwrap();
        let mut frame = vec![0u8; 8192];
        let n = crate::compress::zstd_compress::ZSTD_compress_usingDict(
            &mut cctx, &mut frame, &src, &dict, 6,
        );
        assert!(!crate::common::error::ERR_isError(n));

        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, &dict), 0);

        for _ in 0..2 {
            let mut out = vec![0u8; src.len()];
            let decoded = ZSTD_decompressDCtx(&mut dctx, &mut out, &frame[..n]);
            assert!(
                !crate::common::error::ERR_isError(decoded),
                "loaded-dict decode failed: {}",
                crate::common::error::ERR_getErrorName(decoded)
            );
            assert_eq!(decoded, src.len());
            assert_eq!(out, src);
            assert_eq!(dctx.stream_dict, dict);
        }
    }

    #[test]
    fn getFrameHeader_on_skippable_frame_returns_variant_and_size() {
        // Upstream contract (zstd_decompress.c: `ZSTD_getFrameHeader_advanced`):
        // when `src` starts with a skippable magic, `zfh.dictID`
        // stores the magic-variant nibble (0..=15), `frameType` is
        // `ZSTD_skippableFrame`, `frameContentSize` is the user-data
        // length, and `headerSize` is `ZSTD_SKIPPABLEHEADERSIZE` (8).
        // Previously unpinned — a driver change here would silently
        // mis-describe skippable frames to callers.
        let mut buf = Vec::new();
        buf.extend_from_slice(&(ZSTD_MAGIC_SKIPPABLE_START + 7).to_le_bytes());
        buf.extend_from_slice(&12u32.to_le_bytes());
        buf.extend_from_slice(&[0xAB; 12]);

        let mut zfh = ZSTD_FrameHeader::default();
        let rc = ZSTD_getFrameHeader(&mut zfh, &buf);
        assert_eq!(rc, 0);
        assert_eq!(zfh.frameType, ZSTD_FrameType_e::ZSTD_skippableFrame);
        assert_eq!(zfh.dictID, 7);
        assert_eq!(zfh.headerSize, ZSTD_SKIPPABLEHEADERSIZE as u32);
        assert_eq!(zfh.frameContentSize, 12);
    }

    #[test]
    fn DCtx_loadDictionary_empty_slice_clears_previous_dict() {
        // Sibling of the CCtx test: the decoder's `loadDictionary`
        // with an empty slice must clear any previously loaded dict,
        // not leave stale bytes. Upstream equivalent is
        // `ZSTD_DCtx_loadDictionary_advanced(dctx, NULL, 0, ...)`.
        let mut dctx = ZSTD_DCtx::default();
        ZSTD_DCtx_loadDictionary(&mut dctx, b"sticky-dict");
        assert_eq!(dict_of(&dctx), b"sticky-dict");
        ZSTD_DCtx_loadDictionary(&mut dctx, &[]);
        assert!(dctx.ddict.is_none());
    }

    #[test]
    fn decompress_usingDict_with_empty_dict_matches_no_dict_path() {
        // Upstream treats an empty dict as "no dict" — decode must
        // succeed for frames compressed without a dict. Ensures the
        // newly-added dictID-mismatch check doesn't spuriously reject
        // no-dict frames (frame dictID=0 + dict dictID=0 → no conflict).
        let src = b"empty-dict == no-dict ".repeat(20);
        let mut cbuf = vec![0u8; 4096];
        let n = crate::compress::zstd_compress::ZSTD_compress(&mut cbuf, &src, 3);
        assert!(!crate::common::error::ERR_isError(n));

        // Decompress with an empty dict slice.
        let mut dctx = ZSTD_DCtx::new();
        let mut out = vec![0u8; src.len() + 64];
        let rc = ZSTD_decompress_usingDict(&mut dctx, &mut out, &cbuf[..n], &[]);
        assert!(!crate::common::error::ERR_isError(rc));
        assert_eq!(&out[..rc], &src[..]);
    }

    #[test]
    fn decompress_usingDict_rejects_dictID_mismatch() {
        // Upstream contract: when both the frame header and the dict
        // declare a dictID, they must match — otherwise the caller
        // gets `DictionaryWrong` instead of silently-corrupted output.
        // Previously Rust port skipped this check.
        use crate::common::error::{ERR_getErrorCode, ERR_isError};
        use crate::common::mem::MEM_writeLE32;

        // Start from a real full dictionary, then mutate only the
        // dictID field to create a mismatch without corrupting the
        // entropy tables or raw content.
        let mut dict_a =
            include_bytes!("../../tests/fixtures/upstream-zstd/dict-files/zero-weight-dict")
                .to_vec();
        MEM_writeLE32(&mut dict_a[4..8], 0x11111111);
        let mut dict_b = dict_a.clone();
        MEM_writeLE32(&mut dict_b[4..8], 0x22222222);

        // Compress with dict A (so frame header declares dictID=A).
        let src = b"dict-A-vs-dict-B dictID mismatch ".repeat(20);
        let mut cctx = crate::compress::zstd_compress::ZSTD_createCCtx().unwrap();
        let mut frame = vec![0u8; 4096];
        let n = crate::compress::zstd_compress::ZSTD_compress_usingDict(
            &mut cctx, &mut frame, &src, &dict_a, 3,
        );
        assert!(!ERR_isError(n));

        // Decompress with dict B: dictID mismatch → DictionaryWrong.
        let mut dctx = ZSTD_DCtx::new();
        let mut out = vec![0u8; src.len() + 64];
        let rc = ZSTD_decompress_usingDict(&mut dctx, &mut out, &frame[..n], &dict_b);
        assert!(ERR_isError(rc));
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::DictionaryWrong);
    }

    #[test]
    fn decompress_usingDict_rejects_magicless_frame_dictID_with_raw_dict() {
        use crate::common::error::{ERR_getErrorCode, ERR_isError};

        let mut frame = Vec::new();
        frame.push(0x01); // multi-segment, 1-byte dictID, no FCS
        frame.push(0x00); // 1 KB window
        frame.push(7); // nonzero frame dictID
        frame.extend_from_slice(&[0x01, 0x00, 0x00]); // last raw block, size 0

        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(
            ZSTD_DCtx_setFormat(&mut dctx, ZSTD_format_e::ZSTD_f_zstd1_magicless),
            0
        );
        let mut out = [0u8; 8];
        let rc = ZSTD_decompress_usingDict(&mut dctx, &mut out, &frame, b"raw-dict-with-id-zero");
        assert!(ERR_isError(rc));
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::DictionaryWrong);
    }

    #[test]
    fn decompress_usingDDict_rejects_dictID_mismatch() {
        use crate::common::error::{ERR_getErrorCode, ERR_isError};
        use crate::common::mem::MEM_writeLE32;
        use crate::decompress::zstd_ddict::ZSTD_createDDict;

        let mut dict_a =
            include_bytes!("../../tests/fixtures/upstream-zstd/dict-files/zero-weight-dict")
                .to_vec();
        MEM_writeLE32(&mut dict_a[4..8], 0x11111111);
        let mut dict_b = dict_a.clone();
        MEM_writeLE32(&mut dict_b[4..8], 0x22222222);

        let src = b"dict-A-vs-ddict-B dictID mismatch ".repeat(20);
        let mut cctx = crate::compress::zstd_compress::ZSTD_createCCtx().unwrap();
        let mut frame = vec![0u8; 4096];
        let n = crate::compress::zstd_compress::ZSTD_compress_usingDict(
            &mut cctx, &mut frame, &src, &dict_a, 3,
        );
        assert!(!ERR_isError(n));

        let ddict_b = ZSTD_createDDict(&dict_b).expect("ddict");
        let mut dctx = ZSTD_DCtx::new();
        let mut out = vec![0u8; src.len() + 64];
        let rc = ZSTD_decompress_usingDDict(&mut dctx, &mut out, &frame[..n], &ddict_b);
        assert!(ERR_isError(rc));
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::DictionaryWrong);
    }

    #[test]
    fn decompress_usingDict_decodes_concatenated_frames_and_rejects_trailing_input() {
        use crate::common::error::{ERR_getErrorCode, ERR_isError};
        use crate::compress::zstd_compress::{
            ZSTD_compressBound, ZSTD_compress_usingDict, ZSTD_createCCtx,
        };

        let dict = b"concat-usingDict-shared-history ".repeat(8);
        let src1 = b"first payload using concat-usingDict-shared-history ".repeat(10);
        let src2 = b"second payload using concat-usingDict-shared-history ".repeat(9);
        let mut cctx = ZSTD_createCCtx().unwrap();
        let mut f1 = vec![0u8; ZSTD_compressBound(src1.len())];
        let n1 = ZSTD_compress_usingDict(&mut cctx, &mut f1, &src1, &dict, 3);
        assert!(!ERR_isError(n1));
        let mut f2 = vec![0u8; ZSTD_compressBound(src2.len())];
        let n2 = ZSTD_compress_usingDict(&mut cctx, &mut f2, &src2, &dict, 3);
        assert!(!ERR_isError(n2));

        let mut concatenated = Vec::new();
        concatenated.extend_from_slice(&f1[..n1]);
        concatenated.extend_from_slice(&f2[..n2]);

        let mut dctx = ZSTD_DCtx::new();
        let mut out = vec![0u8; src1.len() + src2.len() + 32];
        let decoded = ZSTD_decompress_usingDict(&mut dctx, &mut out, &concatenated, &dict);
        assert!(!ERR_isError(decoded));
        assert_eq!(decoded, src1.len() + src2.len());
        assert_eq!(&out[..src1.len()], src1.as_slice());
        assert_eq!(&out[src1.len()..decoded], src2.as_slice());

        concatenated.extend_from_slice(b"trailing");
        let rc = ZSTD_decompress_usingDict(&mut dctx, &mut out, &concatenated, &dict);
        assert!(ERR_isError(rc));
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::SrcSizeWrong);
    }

    #[test]
    fn prepared_dict_decoders_short_garbage_is_src_size_wrong() {
        use crate::common::error::{ERR_getErrorCode, ERR_isError};
        use crate::decompress::zstd_ddict::ZSTD_createDDict;

        let dict = b"short-garbage-dict".repeat(4);
        let short_garbage = b"x";
        let mut dctx = ZSTD_DCtx::new();
        let mut out = [0u8; 16];

        let rc = ZSTD_decompress_usingDict(&mut dctx, &mut out, short_garbage, &dict);
        assert!(ERR_isError(rc));
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::SrcSizeWrong);

        let ddict = ZSTD_createDDict(&dict).expect("ddict");
        let rc = ZSTD_decompress_usingDDict(&mut dctx, &mut out, short_garbage, &ddict);
        assert!(ERR_isError(rc));
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::SrcSizeWrong);
    }

    #[test]
    fn decompressDCtx_maps_late_prefix_unknown_to_srcSizeWrong() {
        use crate::common::error::{ERR_getErrorCode, ERR_isError};
        use crate::common::xxhash::XXH64_state_t;
        use crate::decompress::zstd_decompress_block::ZSTD_decoder_entropy_rep;

        let mut src = make_raw_hello_frame();
        src.extend_from_slice(b"trailing");

        let mut dctx = ZSTD_DCtx::new();
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut xxh = XXH64_state_t::default();
        let mut out = vec![0u8; 64];
        let rc = ZSTD_decompressDCtx_withState(&mut dctx, &mut rep, &mut xxh, &mut out, &src);
        assert!(ERR_isError(rc));
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::SrcSizeWrong);
    }

    #[test]
    fn decompress_usingDDict_decodes_concatenated_frames_and_rejects_trailing_input() {
        use crate::common::error::{ERR_getErrorCode, ERR_isError};
        use crate::compress::zstd_compress::{
            ZSTD_compressBound, ZSTD_compress_usingDict, ZSTD_createCCtx,
        };
        use crate::decompress::zstd_ddict::ZSTD_createDDict;

        let dict = b"concat-usingDDict-shared-history ".repeat(8);
        let ddict = ZSTD_createDDict(&dict).expect("ddict");
        let src1 = b"first payload using concat-usingDDict-shared-history ".repeat(10);
        let src2 = b"second payload using concat-usingDDict-shared-history ".repeat(9);
        let mut cctx = ZSTD_createCCtx().unwrap();
        let mut f1 = vec![0u8; ZSTD_compressBound(src1.len())];
        let n1 = ZSTD_compress_usingDict(&mut cctx, &mut f1, &src1, &dict, 3);
        assert!(!ERR_isError(n1));
        let mut f2 = vec![0u8; ZSTD_compressBound(src2.len())];
        let n2 = ZSTD_compress_usingDict(&mut cctx, &mut f2, &src2, &dict, 3);
        assert!(!ERR_isError(n2));

        let mut concatenated = Vec::new();
        concatenated.extend_from_slice(&f1[..n1]);
        concatenated.extend_from_slice(&f2[..n2]);

        let mut dctx = ZSTD_DCtx::new();
        let mut out = vec![0u8; src1.len() + src2.len() + 32];
        let decoded = ZSTD_decompress_usingDDict(&mut dctx, &mut out, &concatenated, &ddict);
        assert!(!ERR_isError(decoded));
        assert_eq!(decoded, src1.len() + src2.len());
        assert_eq!(&out[..src1.len()], src1.as_slice());
        assert_eq!(&out[src1.len()..decoded], src2.as_slice());

        concatenated.extend_from_slice(b"trailing");
        let rc = ZSTD_decompress_usingDDict(&mut dctx, &mut out, &concatenated, &ddict);
        assert!(ERR_isError(rc));
        assert_eq!(ERR_getErrorCode(rc), ErrorCode::SrcSizeWrong);
    }

    #[test]
    fn decompress_usingDict_uses_caller_owned_dctx() {
        // Parity fix: previously `ZSTD_decompress_usingDict` allocated a
        // fresh `ZSTD_DCtx` internally and threw the caller's dctx away
        // — any per-session state set by the caller (e.g. blockSizeMax
        // from the decoded frame) would never surface. After the fix we
        // call `decompressBegin` on the caller's dctx and decode into
        // it, so observable fields like `isFrameDecompression` and
        // `blockSizeMax` reflect the call.
        use crate::common::error::ERR_isError;
        use crate::decompress::zstd_decompress_block::ZSTD_DCtx;

        let src_bytes = b"use-caller-dctx-for-decompress-usingDict-parity ".repeat(4);
        let mut cctx = crate::compress::zstd_compress::ZSTD_createCCtx().unwrap();
        let mut frame = vec![0u8; 4096];
        // Compress without a dict — still exercises the usingDict path
        // with an empty dict.
        let n = crate::compress::zstd_compress::ZSTD_compress_usingDict(
            &mut cctx,
            &mut frame,
            &src_bytes,
            &[],
            3,
        );
        assert!(!ERR_isError(n));

        // Seed a dctx with a bogus dictID to prove decompressBegin
        // actually runs (it resets dictID to 0).
        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(ZSTD_getBlockSize(&dctx), 128 * 1024);
        dctx.dictID = 0xDEAD_BEEF;
        let mut out = vec![0u8; src_bytes.len() + 64];
        let rc = ZSTD_decompress_usingDict(&mut dctx, &mut out, &frame[..n], &[]);
        assert!(!ERR_isError(rc));
        assert_eq!(&out[..rc], src_bytes.as_slice());
        // decompressBegin cleared the seeded dictID.
        assert_eq!(dctx.dictID, 0);
        // The frame-level fields land on the caller's dctx.
        assert_eq!(dctx.isFrameDecompression, 1);
        assert_eq!(ZSTD_getBlockSize(&dctx), src_bytes.len());
    }

    #[test]
    fn DCtx_loadDictionary_advanced_honors_dictContentType() {
        use crate::decompress::zstd_ddict::ZSTD_dictContentType_e;
        use crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e;

        let content = b"advanced-dctx-full-dict-content ".repeat(4);
        let dict = build_minimal_zstd_dict(0x1020_3040, &content);

        let mut raw = ZSTD_DCtx::default();
        let rc = ZSTD_DCtx_loadDictionary_advanced(
            &mut raw,
            &dict,
            crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
            crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_rawContent,
        );
        assert_eq!(rc, 0);
        begin_with_ref(&mut raw);
        assert_eq!(raw.dictID, 0);
        assert_eq!(raw.stream_dict, dict);
        assert_eq!(raw.litEntropy, 0);
        assert_eq!(raw.fseEntropy, 0);

        let mut full = ZSTD_DCtx::default();
        let rc = ZSTD_DCtx_loadDictionary_advanced(
            &mut full,
            &dict,
            ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
            ZSTD_dictContentType_e::ZSTD_dct_fullDict,
        );
        assert_eq!(rc, 0);
        begin_with_ref(&mut full);
        assert_eq!(full.dictID, 0x1020_3040);
        assert_eq!(full.stream_dict, content); // S88: header excluded
        assert_eq!(full.litEntropy, 1);
        assert_eq!(full.fseEntropy, 1);
        assert_eq!(full.ddict_rep, [8, 7, 1]);

        let mut reject_raw_as_full = ZSTD_DCtx::default();
        let rc = ZSTD_DCtx_loadDictionary_advanced(
            &mut reject_raw_as_full,
            b"not-a-full-dict",
            ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
            ZSTD_dictContentType_e::ZSTD_dct_fullDict,
        );
        assert!(crate::common::error::ERR_isError(rc));
        assert!(reject_raw_as_full.ddict.is_none());
    }

    #[test]
    fn decompressDCtx_preserves_loaded_full_dict_entropy() {
        use crate::common::error::ERR_isError;
        use crate::common::xxhash::XXH64_state_t;
        use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};
        use crate::decompress::zstd_ddict::{
            ZSTD_createDDict_advanced, ZSTD_dictContentType_e, ZSTD_dictLoadMethod_e,
        };
        use crate::decompress::zstd_decompress_block::ZSTD_decoder_entropy_rep;

        let content = b"full-dict-entropy-for-decompressDCtx ".repeat(4);
        let dict = build_minimal_zstd_dict(0x5566_7788, &content);
        let src = b"ordinary frame decoded while full dict is attached ".repeat(4);
        let mut frame = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress(&mut frame, &src, 3);
        assert!(!ERR_isError(n));

        let mut loaded = ZSTD_DCtx::new();
        let rc = ZSTD_DCtx_loadDictionary_advanced(
            &mut loaded,
            &dict,
            ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
            ZSTD_dictContentType_e::ZSTD_dct_fullDict,
        );
        assert_eq!(rc, 0);
        let mut out = vec![0u8; src.len() + 32];
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut xxh = XXH64_state_t::default();
        let decoded =
            ZSTD_decompressDCtx_withState(&mut loaded, &mut rep, &mut xxh, &mut out, &frame[..n]);
        assert!(!ERR_isError(decoded));
        assert_eq!(&out[..decoded], src.as_slice());
        assert_eq!(loaded.dictID, 0x5566_7788);
        assert_eq!(loaded.litEntropy, 1);
        assert_eq!(loaded.fseEntropy, 1);
        assert_eq!(loaded.ddict_rep, [8, 7, 1]);
        assert_eq!(loaded.dictUses, ZSTD_dictUses_e::ZSTD_use_indefinitely);

        let ddict = ZSTD_createDDict_advanced(
            &dict,
            ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
            ZSTD_dictContentType_e::ZSTD_dct_fullDict,
        )
        .expect("full ddict");
        let mut refd = ZSTD_DCtx::new();
        assert_eq!(ZSTD_DCtx_refDDict(&mut refd, &ddict), 0);
        let decoded =
            ZSTD_decompressDCtx_withState(&mut refd, &mut rep, &mut xxh, &mut out, &frame[..n]);
        assert!(!ERR_isError(decoded));
        assert_eq!(&out[..decoded], src.as_slice());
        assert_eq!(refd.dictID, 0x5566_7788);
        assert_eq!(refd.litEntropy, 1);
        assert_eq!(refd.fseEntropy, 1);
        assert_eq!(refd.ddict_rep, [8, 7, 1]);
        assert_eq!(refd.dictUses, ZSTD_dictUses_e::ZSTD_use_indefinitely);
    }

    #[test]
    fn decompressDCtx_refPrefix_use_once_applies_to_one_concatenated_frame() {
        use crate::common::error::ERR_isError;
        use crate::common::xxhash::XXH64_state_t;
        use crate::compress::zstd_compress::{
            ZSTD_compress, ZSTD_compressBound, ZSTD_compress_usingDict, ZSTD_createCCtx,
        };
        use crate::decompress::zstd_decompress_block::ZSTD_decoder_entropy_rep;

        let dict = b"concat-use-once-prefix ".repeat(8);
        let src1 = b"first frame uses concat-use-once-prefix ".repeat(10);
        let src2 = b"second frame has no prefix dependency ".repeat(8);
        let mut cctx = ZSTD_createCCtx().unwrap();
        let mut f1 = vec![0u8; ZSTD_compressBound(src1.len())];
        let n1 = ZSTD_compress_usingDict(&mut cctx, &mut f1, &src1, &dict, 3);
        assert!(!ERR_isError(n1));
        let mut f2 = vec![0u8; ZSTD_compressBound(src2.len())];
        let n2 = ZSTD_compress(&mut f2, &src2, 3);
        assert!(!ERR_isError(n2));

        let mut concatenated = Vec::new();
        concatenated.extend_from_slice(&f1[..n1]);
        concatenated.extend_from_slice(&f2[..n2]);

        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, &dict), 0);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_once);
        let mut out = vec![0u8; src1.len() + src2.len() + 32];
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut xxh = XXH64_state_t::default();
        let decoded =
            ZSTD_decompressDCtx_withState(&mut dctx, &mut rep, &mut xxh, &mut out, &concatenated);
        assert!(!ERR_isError(decoded));
        assert_eq!(decoded, src1.len() + src2.len());
        assert_eq!(&out[..src1.len()], src1.as_slice());
        assert_eq!(&out[src1.len()..decoded], src2.as_slice());
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);
        assert!(ZSTD_getDDict(&mut dctx).is_none());
    }

    #[test]
    fn decompressDCtx_refPrefix_use_once_spans_entire_multiframe_call() {
        use crate::common::error::ERR_isError;
        use crate::common::xxhash::XXH64_state_t;
        use crate::compress::zstd_compress::{
            ZSTD_compressBound, ZSTD_compress_usingDict, ZSTD_createCCtx,
        };
        use crate::decompress::zstd_decompress_block::ZSTD_decoder_entropy_rep;

        let dict = b"concat-use-once-prefix-shared-across-call ".repeat(8);
        let src1 = b"first frame uses concat-use-once-prefix-shared-across-call ".repeat(9);
        let src2 = b"second frame also uses concat-use-once-prefix-shared-across-call ".repeat(9);
        let mut cctx = ZSTD_createCCtx().unwrap();
        let mut f1 = vec![0u8; ZSTD_compressBound(src1.len())];
        let n1 = ZSTD_compress_usingDict(&mut cctx, &mut f1, &src1, &dict, 3);
        assert!(!ERR_isError(n1));
        let mut f2 = vec![0u8; ZSTD_compressBound(src2.len())];
        let n2 = ZSTD_compress_usingDict(&mut cctx, &mut f2, &src2, &dict, 3);
        assert!(!ERR_isError(n2));

        let mut concatenated = Vec::new();
        concatenated.extend_from_slice(&f1[..n1]);
        concatenated.extend_from_slice(&f2[..n2]);

        let mut dctx = ZSTD_DCtx::new();
        assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, &dict), 0);
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_use_once);
        let mut out = vec![0u8; src1.len() + src2.len() + 32];
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut xxh = XXH64_state_t::default();
        let decoded =
            ZSTD_decompressDCtx_withState(&mut dctx, &mut rep, &mut xxh, &mut out, &concatenated);

        assert!(
            !ERR_isError(decoded),
            "multiframe refPrefix decode failed: {}",
            crate::common::error::ERR_getErrorName(decoded)
        );
        assert_eq!(decoded, src1.len() + src2.len());
        assert_eq!(&out[..src1.len()], src1.as_slice());
        assert_eq!(&out[src1.len()..decoded], src2.as_slice());
        assert_eq!(dctx.dictUses, ZSTD_dictUses_e::ZSTD_dont_use);
        assert!(ZSTD_getDDict(&mut dctx).is_none());
    }

    #[test]
    fn DCtx_refPrefix_advanced_matches_plain_across_every_contentType() {
        use crate::decompress::zstd_ddict::ZSTD_dictContentType_e;
        let prefix = b"advanced-refPrefix-roundtrip".to_vec();

        let mut plain = ZSTD_DCtx::default();
        ZSTD_DCtx_refPrefix(&mut plain, &prefix);

        let mut raw = ZSTD_DCtx::default();
        let rc = ZSTD_DCtx_refPrefix_advanced(
            &mut raw,
            &prefix,
            ZSTD_dictContentType_e::ZSTD_dct_rawContent,
        );
        assert_eq!(rc, 0);
        assert_eq!(raw.stream_dict, plain.stream_dict);
        assert_eq!(raw.dictUses, ZSTD_dictUses_e::ZSTD_use_once);

        let mut auto = ZSTD_DCtx::default();
        let rc =
            ZSTD_DCtx_refPrefix_advanced(&mut auto, &prefix, ZSTD_dictContentType_e::ZSTD_dct_auto);
        assert_eq!(rc, 0);
        assert_eq!(auto.stream_dict, plain.stream_dict);
        assert_eq!(auto.dictUses, ZSTD_dictUses_e::ZSTD_use_once);

        let mut full = ZSTD_DCtx::default();
        let rc = ZSTD_DCtx_refPrefix_advanced(
            &mut full,
            &prefix,
            ZSTD_dictContentType_e::ZSTD_dct_fullDict,
        );
        assert!(crate::common::error::ERR_isError(rc));
        assert!(full.stream_dict.is_empty());
    }

    #[test]
    fn initStatic_decompression_variants_construct_ctx_and_ddict() {
        let mut buf = vec![0u64; (1 << 20) / core::mem::size_of::<u64>()];
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(
                buf.as_mut_ptr() as *mut u8,
                buf.len() * core::mem::size_of::<u64>(),
            )
        };
        let ctxSize = ZSTD_estimateDCtxSize();
        assert!(ZSTD_initStaticDCtx(&mut bytes[..ctxSize - 1]).is_none());
        assert!(ZSTD_initStaticDCtx(&mut bytes[4..]).is_none());
        // S39: a new context expects no input until ZSTD_decompressBegin().
        let dctx = ZSTD_initStaticDCtx(&mut bytes[..ctxSize]).expect("static dctx");
        assert_eq!(ZSTD_nextSrcSizeToDecompress(dctx), 0);
        let dstream = ZSTD_initStaticDStream(bytes).expect("static dstream");
        assert_eq!(ZSTD_nextSrcSizeToDecompress(dstream), 0);
        assert_eq!(ZSTD_decompressBegin(dstream), 0);
        assert_eq!(
            ZSTD_nextSrcSizeToDecompress(dstream),
            ZSTD_startingInputLength(ZSTD_format_e::ZSTD_f_zstd1)
        );
        let dict_bytes = b"dict";
        let dictSize = crate::decompress::zstd_ddict::ZSTD_estimateDDictSize(
            dict_bytes.len(),
            crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef,
        );
        assert!(ZSTD_initStaticDDict(&mut bytes[..dictSize - 1], dict_bytes, crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef, crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_auto).is_none());
        assert!(ZSTD_initStaticDDict(&mut bytes[4..], dict_bytes, crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef, crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_auto).is_none());
        let ddict = ZSTD_initStaticDDict(&mut bytes[..dictSize], dict_bytes, crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef, crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_auto).expect("static ddict");
        assert_eq!(
            crate::decompress::zstd_ddict::ZSTD_DDict_dictContent(ddict),
            dict_bytes
        );
    }

    #[test]
    fn initStaticDDict_auto_rejects_malformed_magic_prefix_dict() {
        let mut buf = vec![0u64; 8192];
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(
                buf.as_mut_ptr() as *mut u8,
                buf.len() * core::mem::size_of::<u64>(),
            )
        };
        let mut dict = Vec::new();
        dict.extend_from_slice(&ZSTD_MAGIC_DICTIONARY.to_le_bytes());
        dict.extend_from_slice(&0x1234ABCDu32.to_le_bytes());

        assert!(ZSTD_initStaticDDict(bytes, &dict, crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef, crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_auto).is_none());
    }

    #[test]
    fn initStaticDDict_honours_content_type() {
        let mut buf = vec![0u64; 8192];
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(
                buf.as_mut_ptr() as *mut u8,
                buf.len() * core::mem::size_of::<u64>(),
            )
        };
        let mut dict = Vec::new();
        dict.extend_from_slice(&ZSTD_MAGIC_DICTIONARY.to_le_bytes());
        dict.extend_from_slice(&0x1234ABCDu32.to_le_bytes());
        // Upstream: rawContent takes a magic-prefixed buffer as plain bytes.
        let ddict = ZSTD_initStaticDDict(
            &mut bytes[..],
            &dict,
            crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
            crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_rawContent,
        )
        .expect("raw-content static ddict");
        let expected = dict.clone();
        drop(dict);
        assert_eq!(crate::decompress::zstd_ddict::ZSTD_DDict_dictContent(ddict), expected);
        assert_eq!(crate::decompress::zstd_ddict::ZSTD_getDictID_fromDDict(ddict), 0);
        // ... and fullDict rejects a buffer without the magic.
        let mut buf2 = vec![0u64; 8192];
        let bytes2 = unsafe {
            core::slice::from_raw_parts_mut(buf2.as_mut_ptr() as *mut u8, buf2.len() * 8)
        };
        assert!(ZSTD_initStaticDDict(
            bytes2,
            b"hello world raw",
            crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef,
            crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_fullDict,
        )
        .is_none());
    }

    #[test]
    fn initStaticDDict_full_dict_replays_entropy_from_referenced_bytes() {
        let mut buf = vec![0u64; 8192];
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(
                buf.as_mut_ptr() as *mut u8,
                buf.len() * core::mem::size_of::<u64>(),
            )
        };
        let content = b"initDStream_usingDDict-magic-dict-content ".repeat(2);
        let dict = build_minimal_zstd_dict(0x1357_2468, &content);

        let ddict = ZSTD_initStaticDDict(bytes, &dict, crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef, crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_auto).expect("static full ddict");
        assert_eq!(
            crate::decompress::zstd_ddict::ZSTD_DDict_dictContent(ddict),
            dict.as_slice()
        );
        assert_eq!(
            crate::decompress::zstd_ddict::ZSTD_DDict_rawContent(ddict),
            content.as_slice()
        );
        assert_eq!(
            crate::decompress::zstd_ddict::ZSTD_getDictID_fromDDict(ddict),
            0x1357_2468
        );

        let mut dctx = ZSTD_DCtx::new();
        crate::decompress::zstd_ddict::ZSTD_copyDDictParameters(&mut dctx, ddict);
        assert_eq!(dctx.stream_dict, content); // S88: header excluded
        assert_eq!(dctx.dictID, 0x1357_2468);
        assert_eq!(dctx.litEntropy, 1);
        assert_eq!(dctx.fseEntropy, 1);
        assert_eq!(dctx.ddict_rep, [8, 7, 1]);
    }

    #[test]
    fn DCtx_setMaxWindowSize_stores_log2() {
        let mut dctx = ZSTD_DCtx::default();
        let rc = ZSTD_DCtx_setMaxWindowSize(&mut dctx, 1 << 18);
        assert_eq!(rc, 0);
        assert_eq!(dctx.d_windowLogMax, 18u32);
        assert_eq!(dctx.d_maxWindowSize, 1u64 << 18);
    }

    #[test]
    fn DCtx_setMaxWindowSize_rejects_out_of_bounds() {
        let mut dctx = ZSTD_DCtx::default();
        // Below min (1<<10 = 1024).
        assert!(crate::common::error::ERR_isError(
            ZSTD_DCtx_setMaxWindowSize(&mut dctx, 100)
        ));
        let upper = ZSTD_dParam_getBounds(ZSTD_dParameter::ZSTD_d_windowLogMax).upperBound;
        assert!(crate::common::error::ERR_isError(
            ZSTD_DCtx_setMaxWindowSize(&mut dctx, (1usize << upper) + 1)
        ));
    }

    #[test]
    fn isFrame_and_isSkippable_are_exclusive() {
        // A real zstd frame: magic 0xFD2FB528.
        let mut real = 0xFD2FB528u32.to_le_bytes().to_vec();
        real.resize(32, 0);
        assert_eq!(ZSTD_isFrame(&real), 1);
        assert_eq!(ZSTD_isSkippableFrame(&real), 0);

        // A skippable frame.
        let mut skip = ZSTD_MAGIC_SKIPPABLE_START.to_le_bytes().to_vec();
        skip.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(ZSTD_isFrame(&skip), 1); // isFrame includes skippable
        assert_eq!(ZSTD_isSkippableFrame(&skip), 1);

        // Random bytes — neither.
        let rand = [0u8, 1, 2, 3, 4, 5, 6, 7];
        assert_eq!(ZSTD_isFrame(&rand), 0);
        assert_eq!(ZSTD_isSkippableFrame(&rand), 0);
    }

    #[test]
    fn skippableFrame_all_16_variants_roundtrip() {
        use crate::compress::zstd_compress::ZSTD_writeSkippableFrame;
        for variant in 0..16u32 {
            let payload = [variant as u8; 7];
            let mut buf = vec![0u8; 32];
            let w = ZSTD_writeSkippableFrame(&mut buf, &payload, variant);
            assert!(!crate::common::error::ERR_isError(w));
            let mut out = [0u8; 7];
            let mut got_variant = 0u32;
            let r = ZSTD_readSkippableFrame(&mut out, Some(&mut got_variant), &buf);
            assert_eq!(r, 7);
            assert_eq!(got_variant, variant);
            assert_eq!(&out, &payload);
        }
    }

    #[test]
    fn readSkippableFrame_returns_payload_and_variant() {
        // Build: magic + userData=5 + 5 payload bytes.
        let mut src = Vec::new();
        src.extend_from_slice(&(ZSTD_MAGIC_SKIPPABLE_START + 3).to_le_bytes()); // variant 3
        src.extend_from_slice(&5u32.to_le_bytes());
        src.extend_from_slice(b"hello");

        let mut dst = [0u8; 16];
        let mut variant: u32 = 0;
        let n = ZSTD_readSkippableFrame(&mut dst, Some(&mut variant), &src);
        assert_eq!(n, 5);
        assert_eq!(&dst[..5], b"hello");
        assert_eq!(variant, 3);
    }

    #[test]
    fn writeSkippableFrame_rejects_error_paths() {
        // Exercise every documented error path: dst too small for
        // header+payload, variant > 15, and verify the happy-path
        // boundary (dst exactly = header+payload succeeds).
        use crate::compress::zstd_compress::ZSTD_writeSkippableFrame;
        let payload = b"abcd".as_slice();
        // dst too small for even the 8-byte header.
        let mut tiny = [0u8; 4];
        assert!(crate::common::error::ERR_isError(ZSTD_writeSkippableFrame(
            &mut tiny, payload, 0
        )));
        // dst too small for header + payload.
        let mut no_room = [0u8; 11];
        assert!(crate::common::error::ERR_isError(ZSTD_writeSkippableFrame(
            &mut no_room,
            payload,
            0
        )));
        // magicVariant > 15 is out of spec.
        let mut ok_buf = [0u8; 64];
        assert!(crate::common::error::ERR_isError(ZSTD_writeSkippableFrame(
            &mut ok_buf,
            payload,
            16
        )));
        // Exact-fit dst succeeds.
        let mut exact = [0u8; 8 + 4];
        let n = ZSTD_writeSkippableFrame(&mut exact, payload, 0);
        assert_eq!(n, 12);
    }

    #[test]
    fn readSkippableFrame_rejects_non_skippable() {
        // Plain zstd frame magic should fail.
        let src = 0xFD2FB528u32.to_le_bytes();
        let mut dst = [0u8; 16];
        let rc = ZSTD_readSkippableFrame(&mut dst, None, &src);
        assert!(crate::common::error::ERR_isError(rc));
    }

    #[test]
    fn readSkippableFrame_rejects_short_src_and_truncated_frame() {
        // Three error paths: (1) src shorter than the 8-byte header,
        // (2) claimed frame size > src.len() (truncated mid-payload).
        // The existing tests cover non-skippable + small-dst; this
        // rounds out coverage to all 4 distinct reject paths.
        let mut dst = [0u8; 32];

        // (1) src too short for skippable header.
        let too_short = [0u8; 4];
        assert!(crate::common::error::ERR_isError(ZSTD_readSkippableFrame(
            &mut dst, None, &too_short
        )));

        // (2) header claims 20-byte payload but src is truncated to
        //     header + 5 bytes.
        let mut truncated = Vec::new();
        truncated.extend_from_slice(&ZSTD_MAGIC_SKIPPABLE_START.to_le_bytes());
        truncated.extend_from_slice(&20u32.to_le_bytes());
        truncated.extend_from_slice(&[0u8; 5]);
        assert!(crate::common::error::ERR_isError(ZSTD_readSkippableFrame(
            &mut dst, None, &truncated
        )));
    }

    #[test]
    fn readSkippableFrame_rejects_small_dst() {
        let mut src = Vec::new();
        src.extend_from_slice(&ZSTD_MAGIC_SKIPPABLE_START.to_le_bytes());
        src.extend_from_slice(&10u32.to_le_bytes());
        src.extend_from_slice(&[0u8; 10]);
        let mut dst = [0u8; 4]; // too small
        let rc = ZSTD_readSkippableFrame(&mut dst, None, &src);
        assert!(crate::common::error::ERR_isError(rc));
    }

    #[test]
    fn find_frame_compressed_size_skippable() {
        let mut src = Vec::new();
        src.extend_from_slice(&ZSTD_MAGIC_SKIPPABLE_START.to_le_bytes());
        src.extend_from_slice(&7u32.to_le_bytes());
        src.extend_from_slice(&[0u8; 7]);
        let sz = ZSTD_findFrameCompressedSize(&src);
        assert_eq!(sz, ZSTD_SKIPPABLEHEADERSIZE + 7);
    }

    #[test]
    fn find_decompressed_size_sums_frames() {
        // Two back-to-back raw "HELLO" frames + one skippable → 10.
        let mut src = make_raw_hello_frame();
        src.extend_from_slice(&ZSTD_MAGIC_SKIPPABLE_START.to_le_bytes());
        src.extend_from_slice(&3u32.to_le_bytes());
        src.extend_from_slice(&[0u8; 3]);
        src.extend_from_slice(&make_raw_hello_frame());
        let total = ZSTD_findDecompressedSize(&src);
        assert_eq!(total, 10);
    }

    #[test]
    fn decompress_frame_raw_block_roundtrip() {
        // Handcraft a minimal valid zstd frame with a single raw block.
        //   - Magic: ZSTD_MAGICNUMBER
        //   - FHD: singleSegment=1, fcsID=0 → byte 0x20. FCS is 1 byte.
        //   - FCS byte: 5 (declared frame content size)
        //   - Block header: lastBlock=1, bt_raw(=0), cSize=5 → (5<<3)|(0<<1)|1 = 0x29.
        //   - Raw payload: "HELLO"
        let mut src = Vec::new();
        src.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
        src.push(0x20);
        src.push(5);
        let bh = (5u32 << 3) | 1; // lastBlock=1, bt_raw=0, cSize=5
        src.push((bh & 0xFF) as u8);
        src.push(((bh >> 8) & 0xFF) as u8);
        src.push(((bh >> 16) & 0xFF) as u8);
        src.extend_from_slice(b"HELLO");

        let mut dst = vec![0u8; 32];
        let out = ZSTD_decompress(&mut dst, &src);
        assert!(
            !crate::common::error::ERR_isError(out),
            "err: {}",
            crate::common::error::ERR_getErrorName(out)
        );
        assert_eq!(out, 5);
        assert_eq!(&dst[..5], b"HELLO");
    }

    #[test]
    fn decompress_frame_rle_block_roundtrip() {
        // singleSegment frame, FCS=10, one RLE block of 10 bytes of 'Z'.
        // Block header: lastBlock=1, bt_rle(=1), origSize=10 →
        //   (10<<3)|(1<<1)|1 = 0x53.
        let mut src = Vec::new();
        src.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
        src.push(0x20); // FHD single-segment, no dict, FCS 1 byte
        src.push(10); // FCS
        let bh = (10u32 << 3) | (1 << 1) | 1;
        src.push((bh & 0xFF) as u8);
        src.push(((bh >> 8) & 0xFF) as u8);
        src.push(((bh >> 16) & 0xFF) as u8);
        src.push(b'Z');

        let mut dst = vec![0u8; 32];
        let out = ZSTD_decompress(&mut dst, &src);
        assert!(!crate::common::error::ERR_isError(out));
        assert_eq!(out, 10);
        for b in dst.iter().take(10) {
            assert_eq!(*b, b'Z');
        }
    }

    fn small_window_frame_with_block(block_header: u32, payload: &[u8]) -> Vec<u8> {
        let mut src = Vec::new();
        src.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
        src.push(0x00); // multi-segment, no FCS
        src.push(0x00); // windowSize = blockSizeMax = 1024
        src.push((block_header & 0xFF) as u8);
        src.push(((block_header >> 8) & 0xFF) as u8);
        src.push(((block_header >> 16) & 0xFF) as u8);
        src.extend_from_slice(payload);
        src
    }

    fn frame_with_1152_byte_window_and_empty_block() -> Vec<u8> {
        frame_with_window_descriptor_and_empty_block(0x01)
    }

    fn frame_with_window_descriptor_and_empty_block(window_descriptor: u8) -> Vec<u8> {
        let mut src = Vec::new();
        src.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
        src.push(0x00); // multi-segment, no FCS
        src.push(window_descriptor);
        src.push(0x01); // lastBlock=1, bt_raw=0, cBlockSize=0
        src.push(0x00);
        src.push(0x00);
        src
    }

    fn frame_with_window_log_and_empty_block(window_log: u8) -> Vec<u8> {
        frame_with_window_descriptor_and_empty_block((window_log - 10) << 3)
    }

    /// Since upstream `75aeac489` (S13) the one-shot frame loop rejects a
    /// block that decodes to more than blockSizeMax, raw and RLE blocks
    /// included, as the streaming path does.
    fn assert_one_shot_frame_decoders_reject_oversized_block(src: &[u8]) {
        use crate::common::xxhash::XXH64_state_t;
        use crate::decompress::zstd_decompress_block::{
            ZSTD_DCtx, ZSTD_buildDefaultSeqTables, ZSTD_decoder_entropy_rep,
        };

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_buildDefaultSeqTables(&mut dctx);
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut xxh = XXH64_state_t::default();
        let mut dst = vec![0u8; 2048];
        let mut consumed = 0usize;
        let rc = ZSTD_decompressFrame(&mut dctx, &mut rep, &mut xxh, &mut dst, src, &mut consumed);
        assert_eq!(rc, ERROR(ErrorCode::CorruptionDetected));

        let mut out = vec![0u8; 2048];
        assert_eq!(ZSTD_decompress(&mut out, src), ERROR(ErrorCode::CorruptionDetected));
    }

    #[test]
    fn one_shot_frame_decoders_reject_raw_block_larger_than_blockSizeMax() {
        let raw = vec![b'A'; 1025];
        let bh = (1025u32 << 3) | 1; // lastBlock=1, bt_raw=0
        let src = small_window_frame_with_block(bh, &raw);
        assert_one_shot_frame_decoders_reject_oversized_block(&src);
    }

    #[test]
    fn frame_decoders_check_first_block_header_before_dictionary_id() {
        use crate::common::xxhash::XXH64_state_t;
        use crate::decompress::zstd_decompress_block::ZSTD_decoder_entropy_rep;

        // A single-segment frame with a four-byte dictionary ID and content
        // size, truncated before the first block header.
        let src = [0x28, 0xb5, 0x2f, 0xfd, 0xa3, 1, 0, 0, 0, 0, 1, 0, 0];
        let mut dctx = ZSTD_createDCtx();
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut xxh = XXH64_state_t::default();
        let mut dst = [0; 256];
        let mut consumed = 0;
        assert_eq!(ZSTD_decompressDCtx(&mut dctx, &mut dst, &src), ERROR(ErrorCode::SrcSizeWrong));
        assert_eq!(ZSTD_decompressFrame_withOpStart(
            &mut dctx, &mut rep, &mut xxh, &mut dst, 1, &src, &mut consumed,
        ), ERROR(ErrorCode::SrcSizeWrong));
        assert_eq!(consumed, 0);
    }

    #[test]
    fn one_shot_frame_decoders_do_not_enforce_explicit_dctx_window_limit() {
        use crate::common::xxhash::XXH64_state_t;
        use crate::decompress::zstd_decompress_block::{
            ZSTD_DCtx, ZSTD_buildDefaultSeqTables, ZSTD_decoder_entropy_rep,
        };

        let src = frame_with_1152_byte_window_and_empty_block();

        let mut dctx = ZSTD_DCtx::new();
        dctx.d_windowLogMax = 10;
        dctx.d_maxWindowSize = 1 << 10;
        dctx.d_maxWindowSizeSet = true;
        ZSTD_buildDefaultSeqTables(&mut dctx);
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut xxh = XXH64_state_t::default();
        let mut dst = vec![0u8; 16];
        let mut consumed = 0usize;
        let rc = ZSTD_decompressFrame(&mut dctx, &mut rep, &mut xxh, &mut dst, &src, &mut consumed);
        assert_eq!(rc, 0);
        assert_eq!(consumed, src.len());

        let mut dctx = ZSTD_DCtx::new();
        dctx.d_windowLogMax = 10;
        dctx.d_maxWindowSize = 1 << 10;
        dctx.d_maxWindowSizeSet = true;
        ZSTD_buildDefaultSeqTables(&mut dctx);
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut xxh = XXH64_state_t::default();
        let mut dst = vec![0u8; 24];
        let mut consumed = 0usize;
        let rc = ZSTD_decompressFrame_withOpStart(
            &mut dctx,
            &mut rep,
            &mut xxh,
            &mut dst,
            8,
            &src,
            &mut consumed,
        );
        assert_eq!(rc, 0);
        assert_eq!(consumed, src.len());
    }

    #[test]
    fn public_one_shot_decoders_accept_window_above_default_cap() {
        use crate::common::xxhash::XXH64_state_t;
        use crate::decompress::zstd_decompress_block::{
            ZSTD_DCtx, ZSTD_buildDefaultSeqTables, ZSTD_decoder_entropy_rep,
        };

        let src = frame_with_window_log_and_empty_block((ZSTD_WINDOWLOG_LIMIT_DEFAULT + 1) as u8);
        let mut dst = [];
        assert_eq!(ZSTD_decompress(&mut dst, &src), 0);

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_buildDefaultSeqTables(&mut dctx);
        let mut rep = ZSTD_decoder_entropy_rep::default();
        let mut xxh = XXH64_state_t::default();
        assert_eq!(
            ZSTD_decompressDCtx_withState(&mut dctx, &mut rep, &mut xxh, &mut dst, &src),
            0
        );
    }

    #[test]
    fn decompressDCtx_reseeds_repcodes_for_each_concatenated_frame() {
        use crate::common::xxhash::XXH64_state_t;
        use crate::decompress::zstd_decompress_block::{
            ZSTD_DCtx, ZSTD_buildDefaultSeqTables, ZSTD_decoder_entropy_rep,
        };

        let frame = frame_with_1152_byte_window_and_empty_block();
        let mut concatenated = frame.clone();
        concatenated.extend_from_slice(&frame);

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_buildDefaultSeqTables(&mut dctx);
        let mut rep = ZSTD_decoder_entropy_rep { rep: [33, 44, 55] };
        let mut xxh = XXH64_state_t::default();
        let mut dst = [];

        let decoded =
            ZSTD_decompressDCtx_withState(&mut dctx, &mut rep, &mut xxh, &mut dst, &concatenated);
        assert_eq!(decoded, 0);
        assert_eq!(rep.rep, [1, 4, 8]);
        assert_eq!(dctx.ddict_rep, [1, 4, 8]);
    }

    #[test]
    fn streaming_decoder_still_rejects_window_above_default_cap() {
        use crate::common::error::{ERR_getErrorCode, ERR_isError};

        let src = frame_with_window_log_and_empty_block((ZSTD_WINDOWLOG_LIMIT_DEFAULT + 1) as u8);
        let mut dctx = ZSTD_DCtx::new();
        ZSTD_initDStream(&mut dctx);
        let mut out = [0u8; 1];
        let mut out_pos = 0usize;
        let mut in_pos = 0usize;
        let rc = ZSTD_decompressStream(&mut dctx, &mut out, &mut out_pos, &src, &mut in_pos);
        assert!(ERR_isError(rc));
        assert_eq!(
            ERR_getErrorCode(rc),
            ErrorCode::FrameParameterWindowTooLarge
        );
    }

    #[test]
    fn one_shot_frame_decoders_reject_rle_block_larger_than_blockSizeMax() {
        let bh = (1025u32 << 3) | (1 << 1) | 1; // lastBlock=1, bt_rle=1
        let src = small_window_frame_with_block(bh, &[b'R']);
        assert_one_shot_frame_decoders_reject_oversized_block(&src);
    }

    #[test]
    fn frame_header_reserved_bit_errors() {
        let mut src = Vec::new();
        src.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
        src.push(0x08); // reserved bit 3 set
        src.push(0);
        let mut zfh = ZSTD_FrameHeader::default();
        let rc = ZSTD_getFrameHeader(&mut zfh, &src);
        assert!(crate::common::error::ERR_isError(rc));
    }
}

// ZSTD_DCtx lives in `zstd_decompress_block` (since most of its fields
// are literal/sequence decoder state that lands first). Re-export here
// so upstream symbol lookups resolve.
pub use crate::decompress::zstd_decompress_block::ZSTD_DCtx;

/// Port of `ZSTD_createDCtx`. Rust port returns an owned `ZSTD_DCtx`
/// with default seq-tables pre-built.
pub fn ZSTD_createDCtx() -> Box<ZSTD_DCtx> {
    ZSTD_createDStream().expect("could not allocate a decompression context")
}

/// Port of `ZSTD_freeDCtx`. In the Rust port, dropping the Box frees.
pub fn ZSTD_freeDCtx(dctx: Box<ZSTD_DCtx>) -> usize {
    let customMem = dctx.customMem;
    crate::compress::zstd_compress::ZSTD_customFreeBox(dctx, customMem);
    0
}

/// Port of `ZSTD_copyRawBlock` (raw-block passthrough).
pub fn ZSTD_copyRawBlock(dst: &mut [u8], src: &[u8]) -> usize {
    if src.len() > dst.len() {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    dst[..src.len()].copy_from_slice(src);
    src.len()
}

/// Port of `ZSTD_setRleBlock` (RLE-block expansion).
pub fn ZSTD_setRleBlock(dst: &mut [u8], b: u8, regenSize: usize) -> usize {
    if regenSize > dst.len() {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    for d in dst[..regenSize].iter_mut() {
        *d = b;
    }
    regenSize
}

/// Rust-only variant of `ZSTD_decompressFrame` that begins writing at
/// `dst[op_start..]` instead of `dst[0..]`. Used by
/// `ZSTD_decompress_usingDict` to decode into a buffer whose initial
/// `op_start` bytes hold the dict history; back-references into the
/// dict resolve naturally against that prefix. Returns the number of
/// decoded bytes (i.e., `final_op - op_start`).
#[allow(clippy::too_many_arguments)]
pub fn ZSTD_decompressFrame_withOpStart(
    dctx: &mut crate::decompress::zstd_decompress_block::ZSTD_DCtx,
    entropy_rep: &mut crate::decompress::zstd_decompress_block::ZSTD_decoder_entropy_rep,
    xxh: &mut crate::common::xxhash::XXH64_state_t,
    dst: &mut [u8],
    op_start: usize,
    src: &[u8],
    src_consumed: &mut usize,
) -> usize {
    use crate::common::xxhash::{XXH64_digest, XXH64_reset, XXH64_update};
    use crate::decompress::zstd_decompress_block::{
        blockProperties_t, blockType_e, streaming_operation, ZSTD_blockHeaderSize,
        ZSTD_decompressBlock_internal, ZSTD_getcBlockSize,
    };
    // Minimum bytes needed to read the first frame header. Upstream's
    // `ZSTD_FRAMEHEADERSIZE_MIN(format)` is 6 for zstd1, 2 for
    // magicless — the latter lets magicless-mode decoders succeed on
    // payloads that the zstd1 cap would reject as "too small".
    let frameheadersize_min = ZSTD_FRAMEHEADERSIZE_MIN(dctx.format);
    let mut ip: usize = 0;
    let mut op: usize = op_start;
    let mut remaining = src.len();
    if remaining < frameheadersize_min + ZSTD_blockHeaderSize {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    let headerSize = ZSTD_frameHeaderSize_internal(src, dctx.format);
    if crate::common::error::ERR_isError(headerSize) {
        return headerSize;
    }
    if remaining < headerSize + ZSTD_blockHeaderSize {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    let saved_window_cap = dctx.d_maxWindowSize;
    if !dctx.d_maxWindowSizeSet {
        dctx.d_maxWindowSize = u64::MAX;
    }
    let rc = ZSTD_decodeFrameHeader(dctx, src, headerSize);
    if !dctx.d_maxWindowSizeSet {
        dctx.d_maxWindowSize = saved_window_cap;
    }
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    // Shrink the blockSizeMax if enabled
    if dctx.maxBlockSizeParam != 0 {
        dctx.fParams.blockSizeMax = dctx.fParams.blockSizeMax.min(dctx.maxBlockSizeParam as u32);
        dctx.blockSizeMax = dctx.fParams.blockSizeMax as usize;
    }
    let zfh = dctx.fParams;
    if zfh.frameType != ZSTD_FrameType_e::ZSTD_frame {
        return ERROR(ErrorCode::PrefixUnknown);
    }
    let validateChecksum = zfh.checksumFlag != 0
        && dctx.forceIgnoreChecksum
            == crate::compress::zstd_compress::ZSTD_forceIgnoreChecksum_e::ZSTD_d_validateChecksum;
    if validateChecksum {
        XXH64_reset(xxh, 0);
    }
    if dctx.isFrameDecompression != 0 {
        entropy_rep.rep = dctx.ddict_rep;
    }
    ip += zfh.headerSize as usize;
    remaining -= zfh.headerSize as usize;
    loop {
        let mut bp = blockProperties_t {
            blockType: blockType_e::bt_raw,
            lastBlock: 0,
            origSize: 0,
        };
        let cBlockSize = ZSTD_getcBlockSize(&src[ip..], &mut bp);
        if crate::common::error::ERR_isError(cBlockSize) {
            return cBlockSize;
        }
        ip += ZSTD_blockHeaderSize;
        remaining -= ZSTD_blockHeaderSize;
        if cBlockSize > remaining {
            return ERROR(ErrorCode::SrcSizeWrong);
        }
        /* An RLE block's compressed size is 1 byte, whatever size it regenerates */
        if cBlockSize > dctx.fParams.blockSizeMax as usize {
            return ERROR(ErrorCode::CorruptionDetected);
        }
        let decodedSize = match bp.blockType {
            blockType_e::bt_compressed => ZSTD_decompressBlock_internal(
                dctx,
                entropy_rep,
                dst,
                op,
                &src[ip..ip + cBlockSize],
                streaming_operation::not_streaming,
            ),
            blockType_e::bt_raw => ZSTD_copyRawBlock(&mut dst[op..], &src[ip..ip + cBlockSize]),
            blockType_e::bt_rle => ZSTD_setRleBlock(&mut dst[op..], src[ip], bp.origSize as usize),
            blockType_e::bt_reserved => return ERROR(ErrorCode::CorruptionDetected),
        };
        if crate::common::error::ERR_isError(decodedSize) {
            return decodedSize;
        }
        if decodedSize > dctx.fParams.blockSizeMax as usize {
            // Decompressed Block Size Exceeds Maximum
            return ERROR(ErrorCode::CorruptionDetected);
        }
        if validateChecksum && decodedSize > 0 {
            XXH64_update(xxh, &dst[op..op + decodedSize]);
        }
        op += decodedSize;
        ip += cBlockSize;
        remaining -= cBlockSize;
        if bp.lastBlock != 0 {
            break;
        }
    }
    let decoded = op - op_start;
    if zfh.frameContentSize != ZSTD_CONTENTSIZE_UNKNOWN && (decoded as u64) != zfh.frameContentSize
    {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    if zfh.checksumFlag != 0 {
        if remaining < 4 {
            return ERROR(ErrorCode::ChecksumWrong);
        }
        if validateChecksum {
            let calc = XXH64_digest(xxh) as u32;
            let read = MEM_readLE32(&src[ip..ip + 4]);
            if calc != read {
                return ERROR(ErrorCode::ChecksumWrong);
            }
        }
        ip += 4;
    }
    *src_consumed = ip;
    decoded
}

/// Port of `ZSTD_decompressFrame` (`zstd_decompress.c:949`). Frame-level
/// driver: parses the frame header, iterates blocks until `lastBlock`,
/// dispatches RAW / RLE / compressed paths, and validates the frame
/// checksum when present. Rust signature returns the decoded byte count
/// and reports input consumption via `*src_consumed` (upstream mutates
/// `*srcPtr` / `*srcSizePtr`).
pub fn ZSTD_decompressFrame(
    dctx: &mut crate::decompress::zstd_decompress_block::ZSTD_DCtx,
    entropy_rep: &mut crate::decompress::zstd_decompress_block::ZSTD_decoder_entropy_rep,
    xxh: &mut crate::common::xxhash::XXH64_state_t,
    dst: &mut [u8],
    src: &[u8],
    src_consumed: &mut usize,
) -> usize {
    use crate::common::xxhash::{XXH64_digest, XXH64_reset, XXH64_update};
    use crate::decompress::zstd_decompress_block::{
        blockProperties_t, blockType_e, streaming_operation, ZSTD_blockHeaderSize,
        ZSTD_decompressBlock_internal, ZSTD_getcBlockSize,
    };

    let mut ip: usize = 0;
    let mut op: usize = 0;
    let mut remaining = src.len();

    // Honor `dctx.format`: magicless frames skip the 4-byte magic,
    // so the minimum header is 2 bytes + block header, not 6+3.
    let frameHeaderSizeMin = ZSTD_FRAMEHEADERSIZE_MIN(dctx.format);
    if remaining < frameHeaderSizeMin + ZSTD_blockHeaderSize {
        return ERROR(ErrorCode::SrcSizeWrong);
    }

    // Parse frame header.
    let headerSize = ZSTD_frameHeaderSize_internal(src, dctx.format);
    if crate::common::error::ERR_isError(headerSize) {
        return headerSize;
    }
    if remaining < headerSize + ZSTD_blockHeaderSize {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    let saved_window_cap = dctx.d_maxWindowSize;
    if !dctx.d_maxWindowSizeSet {
        dctx.d_maxWindowSize = u64::MAX;
    }
    let rc = ZSTD_decodeFrameHeader(dctx, src, headerSize);
    if !dctx.d_maxWindowSizeSet {
        dctx.d_maxWindowSize = saved_window_cap;
    }
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    // Shrink the blockSizeMax if enabled
    if dctx.maxBlockSizeParam != 0 {
        dctx.fParams.blockSizeMax = dctx.fParams.blockSizeMax.min(dctx.maxBlockSizeParam as u32);
        dctx.blockSizeMax = dctx.fParams.blockSizeMax as usize;
    }
    let zfh = dctx.fParams;
    if zfh.frameType != ZSTD_FrameType_e::ZSTD_frame {
        // Skippable frames are valid but carry no payload — caller
        // should use a different entry point. We reject here.
        return ERROR(ErrorCode::PrefixUnknown);
    }
    let validateChecksum = zfh.checksumFlag != 0
        && dctx.forceIgnoreChecksum
            == crate::compress::zstd_compress::ZSTD_forceIgnoreChecksum_e::ZSTD_d_validateChecksum;
    if validateChecksum {
        XXH64_reset(xxh, 0);
    }
    if dctx.isFrameDecompression != 0 {
        entropy_rep.rep = dctx.ddict_rep;
    }

    ip += zfh.headerSize as usize;
    remaining -= zfh.headerSize as usize;

    loop {
        let mut bp = blockProperties_t {
            blockType: blockType_e::bt_raw,
            lastBlock: 0,
            origSize: 0,
        };
        let cBlockSize = ZSTD_getcBlockSize(&src[ip..], &mut bp);
        if crate::common::error::ERR_isError(cBlockSize) {
            return cBlockSize;
        }
        ip += ZSTD_blockHeaderSize;
        remaining -= ZSTD_blockHeaderSize;
        if cBlockSize > remaining {
            return ERROR(ErrorCode::SrcSizeWrong);
        }
        /* An RLE block's compressed size is 1 byte, whatever size it regenerates */
        if cBlockSize > dctx.fParams.blockSizeMax as usize {
            return ERROR(ErrorCode::CorruptionDetected);
        }

        let decodedSize = match bp.blockType {
            blockType_e::bt_compressed => ZSTD_decompressBlock_internal(
                dctx,
                entropy_rep,
                dst,
                op,
                &src[ip..ip + cBlockSize],
                streaming_operation::not_streaming,
            ),
            blockType_e::bt_raw => ZSTD_copyRawBlock(&mut dst[op..], &src[ip..ip + cBlockSize]),
            blockType_e::bt_rle => ZSTD_setRleBlock(&mut dst[op..], src[ip], bp.origSize as usize),
            blockType_e::bt_reserved => {
                return ERROR(ErrorCode::CorruptionDetected);
            }
        };
        if crate::common::error::ERR_isError(decodedSize) {
            return decodedSize;
        }
        if decodedSize > dctx.fParams.blockSizeMax as usize {
            // Decompressed Block Size Exceeds Maximum
            return ERROR(ErrorCode::CorruptionDetected);
        }
        if validateChecksum && decodedSize > 0 {
            XXH64_update(xxh, &dst[op..op + decodedSize]);
        }
        op += decodedSize;
        ip += cBlockSize;
        remaining -= cBlockSize;
        if bp.lastBlock != 0 {
            break;
        }
    }

    // FrameContentSize check (if declared).
    if zfh.frameContentSize != ZSTD_CONTENTSIZE_UNKNOWN && (op as u64) != zfh.frameContentSize {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    // Checksum trailer.
    if zfh.checksumFlag != 0 {
        if remaining < 4 {
            return ERROR(ErrorCode::ChecksumWrong);
        }
        if validateChecksum {
            let calc = XXH64_digest(xxh) as u32;
            let read = MEM_readLE32(&src[ip..ip + 4]);
            if calc != read {
                return ERROR(ErrorCode::ChecksumWrong);
            }
        }
        ip += 4;
    }

    *src_consumed = ip;
    op
}

/// Port of `ZSTD_decompressDCtx` (`zstd_decompress.c`), with the upstream
/// `(dctx, dst, src)` signature. Compatible with sticky parameters.
/// The streaming session of `dctx` is reset first, as with
/// `ZSTD_DCtx_reset(dctx, ZSTD_reset_session_only)`. See
/// `ZSTD_DCtx_refPrefix` for the effect on a referenced prefix.
pub fn ZSTD_decompressDCtx(
    dctx: &mut crate::decompress::zstd_decompress_block::ZSTD_DCtx,
    dst: &mut [u8],
    src: &[u8],
) -> usize {
    let mut rep = crate::decompress::zstd_decompress_block::ZSTD_decoder_entropy_rep::default();
    let mut xxh = crate::common::xxhash::XXH64_state_t::default();
    ZSTD_decompressDCtx_withState(dctx, &mut rep, &mut xxh, dst, src)
}

/// Rust-only body of `ZSTD_decompressDCtx` taking the per-call repcode and
/// checksum state explicitly. With a `ZSTD_d_refMultipleDDicts` set, each
/// frame selects its DDict from the set; otherwise the single dictionary
/// is resolved once for the entire call, including concatenated frames
/// and single-use prefixes (upstream:
/// `ZSTD_decompress_usingDDict(dctx, .., ZSTD_getDDict(dctx))`).
pub(crate) fn ZSTD_decompressDCtx_withState(
    dctx: &mut crate::decompress::zstd_decompress_block::ZSTD_DCtx,
    entropy_rep: &mut crate::decompress::zstd_decompress_block::ZSTD_decoder_entropy_rep,
    xxh: &mut crate::common::xxhash::XXH64_state_t,
    dst: &mut [u8],
    src: &[u8],
) -> usize {
    // Reset first: this may discard a prefix abandoned by an unfinished
    // stream, which must happen before the dictionary is resolved.
    ZSTD_DCtx_resetSession(dctx);
    if dctx.refMultipleDDicts
        == crate::compress::zstd_compress::ZSTD_refMultipleDDicts_e::ZSTD_rmd_refMultipleDDicts
        && dctx.ddictSet.is_some()
    {
        return ZSTD_decompressMultiFrame_internal(dctx, entropy_rep, xxh, dst, src, &[], None, true);
    }
    let ddict = ZSTD_getDDict(dctx);
    ZSTD_decompressMultiFrame_internal(dctx, entropy_rep, xxh, dst, src, &[], ddict.as_ref(), false)
}

/// Port of upstream's one-shot `ZSTD_decompress` (`zstd.h:176`).
/// Decompresses a complete frame in `src` into `dst` and returns the
/// decoded byte count (or an `ErrorCode`-bearing return value if
/// `ZSTD_isError`). No dctx re-use, no streaming, no dict — the
/// simplest entry point. For context-managed, streaming, or
/// dict-bearing flows use `ZSTD_decompressDCtx` /
/// `ZSTD_decompressStream` / `ZSTD_decompress_usingDict` instead.
///
/// `dst` must be at least as large as the frame's declared content
/// size (`ZSTD_getFrameContentSize`); passing a short buffer returns
/// a `ZSTD_error_dstSize_tooSmall` error code.
pub fn ZSTD_decompress(dst: &mut [u8], src: &[u8]) -> usize {
    use crate::common::xxhash::XXH64_state_t;
    use crate::decompress::zstd_decompress_block::{
        ZSTD_DCtx, ZSTD_buildDefaultSeqTables, ZSTD_decoder_entropy_rep,
    };
    let Some(mut dctx) = ZSTD_DCtx::try_new() else {
        return ERROR(ErrorCode::MemoryAllocation);
    };
    ZSTD_buildDefaultSeqTables(&mut dctx);
    let mut rep = ZSTD_decoder_entropy_rep::default();
    let mut xxh = XXH64_state_t::default();
    ZSTD_decompressDCtx_withState(&mut dctx, &mut rep, &mut xxh, dst, src)
}

/// Port of `ZSTD_decompress_usingDict` (`zstd_decompress.c:1166`):
/// `ZSTD_decompressMultiFrame` with `dict`, which every frame installs
/// through `ZSTD_decompressBegin_usingDict` (a zstd-format dictionary
/// contributes its entropy tables, repeat offsets and the content after
/// its header; any other buffer is raw content). The context's own
/// dictionary (`ZSTD_DCtx_loadDictionary` & co.) is neither used nor
/// changed. The streaming session of `dctx` is reset first, as with
/// `ZSTD_DCtx_reset(dctx, ZSTD_reset_session_only)`.
pub fn ZSTD_decompress_usingDict(
    dctx: &mut ZSTD_DCtx,
    dst: &mut [u8],
    src: &[u8],
    dict: &[u8],
) -> usize {
    ZSTD_DCtx_resetSession(dctx);
    let mut rep = crate::decompress::zstd_decompress_block::ZSTD_decoder_entropy_rep::default();
    let mut xxh = crate::common::xxhash::XXH64_state_t::default();
    ZSTD_decompressMultiFrame_internal(dctx, &mut rep, &mut xxh, dst, src, dict, None, false)
}

/// Port of `ZSTD_decompressMultiFrame` (`zstd_decompress.c:1070`). Walks
/// `src` through successive frames and skippable frames, appending each
/// frame's output to `dst`. Each frame starts from `ZSTD_decompressBegin`
/// state plus the dictionary: `ddict` when given, the DDict the frame's
/// dictID selects from the `ZSTD_d_refMultipleDDicts` set with
/// `useDDictSet`, else the raw `dict` bytes (empty = no dictionary).
fn ZSTD_decompressMultiFrame_internal(
    dctx: &mut ZSTD_DCtx,
    entropy_rep: &mut crate::decompress::zstd_decompress_block::ZSTD_decoder_entropy_rep,
    xxh: &mut crate::common::xxhash::XXH64_state_t,
    dst: &mut [u8],
    src: &[u8],
    dict: &[u8],
    ddict: Option<&crate::decompress::zstd_ddict::ZSTD_DDict>,
    useDDictSet: bool,
) -> usize {
    let mut moreThan1Frame = false;
    let mut ip = 0usize;
    let mut op = 0usize;

    debug_assert!(dict.is_empty() || ddict.is_none()); // either dict or ddict set, not both
    // Rust-only: the frames of this call share `dict`, borrowed for the
    // whole call, so each can reuse the previous frame's copy of it.
    let callDictKey = if dict.is_empty() {
        0
    } else {
        crate::decompress::zstd_decompress_block::ZSTD_dictKey::next_call_key()
    };
    debug_assert!(
        !useDDictSet
            || (dctx.refMultipleDDicts
                == crate::compress::zstd_compress::ZSTD_refMultipleDDicts_e::ZSTD_rmd_refMultipleDDicts
                && dctx.ddictSet.is_some()
                && !dctx.ddictLocal
                && dctx.ddict.is_none()
                && dict.is_empty()
                && ddict.is_none())
    );

    while src.len() - ip >= ZSTD_startingInputLength(dctx.format) {
        let mut frameDDict = ddict;
        let selected: Option<crate::decompress::zstd_ddict::ZSTD_DDict>;
        let rem = &src[ip..];
        if dctx.format == ZSTD_format_e::ZSTD_f_zstd1 && rem.len() >= 4 {
            let magicNumber = MEM_readLE32(&rem[..4]);
            if (magicNumber & ZSTD_MAGIC_SKIPPABLE_MASK) == ZSTD_MAGIC_SKIPPABLE_START {
                // skippable frame detected : skip it
                let skippableSize = readSkippableFrameSize(rem);
                if crate::common::error::ERR_isError(skippableSize) {
                    return skippableSize;
                }
                ip += skippableSize;
                continue; // check next frame
            }
        }

        if useDDictSet {
            let mut zfh = ZSTD_FrameHeader::default();
            let hSize = ZSTD_getFrameHeader_advanced(&mut zfh, rem, dctx.format);
            // Invalid/incomplete headers must not change dictionary selection.
            // ZSTD_decompressFrame() will report the header error.
            if hSize == 0 && zfh.frameType == ZSTD_FrameType_e::ZSTD_frame {
                let mut found = None;
                let rc = ZSTD_DCtx_getFrameDDict(dctx, zfh.dictID, &mut found);
                if crate::common::error::ERR_isError(rc) {
                    return rc;
                }
                selected = found;
                frameDDict = selected.as_ref();
            }
        }
        let rc = match frameDDict {
            // Use either the explicit DDict or the one selected from the set.
            Some(dd) => ZSTD_decompressBegin_usingDDict(dctx, dd),
            // this will initialize correctly with no dict if dict is empty
            None => {
                dctx.pending_dict_key = callDictKey;
                let rc = ZSTD_decompressBegin_usingDict(dctx, dict);
                dctx.pending_dict_key = 0;
                rc
            }
        };
        dctx.bufferlessFrame = false;
        if crate::common::error::ERR_isError(rc) {
            return rc;
        }

        let mut consumed = 0usize;
        let res = ZSTD_decompressFrame(dctx, entropy_rep, xxh, &mut dst[op..], rem, &mut consumed);
        if crate::common::error::ERR_isError(res) {
            if crate::common::error::ERR_getErrorCode(res) == ErrorCode::PrefixUnknown
                && moreThan1Frame
            {
                // At least one frame successfully completed, but following
                // bytes are garbage: more likely a srcSize error.
                return ERROR(ErrorCode::SrcSizeWrong);
            }
            return res;
        }
        ip += consumed;
        op += res;
        moreThan1Frame = true;
    }

    if ip != src.len() {
        // input not entirely consumed
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    op
}

/// Port of `ZSTD_dParam_getBounds`. Returns the valid range for a
/// decompression parameter. Upstream: `[ZSTD_WINDOWLOG_ABSOLUTEMIN,
/// ZSTD_WINDOWLOG_MAX]` — 10..31 on 64-bit, 10..30 on 32-bit. The
/// default cap is `ZSTD_WINDOWLOG_LIMIT_DEFAULT` (27), not the
/// upper bound.
pub fn ZSTD_dParam_getBounds(
    param: ZSTD_dParameter,
) -> crate::compress::zstd_compress::ZSTD_bounds {
    match param {
        ZSTD_dParameter::ZSTD_d_windowLogMax => {
            let upper = if crate::common::mem::MEM_32bits() != 0 {
                ZSTD_WINDOWLOG_MAX_32 as i32
            } else {
                ZSTD_WINDOWLOG_MAX_64 as i32
            };
            crate::compress::zstd_compress::ZSTD_bounds {
                error: 0,
                lowerBound: 10,
                upperBound: upper,
            }
        }
        ZSTD_dParameter::ZSTD_d_format => crate::compress::zstd_compress::ZSTD_bounds {
            error: 0,
            lowerBound: ZSTD_format_e::ZSTD_f_zstd1 as i32,
            upperBound: ZSTD_format_e::ZSTD_f_zstd1_magicless as i32,
        },
        ZSTD_dParameter::ZSTD_d_forceIgnoreChecksum => {
            crate::compress::zstd_compress::ZSTD_bounds {
                error: 0,
                lowerBound:
                    crate::compress::zstd_compress::ZSTD_forceIgnoreChecksum_e::ZSTD_d_validateChecksum
                        as i32,
                upperBound:
                    crate::compress::zstd_compress::ZSTD_forceIgnoreChecksum_e::ZSTD_d_ignoreChecksum
                        as i32,
            }
        }
        ZSTD_dParameter::ZSTD_d_stableOutBuffer => crate::compress::zstd_compress::ZSTD_bounds {
            error: 0,
            lowerBound: crate::compress::zstd_compress::ZSTD_bufferMode_e::ZSTD_bm_buffered as i32,
            upperBound: crate::compress::zstd_compress::ZSTD_bufferMode_e::ZSTD_bm_stable as i32,
        },
        ZSTD_dParameter::ZSTD_d_refMultipleDDicts => crate::compress::zstd_compress::ZSTD_bounds {
            error: 0,
            lowerBound:
                crate::compress::zstd_compress::ZSTD_refMultipleDDicts_e::ZSTD_rmd_refSingleDDict
                    as i32,
            upperBound:
                crate::compress::zstd_compress::ZSTD_refMultipleDDicts_e::ZSTD_rmd_refMultipleDDicts
                    as i32,
        },
        ZSTD_dParameter::ZSTD_d_disableHuffmanAssembly => {
            crate::compress::zstd_compress::ZSTD_bounds { error: 0, lowerBound: 0, upperBound: 1 }
        }
        ZSTD_dParameter::ZSTD_d_maxBlockSize => crate::compress::zstd_compress::ZSTD_bounds {
            error: 0,
            lowerBound: crate::compress::zstd_compress::ZSTD_BLOCKSIZE_MAX_MIN as i32,
            upperBound: crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX as i32,
        },
    }
}

/// Port of `ZSTD_DCtx_trace_end` (zstd_decompress.c:922). Upstream
/// emits a decompress-end trace event when `ZSTD_TRACE` is compiled
/// in. v0.1 has no tracing infrastructure — intentional no-op.
#[inline]
pub fn ZSTD_DCtx_trace_end(
    _dctx: &ZSTD_DCtx,
    _uncompressedSize: u64,
    _compressedSize: u64,
    _streaming: i32,
) {
}

/// Port of `ZSTD_clearDict` (zstd_decompress.c:316). Drops the
/// dictionary the context references — semantically `refDDict(NULL)`.
/// The decoding state of a frame in progress is not touched; every frame
/// starts from `ZSTD_decompressBegin_usingDDict`.
pub fn ZSTD_clearDict(dctx: &mut ZSTD_DCtx) {
    // Rust-only: release the DDict handles (a bufferless frame in progress
    // keeps the one it reads), then the dictionary copies kept for the next
    // frame. The Huffman table of a DDict that the literal decoder still
    // refers to is copied into the context, as a session reset does.
    ZSTD_releaseSharedStreamDict(dctx);
    ZSTD_DCtx_resetFrameState_huf(dctx);
    dctx.dict_cache = Vec::new();
    dctx.dict_cache_key = crate::decompress::zstd_decompress_block::ZSTD_dictKey::None;
    dctx.history_dict_cache = Vec::new();
    dctx.history_dict_cache_key = crate::decompress::zstd_decompress_block::ZSTD_dictKey::None;
    dctx.ddict = None;
    dctx.ddictLocal = false;
    dctx.dictUses = ZSTD_dictUses_e::ZSTD_dont_use;
}

/// Rust-only: drops the handle `stream_dict` holds on a DDict, which
/// upstream's per-frame pointers into it don't keep alive (as the
/// dictionary is cleared); a bufferless frame in progress keeps it.
fn ZSTD_releaseSharedStreamDict(dctx: &mut ZSTD_DCtx) {
    if matches!(
        dctx.stream_dict,
        crate::decompress::zstd_decompress_block::ZSTD_dictBytes::Shared { .. }
    ) {
        // A frame begun with the bufferless or block-level API and not
        // finished (the caller may change the dictionary after
        // `ZSTD_decompressBegin_usingDDict` or between blocks) keeps reading
        // the one it began with, as upstream's pointers do: it keeps the
        // handle until the next frame begins. A finished frame leaves
        // `expected == 0` at the frame-header stage; a begun one expects its
        // header (or, block-level, never moves on). The one-shot and
        // streaming decoders never need this.
        if dctx.bufferlessFrame
            && (dctx.stage != ZSTD_dStage::ZSTDds_getFrameHeaderSize || dctx.expected != 0)
        {
            return;
        }
        dctx.stream_dict.clear();
        dctx.stream_dict_key = crate::decompress::zstd_decompress_block::ZSTD_dictKey::None;
    }
}

/// Port of `ZSTD_clearDDictSet` (`zstd_decompress.c`): discard the
/// referenced DDicts (`ZSTD_d_refMultipleDDicts`) without freeing them.
/// Rust: the set holds shared handles, which are dropped with it.
fn ZSTD_clearDDictSet(dctx: &mut ZSTD_DCtx) {
    ZSTD_releaseSharedStreamDict(dctx);
    if let Some(set) = dctx.ddictSet.take() {
        debug_assert!(dctx.staticSize == 0);
        ZSTD_freeDDictHashSet(set, dctx.customMem);
    }
}

pub const DDICT_HASHSET_MAX_LOAD_FACTOR_COUNT_MULT: usize = 4;
/// With `..._COUNT_MULT`, a 0.75 load factor without floats: the table
/// is full when `count * COUNT_MULT >= size * SIZE_MULT`.
pub const DDICT_HASHSET_MAX_LOAD_FACTOR_SIZE_MULT: usize = 3;
pub const DDICT_HASHSET_TABLE_BASE_SIZE: usize = 64;
pub const DDICT_HASHSET_RESIZE_FACTOR: usize = 2;

/// Port of upstream `ZSTD_DDictHashSet`: an open-addressed table of
/// DDicts keyed by `dictID`. Upstream stores `const ZSTD_DDict*`; this
/// port stores shared `ZSTD_DDict` handles (an `Arc` clone, no copy).
#[derive(Clone)]
pub struct ZSTD_DDictHashSet {
    pub(crate) ddictPtrTable: Vec<Option<crate::decompress::zstd_ddict::ZSTD_DDict>>,
    pub(crate) ddictPtrTableSize: usize,
    pub(crate) ddictPtrCount: usize,
}

/// Port of `ZSTD_DDictHashSet_getIndex`.
pub(crate) fn ZSTD_DDictHashSet_getIndex(hashSet: &ZSTD_DDictHashSet, dictID: u32) -> usize {
    let hash = crate::common::xxhash::XXH64(&dictID.to_le_bytes(), 0);
    (hash as usize) & (hashSet.ddictPtrTableSize - 1)
}

/// Port of `ZSTD_DDictHashSet_emplaceDDict`. Inserts without resizing,
/// replacing an existing DDict with the same dictID.
pub(crate) fn ZSTD_DDictHashSet_emplaceDDict(
    hashSet: &mut ZSTD_DDictHashSet,
    ddict: &crate::decompress::zstd_ddict::ZSTD_DDict,
) -> usize {
    use crate::decompress::zstd_ddict::ZSTD_getDictID_fromDDict;

    let dictID = ZSTD_getDictID_fromDDict(ddict);
    let mut idx = ZSTD_DDictHashSet_getIndex(hashSet, dictID);
    let idxRangeMask = hashSet.ddictPtrTableSize - 1;
    if hashSet.ddictPtrCount == hashSet.ddictPtrTableSize {
        return ERROR(ErrorCode::Generic);
    }
    while let Some(existing) = &hashSet.ddictPtrTable[idx] {
        if ZSTD_getDictID_fromDDict(existing) == dictID {
            hashSet.ddictPtrTable[idx] = Some(ddict.clone());
            return 0;
        }
        idx = (idx + 1) & idxRangeMask;
    }
    hashSet.ddictPtrTable[idx] = Some(ddict.clone());
    hashSet.ddictPtrCount += 1;
    0
}

/// Port of `ZSTD_DDictHashSet_expand`.
pub(crate) fn ZSTD_DDictHashSet_expand(
    hashSet: &mut ZSTD_DDictHashSet,
    _customMem: crate::compress::zstd_compress::ZSTD_customMem,
) -> usize {
    let Some(newSize) = hashSet.ddictPtrTableSize.checked_mul(DDICT_HASHSET_RESIZE_FACTOR) else {
        return ERROR(ErrorCode::MemoryAllocation);
    };
    let mut newTable = Vec::new();
    if newTable.try_reserve_exact(newSize).is_err() {
        return ERROR(ErrorCode::MemoryAllocation);
    }
    newTable.resize(newSize, None);
    let oldTable = core::mem::replace(&mut hashSet.ddictPtrTable, newTable);
    hashSet.ddictPtrTableSize = newSize;
    hashSet.ddictPtrCount = 0;
    for ddict in oldTable.into_iter().flatten() {
        let rc = ZSTD_DDictHashSet_emplaceDDict(hashSet, &ddict);
        if crate::common::error::ERR_isError(rc) {
            return rc;
        }
    }
    0
}

/// Port of `ZSTD_DDictHashSet_getDDict`. The probe ends at an empty slot;
/// ID 0 is a valid key (raw-content dictionaries), not an empty slot.
pub(crate) fn ZSTD_DDictHashSet_getDDict(
    hashSet: &ZSTD_DDictHashSet,
    dictID: u32,
) -> Option<&crate::decompress::zstd_ddict::ZSTD_DDict> {
    use crate::decompress::zstd_ddict::ZSTD_getDictID_fromDDict;

    let mut idx = ZSTD_DDictHashSet_getIndex(hashSet, dictID);
    let idxRangeMask = hashSet.ddictPtrTableSize - 1;
    loop {
        match &hashSet.ddictPtrTable[idx] {
            Some(ddict) if ZSTD_getDictID_fromDDict(ddict) == dictID => return Some(ddict),
            Some(_) => idx = (idx + 1) & idxRangeMask,
            None => return None,
        }
    }
}

/// Port of `ZSTD_createDDictHashSet`.
pub(crate) fn ZSTD_createDDictHashSet(
    _customMem: crate::compress::zstd_compress::ZSTD_customMem,
) -> Option<ZSTD_DDictHashSet> {
    let mut ddictPtrTable = Vec::new();
    ddictPtrTable.try_reserve_exact(DDICT_HASHSET_TABLE_BASE_SIZE).ok()?;
    ddictPtrTable.resize(DDICT_HASHSET_TABLE_BASE_SIZE, None);
    Some(ZSTD_DDictHashSet {
        ddictPtrTable,
        ddictPtrTableSize: DDICT_HASHSET_TABLE_BASE_SIZE,
        ddictPtrCount: 0,
    })
}

/// Port of `ZSTD_freeDDictHashSet`. Drops the table and the DDict
/// handles it holds (upstream frees only the table; the DDicts belong to
/// the caller).
pub(crate) fn ZSTD_freeDDictHashSet(
    hashSet: ZSTD_DDictHashSet,
    _customMem: crate::compress::zstd_compress::ZSTD_customMem,
) {
    drop(hashSet);
}

/// Port of `ZSTD_DDictHashSet_addDDict`.
pub(crate) fn ZSTD_DDictHashSet_addDDict(
    hashSet: &mut ZSTD_DDictHashSet,
    ddict: &crate::decompress::zstd_ddict::ZSTD_DDict,
    customMem: crate::compress::zstd_compress::ZSTD_customMem,
) -> usize {
    if hashSet.ddictPtrCount * DDICT_HASHSET_MAX_LOAD_FACTOR_COUNT_MULT
        >= hashSet.ddictPtrTableSize * DDICT_HASHSET_MAX_LOAD_FACTOR_SIZE_MULT
    {
        let rc = ZSTD_DDictHashSet_expand(hashSet, customMem);
        if crate::common::error::ERR_isError(rc) {
            return rc;
        }
    }
    ZSTD_DDictHashSet_emplaceDDict(hashSet, ddict)
}

/// Port of `ZSTD_DCtx_getFrameDDict` (`zstd_decompress.c`): look up the
/// DDict for a complete, valid Zstandard frame header. The result is for
/// this frame only; it does not change the single-DDict state.
///
/// Returns `dictionary_wrong` if the set does not contain a requested
/// nonzero ID. For ID 0, returns the registered DDict, or `None` to use no
/// dictionary. Must be called before installing the dictionary's decoding
/// state. Rust: `*ddict` receives a shared handle.
pub(crate) fn ZSTD_DCtx_getFrameDDict(
    dctx: &ZSTD_DCtx,
    dictID: u32,
    ddict: &mut Option<crate::decompress::zstd_ddict::ZSTD_DDict>,
) -> usize {
    debug_assert!(
        dctx.refMultipleDDicts
            == crate::compress::zstd_compress::ZSTD_refMultipleDDicts_e::ZSTD_rmd_refMultipleDDicts
    );
    debug_assert!(!dctx.ddictLocal && dctx.ddict.is_none());
    debug_assert!(dctx.dictUses == ZSTD_dictUses_e::ZSTD_dont_use);
    let Some(set) = dctx.ddictSet.as_ref() else {
        debug_assert!(false, "ZSTD_DCtx_getFrameDDict without a DDict set");
        return ERROR(ErrorCode::Generic);
    };
    let frameDDict = ZSTD_DDictHashSet_getDDict(set, dictID);
    if frameDDict.is_none() && dictID != 0 {
        return ERROR(ErrorCode::DictionaryWrong);
    }
    debug_assert!(frameDDict.is_none_or(|d| {
        crate::decompress::zstd_ddict::ZSTD_getDictID_fromDDict(d) == dictID
    }));
    *ddict = frameDDict.cloned();
    0
}

/// Port of `ZSTD_getDDict` (`zstd_decompress.c:1180`): the dictionary to
/// apply to the next frame, consuming a single-use (`refPrefix`) one.
/// Returns a shared handle so the caller can keep mutating the DCtx.
pub(crate) fn ZSTD_getDDict(
    dctx: &mut ZSTD_DCtx,
) -> Option<crate::decompress::zstd_ddict::ZSTD_DDict> {
    debug_assert!(dctx.ddictSet.is_none());
    match dctx.dictUses {
        ZSTD_dictUses_e::ZSTD_dont_use => {
            ZSTD_clearDict(dctx);
            None
        }
        ZSTD_dictUses_e::ZSTD_use_indefinitely => dctx.ddict.clone(),
        ZSTD_dictUses_e::ZSTD_use_once => {
            dctx.dictUses = ZSTD_dictUses_e::ZSTD_dont_use;
            dctx.ddict.clone()
        }
    }
}

/// Port of `ZSTD_createDCtx_internal` (`zstd_decompress.c:294`).
/// Upstream mallocs a DCtx from the customMem allocator, sets
/// `customMem`, then calls `ZSTD_initDCtx_internal`. The Rust port
/// allocates the context and its tables through the global allocator.
pub fn ZSTD_createDCtx_internal(
    customMem: crate::compress::zstd_compress::ZSTD_customMem,
) -> Option<Box<ZSTD_DCtx>> {
    let mut dctx =
        crate::compress::zstd_compress::ZSTD_customAllocBox(ZSTD_DCtx::try_new()?, customMem)?;
    ZSTD_initDCtx_internal(&mut dctx, customMem);
    Some(dctx)
}

/// Port of `ZSTD_initDCtx_internal` (`zstd_decompress.c:252`). Resets
/// a freshly-allocated DCtx to a known-good starting state — upstream
/// zeros ddict pointers + inBuff/outBuff + `streamStage = zdss_init`,
/// sets `isFrameDecompression = 1`, and finally calls
/// `ZSTD_DCtx_resetParameters` to install upstream defaults.
///
/// Our Rust port's `ZSTD_DCtx::new()` already initializes every field,
/// so this helper just calls the reset-parameters path — matching
/// upstream semantics (fresh DCtx → default params).
pub fn ZSTD_initDCtx_internal(
    dctx: &mut ZSTD_DCtx,
    customMem: crate::compress::zstd_compress::ZSTD_customMem,
) {
    dctx.customMem = customMem;
    dctx.staticSize = 0;
    dctx.streamStage = ZSTD_dStreamStage::zdss_init;
    dctx.stage = ZSTD_dStage::ZSTDds_getFrameHeaderSize;
    dctx.expected = 0; // ZSTD_decompressContinue() requires ZSTD_decompressBegin() first
    dctx.isFrameDecompression = 1;
    ZSTD_clearDict(dctx);
    ZSTD_DCtx_resetParameters(dctx);
}

/// Restores decoder parameters to their defaults without starting a new session.
pub fn ZSTD_DCtx_resetParameters(dctx: &mut ZSTD_DCtx) {
    dctx.d_windowLogMax = ZSTD_WINDOWLOG_LIMIT_DEFAULT;
    dctx.d_maxWindowSize = ZSTD_maxWindowSize_default();
    dctx.d_maxWindowSizeSet = false;
    // Include `format` — now tracked as a parameter via the
    // `ZSTD_d_format` enum variant, so a parameter-reset must
    // restore it to the default zstd1 mode.
    dctx.format = ZSTD_format_e::ZSTD_f_zstd1;
    // The dict-lifecycle tracker is scoped to parameters — a
    // parameter-reset returns it to `ZSTD_dont_use` to stay
    // consistent with `ZSTD_DCtx_reset(parameters)`.
    dctx.dictUses = ZSTD_dictUses_e::ZSTD_dont_use;
    dctx.forceIgnoreChecksum =
        crate::compress::zstd_compress::ZSTD_forceIgnoreChecksum_e::ZSTD_d_validateChecksum;
    dctx.outBufferMode = crate::compress::zstd_compress::ZSTD_bufferMode_e::ZSTD_bm_buffered;
    dctx.refMultipleDDicts =
        crate::compress::zstd_compress::ZSTD_refMultipleDDicts_e::ZSTD_rmd_refSingleDDict;
    dctx.disableHufAsm = 0;
    dctx.maxBlockSizeParam = 0;
}

/// Port of `ZSTD_dParam_withinBounds` (zstd_decompress.c:1864).
/// Returns 1 if `value` falls within the param's bounds, 0 otherwise
/// (including the bounds-error case). Used by the setParameter path
/// to validate callers' inputs without returning an error code.
pub fn ZSTD_dParam_withinBounds(dParam: ZSTD_dParameter, value: i32) -> i32 {
    let bounds = ZSTD_dParam_getBounds(dParam);
    if crate::common::error::ERR_isError(bounds.error) {
        return 0;
    }
    if value < bounds.lowerBound || value > bounds.upperBound {
        return 0;
    }
    1
}

/// Port of `ZSTD_DCtx_setMaxWindowSize`. Clamps `maxWindowSize` into
/// `[1 << min, 1 << max]` (taken from `ZSTD_d_windowLogMax`'s bounds)
/// and stores it on the DCtx for subsequent streaming decompressions
/// to enforce against frame headers.
pub fn ZSTD_DCtx_setMaxWindowSize(dctx: &mut ZSTD_DCtx, maxWindowSize: usize) -> usize {
    use crate::common::error::{ErrorCode, ERROR};
    // Upstream (zstd_decompress.c:1809) gates with
    // `streamStage != zdss_init → StageWrong`.
    if !dctx_is_in_init_stage(dctx) {
        return ERROR(ErrorCode::StageWrong);
    }
    let bounds = ZSTD_dParam_getBounds(ZSTD_dParameter::ZSTD_d_windowLogMax);
    let min = 1usize << bounds.lowerBound;
    let max = 1usize << bounds.upperBound;
    if maxWindowSize < min || maxWindowSize > max {
        return ERROR(ErrorCode::ParameterOutOfBound);
    }
    // Keep the byte cap verbatim for enforcement. The public
    // `windowLogMax` parameter slot still reports the high bit,
    // matching upstream's parameter getter behavior.
    dctx.d_maxWindowSize = maxWindowSize as u64;
    dctx.d_windowLogMax = ((maxWindowSize.leading_zeros() as i32 ^ (usize::BITS as i32 - 1))
        as u32)
        .max(bounds.lowerBound as u32);
    dctx.d_maxWindowSizeSet = true;
    0
}

/// Port of `ZSTD_DCtx_setFormat` (`zstd_decompress.c:1816`). Thin
/// wrapper around `ZSTD_DCtx_setParameter(d_format, value)` — matches
/// upstream's single-parameter shape. The decoder respects
/// `dctx.format` when parsing frame headers via
/// `ZSTD_startingInputLength(dctx.format)` and
/// `ZSTD_getFrameHeader_advanced`.
pub fn ZSTD_DCtx_setFormat(
    dctx: &mut ZSTD_DCtx,
    format: crate::decompress::zstd_decompress::ZSTD_format_e,
) -> usize {
    // Upstream (zstd_decompress.c:1816) routes through
    // `ZSTD_DCtx_setParameter(ZSTD_d_format, value)` so the bounds
    // check + enum-cast happens in one place.
    ZSTD_DCtx_setParameter(dctx, ZSTD_dParameter::ZSTD_d_format, format as i32)
}

/// Port of `ZSTD_DStream`. Upstream `typedef ZSTD_DCtx ZSTD_DStream`
/// — same struct for both APIs.
pub type ZSTD_DStream = ZSTD_DCtx;

/// Port of `ZSTD_createDStream`. Alias for `ZSTD_createDCtx`.
pub fn ZSTD_createDStream() -> Option<Box<ZSTD_DStream>> {
    let mut dctx =
        ZSTD_createDCtx_internal(crate::compress::zstd_compress::ZSTD_customMem::default())?;
    crate::decompress::zstd_decompress_block::ZSTD_buildDefaultSeqTables(&mut dctx);
    Some(dctx)
}

/// Port of `ZSTD_freeDStream`. Alias for `ZSTD_freeDCtx`.
pub fn ZSTD_freeDStream(zds: Option<Box<ZSTD_DStream>>) -> usize {
    if let Some(zds) = zds {
        return ZSTD_freeDCtx(zds);
    }
    0
}

/// Proxy for upstream's `dctx.streamStage == zdss_init` check —
/// returns true when no streaming decompression is in flight for the
/// current frame. Sibling of the compressor-side
/// `cctx_is_in_init_stage`.
#[inline]
fn dctx_is_in_init_stage(dctx: &ZSTD_DCtx) -> bool {
    dctx.streamStage == ZSTD_dStreamStage::zdss_init
}

/// Port of `ZSTD_DCtx_resetSession`: abandon any active or failed
/// streaming session. This is the implementation of
/// `ZSTD_reset_session_only`. Single-shot entry points call it first, so
/// that a DCtx left mid-stream (or in an undefined state after a
/// streaming error) can be reused, and so that it is returned to a clean
/// streaming state afterwards.
fn ZSTD_DCtx_resetSession(dctx: &mut ZSTD_DCtx) {
    // A prefix is only used once: if a frame was started, it is abandoned
    // now, so the prefix must not leak into the next frame.
    if !dctx_is_in_init_stage(dctx) && dctx.dictUses == ZSTD_dictUses_e::ZSTD_use_once {
        ZSTD_clearDict(dctx);
    }
    dctx.streamStage = ZSTD_dStreamStage::zdss_init;
    dctx.noForwardProgress = 0;
    ZSTD_DCtx_resetFrameState(dctx);
}

/// Rust-only: a static context (`ZSTD_initStaticDCtx`) lives in a heap
/// allocation that is only freed when the same workspace is initialized
/// again (see `common::static_ctx`), so after a streamed frame it gives
/// back its history buffer: a caller that frees the workspace then leaves
/// only the context itself behind. The bufferless API keeps its history
/// (a frame can continue there after the stream ends).
fn ZSTD_releaseStaticBuffers(dctx: &mut ZSTD_DCtx) {
    if dctx.staticSize == 0 {
        return;
    }
    dctx.historyBuffer = Vec::new();
    dctx.historyInit.reset();
    dctx.historyDictLen = 0;
    dctx.history_dict_cache = Vec::new();
    dctx.history_dict_cache_key = crate::decompress::zstd_decompress_block::ZSTD_dictKey::None;
    dctx.outStart = 0;
    dctx.outEnd = 0;
}

/// Rust-only part of a session reset. As upstream, the bufferless-API
/// state (stage, expected size, history, `fParams`) is left alone:
/// `ZSTD_DCtx_reset()` does not replace `ZSTD_decompressBegin()`, and an
/// interrupted frame must be restarted from its beginning. Only the
/// shared handle of the DDict the literal decoder references is released,
/// keeping its Huffman table: upstream's reset leaves `HUFptr` and
/// `litEntropy` alone, so treeless literals still decode afterwards.
fn ZSTD_DCtx_resetFrameState(dctx: &mut ZSTD_DCtx) {
    dctx.isFrameDecompression = 1;
    ZSTD_DCtx_resetFrameState_huf(dctx);
}

/// Rust-only: the literal decoder's reference to a DDict's Huffman table
/// (`hufDict`) becomes a copy in `hufTable`, releasing the handle.
fn ZSTD_DCtx_resetFrameState_huf(dctx: &mut ZSTD_DCtx) {
    if let Some(ddict) = dctx.hufDict.take() {
        match ddict.huffman_table() {
            Some(table) if table.len() == dctx.hufTable.len() => {
                dctx.hufTable.copy_from_slice(table);
            }
            _ => dctx.litEntropy = 0,
        }
    }
}

/// Port of `ZSTD_DCtx_loadDictionary`. Configures the DCtx with a
/// dict — routes through `ZSTD_decompress_insertDictionary` which
/// handles both raw-content and magic-prefixed zstd-format dicts
/// (parsing the entropy tables in the latter case).
///
/// Upstream (zstd_decompress.c:1704) gates with
/// `streamStage != zdss_init → StageWrong` — swapping a dict mid-
/// stream would decouple the back-ref substrate from bytes already
/// in the DCtx's input buffer.
pub fn ZSTD_DCtx_loadDictionary(dctx: &mut ZSTD_DCtx, dict: &[u8]) -> usize {
    ZSTD_DCtx_loadDictionary_advanced(
        dctx,
        dict,
        crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
        crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_auto,
    )
}

/// Port of `ZSTD_DCtx_refPrefix` (`zstd_decompress.c:1735`): reference
/// `prefix` (a single-usage dictionary, `ZSTD_use_once`) as raw content
/// for decompression. The DDict owns a copy of the bytes (GH #2).
///
/// The prefix is **only used once**:
/// - `ZSTD_decompressDCtx` uses it for exactly one call, including all
///   frames in concatenated input. The call consumes the prefix even if
///   the input is empty, contains only skippable frames, or produces an
///   error.
/// - `ZSTD_decompressStream` uses it until the first frame is completely
///   decoded and flushed, as indicated by a return value of 0. This
///   includes empty and skippable frames, even though they produce no
///   output.
///
/// The explicit-dictionary functions `ZSTD_decompress_usingDict` and
/// `ZSTD_decompress_usingDDict` use their dictionary argument instead and
/// do not consume the prefix configured on the DCtx.
///
/// `ZSTD_DCtx_reset(dctx, ZSTD_reset_session_only)` preserves an unused
/// prefix if streaming decompression has not started. Once streaming has
/// started, even with an incomplete header, a session-only reset abandons
/// the frame and discards the prefix. Errors returned before streaming
/// starts may leave an unused prefix installed. To unconditionally
/// discard it, use `ZSTD_reset_session_and_parameters`, or
/// `ZSTD_reset_parameters` when no frame is active (the latter fails with
/// `ZSTD_error_stage_wrong` during decompression). Referencing any prefix
/// (including an empty one) invalidates any previously set prefix or
/// dictionary, including the multiple-DDict reference table; successfully
/// loading or referencing another dictionary, or calling
/// `ZSTD_initDStream`, also discards the prefix.
pub fn ZSTD_DCtx_refPrefix(dctx: &mut ZSTD_DCtx, prefix: &[u8]) -> usize {
    ZSTD_DCtx_refPrefix_advanced(
        dctx,
        prefix,
        crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_rawContent,
    )
}

/// Port of `ZSTD_DCtx_refPrefix_advanced` (`zstd_decompress.c:1727`).
/// Same as `ZSTD_DCtx_refPrefix`, but `dictContentType` controls how the
/// prefix content is interpreted. The prefix has the same single-use
/// lifetime and reset behavior described by `ZSTD_DCtx_refPrefix`.
pub fn ZSTD_DCtx_refPrefix_advanced(
    dctx: &mut ZSTD_DCtx,
    prefix: &[u8],
    dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
) -> usize {
    let rc = ZSTD_DCtx_loadDictionary_advanced(
        dctx,
        prefix,
        crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef,
        dictContentType,
    );
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    dctx.dictUses = ZSTD_dictUses_e::ZSTD_use_once;
    0
}

/// Port of `ZSTD_DCtx_loadDictionary_advanced` (`zstd_decompress.c:1704`):
/// digest `dict` into a context-owned DDict used for every following
/// frame. Both load methods copy (GH #2). Any load (an empty one too)
/// discards the `ZSTD_d_refMultipleDDicts` set, without disabling the mode.
pub fn ZSTD_DCtx_loadDictionary_advanced(
    dctx: &mut ZSTD_DCtx,
    dict: &[u8],
    dictLoadMethod: crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e,
    dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
) -> usize {
    if !dctx_is_in_init_stage(dctx) {
        return ERROR(ErrorCode::StageWrong);
    }
    ZSTD_clearDict(dctx);
    ZSTD_clearDDictSet(dctx);
    if !dict.is_empty() {
        // A static DCtx can't allocate an internal DDict.
        if dctx.staticSize != 0 {
            return ERROR(ErrorCode::MemoryAllocation);
        }
        let mut ddictLocal = None;
        let rc = crate::decompress::zstd_ddict::ZSTD_createDDict_advanced_internal(
            &mut ddictLocal,
            dict,
            dictLoadMethod,
            dictContentType,
            dctx.customMem,
        );
        if crate::common::error::ERR_isError(rc) {
            return rc;
        }
        let Some(ddict) = ddictLocal else {
            return ERROR(ErrorCode::Generic);
        };
        dctx.ddict = Some(*ddict);
        dctx.ddictLocal = true;
        dctx.dictUses = ZSTD_dictUses_e::ZSTD_use_indefinitely;
    }
    0
}

/// Port of `ZSTD_DCtx_loadDictionary_byReference`. The bytes are copied
/// (GH #2).
#[inline]
pub fn ZSTD_DCtx_loadDictionary_byReference(dctx: &mut ZSTD_DCtx, dict: &[u8]) -> usize {
    ZSTD_DCtx_loadDictionary_advanced(
        dctx,
        dict,
        crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef,
        crate::decompress::zstd_ddict::ZSTD_dictContentType_e::ZSTD_dct_auto,
    )
}

/// Port of `ZSTD_DCtx_refDDict` (`zstd_decompress.c:1780`). References
/// `ddict` for every following frame (a shared handle, no copy) or, with
/// `ZSTD_d_refMultipleDDicts`, registers it in the set from which each
/// frame selects its DDict by dictID. Either way it discards a loaded
/// dictionary or prefix. The set is freed by `refDDict(NULL)`,
/// `ZSTD_DCtx_reset()` with `ZSTD_reset_parameters` or
/// `ZSTD_reset_session_and_parameters`, any dictionary or prefix load, and
/// by disabling `ZSTD_d_refMultipleDDicts`.
pub fn ZSTD_DCtx_refDDict(
    dctx: &mut ZSTD_DCtx,
    ddict: &crate::decompress::zstd_ddict::ZSTD_DDict,
) -> usize {
    ZSTD_DCtx_refDDict_internal(dctx, Some(ddict))
}

/// Rust: `ZSTD_DCtx_refDDict` with upstream's NULL (`None`), which clears
/// the dictionary and frees the DDict hash set.
pub(crate) fn ZSTD_DCtx_refDDict_internal(
    dctx: &mut ZSTD_DCtx,
    ddict: Option<&crate::decompress::zstd_ddict::ZSTD_DDict>,
) -> usize {
    // Upstream (zstd_decompress.c:1782) gates on `streamStage == zdss_init`.
    if !dctx_is_in_init_stage(dctx) {
        return ERROR(ErrorCode::StageWrong);
    }
    ZSTD_clearDict(dctx);
    if let Some(ddict) = ddict {
        if dctx.refMultipleDDicts
            == crate::compress::zstd_compress::ZSTD_refMultipleDDicts_e::ZSTD_rmd_refMultipleDDicts
        {
            let customMem = dctx.customMem;
            if dctx.ddictSet.is_none() {
                let Some(set) = ZSTD_createDDictHashSet(customMem) else {
                    return ERROR(ErrorCode::MemoryAllocation);
                };
                dctx.ddictSet = Some(set);
            }
            // Impossible on a static DCtx: the set can't have been allocated.
            debug_assert!(dctx.staticSize == 0);
            let set = dctx.ddictSet.as_mut().unwrap();
            let rc = ZSTD_DDictHashSet_addDDict(set, ddict, customMem);
            if crate::common::error::ERR_isError(rc) {
                return rc;
            }
        } else {
            debug_assert!(dctx.ddictSet.is_none());
            dctx.ddict = Some(ddict.clone());
            dctx.dictUses = ZSTD_dictUses_e::ZSTD_use_indefinitely;
        }
    } else {
        ZSTD_clearDDictSet(dctx);
    }
    0
}

/// Port of `ZSTD_DStreamInSize`. Suggested input-buffer size for
/// streaming decompression. Upstream returns `ZSTD_BLOCKSIZE_MAX + 3`.
pub fn ZSTD_DStreamInSize() -> usize {
    use crate::decompress::zstd_decompress_block::{ZSTD_blockHeaderSize, ZSTD_BLOCKSIZE_MAX};
    // Upstream (zstd_decompress.c:1696):
    // `ZSTD_BLOCKSIZE_MAX + ZSTD_blockHeaderSize`.
    ZSTD_BLOCKSIZE_MAX + ZSTD_blockHeaderSize
}

/// Port of `ZSTD_DStreamOutSize`. Suggested output-buffer size —
/// upstream returns `ZSTD_BLOCKSIZE_MAX`.
pub fn ZSTD_DStreamOutSize() -> usize {
    crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX
}

/// Port of `ZSTD_dParameter` — parametric decoder configuration.
/// Only the subset we honor is exposed; callers setting unsupported
/// ids get `ParameterUnsupported`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ZSTD_dParameter {
    ZSTD_d_windowLogMax = 100,
    /// Upstream `ZSTD_d_format` = `ZSTD_d_experimentalParam1` (1000).
    /// Toggles between `ZSTD_f_zstd1` and `ZSTD_f_zstd1_magicless`.
    ZSTD_d_format = 1000,
    /// Upstream `ZSTD_d_stableOutBuffer` = `ZSTD_d_experimentalParam2` (1001).
    ZSTD_d_stableOutBuffer = 1001,
    /// Upstream `ZSTD_d_forceIgnoreChecksum` = `ZSTD_d_experimentalParam3` (1002).
    ZSTD_d_forceIgnoreChecksum = 1002,
    /// Upstream `ZSTD_d_refMultipleDDicts` = `ZSTD_d_experimentalParam4` (1003).
    ZSTD_d_refMultipleDDicts = 1003,
    /// Upstream `ZSTD_d_disableHuffmanAssembly` = `ZSTD_d_experimentalParam5` (1004).
    ZSTD_d_disableHuffmanAssembly = 1004,
    /// Upstream `ZSTD_d_maxBlockSize` = `ZSTD_d_experimentalParam6` (1005).
    ZSTD_d_maxBlockSize = 1005,
}

/// Port of `ZSTD_DCtx_setParameter`. For `windowLogMax` we record
/// the bound on the DCtx for potential upper-bound checks during
/// frame-header parsing. v0.1 just stashes the value; the enforcement
/// path lands alongside the ZSTD_windowLog_max limit check.
///
/// Upstream contract (lib/decompress/zstd_decompress.c:1910): if
/// `value == 0`, substitute `ZSTD_WINDOWLOG_LIMIT_DEFAULT` (27);
/// then bounds-check via `CHECK_DBOUNDS`; store on the DCtx. Mirrors
/// that behavior so C callers passing 0 get the documented default.
pub fn ZSTD_DCtx_setParameter(dctx: &mut ZSTD_DCtx, param: ZSTD_dParameter, value: i32) -> usize {
    use crate::common::error::{ErrorCode, ERROR};
    // Upstream (zstd_decompress.c:1908) unconditionally gates
    // `DCtx_setParameter` on `streamStage == zdss_init`. Unlike the
    // compressor side, there's no "authorized subset" — every param
    // must be set before streaming begins. Swapping format or
    // windowLogMax mid-stream would decouple the frame-header probe
    // from bytes already buffered.
    if !dctx_is_in_init_stage(dctx) {
        return ERROR(ErrorCode::StageWrong);
    }
    match param {
        ZSTD_dParameter::ZSTD_d_windowLogMax => {
            let effective = if value == 0 {
                ZSTD_WINDOWLOG_LIMIT_DEFAULT as i32
            } else {
                value
            };
            let bounds = ZSTD_dParam_getBounds(ZSTD_dParameter::ZSTD_d_windowLogMax);
            if effective < bounds.lowerBound || effective > bounds.upperBound {
                return ERROR(ErrorCode::ParameterOutOfBound);
            }
            dctx.d_windowLogMax = effective as u32;
            dctx.d_maxWindowSize = 1u64 << (effective as u32);
            dctx.d_maxWindowSizeSet = true;
            0
        }
        ZSTD_dParameter::ZSTD_d_format => {
            // Upstream (zstd_decompress.c:1915): bounds-check against
            // `[ZSTD_f_zstd1, ZSTD_f_zstd1_magicless]` then stash.
            let bounds = ZSTD_dParam_getBounds(ZSTD_dParameter::ZSTD_d_format);
            if value < bounds.lowerBound || value > bounds.upperBound {
                return ERROR(ErrorCode::ParameterOutOfBound);
            }
            dctx.format = match value {
                v if v == ZSTD_format_e::ZSTD_f_zstd1_magicless as i32 => {
                    ZSTD_format_e::ZSTD_f_zstd1_magicless
                }
                _ => ZSTD_format_e::ZSTD_f_zstd1,
            };
            // `expected` is set by `ZSTD_decompressBegin`, as upstream;
            // resetting it here broke a bufferless frame in progress.
            0
        }
        ZSTD_dParameter::ZSTD_d_forceIgnoreChecksum => {
            let bounds = ZSTD_dParam_getBounds(ZSTD_dParameter::ZSTD_d_forceIgnoreChecksum);
            if value < bounds.lowerBound || value > bounds.upperBound {
                return ERROR(ErrorCode::ParameterOutOfBound);
            }
            dctx.forceIgnoreChecksum = if value
                == crate::compress::zstd_compress::ZSTD_forceIgnoreChecksum_e::ZSTD_d_ignoreChecksum
                    as i32
            {
                crate::compress::zstd_compress::ZSTD_forceIgnoreChecksum_e::ZSTD_d_ignoreChecksum
            } else {
                crate::compress::zstd_compress::ZSTD_forceIgnoreChecksum_e::ZSTD_d_validateChecksum
            };
            0
        }
        ZSTD_dParameter::ZSTD_d_stableOutBuffer => {
            if ZSTD_dParam_withinBounds(param, value) == 0 {
                return ERROR(ErrorCode::ParameterOutOfBound);
            }
            dctx.outBufferMode = if value == 0 {
                crate::compress::zstd_compress::ZSTD_bufferMode_e::ZSTD_bm_buffered
            } else {
                crate::compress::zstd_compress::ZSTD_bufferMode_e::ZSTD_bm_stable
            };
            0
        }
        ZSTD_dParameter::ZSTD_d_refMultipleDDicts => {
            if ZSTD_dParam_withinBounds(param, value) == 0 {
                return ERROR(ErrorCode::ParameterOutOfBound);
            }
            if dctx.staticSize != 0 {
                return ERROR(ErrorCode::ParameterUnsupported);
            }
            if value
                == crate::compress::zstd_compress::ZSTD_refMultipleDDicts_e::ZSTD_rmd_refSingleDDict
                    as i32
                && dctx.ddictSet.is_some()
            {
                // No dictionary from the set is inherited by single-DDict mode.
                debug_assert!(dctx.ddict.is_none() && !dctx.ddictLocal);
                debug_assert!(dctx.dictUses == ZSTD_dictUses_e::ZSTD_dont_use);
                ZSTD_clearDDictSet(dctx);
            }
            dctx.refMultipleDDicts = if value == 0 {
                crate::compress::zstd_compress::ZSTD_refMultipleDDicts_e::ZSTD_rmd_refSingleDDict
            } else {
                crate::compress::zstd_compress::ZSTD_refMultipleDDicts_e::ZSTD_rmd_refMultipleDDicts
            };
            0
        }
        ZSTD_dParameter::ZSTD_d_disableHuffmanAssembly => {
            if ZSTD_dParam_withinBounds(param, value) == 0 {
                return ERROR(ErrorCode::ParameterOutOfBound);
            }
            dctx.disableHufAsm = (value != 0) as i32;
            0
        }
        ZSTD_dParameter::ZSTD_d_maxBlockSize => {
            if value != 0 && ZSTD_dParam_withinBounds(param, value) == 0 {
                return ERROR(ErrorCode::ParameterOutOfBound);
            }
            dctx.maxBlockSizeParam = value;
            0
        }
    }
}

/// Port of `ZSTD_WINDOWLOG_LIMIT_DEFAULT` — the streaming decoder's
/// conservative default cap (128 MB). Distinct from `ZSTD_WINDOWLOG_MAX`
/// which is the absolute-max permissible via `setParameter`.
pub const ZSTD_WINDOWLOG_LIMIT_DEFAULT: u32 = 27;

/// Port of `ZSTD_DCtx_getParameter`.
pub fn ZSTD_DCtx_getParameter(dctx: &ZSTD_DCtx, param: ZSTD_dParameter, value: &mut i32) -> usize {
    *value = match param {
        ZSTD_dParameter::ZSTD_d_windowLogMax => ZSTD_highbit64(dctx.d_maxWindowSize),
        ZSTD_dParameter::ZSTD_d_format => dctx.format as i32,
        ZSTD_dParameter::ZSTD_d_forceIgnoreChecksum => dctx.forceIgnoreChecksum as i32,
        ZSTD_dParameter::ZSTD_d_stableOutBuffer => dctx.outBufferMode as i32,
        ZSTD_dParameter::ZSTD_d_refMultipleDDicts => dctx.refMultipleDDicts as i32,
        ZSTD_dParameter::ZSTD_d_disableHuffmanAssembly => dctx.disableHufAsm,
        ZSTD_dParameter::ZSTD_d_maxBlockSize => dctx.maxBlockSizeParam,
    };
    0
}

/// Port of `ZSTD_DCtx_reset`: return a DCtx to clean state. Session and
/// parameters can be reset jointly or separately. `ZSTD_reset_parameters`
/// can only be used when no frame is being decompressed; otherwise it
/// returns `ZSTD_error_stage_wrong` without resetting the parameters.
/// `ZSTD_reset_session_and_parameters` also abandons any active frame. A
/// successful parameter reset discards any referenced prefix or
/// dictionary. See `ZSTD_DCtx_refPrefix` for the effect of a session-only
/// reset on a prefix.
pub fn ZSTD_DCtx_reset(dctx: &mut ZSTD_DCtx, reset: ZSTD_DResetDirective) -> usize {
    let clear_session = matches!(
        reset,
        ZSTD_DResetDirective::ZSTD_reset_session_only
            | ZSTD_DResetDirective::ZSTD_reset_session_and_parameters,
    );
    let clear_params = matches!(
        reset,
        ZSTD_DResetDirective::ZSTD_reset_parameters
            | ZSTD_DResetDirective::ZSTD_reset_session_and_parameters,
    );
    if clear_session {
        ZSTD_DCtx_resetSession(dctx);
    }
    if reset == ZSTD_DResetDirective::ZSTD_reset_session_and_parameters {
        // Rust-only: a full reset abandons a bufferless frame in progress,
        // so the dictionary below is released rather than kept for it.
        dctx.bufferlessFrame = false;
    }
    if clear_params {
        // The combined variant cleared the session first, so the gate
        // only fires for `reset_parameters` alone.
        if !dctx_is_in_init_stage(dctx) {
            return ERROR(ErrorCode::StageWrong);
        }
        // Upstream (zstd_decompress.c:1958) routes through
        // `ZSTD_clearDict` + `ZSTD_DCtx_resetParameters` so every
        // dict- and parameter-related slot is wiped uniformly. We
        // delegate to the same pair for parity — this also clears
        // `dictID`, `ddict_rep`, and `dictUses` that a direct
        // field-by-field reset would miss.
        ZSTD_clearDict(dctx);
        ZSTD_clearDDictSet(dctx);
        ZSTD_DCtx_resetParameters(dctx);
    }
    0
}

/// Port of `ZSTD_ResetDirective` (decoder-side alias).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ZSTD_DResetDirective {
    // Upstream aliases this to the same `ZSTD_ResetDirective` enum
    // (zstd.h:589), values 1/2/3. Pin them explicitly so FFI bridges
    // passing raw integers route correctly.
    ZSTD_reset_session_only = 1,
    ZSTD_reset_parameters = 2,
    ZSTD_reset_session_and_parameters = 3,
}

/// Port of `ZSTD_sizeof_DCtx`. Walks the DCtx's owned `Vec`s.
pub fn ZSTD_sizeof_DCtx(dctx: &ZSTD_DCtx) -> usize {
    core::mem::size_of::<ZSTD_DCtx>()
        + dctx.hufTable.capacity() * core::mem::size_of::<u32>()
        + dctx.workspace.capacity() * core::mem::size_of::<u32>()
        + dctx.litExtraBuffer.capacity()
        + dctx.LLTable.capacity()
            * core::mem::size_of::<crate::decompress::zstd_decompress_block::ZSTD_seqSymbol>()
        + dctx.OFTable.capacity()
            * core::mem::size_of::<crate::decompress::zstd_decompress_block::ZSTD_seqSymbol>()
        + dctx.MLTable.capacity()
            * core::mem::size_of::<crate::decompress::zstd_decompress_block::ZSTD_seqSymbol>()
        + dctx.stream_in_buffer.capacity()
        + dctx.historyBuffer.capacity()
        + dctx.stream_dict.capacity()
        + dctx.dict_cache.capacity()
        + dctx.history_dict_cache.capacity()
        // The context owns the lookup table, but shares its DDicts.
        + dctx.ddictSet.as_ref().map_or(0, |set| {
            set.ddictPtrTable.capacity()
                * core::mem::size_of::<Option<crate::decompress::zstd_ddict::ZSTD_DDict>>()
        })
        + if dctx.ddictLocal {
            crate::decompress::zstd_ddict::ZSTD_sizeof_DDict(dctx.ddict.as_ref())
        } else {
            0
        }
}

/// Port of `ZSTD_sizeof_DStream`. Alias.
pub fn ZSTD_sizeof_DStream(zds: &ZSTD_DStream) -> usize {
    ZSTD_sizeof_DCtx(zds)
}

/// Port of `ZSTD_estimateDCtxSize`. Includes the tables and buffers that
/// upstream keeps inline and the Rust context stores in separate allocations.
pub fn ZSTD_estimateDCtxSize() -> usize {
    use crate::decompress::huf_decompress::HUF_DECOMPRESS_WORKSPACE_SIZE;
    use crate::decompress::zstd_decompress_block::{
        ENTROPY_TABLE_BYTES, WILDCOPY_OVERLENGTH, ZSTD_LITBUFFEREXTRASIZE,
    };
    core::mem::size_of::<ZSTD_DCtx>()
        + ENTROPY_TABLE_BYTES
        + HUF_DECOMPRESS_WORKSPACE_SIZE
        + ZSTD_LITBUFFEREXTRASIZE
        + WILDCOPY_OVERLENGTH
}

/// Port of `ZSTD_estimateDStreamSize` (`zstd_decompress.c:1993`).
/// Returns `DCtxSize + inBuffSize + outBuffSize` where
/// `inBuffSize = min(windowSize, BLOCKSIZE_MAX)` and `outBuffSize` is
/// the ring-buffer size needed for an unknown-content-size frame at
/// this window.
pub fn ZSTD_estimateDStreamSize(windowSize: usize) -> usize {
    use crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX;
    let blockSize = windowSize.min(ZSTD_BLOCKSIZE_MAX);
    let inBuffSize = blockSize;
    let outBuffSize = ZSTD_decodingBufferSize_min(windowSize as u64, ZSTD_CONTENTSIZE_UNKNOWN);
    if crate::common::error::ERR_isError(outBuffSize) {
        return outBuffSize;
    }
    match ZSTD_estimateDCtxSize()
        .checked_add(inBuffSize)
        .and_then(|size| size.checked_add(outBuffSize))
    {
        Some(size) if !crate::common::error::ERR_isError(size) => size,
        _ => ERROR(ErrorCode::FrameParameterWindowTooLarge),
    }
}

/// Port of `ZSTD_estimateDStreamSize_fromFrame`. Parses the frame
/// header to extract windowSize, then calls `ZSTD_estimateDStreamSize`.
pub fn ZSTD_estimateDStreamSize_fromFrame(src: &[u8]) -> usize {
    let mut zfh = ZSTD_FrameHeader::default();
    let rc = ZSTD_getFrameHeader(&mut zfh, src);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    if rc != 0 {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    let windowSizeMax = if crate::common::mem::MEM_32bits() != 0 {
        1u64 << ZSTD_WINDOWLOG_MAX_32
    } else {
        1u64 << ZSTD_WINDOWLOG_MAX_64
    };
    if zfh.windowSize > windowSizeMax {
        return ERROR(ErrorCode::FrameParameterWindowTooLarge);
    }
    ZSTD_estimateDStreamSize(zfh.windowSize as usize)
}

/// Port of `ZSTD_insertBlock` (`zstd_decompress.c:887`). Inserts
/// `block` as raw history into the DCtx — useful when a frameless
/// protocol tracks uncompressed blocks alongside compressed ones.
pub fn ZSTD_insertBlock(dctx: &mut ZSTD_DCtx, block: &[u8]) -> usize {
    if dctx.historyBuffer.try_reserve(block.len()).is_err() {
        return ERROR(ErrorCode::MemoryAllocation);
    }
    ZSTD_blockHistory_checkContinuity(dctx, block, block.len());
    // Upstream keeps a pointer to `block`; keep a copy.
    dctx.historyBuffer.extend_from_slice(block);
    // An empty insertion must not replace the current history endpoint.
    if !block.is_empty() {
        dctx.previousDstEnd = Some(block.as_ptr() as usize + block.len());
    }
    block.len()
}

/// Rust-only: puts a copy of `stream_dict` in front of the frame's output
/// in `historyBuffer` (`historyDictLen`), so that the block decoder reads
/// the dictionary and the earlier blocks as one contiguous extDict slice
/// instead of joining them for every block. Upstream reads the dictionary
/// in place, in front of its output buffer. Done at most once per frame,
/// before a compressed block that can reference both (the dictionary is
/// whole until `windowSize` bytes have been decoded); a failed allocation
/// leaves the block decoder to join them as before.
fn ZSTD_historyEmbedDict(dctx: &mut ZSTD_DCtx) {
    if dctx.historyDictLen != 0
        || dctx.stream_dict.is_empty()
        || dctx.historyBuffer.is_empty()
        || dctx.isFrameDecompression == 0
        || dctx.decodedSize >= dctx.fParams.windowSize
    {
        return;
    }
    let dictLen = dctx.stream_dict.len();
    let Some(size) = dictLen.checked_add(dctx.historyBuffer.len()) else {
        return;
    };
    // The previous frame's copy of the same dictionary saves copying it
    // again (once per frame, for any number of frames).
    let cached = dctx.history_dict_cache_key.same(&dctx.stream_dict_key)
        && dctx.history_dict_cache.len() == dictLen;
    dctx.history_dict_cache_key = crate::decompress::zstd_decompress_block::ZSTD_dictKey::None;
    let mut buffer = core::mem::take(&mut dctx.history_dict_cache);
    if !cached {
        buffer.clear();
    }
    if buffer.try_reserve(size - buffer.len()).is_err() {
        return;
    }
    if !cached {
        buffer.extend_from_slice(&dctx.stream_dict);
    }
    debug_assert!(buffer[..] == dctx.stream_dict[..]);
    buffer.extend_from_slice(&dctx.historyBuffer);
    dctx.historyBuffer = buffer;
    dctx.historyInit.reset();
    dctx.historyDictLen = dictLen;
    // The streaming output range indexes into `historyBuffer`.
    dctx.outStart += dictLen;
    dctx.outEnd += dictLen;
}

/// Rust-only: removes the dictionary copy of `ZSTD_historyEmbedDict` from
/// the front of `historyBuffer`, leaving the output history only.
fn ZSTD_historyDropDict(dctx: &mut ZSTD_DCtx) {
    let dictLen = dctx.historyDictLen;
    if dictLen != 0 {
        if dictLen == dctx.stream_dict.len() && !dctx.stream_dict_key.is_none() {
            // Keep the dictionary copy for the next `ZSTD_historyEmbedDict`
            // with the same dictionary; the output history (at most a
            // window and its slack) moves to a buffer of its own.
            let mut rest = Vec::new();
            if rest.try_reserve_exact(dctx.historyBuffer.len() - dictLen).is_ok() {
                rest.extend_from_slice(&dctx.historyBuffer[dictLen..]);
                let mut cache = core::mem::replace(&mut dctx.historyBuffer, rest);
                cache.truncate(dictLen);
                dctx.history_dict_cache = cache;
                dctx.history_dict_cache_key = dctx.stream_dict_key.clone();
                dctx.historyInit.reset();
            } else {
                dctx.historyBuffer.drain(..dictLen);
            }
        } else {
            dctx.historyBuffer.drain(..dictLen);
        }
        dctx.historyDictLen = 0;
        dctx.outStart = dctx.outStart.saturating_sub(dictLen);
        dctx.outEnd = dctx.outEnd.saturating_sub(dictLen);
    }
}

/// Rust-only: empties `historyBuffer` (the dictionary copy included).
fn ZSTD_historyClear(dctx: &mut ZSTD_DCtx) {
    // Keep the dictionary copy for the next frame's `ZSTD_historyEmbedDict`.
    if dctx.historyDictLen != 0
        && dctx.historyDictLen == dctx.stream_dict.len()
        && !dctx.stream_dict_key.is_none()
    {
        dctx.historyBuffer.truncate(dctx.historyDictLen);
        dctx.history_dict_cache = core::mem::take(&mut dctx.historyBuffer);
        dctx.historyInit.reset();
        dctx.history_dict_cache_key = dctx.stream_dict_key.clone();
    }
    dctx.historyBuffer.clear();
    dctx.historyDictLen = 0;
}

/// Rust-only: how far the history may grow past the window before
/// `ZSTD_historyCompact` drops the oldest part.
fn ZSTD_historySlack(cap: usize) -> usize {
    (crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX * ZSTD_HISTORY_COMPACT_SLACK_BLOCKS)
        .max(cap / 4)
}

/// Rust-only: reserves room for `additional` more bytes of history. The
/// capacity grows geometrically, but never past what the history can
/// hold before `ZSTD_historyCompact` (the window, its slack, a block and
/// the wildcopy margin, after any dictionary copy), so a full buffer
/// doesn't round up to twice that.
fn ZSTD_historyReserve(dctx: &mut ZSTD_DCtx, additional: usize) -> bool {
    use crate::decompress::zstd_decompress_block::{ZSTD_BLOCKSIZE_MAX, WILDCOPY_OVERLENGTH};
    let len = dctx.historyBuffer.len();
    let Some(needed) = len.checked_add(additional) else {
        return false;
    };
    let capacity = dctx.historyBuffer.capacity();
    if capacity >= needed {
        return true;
    }
    let cap = dctx.history_window_size();
    let limit = cap
        .saturating_add(ZSTD_historySlack(cap))
        .saturating_add(ZSTD_BLOCKSIZE_MAX + WILDCOPY_OVERLENGTH)
        .saturating_add(dctx.historyDictLen);
    let target = needed.max(capacity.saturating_mul(2).min(limit));
    dctx.historyBuffer.try_reserve_exact(target - len).is_ok()
}

/// Rust-only: drops the history older than the window once `historyBuffer`
/// holds more than `ZSTD_HISTORY_COMPACT_SLACK_BLOCKS` blocks, or a quarter
/// of the window, beyond it (the block decoder exposes only the window; the slack avoids shifting the
/// retained window on every block). The history then covers the window, so
/// a dictionary copy in front of it is out of reach and goes too.
fn ZSTD_historyCompact(dctx: &mut ZSTD_DCtx) {
    let cap = dctx.history_window_size();
    // The slack grows with the window: each compaction moves `cap` bytes,
    // so a slack of at least `cap / 4` bounds that to 4 bytes moved per
    // byte decoded, whatever the window (upstream's ring buffer moves
    // none; a fixed slack moved `cap / slack`, ~85x at windowLog 27), for
    // a quarter of a window more memory than upstream's buffer.
    let compact_at = cap.saturating_add(ZSTD_historySlack(cap));
    let historyLen = dctx.historyBuffer.len() - dctx.historyDictLen;
    if historyLen > compact_at {
        // Keep the dictionary copy for the next frame with the same
        // dictionary (`ZSTD_historyEmbedDict`); this frame has produced
        // more than a window of output meanwhile.
        if dctx.historyDictLen != 0
            && dctx.historyDictLen == dctx.stream_dict.len()
            && !dctx.stream_dict_key.is_none()
            && dctx.history_dict_cache.is_empty()
        {
            let mut cache = Vec::new();
            if cache.try_reserve_exact(dctx.historyDictLen).is_ok() {
                cache.extend_from_slice(&dctx.historyBuffer[..dctx.historyDictLen]);
                dctx.history_dict_cache = cache;
                dctx.history_dict_cache_key = dctx.stream_dict_key.clone();
            }
        }
        let drop = dctx.historyDictLen + (historyLen - cap);
        dctx.historyBuffer.drain(..drop);
        dctx.historyDictLen = 0;
    }
}

/// Rust-only: `ZSTD_checkContinuity` for the block-level API, which also
/// maintains `dctx.historyBuffer`. Upstream decodes the next block with
/// the caller's earlier buffers as history (the current segment, and the
/// previous segment as extDict), read by pointer. Rust keeps a copy of
/// those bytes: `historyBuffer` holds the history that precedes the next
/// block, and when a block isn't contiguous with the previous one it is
/// cut to the previous segment, as upstream's window moves. The dictionary
/// of `ZSTD_decompressBegin_usingDict` (`stream_dict`) precedes that
/// history and is cut the same way.
fn ZSTD_blockHistory_checkContinuity(dctx: &mut ZSTD_DCtx, dst: &[u8], dstSize: usize) {
    let contiguous = dstSize == 0 || dctx.previousDstEnd == Some(dst.as_ptr() as usize);
    if !contiguous {
        ZSTD_historyDropDict(dctx);
        // A `stream_dict` cut below no longer matches its source (its key
        // goes); a whole one keeps it, so the next frame's copy can be
        // reused (the first block of every frame lands here: its `dst`
        // doesn't follow the dictionary).
        if let (Some(end), Some(start)) = (dctx.previousDstEnd, dctx.prefixStart) {
            let segment = end.wrapping_sub(start);
            let len = dctx.historyBuffer.len();
            if segment < len {
                dctx.historyBuffer.drain(..len - segment);
                if !dctx.stream_dict.is_empty() {
                    dctx.stream_dict.clear();
                    dctx.stream_dict_key = crate::decompress::zstd_decompress_block::ZSTD_dictKey::None;
                }
            } else {
                let keep = segment - len;
                let dict_len = dctx.stream_dict.len();
                if keep < dict_len {
                    dctx.stream_dict.drop_front(dict_len - keep);
                    dctx.stream_dict_key = crate::decompress::zstd_decompress_block::ZSTD_dictKey::None;
                }
            }
        }
    }
    crate::decompress::zstd_decompress_block::ZSTD_checkContinuity(dctx, dst, dstSize);
}

/// Port of the public `ZSTD_decompressBlock`. Decompresses a single
/// block body WITHOUT any frame header — `src` starts at the block
/// data (literals + sequences), as emitted by `ZSTD_compressBlock`.
/// Only meaningful for callers building frameless protocols.
///
/// Rust signature: `src` is the block body bytes. Returns the number
/// of decoded bytes written into `dst`, or an error code.
pub fn ZSTD_decompressBlock(dctx: &mut ZSTD_DCtx, dst: &mut [u8], src: &[u8]) -> usize {
    use crate::decompress::zstd_decompress_block::{
        streaming_operation, ZSTD_decoder_entropy_rep,
        ZSTD_decompressBlock_internal_with_ext_history,
    };
    dctx.isFrameDecompression = 0;
    if dctx.ddict_rep == [0; 3] {
        dctx.ddict_rep = [1, 4, 8];
    }
    ZSTD_blockHistory_checkContinuity(dctx, dst, dst.len());
    // The dictionary precedes the history: keep one copy of it at the front
    // of `historyBuffer` (made once, not per block), so that the decoder
    // reads `[dictionary][history]` as one slice.
    // Without history the dictionary is read in place (below).
    if dctx.historyDictLen == 0 && !dctx.stream_dict.is_empty() && !dctx.historyBuffer.is_empty() {
        let dictLen = dctx.stream_dict.len();
        let Some(size) = dictLen.checked_add(dctx.historyBuffer.len()) else {
            return ERROR(ErrorCode::MemoryAllocation);
        };
        // The previous message's copy of the same dictionary saves copying
        // it again (see `ZSTD_historyClear`).
        let cached = dctx.history_dict_cache_key.same(&dctx.stream_dict_key)
            && dctx.history_dict_cache.len() == dictLen;
        dctx.history_dict_cache_key = crate::decompress::zstd_decompress_block::ZSTD_dictKey::None;
        let mut buffer = core::mem::take(&mut dctx.history_dict_cache);
        if !cached {
            buffer.clear();
        }
        if buffer.try_reserve(size - buffer.len()).is_err() {
            return ERROR(ErrorCode::MemoryAllocation);
        }
        if !cached {
            buffer.extend_from_slice(&dctx.stream_dict);
        }
        buffer.extend_from_slice(&dctx.historyBuffer);
        dctx.historyBuffer = buffer;
        dctx.historyInit.reset();
        dctx.historyDictLen = dictLen;
    }
    let mut entropy_rep = ZSTD_decoder_entropy_rep {
        rep: dctx.ddict_rep,
    };
    if dctx.historyBuffer.is_empty() {
        let decoded = ZSTD_decompressBlock_internal_with_ext_history(
            dctx,
            &mut entropy_rep,
            dst,
            0,
            src,
            streaming_operation::not_streaming,
            Some(&[]),
        );
        return ZSTD_decompressBlock_finish(dctx, dst, entropy_rep, decoded);
    }
    debug_assert!(dctx.historyDictLen == dctx.stream_dict.len());
    // Earlier blocks (and inserted blocks) are history, held in
    // `historyBuffer` (see `ZSTD_blockHistory_checkContinuity`). The block
    // API has no window, so all of it is passed, the dictionary included
    // (taken out of `stream_dict` for the call so it isn't counted twice).
    let history = core::mem::take(&mut dctx.historyBuffer);
    let stream_dict = core::mem::take(&mut dctx.stream_dict);
    let historyDictLen = core::mem::take(&mut dctx.historyDictLen);
    let decoded = ZSTD_decompressBlock_internal_with_ext_history(
        dctx,
        &mut entropy_rep,
        dst,
        0,
        src,
        streaming_operation::not_streaming,
        Some(&history),
    );
    dctx.historyBuffer = history;
    dctx.historyInit.reset();
    dctx.stream_dict = stream_dict;
    dctx.historyDictLen = historyDictLen;
    ZSTD_decompressBlock_finish(dctx, dst, entropy_rep, decoded)
}

/// Rust-only tail of `ZSTD_decompressBlock`: keeps the repcodes and
/// appends the decoded block to the history.
fn ZSTD_decompressBlock_finish(
    dctx: &mut ZSTD_DCtx,
    dst: &[u8],
    entropy_rep: crate::decompress::zstd_decompress_block::ZSTD_decoder_entropy_rep,
    decoded: usize,
) -> usize {
    // Upstream keeps the repcodes in the context: the sequence decoder
    // saves them before its last checks (trailing literals, block size),
    // so they stick even when the block then fails.
    dctx.ddict_rep = entropy_rep.rep;
    if !crate::common::error::ERR_isError(decoded) {
        if dctx.historyBuffer.try_reserve(decoded).is_err() {
            return ERROR(ErrorCode::MemoryAllocation);
        }
        dctx.historyBuffer.extend_from_slice(&dst[..decoded]);
        // No output means no new history.
        if decoded != 0 {
            dctx.previousDstEnd = Some(dst.as_ptr() as usize + decoded);
        }
    }
    decoded
}

/// Port of `ZSTD_decompressBlock_deprecated` (zstd_decompress_block.c:2291).
/// Upstream kept the legacy-name entry alongside the current
/// `ZSTD_decompressBlock`; both do the same work. Forwards to the
/// current entry.
pub fn ZSTD_decompressBlock_deprecated(dctx: &mut ZSTD_DCtx, dst: &mut [u8], src: &[u8]) -> usize {
    ZSTD_decompressBlock(dctx, dst, src)
}

/// Returns the decoder's current block size limit. A frame header can
/// lower this limit below the standalone block maximum of 128 KiB.
pub fn ZSTD_getBlockSize(dctx: &ZSTD_DCtx) -> usize {
    crate::decompress::zstd_decompress_block::ZSTD_blockSizeMax(dctx)
}

/// Port of `ZSTD_isFrame`. Returns 1 if `src` starts with a zstd
/// magic number (regular or skippable frame), 0 otherwise. Cheap —
/// only reads the first 4 bytes.
pub fn ZSTD_isFrame(src: &[u8]) -> u32 {
    if src.len() < ZSTD_FRAMEIDSIZE {
        return 0;
    }
    let magic = MEM_readLE32(&src[..4]);
    if magic == ZSTD_MAGICNUMBER {
        return 1;
    }
    if (magic & ZSTD_MAGIC_SKIPPABLE_MASK) == ZSTD_MAGIC_SKIPPABLE_START {
        return 1;
    }
    0
}

/// Port of `ZSTD_isSkippableFrame`. Returns 1 if `src` starts with
/// one of the 16 skippable-frame magic variants (0x184D2A5X).
pub fn ZSTD_isSkippableFrame(src: &[u8]) -> u32 {
    if src.len() < ZSTD_FRAMEIDSIZE {
        return 0;
    }
    let magic = MEM_readLE32(&src[..4]);
    if (magic & ZSTD_MAGIC_SKIPPABLE_MASK) == ZSTD_MAGIC_SKIPPABLE_START {
        return 1;
    }
    0
}

/// Port of `ZSTD_decodeFrameHeader` (`zstd_decompress.c:698`).
/// `headerSize` must be the exact size returned by
/// `ZSTD_frameHeaderSize_internal`. Populates `dctx.fParams`, checks
/// dictionary compatibility, initializes checksum state, and accounts
/// for consumed compressed header bytes. The dictionary's decoding state
/// must already be installed.
pub fn ZSTD_decodeFrameHeader(dctx: &mut ZSTD_DCtx, src: &[u8], headerSize: usize) -> usize {
    use crate::common::xxhash::XXH64_reset;

    if src.len() < headerSize {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    let result = ZSTD_getFrameHeader_advanced(&mut dctx.fParams, &src[..headerSize], dctx.format);
    if crate::common::error::ERR_isError(result) {
        return result;
    }
    if result != 0 {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    if dctx.fParams.dictID != 0 && dctx.dictID != dctx.fParams.dictID {
        return ERROR(ErrorCode::DictionaryWrong);
    }
    dctx.isFrameDecompression = 1;
    dctx.blockSizeMax = dctx.fParams.blockSizeMax as usize;
    dctx.validateChecksum = if dctx.fParams.checksumFlag != 0
        && dctx.forceIgnoreChecksum
            == crate::compress::zstd_compress::ZSTD_forceIgnoreChecksum_e::ZSTD_d_validateChecksum
    {
        1
    } else {
        0
    };
    if dctx.validateChecksum != 0 {
        XXH64_reset(&mut dctx.xxhState, 0);
    }
    0
}

/// Port of `ZSTD_readSkippableFrame`. Copies a skippable frame's
/// payload into `dst` and optionally reports the low-nibble "magic
/// variant" the frame was tagged with.
///
/// Returns the number of payload bytes written, or a zstd error
/// code (dst too small, bad magic, etc).
pub fn ZSTD_readSkippableFrame(
    dst: &mut [u8],
    magicVariant: Option<&mut u32>,
    src: &[u8],
) -> usize {
    use crate::common::error::{ErrorCode, ERROR};
    if src.len() < ZSTD_SKIPPABLEHEADERSIZE {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    let magicNumber = MEM_readLE32(&src[..4]);
    let skippableFrameSize = readSkippableFrameSize(src);
    if ZSTD_isSkippableFrame(src) == 0 {
        return ERROR(ErrorCode::FrameParameterUnsupported);
    }
    if skippableFrameSize < ZSTD_SKIPPABLEHEADERSIZE || skippableFrameSize > src.len() {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    let skippableContentSize = skippableFrameSize - ZSTD_SKIPPABLEHEADERSIZE;
    if skippableContentSize > dst.len() {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    if skippableContentSize > 0 {
        dst[..skippableContentSize].copy_from_slice(
            &src[ZSTD_SKIPPABLEHEADERSIZE..ZSTD_SKIPPABLEHEADERSIZE + skippableContentSize],
        );
    }
    if let Some(v) = magicVariant {
        *v = magicNumber - ZSTD_MAGIC_SKIPPABLE_START;
    }
    skippableContentSize
}

/// Port of `ZSTD_getDictID_fromFrame`. Returns the dictID the frame
/// was compressed with, or 0 if the frame doesn't declare one or the
/// header can't be parsed.
pub fn ZSTD_getDictID_fromFrame(src: &[u8]) -> u32 {
    let mut zfh = ZSTD_FrameHeader::default();
    let rc = ZSTD_getFrameHeader(&mut zfh, src);
    if crate::common::error::ERR_isError(rc) || rc != 0 {
        return 0;
    }
    /* for skippable frames, dictID holds the magic variant : no dictionary is required */
    if zfh.frameType == ZSTD_FrameType_e::ZSTD_skippableFrame {
        return 0;
    }
    zfh.dictID
}

/// Port of `ZSTD_decompress_usingDDict`. Decompresses `src` using a
/// pre-digested decompression dictionary: every frame starts from
/// `ZSTD_decompressBegin_usingDDict(dctx, ddict)`. The context's own
/// dictionary is neither used nor changed. The streaming session of
/// `dctx` is reset first, as with
/// `ZSTD_DCtx_reset(dctx, ZSTD_reset_session_only)`.
pub fn ZSTD_decompress_usingDDict(
    dctx: &mut ZSTD_DCtx,
    dst: &mut [u8],
    src: &[u8],
    ddict: &crate::decompress::zstd_ddict::ZSTD_DDict,
) -> usize {
    ZSTD_DCtx_resetSession(dctx);
    let mut rep = crate::decompress::zstd_decompress_block::ZSTD_decoder_entropy_rep::default();
    let mut xxh = crate::common::xxhash::XXH64_state_t::default();
    ZSTD_decompressMultiFrame_internal(dctx, &mut rep, &mut xxh, dst, src, &[], Some(ddict), false)
}

/// Port of `ZSTD_decompress_insertDictionary` (`zstd_decompress.c:1539`).
/// Configures the DCtx with a dict. Three paths:
///   - `dictSize < 8` → raw content dict, no magic.
///   - No magic prefix → raw content dict (`ZSTD_dct_auto` behavior).
///   - `ZSTD_MAGIC_DICTIONARY` prefix → parse dictID (skip 4-byte magic),
///     run `ZSTD_loadDEntropy` to populate HUF + FSE tables + rep[],
///     stash remaining bytes as the dict content.
///
/// Our port keeps the content on `stream_dict` (the concatenate-with-
/// src path `ZSTD_decompress_usingDict` uses). `litEntropy` and
/// `fseEntropy` flags are set to 1 when entropy tables were loaded,
/// so downstream `ZSTD_buildSeqTable` can honor set_repeat.
pub fn ZSTD_decompress_insertDictionary(dctx: &mut ZSTD_DCtx, dict: &[u8]) -> usize {
    use crate::common::error::{ERR_isError, ErrorCode, ERROR};
    use crate::common::mem::MEM_readLE32;

    // Raw content path: too small or no magic → just stash bytes.
    if dict.len() < 8 {
        dctx.dictID = 0;
        return ZSTD_refDictContent(dctx, dict);
    }
    let magic = MEM_readLE32(&dict[..4]);
    if magic != ZSTD_MAGICNUMBER_DICTIONARY {
        dctx.dictID = 0;
        return ZSTD_refDictContent(dctx, dict);
    }

    // Magic-prefixed zstd dict: parse dictID, entropy, rep, content.
    dctx.dictID = MEM_readLE32(&dict[4..8]);
    // Upstream writes each rep into the context as it passes its check,
    // so a later invalid rep leaves the earlier ones in place.
    let mut rep = dctx.ddict_rep;
    let eSize = ZSTD_loadDEntropy(dctx, &mut rep, dict);
    dctx.ddict_rep = rep;
    if ERR_isError(eSize) {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    dctx.hufDict = None;
    dctx.litEntropy = 1;
    dctx.fseEntropy = 1;
    // Content starts after the entropy-tables region.
    ZSTD_refDictContent(dctx, &dict[eSize..])
}

/// Port of `ZSTD_refDictContent` (`zstd_decompress.c:1435`).
///
/// C keeps raw pointers into caller-owned dictionary bytes. The Rust
/// port records pointer-equivalent addresses for continuity tests and
/// also copies the bytes into `stream_dict`, which is the owned backing
/// used by the safe dictionary decompression paths.
pub fn ZSTD_refDictContent(dctx: &mut ZSTD_DCtx, dict: &[u8]) -> usize {
    use crate::decompress::zstd_decompress_block::{ZSTD_dictKey, ZSTD_setStreamDict};
    let key = match core::mem::take(&mut dctx.pending_dict_key) {
        0 => ZSTD_dictKey::None,
        k => ZSTD_dictKey::Call(k),
    };
    let rc = ZSTD_setStreamDict(dctx, dict, key);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let dict_start = dict.as_ptr() as usize;
    let dict_end = dict_start + dict.len();
    let previous_dst_end = dctx.previousDstEnd.unwrap_or(0);
    let prefix_start = dctx.prefixStart.unwrap_or(previous_dst_end);

    dctx.dictEnd = dctx.previousDstEnd;
    dctx.virtualStart = Some(dict_start.wrapping_sub(previous_dst_end.wrapping_sub(prefix_start)));
    dctx.prefixStart = Some(dict_start);
    dctx.previousDstEnd = Some(dict_end);
    0
}

/// Upstream `ZSTD_MAGIC_DICTIONARY` (`zstd.h:143`). 0xEC30A437 —
/// marks a zstd-format dictionary (vs raw-content).
pub const ZSTD_MAGICNUMBER_DICTIONARY: u32 = 0xEC30A437;

/// Port of `ZSTD_loadDEntropy` (`zstd_decompress.c:1451`). Parses the
/// entropy-tables section of a zstd-format dictionary into the DCtx's
/// HUF + FSE tables.
///
/// Layout (post-magic+dictID): HUF DTable → FSE OF table → FSE ML
/// table → FSE LL table → 3 × u32 rep values. Returns total bytes
/// consumed (up to and including the rep values), or a
/// `DictionaryCorrupted` error.
///
/// Caller provides `repOut` for the 3 repcodes; the dict content
/// follows the consumed region.
pub fn ZSTD_loadDEntropy(dctx: &mut ZSTD_DCtx, repOut: &mut [u32; 3], dict: &[u8]) -> usize {
    use crate::common::error::{ERR_isError, ErrorCode, ERROR};
    use crate::common::mem::MEM_readLE32;
    use crate::decompress::huf_decompress::{HUF_flags_allowLongCodes, HUF_readDTableX2};
    use crate::decompress::zstd_decompress_block::{
        LLFSELog, LL_base, LL_bits, MLFSELog, ML_base, ML_bits, MaxLL, MaxML, MaxOff, OF_base,
        OF_bits, OffFSELog, ZSTD_buildFSETable,
    };

    if dict.len() <= 8 {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    let mut pos = 8usize; // skip magic + dictID

    // --- HUF DTable ---
    let hSize = HUF_readDTableX2(
        &mut dctx.hufTable,
        &dict[pos..],
        &mut dctx.workspace,
        HUF_flags_allowLongCodes,
    );
    if ERR_isError(hSize) {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    pos += hSize;

    // --- FSE OF table ---
    let mut ofcNCount = [0i16; (MaxOff + 1) as usize];
    let mut ofcMaxValue: u32 = MaxOff;
    let mut ofcLog: u32 = 0;
    let ofcSize = crate::common::entropy_common::FSE_readNCount(
        &mut ofcNCount,
        &mut ofcMaxValue,
        &mut ofcLog,
        &dict[pos..],
    );
    if ERR_isError(ofcSize) || ofcMaxValue > MaxOff || ofcLog > OffFSELog {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    ZSTD_buildFSETable(
        &mut dctx.OFTable,
        &ofcNCount,
        ofcMaxValue,
        &OF_base,
        &OF_bits,
        ofcLog,
    );
    pos += ofcSize;

    // --- FSE ML table ---
    let mut mlNCount = [0i16; (MaxML + 1) as usize];
    let mut mlMaxValue: u32 = MaxML;
    let mut mlLog: u32 = 0;
    let mlSize = crate::common::entropy_common::FSE_readNCount(
        &mut mlNCount,
        &mut mlMaxValue,
        &mut mlLog,
        &dict[pos..],
    );
    if ERR_isError(mlSize) || mlMaxValue > MaxML || mlLog > MLFSELog {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    ZSTD_buildFSETable(
        &mut dctx.MLTable,
        &mlNCount,
        mlMaxValue,
        &ML_base,
        &ML_bits,
        mlLog,
    );
    pos += mlSize;

    // --- FSE LL table ---
    let mut llNCount = [0i16; (MaxLL + 1) as usize];
    let mut llMaxValue: u32 = MaxLL;
    let mut llLog: u32 = 0;
    let llSize = crate::common::entropy_common::FSE_readNCount(
        &mut llNCount,
        &mut llMaxValue,
        &mut llLog,
        &dict[pos..],
    );
    if ERR_isError(llSize) || llMaxValue > MaxLL || llLog > LLFSELog {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    ZSTD_buildFSETable(
        &mut dctx.LLTable,
        &llNCount,
        llMaxValue,
        &LL_base,
        &LL_bits,
        llLog,
    );
    pos += llSize;
    dctx.ll_default_active = false;
    dctx.of_default_active = false;
    dctx.ml_default_active = false;

    // --- 3 × 4-byte rep values ---
    if dict.len() - pos < 12 {
        return ERROR(ErrorCode::DictionaryCorrupted);
    }
    let dictContentSize = dict.len() - pos - 12;
    for slot in repOut.iter_mut() {
        let r = MEM_readLE32(&dict[pos..pos + 4]);
        if r == 0 || (r as usize) > dictContentSize {
            return ERROR(ErrorCode::DictionaryCorrupted);
        }
        *slot = r;
        pos += 4;
    }

    pos
}

/// `ZSTD_decompressMultiFrame` (`zstd_decompress.c:1070`) with upstream's
/// argument list: walks `src` through successive frames + skippable
/// frames, concatenating their decompressed output into `dst`. Either
/// `dict` or `ddict` may be supplied (not both); `useDDictSet` selects
/// each frame's DDict from the `ZSTD_d_refMultipleDDicts` set. The body is
/// `ZSTD_decompressMultiFrame_internal`.
pub fn ZSTD_decompressMultiFrame(
    dctx: &mut ZSTD_DCtx,
    dst: &mut [u8],
    src: &[u8],
    dict: &[u8],
    ddict: Option<&crate::decompress::zstd_ddict::ZSTD_DDict>,
    useDDictSet: i32,
) -> usize {
    let mut rep = crate::decompress::zstd_decompress_block::ZSTD_decoder_entropy_rep::default();
    let mut xxh = crate::common::xxhash::XXH64_state_t::default();
    ZSTD_decompressMultiFrame_internal(
        dctx, &mut rep, &mut xxh, dst, src, dict, ddict, useDDictSet != 0,
    )
}

/// Port of `ZSTD_getFrameContentSize`. Returns the declared
/// decompressed size of the frame at `src`, `ZSTD_CONTENTSIZE_UNKNOWN`
/// if the FCS field is absent, or `ZSTD_CONTENTSIZE_ERROR` on a
/// malformed / truncated header.
pub fn ZSTD_getFrameContentSize(src: &[u8]) -> u64 {
    let mut zfh = ZSTD_FrameHeader::default();
    let rc = ZSTD_getFrameHeader(&mut zfh, src);
    if rc != 0 {
        return ZSTD_CONTENTSIZE_ERROR;
    }
    if zfh.frameType == ZSTD_FrameType_e::ZSTD_skippableFrame {
        return 0;
    }
    zfh.frameContentSize
}

/// Port of `readSkippableFrameSize`. Returns the total skippable-frame
/// byte length (header + payload).
fn readSkippableFrameSize(src: &[u8]) -> usize {
    if src.len() < ZSTD_SKIPPABLEHEADERSIZE {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    let sizeU32 = MEM_readLE32(&src[ZSTD_FRAMEIDSIZE..ZSTD_FRAMEIDSIZE + 4]);
    /* Frame_Size can be up to 0xFFFFFFFF. Only reject it when the total
     * frame size can't be represented in a size_t (32-bit builds). */
    let total = ZSTD_SKIPPABLEHEADERSIZE.wrapping_add(sizeU32 as usize);
    if total < ZSTD_SKIPPABLEHEADERSIZE {
        return ERROR(ErrorCode::FrameParameterUnsupported);
    }
    if total > src.len() {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    total
}

/// Mirror of `ZSTD_frameSizeInfo`: bookkeeping for walking frames.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZSTD_frameSizeInfo {
    pub nbBlocks: usize,
    pub compressedSize: usize,
    pub decompressedBound: u64,
}

/// Rust-only internal helper: builds an error-marker `ZSTD_frameSizeInfo`
/// carrying the upstream error code in `compressedSize` and
/// `ZSTD_CONTENTSIZE_ERROR` in `decompressedBound`.
fn frameSizeInfo_error(err_code: usize) -> ZSTD_frameSizeInfo {
    ZSTD_frameSizeInfo {
        nbBlocks: 0,
        compressedSize: err_code,
        decompressedBound: ZSTD_CONTENTSIZE_ERROR,
    }
}

/// Port of `ZSTD_findFrameSizeInfo`. Walks a single frame — handles
/// both skippable and regular frames.
pub fn ZSTD_findFrameSizeInfo(src: &[u8], format: ZSTD_format_e) -> ZSTD_frameSizeInfo {
    use crate::decompress::zstd_decompress_block::{
        blockProperties_t, blockType_e, ZSTD_blockHeaderSize, ZSTD_getcBlockSize,
    };
    let srcSize = src.len();

    if format == ZSTD_format_e::ZSTD_f_zstd1
        && srcSize >= ZSTD_SKIPPABLEHEADERSIZE
        && (MEM_readLE32(&src[..4]) & ZSTD_MAGIC_SKIPPABLE_MASK) == ZSTD_MAGIC_SKIPPABLE_START
    {
        return ZSTD_frameSizeInfo {
            nbBlocks: 0,
            compressedSize: readSkippableFrameSize(src),
            decompressedBound: 0,
        };
    }

    // Regular zstd frame.
    let mut zfh = ZSTD_FrameHeader::default();
    let rc = ZSTD_getFrameHeader_advanced(&mut zfh, src, format);
    if crate::common::error::ERR_isError(rc) {
        return frameSizeInfo_error(rc);
    }
    if rc > 0 {
        return frameSizeInfo_error(ERROR(ErrorCode::SrcSizeWrong));
    }

    let mut ip = zfh.headerSize as usize;
    let mut remaining = srcSize - ip;
    let mut nbBlocks: usize = 0;

    loop {
        let mut bp = blockProperties_t {
            blockType: blockType_e::bt_raw,
            lastBlock: 0,
            origSize: 0,
        };
        let cBlockSize = ZSTD_getcBlockSize(&src[ip..], &mut bp);
        if crate::common::error::ERR_isError(cBlockSize) {
            return frameSizeInfo_error(cBlockSize);
        }
        if ZSTD_blockHeaderSize + cBlockSize > remaining {
            return frameSizeInfo_error(ERROR(ErrorCode::SrcSizeWrong));
        }
        ip += ZSTD_blockHeaderSize + cBlockSize;
        remaining -= ZSTD_blockHeaderSize + cBlockSize;
        nbBlocks += 1;
        if bp.lastBlock != 0 {
            break;
        }
    }

    if zfh.checksumFlag != 0 {
        if remaining < 4 {
            return frameSizeInfo_error(ERROR(ErrorCode::SrcSizeWrong));
        }
        ip += 4;
    }

    let compressedSize = ip;
    let decompressedBound = if zfh.frameContentSize != ZSTD_CONTENTSIZE_UNKNOWN {
        zfh.frameContentSize
    } else {
        nbBlocks as u64 * zfh.blockSizeMax as u64
    };
    ZSTD_frameSizeInfo {
        nbBlocks,
        compressedSize,
        decompressedBound,
    }
}

/// Port of `ZSTD_findFrameCompressedSize_advanced`
/// (`zstd_decompress.c:801`). Format-aware variant of
/// `ZSTD_findFrameCompressedSize`.
pub fn ZSTD_findFrameCompressedSize_advanced(src: &[u8], format: ZSTD_format_e) -> usize {
    ZSTD_findFrameSizeInfo(src, format).compressedSize
}

/// Port of `ZSTD_findFrameCompressedSize`. Returns the total byte
/// length of the first frame in `src`, or an error code. Uses the
/// default zstd1 format — delegates to `_advanced`.
#[inline]
pub fn ZSTD_findFrameCompressedSize(src: &[u8]) -> usize {
    ZSTD_findFrameCompressedSize_advanced(src, ZSTD_format_e::ZSTD_f_zstd1)
}

/// Port of `ZSTD_findDecompressedSize`. Walks potentially multiple
/// frames (regular and skippable) and sums their declared FCS.
pub fn ZSTD_findDecompressedSize(src: &[u8]) -> u64 {
    let mut src = src;
    let mut total: u64 = 0;
    while src.len() >= ZSTD_startingInputLength(ZSTD_format_e::ZSTD_f_zstd1) {
        let magic = MEM_readLE32(&src[..4]);
        if (magic & ZSTD_MAGIC_SKIPPABLE_MASK) == ZSTD_MAGIC_SKIPPABLE_START {
            let sz = readSkippableFrameSize(src);
            if crate::common::error::ERR_isError(sz) {
                return ZSTD_CONTENTSIZE_ERROR;
            }
            src = &src[sz..];
            continue;
        }
        let fcs = ZSTD_getFrameContentSize(src);
        if fcs >= ZSTD_CONTENTSIZE_ERROR {
            return fcs;
        }
        if total.checked_add(fcs).is_none() {
            return ZSTD_CONTENTSIZE_ERROR;
        }
        total += fcs;
        let sz = ZSTD_findFrameCompressedSize(src);
        if crate::common::error::ERR_isError(sz) {
            return ZSTD_CONTENTSIZE_ERROR;
        }
        src = &src[sz..];
    }
    if !src.is_empty() {
        return ZSTD_CONTENTSIZE_ERROR;
    }
    total
}

/// Port of `ZSTD_initDStream`. Resets the DCtx's per-frame streaming
/// state (input/output buffers + drain cursor) and clears any
/// configured dictionary reference.
pub fn ZSTD_initDStream(zds: &mut ZSTD_DCtx) -> usize {
    let rc = ZSTD_DCtx_reset(zds, ZSTD_DResetDirective::ZSTD_reset_session_only);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_DCtx_refDDict_internal(zds, None);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    // Upstream (zstd_decompress.c:1755) returns
    // `ZSTD_startingInputLength(dctx->format)`. Same contract as
    // `ZSTD_resetDStream` — callers use the hint to size the first
    // decompressStream read. Reading `dctx.format` (vs hardcoding
    // `ZSTD_f_zstd1`) makes magicless-mode callers get the shorter
    // 2-byte hint instead of the zstd1 5-byte hint.
    ZSTD_startingInputLength(zds.format)
}

/// Port of `ZSTD_initDStream_usingDict`. Initializes streaming
/// decompression with a raw-content dictionary — every frame decoded
/// in this session will be passed the dict as history.
pub fn ZSTD_initDStream_usingDict(zds: &mut ZSTD_DCtx, dict: &[u8]) -> usize {
    // Upstream (`zstd_decompress.c`): `reset(session_only)` +
    // `loadDictionary`.
    let rc = ZSTD_DCtx_reset(zds, ZSTD_DResetDirective::ZSTD_reset_session_only);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_DCtx_loadDictionary(zds, dict);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    ZSTD_startingInputLength(zds.format)
}

/// Port of `ZSTD_DECOMPRESSION_MARGIN` macro (`zstd.h:1574`). Static
/// upper bound on the margin needed to safely decompress
/// `originalSize` bytes from a frame whose max block size is
/// `blockSize`. Useful when you know originalSize ahead of time and
/// want a compile-time margin (matching upstream's preprocessor
/// macro semantics).
///
/// Rust divergence: upstream's macro divides by zero for a zero
/// `blockSize` and wraps on overflow; this returns an error code
/// (`ParameterOutOfBound` / `SrcSizeWrong`) instead of panicking.
#[inline]
pub const fn ZSTD_DECOMPRESSION_MARGIN(originalSize: usize, blockSize: usize) -> usize {
    use crate::compress::zstd_compress::ZSTD_FRAMEHEADERSIZE_MAX;

    let block_count = if originalSize == 0 {
        0
    } else if blockSize == 0 {
        return ERROR(ErrorCode::ParameterOutOfBound);
    } else {
        originalSize.div_ceil(blockSize)
    };
    let Some(block_headers) = block_count.checked_mul(3) else {
        return ERROR(ErrorCode::SrcSizeWrong);
    };
    let Some(overhead) = block_headers.checked_add(ZSTD_FRAMEHEADERSIZE_MAX + 4) else {
        return ERROR(ErrorCode::SrcSizeWrong);
    };
    match overhead.checked_add(blockSize) {
        Some(margin) if margin <= ERROR(ErrorCode::MaxCode) => margin,
        _ => ERROR(ErrorCode::SrcSizeWrong),
    }
}

/// Port of `ZSTD_decompressionMargin`. Returns an upper bound on the
/// number of bytes of `dst` padding needed to safely decompress `src`
/// in-place — the caller offsets its output cursor by this much so
/// wildcopy overreads can't clobber unread compressed data.
///
/// The margin sums: frame header bytes + 4-byte checksum when
/// present + 3 bytes per block + the max block size observed across
/// all frames. Skippable frames count their full size.
pub fn ZSTD_decompressionMargin(src: &[u8]) -> usize {
    use crate::common::error::{ERR_isError, ErrorCode, ERROR};
    let mut margin: usize = 0;
    let mut maxBlockSize: u32 = 0;
    let mut cursor = src;

    while !cursor.is_empty() {
        let info = ZSTD_findFrameSizeInfo(cursor, ZSTD_format_e::ZSTD_f_zstd1);
        let mut zfh = ZSTD_FrameHeader::default();
        let rc = ZSTD_getFrameHeader(&mut zfh, cursor);
        if ERR_isError(rc) {
            return rc;
        }
        if ERR_isError(info.compressedSize) || info.decompressedBound == ZSTD_CONTENTSIZE_ERROR {
            return ERROR(ErrorCode::CorruptionDetected);
        }

        if zfh.frameType == ZSTD_FrameType_e::ZSTD_frame {
            margin += zfh.headerSize as usize;
            margin += if zfh.checksumFlag != 0 { 4 } else { 0 };
            margin += 3 * info.nbBlocks;
            if zfh.blockSizeMax > maxBlockSize {
                maxBlockSize = zfh.blockSizeMax;
            }
        } else {
            // Skippable: the whole frame counts.
            margin += info.compressedSize;
        }

        cursor = &cursor[info.compressedSize..];
    }

    margin + maxBlockSize as usize
}

/// Port of `ZSTD_decompressBound`. Walks every frame in `src`,
/// summing the per-frame `decompressedBound`. Returns
/// `ZSTD_CONTENTSIZE_ERROR` on any parse error, or when the bound exceeds
/// the largest returnable value, `ZSTD_CONTENTSIZE_ERROR - 1`.
pub fn ZSTD_decompressBound(src: &[u8]) -> u64 {
    use crate::common::error::ERR_isError;
    let mut bound: u64 = 0;
    let mut cursor = src;
    while !cursor.is_empty() {
        let info = ZSTD_findFrameSizeInfo(cursor, ZSTD_format_e::ZSTD_f_zstd1);
        if ERR_isError(info.compressedSize) || info.decompressedBound == ZSTD_CONTENTSIZE_ERROR {
            return ZSTD_CONTENTSIZE_ERROR;
        }
        // Invariant: bound < ZSTD_CONTENTSIZE_ERROR, so this subtraction
        // cannot underflow. Keep the sum below both reserved values, which
        // also prevents unsigned overflow.
        if info.decompressedBound >= ZSTD_CONTENTSIZE_ERROR - bound {
            return ZSTD_CONTENTSIZE_ERROR;
        }
        debug_assert!(cursor.len() >= info.compressedSize);
        cursor = &cursor[info.compressedSize..];
        bound += info.decompressedBound;
    }
    bound
}

/// Port of `ZSTD_getDecompressedSize`. Deprecated: reads the frame
/// content size, returning 0 for "unknown / empty / error" — the
/// modern path is `ZSTD_getFrameContentSize` which distinguishes
/// those cases via sentinels.
pub fn ZSTD_getDecompressedSize(src: &[u8]) -> u64 {
    let ret = ZSTD_getFrameContentSize(src);
    if ret >= ZSTD_CONTENTSIZE_ERROR {
        0
    } else {
        ret
    }
}

/// Port of `ZSTD_decodingBufferSize_internal` (`zstd_decompress.c:1970`).
/// Caller supplies `blockSizeMax` — the decoder's max expected block
/// size; `ZSTD_decodingBufferSize_min` defaults it to
/// `ZSTD_BLOCKSIZE_MAX`. Returns the ring-buffer size needed: window
/// plus twice the block size (one for output, one for split-lit
/// trailing bytes) plus two wildcopy-overlength slack regions.
pub fn ZSTD_decodingBufferSize_internal(
    windowSize: u64,
    frameContentSize: u64,
    blockSizeMax: usize,
) -> usize {
    use crate::common::error::{ErrorCode, ERROR};
    use crate::common::zstd_internal::WILDCOPY_OVERLENGTH;
    use crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX;
    let blockSize = windowSize
        .min(ZSTD_BLOCKSIZE_MAX as u64)
        .min(blockSizeMax as u64) as usize;
    // Rust: overflow is "window too large" (upstream's u64 sum wraps to a
    // small, wrong size).
    let Some(neededRBSize) =
        windowSize.checked_add((blockSize as u64) * 2 + (WILDCOPY_OVERLENGTH as u64) * 2)
    else {
        return ERROR(ErrorCode::FrameParameterWindowTooLarge);
    };
    let neededSize = frameContentSize.min(neededRBSize);
    let minRBSize = neededSize as usize;
    if minRBSize as u64 != neededSize || crate::common::error::ERR_isError(minRBSize) {
        return ERROR(ErrorCode::FrameParameterWindowTooLarge);
    }
    minRBSize
}

/// Port of `ZSTD_decodingBufferSize_min`. Worst-case ring-buffer size
/// needed to decompress a frame with the given window and content
/// sizes — accounts for two-block wildcopy slack. Delegates to
/// `ZSTD_decodingBufferSize_internal` with `blockSizeMax =
/// ZSTD_BLOCKSIZE_MAX`.
pub fn ZSTD_decodingBufferSize_min(windowSize: u64, frameContentSize: u64) -> usize {
    use crate::decompress::zstd_decompress_block::ZSTD_BLOCKSIZE_MAX;
    ZSTD_decodingBufferSize_internal(windowSize, frameContentSize, ZSTD_BLOCKSIZE_MAX)
}

/// Port of `ZSTD_createDCtx_advanced`.
pub fn ZSTD_createDCtx_advanced(
    customMem: crate::compress::zstd_compress::ZSTD_customMem,
) -> Option<Box<ZSTD_DCtx>> {
    if !crate::compress::zstd_compress::ZSTD_customMem_validate(customMem) {
        return None;
    }
    ZSTD_createDCtx_internal(customMem)
}

/// Port of `ZSTD_createDStream_advanced`.
pub fn ZSTD_createDStream_advanced(
    customMem: crate::compress::zstd_compress::ZSTD_customMem,
) -> Option<Box<ZSTD_DStream>> {
    ZSTD_createDCtx_advanced(customMem)
}

/// Port of `ZSTD_initStaticDCtx`. The workspace sets the decoder's buffer budget.
pub fn ZSTD_initStaticDCtx(workspace: &mut [u8]) -> Option<&mut ZSTD_DCtx> {
    use core::mem::align_of;

    if (workspace.as_mut_ptr() as usize) & (align_of::<ZSTD_DCtx>().max(8) - 1) != 0 {
        return None;
    }
    if workspace.len() < ZSTD_estimateDCtxSize() {
        return None;
    }

    // Soundness divergence: the context is not constructed inside the
    // caller's bytes, where a typed write would leave padding bytes
    // uninitialized for safe code to read once the borrow ends. It is
    // dropped when the same workspace is initialized again.
    let mut dctx =
        ZSTD_createDCtx_internal(crate::compress::zstd_compress::ZSTD_customMem::default())?;
    dctx.staticSize = workspace.len();
    Some(crate::common::static_ctx::ZSTD_staticObject(workspace, dctx))
}

/// Port of `ZSTD_initStaticDStream`. Alias for `ZSTD_initStaticDCtx`.
pub fn ZSTD_initStaticDStream(workspace: &mut [u8]) -> Option<&mut ZSTD_DStream> {
    ZSTD_initStaticDCtx(workspace)
}

/// Checks the workspace size and alignment. Both load methods copy the
/// dictionary bytes, so the input can be dropped as soon as this returns.
/// The result borrows the workspace for its lifetime. It is a heap
/// allocation, dropped when the same workspace is initialized again.
pub fn ZSTD_initStaticDDict<'a>(
    workspace: &'a mut [u8],
    dict: &[u8],
    dictLoadMethod: crate::decompress::zstd_ddict::ZSTD_dictLoadMethod_e,
    dictContentType: crate::decompress::zstd_ddict::ZSTD_dictContentType_e,
) -> Option<&'a mut crate::decompress::zstd_ddict::ZSTD_DDict> {
    use crate::decompress::zstd_ddict::{ZSTD_createDDict_advanced, ZSTD_estimateDDictSize, ZSTD_DDict};
    use core::mem::align_of;

    if (workspace.as_mut_ptr() as usize) & (align_of::<ZSTD_DDict>().max(8) - 1) != 0 {
        return None;
    }
    let neededSpace = ZSTD_estimateDDictSize(dict.len(), dictLoadMethod);
    if crate::common::error::ERR_isError(neededSpace) || workspace.len() < neededSpace {
        return None;
    }

    // Soundness divergence, as in `ZSTD_initStaticDCtx`.
    let ddict = ZSTD_createDDict_advanced(dict, dictLoadMethod, dictContentType)?;
    Some(crate::common::static_ctx::ZSTD_staticObject(workspace, ddict))
}

/// Port of `ZSTD_nextInputType_e`. Tells `ZSTD_decompressContinue`
/// callers what kind of chunk the decompressor expects next.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZSTD_nextInputType_e {
    #[default]
    ZSTDnit_frameHeader = 0,
    ZSTDnit_blockHeader = 1,
    ZSTDnit_block = 2,
    ZSTDnit_lastBlock = 3,
    ZSTDnit_checksum = 4,
    ZSTDnit_skippableFrame = 5,
}

/// Port of `ZSTD_nextInputType`. Reports what kind of chunk the
/// block-level legacy decoder expects next from `decompressContinue`.
#[inline]
pub fn ZSTD_nextInputType(dctx: &ZSTD_DCtx) -> ZSTD_nextInputType_e {
    match dctx.stage {
        ZSTD_dStage::ZSTDds_getFrameHeaderSize | ZSTD_dStage::ZSTDds_decodeFrameHeader => {
            ZSTD_nextInputType_e::ZSTDnit_frameHeader
        }
        ZSTD_dStage::ZSTDds_decodeBlockHeader => ZSTD_nextInputType_e::ZSTDnit_blockHeader,
        ZSTD_dStage::ZSTDds_decompressBlock => ZSTD_nextInputType_e::ZSTDnit_block,
        ZSTD_dStage::ZSTDds_decompressLastBlock => ZSTD_nextInputType_e::ZSTDnit_lastBlock,
        ZSTD_dStage::ZSTDds_checkChecksum => ZSTD_nextInputType_e::ZSTDnit_checksum,
        ZSTD_dStage::ZSTDds_decodeSkippableHeader | ZSTD_dStage::ZSTDds_skipFrame => {
            ZSTD_nextInputType_e::ZSTDnit_skippableFrame
        }
        ZSTD_dStage::ZSTDds_frameComplete => ZSTD_nextInputType_e::ZSTDnit_frameHeader,
    }
}

/// Port of `ZSTD_nextSrcSizeToDecompressWithInputSize`. During raw
/// block streaming, upstream may consume a partial block bounded by
/// currently available input; all other stages require the exact
/// expected size.
#[inline]
pub fn ZSTD_nextSrcSizeToDecompressWithInputSize(dctx: &ZSTD_DCtx, inputSize: usize) -> usize {
    let in_block = matches!(
        dctx.stage,
        ZSTD_dStage::ZSTDds_decompressBlock | ZSTD_dStage::ZSTDds_decompressLastBlock
    );
    if !in_block || dctx.bType != crate::decompress::zstd_decompress_block::blockType_e::bt_raw {
        return dctx.expected;
    }
    if dctx.expected == 0 {
        return 0;
    }
    inputSize.clamp(1, dctx.expected)
}

/// Rust-only: a block stage with nothing left to read. A block that
/// decodes moves on to the next stage, so this state only follows a
/// failed block; upstream then reads past `src` (`*src` for RLE) or wraps
/// `expected`, and Rust's `clamp(1, 0)` would panic. Callers reject it.
#[inline]
fn ZSTD_blockStageAfterError(dctx: &ZSTD_DCtx) -> bool {
    matches!(
        dctx.stage,
        ZSTD_dStage::ZSTDds_decompressBlock | ZSTD_dStage::ZSTDds_decompressLastBlock
    ) && dctx.expected == 0
}

/// Port of `ZSTD_isSkipFrame`.
#[inline]
pub fn ZSTD_isSkipFrame(dctx: &ZSTD_DCtx) -> i32 {
    (dctx.stage == ZSTD_dStage::ZSTDds_skipFrame) as i32
}

/// Port of `ZSTD_decompressBegin` (`zstd_decompress.c:1560`): the state
/// every frame starts from — no dictionary, default repeat offsets, no
/// entropy tables, awaiting a frame header. Rust: also drops the history
/// kept for the bufferless/streaming APIs.
#[inline]
pub fn ZSTD_decompressBegin(dctx: &mut ZSTD_DCtx) -> usize {
    use crate::common::xxhash::XXH64_reset;
    // Upstream (zstd_decompress.c:1560) resets per-frame state:
    // clear entropy flags, zero dictID, set stage to "awaiting
    // frame header", rebuild default FSE DTables so set_basic
    // branches in block-0 find valid defaults.
    dctx.hufTable[0] = crate::decompress::zstd_decompress_block::ZSTD_HUFFDTABLE_CAPACITY_LOG
        * 0x01_00_00_01;
    dctx.hufDict = None;
    dctx.litEntropy = 0;
    dctx.fseEntropy = 0;
    dctx.dictID = 0;
    dctx.isFrameDecompression = 1;
    dctx.previousDstEnd = None;
    dctx.prefixStart = None;
    dctx.virtualStart = None;
    dctx.dictEnd = None;
    // No dictionary content in front of the frame (upstream: the
    // `prefixStart` / `virtualStart` / `dictEnd` pointers above). The
    // previous frame's dictionary is set aside for a frame that uses the
    // same one (`ZSTD_setStreamDict`).
    ZSTD_historyClear(dctx);
    let key = core::mem::take(&mut dctx.stream_dict_key);
    match &mut dctx.stream_dict {
        crate::decompress::zstd_decompress_block::ZSTD_dictBytes::Owned(bytes)
            if !key.is_none() =>
        {
            dctx.dict_cache = core::mem::take(bytes);
            dctx.dict_cache_key = key;
        }
        _ => dctx.stream_dict.clear(),
    }
    // `repStartValue = {1, 4, 8}`.
    dctx.ddict_rep = [1, 4, 8];
    // Point the sequence decoder at the static default FSE DTables (what
    // `ZSTD_buildDefaultSeqTables` leaves active), without rebuilding the
    // context's own tables for every frame: with `fseEntropy == 0` they
    // are not read until a block header rebuilds them.
    dctx.ll_default_active = true;
    dctx.of_default_active = true;
    dctx.ml_default_active = true;
    dctx.expected = ZSTD_startingInputLength(dctx.format);
    dctx.stage = ZSTD_dStage::ZSTDds_getFrameHeaderSize;
    dctx.bufferlessFrame = true;
    dctx.processedCSize = 0;
    dctx.decodedSize = 0;
    dctx.headerSize = 0;
    dctx.rleSize = 0;
    dctx.bType = crate::decompress::zstd_decompress_block::blockType_e::bt_reserved;
    dctx.validateChecksum = 0;
    ZSTD_historyClear(dctx);
    XXH64_reset(&mut dctx.xxhState, 0);
    0
}

/// Port of `ZSTD_decompressBegin_usingDict` (`zstd_decompress.c:1588`).
/// Calls `ZSTD_decompressBegin` first, then dispatches through
/// `ZSTD_decompress_insertDictionary` which handles magic-prefix vs
/// raw-content dicts.
pub fn ZSTD_decompressBegin_usingDict(dctx: &mut ZSTD_DCtx, dict: &[u8]) -> usize {
    use crate::common::error::ERR_isError;
    let rc = ZSTD_decompressBegin(dctx);
    if ERR_isError(rc) {
        return rc;
    }
    if dict.is_empty() {
        return 0;
    }
    ZSTD_decompress_insertDictionary(dctx, dict)
}

/// Port of `ZSTD_decompressBegin_usingDDict` (`zstd_decompress.c:1601`).
/// Starts a frame from `ZSTD_decompressBegin` state plus the DDict's
/// prebuilt parameters and content.
pub fn ZSTD_decompressBegin_usingDDict(
    dctx: &mut ZSTD_DCtx,
    ddict: &crate::decompress::zstd_ddict::ZSTD_DDict,
) -> usize {
    use crate::common::error::ERR_isError;
    let dict = crate::decompress::zstd_ddict::ZSTD_DDict_dictContent(ddict);
    // An empty DDict has NULL content (`None`, see `ZSTD_copyDDictParameters`).
    let dictEnd = if dict.is_empty() {
        None
    } else {
        Some(dict.as_ptr() as usize + dict.len())
    };
    dctx.ddictIsCold = (dctx.dictEnd != dictEnd) as i32;
    let rc = ZSTD_decompressBegin(dctx);
    if ERR_isError(rc) {
        return rc;
    }
    crate::decompress::zstd_ddict::ZSTD_copyDDictParameters(dctx, ddict)
}

/// Rust-only: `ZSTD_decompressBegin_usingDDict` with upstream's nullable
/// `ddict` (NULL is equivalent to no dictionary).
fn ZSTD_decompressBegin_usingOptDDict(
    dctx: &mut ZSTD_DCtx,
    ddict: Option<&crate::decompress::zstd_ddict::ZSTD_DDict>,
) -> usize {
    match ddict {
        Some(dd) => ZSTD_decompressBegin_usingDDict(dctx, dd),
        None => ZSTD_decompressBegin(dctx),
    }
}

/// Port of `ZSTD_decompressContinue`. Legacy block-level decode —
/// callers must feed exactly the chunk kind and size reported by
/// `ZSTD_nextInputType()` / `ZSTD_nextSrcSizeToDecompress()`. The frame
/// must first be initialized with `ZSTD_decompressBegin()` or one of its
/// dictionary-taking variants; `ZSTD_DCtx_reset()` does not replace this.
pub fn ZSTD_decompressContinue(dctx: &mut ZSTD_DCtx, dst: &mut [u8], src: &[u8]) -> usize {
    use crate::common::error::{ErrorCode, ERROR};
    use crate::common::mem::MEM_readLE32;
    use crate::common::xxhash::{XXH64_digest, XXH64_update};
    use crate::decompress::zstd_decompress_block::{
        blockProperties_t, blockType_e, streaming_operation, ZSTD_blockHeaderSize,
        ZSTD_decoder_entropy_rep, ZSTD_decompressBlock_internal,
        ZSTD_getcBlockSize,
    };

    // The previous frame is finished, or the context was never initialized.
    if dctx.stage == ZSTD_dStage::ZSTDds_getFrameHeaderSize && dctx.expected == 0 {
        return ERROR(ErrorCode::StageWrong);
    }
    if ZSTD_blockStageAfterError(dctx) {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    let expected_src_size = if matches!(
        dctx.stage,
        ZSTD_dStage::ZSTDds_decompressBlock | ZSTD_dStage::ZSTDds_decompressLastBlock
    ) && dctx.bType == blockType_e::bt_raw
    {
        src.len().clamp(1, dctx.expected)
    } else {
        dctx.expected
    };
    if src.len() != expected_src_size {
        return ERROR(ErrorCode::SrcSizeWrong);
    }

    // Upstream's history is the caller's earlier output, read by pointer:
    // a `dst` that does not continue the previous one leaves only the
    // previous segment (and drops the dictionary). Rust's copy of that
    // history is cut the same way.
    ZSTD_blockHistory_checkContinuity(dctx, dst, dst.len());

    dctx.processedCSize = dctx.processedCSize.wrapping_add(src.len() as u64);

    match dctx.stage {
        ZSTD_dStage::ZSTDds_getFrameHeaderSize => {
            if dctx.format == ZSTD_format_e::ZSTD_f_zstd1
                && src.len() >= ZSTD_FRAMEIDSIZE
                && (MEM_readLE32(src) & ZSTD_MAGIC_SKIPPABLE_MASK) == ZSTD_MAGIC_SKIPPABLE_START
            {
                dctx.headerBuffer[..src.len()].copy_from_slice(src);
                dctx.expected = ZSTD_SKIPPABLEHEADERSIZE - src.len();
                dctx.stage = ZSTD_dStage::ZSTDds_decodeSkippableHeader;
                return 0;
            }
            let headerSize = ZSTD_frameHeaderSize_internal(src, dctx.format);
            if crate::common::error::ERR_isError(headerSize) {
                return headerSize;
            }
            dctx.headerSize = headerSize;
            dctx.headerBuffer[..src.len()].copy_from_slice(src);
            // Rust: `src` longer than the header means `expected` did not
            // match the format (e.g. `ZSTD_d_format` switched to magicless
            // after `ZSTD_decompressBegin`); upstream's size_t wraps.
            if src.len() > headerSize {
                return ERROR(ErrorCode::SrcSizeWrong);
            }
            dctx.expected = headerSize - src.len();
            dctx.stage = ZSTD_dStage::ZSTDds_decodeFrameHeader;
            0
        }
        ZSTD_dStage::ZSTDds_decodeFrameHeader => {
            let offset = dctx.headerSize - src.len();
            dctx.headerBuffer[offset..offset + src.len()].copy_from_slice(src);
            let header = dctx.headerBuffer;
            let headerSize = dctx.headerSize;
            let rc = ZSTD_decodeFrameHeader(dctx, &header[..headerSize], headerSize);
            if crate::common::error::ERR_isError(rc) {
                return rc;
            }
            // Upstream's bufferless API does not enforce
            // `ZSTD_d_windowLogMax` (only `ZSTD_decompressStream` does).
            if dctx.fParams.frameType != ZSTD_FrameType_e::ZSTD_frame {
                return ERROR(ErrorCode::PrefixUnknown);
            }
            dctx.expected = ZSTD_blockHeaderSize;
            dctx.stage = ZSTD_dStage::ZSTDds_decodeBlockHeader;
            0
        }
        ZSTD_dStage::ZSTDds_decodeBlockHeader => {
            let mut bp = blockProperties_t {
                blockType: blockType_e::bt_raw,
                lastBlock: 0,
                origSize: 0,
            };
            let cBlockSize = ZSTD_getcBlockSize(src, &mut bp);
            if crate::common::error::ERR_isError(cBlockSize) {
                return cBlockSize;
            }
            if cBlockSize > dctx.fParams.blockSizeMax as usize {
                return ERROR(ErrorCode::CorruptionDetected);
            }
            dctx.expected = cBlockSize;
            dctx.bType = bp.blockType;
            dctx.rleSize = bp.origSize as usize;
            if cBlockSize != 0 {
                dctx.stage = if bp.lastBlock != 0 {
                    ZSTD_dStage::ZSTDds_decompressLastBlock
                } else {
                    ZSTD_dStage::ZSTDds_decompressBlock
                };
                return 0;
            }
            // Only raw blocks can have an empty payload.
            if bp.blockType != blockType_e::bt_raw {
                return ERROR(ErrorCode::CorruptionDetected);
            }
            // empty block
            if bp.lastBlock != 0 {
                // An empty last block ends the frame here, so the content
                // size check that normally runs in ZSTDds_decompressLastBlock
                // must be performed at this point as well.
                if dctx.fParams.frameContentSize != ZSTD_CONTENTSIZE_UNKNOWN
                    && dctx.decodedSize != dctx.fParams.frameContentSize
                {
                    return ERROR(ErrorCode::CorruptionDetected);
                }
                if dctx.fParams.checksumFlag != 0 {
                    dctx.expected = 4;
                    dctx.stage = ZSTD_dStage::ZSTDds_checkChecksum;
                } else {
                    ZSTD_DCtx_trace_end(dctx, dctx.decodedSize, dctx.processedCSize, 1);
                    dctx.expected = 0; // end of frame
                    dctx.stage = ZSTD_dStage::ZSTDds_getFrameHeaderSize;
                }
            } else {
                dctx.expected = ZSTD_blockHeaderSize;
            }
            0
        }
        ZSTD_dStage::ZSTDds_decompressLastBlock | ZSTD_dStage::ZSTDds_decompressBlock => {
            let mut entropy_rep = ZSTD_decoder_entropy_rep {
                rep: dctx.ddict_rep,
            };
            let rSize = match dctx.bType {
                blockType_e::bt_compressed => {
                    ZSTD_historyEmbedDict(dctx);
                    let r = ZSTD_decompressBlock_internal(
                        dctx,
                        &mut entropy_rep,
                        dst,
                        0,
                        src,
                        streaming_operation::is_streaming,
                    );
                    dctx.expected = 0;
                    r
                }
                blockType_e::bt_raw => {
                    let r = ZSTD_copyRawBlock(dst, src);
                    if crate::common::error::ERR_isError(r) {
                        return r;
                    }
                    dctx.expected -= r;
                    r
                }
                blockType_e::bt_rle => {
                    let r = ZSTD_setRleBlock(dst, src[0], dctx.rleSize);
                    dctx.expected = 0;
                    r
                }
                blockType_e::bt_reserved => return ERROR(ErrorCode::CorruptionDetected),
            };
            // Upstream keeps the repcodes in the context: the sequence
            // decoder saves them before its last checks, so they stick
            // even when the block then fails.
            dctx.ddict_rep = entropy_rep.rep;
            if crate::common::error::ERR_isError(rSize) {
                return rSize;
            }
            if rSize > dctx.fParams.blockSizeMax as usize {
                return ERROR(ErrorCode::CorruptionDetected);
            }
            if dctx.historyBuffer.try_reserve(rSize).is_err() {
                dctx.expected = 0;
                return ERROR(ErrorCode::MemoryAllocation);
            }
            // No output means no new history.
            if rSize != 0 {
                dctx.previousDstEnd = Some(dst.as_ptr() as usize + rSize);
            }
            dctx.decodedSize = dctx.decodedSize.wrapping_add(rSize as u64);
            if dctx.validateChecksum != 0 && rSize > 0 {
                XXH64_update(&mut dctx.xxhState, &dst[..rSize]);
            }
            // Append this block's output to the rolling history buffer
            // so subsequent blocks' back-references can resolve into it
            // via the ext-dict path. The block decoder exposes only the
            // frame-window suffix; keep a few blocks of slack to avoid
            // shifting the retained window on every block.
            if rSize > 0 {
                dctx.historyBuffer.extend_from_slice(&dst[..rSize]);
                ZSTD_historyCompact(dctx);
            }
            if dctx.expected > 0 {
                return rSize;
            }
            if dctx.stage == ZSTD_dStage::ZSTDds_decompressLastBlock {
                if dctx.fParams.frameContentSize != ZSTD_CONTENTSIZE_UNKNOWN
                    && dctx.decodedSize != dctx.fParams.frameContentSize
                {
                    return ERROR(ErrorCode::CorruptionDetected);
                }
                if dctx.fParams.checksumFlag != 0 {
                    dctx.expected = 4;
                    dctx.stage = ZSTD_dStage::ZSTDds_checkChecksum;
                } else {
                    dctx.expected = 0;
                    dctx.stage = ZSTD_dStage::ZSTDds_getFrameHeaderSize;
                }
                // Clear the rolling history at frame boundaries — the
                // next frame starts with a fresh window.
                ZSTD_historyClear(dctx);
            } else {
                dctx.expected = ZSTD_blockHeaderSize;
                dctx.stage = ZSTD_dStage::ZSTDds_decodeBlockHeader;
            }
            rSize
        }
        ZSTD_dStage::ZSTDds_checkChecksum => {
            if dctx.validateChecksum != 0 {
                let h32 = XXH64_digest(&dctx.xxhState) as u32;
                let check32 = MEM_readLE32(src);
                if check32 != h32 {
                    return ERROR(ErrorCode::ChecksumWrong);
                }
            }
            dctx.expected = 0;
            dctx.stage = ZSTD_dStage::ZSTDds_getFrameHeaderSize;
            0
        }
        ZSTD_dStage::ZSTDds_decodeSkippableHeader => {
            let offset = ZSTD_SKIPPABLEHEADERSIZE - src.len();
            dctx.headerBuffer[offset..offset + src.len()].copy_from_slice(src);
            dctx.expected = MEM_readLE32(&dctx.headerBuffer[ZSTD_FRAMEIDSIZE..]) as usize;
            dctx.stage = ZSTD_dStage::ZSTDds_skipFrame;
            0
        }
        ZSTD_dStage::ZSTDds_skipFrame => {
            dctx.expected = 0;
            dctx.stage = ZSTD_dStage::ZSTDds_getFrameHeaderSize;
            0
        }
        ZSTD_dStage::ZSTDds_frameComplete => 0,
    }
}

/// Streaming-only variant of `ZSTD_decompressContinue` that decodes
/// block payloads directly into `dctx.historyBuffer` and returns the
/// produced slice. Metadata chunks still delegate to the public API.
///
/// This mirrors upstream's round-buffer usage more closely than the
/// generic safe API path: the regenerated block becomes the rolling
/// history window immediately, so the caller can write it out without
/// copying it into a second history buffer.
pub fn ZSTD_decompressContinue_into_history<'a>(
    dctx: &'a mut ZSTD_DCtx,
    src: &[u8],
) -> Result<&'a [u8], usize> {
    ZSTD_decompressContinue_into_history_limited(dctx, src, usize::MAX)
}

/// Rust-only: `ZSTD_decompressContinue_into_history` with the block
/// decoded into at most `dstCapacity` bytes, as upstream's
/// `ZSTD_decompressContinue(dctx, dst, dstCapacity, ...)` does.
fn ZSTD_decompressContinue_into_history_limited<'a>(
    dctx: &'a mut ZSTD_DCtx,
    src: &[u8],
    dstCapacity: usize,
) -> Result<&'a [u8], usize> {
    use crate::common::error::{ErrorCode, ERROR};
    use crate::common::xxhash::XXH64_update;
    use crate::decompress::zstd_decompress_block::{
        blockType_e, streaming_operation, ZSTD_blockHeaderSize, ZSTD_decoder_entropy_rep,
        ZSTD_decompressBlock_internal_with_ext_history, WILDCOPY_OVERLENGTH,
    };

    if !matches!(
        dctx.stage,
        ZSTD_dStage::ZSTDds_decompressBlock | ZSTD_dStage::ZSTDds_decompressLastBlock
    ) {
        let mut empty = [];
        let rc = ZSTD_decompressContinue(dctx, &mut empty, src);
        if crate::common::error::ERR_isError(rc) {
            return Err(rc);
        }
        return Ok(&[]);
    }

    if ZSTD_blockStageAfterError(dctx) {
        return Err(ERROR(ErrorCode::SrcSizeWrong));
    }
    let expected_src_size = if dctx.bType == blockType_e::bt_raw {
        src.len().clamp(1, dctx.expected)
    } else {
        dctx.expected
    };
    if src.len() != expected_src_size {
        return Err(ERROR(ErrorCode::SrcSizeWrong));
    }

    dctx.processedCSize = dctx.processedCSize.wrapping_add(src.len() as u64);

    ZSTD_historyCompact(dctx);

    let max_out = match dctx.bType {
        blockType_e::bt_compressed => dctx.fParams.blockSizeMax as usize,
        blockType_e::bt_raw => src.len(),
        blockType_e::bt_rle => dctx.rleSize,
        blockType_e::bt_reserved => return Err(ERROR(ErrorCode::CorruptionDetected)),
    };
    let old_len = dctx.historyBuffer.len();
    let dst_capacity = max_out.saturating_add(WILDCOPY_OVERLENGTH).min(dstCapacity);
    // Initialize the spare region the block decoder writes into (a slice
    // must cover initialized bytes), then restore the length: the bytes
    // stay initialized in the allocation, and ext-history lookups keep
    // seeing only bytes from previous blocks.
    if !ZSTD_historyReserve(dctx, dst_capacity) {
        return Err(ERROR(ErrorCode::MemoryAllocation));
    }
    // Zeroes only bytes no earlier block initialized: a block that
    // decodes to little must not cost a `blockSizeMax` memset.
    dctx.historyInit.ensure(&mut dctx.historyBuffer, old_len + dst_capacity);

    // The `dst_capacity` bytes after `old_len` are allocated and
    // initialized (above). The Vec length remains `old_len` while a block
    // is written there; the overlength slack mirrors upstream's wildcopy
    // contract; only the reported `rSize` is committed to the Vec below.
    let mut entropy_rep = ZSTD_decoder_entropy_rep {
        rep: dctx.ddict_rep,
    };
    let rSize = match dctx.bType {
        blockType_e::bt_compressed => {
            // As upstream decodes into its output buffer after the frame's
            // earlier output: that output (up to the window) is the prefix
            // in front of the block, and the dictionary is read in place as
            // the extDict, so the two are never joined into one copy.
            let window = dctx.history_window_size();
            let prefix_start = dctx.historyDictLen.max(old_len.saturating_sub(window));
            let mut history = core::mem::take(&mut dctx.historyBuffer);
            // A dictionary copy that `ZSTD_decompressContinue` put in front
            // of the history goes out with it (the block decoder sees no
            // history of its own; the dictionary is read in place).
            let historyDictLen = core::mem::take(&mut dctx.historyDictLen);
            // SAFETY: the bytes up to `old_len + dst_capacity` are allocated
            // and initialized (`historyInit.ensure` above); the Vec is out of
            // `dctx` and unused while the slice lives. The block decoder only
            // writes after `op_start`; the length is set below.
            let frame_out = unsafe {
                std::slice::from_raw_parts_mut(
                    history.as_mut_ptr().add(prefix_start),
                    old_len - prefix_start + dst_capacity,
                )
            };
            let r = ZSTD_decompressBlock_internal_with_ext_history(
                dctx,
                &mut entropy_rep,
                frame_out,
                old_len - prefix_start,
                src,
                streaming_operation::is_streaming,
                Some(&[]),
            );
            core::mem::swap(&mut dctx.historyBuffer, &mut history);
            dctx.historyDictLen = historyDictLen;
            dctx.expected = 0;
            r
        }
        blockType_e::bt_raw => {
            let dst = &mut dctx.historyBuffer.spare_capacity_mut()[..dst_capacity];
            // SAFETY: initialized above (`historyInit.ensure`).
            let dst = unsafe { &mut *(dst as *mut [core::mem::MaybeUninit<u8>] as *mut [u8]) };
            let r = ZSTD_copyRawBlock(dst, src);
            if crate::common::error::ERR_isError(r) {
                return Err(r);
            }
            dctx.expected -= r;
            r
        }
        blockType_e::bt_rle => {
            let dst = &mut dctx.historyBuffer.spare_capacity_mut()[..dst_capacity];
            // SAFETY: initialized above (`historyInit.ensure`).
            let dst = unsafe { &mut *(dst as *mut [core::mem::MaybeUninit<u8>] as *mut [u8]) };
            let r = ZSTD_setRleBlock(dst, src[0], dctx.rleSize);
            dctx.expected = 0;
            r
        }
        blockType_e::bt_reserved => return Err(ERROR(ErrorCode::CorruptionDetected)),
    };
    // Upstream keeps the repcodes in the context (see ZSTD_decompressContinue).
    dctx.ddict_rep = entropy_rep.rep;
    if crate::common::error::ERR_isError(rSize) {
        return Err(rSize);
    }
    if rSize > dctx.fParams.blockSizeMax as usize || rSize > max_out || rSize > dst_capacity {
        return Err(ERROR(ErrorCode::CorruptionDetected));
    }

    // SAFETY: `rSize <= dst_capacity`, and the whole spare region was
    // initialized above.
    unsafe {
        dctx.historyBuffer.set_len(old_len + rSize);
    }
    // No output means no new history (as `ZSTD_decompressContinue`).
    if rSize != 0 {
        dctx.previousDstEnd = Some(dctx.historyBuffer.as_ptr() as usize + old_len + rSize);
    }
    dctx.decodedSize = dctx.decodedSize.wrapping_add(rSize as u64);
    if dctx.validateChecksum != 0 && rSize > 0 {
        XXH64_update(
            &mut dctx.xxhState,
            &dctx.historyBuffer[old_len..old_len + rSize],
        );
    }

    if dctx.expected > 0 {
        return Ok(&dctx.historyBuffer[old_len..old_len + rSize]);
    }
    if dctx.stage == ZSTD_dStage::ZSTDds_decompressLastBlock {
        if dctx.fParams.frameContentSize != ZSTD_CONTENTSIZE_UNKNOWN
            && dctx.decodedSize != dctx.fParams.frameContentSize
        {
            return Err(ERROR(ErrorCode::CorruptionDetected));
        }
        if dctx.fParams.checksumFlag != 0 {
            dctx.expected = 4;
            dctx.stage = ZSTD_dStage::ZSTDds_checkChecksum;
        } else {
            dctx.expected = 0;
            dctx.stage = ZSTD_dStage::ZSTDds_getFrameHeaderSize;
        }
    } else {
        dctx.expected = ZSTD_blockHeaderSize;
        dctx.stage = ZSTD_dStage::ZSTDds_decodeBlockHeader;
    }

    Ok(&dctx.historyBuffer[old_len..old_len + rSize])
}

/// Streaming-only variant of `ZSTD_decompressContinue` that decodes a
/// block into `dst[op_start..]` while borrowing a previous wrapped
/// output segment as external history. The virtual history seen by the
/// sequence decoder is `[ext_history][dst[..op_start]]`; an empty
/// `ext_history` reads the dictionary (`stream_dict`) in place. Used for
/// `ZSTD_d_stableOutBuffer`. Metadata chunks go to `ZSTD_decompressContinue`.
pub fn ZSTD_decompressContinue_into_prefix(
    dctx: &mut ZSTD_DCtx,
    src: &[u8],
    dst: &mut [u8],
    op_start: usize,
    ext_history: &[u8],
) -> Result<usize, usize> {
    use crate::common::error::{ErrorCode, ERROR};
    use crate::common::xxhash::XXH64_update;
    use crate::decompress::zstd_decompress_block::{
        blockType_e, streaming_operation, ZSTD_blockHeaderSize, ZSTD_decoder_entropy_rep,
        ZSTD_decompressBlock_internal_with_ext_history,
    };

    if !matches!(
        dctx.stage,
        ZSTD_dStage::ZSTDds_decompressBlock | ZSTD_dStage::ZSTDds_decompressLastBlock
    ) {
        // Metadata chunks (block headers, checksum) produce no output.
        let mut empty = [];
        let rc = ZSTD_decompressContinue(dctx, &mut empty, src);
        if crate::common::error::ERR_isError(rc) {
            return Err(rc);
        }
        return Ok(0);
    }

    if ZSTD_blockStageAfterError(dctx) {
        return Err(ERROR(ErrorCode::SrcSizeWrong));
    }
    let expected_src_size = if dctx.bType == blockType_e::bt_raw {
        src.len().clamp(1, dctx.expected)
    } else {
        dctx.expected
    };
    if src.len() != expected_src_size {
        return Err(ERROR(ErrorCode::SrcSizeWrong));
    }

    dctx.processedCSize = dctx.processedCSize.wrapping_add(src.len() as u64);

    let max_out = match dctx.bType {
        blockType_e::bt_compressed => dctx.fParams.blockSizeMax as usize,
        blockType_e::bt_raw => src.len(),
        blockType_e::bt_rle => dctx.rleSize,
        blockType_e::bt_reserved => return Err(ERROR(ErrorCode::CorruptionDetected)),
    };
    if op_start > dst.len() {
        return Err(ERROR(ErrorCode::DstSizeTooSmall));
    }

    let mut entropy_rep = ZSTD_decoder_entropy_rep {
        rep: dctx.ddict_rep,
    };
    let rSize = match dctx.bType {
        blockType_e::bt_compressed => {
            let r = ZSTD_decompressBlock_internal_with_ext_history(
                dctx,
                &mut entropy_rep,
                dst,
                op_start,
                src,
                streaming_operation::is_streaming,
                Some(ext_history),
            );
            dctx.expected = 0;
            r
        }
        blockType_e::bt_raw => {
            let r = ZSTD_copyRawBlock(&mut dst[op_start..], src);
            if crate::common::error::ERR_isError(r) {
                return Err(r);
            }
            dctx.expected -= r;
            r
        }
        blockType_e::bt_rle => {
            let r = ZSTD_setRleBlock(&mut dst[op_start..], src[0], dctx.rleSize);
            dctx.expected = 0;
            r
        }
        blockType_e::bt_reserved => return Err(ERROR(ErrorCode::CorruptionDetected)),
    };
    // Upstream keeps the repcodes in the context (see ZSTD_decompressContinue).
    dctx.ddict_rep = entropy_rep.rep;
    if crate::common::error::ERR_isError(rSize) {
        return Err(rSize);
    }
    if rSize > dctx.fParams.blockSizeMax as usize || rSize > max_out {
        return Err(ERROR(ErrorCode::CorruptionDetected));
    }

    // No output means no new history (as `ZSTD_decompressContinue`).
    if rSize != 0 {
        dctx.previousDstEnd = Some(dst.as_ptr() as usize + op_start + rSize);
    }
    dctx.decodedSize = dctx.decodedSize.wrapping_add(rSize as u64);
    if dctx.validateChecksum != 0 && rSize > 0 {
        XXH64_update(&mut dctx.xxhState, &dst[op_start..op_start + rSize]);
    }

    if dctx.expected > 0 {
        return Ok(rSize);
    }
    if dctx.stage == ZSTD_dStage::ZSTDds_decompressLastBlock {
        if dctx.fParams.frameContentSize != ZSTD_CONTENTSIZE_UNKNOWN
            && dctx.decodedSize != dctx.fParams.frameContentSize
        {
            return Err(ERROR(ErrorCode::CorruptionDetected));
        }
        if dctx.fParams.checksumFlag != 0 {
            dctx.expected = 4;
            dctx.stage = ZSTD_dStage::ZSTDds_checkChecksum;
        } else {
            dctx.expected = 0;
            dctx.stage = ZSTD_dStage::ZSTDds_getFrameHeaderSize;
        }
    } else {
        dctx.expected = ZSTD_blockHeaderSize;
        dctx.stage = ZSTD_dStage::ZSTDds_decodeBlockHeader;
    }

    Ok(rSize)
}


/// Port of `ZSTD_initDStream_usingDDict`: reset the session and reference
/// `ddict` (with `ZSTD_d_refMultipleDDicts`, add it to the set).
pub fn ZSTD_initDStream_usingDDict(
    zds: &mut ZSTD_DCtx,
    ddict: &crate::decompress::zstd_ddict::ZSTD_DDict,
) -> usize {
    // Upstream: `reset(session_only)` + `refDDict(ddict)`. Not through
    // `ZSTD_initDStream`, whose `refDDict(NULL)` would free the
    // `ZSTD_d_refMultipleDDicts` set this DDict is added to.
    let rc = ZSTD_DCtx_reset(zds, ZSTD_DResetDirective::ZSTD_reset_session_only);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let rc = ZSTD_DCtx_refDDict(zds, ddict);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    ZSTD_startingInputLength(zds.format)
}

/// Port of `ZSTD_nextSrcSizeToDecompress`. Returns the exact byte
/// count the legacy block-level decoder expects next.
#[inline]
pub fn ZSTD_nextSrcSizeToDecompress(dctx: &ZSTD_DCtx) -> usize {
    dctx.expected
}

/// Port of `ZSTD_resetDStream`. Clears per-frame state (input/output
/// buffers) but preserves the configured dict for subsequent frames.
/// Returns a hint for the suggested next input size.
pub fn ZSTD_resetDStream(zds: &mut ZSTD_DCtx) -> usize {
    let rc = ZSTD_DCtx_reset(zds, ZSTD_DResetDirective::ZSTD_reset_session_only);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    // Upstream (zstd_decompress.c:1772) returns
    // `ZSTD_startingInputLength(dctx->format)` — the number of bytes
    // needed to query the next frame header. Magicless-mode (`ZSTD_f_zstd1_magicless`)
    // callers need the shorter 2-byte hint instead of the 5-byte zstd1 hint.
    ZSTD_startingInputLength(zds.format)
}

/// Port of `ZSTD_DCtx_isOverflow`.
pub fn ZSTD_DCtx_isOverflow(
    zds: &ZSTD_DCtx,
    neededInBuffSize: usize,
    neededOutBuffSize: usize,
) -> i32 {
    ((zds.stream_in_buffer.len() + zds.outBuffSize)
        >= (neededInBuffSize + neededOutBuffSize)
            * crate::common::zstd_internal::ZSTD_WORKSPACETOOLARGE_FACTOR) as i32
}

/// Port of `ZSTD_DCtx_updateOversizedDuration`.
pub fn ZSTD_DCtx_updateOversizedDuration(
    zds: &mut ZSTD_DCtx,
    neededInBuffSize: usize,
    neededOutBuffSize: usize,
) {
    if ZSTD_DCtx_isOverflow(zds, neededInBuffSize, neededOutBuffSize) != 0 {
        zds.oversizedDuration += 1;
    } else {
        zds.oversizedDuration = 0;
    }
}

/// Port of `ZSTD_DCtx_isOversizedTooLong`.
pub fn ZSTD_DCtx_isOversizedTooLong(zds: &ZSTD_DCtx) -> i32 {
    (zds.oversizedDuration >= crate::common::zstd_internal::ZSTD_WORKSPACETOOLARGE_MAXDURATION)
        as i32
}

/// Port of `ZSTD_checkOutBuffer`: with `ZSTD_d_stableOutBuffer`, every call
/// after the first of a frame must pass the same output buffer and position.
/// The buffer is identified by address and length (compared, never
/// dereferenced).
#[inline]
pub fn ZSTD_checkOutBuffer(zds: &ZSTD_DCtx, output: &[u8], output_pos: usize) -> usize {
    // No requirement when ZSTD_obm_stable is not enabled.
    if zds.outBufferMode != crate::compress::zstd_compress::ZSTD_bufferMode_e::ZSTD_bm_stable {
        return 0;
    }
    // Any buffer is allowed in zdss_init, this must be the same for every
    // other call until the context is reset.
    if zds.streamStage == ZSTD_dStreamStage::zdss_init {
        return 0;
    }
    // The buffer must match our expectation exactly.
    if zds.expectedOutBuffer == (output.as_ptr() as usize, output.len(), output_pos) {
        return 0;
    }
    ERROR(ErrorCode::DstBufferWrong)
}

/// Port of `ZSTD_decompressContinueStream` (buffered output mode; the
/// stable-output mode is not supported). Upstream's `outBuff` ring is the
/// rolling `historyBuffer` here, so `outStart..outEnd` indexes into it.
/// `src` may be shorter than `srcSize` for skippable-frame content, which
/// upstream passes without reading (see `zdss_load`).
pub fn ZSTD_decompressContinueStream(
    zds: &mut ZSTD_DCtx,
    output: &mut [u8],
    op: &mut usize,
    src: &[u8],
    srcSize: usize,
) -> usize {
    let isSkipFrame = ZSTD_isSkipFrame(zds) != 0;
    if zds.outBufferMode == crate::compress::zstd_compress::ZSTD_bufferMode_e::ZSTD_bm_stable {
        // Write directly into the output buffer. The frame's earlier output
        // is in the same buffer (`ZSTD_checkOutBuffer`), in front of `*op`:
        // it is the prefix, and the dictionary the extDict, as upstream
        // (no copy of the history is kept).
        let decodedSize = if isSkipFrame {
            let rc = ZSTD_decompressContinue_skipFrame(zds, srcSize);
            if crate::common::error::ERR_isError(rc) {
                return rc;
            }
            0
        } else {
            if zds.decodedSize == 0 {
                zds.stableFrameStart = *op;
            }
            let start = zds.stableFrameStart.min(*op);
            match ZSTD_decompressContinue_into_prefix(zds, &src[..srcSize], &mut output[start..], *op - start, &[]) {
                Ok(produced) => produced,
                Err(error) => return error,
            }
        };
        *op += decodedSize;
        // Flushing is not needed.
        zds.streamStage = ZSTD_dStreamStage::zdss_read;
        return 0;
    }
    let decodedSize = if isSkipFrame {
        let rc = ZSTD_decompressContinue_skipFrame(zds, srcSize);
        if crate::common::error::ERR_isError(rc) {
            return rc;
        }
        0
    } else {
        // Upstream's `dstSize = outBuffSize - outStart`.
        let dstSize = zds.outBuffSize.saturating_sub(zds.outBuffPos);
        match ZSTD_decompressContinue_into_history_limited(zds, &src[..srcSize], dstSize) {
            Ok(produced) => produced.len(),
            Err(error) => return error,
        }
    };
    if decodedSize == 0 && !isSkipFrame {
        zds.streamStage = ZSTD_dStreamStage::zdss_read;
    } else {
        zds.outEnd = zds.historyBuffer.len();
        zds.outStart = zds.outEnd - decodedSize;
        zds.outBuffPos += decodedSize;
        zds.streamStage = ZSTD_dStreamStage::zdss_flush;
    }
    0
}

/// Rust-only helper: the `ZSTDds_skipFrame` transition of
/// `ZSTD_decompressContinue`, taking only the content size. Upstream
/// passes `inBuff` with the full skippable size and never reads it; a
/// Rust slice of that length would mean buffering the whole frame.
fn ZSTD_decompressContinue_skipFrame(dctx: &mut ZSTD_DCtx, srcSize: usize) -> usize {
    if dctx.stage != ZSTD_dStage::ZSTDds_skipFrame || srcSize != dctx.expected {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    dctx.processedCSize = dctx.processedCSize.wrapping_add(srcSize as u64);
    dctx.expected = 0;
    dctx.stage = ZSTD_dStage::ZSTDds_getFrameHeaderSize;
    0
}

/// Port of `ZSTD_decompressStream` (`zstd_decompress.c`), with
/// `ZSTD_inBuffer`/`ZSTD_outBuffer` unpacked into slices plus positions.
///
/// After an error the session must be reset before it is reused, either
/// explicitly (`ZSTD_DCtx_reset(zds, ZSTD_reset_session_only)`) or by an
/// operation starting a new decompression job (`ZSTD_initDStream`,
/// `ZSTD_decompressDCtx`, `ZSTD_decompress_usingDict`,
/// `ZSTD_decompress_usingDDict`). The single-shot functions also leave the
/// session clean: streaming can start a new frame afterwards without an
/// explicit reset.
///
/// Rust divergence: no legacy-format support.
pub fn ZSTD_decompressStream(
    zds: &mut ZSTD_DCtx,
    output: &mut [u8],
    output_pos: &mut usize,
    input: &[u8],
    input_pos: &mut usize,
) -> usize {
    use crate::common::error::ERR_isError;
    use crate::common::zstd_internal::ZSTD_limitCopy;
    use crate::decompress::zstd_decompress_block::ZSTD_blockHeaderSize;

    if *input_pos > input.len() {
        return ERROR(ErrorCode::SrcSizeWrong);
    }
    if *output_pos > output.len() {
        return ERROR(ErrorCode::DstSizeTooSmall);
    }
    let istart = *input_pos;
    let iend = input.len();
    let mut ip = istart;
    let ostart = *output_pos;
    let oend = output.len();
    let mut op = ostart;
    let mut someMoreWork = true;
    let mut frameDDict: Option<crate::decompress::zstd_ddict::ZSTD_DDict>;
    let useDDictSet = zds.refMultipleDDicts
        == crate::compress::zstd_compress::ZSTD_refMultipleDDicts_e::ZSTD_rmd_refMultipleDDicts
        && zds.ddictSet.is_some();

    let rc = ZSTD_checkOutBuffer(zds, output, *output_pos);
    if ERR_isError(rc) {
        return rc;
    }

    while someMoreWork {
        match zds.streamStage {
            ZSTD_dStreamStage::zdss_init => {
                zds.streamStage = ZSTD_dStreamStage::zdss_loadHeader;
                zds.lhSize = 0;
                zds.inPos = 0;
                zds.outStart = 0;
                zds.outEnd = 0;
                zds.outBuffPos = 0;
                zds.hostageByte = 0;
                zds.expectedOutBuffer = (output.as_ptr() as usize, output.len(), *output_pos);
                // fall through to zdss_loadHeader
            }

            ZSTD_dStreamStage::zdss_loadHeader => {
                // The one-shot decoder starts at istart. Equality means no
                // header bytes came from an earlier call. (Upstream also
                // checks istart != NULL; slices are never null.)
                let headerFromThisCall = ip - istart == zds.lhSize;
                let hSize = ZSTD_getFrameHeader_advanced(
                    &mut zds.fParams,
                    &zds.headerBuffer[..zds.lhSize],
                    zds.format,
                );
                if ERR_isError(hSize) {
                    return hSize;
                }
                if hSize != 0 {
                    // need more input
                    let toLoad = hSize - zds.lhSize;
                    let remainingInput = iend - ip;
                    if toLoad > remainingInput {
                        // not enough input to load full header
                        if remainingInput > 0 {
                            zds.headerBuffer[zds.lhSize..zds.lhSize + remainingInput]
                                .copy_from_slice(&input[ip..iend]);
                            zds.lhSize += remainingInput;
                        }
                        *input_pos = input.len();
                        // check first few bytes
                        let rc = ZSTD_getFrameHeader_advanced(
                            &mut zds.fParams,
                            &zds.headerBuffer[..zds.lhSize],
                            zds.format,
                        );
                        if ERR_isError(rc) {
                            return rc;
                        }
                        // return hint input size: remaining header bytes + next block header
                        return (ZSTD_FRAMEHEADERSIZE_MIN(zds.format).max(hSize) - zds.lhSize)
                            + ZSTD_blockHeaderSize;
                    }
                    zds.headerBuffer[zds.lhSize..hSize].copy_from_slice(&input[ip..ip + toLoad]);
                    zds.lhSize = hSize;
                    ip += toLoad;
                    continue;
                }

                // Control max memory usage as soon as the frame header is
                // complete, before a decoding path is picked. The single-pass
                // shortcut below returns before the buffered path reaches the
                // same check, so the limit has to be applied here to hold for
                // both. The buffered path re-applies it after
                // ZSTD_decodeFrameHeader(), which re-reads fParams.
                if zds.fParams.windowSize.max(1u64 << ZSTD_WINDOWLOG_ABSOLUTEMIN)
                    > zds.d_maxWindowSize
                {
                    return ERROR(ErrorCode::FrameParameterWindowTooLarge);
                }

                // Select only after a complete ordinary frame header is
                // available, before any dictionary-backed decoding state is
                // installed.
                frameDDict = None;
                if useDDictSet && zds.fParams.frameType == ZSTD_FrameType_e::ZSTD_frame {
                    let rc = ZSTD_DCtx_getFrameDDict(zds, zds.fParams.dictID, &mut frameDDict);
                    if ERR_isError(rc) {
                        return rc;
                    }
                }

                // A split header needs buffered decoding even if the rest of
                // the frame is contiguous in this input.
                if headerFromThisCall
                    && zds.fParams.frameContentSize != ZSTD_CONTENTSIZE_UNKNOWN
                    && zds.fParams.frameType != ZSTD_FrameType_e::ZSTD_skippableFrame
                    && (oend - op) as u64 >= zds.fParams.frameContentSize
                {
                    let cSize =
                        ZSTD_findFrameCompressedSize_advanced(&input[istart..iend], zds.format);
                    if cSize <= iend - istart {
                        // shortcut : using single-pass mode
                        let ddict = if useDDictSet { frameDDict } else { ZSTD_getDDict(zds) };
                        let mut rep =
                            crate::decompress::zstd_decompress_block::ZSTD_decoder_entropy_rep::default();
                        let mut xxh = crate::common::xxhash::XXH64_state_t::default();
                        let decompressedSize = ZSTD_decompressMultiFrame_internal(
                            zds,
                            &mut rep,
                            &mut xxh,
                            &mut output[op..oend],
                            &input[istart..istart + cSize],
                            &[],
                            ddict.as_ref(),
                            false,
                        );
                        if ERR_isError(decompressedSize) {
                            return decompressedSize;
                        }
                        ip = istart + cSize;
                        op += decompressedSize;
                        zds.expected = 0;
                        zds.streamStage = ZSTD_dStreamStage::zdss_init;
                        someMoreWork = false;
                        continue;
                    }
                }

                // Check output buffer is large enough for ZSTD_obm_stable.
                if zds.outBufferMode
                    == crate::compress::zstd_compress::ZSTD_bufferMode_e::ZSTD_bm_stable
                    && zds.fParams.frameType != ZSTD_FrameType_e::ZSTD_skippableFrame
                    && zds.fParams.frameContentSize != ZSTD_CONTENTSIZE_UNKNOWN
                    && ((oend - op) as u64) < zds.fParams.frameContentSize
                {
                    return ERROR(ErrorCode::DstSizeTooSmall);
                }

                // Consume header (see ZSTDds_decodeFrameHeader)
                let ddict = if useDDictSet { frameDDict } else { ZSTD_getDDict(zds) };
                let rc = ZSTD_decompressBegin_usingOptDDict(zds, ddict.as_ref());
                zds.bufferlessFrame = false;
                if ERR_isError(rc) {
                    return rc;
                }
                if zds.format == ZSTD_format_e::ZSTD_f_zstd1
                    && (MEM_readLE32(&zds.headerBuffer[..4]) & ZSTD_MAGIC_SKIPPABLE_MASK)
                        == ZSTD_MAGIC_SKIPPABLE_START
                {
                    // skippable frame
                    zds.expected =
                        MEM_readLE32(&zds.headerBuffer[ZSTD_FRAMEIDSIZE..ZSTD_FRAMEIDSIZE + 4])
                            as usize;
                    zds.stage = ZSTD_dStage::ZSTDds_skipFrame;
                } else {
                    let header = zds.headerBuffer;
                    let rc = ZSTD_decodeFrameHeader(zds, &header[..zds.lhSize], zds.lhSize);
                    if ERR_isError(rc) {
                        return rc;
                    }
                    // Unlike the bufferless API, this path reads the frame
                    // header without passing it through ZSTD_decompressContinue().
                    zds.processedCSize = zds.lhSize as u64;
                    zds.expected = ZSTD_blockHeaderSize;
                    zds.stage = ZSTD_dStage::ZSTDds_decodeBlockHeader;
                }

                // control buffer memory usage
                zds.fParams.windowSize = zds
                    .fParams
                    .windowSize
                    .max(1u64 << ZSTD_WINDOWLOG_ABSOLUTEMIN);
                if zds.fParams.windowSize > zds.d_maxWindowSize {
                    return ERROR(ErrorCode::FrameParameterWindowTooLarge);
                }
                if zds.maxBlockSizeParam != 0 {
                    zds.fParams.blockSizeMax =
                        zds.fParams.blockSizeMax.min(zds.maxBlockSizeParam as u32);
                    zds.blockSizeMax = zds.fParams.blockSizeMax as usize;
                }

                // Adapt buffer sizes to frame header instructions
                {
                    let neededInBuffSize = (zds.fParams.blockSizeMax as usize).max(4);
                    let neededOutBuffSize = if zds.outBufferMode
                        == crate::compress::zstd_compress::ZSTD_bufferMode_e::ZSTD_bm_buffered
                    {
                        ZSTD_decodingBufferSize_internal(
                            zds.fParams.windowSize,
                            zds.fParams.frameContentSize,
                            zds.fParams.blockSizeMax as usize,
                        )
                    } else {
                        0
                    };
                    if ERR_isError(neededOutBuffSize) {
                        return neededOutBuffSize;
                    }
                    ZSTD_DCtx_updateOversizedDuration(zds, neededInBuffSize, neededOutBuffSize);
                    let tooSmall = zds.stream_in_buffer.len() < neededInBuffSize
                        || zds.outBuffSize < neededOutBuffSize;
                    let tooLarge = ZSTD_DCtx_isOversizedTooLong(zds) != 0;
                    if tooSmall || tooLarge {
                        if zds.staticSize != 0 {
                            let available = zds.staticSize - ZSTD_estimateDCtxSize();
                            if neededInBuffSize > available
                                || neededOutBuffSize > available - neededInBuffSize
                            {
                                return ERROR(ErrorCode::MemoryAllocation);
                            }
                        }
                        let mut inputBuffer = Vec::new();
                        if inputBuffer.try_reserve_exact(neededInBuffSize).is_err() {
                            return ERROR(ErrorCode::MemoryAllocation);
                        }
                        inputBuffer.resize(neededInBuffSize, 0);
                        zds.stream_in_buffer = inputBuffer;
                        zds.outBuffSize = neededOutBuffSize;
                        if tooLarge {
                            // The frame begin above cleared the previous output history.
                            debug_assert!(zds.historyBuffer.is_empty());
                            zds.historyBuffer = Vec::new();
                            zds.historyInit.reset();
                            zds.historyDictLen = 0;
                        }
                    }
                }
                zds.streamStage = ZSTD_dStreamStage::zdss_read;
                // fall through to zdss_read
            }

            ZSTD_dStreamStage::zdss_read => {
                let neededInSize = ZSTD_nextSrcSizeToDecompressWithInputSize(zds, iend - ip);
                if neededInSize == 0 {
                    // end of frame
                    zds.streamStage = ZSTD_dStreamStage::zdss_init;
                    ZSTD_releaseStaticBuffers(zds);
                    someMoreWork = false;
                    continue;
                }
                if iend - ip >= neededInSize {
                    // decode directly from src
                    let rc = ZSTD_decompressContinueStream(
                        zds,
                        output,
                        &mut op,
                        &input[ip..ip + neededInSize],
                        neededInSize,
                    );
                    if ERR_isError(rc) {
                        return rc;
                    }
                    ip += neededInSize;
                    continue;
                }
                if ip == iend {
                    // no more input
                    someMoreWork = false;
                    continue;
                }
                zds.streamStage = ZSTD_dStreamStage::zdss_load;
                // fall through to zdss_load
            }

            ZSTD_dStreamStage::zdss_load => {
                let neededInSize = ZSTD_nextSrcSizeToDecompress(zds);
                // Rust: bufferless calls (`ZSTD_decompressBegin*`,
                // `ZSTD_decompressContinue`) interleaved with streaming can
                // shrink `neededInSize` below what is already loaded;
                // upstream wraps `toLoad` and copies past `inBuff`.
                let Some(toLoad) = neededInSize.checked_sub(zds.inPos) else {
                    return ERROR(ErrorCode::StageWrong);
                };
                let isSkipFrame = ZSTD_isSkipFrame(zds) != 0;
                let loadedSize;
                if isSkipFrame {
                    loadedSize = toLoad.min(iend - ip);
                } else {
                    if zds.inPos > zds.stream_in_buffer.len()
                        || toLoad > zds.stream_in_buffer.len() - zds.inPos
                    {
                        return ERROR(ErrorCode::CorruptionDetected);
                    }
                    let inPos = zds.inPos;
                    loadedSize = ZSTD_limitCopy(
                        &mut zds.stream_in_buffer[inPos..inPos + toLoad],
                        &input[ip..iend],
                    );
                }
                if loadedSize != 0 {
                    ip += loadedSize;
                    zds.inPos += loadedSize;
                }
                if loadedSize < toLoad {
                    // not enough input, wait for more
                    someMoreWork = false;
                    continue;
                }

                // decode loaded input
                zds.inPos = 0;
                let inBuff = core::mem::take(&mut zds.stream_in_buffer);
                let staged = if isSkipFrame {
                    &inBuff[..0]
                } else {
                    &inBuff[..]
                };
                let rc = ZSTD_decompressContinueStream(zds, output, &mut op, staged, neededInSize);
                zds.stream_in_buffer = inBuff;
                if ERR_isError(rc) {
                    return rc;
                }
            }

            ZSTD_dStreamStage::zdss_flush => {
                // Rust: `ZSTD_decompressBegin*` / `ZSTD_decompressBlock`
                // called mid-stream can drop the history this range points
                // into (upstream would read stale or freed memory).
                if zds.outStart > zds.outEnd || zds.outEnd > zds.historyBuffer.len() {
                    return ERROR(ErrorCode::StageWrong);
                }
                let toFlushSize = zds.outEnd - zds.outStart;
                let flushedSize = ZSTD_limitCopy(
                    &mut output[op..oend],
                    &zds.historyBuffer[zds.outStart..zds.outEnd],
                );
                op += flushedSize;
                zds.outStart += flushedSize;
                if flushedSize == toFlushSize {
                    // flush completed
                    zds.streamStage = ZSTD_dStreamStage::zdss_read;
                    if (zds.outBuffSize as u64) < zds.fParams.frameContentSize
                        && zds.outBuffPos + zds.fParams.blockSizeMax as usize > zds.outBuffSize
                    {
                        zds.outStart = 0;
                        zds.outEnd = 0;
                        zds.outBuffPos = 0;
                    }
                    continue;
                }
                // cannot complete flush
                someMoreWork = false;
            }
        }
    }

    // result
    *input_pos = ip;
    *output_pos = op;

    // Update the expected output buffer for ZSTD_obm_stable.
    zds.expectedOutBuffer = (output.as_ptr() as usize, output.len(), op);

    if ip == istart && op == ostart {
        // no forward progress
        zds.noForwardProgress += 1;
        if zds.noForwardProgress >= ZSTD_NO_FORWARD_PROGRESS_MAX {
            if op == oend {
                return ERROR(ErrorCode::NoForwardProgressDestFull);
            }
            if ip == iend {
                return ERROR(ErrorCode::NoForwardProgressInputEmpty);
            }
        }
    } else {
        zds.noForwardProgress = 0;
    }
    let mut nextSrcSizeHint = ZSTD_nextSrcSizeToDecompress(zds);
    if nextSrcSizeHint == 0 {
        // frame fully decoded
        if zds.outEnd == zds.outStart {
            // output fully flushed
            if zds.hostageByte != 0 {
                if *input_pos >= input.len() {
                    // can't release hostage (not present)
                    zds.streamStage = ZSTD_dStreamStage::zdss_read;
                    return 1;
                }
                *input_pos += 1; // release hostage
            }
            return 0;
        }
        if zds.hostageByte == 0 {
            // output not fully flushed; keep last byte as hostage; will be
            // released when all output is flushed. Upstream notes pos > 0
            // here; only mixing in bufferless calls after an error breaks
            // that, and Rust reports it instead of wrapping `pos`.
            if *input_pos == 0 {
                return ERROR(ErrorCode::StageWrong);
            }
            *input_pos -= 1;
            zds.hostageByte = 1;
        }
        return 1;
    }
    // preload header of next block
    if ZSTD_nextInputType(zds) == ZSTD_nextInputType_e::ZSTDnit_block {
        nextSrcSizeHint += ZSTD_blockHeaderSize;
    }
    nextSrcSizeHint -= zds.inPos; // part already loaded
    nextSrcSizeHint
}

/// Port of `ZSTD_decompressStream_simpleArgs` (`zstd.h:2611`). Upstream
/// provides this as an FFI-friendly variant of `ZSTD_decompressStream`
/// that takes positions by pointer so dynamic-language binders don't
/// have to build a `ZSTD_inBuffer` / `ZSTD_outBuffer` struct. Our
/// Rust port's base signature already uses `&mut usize` cursors so
/// the simpleArgs version is just a thin named alias — kept for
/// parity with FFI callers ported from upstream headers.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn ZSTD_decompressStream_simpleArgs(
    dctx: &mut ZSTD_DCtx,
    dst: &mut [u8],
    dst_pos: &mut usize,
    src: &[u8],
    src_pos: &mut usize,
) -> usize {
    ZSTD_decompressStream(dctx, dst, dst_pos, src, src_pos)
}

#[cfg(test)]
mod upstream_sync_w7_tests {
    use super::*;
    use crate::common::error::ErrorCode;
    use crate::common::zstd_common::ZSTD_getErrorCode;
    use crate::decompress::zstd_ddict::{ZSTD_createDDict, ZSTD_DDict};

    type History = (Option<usize>, Option<usize>, Option<usize>, Option<usize>);

    fn history(dctx: &ZSTD_DCtx) -> History {
        (dctx.prefixStart, dctx.virtualStart, dctx.dictEnd, dctx.previousDstEnd)
    }

    fn empty_dst<'a>(n: usize, output: &'a mut [u8]) -> &'a mut [u8] {
        if n == 0 {
            &mut []
        } else {
            &mut output[..0]
        }
    }

    /// S60 (upstream `06e948c68`, fuzzer.c `test_decompressZeroByteHistory`,
    /// `FUZ_checkDCtxHistory`): zero-byte outputs leave the context's history
    /// pointers unchanged. Before, `previousDstEnd` moved to the empty `dst`
    /// (the port's copied history still decoded the following match, see
    /// `tests/upstream_sync.rs` `S60_zero_byte_output_preserves_history`).
    #[test]
    fn S60_zero_byte_output_keeps_history_pointers() {
        let frameHeader: [u8; 6] = [0x28, 0xB5, 0x2F, 0xFD, 0, 0];
        let emptyBlocks: [&[u8]; 3] = [&[0, 0, 0], &[2, 0, 0, b'A'], &[0x14, 0, 0, 0, 0]];
        let literalsBlock: [u8; 6] = [0x20, b'w', b'x', b'y', b'z', 0];
        let dictionary = b"0123456789abcdef";
        let ddict = ZSTD_createDDict(dictionary).unwrap();
        let mut output = [0u8; 64];
        let mut decodedPrefix = [0u8; 64];
        let mut dctx = ZSTD_createDCtx();
        // 0: none, 1: dictionary, 2: DDict, 3: inserted prefix, 4: decoded prefix.
        let begin = |dctx: &mut ZSTD_DCtx, kind: usize, ddict: &ZSTD_DDict| {
            let rc = match kind {
                1 => ZSTD_decompressBegin_usingDict(dctx, dictionary),
                2 => ZSTD_decompressBegin_usingDDict(dctx, ddict),
                _ => ZSTD_decompressBegin(dctx),
            };
            assert_eq!(rc, 0);
        };
        for kind in 0..3 {
            for emptyBlock in emptyBlocks {
                let prefix = [&frameHeader[..], emptyBlock].concat();
                for emptyDstNb in 0..2 {
                    begin(&mut dctx, kind, &ddict);
                    let before = history(&dctx);
                    let mut pos = 0;
                    while pos < prefix.len() {
                        let next = ZSTD_nextSrcSizeToDecompress(&dctx);
                        let dst = empty_dst(emptyDstNb, &mut output);
                        assert_eq!(ZSTD_decompressContinue(&mut dctx, dst, &prefix[pos..pos + next]), 0);
                        pos += next;
                    }
                    assert_eq!(history(&dctx), before, "kind {kind} block {emptyBlock:?}");
                }
            }
        }
        for kind in 0..5 {
            for emptyInsertion in [true, false] {
                for emptyDstNb in 0..2 {
                    begin(&mut dctx, kind, &ddict);
                    if kind == 3 {
                        assert_eq!(ZSTD_insertBlock(&mut dctx, b"wxyz"), 4);
                    }
                    if kind == 4 {
                        assert_eq!(ZSTD_decompressBlock(&mut dctx, &mut decodedPrefix, &literalsBlock), 4);
                    }
                    let before = history(&dctx);
                    let dst = empty_dst(emptyDstNb, &mut output);
                    if emptyInsertion {
                        assert_eq!(ZSTD_insertBlock(&mut dctx, dst), 0);
                    } else {
                        assert_eq!(ZSTD_decompressBlock(&mut dctx, dst, &[0, 0]), 0);
                    }
                    assert_eq!(history(&dctx), before, "kind {kind} insertion {emptyInsertion}");
                }
            }
        }
    }

    /// Upstream `FUZ_writeHuffmanLiteralBlock`: a compressed block with
    /// Huffman literals and no sequences. An empty table header selects
    /// repeat mode, otherwise the block installs a new table.
    fn write_huffman_literal_block(
        block: &mut [u8],
        literals: &[u8],
        ctable: &[crate::compress::huf_compress::HUF_CElt],
        tableHeader: &[u8],
        fourStreams: bool,
    ) -> usize {
        use crate::compress::huf_compress::{HUF_compress1X_usingCTable, HUF_compress4X_usingCTable};
        let th = tableHeader.len();
        block[3..3 + th].copy_from_slice(tableHeader);
        let end = block.len() - 1;
        let hufSize = if fourStreams {
            HUF_compress4X_usingCTable(&mut block[3 + th..end], literals, ctable, 0)
        } else {
            HUF_compress1X_usingCTable(&mut block[3 + th..end], literals, ctable, 0)
        };
        assert!(!crate::common::error::ERR_isError(hufSize) && hufSize != 0);
        let cLiteralSize = th + hufSize;
        assert!(literals.len() < 1024 && cLiteralSize < 1024);
        // set_compressed = 2, set_repeat = 3.
        let encType: u32 = if th != 0 { 2 } else { 3 };
        let header = encType
            | ((fourStreams as u32) << 2)
            | ((literals.len() as u32) << 4)
            | ((cLiteralSize as u32) << 14);
        block[..3].copy_from_slice(&header.to_le_bytes()[..3]);
        block[3 + cLiteralSize] = 0; // no sequences
        4 + cLiteralSize
    }

    /// S66 (upstream `b20b5bc60`, fuzzer.c `test_decompressHuffmanTable`):
    /// compressed literals must come with a Huffman table. Upstream's
    /// forced-X2 build called the generic single-stream helper, which takes
    /// a 1-byte or `litSize`-byte stream as RLE or raw data without building
    /// a table. The port has no forced-X2 build and always calls
    /// `HUF_decompress1X1_DCtx_wksp`, so these cases are upstream's default
    /// build controls: rejected, with and without a DDict, and a frame with
    /// a repeat block after the malformed one stops there. Valid one- and
    /// four-stream tables still install reusable state.
    #[test]
    fn S66_compressed_literals_require_a_huffman_table() {
        use crate::compress::huf_compress::{
            HUF_buildCTable_wksp, HUF_writeCTable_wksp, HUF_CElt, HUF_CTABLEBOUND, HUF_CTABLE_SIZE_ST,
            HUF_CTABLE_WORKSPACE_SIZE_U32, HUF_WORKSPACE_SIZE,
        };
        use crate::decompress::huf_decompress::{
            HUF_decompress1X_DCtx_wksp, HUF_DECOMPRESS_WORKSPACE_SIZE_U32, HUF_DTABLE_SIZE_U32,
            HUF_TABLELOG_ABSOLUTEMAX,
        };

        let literals: Vec<u8> = (0..32u8).map(|i| i & 1).collect();
        let counts = [16u32, 16];
        let mut ctable = vec![0 as HUF_CElt; HUF_CTABLE_SIZE_ST(255)];
        let mut buildWksp = vec![0u32; HUF_CTABLE_WORKSPACE_SIZE_U32];
        let tableLog = HUF_buildCTable_wksp(&mut ctable, &counts, 1, 11, &mut buildWksp);
        assert!(!crate::common::error::ERR_isError(tableLog));
        let mut tableHeader = [0u8; HUF_CTABLEBOUND];
        let mut writeWksp = vec![0u8; HUF_WORKSPACE_SIZE];
        let tableHeaderSize =
            HUF_writeCTable_wksp(&mut tableHeader, &ctable, 1, tableLog as u32, &mut writeWksp);
        assert!(!crate::common::error::ERR_isError(tableHeaderSize) && tableHeaderSize != 0);
        let tableHeader = &tableHeader[..tableHeaderSize];

        // A formatted dictionary with this Huffman table, minimal FSE tables
        // (tableLog 5, normalized count 16 for symbols 0 and 1; S157: a
        // single symbol is corrupted), repcodes of 4, and 16 bytes of content.
        let mut dictionary = Vec::new();
        dictionary.extend_from_slice(&ZSTD_MAGIC_DICTIONARY.to_le_bytes());
        dictionary.extend_from_slice(&1u32.to_le_bytes());
        dictionary.extend_from_slice(tableHeader);
        for _ in 0..3 {
            dictionary.extend_from_slice(&0x3F10u16.to_le_bytes());
        }
        for _ in 0..3 {
            dictionary.extend_from_slice(&4u32.to_le_bytes());
        }
        dictionary.extend_from_slice(&[0; 16]);
        let ddict = ZSTD_createDDict(&dictionary).unwrap();
        let mut dctx = ZSTD_createDCtx();
        let mut output = [0u8; 128];
        let corruption = ErrorCode::CorruptionDetected;

        let mut repeatBlock = [0u8; 128];
        let repeatSize = write_huffman_literal_block(&mut repeatBlock, &literals, &ctable, &[], false);
        for cLiteralSize in [1usize, 16] {
            // The generic HUF decoder's RLE and raw shortcuts, neither a valid
            // compressed-literals Huffman table.
            let blockSize = 4 + cLiteralSize;
            let mut block = [0u8; 128];
            let header = 2u32 | (16 << 4) | ((cLiteralSize as u32) << 14);
            block[..3].copy_from_slice(&header.to_le_bytes()[..3]);
            block[3..3 + cLiteralSize].fill(b'A');
            block[3 + cLiteralSize] = 0;
            for withDict in [false, true] {
                let rc = if withDict {
                    ZSTD_decompressBegin_usingDDict(&mut dctx, &ddict)
                } else {
                    ZSTD_decompressBegin(&mut dctx)
                };
                assert_eq!(rc, 0);
                let r = ZSTD_decompressBlock(&mut dctx, &mut output, &block[..blockSize]);
                assert_eq!(ZSTD_getErrorCode(r), corruption, "cLiteralSize {cLiteralSize} dict {withDict}");
            }

            // The two-block frame stops at the malformed block.
            let mut frame = Vec::new();
            frame.extend_from_slice(&ZSTD_MAGICNUMBER.to_le_bytes());
            frame.extend_from_slice(&[0, 0]);
            frame.extend_from_slice(&(((blockSize as u32) << 3) | (2 << 1)).to_le_bytes()[..3]);
            frame.extend_from_slice(&block[..blockSize]);
            frame.extend_from_slice(&(((repeatSize as u32) << 3) | (2 << 1) | 1).to_le_bytes()[..3]);
            frame.extend_from_slice(&repeatBlock[..repeatSize]);
            let r = ZSTD_decompressDCtx(&mut dctx, &mut output, &frame);
            assert_eq!(ZSTD_getErrorCode(r), corruption, "frame, cLiteralSize {cLiteralSize}");
        }

        // Valid one- and four-stream tables install reusable state, also
        // after the errors above, and a DDict's table serves repeat blocks.
        for fourStreams in [false, true] {
            let mut block = [0u8; 128];
            let blockSize = write_huffman_literal_block(&mut block, &literals, &ctable, tableHeader, fourStreams);
            let repeatSize = write_huffman_literal_block(&mut repeatBlock, &literals, &ctable, &[], fourStreams);
            assert_eq!(ZSTD_decompressBegin(&mut dctx), 0);
            assert_eq!(ZSTD_decompressBlock(&mut dctx, &mut output, &block[..blockSize]), literals.len());
            assert_eq!(&output[..32], &literals[..]);
            assert_eq!(ZSTD_decompressBlock(&mut dctx, &mut output, &repeatBlock[..repeatSize]), literals.len());
            assert_eq!(&output[..32], &literals[..]);
            assert_eq!(ZSTD_decompressBegin_usingDDict(&mut dctx, &ddict), 0);
            assert_eq!(ZSTD_decompressBlock(&mut dctx, &mut output, &repeatBlock[..repeatSize]), literals.len());
            assert_eq!(&output[..32], &literals[..]);
        }

        // The generic HUF API still promises its raw/RLE shortcuts.
        let mut dtable = vec![0u32; HUF_DTABLE_SIZE_U32(HUF_TABLELOG_ABSOLUTEMAX)];
        dtable[0] = HUF_TABLELOG_ABSOLUTEMAX * 0x01_00_00_01;
        let mut workspace = vec![0u32; HUF_DECOMPRESS_WORKSPACE_SIZE_U32];
        let r = HUF_decompress1X_DCtx_wksp(&mut dtable, &mut output[..32], b"A", &mut workspace, 0);
        assert_eq!(r, 32);
        assert!(output[..32].iter().all(|&b| b == b'A'));
        let r = HUF_decompress1X_DCtx_wksp(&mut dtable, &mut output[..32], &literals, &mut workspace, 0);
        assert_eq!(r, 32);
        assert_eq!(&output[..32], &literals[..]);
    }
}
