//! Translation of `lib/decompress/zstd_ddict.c`. Digested dictionary
//! for decompression.
//!
//! Scope note: raw-content dictionaries (`ZSTD_dct_rawContent`) and
//! zstd-format dictionaries prefixed with `ZSTD_MAGIC_DICTIONARY` are
//! accepted. Like upstream, a DDict digests the entropy tables once at
//! creation; attaching it to a DCtx copies the prebuilt tables.

use crate::common::error::{ErrorCode, ERROR};

/// Mirror of upstream `ZSTD_dictLoadMethod_e`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZSTD_dictLoadMethod_e {
    ZSTD_dlm_byCopy = 0,
    ZSTD_dlm_byRef = 1,
}

/// Mirror of upstream `ZSTD_dictContentType_e`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZSTD_dictContentType_e {
    #[default]
    ZSTD_dct_auto = 0,
    ZSTD_dct_rawContent = 1,
    ZSTD_dct_fullDict = 2,
}

/// Digested dictionary.
///
/// Rust divergence from upstream: the DDict always owns a copy of the
/// dictionary bytes, including for `ZSTD_dlm_byRef`. `ZSTD_DDict` has no
/// lifetime parameter, so a by-reference raw pointer could outlive the
/// caller's buffer from safe code (GH #2). The decoder already copies the
/// dictionary into the DCtx on every attach, so by-reference loading had
/// no performance benefit to preserve. `dictLoadedByRef` is kept only so
/// `ZSTD_sizeof_DDict` reports the upstream footprint.
///
/// The handle is shared (`Arc`), so a DCtx can keep registered DDicts
/// (`ZSTD_d_refMultipleDDicts`) the way upstream keeps `ZSTD_DDict*`
/// pointers, without copying the dictionary. Writes, which only happen
/// during creation, use copy-on-write.
#[derive(Clone)]
pub struct ZSTD_DDict(std::sync::Arc<ZSTD_DDict_s>);

impl core::ops::Deref for ZSTD_DDict {
    type Target = ZSTD_DDict_s;
    #[inline]
    fn deref(&self) -> &ZSTD_DDict_s {
        &self.0
    }
}

impl core::ops::DerefMut for ZSTD_DDict {
    #[inline]
    fn deref_mut(&mut self) -> &mut ZSTD_DDict_s {
        std::sync::Arc::make_mut(&mut self.0)
    }
}

/// Upstream `struct ZSTD_DDict_s`: the data behind a [`ZSTD_DDict`] handle.
#[derive(Clone)]
pub struct ZSTD_DDict_s {
    /// Complete dictionary, including any header (upstream `dictContent`).
    dictBuffer: Vec<u8>,
    /// Upstream `dictHeaderSize`: the size of the serialized entropy
    /// header at the start of `dictBuffer`, excluded from matchable
    /// history (0 for raw content).
    dictHeaderSize: usize,
    dictID: u32,
    entropyPresent: u32,
    dictLoadedByRef: bool,
    /// Upstream `ddict->entropy`: the decoding tables and repeat offsets
    /// built from the dictionary header, present when `entropyPresent`.
    entropy: Option<Box<ZSTD_DDictEntropy>>,
}

/// Upstream `ZSTD_entropyDTables_t` as stored in a DDict.
#[derive(Clone)]
pub(crate) struct ZSTD_DDictEntropy {
    pub(crate) hufTable: Vec<u32>,
    pub(crate) LLTable: Vec<crate::decompress::zstd_decompress_block::ZSTD_seqSymbol>,
    pub(crate) OFTable: Vec<crate::decompress::zstd_decompress_block::ZSTD_seqSymbol>,
    pub(crate) MLTable: Vec<crate::decompress::zstd_decompress_block::ZSTD_seqSymbol>,
    pub(crate) rep: [u32; 3],
}

impl ZSTD_DDict {
    pub(crate) fn huffman_table(&self) -> Option<&[u32]> {
        self.entropy.as_deref().map(|entropy| entropy.hufTable.as_slice())
    }

    fn from_s(inner: ZSTD_DDict_s) -> Self {
        Self(std::sync::Arc::new(inner))
    }

    pub(crate) fn empty() -> Self {
        Self::from_s(ZSTD_DDict_s {
            dictBuffer: Vec::new(),
            dictHeaderSize: 0,
            dictID: 0,
            entropyPresent: 0,
            dictLoadedByRef: false,
            entropy: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn raw_with_dict_id(dictID: u32, content: &[u8]) -> Self {
        Self::from_s(ZSTD_DDict_s {
            dictBuffer: content.to_vec(),
            dictHeaderSize: 0,
            dictID,
            entropyPresent: 0,
            dictLoadedByRef: false,
            entropy: None,
        })
    }
}

/// Port of `ZSTD_DDict_dictContent`.
#[inline]
pub fn ZSTD_DDict_dictContent(ddict: &ZSTD_DDict) -> &[u8] {
    &ddict.dictBuffer
}

#[inline]
pub(crate) fn ZSTD_DDict_rawContent(ddict: &ZSTD_DDict) -> &[u8] {
    &ddict.dictBuffer[ddict.dictHeaderSize..]
}

/// Port of `ZSTD_DDict_dictSize`.
#[inline]
pub fn ZSTD_DDict_dictSize(ddict: &ZSTD_DDict) -> usize {
    ddict.dictBuffer.len()
}

/// Port of `ZSTD_getDictID_fromDDict`.
#[inline]
pub fn ZSTD_getDictID_fromDDict(ddict: &ZSTD_DDict) -> u32 {
    ddict.dictID
}

/// Whether the dictionary carries precomputed entropy tables. Mirrors the
/// `entropyPresent` field of the original opaque `ZSTD_DDict`.
#[inline]
pub fn ZSTD_DDict_entropyPresent(ddict: &ZSTD_DDict) -> u32 {
    ddict.entropyPresent
}

/// The full stored dictionary buffer (magic + dictID + entropy + content),
/// as passed to `ZSTD_loadDEntropy`. Mirrors the original `dictBuffer` field.
#[inline]
pub fn ZSTD_DDict_dictBuffer(ddict: &ZSTD_DDict) -> &[u8] {
    &ddict.dictBuffer
}

#[inline]
pub(crate) fn ZSTD_DDict_originalContent(ddict: &ZSTD_DDict) -> &[u8] {
    &ddict.dictBuffer
}

/// Port of `ZSTD_getDictID_fromDict`. Reads the 4-byte dictID from a
/// raw dictionary buffer immediately after the magic bytes. Returns
/// 0 when the dict is shorter than 8 bytes or doesn't start with the
/// `ZSTD_MAGIC_DICTIONARY` sentinel — upstream callers treat that as
/// "raw-content dictionary".
pub fn ZSTD_getDictID_fromDict(dict: &[u8]) -> u32 {
    use crate::common::mem::MEM_readLE32;
    use crate::decompress::zstd_decompress::{ZSTD_FRAMEIDSIZE, ZSTD_MAGIC_DICTIONARY};
    if dict.len() < 8 {
        return 0;
    }
    if MEM_readLE32(&dict[..4]) != ZSTD_MAGIC_DICTIONARY {
        return 0;
    }
    MEM_readLE32(&dict[ZSTD_FRAMEIDSIZE..ZSTD_FRAMEIDSIZE + 4])
}

/// Port of `ZSTD_estimateDDictSize`. Upper bound on the DDict
/// footprint for a given dict size and load method. `ZSTD_dlm_byRef`
/// saves the dict-copy bytes since the DDict would only reference
/// the caller's buffer — v0.1 always copies, but the estimate
/// honors the choice. Returns `memory_allocation` if `dictSize` is too
/// large (upstream S31).
pub fn ZSTD_estimateDDictSize(dictSize: usize, dictLoadMethod: ZSTD_dictLoadMethod_e) -> usize {
    use crate::common::error::{ERR_isError, ErrorCode, ERROR};
    use crate::decompress::zstd_decompress_block::ENTROPY_TABLE_BYTES;
    let baseSize = core::mem::size_of::<ZSTD_DDict_s>()
        + core::mem::size_of::<ZSTD_DDictEntropy>()
        + ENTROPY_TABLE_BYTES;
    if dictLoadMethod == ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef {
        return baseSize;
    }
    // Rust: a sum in the error-code range is an error too.
    match baseSize.checked_add(dictSize) {
        Some(size) if !ERR_isError(size) => size,
        _ => ERROR(ErrorCode::MemoryAllocation), // DDict size overflow
    }
}

/// Port of `ZSTD_sizeof_DDict`.
pub fn ZSTD_sizeof_DDict(ddict: Option<&ZSTD_DDict>) -> usize {
    match ddict {
        None => 0,
        Some(d) => ZSTD_estimateDDictSize(
            d.dictBuffer.len(),
            if d.dictLoadedByRef {
                ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef
            } else {
                ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy
            },
        ),
    }
}

/// Port of `ZSTD_loadEntropy_intoDDict`.
/// Returns 0 on success or an error code. Magic-tagged zstd-format
/// dictionaries are parsed with the shared decoder entropy loader.
pub(crate) fn ZSTD_loadEntropy_intoDDict(
    ddict: &mut ZSTD_DDict,
    dictContentType: ZSTD_dictContentType_e,
) -> usize {
    use crate::common::error::ERR_isError;
    use crate::common::mem::MEM_readLE32;
    use crate::decompress::zstd_decompress::{
        ZSTD_loadDEntropy, ZSTD_FRAMEIDSIZE, ZSTD_MAGIC_DICTIONARY,
    };
    use crate::decompress::zstd_decompress_block::ZSTD_DCtx;

    ddict.dictID = 0;
    ddict.entropyPresent = 0;
    ddict.dictHeaderSize = 0;
    ddict.entropy = None;
    if dictContentType == ZSTD_dictContentType_e::ZSTD_dct_rawContent {
        return 0;
    }

    if ddict.dictBuffer.len() < 8 {
        if dictContentType == ZSTD_dictContentType_e::ZSTD_dct_fullDict {
            return ERROR(ErrorCode::DictionaryCorrupted);
        }
        return 0; // pure content mode
    }
    let dictID = {
        let dict = ZSTD_DDict_dictContent(ddict);
        let magic = MEM_readLE32(&dict[..4]);
        if magic != ZSTD_MAGIC_DICTIONARY {
            if dictContentType == ZSTD_dictContentType_e::ZSTD_dct_fullDict {
                return ERROR(ErrorCode::DictionaryCorrupted);
            }
            return 0;
        }

        MEM_readLE32(&dict[ZSTD_FRAMEIDSIZE..ZSTD_FRAMEIDSIZE + 4])
    };
    ddict.dictID = dictID;
    let Some(mut tmp_dctx) = ZSTD_DCtx::try_new() else {
        return ERROR(ErrorCode::MemoryAllocation);
    };
    let mut rep = [0u32; 3];
    let entropy_size = ZSTD_loadDEntropy(&mut tmp_dctx, &mut rep, ZSTD_DDict_dictContent(ddict));
    if ERR_isError(entropy_size) {
        ddict.entropyPresent = 0;
        return ERROR(ErrorCode::DictionaryCorrupted);
    }

    let Some(entropy) = crate::common::try_box(ZSTD_DDictEntropy {
        hufTable: tmp_dctx.hufTable,
        LLTable: tmp_dctx.LLTable,
        OFTable: tmp_dctx.OFTable,
        MLTable: tmp_dctx.MLTable,
        rep,
    }) else {
        return ERROR(ErrorCode::MemoryAllocation);
    };
    debug_assert!(entropy_size <= ddict.dictBuffer.len());
    ddict.dictHeaderSize = entropy_size;
    ddict.entropyPresent = 1;
    ddict.entropy = Some(entropy);
    0
}

/// Port of `ZSTD_initDDict_internal`. Initializes an already-allocated
/// DDict from caller bytes.
pub(crate) fn ZSTD_initDDict_internal(
    ddict: &mut ZSTD_DDict,
    dict: &[u8],
    dictLoadMethod: ZSTD_dictLoadMethod_e,
    dictContentType: ZSTD_dictContentType_e,
) -> usize {
    // Both load methods copy (see `ZSTD_DDict` doc, GH #2).
    ddict.dictBuffer.clear();
    if ddict.dictBuffer.try_reserve_exact(dict.len()).is_err() {
        return ERROR(ErrorCode::MemoryAllocation);
    }
    ddict.dictBuffer.extend_from_slice(dict);
    ddict.dictLoadedByRef =
        dictLoadMethod == ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef || dict.is_empty();
    ddict.dictHeaderSize = 0;
    ddict.dictID = 0;
    ddict.entropyPresent = 0;
    ddict.entropy = None;
    ZSTD_loadEntropy_intoDDict(ddict, dictContentType)
}

/// Port of `ZSTD_createDDict_advanced_internal` (`zstd_ddict.c`): same as
/// `ZSTD_createDDict_advanced`, but returns the error code on failure, in
/// which case `*ddictPtr` is `None`. Rust: the allocator is only validated
/// (`ZSTD_customMem` is stored, never invoked).
pub(crate) fn ZSTD_createDDict_advanced_internal(
    ddictPtr: &mut Option<Box<ZSTD_DDict>>,
    dict: &[u8],
    dictLoadMethod: ZSTD_dictLoadMethod_e,
    dictContentType: ZSTD_dictContentType_e,
    customMem: crate::compress::zstd_compress::ZSTD_customMem,
) -> usize {
    *ddictPtr = None;
    if !crate::compress::zstd_compress::ZSTD_customMem_validate(customMem) {
        return ERROR(ErrorCode::ParameterCombinationUnsupported);
    }
    let Some(mut ddict) = crate::common::try_box(ZSTD_DDict::empty()) else {
        return ERROR(ErrorCode::MemoryAllocation);
    };
    let initResult = ZSTD_initDDict_internal(&mut ddict, dict, dictLoadMethod, dictContentType);
    if crate::common::error::ERR_isError(initResult) {
        return initResult;
    }
    *ddictPtr = Some(ddict);
    0
}

/// Port of `ZSTD_createDDict_advanced`. Rust: no allocator argument (the
/// default allocator).
pub fn ZSTD_createDDict_advanced(
    dict: &[u8],
    dictLoadMethod: ZSTD_dictLoadMethod_e,
    dictContentType: ZSTD_dictContentType_e,
) -> Option<Box<ZSTD_DDict>> {
    let mut ddict = None;
    let err = ZSTD_createDDict_advanced_internal(
        &mut ddict,
        dict,
        dictLoadMethod,
        dictContentType,
        crate::compress::zstd_compress::ZSTD_customMem::default(),
    );
    if crate::common::error::ERR_isError(err) {
        return None;
    }
    ddict
}

/// Port of `ZSTD_createDDict`. Copies dict content.
pub fn ZSTD_createDDict(dictBuffer: &[u8]) -> Option<Box<ZSTD_DDict>> {
    ZSTD_createDDict_advanced(
        dictBuffer,
        ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
        ZSTD_dictContentType_e::ZSTD_dct_auto,
    )
}

/// Port of `ZSTD_createDDict_byReference`.
///
/// Rust divergence: the bytes are copied, so `dictBuffer` need not
/// outlive the returned DDict and later mutation of it is not observed
/// (GH #2). `ZSTD_sizeof_DDict` still reports the by-reference footprint.
pub fn ZSTD_createDDict_byReference(dictBuffer: &[u8]) -> Option<Box<ZSTD_DDict>> {
    ZSTD_createDDict_advanced(
        dictBuffer,
        ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef,
        ZSTD_dictContentType_e::ZSTD_dct_auto,
    )
}

/// Port of `ZSTD_freeDDict`. Rust's `Box::drop` is the freer; we
/// preserve the `size_t` return of the upstream signature (0 on success).
pub fn ZSTD_freeDDict(_ddict: Option<Box<ZSTD_DDict>>) -> usize {
    0
}

/// Port of `ZSTD_copyDDictParameters` (zstd_ddict.c:58). Seeds a DCtx
/// with a DDict's parameters: the dictionary content after its header
/// becomes the history in front of the frame (upstream points
/// `prefixStart` at `dictContent + dictHeaderSize` and `dictEnd` at the
/// end of the blob), and a digested entropy header installs its prebuilt
/// tables and repeat offsets. Rust: the content is copied into
/// `stream_dict` and the tables into the DCtx, where upstream points at
/// the DDict's own copies.
pub fn ZSTD_copyDDictParameters(
    dctx: &mut crate::decompress::zstd_decompress_block::ZSTD_DCtx,
    ddict: &ZSTD_DDict,
) -> usize {
    // The header is excluded from match history.
    let content = ZSTD_DDict_rawContent(ddict);
    let additional = content.len().saturating_sub(dctx.stream_dict.len());
    if dctx.stream_dict.try_reserve_exact(additional).is_err() {
        return ERROR(ErrorCode::MemoryAllocation);
    }
    dctx.dictID = ddict.dictID;
    dctx.stream_dict.clear();
    dctx.stream_dict.extend_from_slice(content);
    // An empty DDict has NULL content (upstream `ZSTD_initDDict_internal`),
    // which the port's addresses model as `None`.
    let dict_start = if ddict.dictBuffer.is_empty() {
        None
    } else {
        Some(ddict.dictBuffer.as_ptr() as usize)
    };
    let content_start = dict_start.map(|start| start + ddict.dictHeaderSize);
    dctx.prefixStart = content_start;
    dctx.virtualStart = content_start;
    dctx.dictEnd = dict_start.map(|start| start + ddict.dictBuffer.len());
    dctx.previousDstEnd = dctx.dictEnd;
    match (ddict.entropyPresent != 0, ddict.entropy.as_deref()) {
        (true, Some(entropy)) => {
            dctx.litEntropy = 1;
            dctx.fseEntropy = 1;
            dctx.hufDict = Some(ddict.clone());
            dctx.LLTable.copy_from_slice(&entropy.LLTable);
            dctx.OFTable.copy_from_slice(&entropy.OFTable);
            dctx.MLTable.copy_from_slice(&entropy.MLTable);
            dctx.ll_default_active = false;
            dctx.of_default_active = false;
            dctx.ml_default_active = false;
            dctx.ddict_rep = entropy.rep;
        }
        _ => {
            dctx.hufDict = None;
            dctx.litEntropy = 0;
            dctx.fseEntropy = 0;
        }
    }
    0
}

#[cfg(test)]
mod byref_tests {
    use super::*;

    #[test]
    fn copyDDictParameters_propagates_dictID_and_fseEntropy() {
        // Parity with upstream `ZSTD_copyDDictParameters`
        // (zstd_ddict.c:58): copies `dictID` + sets both
        // `litEntropy` AND `fseEntropy` from `ddict.entropyPresent`.
        // The entropy-present case is covered by
        // `create_full_dict_mode_loads_entropy_and_exposes_raw_content`.
        use crate::decompress::zstd_decompress_block::ZSTD_DCtx;
        let ddict = ZSTD_DDict::raw_with_dict_id(0xDEAD_BEEF, b"copy-params-dict");
        let mut dctx = ZSTD_DCtx::new();
        dctx.litEntropy = 1;
        dctx.fseEntropy = 1;
        ZSTD_copyDDictParameters(&mut dctx, &ddict);
        assert_eq!(dctx.dictID, 0xDEAD_BEEF);
        // When entropy isn't pre-digested, both flags clear.
        assert_eq!(dctx.litEntropy, 0);
        assert_eq!(dctx.fseEntropy, 0);
    }

    #[test]
    fn createDDict_byReference_matches_regular_creator_content() {
        let dict = b"byref-equivalence-test-dict ".repeat(4);
        let by_copy = ZSTD_createDDict(&dict).expect("by-copy");
        let by_ref = ZSTD_createDDict_byReference(&dict).expect("by-ref");
        assert_eq!(
            ZSTD_DDict_dictContent(&by_copy),
            ZSTD_DDict_dictContent(&by_ref)
        );
        assert_eq!(ZSTD_DDict_dictSize(&by_copy), ZSTD_DDict_dictSize(&by_ref));
    }

    #[test]
    fn createDDict_byReference_snapshots_caller_bytes() {
        // GH #2: by-reference DDicts own a copy, so dropping or mutating
        // the caller buffer is sound and not observed.
        let mut dict = b"byref-copy-contract-test-dict ".repeat(4);
        let original = dict.clone();
        let ddict = ZSTD_createDDict_byReference(&dict).expect("by-ref");

        dict.fill(b'X');
        drop(dict);

        assert_eq!(ZSTD_DDict_dictContent(&ddict), original.as_slice());
    }

    #[test]
    fn freeDDict_accepts_none_and_some_without_panic() {
        // Free-None no-op, free-Some drops the Box — both return 0.
        assert_eq!(ZSTD_freeDDict(None), 0);
        let ddict = ZSTD_createDDict(&[1u8, 2, 3]).unwrap();
        assert_eq!(ZSTD_freeDDict(Some(ddict)), 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_minimal_zstd_dict(dictID: u32, content: &[u8]) -> Vec<u8> {
        use crate::common::mem::MEM_writeLE32;
        use crate::compress::fse_compress::FSE_writeNCount;
        use crate::compress::huf_compress::{
            HUF_buildCTable_wksp, HUF_readCTableHeader, HUF_writeCTable,
            HUF_CTABLE_WORKSPACE_SIZE_U32,
        };
        use crate::decompress::zstd_decompress::ZSTD_MAGIC_DICTIONARY;
        use crate::decompress::zstd_decompress_block::{
            LL_defaultNorm, LL_defaultNormLog, ML_defaultNorm, ML_defaultNormLog, MaxLL, MaxML,
            MaxOff, OF_defaultNorm, OF_defaultNormLog,
        };

        let mut out = Vec::new();
        let mut word = [0u8; 4];
        MEM_writeLE32(&mut word, ZSTD_MAGIC_DICTIONARY);
        out.extend_from_slice(&word);
        MEM_writeLE32(&mut word, dictID);
        out.extend_from_slice(&word);

        let mut count = [0u32; 256];
        for &b in content {
            count[b as usize] += 1;
        }
        for c in count.iter_mut().take(16) {
            if *c == 0 {
                *c = 1;
            }
        }
        let maxSymbolValue = count
            .iter()
            .enumerate()
            .rposition(|(_, &c)| c > 0)
            .unwrap_or(0) as u32;
        let totalCount = count.iter().sum::<u32>() as usize;
        let tableLog =
            crate::compress::huf_compress::HUF_optimalTableLog(11, totalCount, maxSymbolValue);
        let mut ct = vec![crate::compress::huf_compress::HUF_CElt::default(); 257];
        let mut wksp = vec![0u32; HUF_CTABLE_WORKSPACE_SIZE_U32];
        let rc = HUF_buildCTable_wksp(&mut ct, &count, maxSymbolValue, tableLog, &mut wksp);
        assert!(!crate::common::error::ERR_isError(rc));
        let tableLog = HUF_readCTableHeader(&ct).tableLog as u32;
        let mut huf_hdr = vec![0u8; 512];
        let written = HUF_writeCTable(&mut huf_hdr, &ct, maxSymbolValue, tableLog);
        assert!(!crate::common::error::ERR_isError(written));
        out.extend_from_slice(&huf_hdr[..written]);

        let mut fse_buf = vec![0u8; 256];
        let written = FSE_writeNCount(&mut fse_buf, &OF_defaultNorm, MaxOff, OF_defaultNormLog);
        assert!(!crate::common::error::ERR_isError(written));
        out.extend_from_slice(&fse_buf[..written]);
        let written = FSE_writeNCount(&mut fse_buf, &ML_defaultNorm, MaxML, ML_defaultNormLog);
        assert!(!crate::common::error::ERR_isError(written));
        out.extend_from_slice(&fse_buf[..written]);
        let written = FSE_writeNCount(&mut fse_buf, &LL_defaultNorm, MaxLL, LL_defaultNormLog);
        assert!(!crate::common::error::ERR_isError(written));
        out.extend_from_slice(&fse_buf[..written]);

        let safe = (content.len() as u32).clamp(1, 8);
        for rep in [safe, safe.saturating_sub(1).max(1), 1u32] {
            MEM_writeLE32(&mut word, rep);
            out.extend_from_slice(&word);
        }
        out.extend_from_slice(content);
        out
    }

    #[test]
    fn dict_method_and_contentType_discriminants_match_upstream() {
        // `ZSTD_dictLoadMethod_e` and `ZSTD_dictContentType_e` are
        // both part of the public advanced-API surface (consumed by
        // ZSTD_createCDict_advanced, ZSTD_CCtx_loadDictionary_advanced,
        // etc.). Upstream pins them at 0/1 and 0/1/2 respectively.
        // Accidental reordering would silently mis-route dict handling.
        assert_eq!(ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy as u32, 0);
        assert_eq!(ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef as u32, 1);
        assert_eq!(ZSTD_dictContentType_e::ZSTD_dct_auto as u32, 0);
        assert_eq!(ZSTD_dictContentType_e::ZSTD_dct_rawContent as u32, 1);
        assert_eq!(ZSTD_dictContentType_e::ZSTD_dct_fullDict as u32, 2);
    }

    #[test]
    fn estimateDDictSize_byCopy_vs_byRef() {
        let by_copy = ZSTD_estimateDDictSize(1024, ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy);
        let by_ref = ZSTD_estimateDDictSize(1024, ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef);
        assert_eq!(by_copy - by_ref, 1024);
        // Even a referenced dictionary needs workspace for the entropy tables.
        assert!(by_ref > core::mem::size_of::<ZSTD_DDict>());
    }

    #[test]
    fn getDictID_fromDict_returns_zero_for_raw_dict() {
        assert_eq!(ZSTD_getDictID_fromDict(b"no-magic-here"), 0);
        assert_eq!(ZSTD_getDictID_fromDict(&[1u8, 2, 3]), 0);
    }

    #[test]
    fn getDictID_fromDict_reads_id_after_magic() {
        use crate::common::mem::MEM_writeLE32;
        use crate::decompress::zstd_decompress::ZSTD_MAGIC_DICTIONARY;
        let mut buf = vec![0u8; 12];
        MEM_writeLE32(&mut buf[..4], ZSTD_MAGIC_DICTIONARY);
        MEM_writeLE32(&mut buf[4..8], 0xDEADBEEF);
        assert_eq!(ZSTD_getDictID_fromDict(&buf), 0xDEADBEEF);
    }

    #[test]
    fn getDictID_fromDDict_returns_preloaded_dict_id() {
        // Upstream `ZSTD_getDictID_fromDDict()` returns `ddict->dictID`.
        let ddict = ZSTD_DDict::raw_with_dict_id(0xDEAD_BEEF, b"raw-content");
        assert_eq!(ZSTD_getDictID_fromDDict(&ddict), 0xDEAD_BEEF);
    }

    #[test]
    fn create_raw_dict_exposes_content() {
        let dict_bytes = b"arbitrary-dict-content-that-isnt-a-real-dict";
        let ddict = ZSTD_createDDict(dict_bytes).expect("raw dict");
        assert_eq!(ZSTD_DDict_dictSize(&ddict), dict_bytes.len());
        assert_eq!(ZSTD_DDict_dictContent(&ddict), &dict_bytes[..]);
        // No magic prefix → dictID stays 0, entropy absent.
        assert_eq!(ZSTD_getDictID_fromDDict(&ddict), 0);
        assert_eq!(ddict.entropyPresent, 0);
    }

    #[test]
    fn initDDict_internal_reinitializes_existing_ddict() {
        let first = b"first-ddict-content";
        let second = b"second-ddict-content";
        let mut ddict = ZSTD_DDict::empty();

        assert_eq!(
            ZSTD_initDDict_internal(
                &mut ddict,
                first,
                ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
                ZSTD_dictContentType_e::ZSTD_dct_auto,
            ),
            0
        );
        assert_eq!(ZSTD_DDict_dictContent(&ddict), first);

        assert_eq!(
            ZSTD_initDDict_internal(
                &mut ddict,
                second,
                ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef,
                ZSTD_dictContentType_e::ZSTD_dct_rawContent,
            ),
            0
        );
        assert_eq!(ZSTD_DDict_dictContent(&ddict), second);
        assert_eq!(ZSTD_DDict_dictSize(&ddict), second.len());
        assert_eq!(
            ZSTD_sizeof_DDict(Some(&ddict)),
            ZSTD_estimateDDictSize(second.len(), ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef)
        );
    }

    #[test]
    fn create_too_short_dict_in_raw_mode_is_accepted() {
        // In `auto` mode a <8 byte buffer is accepted as pure content.
        let ddict = ZSTD_createDDict(&[1u8, 2, 3]).expect("short dict ok in auto");
        assert_eq!(ZSTD_DDict_dictSize(&ddict), 3);
    }

    #[test]
    fn create_full_dict_mode_rejects_short_input() {
        let rc = ZSTD_createDDict_advanced(
            &[1u8, 2, 3],
            ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
            ZSTD_dictContentType_e::ZSTD_dct_fullDict,
        );
        assert!(rc.is_none());
    }

    #[test]
    fn create_magic_prefix_dict_rejects_malformed_entropy_in_auto() {
        use crate::common::mem::MEM_writeLE32;
        use crate::decompress::zstd_decompress::{ZSTD_FRAMEIDSIZE, ZSTD_MAGIC_DICTIONARY};

        let mut dict = vec![0u8; 16];
        MEM_writeLE32(&mut dict[..4], ZSTD_MAGIC_DICTIONARY);
        MEM_writeLE32(
            &mut dict[ZSTD_FRAMEIDSIZE..ZSTD_FRAMEIDSIZE + 4],
            0xCAFEBABE,
        );
        assert!(ZSTD_createDDict(&dict).is_none());
    }

    #[test]
    fn loadEntropy_keeps_dictID_when_entropy_parse_fails() {
        use crate::common::mem::MEM_writeLE32;
        use crate::decompress::zstd_decompress::{ZSTD_FRAMEIDSIZE, ZSTD_MAGIC_DICTIONARY};

        let mut dict = vec![0u8; 16];
        MEM_writeLE32(&mut dict[..4], ZSTD_MAGIC_DICTIONARY);
        MEM_writeLE32(
            &mut dict[ZSTD_FRAMEIDSIZE..ZSTD_FRAMEIDSIZE + 4],
            0xCAFE_BABE,
        );

        let mut ddict = ZSTD_DDict::empty();
        let rc = ZSTD_initDDict_internal(
            &mut ddict,
            &dict,
            ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef,
            ZSTD_dictContentType_e::ZSTD_dct_auto,
        );

        assert!(crate::common::error::ERR_isError(rc));
        assert_eq!(ZSTD_getDictID_fromDDict(&ddict), 0xCAFE_BABE);
        assert_eq!(ddict.entropyPresent, 0);
    }

    #[test]
    fn create_full_dict_mode_loads_entropy_and_exposes_raw_content() {
        use crate::decompress::zstd_decompress_block::ZSTD_DCtx;

        let content = b"ddict-full-mode-content-for-entropy-loading ".repeat(3);
        let dict = build_minimal_zstd_dict(0xA5A5_1234, &content);
        let ddict = ZSTD_createDDict_advanced(
            &dict,
            ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
            ZSTD_dictContentType_e::ZSTD_dct_fullDict,
        )
        .expect("full dict");

        assert_eq!(ZSTD_getDictID_fromDDict(&ddict), 0xA5A5_1234);
        assert_eq!(ddict.entropyPresent, 1);
        assert_eq!(ZSTD_DDict_dictContent(&ddict), dict.as_slice());
        assert_eq!(ZSTD_DDict_dictSize(&ddict), dict.len());
        assert_eq!(ZSTD_DDict_originalContent(&ddict), dict.as_slice());
        assert_eq!(ZSTD_DDict_rawContent(&ddict), content.as_slice());

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_copyDDictParameters(&mut dctx, &ddict);
        let dict_start = ZSTD_DDict_dictContent(&ddict).as_ptr() as usize;
        let dict_end = dict_start + ZSTD_DDict_dictSize(&ddict);
        // S88: the header is excluded from match history.
        let content_start = dict_end - content.len();
        assert_eq!(dctx.prefixStart, Some(content_start));
        assert_eq!(dctx.virtualStart, Some(content_start));
        assert_eq!(dctx.dictEnd, Some(dict_end));
        assert_eq!(dctx.previousDstEnd, Some(dict_end));
        assert_eq!(dctx.dictID, 0xA5A5_1234);
        assert_eq!(dctx.stream_dict, content);
        assert_eq!(dctx.litEntropy, 1);
        assert_eq!(dctx.fseEntropy, 1);
        assert_eq!(dctx.ddict_rep, [8, 7, 1]);
    }

    #[test]
    fn by_reference_full_dict_keeps_preloaded_entropy_after_caller_mutates_header() {
        use crate::decompress::zstd_decompress_block::ZSTD_DCtx;

        let content = b"ddict-byref-stable-entropy-content ".repeat(3);
        let mut dict = build_minimal_zstd_dict(0xCAFE_1234, &content);
        let ddict = ZSTD_createDDict_advanced(
            &dict,
            ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef,
            ZSTD_dictContentType_e::ZSTD_dct_fullDict,
        )
        .expect("full by-ref dict");
        let entropy_size = ZSTD_DDict_rawContent(&ddict).as_ptr() as usize
            - ZSTD_DDict_dictContent(&ddict).as_ptr() as usize;
        assert!(entropy_size > 8);

        let original = dict.clone();
        dict[8] ^= 0xFF;

        let mut dctx = ZSTD_DCtx::new();
        ZSTD_copyDDictParameters(&mut dctx, &ddict);
        assert_eq!(dctx.dictID, 0xCAFE_1234);
        assert_eq!(dctx.litEntropy, 1);
        assert_eq!(dctx.fseEntropy, 1);
        assert_eq!(dctx.ddict_rep, [8, 7, 1]);
        // S88: the history is the content after the header.
        assert_eq!(dctx.stream_dict, original[entropy_size..]);
    }

    #[test]
    fn reset_releases_active_huffman_dictionary() {
        use crate::decompress::zstd_decompress::{
            ZSTD_DCtx_refDDict, ZSTD_DCtx_reset, ZSTD_DResetDirective, ZSTD_createDCtx,
            ZSTD_decompressBegin_usingDDict,
        };

        let bytes = build_minimal_zstd_dict(1234, b"prepared huffman table ".repeat(2).as_slice());
        let dict = ZSTD_createDDict(&bytes).unwrap();
        let weak = std::sync::Arc::downgrade(&dict.0);
        let mut dctx = ZSTD_createDCtx();
        assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &dict), 0);
        assert_eq!(ZSTD_decompressBegin_usingDDict(&mut dctx, &dict), 0);
        assert!(dctx.hufDict.is_some());
        let table = dict.huffman_table().unwrap().to_vec();
        drop(dict);

        // Upstream's session reset keeps the literal decoding state.
        assert_eq!(ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_session_only), 0);
        assert!(dctx.hufDict.is_none());
        assert_eq!(dctx.litEntropy, 1);
        assert_eq!(dctx.hufTable, table);
        let configured = dctx.ddict.clone().unwrap();
        assert_eq!(ZSTD_decompressBegin_usingDDict(&mut dctx, &configured), 0);
        drop(configured);
        assert_eq!(
            ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_session_and_parameters),
            0,
        );
        assert!(weak.upgrade().is_none());
    }

    /// S70 (upstream `fa7136c49`, fuzzer.c `FUZ_checkEmptyDDict`): an empty
    /// DDict, by copy or by reference, has NULL content (`None` here), so
    /// starting a frame with it leaves no history, and it is not "cold" for a
    /// fresh context (which picks the decoder, as upstream's traces show).
    #[test]
    fn S70_empty_ddict_has_no_history() {
        use crate::decompress::zstd_decompress::{
            ZSTD_createDCtx, ZSTD_decompressBegin_usingDDict, ZSTD_initStaticDDict,
        };
        let input = [0xA5u8; 16];
        for method in [ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy, ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef] {
            for dict in [&[][..], &input[..0]] {
                let auto = ZSTD_dictContentType_e::ZSTD_dct_auto;
                let heap = ZSTD_createDDict_advanced(dict, method, auto).unwrap();
                let size = ZSTD_estimateDDictSize(0, method);
                let mut storage = vec![0u8; size + 64];
                let off = storage.as_ptr().align_offset(64);
                let workspace = &mut storage[off..off + size];
                let staticDDict = ZSTD_initStaticDDict(workspace, dict, method, auto).unwrap();
                for ddict in [&*heap, &*staticDDict] {
                    assert!(ZSTD_DDict_dictContent(ddict).is_empty());
                    let mut dctx = ZSTD_createDCtx();
                    assert_eq!(ZSTD_decompressBegin_usingDDict(&mut dctx, ddict), 0);
                    assert_eq!(dctx.ddictIsCold, 0);
                    assert!(dctx.prefixStart.is_none() && dctx.virtualStart.is_none());
                    assert!(dctx.dictEnd.is_none() && dctx.previousDstEnd.is_none());
                    assert_eq!(ZSTD_copyDDictParameters(&mut dctx, ddict), 0);
                    assert!(dctx.dictEnd.is_none() && dctx.previousDstEnd.is_none());
                }
            }
        }
    }

    /// S15 (upstream `81c441487`): `ZSTD_DCtx_refDDict(dctx, NULL)` and a
    /// parameter reset free the DDict hash set, so no DDict referenced
    /// before is selected (or kept alive) afterwards.
    #[test]
    fn S15_refDDict_null_and_parameter_reset_drop_ddict_hash_set() {
        use crate::compress::zstd_compress::ZSTD_refMultipleDDicts_e;
        use crate::decompress::zstd_decompress::{
            ZSTD_DCtx_refDDict, ZSTD_DCtx_refDDict_internal, ZSTD_DCtx_reset,
            ZSTD_DCtx_setParameter, ZSTD_DResetDirective, ZSTD_createDCtx, ZSTD_dParameter,
        };

        let content = b"prepared huffman table ".repeat(2);
        for reset in [
            None,
            Some(ZSTD_DResetDirective::ZSTD_reset_parameters),
            Some(ZSTD_DResetDirective::ZSTD_reset_session_and_parameters),
        ] {
            let ddict = ZSTD_createDDict(&build_minimal_zstd_dict(1234, &content)).unwrap();
            let weak = std::sync::Arc::downgrade(&ddict.0);
            let mut dctx = ZSTD_createDCtx();
            let rmd = ZSTD_refMultipleDDicts_e::ZSTD_rmd_refMultipleDDicts as i32;
            assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_refMultipleDDicts, rmd), 0);
            assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &ddict), 0);
            assert!(dctx.ddictSet.is_some());
            match reset {
                None => assert_eq!(ZSTD_DCtx_refDDict_internal(&mut dctx, None), 0),
                Some(r) => assert_eq!(ZSTD_DCtx_reset(&mut dctx, r), 0),
            }
            assert!(dctx.ddictSet.is_none());
            assert!(dctx.ddict.is_none());
            drop(ddict);
            assert!(weak.upgrade().is_none());
        }

        // A session-only reset keeps the set.
        let ddict = ZSTD_createDDict(&build_minimal_zstd_dict(1234, &content)).unwrap();
        let mut dctx = ZSTD_createDCtx();
        assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_refMultipleDDicts, 1), 0);
        assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &ddict), 0);
        assert_eq!(ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_session_only), 0);
        assert!(dctx.ddictSet.is_some());
    }

    /// S42 (upstream `f8936f645`, `FUZ_mdict_testGrowth`): the 64-slot table
    /// grows when inserting entry 49, after reaching 75% load (the old
    /// expression grew it when inserting entry 17). Upstream counts the
    /// allocations; here the table size is inspected.
    #[test]
    fn S42_ddict_hash_set_grows_at_the_intended_load_factor() {
        use crate::decompress::zstd_decompress::{
            ZSTD_DCtx_refDDict, ZSTD_DCtx_setParameter, ZSTD_createDCtx, ZSTD_dParameter,
        };
        let mut dctx = ZSTD_createDCtx();
        assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_refMultipleDDicts, 1), 0);
        for i in 0..49u32 {
            let ddict = ZSTD_DDict::raw_with_dict_id(10000 + i, &[b'A' + (i % 26) as u8; 16]);
            assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &ddict), 0);
            let set = dctx.ddictSet.as_ref().unwrap();
            assert_eq!(set.ddictPtrTableSize, if i == 48 { 128 } else { 64 }, "entry {}", i + 1);
            assert_eq!(set.ddictPtrCount, i as usize + 1);
        }
    }

    /// S43, S44, S46 (upstream `91f8d02e4`, `b7ea60678`, `9eabb4c8c`): every
    /// way of clearing the set releases the context's handles of all its
    /// DDicts, including one already used for decoding; the set never keeps
    /// a selected DDict in the single-DDict state.
    #[test]
    fn S43_clearing_the_ddict_set_releases_every_handle() {
        use crate::decompress::zstd_decompress::{
            ZSTD_DCtx_loadDictionary, ZSTD_DCtx_refDDict, ZSTD_DCtx_refDDict_internal,
            ZSTD_DCtx_refPrefix, ZSTD_DCtx_reset, ZSTD_DCtx_setParameter, ZSTD_DResetDirective,
            ZSTD_createDCtx, ZSTD_dParameter, ZSTD_decompressDCtx,
        };
        let content = b"prepared huffman table ".repeat(2);
        for mode in 0..6 {
            let a = ZSTD_createDDict(&build_minimal_zstd_dict(1111, &content)).unwrap();
            let raw = ZSTD_createDDict(b"raw dictionary content").unwrap();
            let weak = [std::sync::Arc::downgrade(&a.0), std::sync::Arc::downgrade(&raw.0)];
            let mut dctx = ZSTD_createDCtx();
            assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_refMultipleDDicts, 1), 0);
            assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &a), 0);
            assert_eq!(ZSTD_DCtx_refDDict(&mut dctx, &raw), 0);
            assert!(dctx.ddict.is_none());
            // An ID-less frame: decoded with `raw` from the set.
            let frame = [0x28, 0xb5, 0x2f, 0xfd, 0x20, 0, 1, 0, 0];
            assert_eq!(ZSTD_decompressDCtx(&mut dctx, &mut [], &frame), 0);
            assert!(dctx.ddict.is_none());
            match mode {
                0 => assert_eq!(ZSTD_DCtx_reset(&mut dctx, ZSTD_DResetDirective::ZSTD_reset_parameters), 0),
                1 => assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, &[]), 0),
                2 => assert_eq!(ZSTD_DCtx_loadDictionary(&mut dctx, b"local dictionary"), 0),
                3 => assert_eq!(ZSTD_DCtx_refPrefix(&mut dctx, b"prefix"), 0),
                4 => assert_eq!(ZSTD_DCtx_refDDict_internal(&mut dctx, None), 0),
                _ => assert_eq!(ZSTD_DCtx_setParameter(&mut dctx, ZSTD_dParameter::ZSTD_d_refMultipleDDicts, 0), 0),
            }
            assert!(dctx.ddictSet.is_none(), "mode {mode}");
            drop((a, raw));
            // `hufDict` (the literal decoder's reference) still holds no
            // set DDict: `raw` has no entropy tables, `a` was never used.
            assert!(weak.iter().all(|w| w.upgrade().is_none()), "mode {mode}");
        }
    }

    #[test]
    fn sizeof_ddict_accounts_for_buffer() {
        let ddict = ZSTD_createDDict(b"abcdefghij").expect("ok");
        let sz = ZSTD_sizeof_DDict(Some(&ddict));
        assert!(sz >= core::mem::size_of::<ZSTD_DDict>() + 10);
        let by_ref = ZSTD_createDDict_byReference(b"abcdefghij").expect("ok");
        assert_eq!(
            ZSTD_sizeof_DDict(Some(&by_ref)),
            ZSTD_estimateDDictSize(10, ZSTD_dictLoadMethod_e::ZSTD_dlm_byRef)
        );
        assert_eq!(ZSTD_sizeof_DDict(None), 0);
    }
}
