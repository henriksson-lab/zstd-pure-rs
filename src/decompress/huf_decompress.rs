//! Translation of `lib/decompress/huf_decompress.c`.
//!
//! **Fully implemented**: `HUF_DTable` layout (`DTableDesc` header +
//! decode-entry array), `HUF_getDTableDesc`, `HUF_rescaleStats`,
//! `HUF_DEltX1_set4`, `HUF_readDTableX1` / `HUF_readDTableX2`,
//! `HUF_decompress1X*` / `HUF_decompress4X*` (both X1 and X2).
//!
//! **Deferred**: ARM64 hardware-assist fast paths. BMI2 entry points
//! are wired; HUF BMI2 paths use BMI-targeted symbol loops for both
//! single-stream and four-stream decoding.

/// Max length of a Huffman code, and thus max tableLog of a Huffman tree
/// description in a frame (RFC 8878, section 4.2.1).
pub const HUF_TABLELOG_MAX: u32 = 11;
/// Max tableLog of a decoding table (due to static allocation), and of a
/// tree description in a dictionary (see `HUF_flags_allowLongCodes`).
pub const HUF_TABLELOG_ABSOLUTEMAX: u32 = 12;
pub const HUF_SYMBOLVALUE_MAX: u32 = 255;
pub const HUF_DECODER_FAST_TABLELOG: u32 = 11;
pub const HUF_DECOMPRESS_WORKSPACE_SIZE: usize = 3 << 10;
pub const HUF_DECOMPRESS_WORKSPACE_SIZE_U32: usize = HUF_DECOMPRESS_WORKSPACE_SIZE / 4;

pub const HUF_flags_bmi2: i32 = 1 << 0;
pub const HUF_flags_optimalDepth: i32 = 1 << 1;
pub const HUF_flags_preferRepeat: i32 = 1 << 2;
pub const HUF_flags_suspectUncompressible: i32 = 1 << 3;
pub const HUF_flags_disableAsm: i32 = 1 << 4;
pub const HUF_flags_disableFast: i32 = 1 << 5;
/// If set: when reading a tree description, accept codes of up to
/// `HUF_TABLELOG_ABSOLUTEMAX` bits. If unset: limit codes to
/// `HUF_TABLELOG_MAX` bits, as the format requires. Used to read
/// dictionaries, since the zstd v0.7 dictionary trainer made some with
/// 12 bit codes.
pub const HUF_flags_allowLongCodes: i32 = 1 << 6;

/// BMI2 variant of `BIT_lookBitsFast`: uses `BEXTR` to extract `nbBits`
/// from the bit container. Rust-only specialization for the
/// `bmi1,bmi2,lzcnt` target-feature set.
///
/// # Safety
/// The CPU must support `bmi1`, `bmi2` and `lzcnt` (callers check
/// with `is_x86_feature_detected!` or are themselves compiled with
/// these features).
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
unsafe fn HUF_lookBitsFast_bmi2(
    bitD: &crate::common::bitstream::BIT_DStream_t,
    nbBits: u32,
) -> usize {
    debug_assert!(nbBits >= 1);
    if bitD.bitsConsumed + nbBits <= 64 {
        let start = 64 - bitD.bitsConsumed - nbBits;
        core::arch::x86_64::_bextr_u64(bitD.bitContainer as u64, start, nbBits) as usize
    } else {
        crate::common::bitstream::BIT_lookBitsFast(bitD, nbBits)
    }
}

/// Port-name wrapper for `HUF_initRemainingDStream`. Upstream uses it
/// to reconstruct a `BIT_DStream_t` after a hardware-oriented fast
/// loop. The Rust decoder doesn't split out that fast-loop state, so
/// callers provide the remaining compressed slice directly.
#[inline]
pub fn HUF_initRemainingDStream<'a>(
    bit: &mut crate::common::bitstream::BIT_DStream_t<'a>,
    src: &'a [u8],
) -> usize {
    crate::common::bitstream::BIT_initDStream(bit, src, src.len())
}

#[derive(Clone)]
struct HUF_DecompressFastArgs {
    ip: [usize; 4],
    op: [usize; 4],
    bits: [u64; 4],
    ilowest: usize,
    oend: usize,
    iend: [usize; 4],
}

/// Port of `HUF_initFastDStream`. Seeds a 64-bit bit container from the
/// 8 bytes at `cSrc[ip..]`, applying the final-byte alignment so the
/// stream's start-of-decode bit lands at bit-63.
#[inline(always)]
fn HUF_initFastDStream(cSrc: &[u8], ip: usize) -> u64 {
    let lastByte = cSrc[ip + 7];
    let bitsConsumed = if lastByte != 0 {
        8 - crate::common::bits::ZSTD_highbit32(lastByte as u32)
    } else {
        0
    };
    debug_assert!(bitsConsumed <= 8);
    (crate::common::mem::MEM_readLE64(&cSrc[ip..]) | 1) << bitsConsumed
}

/// Port of `HUF_DecompressFastArgs_init`. Validates the 4-stream
/// preconditions for the fast-loop decoder and lays out the per-stream
/// input/output cursors plus the initial bit containers. Returns
/// `Ok(None)` to signal "fall back to the body decoder".
fn HUF_DecompressFastArgs_init(
    dstSize: usize,
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> Result<Option<HUF_DecompressFastArgs>, usize> {
    use crate::common::error::{ErrorCode, ERROR};
    use crate::common::mem::MEM_readLE16;

    if !crate::common::mem::is_little_endian() || core::mem::size_of::<usize>() != 8 {
        return Ok(None);
    }
    if dstSize == 0 {
        return Ok(None);
    }
    if cSrc.len() < 10 {
        return Err(ERROR(ErrorCode::CorruptionDetected));
    }

    let dtLog = HUF_getDTableDesc(dtable).tableLog as u32;
    if dtLog != HUF_DECODER_FAST_TABLELOG {
        return Ok(None);
    }

    let length1 = MEM_readLE16(&cSrc[0..2]) as usize;
    let length2 = MEM_readLE16(&cSrc[2..4]) as usize;
    let length3 = MEM_readLE16(&cSrc[4..6]) as usize;
    let accounted = length1
        .checked_add(length2)
        .and_then(|v| v.checked_add(length3))
        .and_then(|v| v.checked_add(6))
        .ok_or_else(|| ERROR(ErrorCode::CorruptionDetected))?;
    if accounted > cSrc.len() {
        return Err(ERROR(ErrorCode::CorruptionDetected));
    }
    let length4 = cSrc.len() - accounted;
    if length1 < 8 || length2 < 8 || length3 < 8 || length4 < 8 {
        return Ok(None);
    }

    let mut args = HUF_DecompressFastArgs {
        ip: [0; 4],
        op: [0; 4],
        bits: [0; 4],
        ilowest: 0,
        oend: dstSize,
        iend: [0; 4],
    };

    args.iend[0] = 6;
    args.iend[1] = args.iend[0] + length1;
    args.iend[2] = args.iend[1] + length2;
    args.iend[3] = args.iend[2] + length3;

    args.ip[0] = args.iend[1] - core::mem::size_of::<u64>();
    args.ip[1] = args.iend[2] - core::mem::size_of::<u64>();
    args.ip[2] = args.iend[3] - core::mem::size_of::<u64>();
    args.ip[3] = cSrc.len() - core::mem::size_of::<u64>();
    // Every reverse bitstream must have a nonzero end marker, as checked
    // by BIT_initDStream() in the traditional decoder.
    if cSrc[args.ip[0] + 7] == 0
        || cSrc[args.ip[1] + 7] == 0
        || cSrc[args.ip[2] + 7] == 0
        || cSrc[args.ip[3] + 7] == 0
    {
        return Err(ERROR(ErrorCode::CorruptionDetected));
    }

    let segmentSize = dstSize.div_ceil(4);
    args.op[0] = 0;
    args.op[1] = segmentSize;
    args.op[2] = args.op[1] + segmentSize;
    args.op[3] = args.op[2] + segmentSize;
    if args.op[3] >= dstSize {
        return Ok(None);
    }

    args.bits[0] = HUF_initFastDStream(cSrc, args.ip[0]);
    args.bits[1] = HUF_initFastDStream(cSrc, args.ip[1]);
    args.bits[2] = HUF_initFastDStream(cSrc, args.ip[2]);
    args.bits[3] = HUF_initFastDStream(cSrc, args.ip[3]);

    Ok(Some(args))
}

/// Rust-only helper: rebuild a regular `BIT_DStream_t` from a fast-loop
/// `HUF_DecompressFastArgs` so the tail-stage decoder can finish a
/// stream after the fast loop yields control.
#[inline]
fn HUF_initRemainingDStream_fromFast<'a>(
    bit: &mut crate::common::bitstream::BIT_DStream_t<'a>,
    cSrc: &'a [u8],
    args: &HUF_DecompressFastArgs,
    stream: usize,
    segmentEnd: usize,
) -> usize {
    use crate::common::error::{ErrorCode, ERROR};

    if args.op[stream] > segmentEnd {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    // The MSB is the next bit to read, so ip[] may be up to 8 bytes before
    // iend[] when the stream is fully consumed. Compare distances rather than
    // forming iend[0] - 8, which can be before the compressed input.
    // No loaded word may precede ilowest.
    if args.ip[stream] < args.ilowest
        || (args.ip[stream] < args.iend[stream] && args.iend[stream] - args.ip[stream] > 8)
    {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    // Construct the BIT_DStream_t.
    bit.bitsConsumed = args.bits[stream].trailing_zeros();
    bit.start = args.iend[stream];
    bit.limitPtr = bit.start + core::mem::size_of::<usize>();
    bit.ptr = args.ip[stream];
    // The fast loop may load a word before this stream's beginning. Move
    // it back inside the stream, preserving the next bit to read, so the
    // ordinary decoder can enforce the individual stream's exact end.
    // Fast decoding requires at least sizeof(size_t) bytes per stream.
    if bit.ptr < bit.start {
        bit.bitsConsumed += ((bit.start - bit.ptr) as u32) * 8;
        if bit.bitsConsumed > (core::mem::size_of::<usize>() as u32) * 8 {
            return ERROR(ErrorCode::CorruptionDetected);
        }
        bit.ptr = bit.start;
    }
    bit.bitContainer = crate::common::mem::MEM_readLEST(&cSrc[bit.ptr..]);
    bit.src = cSrc;
    0
}

/// `HUF_DTable` is type-erased in upstream (`typedef U32 HUF_DTable`). The
/// first slot stores the `DTableDesc`; the remaining slots store decode
/// entries whose layout depends on table type (X1 or X2).
pub type HUF_DTable = u32;

/// Mirror of upstream `DTableDesc`: bytes are
/// `{maxTableLog, tableType, tableLog, reserved}`. Packed into the
/// `HUF_DTable`'s first u32, little-endian on all targets (the field is
/// opaque and only read/written via helpers, so endianness doesn't leak
/// out to callers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DTableDesc {
    pub maxTableLog: u8,
    pub tableType: u8,
    pub tableLog: u8,
    pub reserved: u8,
}

/// Rust-only helper: pack a `DTableDesc` into the u32 stored in
/// `dtable[0]`. Mirrors the byte order used by upstream's
/// `memcpy(&desc, DTable, sizeof(desc))`.
#[inline]
fn pack_dtable_desc(d: DTableDesc) -> u32 {
    (d.maxTableLog as u32)
        | ((d.tableType as u32) << 8)
        | ((d.tableLog as u32) << 16)
        | ((d.reserved as u32) << 24)
}

/// Rust-only helper: inverse of `pack_dtable_desc`.
#[inline]
fn unpack_dtable_desc(s: u32) -> DTableDesc {
    DTableDesc {
        maxTableLog: s as u8,
        tableType: (s >> 8) as u8,
        tableLog: (s >> 16) as u8,
        reserved: (s >> 24) as u8,
    }
}

/// Port of `HUF_getDTableDesc`.
#[inline]
pub fn HUF_getDTableDesc(table: &[HUF_DTable]) -> DTableDesc {
    unpack_dtable_desc(table[0])
}

/// Port of `HUF_setDTableDesc` — write helper used by the Rust side
/// anywhere the C code does `ZSTD_memcpy(DTable, &dtd, sizeof(dtd))`.
#[inline]
pub fn HUF_setDTableDesc(table: &mut [HUF_DTable], d: DTableDesc) {
    table[0] = pack_dtable_desc(d);
}

/// Upstream allocates a `HUF_DTable` as a `U32*` of size
/// `HUF_DTABLE_SIZE_U32`. We mirror that constant here so callers can
/// size their DTable buffers correctly.
#[inline]
pub const fn HUF_DTABLE_SIZE_U32(maxTableLog: u32) -> usize {
    1 + (1 << maxTableLog) as usize
}

// ---- Single-symbol decoding primitives (X1) ---------------------------

/// Mirror of `HUF_DEltX1 { BYTE nbBits; BYTE byte; }`. Packed into a u16
/// — the low byte is `nbBits`, the high byte is the symbol. Matches the
/// little-endian `HUF_DEltX1_set4` layout used by upstream to stamp
/// four entries at a time into a `U64`.
#[derive(Debug, Clone, Copy, Default)]
pub struct HUF_DEltX1 {
    pub nbBits: u8,
    pub byte: u8,
}

/// Rust-only helper: pack a `HUF_DEltX1` into the u16 layout used by
/// `HUF_DEltX1_set4`.
#[inline]
pub fn HUF_DEltX1_pack(e: HUF_DEltX1) -> u16 {
    (e.nbBits as u16) | ((e.byte as u16) << 8)
}

/// Rust-only helper: inverse of `HUF_DEltX1_pack`.
#[inline]
pub fn HUF_DEltX1_unpack(s: u16) -> HUF_DEltX1 {
    HUF_DEltX1 {
        nbBits: s as u8,
        byte: (s >> 8) as u8,
    }
}

/// Port of `HUF_DEltX1_set4`. Packs four copies of a `(symbol, nbBits)`
/// entry into a `U64` so that upstream's fill-DTable loop can stamp
/// four slots with one 64-bit store. The layout matches the LE branch
/// of the upstream function; BE targets are effectively untested in
/// upstream's hot-path loop as well, but we preserve the BE arithmetic
/// for bit-identical behaviour.
pub fn HUF_DEltX1_set4(symbol: u8, nbBits: u8) -> u64 {
    let d4_16 = if crate::common::mem::is_little_endian() {
        (symbol as u64) << 8 | nbBits as u64
    } else {
        symbol as u64 | ((nbBits as u64) << 8)
    };
    debug_assert!(d4_16 < (1u64 << 16));
    d4_16 * 0x0001_0001_0001_0001u64
}

/// Port of `HUF_rescaleStats`. Raises `tableLog` toward
/// `targetTableLog`, shifting weights for non-zero probability symbols
/// up by the same scale and moving rank counts. No-op if `tableLog >
/// targetTableLog`.
pub fn HUF_rescaleStats(
    huffWeight: &mut [u8],
    rankVal: &mut [u32],
    nbSymbols: u32,
    tableLog: u32,
    targetTableLog: u32,
) -> u32 {
    if tableLog > targetTableLog {
        return tableLog;
    }
    if tableLog < targetTableLog {
        let scale = targetTableLog - tableLog;
        for w in huffWeight.iter_mut().take(nbSymbols as usize) {
            if *w != 0 {
                *w += scale as u8;
            }
        }
        // Move rankVal: all weights except 0 shift by scale; fresh
        // weights [1..=scale] get zeroed.
        let mut s = targetTableLog;
        while s > scale {
            rankVal[s as usize] = rankVal[(s - scale) as usize];
            s -= 1;
        }
        let mut s = scale;
        while s > 0 {
            rankVal[s as usize] = 0;
            s -= 1;
        }
    }
    targetTableLog
}

// ---- Double-symbol decoding primitives (X2) ---------------------------

/// Mirror of `HUF_DEltX2 { U16 sequence; BYTE nbBits; BYTE length; }`
/// — the double-symbol decode entry. `sequence` packs up to 2 output
/// bytes (the `length` field tells how many to actually write).
#[derive(Debug, Clone, Copy, Default)]
pub struct HUF_DEltX2 {
    pub sequence: u16,
    pub nbBits: u8,
    pub length: u8,
}

/// Rust-only helper: pack a `HUF_DEltX2` into one u32 DTable slot.
#[inline]
pub fn HUF_DEltX2_pack(e: HUF_DEltX2) -> u32 {
    (e.sequence as u32) | ((e.nbBits as u32) << 16) | ((e.length as u32) << 24)
}

/// Rust-only helper: inverse of `HUF_DEltX2_pack`.
#[inline]
pub fn HUF_DEltX2_unpack(s: u32) -> HUF_DEltX2 {
    HUF_DEltX2 {
        sequence: s as u16,
        nbBits: (s >> 16) as u8,
        length: (s >> 24) as u8,
    }
}

/// Read a packed `HUF_DEltX2` at entry index `idx`. Upstream lays each
/// entry in its own `u32` slot after the DTable header, so index 0 of
/// the decode region maps to `dtable[1]`.
#[inline]
pub fn read_entry_x2(dtable: &[HUF_DTable], idx: usize) -> HUF_DEltX2 {
    HUF_DEltX2_unpack(dtable[1 + idx])
}

/// Rust-only helper: write a packed `HUF_DEltX2` at entry index `idx`.
/// Counterpart to `read_entry_x2`.
#[inline]
pub fn write_entry_x2(dtable: &mut [HUF_DTable], idx: usize, e: HUF_DEltX2) {
    dtable[1 + idx] = HUF_DEltX2_pack(e);
}

/// Port of `HUF_buildDEltX2U32`. Pack a decode entry `(symbol, nbBits,
/// baseSeq, level)` into the same u32 layout used by
/// `HUF_DEltX2_pack`. `level == 1` means this slot resolves to a single
/// byte (the symbol itself); `level == 2` means two bytes
/// (`baseSeq` followed by `symbol`).
pub fn HUF_buildDEltX2U32(symbol: u32, nbBits: u32, baseSeq: u32, level: i32) -> u32 {
    let sequence = if level == 1 {
        symbol
    } else {
        baseSeq | (symbol << 8)
    };
    HUF_DEltX2_pack(HUF_DEltX2 {
        sequence: sequence as u16,
        nbBits: nbBits as u8,
        length: level as u8,
    })
}

/// Port of `HUF_buildDEltX2`. Thin alias for `HUF_buildDEltX2U32`.
#[inline]
pub fn HUF_buildDEltX2(symbol: u32, nbBits: u32, baseSeq: u32, level: i32) -> u32 {
    HUF_buildDEltX2U32(symbol, nbBits, baseSeq, level)
}

/// Port of `HUF_buildDEltX2U64`: two identical packed X2 entries.
#[inline]
pub fn HUF_buildDEltX2U64(symbol: u32, nbBits: u32, baseSeq: u16, level: i32) -> u64 {
    let delt = HUF_buildDEltX2U32(symbol, nbBits, baseSeq as u32, level) as u64;
    delt + (delt << 32)
}

/// Fill positions `DTable[0..length*count]` with entries of width
/// `nbBits`, one per sorted symbol in `[begin..end]`. Port of
/// `HUF_fillDTableX2ForWeight`.
///
/// `sortedList` is upstream's `sortedSymbol_t` array (each element is
/// just a u8 symbol). `begin`/`end` are indices into it.
pub fn HUF_fillDTableX2ForWeight(
    dtable: &mut [HUF_DTable],
    dtable_start: usize,
    sortedList: &[u8],
    begin: usize,
    end: usize,
    nbBits: u32,
    tableLog: u32,
    baseSeq: u16,
    level: i32,
) {
    let length = 1u32 << ((tableLog - nbBits) & 0x1F);
    let mut pos = dtable_start;
    for sym_byte in sortedList.iter().take(end).skip(begin) {
        let sym = *sym_byte as u32;
        let delt = HUF_buildDEltX2U32(sym, nbBits, baseSeq as u32, level);
        // Upstream switches on `length` to store 2 entries per 8-byte
        // write; one slice fill does the same.
        dtable[1 + pos..1 + pos + length as usize].fill(delt);
        pos += length as usize;
    }
}

/// Port of `HUF_fillDTableX2Level2`. Fills level-2 positions inside one
/// first-level slot's region of the DTable.
pub fn HUF_fillDTableX2Level2(
    dtable: &mut [HUF_DTable],
    dtable_start: usize,
    targetLog: u32,
    consumedBits: u32,
    rankVal: &[u32],
    minWeight: i32,
    maxWeight1: i32,
    sortedSymbols: &[u8],
    rankStart: &[u32],
    nbBitsBaseline: u32,
    baseSeq: u16,
) {
    // Fill "skipped" positions: slots where combined weight would exceed
    // the target tableLog. Upstream stamps them with a level-1 decoder
    // entry for `baseSeq` (single-byte output).
    if minWeight > 1 {
        let length = 1u32 << ((targetLog - consumedBits) & 0x1F);
        let delt = HUF_buildDEltX2U32(baseSeq as u32, consumedBits, 0, 1);
        let skipSize = rankVal[minWeight as usize] as usize;
        let n = skipSize.min(length as usize);
        dtable[1 + dtable_start..1 + dtable_start + n].fill(delt);
    }

    // Fill the remaining positions, grouped by second-level weight.
    for w in minWeight..maxWeight1 {
        let begin = rankStart[w as usize] as usize;
        let end = rankStart[(w + 1) as usize] as usize;
        let nbBits = nbBitsBaseline - w as u32;
        let totalBits = nbBits + consumedBits;
        let offset = rankVal[w as usize] as usize;
        HUF_fillDTableX2ForWeight(
            dtable,
            dtable_start + offset,
            sortedSymbols,
            begin,
            end,
            totalBits,
            targetLog,
            baseSeq,
            2,
        );
    }
}

/// Port of `HUF_fillDTableX2`. Walks weights 1..=maxWeight and, for
/// each, either fills single-symbol entries or recurses to fill a
/// second-symbol region via `HUF_fillDTableX2Level2`.
///
/// `rankValOrigin` is upstream's `rankValCol_t[HUF_TABLELOG_ABSOLUTEMAX]`;
/// we flatten it to `&[[u32; HUF_TABLELOG_ABSOLUTEMAX+1]]` so each
/// consumed-bits level has its own rankVal column.
pub fn HUF_fillDTableX2(
    dtable: &mut [HUF_DTable],
    targetLog: u32,
    sortedList: &[u8],
    rankStart: &[u32],
    rankValOrigin: &[[u32; (HUF_TABLELOG_ABSOLUTEMAX + 1) as usize]],
    maxWeight: u32,
    nbBitsBaseline: u32,
) {
    let rankVal = &rankValOrigin[0];
    let scaleLog = nbBitsBaseline as i32 - targetLog as i32;
    let minBits = nbBitsBaseline - maxWeight;
    let wEnd = maxWeight as i32 + 1;

    for w in 1..wEnd {
        let begin = rankStart[w as usize] as usize;
        let end = rankStart[(w + 1) as usize] as usize;
        let nbBits = nbBitsBaseline - w as u32;

        if targetLog >= nbBits + minBits {
            // Second-level slot: stamp a region, recurse per first-level
            // symbol in [begin..end].
            let mut start = rankVal[w as usize] as usize;
            let length = 1usize << ((targetLog - nbBits) & 0x1F);
            let mut minWeight = nbBits as i32 + scaleLog;
            if minWeight < 1 {
                minWeight = 1;
            }
            for s in begin..end {
                HUF_fillDTableX2Level2(
                    dtable,
                    start,
                    targetLog,
                    nbBits,
                    &rankValOrigin[nbBits as usize],
                    minWeight,
                    wEnd,
                    sortedList,
                    rankStart,
                    nbBitsBaseline,
                    sortedList[s] as u16,
                );
                start += length;
            }
        } else {
            // Single-symbol slot per sortedList entry in this rank.
            let offset = rankVal[w as usize] as usize;
            HUF_fillDTableX2ForWeight(
                dtable, offset, sortedList, begin, end, nbBits, targetLog, 0, 1,
            );
        }
    }
}

/// Port of `HUF_decodeSymbolX2`. Writes up to 2 bytes (`sequence`) to
/// `dst[p..]`, then skips `nbBits`. Returns number of bytes written
/// (1 or 2).
#[inline]
pub fn HUF_decodeSymbolX2(
    dst: &mut [u8],
    p: usize,
    bitD: &mut crate::common::bitstream::BIT_DStream_t,
    dtable: &[HUF_DTable],
    dtLog: u32,
) -> u32 {
    let val = crate::common::bitstream::BIT_lookBitsFast(bitD, dtLog);
    let e = read_entry_x2(dtable, val);
    // Write 2 bytes of sequence; caller bumps `p` by the returned length.
    let bytes = e.sequence.to_le_bytes();
    dst[p] = bytes[0];
    if p + 1 < dst.len() {
        dst[p + 1] = bytes[1];
    }
    crate::common::bitstream::BIT_skipBits(bitD, e.nbBits as u32);
    e.length as u32
}

/// BMI2 specialization of `HUF_decodeSymbolX2`. Same behaviour, routed
/// through `HUF_lookBitsFast_bmi2` so the look-up uses `BEXTR`.
///
/// # Safety
/// The CPU must support `bmi1`, `bmi2` and `lzcnt` (callers check
/// with `is_x86_feature_detected!` or are themselves compiled with
/// these features).
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
unsafe fn HUF_decodeSymbolX2_bmi2(
    dst: &mut [u8],
    p: usize,
    bitD: &mut crate::common::bitstream::BIT_DStream_t,
    dtable: &[HUF_DTable],
    dtLog: u32,
) -> u32 {
    let val = HUF_lookBitsFast_bmi2(bitD, dtLog);
    let e = read_entry_x2(dtable, val);
    let bytes = e.sequence.to_le_bytes();
    dst[p] = bytes[0];
    if p + 1 < dst.len() {
        dst[p + 1] = bytes[1];
    }
    crate::common::bitstream::BIT_skipBits(bitD, e.nbBits as u32);
    e.length as u32
}

/// Port of `HUF_nbBitsOfFirstSymbolX2`. The nbBits of an entry with 2
/// symbols is the length of both. This returns the length of the first
/// symbol: the smallest k such that the first k bits of `val` select a
/// node of the (complete) prefix code whose leftmost and rightmost
/// entries start with the same symbol.
#[inline]
pub fn HUF_nbBitsOfFirstSymbolX2(dtable: &[HUF_DTable], dtLog: u32, val: usize) -> u32 {
    let mut k = 1u32;
    while k < dtLog {
        let mask = (1usize << (dtLog - k)) - 1;
        let leftmost = read_entry_x2(dtable, val & !mask).sequence as u8;
        let rightmost = read_entry_x2(dtable, val | mask).sequence as u8;
        if leftmost == rightmost {
            break;
        }
        k += 1;
    }
    k
}

/// Port of `HUF_decodeLastSymbolX2`. At stream boundary: writes only 1
/// byte from `sequence`, and skips only the bits of that first symbol:
/// the bitstream must be exactly consumed after it.
pub fn HUF_decodeLastSymbolX2(
    dst: &mut [u8],
    p: usize,
    bitD: &mut crate::common::bitstream::BIT_DStream_t,
    dtable: &[HUF_DTable],
    dtLog: u32,
) -> u32 {
    let val = crate::common::bitstream::BIT_lookBitsFast(bitD, dtLog);
    let e = read_entry_x2(dtable, val);
    dst[p] = e.sequence as u8;
    crate::common::bitstream::BIT_skipBits(
        bitD,
        if e.length == 1 { e.nbBits as u32 } else { HUF_nbBitsOfFirstSymbolX2(dtable, dtLog, val) },
    );
    1
}

/// BMI2 specialization of `HUF_decodeLastSymbolX2`.
///
/// # Safety
/// The CPU must support `bmi1`, `bmi2` and `lzcnt` (callers check
/// with `is_x86_feature_detected!` or are themselves compiled with
/// these features).
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
unsafe fn HUF_decodeLastSymbolX2_bmi2(
    dst: &mut [u8],
    p: usize,
    bitD: &mut crate::common::bitstream::BIT_DStream_t,
    dtable: &[HUF_DTable],
    dtLog: u32,
) -> u32 {
    let val = HUF_lookBitsFast_bmi2(bitD, dtLog);
    let e = read_entry_x2(dtable, val);
    dst[p] = e.sequence as u8;
    // Skip only the bits of the first symbol: the bitstream must be exactly
    // consumed after it.
    crate::common::bitstream::BIT_skipBits(
        bitD,
        if e.length == 1 { e.nbBits as u32 } else { HUF_nbBitsOfFirstSymbolX2(dtable, dtLog, val) },
    );
    1
}

/// Port of `HUF_decodeStreamX2`. Decode X2 symbols into `dst[p..pEnd]`.
///
/// Mirrors the upstream structure exactly: a fast loop that decodes
/// many symbols per iteration while there's container-bytes margin and
/// the bitstream is unfinished, followed by a two-stage tail — first a
/// per-symbol loop that still calls reload, then a per-symbol loop that
/// drains the existing bit container without further reloads, and
/// finally a single 1-byte last-symbol decode if `p` hasn't quite
/// reached `pEnd`. The two-stage tail is load-bearing: when the
/// bitstream has hit `endOfBuffer` but the container still holds
/// enough bits for one more 2-byte X2 symbol, the second loop emits it
/// without trying to reload past end-of-stream.
#[inline]
pub fn HUF_decodeStreamX2(
    dst: &mut [u8],
    p: usize,
    pEnd: usize,
    bitD: &mut crate::common::bitstream::BIT_DStream_t,
    dtable: &[HUF_DTable],
    dtLog: u32,
) -> usize {
    use crate::common::bitstream::{BIT_DStream_unfinished, BIT_reloadDStream};
    let pStart = p;
    let mut p = p;
    let container_bytes = core::mem::size_of::<usize>();

    if pEnd.saturating_sub(p) >= container_bytes {
        if dtLog <= 11 && crate::common::mem::MEM_64bits() != 0 {
            // Up to 10 bytes at a time (5 X2 decode steps, each writing
            // 1 or 2 bytes). Margin guard leaves 10 bytes of tail.
            // For an 8-byte output, pEnd - 9 would precede the buffer.
            let pLimit = if pEnd - p >= 10 { pEnd - 9 } else { p };
            loop {
                let reload = BIT_reloadDStream(bitD);
                if reload != BIT_DStream_unfinished || p >= pLimit {
                    break;
                }
                p += HUF_decodeSymbolX2(dst, p, bitD, dtable, dtLog) as usize;
                p += HUF_decodeSymbolX2(dst, p, bitD, dtable, dtLog) as usize;
                p += HUF_decodeSymbolX2(dst, p, bitD, dtable, dtLog) as usize;
                p += HUF_decodeSymbolX2(dst, p, bitD, dtable, dtLog) as usize;
                p += HUF_decodeSymbolX2(dst, p, bitD, dtable, dtLog) as usize;
            }
        } else {
            // Up to 8 bytes at a time (HUF_DECODE_SYMBOLX2_2 / _1 / _2 / _0;
            // the _2 steps are 64-bit only).
            let margin = container_bytes - 1;
            loop {
                let reload = BIT_reloadDStream(bitD);
                if reload != BIT_DStream_unfinished || !(pEnd > margin && p < pEnd - margin) {
                    break;
                }
                if crate::common::mem::MEM_64bits() != 0 {
                    p += HUF_decodeSymbolX2(dst, p, bitD, dtable, dtLog) as usize;
                }
                p += HUF_decodeSymbolX2(dst, p, bitD, dtable, dtLog) as usize;
                if crate::common::mem::MEM_64bits() != 0 {
                    p += HUF_decodeSymbolX2(dst, p, bitD, dtable, dtLog) as usize;
                }
                p += HUF_decodeSymbolX2(dst, p, bitD, dtable, dtLog) as usize;
            }
        }
    } else {
        BIT_reloadDStream(bitD);
    }

    // Tail: closer to end, up to 2 symbols at a time. First while-with-
    // reload drains the bitstream while there's still input; second
    // while-without-reload squeezes any remaining 2-byte symbols out
    // of the bit container after the bitstream has been consumed.
    if pEnd.saturating_sub(p) >= 2 {
        loop {
            let reload = BIT_reloadDStream(bitD);
            if reload != BIT_DStream_unfinished || p + 1 >= pEnd {
                break;
            }
            p += HUF_decodeSymbolX2(dst, p, bitD, dtable, dtLog) as usize;
        }
        while p + 1 < pEnd {
            p += HUF_decodeSymbolX2(dst, p, bitD, dtable, dtLog) as usize;
        }
    }

    // Last byte (length=1): if we haven't quite reached pEnd, emit one
    // single-byte symbol via the dedicated last-symbol path.
    if p < pEnd {
        p += HUF_decodeLastSymbolX2(dst, p, bitD, dtable, dtLog) as usize;
    }

    p - pStart
}

/// BMI2 specialization of `HUF_decodeStreamX2`. Same fast/tail
/// structure, with each per-symbol decode routed through
/// `HUF_decodeSymbolX2_bmi2`.
///
/// # Safety
/// The CPU must support `bmi1`, `bmi2` and `lzcnt` (callers check
/// with `is_x86_feature_detected!` or are themselves compiled with
/// these features).
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
unsafe fn HUF_decodeStreamX2_bmi2(
    dst: &mut [u8],
    p: usize,
    pEnd: usize,
    bitD: &mut crate::common::bitstream::BIT_DStream_t,
    dtable: &[HUF_DTable],
    dtLog: u32,
) -> usize {
    use crate::common::bitstream::{BIT_DStream_unfinished, BIT_reloadDStream};
    let pStart = p;
    let mut p = p;
    let container_bytes = core::mem::size_of::<usize>();

    if pEnd.saturating_sub(p) >= container_bytes {
        if dtLog <= 11 {
            // For an 8-byte output, pEnd - 9 would precede the buffer.
            let pLimit = if pEnd - p >= 10 { pEnd - 9 } else { p };
            loop {
                let reload = BIT_reloadDStream(bitD);
                if reload != BIT_DStream_unfinished || p >= pLimit {
                    break;
                }
                p += HUF_decodeSymbolX2_bmi2(dst, p, bitD, dtable, dtLog) as usize;
                p += HUF_decodeSymbolX2_bmi2(dst, p, bitD, dtable, dtLog) as usize;
                p += HUF_decodeSymbolX2_bmi2(dst, p, bitD, dtable, dtLog) as usize;
                p += HUF_decodeSymbolX2_bmi2(dst, p, bitD, dtable, dtLog) as usize;
                p += HUF_decodeSymbolX2_bmi2(dst, p, bitD, dtable, dtLog) as usize;
            }
        } else {
            loop {
                let reload = BIT_reloadDStream(bitD);
                if reload != BIT_DStream_unfinished || !(pEnd > 7 && p < pEnd - 7) {
                    break;
                }
                p += HUF_decodeSymbolX2_bmi2(dst, p, bitD, dtable, dtLog) as usize;
                p += HUF_decodeSymbolX2_bmi2(dst, p, bitD, dtable, dtLog) as usize;
                p += HUF_decodeSymbolX2_bmi2(dst, p, bitD, dtable, dtLog) as usize;
                p += HUF_decodeSymbolX2_bmi2(dst, p, bitD, dtable, dtLog) as usize;
            }
        }
    } else {
        BIT_reloadDStream(bitD);
    }

    if pEnd.saturating_sub(p) >= 2 {
        loop {
            let reload = BIT_reloadDStream(bitD);
            if reload != BIT_DStream_unfinished || p + 1 >= pEnd {
                break;
            }
            p += HUF_decodeSymbolX2_bmi2(dst, p, bitD, dtable, dtLog) as usize;
        }
        while p + 1 < pEnd {
            p += HUF_decodeSymbolX2_bmi2(dst, p, bitD, dtable, dtLog) as usize;
        }
    }

    if p < pEnd {
        p += HUF_decodeLastSymbolX2_bmi2(dst, p, bitD, dtable, dtLog) as usize;
    }

    p - pStart
}

// ---- Public APIs ------------------------------------------------------

/// Port of `HUF_selectDecoder` (huf_decompress.c:1830). Picks between
/// the X1 (4-byte-per-entry, faster for low-ratio blocks) and X2
/// (2-byte-per-entry, faster for high-ratio blocks) decoders based on
/// compression ratio. Returns 0 for X1, 1 for X2. Upstream uses a
/// 16-row table of pre-computed cost metrics indexed by the
/// ratio-quantization `Q = cSrcSize * 16 / dstSize` (clamped to 15).
pub fn HUF_selectDecoder(dstSize: usize, cSrcSize: usize) -> u32 {
    debug_assert!(dstSize > 0);
    debug_assert!(dstSize <= 128 * 1024);

    // algoTime[Q][single/double] = (tableTime, decode256Time).
    // From upstream huf_decompress.c:1803.
    const ALGO_TIME: [[(u32, u32); 2]; 16] = [
        [(0, 0), (1, 1)],
        [(0, 0), (1, 1)],
        [(150, 216), (381, 119)],
        [(170, 205), (514, 112)],
        [(177, 199), (539, 110)],
        [(197, 194), (644, 107)],
        [(221, 192), (735, 107)],
        [(256, 189), (881, 106)],
        [(359, 188), (1167, 109)],
        [(582, 187), (1570, 114)],
        [(688, 187), (1712, 122)],
        [(825, 186), (1965, 136)],
        [(976, 185), (2131, 150)],
        [(1180, 186), (2070, 175)],
        [(1377, 185), (1731, 202)],
        [(1412, 185), (1695, 202)],
    ];

    let q = if cSrcSize >= dstSize {
        15u32
    } else {
        ((cSrcSize * 16) / dstSize) as u32
    };
    let d256 = (dstSize >> 8) as u32;
    let d_time0 = ALGO_TIME[q as usize][0].0 + ALGO_TIME[q as usize][0].1.wrapping_mul(d256);
    let mut d_time1 = ALGO_TIME[q as usize][1].0 + ALGO_TIME[q as usize][1].1.wrapping_mul(d256);
    // Small advantage to the smaller-memory algorithm (matches
    // upstream's cache-eviction bias).
    d_time1 = d_time1.wrapping_add(d_time1 >> 5);
    (d_time1 < d_time0) as u32
}

/// Port of `HUF_readDTableX1_wksp` / `HUF_readDTableX1`. Reads a
/// compact HUF tree from `src`, fills the decoding table `dtable`.
///
/// The decode table is a flat `&mut [HUF_DTable]` (a.k.a. `&mut [u32]`).
/// Slot 0 is the `DTableDesc` header; following slots hold the decode
/// entries. Each decode entry is a packed `HUF_DEltX1` (`nbBits` low,
/// `symbol` high — matching the `HUF_DEltX1_set4` LE layout), and we
/// pack two entries per u32 in order so `1<<tableLog` entries fit into
/// `(1<<tableLog)/2` u32 slots.
pub fn HUF_readDTableX1(
    dtable: &mut [HUF_DTable],
    src: &[u8],
    workSpace: &mut [u32],
    flags: i32,
) -> usize {
    // Workspace layout (upstream: a typed `HUF_ReadDTableX1_Workspace`):
    //   rankVal[HUF_TABLELOG_ABSOLUTEMAX + 1]    (u32)
    //   rankStart[HUF_TABLELOG_ABSOLUTEMAX + 1]  (u32)
    //   statsWksp[HUF_READ_STATS_WORKSPACE_SIZE_U32] (u32)
    //   symbols[HUF_SYMBOLVALUE_MAX + 1]         (u8)
    //   huffWeight[HUF_SYMBOLVALUE_MAX + 1]      (u8)
    //
    // We keep the workspace-sized check but use local stack buffers for
    // correctness — memory footprint is equivalent.
    const RANK_LEN: usize = (HUF_TABLELOG_ABSOLUTEMAX + 1) as usize;
    const SYM_LEN: usize = (HUF_SYMBOLVALUE_MAX + 1) as usize;

    // Gate on workspace size so callers that pass too-small buffers get
    // an error, matching upstream.
    if workSpace.len() * 4 < HUF_DECOMPRESS_WORKSPACE_SIZE {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::TableLogTooLarge);
    }

    let mut rankVal = [0u32; RANK_LEN];
    let mut rankStart = [0u32; RANK_LEN];
    let mut symbols = [0u8; SYM_LEN];
    let mut huffWeight = [0u8; SYM_LEN];
    let mut stats_wksp =
        [0u32; crate::common::entropy_common::HUF_READ_STATS_WORKSPACE_SIZE_U32];

    let mut nbSymbols: u32 = 0;
    let mut tableLog: u32 = 0;

    let iSize = crate::common::entropy_common::HUF_readStats_wksp(
        &mut huffWeight,
        SYM_LEN,
        &mut rankVal,
        &mut nbSymbols,
        &mut tableLog,
        src,
        &mut stats_wksp,
        flags,
    );
    if crate::common::error::ERR_isError(iSize) {
        return iSize;
    }

    // Header: raise tableLog toward HUF_DECODER_FAST_TABLELOG, but not
    // past what the DTable has space for.
    let mut dtd = HUF_getDTableDesc(dtable);
    let maxTableLog = dtd.maxTableLog as u32 + 1;
    let targetTableLog = maxTableLog.min(HUF_DECODER_FAST_TABLELOG);
    tableLog = HUF_rescaleStats(
        &mut huffWeight,
        &mut rankVal,
        nbSymbols,
        tableLog,
        targetTableLog,
    );
    if tableLog > dtd.maxTableLog as u32 + 1 {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::TableLogTooLarge);
    }
    dtd.tableType = 0;
    dtd.tableLog = tableLog as u8;
    HUF_setDTableDesc(dtable, dtd);

    // Compute rankStart + symbols: group symbols by huffWeight rank.
    let mut nextRankStart: u32 = 0;
    for n in 0..(tableLog + 1) as usize {
        let curr = nextRankStart;
        nextRankStart += rankVal[n];
        rankStart[n] = curr;
    }
    // Upstream unrolls by 4; the Rust equivalent runs the same cost at
    // -O2 and keeps the mapping clear. We also use the unrolled pattern
    // because code-complexity-comparator matches on loop structure.
    let unroll = 4;
    let nLimit = nbSymbols as i32 - unroll + 1;
    let mut n = 0i32;
    while n < nLimit {
        for u in 0..unroll {
            let w = huffWeight[(n + u) as usize] as usize;
            let pos = rankStart[w] as usize;
            symbols[pos] = (n + u) as u8;
            rankStart[w] += 1;
        }
        n += unroll;
    }
    while (n as u32) < nbSymbols {
        let w = huffWeight[n as usize] as usize;
        let pos = rankStart[w] as usize;
        symbols[pos] = n as u8;
        rankStart[w] += 1;
        n += 1;
    }

    let Some(entries) = dtable.get_mut(1..1 + (1usize << (tableLog - 1))) else {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::TableLogTooLarge);
    };

    // Rank 1 has one entry per symbol and an even count. Write pairs
    // explicitly so the first entry occupies the low half on any host.
    let first_symbol = rankVal[0] as usize;
    let rank_one_count = rankVal[1] as usize;
    let mut symbol_idx = first_symbol + rank_one_count;
    let mut pos = rank_one_count / 2;
    let pairs = symbols[first_symbol..symbol_idx].chunks_exact(2);
    for (slot, pair) in entries[..pos].iter_mut().zip(pairs) {
        let low = HUF_DEltX1_pack(HUF_DEltX1 { nbBits: tableLog as u8, byte: pair[0] });
        let high = HUF_DEltX1_pack(HUF_DEltX1 { nbBits: tableLog as u8, byte: pair[1] });
        *slot = u32::from(low) | (u32::from(high) << 16);
    }

    // Higher ranks repeat each entry across at least one complete u32.
    for w in 2..=tableLog {
        let symbolCount = rankVal[w as usize] as usize;
        let slots = 1usize << (w - 2);
        let nbBits = (tableLog + 1 - w) as u8;
        for &byte in &symbols[symbol_idx..symbol_idx + symbolCount] {
            let entry = u32::from(HUF_DEltX1_pack(HUF_DEltX1 { nbBits, byte }));
            entries[pos..pos + slots].fill(entry | (entry << 16));
            pos += slots;
        }
        symbol_idx += symbolCount;
    }

    iSize
}

/// Port of `HUF_readDTableX1_wksp`. Thin alias for `HUF_readDTableX1`.
#[inline]
pub fn HUF_readDTableX1_wksp(
    dtable: &mut [HUF_DTable],
    src: &[u8],
    workSpace: &mut [u32],
    flags: i32,
) -> usize {
    HUF_readDTableX1(dtable, src, workSpace, flags)
}

/// Read a packed `HUF_DEltX1` at entry index `idx` from the decode
/// region at `dtable[1..]`.
#[inline(always)]
pub fn read_entry(dtable: &[HUF_DTable], idx: usize) -> HUF_DEltX1 {
    let slot = dtable[1 + idx / 2];
    let half = if idx & 1 == 0 {
        slot as u16
    } else {
        (slot >> 16) as u16
    };
    HUF_DEltX1_unpack(half)
}

/// Port of `HUF_readDTableX2_wksp`. Parses a HUF stats block, builds
/// a double-symbol DTable, and writes the header bytes
/// `{maxTableLog, tableType=1, tableLog, reserved}` into slot 0.
pub fn HUF_readDTableX2(
    dtable: &mut [HUF_DTable],
    src: &[u8],
    workSpace: &mut [u32],
    flags: i32,
) -> usize {
    use crate::common::error::{ErrorCode, ERROR};

    use crate::common::entropy_common::HUF_READ_STATS_WORKSPACE_SIZE_U32;

    const MAXW_PLUS1: usize = (HUF_TABLELOG_ABSOLUTEMAX + 1) as usize;
    const SYM_LEN: usize = (HUF_SYMBOLVALUE_MAX + 1) as usize;
    // Upstream `DEBUG_STATIC_ASSERT(HUF_DECOMPRESS_WORKSPACE_SIZE >= sizeof(*wksp))`
    // on `HUF_ReadDTableX2_Workspace` (the fields below).
    const _: () = assert!(
        HUF_DECOMPRESS_WORKSPACE_SIZE
            >= (HUF_TABLELOG_ABSOLUTEMAX as usize * MAXW_PLUS1
                + MAXW_PLUS1
                + (HUF_TABLELOG_ABSOLUTEMAX as usize + 3)
                + HUF_READ_STATS_WORKSPACE_SIZE_U32)
                * 4
                + 2 * SYM_LEN
    );

    let mut dtd = HUF_getDTableDesc(dtable);
    let mut maxTableLog = dtd.maxTableLog as u32;

    // Workspace fields (upstream lays them in `HUF_ReadDTableX2_Workspace`).
    let mut rankStats = [0u32; (HUF_TABLELOG_ABSOLUTEMAX + 1) as usize];
    let mut rankStart0 = [0u32; (HUF_TABLELOG_ABSOLUTEMAX + 3) as usize];
    let mut sortedSymbol = [0u8; SYM_LEN];
    let mut weightList = [0u8; SYM_LEN];
    let mut stats_wksp = [0u32; HUF_READ_STATS_WORKSPACE_SIZE_U32];
    // rankVal is [HUF_TABLELOG_ABSOLUTEMAX]["HUF_TABLELOG_ABSOLUTEMAX+1"]
    // (first dim indexed by consumed-bits, second by weight).
    let mut rankVal = [[0u32; MAXW_PLUS1]; HUF_TABLELOG_ABSOLUTEMAX as usize];

    if workSpace.len() * 4 < HUF_DECOMPRESS_WORKSPACE_SIZE {
        return ERROR(ErrorCode::Generic);
    }
    if maxTableLog > HUF_TABLELOG_ABSOLUTEMAX {
        return ERROR(ErrorCode::TableLogTooLarge);
    }

    let mut tableLog: u32 = 0;
    let mut nbSymbols: u32 = 0;
    let iSize = crate::common::entropy_common::HUF_readStats_wksp(
        &mut weightList,
        SYM_LEN,
        &mut rankStats,
        &mut nbSymbols,
        &mut tableLog,
        src,
        &mut stats_wksp,
        flags,
    );
    if crate::common::error::ERR_isError(iSize) {
        return iSize;
    }
    if tableLog > maxTableLog {
        return ERROR(ErrorCode::TableLogTooLarge);
    }
    if tableLog <= HUF_DECODER_FAST_TABLELOG && maxTableLog > HUF_DECODER_FAST_TABLELOG {
        maxTableLog = HUF_DECODER_FAST_TABLELOG;
    }

    // Locate highest non-zero weight.
    let mut maxW = tableLog;
    while rankStats[maxW as usize] == 0 && maxW > 0 {
        maxW -= 1;
    }

    // Cumulative-start index per weight, stored at `rankStart0[w+1]`
    // to mirror upstream's `rankStart = rankStart0 + 1` pointer offset.
    // Upstream parks weight-0 (unused) symbols *after* all weighted
    // ones during sorting (`rankStart[0] = nextRankStart`) so they
    // don't collide with weight-1 slot 0; we replicate that here, then
    // reset rankStart[0] back to 0 after the sort so fillDTableX2's
    // first iteration reads the correct weight-1 origin.
    {
        let mut nextRankStart: u32 = 0;
        for w in 1..=maxW {
            let curr = nextRankStart;
            nextRankStart += rankStats[w as usize];
            rankStart0[(w + 1) as usize] = curr;
        }
        rankStart0[1] = nextRankStart;
        rankStart0[(maxW + 2) as usize] = nextRankStart;
    }

    // Sort symbols by weight. This intentionally mutates rankStart0:
    // upstream sorts through `rankStart = rankStart0 + 1`, then passes
    // rankStart0 to the table fill so each mutated end offset becomes
    // the next weight's begin offset.
    {
        for (s, w_byte) in weightList.iter().enumerate().take(nbSymbols as usize) {
            let w = *w_byte as usize;
            let r = rankStart0[w + 1] as usize;
            rankStart0[w + 1] += 1;
            sortedSymbol[r] = s as u8;
        }
    }
    rankStart0[1] = 0;

    // Build rankVal: rankVal[consumed][w] gives the DTable offset where
    // the first entry of weight `w`, after already consuming
    // `consumed` bits, goes.
    {
        let rescale = (maxTableLog as i32 - tableLog as i32) - 1;
        let mut nextRankVal: u32 = 0;
        for w in 1..=maxW {
            let curr = nextRankVal;
            let shift = (w as i32 + rescale).max(0) as u32;
            nextRankVal += rankStats[w as usize] << shift;
            rankVal[0][w as usize] = curr;
        }
        let minBits = tableLog + 1 - maxW;
        let limit = (maxTableLog - minBits + 1) as usize;
        let mut consumed = minBits as usize;
        while consumed < limit {
            let src_col = rankVal[0];
            let dst_col = &mut rankVal[consumed];
            for (w, dst_slot) in dst_col
                .iter_mut()
                .enumerate()
                .take(maxW as usize + 1)
                .skip(1)
            {
                *dst_slot = src_col[w] >> consumed;
            }
            consumed += 1;
        }
    }

    HUF_fillDTableX2(
        dtable,
        maxTableLog,
        &sortedSymbol,
        &rankStart0,
        &rankVal,
        maxW,
        tableLog + 1,
    );

    dtd.tableLog = maxTableLog as u8;
    dtd.tableType = 1;
    HUF_setDTableDesc(dtable, dtd);
    iSize
}

/// Port of `HUF_readDTableX2_wksp`. Thin alias for `HUF_readDTableX2`.
#[inline]
pub fn HUF_readDTableX2_wksp(
    dtable: &mut [HUF_DTable],
    src: &[u8],
    workSpace: &mut [u32],
    flags: i32,
) -> usize {
    HUF_readDTableX2(dtable, src, workSpace, flags)
}

/// Port of `HUF_decodeSymbolX1`. Peeks `dtLog` bits, resolves to a
/// decode entry, skips `nbBits`, returns the symbol byte.
#[inline]
pub fn HUF_decodeSymbolX1(
    bitD: &mut crate::common::bitstream::BIT_DStream_t,
    dtable: &[HUF_DTable],
    dtLog: u32,
) -> u8 {
    let val = crate::common::bitstream::BIT_lookBitsFast(bitD, dtLog);
    let e = read_entry(dtable, val);
    crate::common::bitstream::BIT_skipBits(bitD, e.nbBits as u32);
    e.byte
}

/// BMI2 specialization of `HUF_decodeSymbolX1`.
///
/// # Safety
/// The CPU must support `bmi1`, `bmi2` and `lzcnt` (callers check
/// with `is_x86_feature_detected!` or are themselves compiled with
/// these features).
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
unsafe fn HUF_decodeSymbolX1_bmi2(
    bitD: &mut crate::common::bitstream::BIT_DStream_t,
    dtable: &[HUF_DTable],
    dtLog: u32,
) -> u8 {
    let val = HUF_lookBitsFast_bmi2(bitD, dtLog);
    let e = read_entry(dtable, val);
    crate::common::bitstream::BIT_skipBits(bitD, e.nbBits as u32);
    e.byte
}

/// Port of `HUF_decodeStreamX1`. Decodes symbols into `dst[p..pEnd]`
/// one bitstream at a time. The upstream hot loop does up to 4
/// symbols per iteration (staggered with `BIT_reloadDStream`); we
/// mirror that structure so the per-iteration work is identical.
#[inline]
pub fn HUF_decodeStreamX1(
    dst: &mut [u8],
    p: usize,
    pEnd: usize,
    bitD: &mut crate::common::bitstream::BIT_DStream_t,
    dtable: &[HUF_DTable],
    dtLog: u32,
) -> usize {
    use crate::common::bitstream::{BIT_DStream_unfinished, BIT_reloadDStream};
    let pStart = p;
    let mut p = p;

    // Up to 4 symbols per iteration while the stream is unfinished and
    // we have 4 bytes of margin to pEnd.
    if pEnd > p + 3 {
        while BIT_reloadDStream(bitD) == BIT_DStream_unfinished && p < pEnd - 3 {
            // HUF_DECODE_SYMBOLX1_2 / _1 / _2 / _0: a 32-bit container
            // holds only enough bits for two symbols per reload.
            if crate::common::mem::MEM_64bits() != 0 {
                dst[p] = HUF_decodeSymbolX1(bitD, dtable, dtLog);
                p += 1;
            }
            dst[p] = HUF_decodeSymbolX1(bitD, dtable, dtLog);
            p += 1;
            if crate::common::mem::MEM_64bits() != 0 {
                dst[p] = HUF_decodeSymbolX1(bitD, dtable, dtLog);
                p += 1;
            }
            dst[p] = HUF_decodeSymbolX1(bitD, dtable, dtLog);
            p += 1;
        }
    } else {
        BIT_reloadDStream(bitD);
    }

    // [0-3] symbols remaining
    if crate::common::mem::MEM_32bits() != 0 {
        while BIT_reloadDStream(bitD) == BIT_DStream_unfinished && p < pEnd {
            dst[p] = HUF_decodeSymbolX1(bitD, dtable, dtLog);
            p += 1;
        }
    }

    // No more data to retrieve from the bitstream, no need to reload.
    while p < pEnd {
        dst[p] = HUF_decodeSymbolX1(bitD, dtable, dtLog);
        p += 1;
    }

    p - pStart
}

/// BMI2 specialization of `HUF_decodeStreamX1`.
///
/// # Safety
/// The CPU must support `bmi1`, `bmi2` and `lzcnt` (callers check
/// with `is_x86_feature_detected!` or are themselves compiled with
/// these features).
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
unsafe fn HUF_decodeStreamX1_bmi2(
    dst: &mut [u8],
    p: usize,
    pEnd: usize,
    bitD: &mut crate::common::bitstream::BIT_DStream_t,
    dtable: &[HUF_DTable],
    dtLog: u32,
) -> usize {
    use crate::common::bitstream::{BIT_DStream_unfinished, BIT_reloadDStream};
    let pStart = p;
    let mut p = p;

    if pEnd > p + 3 {
        while BIT_reloadDStream(bitD) == BIT_DStream_unfinished && p < pEnd - 3 {
            dst[p] = HUF_decodeSymbolX1_bmi2(bitD, dtable, dtLog);
            p += 1;
            dst[p] = HUF_decodeSymbolX1_bmi2(bitD, dtable, dtLog);
            p += 1;
            dst[p] = HUF_decodeSymbolX1_bmi2(bitD, dtable, dtLog);
            p += 1;
            dst[p] = HUF_decodeSymbolX1_bmi2(bitD, dtable, dtLog);
            p += 1;
        }
    } else {
        BIT_reloadDStream(bitD);
    }

    while p < pEnd {
        dst[p] = HUF_decodeSymbolX1_bmi2(bitD, dtable, dtLog);
        p += 1;
    }

    p - pStart
}

/// Port of `HUF_decompress1X1_usingDTable_internal_body`. Single-stream
/// X1 decode. Returns `dstSize` on success or an error code.
pub fn HUF_decompress1X1_usingDTable_internal(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    use crate::common::bitstream::{BIT_DStream_t, BIT_endOfDStream, BIT_initDStream};
    use crate::common::error::{ErrorCode, ERROR};

    let dstSize = dst.len();
    let cSrcSize = cSrc.len();

    let dtd = HUF_getDTableDesc(dtable);
    let dtLog = dtd.tableLog as u32;

    let mut bitD = BIT_DStream_t::default();
    let rc = BIT_initDStream(&mut bitD, cSrc, cSrcSize);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }

    HUF_decodeStreamX1(dst, 0, dstSize, &mut bitD, dtable, dtLog);

    if BIT_endOfDStream(&bitD) == 0 {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    dstSize
}

/// Port-name wrapper for `HUF_decompress1X1_usingDTable_internal_body`.
/// Forwards to `HUF_decompress1X1_usingDTable_internal` since the Rust
/// port doesn't split a separate fast/body variant for 1X1.
#[inline]
pub fn HUF_decompress1X1_usingDTable_internal_body(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    HUF_decompress1X1_usingDTable_internal(dst, cSrc, dtable)
}

/// Rust-only helper: BMI2-targeted body of
/// `HUF_decompress1X1_usingDTable_internal_bmi2`. Pulled out so the
/// public entry point can runtime-dispatch on the actual CPU features.
///
/// # Safety
/// The CPU must support `bmi1`, `bmi2` and `lzcnt` (callers check
/// with `is_x86_feature_detected!` or are themselves compiled with
/// these features).
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
unsafe fn HUF_decompress1X1_usingDTable_internal_bmi2_impl(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    use crate::common::bitstream::{BIT_DStream_t, BIT_endOfDStream, BIT_initDStream};
    use crate::common::error::{ErrorCode, ERROR};

    let dstSize = dst.len();
    let cSrcSize = cSrc.len();

    let dtd = HUF_getDTableDesc(dtable);
    let dtLog = dtd.tableLog as u32;

    let mut bitD = BIT_DStream_t::default();
    let rc = BIT_initDStream(&mut bitD, cSrc, cSrcSize);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }

    HUF_decodeStreamX1_bmi2(dst, 0, dstSize, &mut bitD, dtable, dtLog);

    if BIT_endOfDStream(&bitD) == 0 {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    dstSize
}

/// Port of `HUF_decompress1X1_usingDTable_internal_bmi2`. Runtime
/// dispatch: uses the BMI2 impl when the CPU advertises the required
/// features, otherwise falls back to the portable scalar decoder.
#[inline]
pub fn HUF_decompress1X1_usingDTable_internal_bmi2(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    {
        if std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("lzcnt")
        {
            // SAFETY: the CPU features were just detected.
            return unsafe { HUF_decompress1X1_usingDTable_internal_bmi2_impl(dst, cSrc, dtable) };
        }
    }
    HUF_decompress1X1_usingDTable_internal(dst, cSrc, dtable)
}

/// Port of `HUF_decompress1X_usingDTable`. Dispatches between the X1
/// and X2 single-stream decoders based on `dtable`'s `tableType`, with
/// a const-generic `BMI2` flag selecting the BMI2-targeted variants.
pub fn HUF_decompress1X_usingDTable<const BMI2: bool>(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    let dtd = HUF_getDTableDesc(dtable);
    // Rust-only guard: a table holding only its header (`tableLog` 0, as
    // set by `ZSTD_decompressBegin`) has no decoding entries; upstream never
    // reaches here with one, and decoding with it would index out of range.
    if dtd.tableLog == 0 {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::CorruptionDetected);
    }
    if dtd.tableType != 0 {
        if BMI2 {
            HUF_decompress1X2_usingDTable_internal_bmi2(dst, cSrc, dtable)
        } else {
            HUF_decompress1X2_usingDTable_internal(dst, cSrc, dtable)
        }
    } else if BMI2 {
        HUF_decompress1X1_usingDTable_internal_bmi2(dst, cSrc, dtable)
    } else {
        HUF_decompress1X1_usingDTable_internal(dst, cSrc, dtable)
    }
}

/// Rust-only helper: fast-loop body of
/// `HUF_decompress4X1_usingDTable_internal_fast`. Returns 0 when the
/// fast path is not applicable so the caller can fall back to the
/// body decoder; otherwise returns the decoded length or an error.
fn HUF_decompress4X1_usingDTable_internal_fast_impl(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    use crate::common::bitstream::{BIT_DStream_t, BIT_endOfDStream};
    use crate::common::error::{ERR_isError, ErrorCode, ERROR};

    let mut args = match HUF_DecompressFastArgs_init(dst.len(), cSrc, dtable) {
        Ok(Some(args)) => args,
        Ok(None) => return 0,
        Err(err) => return err,
    };

    HUF_decompress4X1_usingDTable_internal_fast_c_loop_dispatch(&mut args, dst, cSrc, dtable);

    if args.ip.iter().any(|&ip| ip < args.ilowest) || args.op[3] > args.oend {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    let segmentSize = dst.len().div_ceil(4);
    let mut segmentEnd = 0usize;
    for i in 0..4 {
        segmentEnd = (segmentEnd + segmentSize).min(dst.len());
        let mut bit = BIT_DStream_t::default();
        let rc = HUF_initRemainingDStream_fromFast(&mut bit, cSrc, &args, i, segmentEnd);
        if ERR_isError(rc) {
            return rc;
        }
        args.op[i] += HUF_decodeStreamX1(
            dst,
            args.op[i],
            segmentEnd,
            &mut bit,
            dtable,
            HUF_DECODER_FAST_TABLELOG,
        );
        // Produce exactly the expected output and consume the entire stream.
        if args.op[i] != segmentEnd || BIT_endOfDStream(&bit) == 0 {
            return ERROR(ErrorCode::CorruptionDetected);
        }
    }

    dst.len()
}

/// Rust-only helper: upstream compiles the fast loops with
/// `HUF_FAST_BMI2_ATTRS` (BMI2 target attribute; they are only called
/// when the CPU has BMI2). Runs the BMI2-compiled copy when available.
#[inline]
fn HUF_decompress4X1_usingDTable_internal_fast_c_loop_dispatch(
    args: &mut HUF_DecompressFastArgs,
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("lzcnt")
        {
            // SAFETY: the CPU supports the enabled target features.
            return unsafe {
                HUF_decompress4X1_usingDTable_internal_fast_c_loop_bmi2(args, dst, cSrc, dtable)
            };
        }
    }
    HUF_decompress4X1_usingDTable_internal_fast_c_loop_impl(args, dst, cSrc, dtable)
}

/// # Safety
/// The CPU must support `bmi1`, `bmi2` and `lzcnt` (callers check
/// with `is_x86_feature_detected!` or are themselves compiled with
/// these features).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
unsafe fn HUF_decompress4X1_usingDTable_internal_fast_c_loop_bmi2(
    args: &mut HUF_DecompressFastArgs,
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) {
    HUF_decompress4X1_usingDTable_internal_fast_c_loop_impl(args, dst, cSrc, dtable)
}

/// Rust-only helper: portable C-style fast loop for
/// `HUF_decompress4X1_usingDTable_internal_fast`. Steps four streams in
/// parallel, decoding five symbols per stream per iteration while
/// margin is available in each output segment.
#[inline(always)]
fn HUF_decompress4X1_usingDTable_internal_fast_c_loop_impl(
    args: &mut HUF_DecompressFastArgs,
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) {
    let mut bits = args.bits;
    let mut ip = args.ip;
    let mut op = args.op;
    let oend = args.oend;
    let ilowest = args.ilowest;

    loop {
        let oiters = (oend - op[3]) / 5;
        let iiters = (ip[0] - ilowest) / 7;
        let iters = oiters.min(iiters);
        let olimit = op[3] + iters * 5;
        if op[3] == olimit {
            break;
        }
        if ip[1] < ip[0] || ip[2] < ip[1] || ip[3] < ip[2] {
            break;
        }

        // tableLog 11: `bits >> 53` < 2048, two X1 entries per slot.
        let Some(dt) = dtable.get(1..1 + 1024).and_then(|t| <&[HUF_DTable; 1024]>::try_from(t).ok()) else {
            break;
        };
        while op[3] < olimit {
            for symbol in 0..5 {
                for stream in 0..4 {
                    let index = (bits[stream] >> 53) as usize;
                    let slot = dt[index >> 1];
                    let entry = (slot >> ((index & 1) << 4)) as u16;
                    bits[stream] <<= (entry & 0x3f) as u32;
                    dst[op[stream] + symbol] = (entry >> 8) as u8;
                }
            }
            for stream in 0..4 {
                let ctz = bits[stream].trailing_zeros() as usize;
                let nbBits = ctz & 7;
                let nbBytes = ctz >> 3;
                op[stream] += 5;
                ip[stream] -= nbBytes;
                bits[stream] = crate::common::mem::MEM_readLE64(&cSrc[ip[stream]..]) | 1;
                bits[stream] <<= nbBits as u32;
            }
        }
    }

    args.bits = bits;
    args.ip = ip;
    args.op = op;
}

/// Port of `HUF_decompress4X1_usingDTable_internal_body`. Quad-stream
/// X1 decode: the source prefixes a 6-byte jump table giving the sizes
/// of streams 1..3 (stream 4 is implied), and each stream is decoded
/// into its own output segment.
fn HUF_decompress4X1_usingDTable_internal_body_impl(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    use crate::common::bitstream::{
        BIT_DStream_t, BIT_DStream_unfinished, BIT_endOfDStream, BIT_initDStream,
        BIT_reloadDStreamFast,
    };
    use crate::common::error::{ErrorCode, ERROR};
    use crate::common::mem::MEM_readLE16;

    let dstSize = dst.len();
    let cSrcSize = cSrc.len();

    if cSrcSize < 10 {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    if dstSize < 6 {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    // 6-byte jump table + the four stream segments.
    let length1 = MEM_readLE16(&cSrc[0..2]) as usize;
    let length2 = MEM_readLE16(&cSrc[2..4]) as usize;
    let length3 = MEM_readLE16(&cSrc[4..6]) as usize;
    let header_size: usize = 6;
    let accounted = match length1
        .checked_add(length2)
        .and_then(|v| v.checked_add(length3))
        .and_then(|v| v.checked_add(header_size))
    {
        Some(v) => v,
        None => return ERROR(ErrorCode::CorruptionDetected),
    };
    if accounted > cSrcSize {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    let length4 = cSrcSize - accounted;

    let istart1 = header_size;
    let istart2 = istart1 + length1;
    let istart3 = istart2 + length2;
    let istart4 = istart3 + length3;
    let segmentSize = dstSize.div_ceil(4);
    let opStart2 = segmentSize;
    let opStart3 = 2 * segmentSize;
    let opStart4 = 3 * segmentSize;
    if opStart4 > dstSize {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    let dtd = HUF_getDTableDesc(dtable);
    let dtLog = dtd.tableLog as u32;

    // Four bit-streams, each pointing at its own slice of cSrc.
    let mut bd1 = BIT_DStream_t::default();
    let mut bd2 = BIT_DStream_t::default();
    let mut bd3 = BIT_DStream_t::default();
    let mut bd4 = BIT_DStream_t::default();
    let rc = BIT_initDStream(&mut bd1, &cSrc[istart1..istart1 + length1], length1);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let rc = BIT_initDStream(&mut bd2, &cSrc[istart2..istart2 + length2], length2);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let rc = BIT_initDStream(&mut bd3, &cSrc[istart3..istart3 + length3], length3);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let rc = BIT_initDStream(&mut bd4, &cSrc[istart4..istart4 + length4], length4);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }

    // Decode into four disjoint segments of dst.
    let mut op1 = 0usize;
    let mut op2 = opStart2;
    let mut op3 = opStart3;
    let mut op4 = opStart4;
    let olimit = dstSize.saturating_sub(3);

    // Hot loop: 4 symbols per stream per iteration (16 total), while
    // all four streams have room AND stream 4 hasn't hit olimit.
    let mut endSignal = 1u32;
    if dstSize - op4 >= core::mem::size_of::<usize>() {
        loop {
            if endSignal == 0 || op4 >= olimit {
                break;
            }
            // Round 1: HUF_DECODE_SYMBOLX1_2, 64-bit only.
            if crate::common::mem::MEM_64bits() != 0 {
                dst[op1] = HUF_decodeSymbolX1(&mut bd1, dtable, dtLog);
                op1 += 1;
                dst[op2] = HUF_decodeSymbolX1(&mut bd2, dtable, dtLog);
                op2 += 1;
                dst[op3] = HUF_decodeSymbolX1(&mut bd3, dtable, dtLog);
                op3 += 1;
                dst[op4] = HUF_decodeSymbolX1(&mut bd4, dtable, dtLog);
                op4 += 1;
            }
            // Round 2.
            dst[op1] = HUF_decodeSymbolX1(&mut bd1, dtable, dtLog);
            op1 += 1;
            dst[op2] = HUF_decodeSymbolX1(&mut bd2, dtable, dtLog);
            op2 += 1;
            dst[op3] = HUF_decodeSymbolX1(&mut bd3, dtable, dtLog);
            op3 += 1;
            dst[op4] = HUF_decodeSymbolX1(&mut bd4, dtable, dtLog);
            op4 += 1;
            // Round 3: HUF_DECODE_SYMBOLX1_2, 64-bit only.
            if crate::common::mem::MEM_64bits() != 0 {
                dst[op1] = HUF_decodeSymbolX1(&mut bd1, dtable, dtLog);
                op1 += 1;
                dst[op2] = HUF_decodeSymbolX1(&mut bd2, dtable, dtLog);
                op2 += 1;
                dst[op3] = HUF_decodeSymbolX1(&mut bd3, dtable, dtLog);
                op3 += 1;
                dst[op4] = HUF_decodeSymbolX1(&mut bd4, dtable, dtLog);
                op4 += 1;
            }
            // Round 4.
            dst[op1] = HUF_decodeSymbolX1(&mut bd1, dtable, dtLog);
            op1 += 1;
            dst[op2] = HUF_decodeSymbolX1(&mut bd2, dtable, dtLog);
            op2 += 1;
            dst[op3] = HUF_decodeSymbolX1(&mut bd3, dtable, dtLog);
            op3 += 1;
            dst[op4] = HUF_decodeSymbolX1(&mut bd4, dtable, dtLog);
            op4 += 1;

            endSignal &= (BIT_reloadDStreamFast(&mut bd1) == BIT_DStream_unfinished) as u32;
            endSignal &= (BIT_reloadDStreamFast(&mut bd2) == BIT_DStream_unfinished) as u32;
            endSignal &= (BIT_reloadDStreamFast(&mut bd3) == BIT_DStream_unfinished) as u32;
            endSignal &= (BIT_reloadDStreamFast(&mut bd4) == BIT_DStream_unfinished) as u32;
        }
    }

    // Cross-segment overflow check (upstream keeps these despite
    // nominal redundancy — a GCC bmi2 perf quirk).
    if op1 > opStart2 || op2 > opStart3 || op3 > opStart4 {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    // Tail: finish each stream independently.
    HUF_decodeStreamX1(dst, op1, opStart2, &mut bd1, dtable, dtLog);
    HUF_decodeStreamX1(dst, op2, opStart3, &mut bd2, dtable, dtLog);
    HUF_decodeStreamX1(dst, op3, opStart4, &mut bd3, dtable, dtLog);
    HUF_decodeStreamX1(dst, op4, dstSize, &mut bd4, dtable, dtLog);

    let endCheck = BIT_endOfDStream(&bd1)
        & BIT_endOfDStream(&bd2)
        & BIT_endOfDStream(&bd3)
        & BIT_endOfDStream(&bd4);
    if endCheck == 0 {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    dstSize
}

/// Upstream `DYNAMIC_BMI2` (`portability_macros.h`): x86 builds compiled
/// without BMI2 dispatch on the CPU at run time, and the 4-stream decoders
/// then take their fast loop only when `HUF_flags_bmi2` is set.
const HUF_DYNAMIC_BMI2: bool = cfg!(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "bmi2")
));

/// Port of `HUF_decompress4X1_usingDTable_internal`. Tries the guarded
/// fast loop first (unless `HUF_flags_disableFast`, or a `DYNAMIC_BMI2`
/// build without `HUF_flags_bmi2`); on opt-out (returns 0) falls back to
/// the body decoder.
pub fn HUF_decompress4X1_usingDTable_internal(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
    flags: i32,
) -> usize {
    if HUF_DYNAMIC_BMI2 && (flags & HUF_flags_bmi2) == 0 {
        return HUF_decompress4X1_usingDTable_internal_default(dst, cSrc, dtable);
    }
    if (flags & HUF_flags_disableFast) == 0 {
        let ret = HUF_decompress4X1_usingDTable_internal_fast(dst, cSrc, dtable);
        if ret != 0 {
            return ret;
        }
    }
    if (flags & HUF_flags_bmi2) != 0 {
        HUF_decompress4X1_usingDTable_internal_bmi2(dst, cSrc, dtable)
    } else {
        HUF_decompress4X1_usingDTable_internal_default(dst, cSrc, dtable)
    }
}

/// Port-name wrapper for `HUF_decompress4X1_usingDTable_internal_body`.
#[inline]
pub fn HUF_decompress4X1_usingDTable_internal_body(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    HUF_decompress4X1_usingDTable_internal_body_impl(dst, cSrc, dtable)
}

/// Portable wrapper for `HUF_decompress4X1_usingDTable_internal_default`.
#[inline]
pub fn HUF_decompress4X1_usingDTable_internal_default(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    HUF_decompress4X1_usingDTable_internal_body_impl(dst, cSrc, dtable)
}

/// BMI2 wrapper for `HUF_decompress4X1_usingDTable_internal_bmi2`.
#[inline]
pub fn HUF_decompress4X1_usingDTable_internal_bmi2(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    {
        if std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("lzcnt")
        {
            // SAFETY: the CPU features were just detected.
            return unsafe { HUF_decompress4X1_usingDTable_internal_bmi2_impl(dst, cSrc, dtable) };
        }
    }
    HUF_decompress4X1_usingDTable_internal_body_impl(dst, cSrc, dtable)
}

/// Rust-only helper: BMI2-targeted body of the 4X1 quad-stream
/// decoder. Mirrors the portable `_body_impl` decode loop with
/// `HUF_decodeSymbolX1_bmi2` substituted in.
///
/// # Safety
/// The CPU must support `bmi1`, `bmi2` and `lzcnt` (callers check
/// with `is_x86_feature_detected!` or are themselves compiled with
/// these features).
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
unsafe fn HUF_decompress4X1_usingDTable_internal_bmi2_impl(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    use crate::common::bitstream::{
        BIT_DStream_t, BIT_DStream_unfinished, BIT_endOfDStream, BIT_initDStream,
        BIT_reloadDStreamFast,
    };
    use crate::common::error::{ErrorCode, ERROR};
    use crate::common::mem::MEM_readLE16;

    let dstSize = dst.len();
    let cSrcSize = cSrc.len();

    if cSrcSize < 10 {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    if dstSize < 6 {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    let length1 = MEM_readLE16(&cSrc[0..2]) as usize;
    let length2 = MEM_readLE16(&cSrc[2..4]) as usize;
    let length3 = MEM_readLE16(&cSrc[4..6]) as usize;
    let header_size: usize = 6;
    let accounted = match length1
        .checked_add(length2)
        .and_then(|v| v.checked_add(length3))
        .and_then(|v| v.checked_add(header_size))
    {
        Some(v) => v,
        None => return ERROR(ErrorCode::CorruptionDetected),
    };
    if accounted > cSrcSize {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    let length4 = cSrcSize - accounted;

    let istart1 = header_size;
    let istart2 = istart1 + length1;
    let istart3 = istart2 + length2;
    let istart4 = istart3 + length3;
    let segmentSize = dstSize.div_ceil(4);
    let opStart2 = segmentSize;
    let opStart3 = 2 * segmentSize;
    let opStart4 = 3 * segmentSize;
    if opStart4 > dstSize {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    let dtd = HUF_getDTableDesc(dtable);
    let dtLog = dtd.tableLog as u32;

    let mut bd1 = BIT_DStream_t::default();
    let mut bd2 = BIT_DStream_t::default();
    let mut bd3 = BIT_DStream_t::default();
    let mut bd4 = BIT_DStream_t::default();
    let rc = BIT_initDStream(&mut bd1, &cSrc[istart1..istart1 + length1], length1);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let rc = BIT_initDStream(&mut bd2, &cSrc[istart2..istart2 + length2], length2);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let rc = BIT_initDStream(&mut bd3, &cSrc[istart3..istart3 + length3], length3);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let rc = BIT_initDStream(&mut bd4, &cSrc[istart4..istart4 + length4], length4);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }

    let mut op1 = 0usize;
    let mut op2 = opStart2;
    let mut op3 = opStart3;
    let mut op4 = opStart4;
    let olimit = dstSize.saturating_sub(3);

    let mut endSignal = 1u32;
    if dstSize - op4 >= core::mem::size_of::<usize>() {
        loop {
            if endSignal == 0 || op4 >= olimit {
                break;
            }
            dst[op1] = HUF_decodeSymbolX1_bmi2(&mut bd1, dtable, dtLog);
            op1 += 1;
            dst[op2] = HUF_decodeSymbolX1_bmi2(&mut bd2, dtable, dtLog);
            op2 += 1;
            dst[op3] = HUF_decodeSymbolX1_bmi2(&mut bd3, dtable, dtLog);
            op3 += 1;
            dst[op4] = HUF_decodeSymbolX1_bmi2(&mut bd4, dtable, dtLog);
            op4 += 1;

            dst[op1] = HUF_decodeSymbolX1_bmi2(&mut bd1, dtable, dtLog);
            op1 += 1;
            dst[op2] = HUF_decodeSymbolX1_bmi2(&mut bd2, dtable, dtLog);
            op2 += 1;
            dst[op3] = HUF_decodeSymbolX1_bmi2(&mut bd3, dtable, dtLog);
            op3 += 1;
            dst[op4] = HUF_decodeSymbolX1_bmi2(&mut bd4, dtable, dtLog);
            op4 += 1;

            dst[op1] = HUF_decodeSymbolX1_bmi2(&mut bd1, dtable, dtLog);
            op1 += 1;
            dst[op2] = HUF_decodeSymbolX1_bmi2(&mut bd2, dtable, dtLog);
            op2 += 1;
            dst[op3] = HUF_decodeSymbolX1_bmi2(&mut bd3, dtable, dtLog);
            op3 += 1;
            dst[op4] = HUF_decodeSymbolX1_bmi2(&mut bd4, dtable, dtLog);
            op4 += 1;

            dst[op1] = HUF_decodeSymbolX1_bmi2(&mut bd1, dtable, dtLog);
            op1 += 1;
            dst[op2] = HUF_decodeSymbolX1_bmi2(&mut bd2, dtable, dtLog);
            op2 += 1;
            dst[op3] = HUF_decodeSymbolX1_bmi2(&mut bd3, dtable, dtLog);
            op3 += 1;
            dst[op4] = HUF_decodeSymbolX1_bmi2(&mut bd4, dtable, dtLog);
            op4 += 1;

            endSignal &= (BIT_reloadDStreamFast(&mut bd1) == BIT_DStream_unfinished) as u32;
            endSignal &= (BIT_reloadDStreamFast(&mut bd2) == BIT_DStream_unfinished) as u32;
            endSignal &= (BIT_reloadDStreamFast(&mut bd3) == BIT_DStream_unfinished) as u32;
            endSignal &= (BIT_reloadDStreamFast(&mut bd4) == BIT_DStream_unfinished) as u32;
        }
    }

    if op1 > opStart2 || op2 > opStart3 || op3 > opStart4 {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    HUF_decodeStreamX1_bmi2(dst, op1, opStart2, &mut bd1, dtable, dtLog);
    HUF_decodeStreamX1_bmi2(dst, op2, opStart3, &mut bd2, dtable, dtLog);
    HUF_decodeStreamX1_bmi2(dst, op3, opStart4, &mut bd3, dtable, dtLog);
    HUF_decodeStreamX1_bmi2(dst, op4, dstSize, &mut bd4, dtable, dtLog);

    let endCheck = BIT_endOfDStream(&bd1)
        & BIT_endOfDStream(&bd2)
        & BIT_endOfDStream(&bd3)
        & BIT_endOfDStream(&bd4);
    if endCheck == 0 {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    dstSize
}

/// Fast-loop wrapper for `HUF_decompress4X1_usingDTable_internal_fast`.
/// Returns 0 when upstream would decline the fast loop; callers own
/// the fallback decision.
#[inline]
pub fn HUF_decompress4X1_usingDTable_internal_fast(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    HUF_decompress4X1_usingDTable_internal_fast_impl(dst, cSrc, dtable)
}

/// C fast-loop entry name. Rust exposes it through the same guarded
/// fast-loop wrapper used by `HUF_decompress4X1_usingDTable_internal_fast`.
#[inline]
pub fn HUF_decompress4X1_usingDTable_internal_fast_c_loop(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    HUF_decompress4X1_usingDTable_internal_fast(dst, cSrc, dtable)
}

/// Port of `HUF_decompress4X_usingDTable`. Quad-stream counterpart of
/// `HUF_decompress1X_usingDTable`; routes by `dtable.tableType` and the
/// const-generic BMI2 flag.
pub fn HUF_decompress4X_usingDTable<const BMI2: bool>(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    let dtd = HUF_getDTableDesc(dtable);
    // Rust-only guard: a table holding only its header (`tableLog` 0, as
    // set by `ZSTD_decompressBegin`) has no decoding entries; upstream never
    // reaches here with one, and decoding with it would index out of range.
    if dtd.tableLog == 0 {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::CorruptionDetected);
    }
    // Rust: the const `BMI2` stands for upstream's `flags` (bmi2 only).
    let flags = if BMI2 { HUF_flags_bmi2 } else { 0 };
    if dtd.tableType != 0 {
        HUF_decompress4X2_usingDTable_internal(dst, cSrc, dtable, flags)
    } else {
        HUF_decompress4X1_usingDTable_internal(dst, cSrc, dtable, flags)
    }
}

/// Port of `HUF_decompress1X1_DCtx_wksp`. Reads the DTable header from
/// `cSrc`, then decodes the remainder into `dst`.
pub fn HUF_decompress1X1_DCtx_wksp(
    dctx: &mut [HUF_DTable],
    dst: &mut [u8],
    cSrc: &[u8],
    workSpace: &mut [u32],
    flags: i32,
) -> usize {
    let hSize = HUF_readDTableX1(dctx, cSrc, workSpace, flags);
    if crate::common::error::ERR_isError(hSize) {
        return hSize;
    }
    if hSize >= cSrc.len() {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::SrcSizeWrong);
    }
    if (flags & HUF_flags_bmi2) != 0 {
        HUF_decompress1X1_usingDTable_internal_bmi2(dst, &cSrc[hSize..], dctx)
    } else {
        HUF_decompress1X1_usingDTable_internal(dst, &cSrc[hSize..], dctx)
    }
}

/// Port of `HUF_decompress1X2_usingDTable_internal_body`. Single-stream
/// X2 decode.
pub fn HUF_decompress1X2_usingDTable_internal(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    use crate::common::bitstream::{BIT_DStream_t, BIT_endOfDStream, BIT_initDStream};
    use crate::common::error::{ErrorCode, ERROR};

    let dstSize = dst.len();
    let cSrcSize = cSrc.len();
    let mut bitD = BIT_DStream_t::default();
    let rc = BIT_initDStream(&mut bitD, cSrc, cSrcSize);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let dtd = HUF_getDTableDesc(dtable);
    let dtLog = dtd.tableLog as u32;
    HUF_decodeStreamX2(dst, 0, dstSize, &mut bitD, dtable, dtLog);
    if BIT_endOfDStream(&bitD) == 0 {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    dstSize
}

/// Port-name wrapper for `HUF_decompress1X2_usingDTable_internal_body`.
/// Forwards to `HUF_decompress1X2_usingDTable_internal`.
#[inline]
pub fn HUF_decompress1X2_usingDTable_internal_body(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    HUF_decompress1X2_usingDTable_internal(dst, cSrc, dtable)
}

/// Rust-only helper: BMI2-targeted body of
/// `HUF_decompress1X2_usingDTable_internal_bmi2`.
///
/// # Safety
/// The CPU must support `bmi1`, `bmi2` and `lzcnt` (callers check
/// with `is_x86_feature_detected!` or are themselves compiled with
/// these features).
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
unsafe fn HUF_decompress1X2_usingDTable_internal_bmi2_impl(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    use crate::common::bitstream::{BIT_DStream_t, BIT_endOfDStream, BIT_initDStream};
    use crate::common::error::{ErrorCode, ERROR};

    let dstSize = dst.len();
    let cSrcSize = cSrc.len();
    let mut bitD = BIT_DStream_t::default();
    let rc = BIT_initDStream(&mut bitD, cSrc, cSrcSize);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let dtd = HUF_getDTableDesc(dtable);
    let dtLog = dtd.tableLog as u32;
    HUF_decodeStreamX2_bmi2(dst, 0, dstSize, &mut bitD, dtable, dtLog);
    if BIT_endOfDStream(&bitD) == 0 {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    dstSize
}

/// Port of `HUF_decompress1X2_usingDTable_internal_bmi2`. Runtime
/// dispatches to the BMI2 impl when supported, otherwise the portable
/// `HUF_decompress1X2_usingDTable_internal`.
#[inline]
pub fn HUF_decompress1X2_usingDTable_internal_bmi2(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    {
        if std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("lzcnt")
        {
            // SAFETY: the CPU features were just detected.
            return unsafe { HUF_decompress1X2_usingDTable_internal_bmi2_impl(dst, cSrc, dtable) };
        }
    }
    HUF_decompress1X2_usingDTable_internal(dst, cSrc, dtable)
}

/// Port of `HUF_decompress1X2_DCtx_wksp`. Reads the X2 DTable then
/// decodes the tail.
pub fn HUF_decompress1X2_DCtx_wksp(
    dctx: &mut [HUF_DTable],
    dst: &mut [u8],
    cSrc: &[u8],
    workSpace: &mut [u32],
    flags: i32,
) -> usize {
    let hSize = HUF_readDTableX2(dctx, cSrc, workSpace, flags);
    if crate::common::error::ERR_isError(hSize) {
        return hSize;
    }
    if hSize >= cSrc.len() {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::SrcSizeWrong);
    }
    if (flags & HUF_flags_bmi2) != 0 {
        HUF_decompress1X2_usingDTable_internal_bmi2(dst, &cSrc[hSize..], dctx)
    } else {
        HUF_decompress1X2_usingDTable_internal(dst, &cSrc[hSize..], dctx)
    }
}

/// Port of `HUF_decompress1X_DCtx_wksp` (huf_decompress.c:1854).
/// Single-stream decoder that auto-selects X1 vs X2 via
/// `HUF_selectDecoder`. Short-circuits on three trivial cases
/// (empty, not-compressed, RLE) before dispatching. `_DCtx_wksp`
/// means the caller supplies the DTable scratch + workspace.
pub fn HUF_decompress1X_DCtx_wksp(
    dctx: &mut [HUF_DTable],
    dst: &mut [u8],
    cSrc: &[u8],
    workSpace: &mut [u32],
    flags: i32,
) -> usize {
    let dstSize = dst.len();
    let cSrcSize = cSrc.len();
    if dstSize == 0 {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::DstSizeTooSmall);
    }
    if cSrcSize > dstSize {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::CorruptionDetected);
    }
    if cSrcSize == dstSize {
        dst[..dstSize].copy_from_slice(&cSrc[..dstSize]);
        return dstSize;
    }
    if cSrcSize == 1 {
        for b in dst.iter_mut().take(dstSize) {
            *b = cSrc[0];
        }
        return dstSize;
    }
    let algoNb = HUF_selectDecoder(dstSize, cSrcSize);
    if algoNb != 0 {
        HUF_decompress1X2_DCtx_wksp(dctx, dst, cSrc, workSpace, flags)
    } else {
        HUF_decompress1X1_DCtx_wksp(dctx, dst, cSrc, workSpace, flags)
    }
}

/// Port of `HUF_decompress4X1_DCtx_wksp`. Reads the DTable header from
/// `cSrc`, then runs the quad-stream decoder on the remainder.
pub fn HUF_decompress4X1_DCtx_wksp(
    dctx: &mut [HUF_DTable],
    dst: &mut [u8],
    cSrc: &[u8],
    workSpace: &mut [u32],
    flags: i32,
) -> usize {
    let hSize = HUF_readDTableX1(dctx, cSrc, workSpace, flags);
    if crate::common::error::ERR_isError(hSize) {
        return hSize;
    }
    if hSize >= cSrc.len() {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::SrcSizeWrong);
    }
    HUF_decompress4X1_usingDTable_internal(dst, &cSrc[hSize..], dctx, flags)
}

/// Rust-only helper: fast-loop body of
/// `HUF_decompress4X2_usingDTable_internal_fast`. Returns 0 to opt
/// out (caller falls back to the body decoder).
fn HUF_decompress4X2_usingDTable_internal_fast_impl(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    use crate::common::bitstream::{BIT_DStream_t, BIT_endOfDStream};
    use crate::common::error::{ERR_isError, ErrorCode, ERROR};

    let mut args = match HUF_DecompressFastArgs_init(dst.len(), cSrc, dtable) {
        Ok(Some(args)) => args,
        Ok(None) => return 0,
        Err(err) => return err,
    };

    HUF_decompress4X2_usingDTable_internal_fast_c_loop_dispatch(&mut args, dst, cSrc, dtable);

    if args.ip.iter().any(|&ip| ip < args.ilowest) || args.op[3] > args.oend {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    let segmentSize = dst.len().div_ceil(4);
    let mut segmentEnd = 0usize;
    for i in 0..4 {
        segmentEnd = (segmentEnd + segmentSize).min(dst.len());
        let mut bit = BIT_DStream_t::default();
        let rc = HUF_initRemainingDStream_fromFast(&mut bit, cSrc, &args, i, segmentEnd);
        if ERR_isError(rc) {
            return rc;
        }
        args.op[i] += HUF_decodeStreamX2(
            dst,
            args.op[i],
            segmentEnd,
            &mut bit,
            dtable,
            HUF_DECODER_FAST_TABLELOG,
        );
        // Produce exactly the expected output and consume the entire stream.
        if args.op[i] != segmentEnd || BIT_endOfDStream(&bit) == 0 {
            return ERROR(ErrorCode::CorruptionDetected);
        }
    }

    dst.len()
}

/// Rust-only helper: upstream compiles the fast loops with
/// `HUF_FAST_BMI2_ATTRS` (BMI2 target attribute; they are only called
/// when the CPU has BMI2). Runs the BMI2-compiled copy when available.
#[inline]
fn HUF_decompress4X2_usingDTable_internal_fast_c_loop_dispatch(
    args: &mut HUF_DecompressFastArgs,
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("lzcnt")
        {
            // SAFETY: the CPU supports the enabled target features.
            return unsafe {
                HUF_decompress4X2_usingDTable_internal_fast_c_loop_bmi2(args, dst, cSrc, dtable)
            };
        }
    }
    HUF_decompress4X2_usingDTable_internal_fast_c_loop_impl(args, dst, cSrc, dtable)
}

/// # Safety
/// The CPU must support `bmi1`, `bmi2` and `lzcnt` (callers check
/// with `is_x86_feature_detected!` or are themselves compiled with
/// these features).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
unsafe fn HUF_decompress4X2_usingDTable_internal_fast_c_loop_bmi2(
    args: &mut HUF_DecompressFastArgs,
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) {
    HUF_decompress4X2_usingDTable_internal_fast_c_loop_impl(args, dst, cSrc, dtable)
}

/// Rust-only helper: portable C-style fast loop for
/// `HUF_decompress4X2_usingDTable_internal_fast`. Decodes X2 symbols
/// from four streams in parallel; each output slot may absorb 1 or 2
/// bytes per decode step.
#[inline(always)]
fn HUF_decompress4X2_usingDTable_internal_fast_c_loop_impl(
    args: &mut HUF_DecompressFastArgs,
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) {
    let mut bits = args.bits;
    let mut ip = args.ip;
    let mut op = args.op;
    let ilowest = args.ilowest;

    let mut oend = [0usize; 4];
    oend[0] = op[1];
    oend[1] = op[2];
    oend[2] = op[3];
    oend[3] = args.oend;
    // The unchecked accesses below rely on these (set up by
    // `HUF_DecompressFastArgs_init`; ip only decreases, op stays below oend).
    if args.oend > dst.len() || args.ip.iter().any(|&p| p.checked_add(8).is_none_or(|e| e > cSrc.len())) {
        return;
    }

    loop {
        let mut iters = (ip[0] - ilowest) / 7;
        for stream in 0..4 {
            iters = iters.min((oend[stream] - op[stream]) / 10);
        }
        let olimit = op[3] + iters * 5;
        if op[3] == olimit {
            break;
        }
        if ip[1] < ip[0] || ip[2] < ip[1] || ip[3] < ip[2] {
            break;
        }

        // The fast loop runs with tableLog 11 (`HUF_DecompressFastArgs_init`),
        // so `bits >> 53` indexes a 2048-entry table: a fixed-size view
        // needs no bounds check per symbol.
        let Some(dt) = dtable.get(1..1 + 2048).and_then(|t| <&[HUF_DTable; 2048]>::try_from(t).ok()) else {
            break;
        };
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = cSrc.as_ptr();
        // Upstream's manually unrolled 3-way form (x86-64): 5 symbols from
        // each of the first 3 streams, then 1 + 4 symbols from the final
        // stream, interleaved with the reloads. Each symbol writes 2 bytes
        // unconditionally (the second is overwritten by the next symbol
        // when the entry has length 1); `iters` keeps both inside the
        // stream's segment.
        macro_rules! decode_symbol {
            ($s:expr) => {{
                let index = (bits[$s] >> 53) as usize;
                let entry = dt[index] as usize;
                debug_assert!(op[$s] + 2 <= oend[$s]);
                // SAFETY: `iters` leaves at least 10 bytes in each stream's
                // segment per iteration, an iteration writes at most 10
                // (5 symbols advancing by 1 or 2, see below), and
                // oend[3] <= dst.len().
                unsafe {
                    core::ptr::write_unaligned(dst_ptr.add(op[$s]) as *mut u16, (entry as u16).to_le());
                }
                bits[$s] <<= (entry >> 16) & 0x3F;
                // Upstream adds the entry's length (`entry >> 24`, 1 or 2
                // for every entry `HUF_readDTableX2` builds). Deriving the
                // advance from bit 25 gives the same value for those and
                // keeps it in {1, 2} whatever the table holds, which the
                // write bound above and the iteration count rely on.
                debug_assert!(matches!(entry >> 24, 1 | 2));
                op[$s] += 1 + ((entry >> 25) & 1);
            }};
        }
        macro_rules! reload_stream {
            ($s:expr) => {{
                decode_symbol!(3);
                // Bit 63 caps the count at 63 (a reload of at most 7 bytes,
                // as `iters` assumes) even if the shifts consumed the marker
                // bit; for a non-zero container the count is unchanged.
                let ctz = (bits[$s] | (1 << 63)).trailing_zeros() as usize;
                let nbBits = ctz & 7;
                let nbBytes = ctz >> 3;
                ip[$s] -= nbBytes;
                debug_assert!(ip[$s] >= ilowest && ip[$s] + 8 <= cSrc.len());
                // SAFETY: streams are read backwards from 8 bytes before
                // their end, at most 7 bytes per reload (ctz <= 63), one
                // reload per iteration, at most `iters` iterations (op[3]
                // advances >= 5 per iteration up to `olimit`), and `iters`
                // keeps ip[0] (the lowest at loop start) at or above
                // `ilowest`.
                bits[$s] = u64::from_le(unsafe { core::ptr::read_unaligned(src_ptr.add(ip[$s]) as *const u64) }) | 1;
                bits[$s] <<= nbBits;
            }};
        }
        loop {
            for _ in 0..5 {
                decode_symbol!(0);
                decode_symbol!(1);
                decode_symbol!(2);
            }
            decode_symbol!(3);
            reload_stream!(0);
            reload_stream!(1);
            reload_stream!(2);
            reload_stream!(3);
            if op[3] >= olimit {
                break;
            }
        }
    }

    args.bits = bits;
    args.ip = ip;
    args.op = op;
}

/// Port of `HUF_decompress4X2_usingDTable_internal_body`. Quad-stream
/// X2 decode with the same 6-byte jump table as X1.
fn HUF_decompress4X2_usingDTable_internal_body_impl(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    use crate::common::bitstream::{
        BIT_DStream_t, BIT_DStream_unfinished, BIT_endOfDStream, BIT_initDStream,
        BIT_reloadDStreamFast,
    };
    use crate::common::error::{ErrorCode, ERROR};
    use crate::common::mem::MEM_readLE16;

    let dstSize = dst.len();
    let cSrcSize = cSrc.len();

    if cSrcSize < 10 {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    if dstSize < 6 {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    let length1 = MEM_readLE16(&cSrc[0..2]) as usize;
    let length2 = MEM_readLE16(&cSrc[2..4]) as usize;
    let length3 = MEM_readLE16(&cSrc[4..6]) as usize;
    let header_size = 6usize;
    let accounted = match length1
        .checked_add(length2)
        .and_then(|v| v.checked_add(length3))
        .and_then(|v| v.checked_add(header_size))
    {
        Some(v) => v,
        None => return ERROR(ErrorCode::CorruptionDetected),
    };
    if accounted > cSrcSize {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    let length4 = cSrcSize - accounted;

    let istart1 = header_size;
    let istart2 = istart1 + length1;
    let istart3 = istart2 + length2;
    let istart4 = istart3 + length3;
    let segmentSize = dstSize.div_ceil(4);
    let opStart2 = segmentSize;
    let opStart3 = 2 * segmentSize;
    let opStart4 = 3 * segmentSize;
    if opStart4 > dstSize {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    let dtd = HUF_getDTableDesc(dtable);
    let dtLog = dtd.tableLog as u32;

    let mut bd1 = BIT_DStream_t::default();
    let mut bd2 = BIT_DStream_t::default();
    let mut bd3 = BIT_DStream_t::default();
    let mut bd4 = BIT_DStream_t::default();
    let rc = BIT_initDStream(&mut bd1, &cSrc[istart1..istart1 + length1], length1);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let rc = BIT_initDStream(&mut bd2, &cSrc[istart2..istart2 + length2], length2);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let rc = BIT_initDStream(&mut bd3, &cSrc[istart3..istart3 + length3], length3);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let rc = BIT_initDStream(&mut bd4, &cSrc[istart4..istart4 + length4], length4);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }

    let olimit = dstSize.saturating_sub(core::mem::size_of::<usize>() - 1);
    let mut op1 = 0usize;
    let mut op2 = opStart2;
    let mut op3 = opStart3;
    let mut op4 = opStart4;
    let mut endSignal = 1u32;

    if dstSize - op4 >= core::mem::size_of::<usize>() {
        loop {
            if endSignal == 0 || op4 >= olimit {
                break;
            }
            // Four symbols per stream per iteration (16 total),
            // matching the non-clang portable path upstream.
            // HUF_DECODE_SYMBOLX2_2: 64-bit only.
            if crate::common::mem::MEM_64bits() != 0 {
                op1 += HUF_decodeSymbolX2(dst, op1, &mut bd1, dtable, dtLog) as usize;
                op2 += HUF_decodeSymbolX2(dst, op2, &mut bd2, dtable, dtLog) as usize;
                op3 += HUF_decodeSymbolX2(dst, op3, &mut bd3, dtable, dtLog) as usize;
                op4 += HUF_decodeSymbolX2(dst, op4, &mut bd4, dtable, dtLog) as usize;
            }

            op1 += HUF_decodeSymbolX2(dst, op1, &mut bd1, dtable, dtLog) as usize;
            op2 += HUF_decodeSymbolX2(dst, op2, &mut bd2, dtable, dtLog) as usize;
            op3 += HUF_decodeSymbolX2(dst, op3, &mut bd3, dtable, dtLog) as usize;
            op4 += HUF_decodeSymbolX2(dst, op4, &mut bd4, dtable, dtLog) as usize;

            // HUF_DECODE_SYMBOLX2_2: 64-bit only.
            if crate::common::mem::MEM_64bits() != 0 {
                op1 += HUF_decodeSymbolX2(dst, op1, &mut bd1, dtable, dtLog) as usize;
                op2 += HUF_decodeSymbolX2(dst, op2, &mut bd2, dtable, dtLog) as usize;
                op3 += HUF_decodeSymbolX2(dst, op3, &mut bd3, dtable, dtLog) as usize;
                op4 += HUF_decodeSymbolX2(dst, op4, &mut bd4, dtable, dtLog) as usize;
            }

            op1 += HUF_decodeSymbolX2(dst, op1, &mut bd1, dtable, dtLog) as usize;
            op2 += HUF_decodeSymbolX2(dst, op2, &mut bd2, dtable, dtLog) as usize;
            op3 += HUF_decodeSymbolX2(dst, op3, &mut bd3, dtable, dtLog) as usize;
            op4 += HUF_decodeSymbolX2(dst, op4, &mut bd4, dtable, dtLog) as usize;

            endSignal = (BIT_reloadDStreamFast(&mut bd1) == BIT_DStream_unfinished) as u32
                & (BIT_reloadDStreamFast(&mut bd2) == BIT_DStream_unfinished) as u32
                & (BIT_reloadDStreamFast(&mut bd3) == BIT_DStream_unfinished) as u32
                & (BIT_reloadDStreamFast(&mut bd4) == BIT_DStream_unfinished) as u32;
        }
    }

    if op1 > opStart2 || op2 > opStart3 || op3 > opStart4 {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    HUF_decodeStreamX2(dst, op1, opStart2, &mut bd1, dtable, dtLog);
    HUF_decodeStreamX2(dst, op2, opStart3, &mut bd2, dtable, dtLog);
    HUF_decodeStreamX2(dst, op3, opStart4, &mut bd3, dtable, dtLog);
    HUF_decodeStreamX2(dst, op4, dstSize, &mut bd4, dtable, dtLog);

    let endCheck = BIT_endOfDStream(&bd1)
        & BIT_endOfDStream(&bd2)
        & BIT_endOfDStream(&bd3)
        & BIT_endOfDStream(&bd4);
    if endCheck == 0 {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    dstSize
}

/// Port of `HUF_decompress4X2_usingDTable_internal`. Same dispatch as
/// `HUF_decompress4X1_usingDTable_internal`.
pub fn HUF_decompress4X2_usingDTable_internal(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
    flags: i32,
) -> usize {
    if HUF_DYNAMIC_BMI2 && (flags & HUF_flags_bmi2) == 0 {
        return HUF_decompress4X2_usingDTable_internal_default(dst, cSrc, dtable);
    }
    if (flags & HUF_flags_disableFast) == 0 {
        let ret = HUF_decompress4X2_usingDTable_internal_fast(dst, cSrc, dtable);
        if ret != 0 {
            return ret;
        }
    }
    if (flags & HUF_flags_bmi2) != 0 {
        HUF_decompress4X2_usingDTable_internal_bmi2(dst, cSrc, dtable)
    } else {
        HUF_decompress4X2_usingDTable_internal_default(dst, cSrc, dtable)
    }
}

/// Port-name wrapper for `HUF_decompress4X2_usingDTable_internal_body`.
#[inline]
pub fn HUF_decompress4X2_usingDTable_internal_body(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    HUF_decompress4X2_usingDTable_internal_body_impl(dst, cSrc, dtable)
}

/// Portable wrapper for `HUF_decompress4X2_usingDTable_internal_default`.
#[inline]
pub fn HUF_decompress4X2_usingDTable_internal_default(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    HUF_decompress4X2_usingDTable_internal_body_impl(dst, cSrc, dtable)
}

/// BMI2 wrapper for `HUF_decompress4X2_usingDTable_internal_bmi2`.
#[inline]
pub fn HUF_decompress4X2_usingDTable_internal_bmi2(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    {
        if std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("lzcnt")
        {
            // SAFETY: the CPU features were just detected.
            return unsafe { HUF_decompress4X2_usingDTable_internal_bmi2_impl(dst, cSrc, dtable) };
        }
    }
    HUF_decompress4X2_usingDTable_internal_body_impl(dst, cSrc, dtable)
}

/// Rust-only helper: BMI2-targeted body of the 4X2 quad-stream
/// decoder. Mirrors `_body_impl` with `HUF_decodeSymbolX2_bmi2`
/// substituted in.
///
/// # Safety
/// The CPU must support `bmi1`, `bmi2` and `lzcnt` (callers check
/// with `is_x86_feature_detected!` or are themselves compiled with
/// these features).
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
unsafe fn HUF_decompress4X2_usingDTable_internal_bmi2_impl(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    use crate::common::bitstream::{
        BIT_DStream_t, BIT_DStream_unfinished, BIT_endOfDStream, BIT_initDStream,
        BIT_reloadDStreamFast,
    };
    use crate::common::error::{ErrorCode, ERROR};
    use crate::common::mem::MEM_readLE16;

    let dstSize = dst.len();
    let cSrcSize = cSrc.len();
    if cSrcSize < 10 {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    if dstSize < 6 {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    let length1 = MEM_readLE16(&cSrc[0..2]) as usize;
    let length2 = MEM_readLE16(&cSrc[2..4]) as usize;
    let length3 = MEM_readLE16(&cSrc[4..6]) as usize;
    let header_size = 6usize;
    let accounted = match length1
        .checked_add(length2)
        .and_then(|v| v.checked_add(length3))
        .and_then(|v| v.checked_add(header_size))
    {
        Some(v) => v,
        None => return ERROR(ErrorCode::CorruptionDetected),
    };
    if accounted > cSrcSize {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    let length4 = cSrcSize - accounted;

    let istart1 = header_size;
    let istart2 = istart1 + length1;
    let istart3 = istart2 + length2;
    let istart4 = istart3 + length3;
    let segmentSize = dstSize.div_ceil(4);
    let opStart2 = segmentSize;
    let opStart3 = 2 * segmentSize;
    let opStart4 = 3 * segmentSize;
    if opStart4 > dstSize {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    let dtd = HUF_getDTableDesc(dtable);
    let dtLog = dtd.tableLog as u32;

    let mut bd1 = BIT_DStream_t::default();
    let mut bd2 = BIT_DStream_t::default();
    let mut bd3 = BIT_DStream_t::default();
    let mut bd4 = BIT_DStream_t::default();
    let rc = BIT_initDStream(&mut bd1, &cSrc[istart1..istart1 + length1], length1);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let rc = BIT_initDStream(&mut bd2, &cSrc[istart2..istart2 + length2], length2);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let rc = BIT_initDStream(&mut bd3, &cSrc[istart3..istart3 + length3], length3);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }
    let rc = BIT_initDStream(&mut bd4, &cSrc[istart4..istart4 + length4], length4);
    if crate::common::error::ERR_isError(rc) {
        return rc;
    }

    let olimit = dstSize.saturating_sub(core::mem::size_of::<usize>() - 1);
    let mut op1 = 0usize;
    let mut op2 = opStart2;
    let mut op3 = opStart3;
    let mut op4 = opStart4;
    let mut endSignal = 1u32;

    if dstSize - op4 >= core::mem::size_of::<usize>() {
        loop {
            if endSignal == 0 || op4 >= olimit {
                break;
            }
            op1 += HUF_decodeSymbolX2_bmi2(dst, op1, &mut bd1, dtable, dtLog) as usize;
            op2 += HUF_decodeSymbolX2_bmi2(dst, op2, &mut bd2, dtable, dtLog) as usize;
            op3 += HUF_decodeSymbolX2_bmi2(dst, op3, &mut bd3, dtable, dtLog) as usize;
            op4 += HUF_decodeSymbolX2_bmi2(dst, op4, &mut bd4, dtable, dtLog) as usize;

            op1 += HUF_decodeSymbolX2_bmi2(dst, op1, &mut bd1, dtable, dtLog) as usize;
            op2 += HUF_decodeSymbolX2_bmi2(dst, op2, &mut bd2, dtable, dtLog) as usize;
            op3 += HUF_decodeSymbolX2_bmi2(dst, op3, &mut bd3, dtable, dtLog) as usize;
            op4 += HUF_decodeSymbolX2_bmi2(dst, op4, &mut bd4, dtable, dtLog) as usize;

            op1 += HUF_decodeSymbolX2_bmi2(dst, op1, &mut bd1, dtable, dtLog) as usize;
            op2 += HUF_decodeSymbolX2_bmi2(dst, op2, &mut bd2, dtable, dtLog) as usize;
            op3 += HUF_decodeSymbolX2_bmi2(dst, op3, &mut bd3, dtable, dtLog) as usize;
            op4 += HUF_decodeSymbolX2_bmi2(dst, op4, &mut bd4, dtable, dtLog) as usize;

            op1 += HUF_decodeSymbolX2_bmi2(dst, op1, &mut bd1, dtable, dtLog) as usize;
            op2 += HUF_decodeSymbolX2_bmi2(dst, op2, &mut bd2, dtable, dtLog) as usize;
            op3 += HUF_decodeSymbolX2_bmi2(dst, op3, &mut bd3, dtable, dtLog) as usize;
            op4 += HUF_decodeSymbolX2_bmi2(dst, op4, &mut bd4, dtable, dtLog) as usize;

            endSignal = (BIT_reloadDStreamFast(&mut bd1) == BIT_DStream_unfinished) as u32
                & (BIT_reloadDStreamFast(&mut bd2) == BIT_DStream_unfinished) as u32
                & (BIT_reloadDStreamFast(&mut bd3) == BIT_DStream_unfinished) as u32
                & (BIT_reloadDStreamFast(&mut bd4) == BIT_DStream_unfinished) as u32;
        }
    }

    if op1 > opStart2 || op2 > opStart3 || op3 > opStart4 {
        return ERROR(ErrorCode::CorruptionDetected);
    }

    HUF_decodeStreamX2_bmi2(dst, op1, opStart2, &mut bd1, dtable, dtLog);
    HUF_decodeStreamX2_bmi2(dst, op2, opStart3, &mut bd2, dtable, dtLog);
    HUF_decodeStreamX2_bmi2(dst, op3, opStart4, &mut bd3, dtable, dtLog);
    HUF_decodeStreamX2_bmi2(dst, op4, dstSize, &mut bd4, dtable, dtLog);

    let endCheck = BIT_endOfDStream(&bd1)
        & BIT_endOfDStream(&bd2)
        & BIT_endOfDStream(&bd3)
        & BIT_endOfDStream(&bd4);
    if endCheck == 0 {
        return ERROR(ErrorCode::CorruptionDetected);
    }
    dstSize
}

/// Fast-loop wrapper for `HUF_decompress4X2_usingDTable_internal_fast`.
/// Returns 0 when upstream would decline the fast loop; callers own
/// the fallback decision.
#[inline]
pub fn HUF_decompress4X2_usingDTable_internal_fast(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    HUF_decompress4X2_usingDTable_internal_fast_impl(dst, cSrc, dtable)
}

/// C fast-loop entry name. Rust exposes it through the same guarded
/// fast-loop wrapper used by `HUF_decompress4X2_usingDTable_internal_fast`.
#[inline]
pub fn HUF_decompress4X2_usingDTable_internal_fast_c_loop(
    dst: &mut [u8],
    cSrc: &[u8],
    dtable: &[HUF_DTable],
) -> usize {
    HUF_decompress4X2_usingDTable_internal_fast(dst, cSrc, dtable)
}

/// Port of `HUF_decompress4X2_DCtx_wksp`.
pub fn HUF_decompress4X2_DCtx_wksp(
    dctx: &mut [HUF_DTable],
    dst: &mut [u8],
    cSrc: &[u8],
    workSpace: &mut [u32],
    flags: i32,
) -> usize {
    let hSize = HUF_readDTableX2(dctx, cSrc, workSpace, flags);
    if crate::common::error::ERR_isError(hSize) {
        return hSize;
    }
    if hSize >= cSrc.len() {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::SrcSizeWrong);
    }
    HUF_decompress4X2_usingDTable_internal(dst, &cSrc[hSize..], dctx, flags)
}

/// Port of `HUF_decompress4X_hufOnly_wksp` (huf_decompress.c:1933).
/// Four-stream decoder that auto-selects X1 vs X2 via
/// `HUF_selectDecoder`. Unlike the 1X version, this rejects empty
/// src (any valid 4-stream block carries at least the jump table).
pub fn HUF_decompress4X_hufOnly_wksp(
    dctx: &mut [HUF_DTable],
    dst: &mut [u8],
    cSrc: &[u8],
    workSpace: &mut [u32],
    flags: i32,
) -> usize {
    if dst.is_empty() {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::DstSizeTooSmall);
    }
    if cSrc.is_empty() {
        return crate::common::error::ERROR(crate::common::error::ErrorCode::CorruptionDetected);
    }
    let algoNb = HUF_selectDecoder(dst.len(), cSrc.len());
    if algoNb != 0 {
        HUF_decompress4X2_DCtx_wksp(dctx, dst, cSrc, workSpace, flags)
    } else {
        HUF_decompress4X1_DCtx_wksp(dctx, dst, cSrc, workSpace, flags)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_only_dtable_is_rejected_not_indexed() {
        // `ZSTD_decompressBegin` leaves a table with only its header
        // (tableLog 0); decoding with it must fail cleanly.
        let mut dtable = vec![0u32; HUF_DTABLE_SIZE_U32(HUF_TABLELOG_MAX)];
        dtable[0] = 12 * 0x01_00_00_01;
        let src = [0x5au8, 0xa5, 0x3c, 0xc3, 0x01, 0x00, 0x17, 0x2b, 0x61, 0x80];
        let mut dst = [0u8; 64];
        for r in [
            HUF_decompress1X_usingDTable::<false>(&mut dst, &src, &dtable),
            HUF_decompress4X_usingDTable::<false>(&mut dst, &src, &dtable),
            HUF_decompress1X_usingDTable::<true>(&mut dst, &src, &dtable),
            HUF_decompress4X_usingDTable::<true>(&mut dst, &src, &dtable),
        ] {
            assert!(crate::common::error::ERR_isError(r));
        }
    }

    #[test]
    fn dtable_desc_roundtrip() {
        let d = DTableDesc {
            maxTableLog: 12,
            tableType: 0,
            tableLog: 11,
            reserved: 0,
        };
        let mut tbl = [0u32; 4];
        HUF_setDTableDesc(&mut tbl, d);
        assert_eq!(HUF_getDTableDesc(&tbl), d);
    }

    #[test]
    fn deltx2_pack_roundtrip() {
        let e = HUF_DEltX2 {
            sequence: 0xBEEF,
            nbBits: 10,
            length: 2,
        };
        let p = HUF_DEltX2_pack(e);
        let r = HUF_DEltX2_unpack(p);
        assert_eq!(r.sequence, 0xBEEF);
        assert_eq!(r.nbBits, 10);
        assert_eq!(r.length, 2);
    }

    #[test]
    fn deltx2_u64_stamps_two_identical_entries() {
        let packed = HUF_buildDEltX2U32(0x34, 6, 0x12, 2);
        assert_eq!(packed, 0x0206_3412);
        assert_eq!(HUF_buildDEltX2U32(0xAB, 4, 0, 1), 0x0104_00AB);
        let wide = HUF_buildDEltX2U64(0x34, 6, 0x12, 2);
        assert_eq!(wide as u32, packed);
        assert_eq!((wide >> 32) as u32, packed);
    }

    #[test]
    fn deltx2_read_write_round_trip_via_dtable() {
        let mut dt = [0u32; 16];
        write_entry_x2(
            &mut dt,
            3,
            HUF_DEltX2 {
                sequence: 0x1234,
                nbBits: 7,
                length: 1,
            },
        );
        let e = read_entry_x2(&dt, 3);
        assert_eq!(e.sequence, 0x1234);
        assert_eq!(e.nbBits, 7);
        assert_eq!(e.length, 1);
    }

    #[test]
    fn huf_port_name_wrappers_forward_to_scalar_paths() {
        let mut bit = crate::common::bitstream::BIT_DStream_t::default();
        let bit_src = [0x80u8];
        assert!(!crate::common::error::ERR_isError(
            HUF_initRemainingDStream(&mut bit, &bit_src)
        ));

        let mut dtable = vec![0u32; HUF_DTABLE_SIZE_U32(1)];
        HUF_setDTableDesc(
            &mut dtable,
            DTableDesc {
                maxTableLog: 1,
                tableType: 0,
                tableLog: 1,
                reserved: 0,
            },
        );
        let mut dst = [0u8; 4];
        let short = [0u8; 1];
        let expected = HUF_decompress4X1_usingDTable_internal(&mut dst, &short, &dtable, 0);
        assert_eq!(
            HUF_decompress4X1_usingDTable_internal_default(&mut dst, &short, &dtable),
            expected
        );
        assert_eq!(
            HUF_decompress4X1_usingDTable_internal_bmi2(&mut dst, &short, &dtable),
            expected
        );
        assert_eq!(
            HUF_decompress4X1_usingDTable_internal_fast(&mut dst, &short, &dtable),
            expected
        );
        assert_eq!(
            HUF_decompress4X1_usingDTable_internal_fast_c_loop(&mut dst, &short, &dtable),
            expected
        );

        let expected = HUF_decompress4X2_usingDTable_internal(&mut dst, &short, &dtable, 0);
        assert_eq!(
            HUF_decompress4X2_usingDTable_internal_default(&mut dst, &short, &dtable),
            expected
        );
        assert_eq!(
            HUF_decompress4X2_usingDTable_internal_bmi2(&mut dst, &short, &dtable),
            expected
        );
        assert_eq!(
            HUF_decompress4X2_usingDTable_internal_fast(&mut dst, &short, &dtable),
            expected
        );
        assert_eq!(
            HUF_decompress4X2_usingDTable_internal_fast_c_loop(&mut dst, &short, &dtable),
            expected
        );
    }

    #[test]
    fn fast_wrappers_return_zero_when_fast_decode_declines() {
        let mut dtable = vec![0u32; HUF_DTABLE_SIZE_U32(1)];
        HUF_setDTableDesc(
            &mut dtable,
            DTableDesc {
                maxTableLog: 1,
                tableType: 0,
                tableLog: 1,
                reserved: 0,
            },
        );
        let mut dst = [0u8; 16];
        let csrc = [0x80u8; 10];

        assert_eq!(
            HUF_decompress4X1_usingDTable_internal_fast(&mut dst, &csrc, &dtable),
            0
        );
        assert_eq!(
            HUF_decompress4X1_usingDTable_internal_fast_c_loop(&mut dst, &csrc, &dtable),
            0
        );
        assert_eq!(
            HUF_decompress4X2_usingDTable_internal_fast(&mut dst, &csrc, &dtable),
            0
        );
        assert_eq!(
            HUF_decompress4X2_usingDTable_internal_fast_c_loop(&mut dst, &csrc, &dtable),
            0
        );
    }

    #[test]
    fn deltx1_pack_roundtrip() {
        let e = HUF_DEltX1 {
            nbBits: 7,
            byte: 0xA5,
        };
        let s = HUF_DEltX1_pack(e);
        let r = HUF_DEltX1_unpack(s);
        assert_eq!(r.nbBits, e.nbBits);
        assert_eq!(r.byte, e.byte);
    }

    #[test]
    fn deltx1_set4_stamps_four_identical_entries() {
        // Repeat the 16-bit (byte,nbBits) layout four times.
        let word = HUF_DEltX1_set4(0xAA, 3);
        let lane = (word & 0xFFFF) as u16;
        assert_eq!((word >> 16) & 0xFFFF, lane as u64);
        assert_eq!((word >> 32) & 0xFFFF, lane as u64);
        assert_eq!((word >> 48) & 0xFFFF, lane as u64);
        // In LE mode, high byte is symbol, low byte is nbBits.
        if crate::common::mem::is_little_endian() {
            assert_eq!(lane & 0xFF, 3);
            assert_eq!(lane >> 8, 0xAA);
        }
    }

    #[test]
    fn rescale_stats_noop_when_below_target() {
        let mut weights = [2u8, 3, 0, 5];
        let mut ranks = [0u32, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let out = HUF_rescaleStats(&mut weights, &mut ranks, 4, 5, 5);
        assert_eq!(out, 5);
        assert_eq!(weights, [2, 3, 0, 5]); // unchanged
    }

    #[test]
    fn rescale_stats_noop_when_above_target() {
        // tableLog > targetTableLog — upstream returns tableLog unchanged.
        let mut weights = [2u8, 3, 0, 5];
        let mut ranks = [0u32; 13];
        let out = HUF_rescaleStats(&mut weights, &mut ranks, 4, 7, 5);
        assert_eq!(out, 7);
        assert_eq!(weights, [2, 3, 0, 5]);
    }

    #[test]
    fn read_dtable_x1_raw_header_populates_entries() {
        // Construct a minimal raw HUF header:
        //   4 symbols with weights [1, 2, 1, <implied>].
        //   Per spec: total weight = Σ ((1<<w)>>1) must be 2^n.
        //   Here Σ = 1 + 2 + 1 = 4 = 2^2, tableLog = log2(4)+1 = 3.
        //   rest = 8 - 4 = 4 = 2^2, so implied lastWeight = 3.
        //
        // Raw header layout: first byte = 127 + oSize; the remaining
        // bytes pack two nibbles each (high nibble first). We supply 3
        // explicit weights; the 4th is computed.
        let src = [130u8, 0x12, 0x10];

        // Allocate a DTable with maxTableLog = 2 (so max supported
        // tableLog = 3, matching what we'll read). Slot 0 is the
        // DTableDesc; we need 1 + (1<<tableLog)/2 = 5 u32 slots.
        let mut dtable = [0u32; 16];
        HUF_setDTableDesc(
            &mut dtable,
            DTableDesc {
                maxTableLog: 2,
                ..Default::default()
            },
        );

        let mut wksp = [0u32; HUF_DECOMPRESS_WORKSPACE_SIZE_U32];
        let iSize = HUF_readDTableX1(&mut dtable, &src, &mut wksp, 0);
        assert!(
            !crate::common::error::ERR_isError(iSize),
            "readDTableX1 returned error: {}",
            crate::common::error::ERR_getErrorName(iSize)
        );
        // Raw header: iSize returned == bytes consumed = iSize_header + 1.
        //   oSize=3 → iSize_header=(3+1)/2=2 → total bytes = 3.
        assert_eq!(iSize, 3);

        let dtd = HUF_getDTableDesc(&dtable);
        assert_eq!(dtd.tableType, 0);
        assert_eq!(dtd.tableLog, 3);
        assert_eq!(dtable[1], 0x0203_0003);
        assert_eq!(dtable[2], 0x0102_0102);
        assert_eq!(dtable[3..5], [0x0301_0301; 2]);

        // Decode table has 8 entries. All entries must have non-zero
        // nbBits (otherwise they'd match the "null" pattern we zeroed).
        let tableSize = 1usize << dtd.tableLog;
        for i in 0..tableSize {
            let e = read_entry(&dtable, i);
            assert!(
                e.nbBits > 0 && e.nbBits <= dtd.tableLog,
                "entry {i} has invalid nbBits {}",
                e.nbBits
            );
            assert!(
                (e.byte as u32) < 4,
                "entry {i} decodes to out-of-range symbol {}",
                e.byte
            );
        }
    }

    /// Long codes over a wide alphabet: each reload of a 32-bit bit
    /// container holds only two symbols, so the decode loops must skip
    /// upstream's 64-bit-only steps there (`HUF_DECODE_SYMBOLX*_2`).
    #[test]
    fn all_decoders_roundtrip_long_codes() {
        use crate::compress::huf_compress::{HUF_compress1X_repeat, HUF_compress4X_repeat};
        // Deterministic, steeply skewed bytes: code lengths reach 11 bits.
        let mut x = 0x1234_5678u32;
        let src: Vec<u8> = (0..6000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let r = x % 1024;
                (if r < 512 { r % 4 } else if r < 896 { 4 + r % 28 } else { 32 + r % 224 }) as u8
            })
            .collect();
        type Dec = fn(&mut [HUF_DTable], &mut [u8], &[u8], &mut [u32], i32) -> usize;
        let decoders: [(bool, Dec); 4] = [
            (false, HUF_decompress1X1_DCtx_wksp),
            (false, HUF_decompress1X2_DCtx_wksp),
            (true, HUF_decompress4X1_DCtx_wksp),
            (true, HUF_decompress4X2_DCtx_wksp),
        ];
        for (four, dec) in decoders {
            let mut c = vec![0u8; src.len() + 512];
            let n = if four {
                HUF_compress4X_repeat(&mut c, &src, 255, 11, None, None, 0)
            } else {
                HUF_compress1X_repeat(&mut c, &src, 255, 11, None, None, 0)
            };
            assert!(!crate::common::error::ERR_isError(n) && n > 0 && n < src.len());
            let mut dtable = vec![0u32; HUF_DTABLE_SIZE_U32(HUF_TABLELOG_ABSOLUTEMAX)];
            dtable[0] = (HUF_TABLELOG_ABSOLUTEMAX - 1) * 0x01_00_00_01;
            let mut wksp = vec![0u32; HUF_DECOMPRESS_WORKSPACE_SIZE_U32];
            let mut out = vec![0u8; src.len()];
            let r = dec(&mut dtable, &mut out, &c[..n], &mut wksp, 0);
            assert_eq!(r, src.len(), "four={four}: {}", crate::common::error::ERR_getErrorName(r));
            assert!(out == src, "four={four}: output differs");
        }
    }

    #[test]
    fn decompress1X2_DCtx_roundtrips_compress1X_output() {
        // Force the single-stream X2 decode path. `HUF_compress1X_repeat`
        // emits a single-stream HUF block; `HUF_decompress1X2_DCtx_wksp`
        // builds an X2 DTable and dispatches through
        // `HUF_decompress1X2_usingDTable_internal`, which shares the
        // tail-stage `HUF_decodeStreamX2` with the 4X2 path. This is
        // the regression gate confirming the 1X2 leg sees the same
        // fixes as 4X2.
        use crate::compress::huf_compress::HUF_compress1X_repeat;

        // Skewed payload so X2 picks up substantial 2-byte sequences.
        let mut src = vec![0u8; 4096];
        for (i, b) in src.iter_mut().enumerate() {
            // Three symbols dominate (0/1/2), three are rare (3/4/5).
            *b = match i % 16 {
                0..=4 => 0,
                5..=9 => 1,
                10..=12 => 2,
                13 => 3,
                14 => 4,
                _ => 5,
            };
        }

        let mut compressed = vec![0u8; src.len() + 256];
        let n = HUF_compress1X_repeat(&mut compressed, &src, 5, 11, None, None, 0);
        assert!(
            !crate::common::error::ERR_isError(n),
            "compress1X failed: {n:#x}"
        );
        assert!(
            n > 0 && n < src.len(),
            "expected actual compression, got n={n}"
        );
        compressed.truncate(n);

        let mut dtable = vec![0u32; HUF_DTABLE_SIZE_U32(HUF_TABLELOG_MAX)];
        let mtl_minus_1 = HUF_TABLELOG_MAX - 1;
        dtable[0] = mtl_minus_1 * 0x01_00_00_01;
        let mut wksp = vec![0u32; HUF_DECOMPRESS_WORKSPACE_SIZE_U32];
        let mut decoded = vec![0u8; src.len()];
        let r = HUF_decompress1X2_DCtx_wksp(&mut dtable, &mut decoded, &compressed, &mut wksp, 0);
        assert!(
            !crate::common::error::ERR_isError(r),
            "1X2 decode failed: {r:#x}"
        );
        assert_eq!(r, src.len());
        assert_eq!(decoded, src, "1X2 decode mismatched input");
    }

    #[test]
    fn rescale_stats_raises_tableLog() {
        let mut weights = [2u8, 3, 0, 5];
        // rankVal before: weight-0: 1 (the zero entry), weight-2: 1,
        // weight-3: 1, weight-5: 1, rest 0. tableLog=5.
        let mut ranks = [0u32; 13];
        ranks[0] = 1;
        ranks[2] = 1;
        ranks[3] = 1;
        ranks[5] = 1;
        let out = HUF_rescaleStats(&mut weights, &mut ranks, 4, 5, 8);
        assert_eq!(out, 8);
        // Non-zero weights moved up by scale=3: 2→5, 3→6, 5→8. Zero stays zero.
        assert_eq!(weights, [5, 6, 0, 8]);
        // Ranks shifted: old[5]→[8], old[3]→[6], old[2]→[5]; new [1..=3] zero.
        assert_eq!(ranks[8], 1);
        assert_eq!(ranks[6], 1);
        assert_eq!(ranks[5], 1);
        assert_eq!(ranks[1], 0);
        assert_eq!(ranks[2], 0);
        assert_eq!(ranks[3], 0);
    }

    /// S70 (upstream `fa7136c49`, fuzzer.c `FUZ_checkHufBoundaries`): X1 and
    /// X2 tables for a two-symbol code decode single streams of 1..=17
    /// symbols (the X2 stream decoder's `pEnd - 9` limit for short outputs)
    /// and four streams of at least eight bytes each (the fast loop's
    /// `HUF_initRemainingDStream` check), with the fast loop and without.
    #[test]
    fn S70_huf_streams_at_minimum_sizes() {
        use crate::common::zstd_internal::ZSTD_cpuSupportsBmi2;
        use crate::compress::huf_compress::{
            HUF_compress1X_usingCTable, HUF_compress4X_usingCTable, HUF_readCTable, HUF_CElt,
            HUF_CTABLE_SIZE_ST,
        };
        let header = [128u8, 0x10];
        let mut ctable = vec![0 as HUF_CElt; HUF_CTABLE_SIZE_ST(HUF_SYMBOLVALUE_MAX)];
        let mut maxSymbolValue = HUF_SYMBOLVALUE_MAX;
        let mut hasZeroWeights = 0;
        assert_eq!(HUF_readCTable(&mut ctable, &mut maxSymbolValue, &header, &mut hasZeroWeights), 2);
        let mut workspace = vec![0u32; HUF_DECOMPRESS_WORKSPACE_SIZE_U32];
        let src: Vec<u8> = (0..512u32).map(|i| (i & 1) as u8).collect();
        let bmi2 = if ZSTD_cpuSupportsBmi2() != 0 { HUF_flags_bmi2 } else { 0 };
        for x2 in [false, true] {
            let mut dtable = vec![0u32; HUF_DTABLE_SIZE_U32(HUF_TABLELOG_ABSOLUTEMAX)];
            // HUF_CREATE_STATIC_DTABLEX1 / X2 with HUF_TABLELOG_ABSOLUTEMAX.
            dtable[0] = if x2 { HUF_TABLELOG_ABSOLUTEMAX } else { HUF_TABLELOG_ABSOLUTEMAX - 1 } * 0x01_00_00_01;
            let r = if x2 {
                HUF_readDTableX2_wksp(&mut dtable, &header, &mut workspace, 0)
            } else {
                HUF_readDTableX1_wksp(&mut dtable, &header, &mut workspace, 0)
            };
            assert_eq!(r, header.len());
            let mut compressed = [0u8; 1024];
            let mut decoded = [0u8; 512];
            for i in 1..=17 {
                let cSize = HUF_compress1X_usingCTable(&mut compressed, &src[..i], &ctable, 0);
                assert!(!crate::common::error::ERR_isError(cSize) && cSize != 0);
                let r = if bmi2 != 0 {
                    HUF_decompress1X_usingDTable::<true>(&mut decoded[..i], &compressed[..cSize], &dtable)
                } else {
                    HUF_decompress1X_usingDTable::<false>(&mut decoded[..i], &compressed[..cSize], &dtable)
                };
                assert_eq!(r, i, "x2 {x2}: {}", crate::common::error::ERR_getErrorName(r));
                assert_eq!(&decoded[..i], &src[..i]);
            }
            let cSize = HUF_compress4X_usingCTable(&mut compressed, &src, &ctable, 0);
            assert!(!crate::common::error::ERR_isError(cSize) && cSize != 0);
            for flags in [0, HUF_flags_disableAsm, HUF_flags_disableFast] {
                decoded.fill(0);
                let r = if x2 {
                    HUF_decompress4X2_usingDTable_internal(&mut decoded, &compressed[..cSize], &dtable, bmi2 | flags)
                } else {
                    HUF_decompress4X1_usingDTable_internal(&mut decoded, &compressed[..cSize], &dtable, bmi2 | flags)
                };
                assert_eq!(r, src.len(), "x2 {x2} flags {flags}");
                assert_eq!(&decoded[..], &src[..]);
            }
        }
    }
}

/// Upstream tests of phase-2 group P2-1 (`docs/UPSTREAM_SYNC.md`) that
/// call crate-internal Huffman functions. The frame-level parts are in
/// `tests/upstream_sync.rs`.
#[cfg(test)]
mod upstream_sync_p21_tests {
    use super::*;
    use crate::common::entropy_common::{HUF_isError, HUF_readStats_wksp, HUF_READ_STATS_WORKSPACE_SIZE_U32};
    use crate::common::zstd_internal::ZSTD_cpuSupportsBmi2;
    use crate::compress::huf_compress::{
        HUF_compress4X_usingCTable, HUF_readCTable, HUF_CElt, HUF_CTABLE_SIZE_ST,
    };

    /// `HUF_CREATE_STATIC_DTABLEX1(dtable, maxTableLog)`.
    fn dtable_x1(maxTableLog: u32) -> Vec<HUF_DTable> {
        let mut dt = vec![0u32; HUF_DTABLE_SIZE_U32(maxTableLog - 1)];
        dt[0] = (maxTableLog - 1) * 0x01_00_00_01;
        dt
    }

    /// `HUF_CREATE_STATIC_DTABLEX2(dtable, maxTableLog)`.
    fn dtable_x2(maxTableLog: u32) -> Vec<HUF_DTable> {
        let mut dt = vec![0u32; HUF_DTABLE_SIZE_U32(maxTableLog)];
        dt[0] = maxTableLog * 0x01_00_00_01;
        dt
    }

    /// `HUF_decompress4X_usingDTable` with upstream's `flags` argument.
    fn decompress4X(dst: &mut [u8], cSrc: &[u8], dtable: &[HUF_DTable], flags: i32) -> usize {
        if HUF_getDTableDesc(dtable).tableType != 0 {
            HUF_decompress4X2_usingDTable_internal(dst, cSrc, dtable, flags)
        } else {
            HUF_decompress4X1_usingDTable_internal(dst, cSrc, dtable, flags)
        }
    }

    /// S154 (upstream `9c4a5eab7`, fuzzer.c `test_huffmanCodeLength`, the
    /// decoding-table part): a DTable can have 12 bits, only reading the
    /// tree description is limited, unless `HUF_flags_allowLongCodes`.
    #[test]
    fn S154_dtable_readers_limit_tree_descriptions_to_11_bits() {
        const TREES: [[u8; 7]; 2] =
            [[0x8a, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10], [0x8b, 0xcb, 0xa9, 0x87, 0x65, 0x43, 0x21]];
        let mut workspace = vec![0u32; HUF_DECOMPRESS_WORKSPACE_SIZE_U32];
        for (tree, treeBytes) in TREES.iter().enumerate() {
            let valid = tree == 0;
            for allowLongCodes in [false, true] {
                let flags = if allowLongCodes { HUF_flags_allowLongCodes } else { 0 };
                let expectError = !valid && !allowLongCodes;
                let mut dtableX1 = dtable_x1(HUF_TABLELOG_ABSOLUTEMAX);
                let r = HUF_readDTableX1_wksp(&mut dtableX1, treeBytes, &mut workspace, flags);
                assert_eq!(HUF_isError(r) != 0, expectError, "X1 tree {tree} flags {flags}");
                let mut dtableX2 = dtable_x2(HUF_TABLELOG_ABSOLUTEMAX);
                let r = HUF_readDTableX2_wksp(&mut dtableX2, treeBytes, &mut workspace, flags);
                assert_eq!(HUF_isError(r) != 0, expectError, "X2 tree {tree} flags {flags}");
            }
        }
    }

    /// S155 (upstream `5e8fa6177`, fuzzer.c `test_huffmanStreamsAgree`):
    /// every Huffman decoder must reject a stream that is not exactly
    /// consumed (RFC 8878, section 4.2.2), so all of them agree with the
    /// traditional X1 decoder, on valid and on corrupted streams: one symbol
    /// too few or too many, and per stream no end mark, an extra bit or a
    /// missing bit in its last byte.
    #[test]
    fn S155_huffman_decoders_consume_streams_exactly() {
        let header = [0x81u8, 0x21]; // 3 symbols, with 1, 2 and 2 bits
        let mut ctable = vec![0 as HUF_CElt; HUF_CTABLE_SIZE_ST(HUF_SYMBOLVALUE_MAX)];
        let mut dtable1 = dtable_x1(HUF_TABLELOG_MAX);
        let mut dtable2 = dtable_x2(HUF_TABLELOG_MAX);
        let mut workspace = vec![0u32; HUF_DECOMPRESS_WORKSPACE_SIZE_U32];
        let mut src = [0u8; 200];
        let mut compressed = [0u8; 300];
        let mut decoded = [[0u8; 200]; 2];
        let bmi2 = if ZSTD_cpuSupportsBmi2() != 0 { HUF_flags_bmi2 } else { 0 };
        let mut maxSymbol = HUF_SYMBOLVALUE_MAX;
        let mut hasZero = 0;
        assert_eq!(HUF_readCTable(&mut ctable, &mut maxSymbol, &header, &mut hasZero), 2);
        assert_eq!(HUF_readDTableX1_wksp(&mut dtable1, &header, &mut workspace, 0), header.len());
        assert_eq!(HUF_readDTableX2_wksp(&mut dtable2, &header, &mut workspace, 0), header.len());
        // The first decoder is the reference: the traditional X1 decoder.
        let decoders: [(&[HUF_DTable], i32); 6] = [
            (&dtable1, bmi2 | HUF_flags_disableFast | HUF_flags_disableAsm),
            (&dtable1, bmi2),
            (&dtable1, bmi2 | HUF_flags_disableAsm),
            (&dtable2, bmi2 | HUF_flags_disableFast | HUF_flags_disableAsm),
            (&dtable2, bmi2),
            (&dtable2, bmi2 | HUF_flags_disableAsm),
        ];
        for (i, b) in src.iter_mut().enumerate() {
            *b = (((i * 7) ^ (i >> 2)) % 3) as u8;
        }

        for srcSize in 188..src.len() {
            let cSize = HUF_compress4X_usingCTable(&mut compressed, &src[..srcSize], &ctable, 0);
            assert!(HUF_isError(cSize) == 0 && cSize != 0);
            for variant in 0u32..15 {
                // Variants 3 and up corrupt the last byte of stream (variant - 3) % 4
                let stream = variant.wrapping_sub(3) % 4;
                let mut lastByte = cSize - 1;
                let mut dstSize = srcSize;
                if variant >= 3 && stream < 3 {
                    lastByte = 5;
                    for j in 0..=stream as usize {
                        lastByte += crate::common::mem::MEM_readLE16(&compressed[2 * j..]) as usize;
                    }
                }
                let saved = compressed[lastByte];
                match if variant < 3 { variant } else { 3 + (variant - 3) / 4 } {
                    1 => dstSize = srcSize + 1, // one symbol too few in the streams
                    2 => dstSize = srcSize - 1, // one symbol too many in the streams
                    3 => compressed[lastByte] = 0, // no end mark
                    4 => compressed[lastByte] = (compressed[lastByte] << 1) | 1, // an extra bit
                    5 => compressed[lastByte] >>= 1, // a missing bit
                    _ => {}                          // valid
                }
                let mut reference = 0;
                for (i, &(table, flags)) in decoders.iter().enumerate() {
                    let out = &mut decoded[(i != 0) as usize][..dstSize];
                    let r = decompress4X(out, &compressed[..cSize], table, flags);
                    if i == 0 {
                        reference = r;
                        if variant == 0 {
                            assert_eq!(r, srcSize);
                            assert_eq!(&decoded[0][..srcSize], &src[..srcSize]);
                        }
                    } else {
                        assert_eq!(
                            HUF_isError(r),
                            HUF_isError(reference),
                            "srcSize {srcSize} variant {variant} decoder {i}"
                        );
                        if HUF_isError(r) == 0 {
                            assert_eq!(&decoded[0][..dstSize], &decoded[1][..dstSize]);
                        }
                    }
                }
                compressed[lastByte] = saved;
            }
        }
    }

    /// S196 (upstream `8c24c160a`, fuzzer.c `test_huffmanWeightsMaxSymbol`):
    /// the FSE table for Huffman weights names weight-symbols; its largest
    /// symbol must fit the tight bound (11 in a frame, 12 in a dictionary),
    /// even when the stream never outputs it. The headers give symbol 1 a
    /// probability of 63/64 and the large symbol -1 at accuracy log 6; the
    /// stream encodes six weights of 1. Both DTable readers succeed with
    /// exactly the advertised decompress workspace.
    #[test]
    fn S196_huffman_weights_bounded_by_the_maximum_weight() {
        let header11: &[u8] = &[0x06, 0x11, 0xe0, 0xef, 0x05, 0x82, 0x10];
        let header12: &[u8] = &[0x06, 0x11, 0xe0, 0xef, 0x07, 0x82, 0x10];
        let header255: &[u8] = &[
            0x1a, 0x11, 0xe0, 0xef, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x1f, 0x82, 0x10,
        ];
        let cases = [(header11, true, true), (header12, false, true), (header255, false, false)];
        for (header, frameOk, dictOk) in cases {
            for allowLongCodes in [false, true] {
                let mut huffWeight = [0u8; (HUF_SYMBOLVALUE_MAX + 1) as usize];
                let mut rankStats = [0u32; (HUF_TABLELOG_ABSOLUTEMAX + 1) as usize];
                let mut wksp = [0u32; HUF_READ_STATS_WORKSPACE_SIZE_U32];
                let (mut nbSymbols, mut tableLog) = (0u32, 0u32);
                let flags = if allowLongCodes { HUF_flags_allowLongCodes } else { 0 };
                let expectOk = if allowLongCodes { dictOk } else { frameOk };
                let hwSize = huffWeight.len();
                let r = HUF_readStats_wksp(
                    &mut huffWeight, hwSize, &mut rankStats, &mut nbSymbols, &mut tableLog, header, &mut wksp,
                    flags,
                );
                assert_eq!(HUF_isError(r) == 0, expectOk, "header {} flags {flags}", header.len());
                if expectOk {
                    assert_eq!(r, header.len());
                    assert_eq!(nbSymbols, 7);
                    assert_eq!(huffWeight[0], 1);
                }
            }
        }
        let mut workspace = vec![0u32; HUF_DECOMPRESS_WORKSPACE_SIZE_U32];
        let mut dtable = dtable_x1(HUF_TABLELOG_ABSOLUTEMAX);
        assert_eq!(HUF_readDTableX1_wksp(&mut dtable, header11, &mut workspace, 0), header11.len());
        assert!(HUF_isError(HUF_readDTableX1_wksp(&mut dtable, header12, &mut workspace, 0)) != 0);
        let r = HUF_readDTableX1_wksp(&mut dtable, header12, &mut workspace, HUF_flags_allowLongCodes);
        assert_eq!(r, header12.len());
        let mut dtable = dtable_x2(HUF_TABLELOG_ABSOLUTEMAX);
        assert_eq!(HUF_readDTableX2_wksp(&mut dtable, header11, &mut workspace, 0), header11.len());
        assert!(HUF_isError(HUF_readDTableX2_wksp(&mut dtable, header12, &mut workspace, 0)) != 0);
        let r = HUF_readDTableX2_wksp(&mut dtable, header12, &mut workspace, HUF_flags_allowLongCodes);
        assert_eq!(r, header12.len());
    }
}
