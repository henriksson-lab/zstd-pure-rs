//! Translation of `lib/compress/zstd_fast.c` (strategy 1). Single-
//! hash-table match finder. Both phases are ported:
//!   - `ZSTD_fillHashTable` seeds the hash with the start of the
//!     block,
//!   - `ZSTD_compressBlock_fast` runs the main emit loop.
//!
//! Rust signature note: upstream's `end` argument is a `void*` into
//! the caller's source buffer; we accept an explicit `&[u8]` slice
//! representing the full source region.

#![allow(non_snake_case)]
#![allow(clippy::type_complexity)]

use crate::common::mem::MEM_read32;
use crate::compress::match_state::{
    ZSTD_MatchState_t, ZSTD_comparePackedTags, ZSTD_index_overlap_check, ZSTD_window_hasExtDict,
    ZSTD_writeTaggedIndex, ZSTD_SHORT_CACHE_TAG_BITS,
};
use crate::compress::seq_store::{
    SeqStore_t, ZSTD_storeSeq, OFFSET_TO_OFFBASE, REPCODE_TO_OFFBASE, ZSTD_REP_NUM,
};
use crate::compress::zstd_hashes::{
    ZSTD_count_2segments, ZSTD_count_2segments_unchecked, ZSTD_count_unchecked, ZSTD_hash4,
    ZSTD_hash5, ZSTD_hash6, ZSTD_hash7, ZSTD_hash8, ZSTD_hashPtr,
};
#[cfg(debug_assertions)]
use std::sync::OnceLock;

/// Upstream `kSearchStrength` — controls how aggressively the
/// match finder widens its step when mismatches are common.
pub const kSearchStrength: u32 = 8;

/// Port of `ZSTD_getLowestPrefixIndex`. Given the current index, the
/// match state, and the active windowLog, returns the smallest
/// back-reference index the encoder may emit without crossing out of
/// the window.
pub fn ZSTD_getLowestPrefixIndex(ms: &ZSTD_MatchState_t, curr: u32, windowLog: u32) -> u32 {
    let maxDistance = 1u32 << windowLog;
    let lowestValid = ms.window.dictLimit;
    let withinWindow = if curr.wrapping_sub(lowestValid) > maxDistance {
        curr.wrapping_sub(maxDistance)
    } else {
        lowestValid
    };
    let isDictionary = ms.loadedDictEnd != 0;
    if isDictionary {
        lowestValid
    } else {
        withinWindow
    }
}

/// Port of `ZSTD_getLowestMatchIndex`. Like `getLowestPrefixIndex`
/// but anchored at `lowLimit` rather than `dictLimit`, so ext-dict
/// matches below the prefix stay valid too. Used by matchers that
/// can reference the ext-dict (opt parser, lazy+dictMatchState).
pub fn ZSTD_getLowestMatchIndex(ms: &ZSTD_MatchState_t, curr: u32, windowLog: u32) -> u32 {
    let maxDistance = 1u32 << windowLog;
    let lowestValid = ms.window.lowLimit;
    let withinWindow = if curr.wrapping_sub(lowestValid) > maxDistance {
        curr.wrapping_sub(maxDistance)
    } else {
        lowestValid
    };
    if ms.loadedDictEnd != 0 {
        lowestValid
    } else {
        withinWindow
    }
}

/// Port of `ZSTD_match4Found_branch` — validates a candidate match
/// via an explicit early-out branch + 32-bit compare. Faster than the
/// CMOV-friendly variant when `match_idx >= idx_low_limit` is
/// well-predicted (typical case for large windows where matches
/// usually fall within window). Upstream picks this form when
/// `windowLog >= 19`.
///
/// # Safety
///
/// `current_pos + 4 <= buf.len()`. The candidate is read only when
/// `match_pos < current_pos`, so the same bound covers it.
#[inline(always)]
pub unsafe fn ZSTD_match4Found_branch(
    buf: &[u8],
    current_pos: usize,
    match_pos: usize,
    match_idx: u32,
    idx_low_limit: u32,
) -> bool {
    if match_idx < idx_low_limit || match_pos >= current_pos {
        return false;
    }
    // SAFETY: `match_pos < current_pos` (checked above) and
    // `current_pos + 4 <= buf.len()` (contract), so both 4-byte reads are
    // in `buf`.
    let m = unsafe { (buf.as_ptr().wrapping_add(match_pos) as *const u32).read_unaligned() };
    let c = unsafe { (buf.as_ptr().wrapping_add(current_pos) as *const u32).read_unaligned() };
    m == c
}

/// Port of `ZSTD_match4Found_cmov`. Mirrors upstream's CMOV-friendly
/// formulation: load 4 bytes either from `match_pos` (when in-range)
/// or from a fixed dummy buffer; then compare. The select-then-load
/// pattern compiles to CMOV on x86-64, replacing the branch on
/// `match_idx < idx_low_limit` with a predicated address swap. The
/// hot fast-path in `ZSTD_compressBlock_fast_noDict_generic` calls
/// this thousands of times per block; eliminating the unpredictable
/// branch is a measurable win when the matchTable returns stale
/// out-of-window indices.
///
/// # Safety
///
/// `current_pos + 4 <= buf.len()`. The real candidate is read only when
/// `match_pos < current_pos`; otherwise the read goes to a 4-byte dummy.
#[inline(always)]
pub unsafe fn ZSTD_match4Found_cmov(
    buf: &[u8],
    current_pos: usize,
    match_pos: usize,
    match_idx: u32,
    idx_low_limit: u32,
) -> bool {
    static DUMMY: [u8; 4] = [0x12, 0x34, 0x56, 0x78];
    // Mirror upstream's `ZSTD_selectAddr(matchIdx, idxLowLimit, real,
    // dummy)`: pick the read source via a CMOV-style predicate, then
    // unconditionally load 4 bytes from it. The slice-bounds-check
    // version emits a `cmp/jb` pair before each load, breaking CMOV
    // codegen. Caller ensures: when the candidate is in-range and
    // before `current_pos`, `match_pos + 4 ≤ buf.len()`. `current_pos`
    // is `ip0`, which is similarly ≤ ilimit < buf.len() - 4.
    let real_ptr = buf.as_ptr().wrapping_add(match_pos);
    let dummy_ptr = DUMMY.as_ptr();
    let in_range = match_idx >= idx_low_limit && match_pos < current_pos;
    let m_ptr = if in_range { real_ptr } else { dummy_ptr };
    let c_ptr = buf.as_ptr().wrapping_add(current_pos);
    // SAFETY: `m_ptr` is either DUMMY (4 bytes valid) or
    // `buf[match_pos..match_pos+4]`, chosen only when `match_pos <
    // current_pos`. `c_ptr` is `buf[current_pos..current_pos+4]`, in
    // range by this function's contract.
    let m = unsafe { (m_ptr as *const u32).read_unaligned() };
    let c = unsafe { (c_ptr as *const u32).read_unaligned() };
    if m != c {
        return false;
    }
    in_range
}

/// Upstream `HASH_READ_SIZE` — the hash reads 8 bytes at a time.
pub const HASH_READ_SIZE: usize = 8;

#[cfg(debug_assertions)]
#[derive(Clone, Copy)]
enum ZSTD_fastTraceRange {
    Index { start: usize, end: usize },
    Rel { start: usize, end: usize },
}

#[cfg(debug_assertions)]
fn ZSTD_fastTraceConfig() -> Option<ZSTD_fastTraceRange> {
    static CONFIG: OnceLock<Option<ZSTD_fastTraceRange>> = OnceLock::new();
    *CONFIG.get_or_init(|| {
        std::env::var_os("ZSTD_TRACE_FAST")?;
        let index_start = std::env::var("ZSTD_TRACE_FAST_INDEX_START")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        let index_end = std::env::var("ZSTD_TRACE_FAST_INDEX_END")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        if let (Some(start), Some(end)) = (index_start, index_end) {
            return Some(ZSTD_fastTraceRange::Index { start, end });
        }
        let start = std::env::var("ZSTD_TRACE_FAST_REL_START")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let end = std::env::var("ZSTD_TRACE_FAST_REL_END")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(usize::MAX);
        Some(ZSTD_fastTraceRange::Rel { start, end })
    })
}

#[cfg(debug_assertions)]
#[inline(always)]
fn ZSTD_fastTraceEnabled(istart: usize, pos: usize, index: u32) -> bool {
    match ZSTD_fastTraceConfig() {
        Some(ZSTD_fastTraceRange::Index { start, end }) => {
            let index = index as usize;
            index >= start && index <= end
        }
        Some(ZSTD_fastTraceRange::Rel { start, end }) => {
            let rel = pos.wrapping_sub(istart);
            rel >= start && rel <= end
        }
        None => false,
    }
}

#[cfg(not(debug_assertions))]
#[inline(always)]
fn ZSTD_fastTraceEnabled(_istart: usize, _pos: usize, _index: u32) -> bool {
    false
}

/// Port of `ZSTD_dictTableLoadMethod_e`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZSTD_dictTableLoadMethod_e {
    ZSTD_dtlm_fast = 0,
    ZSTD_dtlm_full = 1,
}

/// Port of `ZSTD_tableFillPurpose_e`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZSTD_tableFillPurpose_e {
    ZSTD_tfp_forCCtx = 0,
    ZSTD_tfp_forCDict = 1,
}

/// Port of `ZSTD_fillHashTableForCDict`. Called when seeding a
/// digested dictionary; uses the short-cache tagged-index format and
/// typically runs with `ZSTD_dtlm_full` to load extras.
pub fn ZSTD_fillHashTableForCDict(
    ms: &mut ZSTD_MatchState_t,
    src: &[u8],
    dtlm: ZSTD_dictTableLoadMethod_e,
) {
    let hBits = ms.cParams.hashLog + ZSTD_SHORT_CACHE_TAG_BITS;
    let mls = ms.cParams.minMatch;
    let fastHashFillStep: u32 = 3;

    let src_end = src.len();
    if src_end < HASH_READ_SIZE {
        return;
    }
    let iend = src_end - HASH_READ_SIZE;

    debug_assert!(ms.nextToUpdate >= ms.window.base_offset);
    let mut ip = ms.nextToUpdate.wrapping_sub(ms.window.base_offset) as usize;
    while ip + (fastHashFillStep as usize) < iend + 2 {
        let curr = ms.window.base_offset.wrapping_add(ip as u32);
        let hash0 = ZSTD_hashPtr(&src[ip..], hBits, mls);
        ZSTD_writeTaggedIndex(&mut ms.hashTable, hash0, curr);
        if dtlm != ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast {
            for p in 1..fastHashFillStep as usize {
                let hash = ZSTD_hashPtr(&src[ip + p..], hBits, mls);
                let slot = hash >> ZSTD_SHORT_CACHE_TAG_BITS;
                if ms.hashTable[slot] == 0 {
                    ZSTD_writeTaggedIndex(&mut ms.hashTable, hash, curr.wrapping_add(p as u32));
                }
            }
        }
        ip += fastHashFillStep as usize;
    }
}

/// Port of `ZSTD_fillHashTableForCCtx`. Called for a fresh compression
/// context.
pub fn ZSTD_fillHashTableForCCtx(
    ms: &mut ZSTD_MatchState_t,
    src: &[u8],
    dtlm: ZSTD_dictTableLoadMethod_e,
) {
    let hBits = ms.cParams.hashLog;
    let mls = ms.cParams.minMatch;
    let fastHashFillStep: u32 = 3;

    let src_end = src.len();
    if src_end < HASH_READ_SIZE {
        return;
    }
    let iend = src_end - HASH_READ_SIZE;

    debug_assert!(ms.nextToUpdate >= ms.window.base_offset);
    let mut ip = ms.nextToUpdate.wrapping_sub(ms.window.base_offset) as usize;
    while ip + (fastHashFillStep as usize) < iend + 2 {
        let curr = ms.window.base_offset.wrapping_add(ip as u32);
        let hash0 = ZSTD_hashPtr(&src[ip..], hBits, mls);
        ms.hashTable[hash0] = curr;
        if dtlm != ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast {
            for p in 1..fastHashFillStep as usize {
                let hash = ZSTD_hashPtr(&src[ip + p..], hBits, mls);
                if ms.hashTable[hash] == 0 {
                    ms.hashTable[hash] = curr.wrapping_add(p as u32);
                }
            }
        }
        ip += fastHashFillStep as usize;
    }
}

/// Port of `ZSTD_compressBlock_fast_noDict_generic`. Mirrors
/// upstream's four-cursor (`ip0..ip3`) pipelined scan, including the
/// repcode-at-`ip2` fast path and the staggered hash-table updates
/// that keep the pipeline coherent across match exits.
///
/// Scans `src[istart..]`, treating `src[0..istart]` as already-
/// processed history (the hashTable entries for those positions
/// remain valid back-references). Emits sequences + literals into
/// `seqStore` from `anchor=istart`. `ms.window.base_offset` is the
/// absolute index offset: positions
/// `[base_off+0..base_off+src.len()]` identify bytes in the source.
///
/// Returns the length of the final "tail" literals segment (bytes
/// after the last emitted sequence that the entropy stage will
/// copy verbatim).
pub fn ZSTD_compressBlock_fast_noDict_generic(
    ms: &mut ZSTD_MatchState_t,
    seqStore: &mut SeqStore_t,
    rep: &mut [u32; ZSTD_REP_NUM],
    src: &[u8],
    istart: usize,
    mls: u32,
) -> usize {
    // Dispatch on (`mls`, `useCmov`). Upstream's `ZSTD_GEN_FAST_FN`
    // generates 4×2 = 8 specializations: 4 minMatch values × 2 match
    // predicates (CMOV-friendly select-then-load vs explicit branch).
    // The CMOV form is faster when the `matchIdx >= idx_low_limit`
    // predicate is unpredictable (small windows). The branch form is
    // faster when the predicate is well-predicted (large windows where
    // matches are typically in-window). Upstream picks the branch
    // variant when `windowLog >= 19`, which is the common case for
    // multi-MB inputs like silesia.
    let use_cmov = ms.cParams.windowLog < 19;
    if use_cmov {
        match mls {
            5 => ZSTD_compressBlock_fast_noDict_generic_mls::<5, true>(
                ms, seqStore, rep, src, istart,
            ),
            6 => ZSTD_compressBlock_fast_noDict_generic_mls::<6, true>(
                ms, seqStore, rep, src, istart,
            ),
            7 => ZSTD_compressBlock_fast_noDict_generic_mls::<7, true>(
                ms, seqStore, rep, src, istart,
            ),
            _ => ZSTD_compressBlock_fast_noDict_generic_mls::<4, true>(
                ms, seqStore, rep, src, istart,
            ),
        }
    } else {
        match mls {
            5 => ZSTD_compressBlock_fast_noDict_generic_mls::<5, false>(
                ms, seqStore, rep, src, istart,
            ),
            6 => ZSTD_compressBlock_fast_noDict_generic_mls::<6, false>(
                ms, seqStore, rep, src, istart,
            ),
            7 => ZSTD_compressBlock_fast_noDict_generic_mls::<7, false>(
                ms, seqStore, rep, src, istart,
            ),
            _ => ZSTD_compressBlock_fast_noDict_generic_mls::<4, false>(
                ms, seqStore, rep, src, istart,
            ),
        }
    }
}

/// MLS+CMOV-monomorphized core of `ZSTD_compressBlock_fast_noDict_generic`.
/// Mirrors upstream's `ZSTD_GEN_FAST_FN(noDict, MLS, useCmov)` template
/// expansions; const generics let LLVM inline the hash width and match
/// predicate for the same generated specialization set.
#[inline(never)]
fn ZSTD_compressBlock_fast_noDict_generic_mls<const MLS: u32, const USE_CMOV: bool>(
    ms: &mut ZSTD_MatchState_t,
    seqStore: &mut SeqStore_t,
    rep: &mut [u32; ZSTD_REP_NUM],
    src: &[u8],
    istart: usize,
) -> usize {
    let hlog = ms.cParams.hashLog;
    let windowLog = ms.cParams.windowLog;
    let stepSize = ms
        .cParams
        .targetLength
        .wrapping_add((ms.cParams.targetLength == 0) as u32)
        .wrapping_add(1) as usize;

    let base_off = ms.window.base_offset;
    let srcSize = src.len();
    let endIndex = base_off.wrapping_add(srcSize as u32);
    // The slice-backed no-dict path cannot dereference match indices
    // before the current slice base, even if older ring-window indices
    // remain in the hash table.
    let prefixStartIndex = ZSTD_getLowestPrefixIndex(ms, endIndex, windowLog).max(base_off);
    debug_assert!(prefixStartIndex >= base_off);
    let prefixStart = prefixStartIndex.wrapping_sub(base_off) as usize;
    let iend = srcSize;
    let ilimit = iend.saturating_sub(HASH_READ_SIZE);

    let mut anchor = istart;
    let mut ip0 = istart;
    // Upstream: skip byte 0 so the first match candidate can look back.
    if ip0 == prefixStart {
        ip0 += 1;
    }

    let mut rep_offset1 = rep[0];
    let mut rep_offset2 = rep[1];
    let mut offsetSaved1: u32 = 0;
    let mut offsetSaved2: u32 = 0;
    {
        let curr = base_off.wrapping_add(ip0 as u32);
        let windowLow = ZSTD_getLowestPrefixIndex(ms, curr, windowLog).max(base_off);
        let maxRep = curr.wrapping_sub(windowLow);
        if rep_offset2 > maxRep {
            offsetSaved2 = rep_offset2;
            rep_offset2 = 0;
        }
        if rep_offset1 > maxRep {
            offsetSaved1 = rep_offset1;
            rep_offset1 = 0;
        }
    }

    let kStepIncr = 1usize << (kSearchStrength - 1);

    // Hoist `ms.hashTable` into a local `&mut [u32]` for the duration
    // of the search+emit loop. Mirrors upstream's
    // `U32* const hashTable = ms->hashTable;` at function entry.
    // Without this, every per-byte `ms.hashTable[h]` chases the Vec
    // pointer through the matchState struct each iteration —
    // measurable overhead on the L1 inner loop.
    // Raw pointer: `ms` is not touched again until the function returns,
    // so no reference to the table is created while it is live. Every
    // `hashTable.add(h)` below uses a hash of `hlog = ms.cParams.hashLog`
    // bits, and `ZSTD_reset_matchState` keeps `ms.hashTable.len() ==
    // 1 << ms.cParams.hashLog` (a failed reset leaves the context in
    // `ZSTDcs_created`, which refuses to compress).
    // Rust: keep the table bound local to this function. A no-op after
    // `ZSTD_reset_matchState` (which sizes the table to exactly
    // `1 << hashLog`); the hashes return values `< 1 << hlog` for
    // `1 <= hlog <= 32`. Once per block, outside the search loop.
    assert!((1..=32).contains(&hlog));
    if ms.hashTable.len() < (1usize << hlog) {
        ms.hashTable.resize(1usize << hlog, 0);
    }
    let hashTable = ms.hashTable.as_mut_ptr();
    'search: loop {
        let mut step = stepSize;
        let mut nextStep = ip0 + kStepIncr;
        let mut ip1 = ip0 + 1;
        let mut ip2 = ip0 + step;
        let mut ip3 = ip2 + 1;

        if ip3 >= ilimit {
            break 'search;
        }

        // SAFETY: outer-loop check `ip3 < ilimit = iend - 8` gives
        // `ip0 < ilimit - 1 < iend - 8`, so `ip0 + 8 < iend = src.len()`.
        // `ip1 = ip0 + 1` is similarly bounded. `MLS` is in {4,5,6,7}
        // — for MLS=4 we need 4 bytes, else 8.
        let mut hash0 = unsafe {
            let p = src.as_ptr().wrapping_add(ip0);
            match MLS {
                5 => ZSTD_hash5((p as *const u64).read_unaligned().to_le(), hlog, 0),
                6 => ZSTD_hash6((p as *const u64).read_unaligned().to_le(), hlog, 0),
                7 => ZSTD_hash7((p as *const u64).read_unaligned().to_le(), hlog, 0),
                8 => ZSTD_hash8((p as *const u64).read_unaligned().to_le(), hlog, 0),
                _ => ZSTD_hash4((p as *const u32).read_unaligned().to_le(), hlog, 0) as usize,
            }
        };
        // SAFETY: `ip1 = ip0 + 1 < ip3 < ilimit`, same bound as `hash0`.
        let mut hash1 = unsafe {
            let p = src.as_ptr().wrapping_add(ip1);
            match MLS {
                5 => ZSTD_hash5((p as *const u64).read_unaligned().to_le(), hlog, 0),
                6 => ZSTD_hash6((p as *const u64).read_unaligned().to_le(), hlog, 0),
                7 => ZSTD_hash7((p as *const u64).read_unaligned().to_le(), hlog, 0),
                8 => ZSTD_hash8((p as *const u64).read_unaligned().to_le(), hlog, 0),
                _ => ZSTD_hash4((p as *const u32).read_unaligned().to_le(), hlog, 0) as usize,
            }
        };
        // SAFETY: every hash value is bounded by `1 << hlog`, and
        // `hashTable.len() == 1 << hlog` by allocation. The slice
        // bounds check is a per-iter `cmp 0x20(%rsp), %rax; jae`
        // pair (~7% of L1 cycles) that LLVM can't elide because it
        // doesn't track the post-shift hash value range.
        let mut matchIdx = unsafe { *hashTable.add(hash0) };
        let mut current0: u32;

        // Search-only inner loop. Mirrors upstream's structure where a
        // `goto _offset` / `goto _match` from the search body lands at a
        // single shared emit block outside the loop. By breaking out of
        // this loop with the match info as a tuple, the search loop body
        // is ~50 lines (vs ~250 lines with three inlined match-emit tails),
        // shrinking the I-cache footprint of the hot search path.
        let (match0, mut mLength, offcode) = loop {
            current0 = base_off.wrapping_add(ip0 as u32);
            // SAFETY: hash0 < (1 << hlog) == hashTable.len(), by hash
            // construction. See top-of-loop comment on `matchIdx`.
            unsafe {
                *hashTable.add(hash0) = current0;
            }

            // Repcode check at ip2. Mirror upstream's
            // `const U32 rval = MEM_read32(ip2 - rep_offset1);` exactly:
            // a single unconditional pointer subtract, no address select.
            // When `rep_offset1 == 0` this reads `ip2` itself (harmless —
            // the compare result is masked off by `& (rep_offset1 > 0)`);
            // when `rep_offset1 > 0` it was clamped to `<= maxRep` in the
            // preamble so `ip2 - rep_offset1 >= prefixStart`. Dropping the
            // `if rep_safe { … } else { ip2 }` select removes a CMOV from
            // the hottest loop body (this check runs every search step).
            // SAFETY: loop invariant `ip3 < ilimit = iend - 8` gives
            // `ip2 + 4 < iend - 4 ≤ src.len()`. `rep_offset1` is 0, the
            // incoming rep clamped to `maxRep = curr(start) - windowLow` with
            // `windowLow >= base_off`, or `ip0 - match0` of an accepted match
            // (`match0 >= 0`); positions only grow, so `ip2 - rep_offset1 >=
            // 0` and the 4-byte read stays in `src`.
            let rep_read_pos = ip2.wrapping_sub(rep_offset1 as usize);
            let rep_rval =
                unsafe { (src.as_ptr().wrapping_add(rep_read_pos) as *const u32).read_unaligned() };
            let rep_cval =
                unsafe { (src.as_ptr().wrapping_add(ip2) as *const u32).read_unaligned() };
            if ZSTD_fastTraceEnabled(istart, ip2, base_off.wrapping_add(ip2 as u32)) {
                eprintln!(
                    "zstd-rs-fast stage=rep istart={} rel={} ip={} current0={} anchor_rel={} rep1={} rep2={} eq={} hash0={} hash1={} matchIdx={} prefixStartIndex={}",
                    istart,
                    ip2.wrapping_sub(istart),
                    ip2,
                    base_off.wrapping_add(ip2 as u32),
                    anchor.wrapping_sub(istart),
                    rep_offset1,
                    rep_offset2,
                    rep_rval == rep_cval,
                    hash0,
                    hash1,
                    matchIdx,
                    prefixStartIndex
                );
            }
            if (rep_rval == rep_cval) & (rep_offset1 > 0) {
                ip0 = ip2;
                let mut match0 = ip0 - rep_offset1 as usize;
                let back = usize::from(ip0 > 0 && match0 > 0 && src[ip0 - 1] == src[match0 - 1]);
                ip0 -= back;
                match0 -= back;
                if ZSTD_fastTraceEnabled(istart, ip0, base_off.wrapping_add(ip0 as u32)) {
                    eprintln!(
                        "zstd-rs-fast-match branch=rep istart={} rel={} ip={} match_rel={} match_ip={} lit={} mLength={} offcode={} rep1={} rep2={}",
                        istart,
                        ip0.wrapping_sub(istart),
                        ip0,
                        match0.wrapping_sub(istart),
                        match0,
                        ip0.wrapping_sub(anchor),
                        back + 4,
                        REPCODE_TO_OFFBASE(1),
                        rep_offset1,
                        rep_offset2
                    );
                }
                // SAFETY: hash1 < hashTable.len() as above.
                unsafe {
                    *hashTable.add(hash1) = base_off.wrapping_add(ip1 as u32);
                }
                break (match0, back + 4, REPCODE_TO_OFFBASE(1));
            }

            // First hash check at ip0. `USE_CMOV` selects between the
            // branchless (CMOV-friendly) and explicit-branch predicate
            // — upstream uses branch for large windows where the
            // `matchIdx >= prefixStartIndex` test is well-predicted.
            let match0_pos = matchIdx.wrapping_sub(base_off) as usize;
            // SAFETY: `ip0 < ip3 < ilimit = iend - 8`, so `ip0 + 4 <= src.len()`.
            let match0_found = unsafe {
                if USE_CMOV {
                    ZSTD_match4Found_cmov(src, ip0, match0_pos, matchIdx, prefixStartIndex)
                } else {
                    ZSTD_match4Found_branch(src, ip0, match0_pos, matchIdx, prefixStartIndex)
                }
            };
            if ZSTD_fastTraceEnabled(istart, ip0, current0) {
                eprintln!(
                    "zstd-rs-fast stage=hash0 istart={} rel={} ip={} current0={} anchor_rel={} hash0={} hash1={} matchIdx={} match_rel={} match_ip={} prefixStartIndex={} found={} rep1={} rep2={}",
                    istart,
                    ip0.wrapping_sub(istart),
                    ip0,
                    current0,
                    anchor.wrapping_sub(istart),
                    hash0,
                    hash1,
                    matchIdx,
                    match0_pos.wrapping_sub(istart),
                    match0_pos,
                    prefixStartIndex,
                    match0_found,
                    rep_offset1,
                    rep_offset2
                );
            }
            if match0_found {
                // SAFETY: `hash1 < 1 << hlog == hashTable.len()`.
                unsafe {
                    *hashTable.add(hash1) = base_off.wrapping_add(ip1 as u32);
                }
                let mut match0 = match0_pos;
                rep_offset2 = rep_offset1;
                rep_offset1 = (ip0 - match0) as u32;
                let offcode = OFFSET_TO_OFFBASE(rep_offset1);
                let mut mLength = 4;
                while ip0 > anchor && match0 > prefixStart && src[ip0 - 1] == src[match0 - 1] {
                    ip0 -= 1;
                    match0 -= 1;
                    mLength += 1;
                }
                if ZSTD_fastTraceEnabled(istart, ip0, base_off.wrapping_add(ip0 as u32)) {
                    eprintln!(
                        "zstd-rs-fast-match branch=hash0 istart={} rel={} ip={} match_rel={} match_ip={} lit={} mLength={} offcode={} rep1={} rep2={}",
                        istart,
                        ip0.wrapping_sub(istart),
                        ip0,
                        match0.wrapping_sub(istart),
                        match0,
                        ip0.wrapping_sub(anchor),
                        mLength,
                        offcode,
                        rep_offset1,
                        rep_offset2
                    );
                }
                break (match0, mLength, offcode);
            }

            // Shift positions for the second hash check.
            // SAFETY: `hash1 < 1 << hlog == hashTable.len()`.
            matchIdx = unsafe { *hashTable.add(hash1) };
            hash0 = hash1;
            // SAFETY: `ip2 < ilimit = iend - 8` by loop invariant, so
            // `ip2 + 8 < iend = src.len()`.
            hash1 = unsafe {
                let p = src.as_ptr().wrapping_add(ip2);
                match MLS {
                    5 => ZSTD_hash5((p as *const u64).read_unaligned().to_le(), hlog, 0),
                    6 => ZSTD_hash6((p as *const u64).read_unaligned().to_le(), hlog, 0),
                    7 => ZSTD_hash7((p as *const u64).read_unaligned().to_le(), hlog, 0),
                    8 => ZSTD_hash8((p as *const u64).read_unaligned().to_le(), hlog, 0),
                    _ => ZSTD_hash4((p as *const u32).read_unaligned().to_le(), hlog, 0) as usize,
                }
            };
            ip0 = ip1;
            ip1 = ip2;
            ip2 = ip3;

            current0 = base_off.wrapping_add(ip0 as u32);
            // SAFETY: `hash0 < 1 << hlog == hashTable.len()`.
            unsafe {
                *hashTable.add(hash0) = current0;
            }

            // Second hash check at the shifted ip0.
            let match0_pos2 = matchIdx.wrapping_sub(base_off) as usize;
            // SAFETY: `ip0 < ip3 < ilimit = iend - 8`, so `ip0 + 4 <= src.len()`.
            let match0_found2 = unsafe {
                if USE_CMOV {
                    ZSTD_match4Found_cmov(src, ip0, match0_pos2, matchIdx, prefixStartIndex)
                } else {
                    ZSTD_match4Found_branch(src, ip0, match0_pos2, matchIdx, prefixStartIndex)
                }
            };
            if ZSTD_fastTraceEnabled(istart, ip0, current0) {
                eprintln!(
                    "zstd-rs-fast stage=hash1 istart={} rel={} ip={} current0={} anchor_rel={} hash0={} hash1={} matchIdx={} match_rel={} match_ip={} prefixStartIndex={} found={} rep1={} rep2={}",
                    istart,
                    ip0.wrapping_sub(istart),
                    ip0,
                    current0,
                    anchor.wrapping_sub(istart),
                    hash0,
                    hash1,
                    matchIdx,
                    match0_pos2.wrapping_sub(istart),
                    match0_pos2,
                    prefixStartIndex,
                    match0_found2,
                    rep_offset1,
                    rep_offset2
                );
            }
            if match0_found2 {
                if step <= 4 {
                    // SAFETY: `hash1 < 1 << hlog == hashTable.len()`.
                    unsafe {
                        *hashTable.add(hash1) = base_off.wrapping_add(ip1 as u32);
                    }
                }
                let mut match0 = matchIdx.wrapping_sub(base_off) as usize;
                rep_offset2 = rep_offset1;
                rep_offset1 = (ip0 - match0) as u32;
                let offcode = OFFSET_TO_OFFBASE(rep_offset1);
                let mut mLength = 4;
                while ip0 > anchor && match0 > prefixStart && src[ip0 - 1] == src[match0 - 1] {
                    ip0 -= 1;
                    match0 -= 1;
                    mLength += 1;
                }
                if ZSTD_fastTraceEnabled(istart, ip0, base_off.wrapping_add(ip0 as u32)) {
                    eprintln!(
                        "zstd-rs-fast-match branch=hash1 istart={} rel={} ip={} match_rel={} match_ip={} lit={} mLength={} offcode={} rep1={} rep2={}",
                        istart,
                        ip0.wrapping_sub(istart),
                        ip0,
                        match0.wrapping_sub(istart),
                        match0,
                        ip0.wrapping_sub(anchor),
                        mLength,
                        offcode,
                        rep_offset1,
                        rep_offset2
                    );
                }
                break (match0, mLength, offcode);
            }

            // No match: step-advance and loop again. When we reach
            // `ilimit`, exit the outer search entirely (skipping emit).
            // SAFETY: `hash1 < 1 << hlog == hashTable.len()`.
            matchIdx = unsafe { *hashTable.add(hash1) };
            hash0 = hash1;
            // SAFETY: `ip2 < ilimit = iend - 8` by loop invariant.
            hash1 = unsafe {
                let p = src.as_ptr().wrapping_add(ip2);
                match MLS {
                    5 => ZSTD_hash5((p as *const u64).read_unaligned().to_le(), hlog, 0),
                    6 => ZSTD_hash6((p as *const u64).read_unaligned().to_le(), hlog, 0),
                    7 => ZSTD_hash7((p as *const u64).read_unaligned().to_le(), hlog, 0),
                    8 => ZSTD_hash8((p as *const u64).read_unaligned().to_le(), hlog, 0),
                    _ => ZSTD_hash4((p as *const u32).read_unaligned().to_le(), hlog, 0) as usize,
                }
            };
            ip0 = ip1;
            ip1 = ip2;
            ip2 = ip0 + step;
            ip3 = ip1 + step;

            if ip2 >= nextStep {
                step += 1;
                crate::common::zstd_internal::prefetchSliceByte(src, ip1 + 64);
                crate::common::zstd_internal::prefetchSliceByte(src, ip1 + 128);
                nextStep += kStepIncr;
            }
            if ip3 >= ilimit {
                break 'search;
            }
        };

        // Shared emit tail (mirrors upstream's `_match` label).
        // SAFETY: `match0 < ip0` for every branch above (rep: `rep_offset1 > 0`;
        // hash: `match4Found` requires `match_pos < ip0`; the backward extension
        // moves both down together), so every match-side read trails the
        // input-side read, which `ZSTD_count_unchecked` bounds by `iend`.
        mLength += unsafe { ZSTD_count_unchecked(src, ip0 + mLength, match0 + mLength, iend) };
        // `&src[anchor..]` (not `..ip0`) gives storeSeq's wildcopy a
        // 16-byte over-read window past the literal end.
        ZSTD_storeSeq(seqStore, ip0 - anchor, &src[anchor..], offcode, mLength);
        ip0 += mLength;
        anchor = ip0;
        if ip0 <= ilimit {
            // Hash table fill at curr0+2 (for next iter's first hash).
            let curr_plus2_pos = current0.wrapping_sub(base_off).wrapping_add(2) as usize;
            // SAFETY: `current0` is the search position `ip0_s` that found
            // the match, and the bounded `ip3` is at least 2 past it
            // (stepSize >= 2), so `ip0_s + 2 < ilimit = iend - 8` and 8
            // bytes are readable at `curr_plus2_pos`.
            let h = unsafe {
                let p = src.as_ptr().wrapping_add(curr_plus2_pos);
                match MLS {
                    5 => ZSTD_hash5((p as *const u64).read_unaligned().to_le(), hlog, 0),
                    6 => ZSTD_hash6((p as *const u64).read_unaligned().to_le(), hlog, 0),
                    7 => ZSTD_hash7((p as *const u64).read_unaligned().to_le(), hlog, 0),
                    8 => ZSTD_hash8((p as *const u64).read_unaligned().to_le(), hlog, 0),
                    _ => ZSTD_hash4((p as *const u32).read_unaligned().to_le(), hlog, 0) as usize,
                }
            };
            // SAFETY: `h < 1 << hlog == hashTable.len()`.
            unsafe {
                *hashTable.add(h) = current0.wrapping_add(2);
            }
            // SAFETY: `ip0 <= ilimit = iend - 8` gives `ip0 - 2 + 8 <= iend`;
            // after a stored match, `ip0 >= anchor + 4`, so `ip0 >= 2`.
            let h = unsafe {
                let p = src.as_ptr().wrapping_add(ip0 - 2);
                match MLS {
                    5 => ZSTD_hash5((p as *const u64).read_unaligned().to_le(), hlog, 0),
                    6 => ZSTD_hash6((p as *const u64).read_unaligned().to_le(), hlog, 0),
                    7 => ZSTD_hash7((p as *const u64).read_unaligned().to_le(), hlog, 0),
                    8 => ZSTD_hash8((p as *const u64).read_unaligned().to_le(), hlog, 0),
                    _ => ZSTD_hash4((p as *const u32).read_unaligned().to_le(), hlog, 0) as usize,
                }
            };
            // SAFETY: `h < 1 << hlog == hashTable.len()`.
            unsafe {
                *hashTable.add(h) = base_off.wrapping_add((ip0 - 2) as u32);
            }
            while ip0 <= ilimit && rep_offset2 > 0 {
                // SAFETY: `ip0 ≤ ilimit = iend - 8`, so `ip0 + 4 ≤ iend
                // = src.len()`; `ip0 - rep_offset2 ≤ ip0` so same bound, and
                // `ip0 - rep_offset2 >= 0` because `rep_offset2` is the
                // clamped incoming rep or an offset accepted at an earlier
                // position (see the rep read in the search loop).
                let cval =
                    unsafe { (src.as_ptr().wrapping_add(ip0) as *const u32).read_unaligned() };
                let rval = unsafe {
                    (src.as_ptr()
                        .wrapping_add(ip0.wrapping_sub(rep_offset2 as usize))
                        as *const u32)
                        .read_unaligned()
                };
                if cval != rval {
                    break;
                }
                // SAFETY: `ip0 + 4 <= iend` and `ip0 + 4 - rep_offset2 < ip0 + 4`
                // (`rep_offset2 > 0`), so the match side trails the input side.
                let rLength = unsafe {
                    ZSTD_count_unchecked(src, ip0 + 4, ip0 + 4 - rep_offset2 as usize, iend)
                } + 4;
                std::mem::swap(&mut rep_offset1, &mut rep_offset2);
                // SAFETY: `ip0 ≤ ilimit = iend - 8`, so 8 bytes are readable.
                let h = unsafe {
                    let p = src.as_ptr().wrapping_add(ip0);
                    match MLS {
                        5 => ZSTD_hash5((p as *const u64).read_unaligned().to_le(), hlog, 0),
                        6 => ZSTD_hash6((p as *const u64).read_unaligned().to_le(), hlog, 0),
                        7 => ZSTD_hash7((p as *const u64).read_unaligned().to_le(), hlog, 0),
                        8 => ZSTD_hash8((p as *const u64).read_unaligned().to_le(), hlog, 0),
                        _ => {
                            ZSTD_hash4((p as *const u32).read_unaligned().to_le(), hlog, 0) as usize
                        }
                    }
                };
                // SAFETY: h < (1 << hlog) == hashTable.len(), by hash construction.
                unsafe {
                    *hashTable.add(h) = base_off.wrapping_add(ip0 as u32);
                }
                ZSTD_storeSeq(
                    seqStore,
                    0,
                    &src[anchor..anchor],
                    REPCODE_TO_OFFBASE(1),
                    rLength,
                );
                ip0 += rLength;
                anchor = ip0;
            }
        }
    }

    // Save repcodes for the next block, restoring any we zeroed in
    // the preamble.
    let offsetSaved2_final = if offsetSaved1 != 0 && rep_offset1 != 0 {
        offsetSaved1
    } else {
        offsetSaved2
    };
    rep[0] = if rep_offset1 != 0 {
        rep_offset1
    } else {
        offsetSaved1
    };
    rep[1] = if rep_offset2 != 0 {
        rep_offset2
    } else {
        offsetSaved2_final
    };

    iend - anchor
}

/// Port of `ZSTD_compressBlock_fast`. The public no-dict entry:
/// dispatches on `cParams.minMatch`, with dedicated dict-match-state
/// and ext-dict siblings implemented separately below.
///
/// Rust block-compressor signature (all strategies): `window` is the memory
/// upstream's `window.base` points into (`window[0]` has index
/// `ms.window.base_offset`) and ends at the block end; the block is
/// `window[istart..]`. `dictBase` is the memory `window.dictBase` points
/// into (`dictBase[0]` has index `ms.window.dictBase_offset`).
pub fn ZSTD_compressBlock_fast(
    ms: &mut ZSTD_MatchState_t,
    seqStore: &mut SeqStore_t,
    rep: &mut [u32; ZSTD_REP_NUM],
    window: &[u8],
    _dictBase: &[u8],
    istart: usize,
) -> usize {
    let mml = ms.cParams.minMatch;
    ZSTD_compressBlock_fast_noDict_generic(ms, seqStore, rep, window, istart, mml)
}

/// Port of `ZSTD_compressBlock_fast_dictMatchState`. Public entry for
/// the fast strategy when a digested dictionary is attached; dispatches
/// to `ZSTD_compressBlock_fast_dictMatchState_generic` on `minMatch`.
pub fn ZSTD_compressBlock_fast_dictMatchState(
    ms: &mut ZSTD_MatchState_t,
    seqStore: &mut SeqStore_t,
    rep: &mut [u32; ZSTD_REP_NUM],
    window: &[u8],
    dictBase: &[u8],
    istart: usize,
) -> usize {
    ZSTD_compressBlock_fast_dictMatchState_generic(ms, seqStore, rep, window, dictBase, istart)
}

/// Port of `ZSTD_compressBlock_fast_dictMatchState_generic`.
pub fn ZSTD_compressBlock_fast_dictMatchState_generic(
    ms: &mut ZSTD_MatchState_t,
    seqStore: &mut SeqStore_t,
    rep: &mut [u32; ZSTD_REP_NUM],
    src: &[u8],
    dictBase: &[u8],
    istart: usize,
) -> usize {
    let cParams = ms.cParams;
    let mls = cParams.minMatch;
    let stepSize = cParams.targetLength + u32::from(cParams.targetLength == 0);
    let prefixStartIndex = ms.window.dictLimit;
    debug_assert!(prefixStartIndex >= ms.window.base_offset);
    let prefixStart = prefixStartIndex.wrapping_sub(ms.window.base_offset) as usize;
    let dms_ref = ms
        .dictMatchState
        .clone()
        .expect("ZSTD_compressBlock_fast_dictMatchState requires dictMatchState");
    let dms: &ZSTD_MatchState_t = &dms_ref;
    let dictStartIndex = dms.window.dictLimit;
    let dictEndIndex = dms.window.nextSrc;
    let dictBaseOffset = dms.window.base_offset;
    let dict = &dms.dictContent;
    let dictStart = dictStartIndex.wrapping_sub(dictBaseOffset) as usize;
    let dictIndexDelta = prefixStartIndex.wrapping_sub(dictEndIndex);
    let istartIndex = ms.window.base_offset.wrapping_add(istart as u32);
    let dictAndPrefixLength = istartIndex
        .saturating_sub(prefixStartIndex)
        .wrapping_add(dictEndIndex.saturating_sub(dictStartIndex));
    let dictHBits = dms.cParams.hashLog + ZSTD_SHORT_CACHE_TAG_BITS;
    // Upstream asserts `endIndex - prefixStartIndex <= 1 << windowLog`;
    // block API input longer than the window after a CDict breaks it.
    if ZSTD_window_hasExtDict(&ms.window) {
        return ZSTD_compressBlock_fast_extDict_generic(ms, seqStore, rep, src, dictBase, istart);
    }
    if src.len() - istart < HASH_READ_SIZE || stepSize == 0 {
        return src.len() - istart;
    }
    // Dictionary repcodes are validated when the CDict is attached.
    // dictMatchState repCode checks don't handle repCode == 0 disabling.
    debug_assert!(rep[0] <= dictAndPrefixLength);
    debug_assert!(rep[1] <= dictAndPrefixLength);

    if ms.prefetchCDictTables {
        crate::common::zstd_internal::ZSTD_prefetchArea(&dms.hashTable);
    }

    let hlog = cParams.hashLog;
    let base_off = ms.window.base_offset;
    let iend = src.len();
    let ilimit = iend.saturating_sub(HASH_READ_SIZE);
    let mut offset_1 = rep[0];
    let mut offset_2 = rep[1];
    let mut anchor = istart;
    let mut ip0 = istart + usize::from(dictAndPrefixLength == 0);
    let mut ip1 = ip0 + stepSize as usize;

    while ip1 <= ilimit {
        let mut mLength: usize;
        let mut hash0 = ZSTD_hashPtr(&src[ip0..], hlog, mls);
        let dictHashAndTag0 = ZSTD_hashPtr(&src[ip0..], dictHBits, mls);
        let mut dictMatchIndexAndTag = dms.hashTable[dictHashAndTag0 >> ZSTD_SHORT_CACHE_TAG_BITS];
        let mut dictTagsMatch =
            ZSTD_comparePackedTags(dictMatchIndexAndTag as usize, dictHashAndTag0);
        let mut matchIndex = ms.hashTable[hash0];
        let mut curr = base_off.wrapping_add(ip0 as u32);
        let mut step = stepSize as usize;
        let kStepIncr = 1usize << kSearchStrength;
        let mut nextStep = ip0 + kStepIncr;

        loop {
            let match_pos = matchIndex.wrapping_sub(base_off) as usize;
            let repIndex = curr.wrapping_add(1).wrapping_sub(offset_1);
            let repInDict = repIndex < prefixStartIndex;
            let repMatch = if repInDict {
                repIndex
                    .wrapping_sub(dictIndexDelta)
                    .wrapping_sub(dictBaseOffset) as usize
            } else {
                repIndex.wrapping_sub(base_off) as usize
            };
            let hash1 = ZSTD_hashPtr(&src[ip1..], hlog, mls);
            let dictHashAndTag1 = ZSTD_hashPtr(&src[ip1..], dictHBits, mls);
            ms.hashTable[hash0] = curr;

            if ZSTD_index_overlap_check(prefixStartIndex, repIndex)
                && if repInDict {
                    repMatch + 4 <= dict.len()
                        && MEM_read32(&dict[repMatch..]) == MEM_read32(&src[ip0 + 1..])
                } else {
                    repMatch + 4 <= src.len()
                        && MEM_read32(&src[repMatch..]) == MEM_read32(&src[ip0 + 1..])
                }
            {
                let repMatchEnd = if repInDict { dict.len() } else { iend };
                mLength = ZSTD_count_2segments(
                    src,
                    ip0 + 1 + 4,
                    iend,
                    prefixStart,
                    if repInDict { dict } else { src },
                    repMatch + 4,
                    repMatchEnd,
                ) + 4;
                ip0 += 1;
                ZSTD_storeSeq(
                    seqStore,
                    ip0 - anchor,
                    &src[anchor..ip0],
                    REPCODE_TO_OFFBASE(1),
                    mLength,
                );
                break;
            }

            if dictTagsMatch {
                let dictMatchIndex = dictMatchIndexAndTag >> ZSTD_SHORT_CACHE_TAG_BITS;
                let dictMatch = dictMatchIndex.wrapping_sub(dictBaseOffset) as usize;
                if dictMatchIndex > dictStartIndex
                    && dictMatch + 4 <= dict.len()
                    && MEM_read32(&dict[dictMatch..]) == MEM_read32(&src[ip0..])
                    && matchIndex <= prefixStartIndex
                {
                    let offset = curr
                        .wrapping_sub(dictMatchIndex)
                        .wrapping_sub(dictIndexDelta);
                    mLength = ZSTD_count_2segments(
                        src,
                        ip0 + 4,
                        iend,
                        prefixStart,
                        dict,
                        dictMatch + 4,
                        dict.len(),
                    ) + 4;
                    let mut catch_ip = ip0;
                    let mut catch_dict = dictMatch;
                    while catch_ip > anchor
                        && catch_dict > dictStart
                        && src[catch_ip - 1] == dict[catch_dict - 1]
                    {
                        catch_ip -= 1;
                        catch_dict -= 1;
                        mLength += 1;
                    }
                    ip0 = catch_ip;
                    offset_2 = offset_1;
                    offset_1 = offset;
                    ZSTD_storeSeq(
                        seqStore,
                        ip0 - anchor,
                        &src[anchor..ip0],
                        OFFSET_TO_OFFBASE(offset),
                        mLength,
                    );
                    break;
                }
            }

            // SAFETY: `ip0 < ip1 <= ilimit = iend - 8`, so `ip0 + 4 <=
            // src.len()`.
            if match_pos + 4 <= src.len()
                && unsafe {
                    ZSTD_match4Found_cmov(src, ip0, match_pos, matchIndex, prefixStartIndex)
                }
            {
                let offset = curr.wrapping_sub(matchIndex);
                // SAFETY: a found candidate has `match_pos < ip0`, so
                // `match_pos + 4 <= ip0 + 4 <= iend` and every match-side
                // read trails the input-side read.
                mLength = unsafe { ZSTD_count_unchecked(src, ip0 + 4, match_pos + 4, iend) } + 4;
                let mut catch_ip = ip0;
                let mut catch_match = match_pos;
                while catch_ip > anchor
                    && catch_match > prefixStart
                    && src[catch_ip - 1] == src[catch_match - 1]
                {
                    catch_ip -= 1;
                    catch_match -= 1;
                    mLength += 1;
                }
                ip0 = catch_ip;
                offset_2 = offset_1;
                offset_1 = offset;
                ZSTD_storeSeq(
                    seqStore,
                    ip0 - anchor,
                    &src[anchor..ip0],
                    OFFSET_TO_OFFBASE(offset),
                    mLength,
                );
                break;
            }

            dictMatchIndexAndTag = dms.hashTable[dictHashAndTag1 >> ZSTD_SHORT_CACHE_TAG_BITS];
            dictTagsMatch = ZSTD_comparePackedTags(dictMatchIndexAndTag as usize, dictHashAndTag1);
            matchIndex = ms.hashTable[hash1];

            if ip1 >= nextStep {
                step += 1;
                nextStep += kStepIncr;
            }
            ip0 = ip1;
            ip1 += step;
            if ip1 > ilimit {
                rep[0] = offset_1;
                rep[1] = offset_2;
                return iend - anchor;
            }

            curr = base_off.wrapping_add(ip0 as u32);
            hash0 = hash1;
        }

        debug_assert!(mLength > 0);
        ip0 += mLength;
        anchor = ip0;

        if ip0 <= ilimit {
            ms.hashTable[ZSTD_hashPtr(
                &src[(curr.wrapping_add(2).wrapping_sub(base_off)) as usize..],
                hlog,
                mls,
            )] = curr.wrapping_add(2);
            ms.hashTable[ZSTD_hashPtr(&src[ip0 - 2..], hlog, mls)] =
                base_off.wrapping_add((ip0 - 2) as u32);

            while ip0 <= ilimit {
                let current2 = base_off.wrapping_add(ip0 as u32);
                let repIndex2 = current2.wrapping_sub(offset_2);
                let repInDict = repIndex2 < prefixStartIndex;
                let repMatch2 = if repInDict {
                    repIndex2
                        .wrapping_sub(dictIndexDelta)
                        .wrapping_sub(dictBaseOffset) as usize
                } else {
                    repIndex2.wrapping_sub(base_off) as usize
                };
                if ZSTD_index_overlap_check(prefixStartIndex, repIndex2)
                    && if repInDict {
                        repMatch2 + 4 <= dict.len()
                            && MEM_read32(&dict[repMatch2..]) == MEM_read32(&src[ip0..])
                    } else {
                        repMatch2 + 4 <= src.len()
                            && MEM_read32(&src[repMatch2..]) == MEM_read32(&src[ip0..])
                    }
                {
                    let repEnd2 = if repInDict { dict.len() } else { iend };
                    let repLength2 = ZSTD_count_2segments(
                        src,
                        ip0 + 4,
                        iend,
                        prefixStart,
                        if repInDict { dict } else { src },
                        repMatch2 + 4,
                        repEnd2,
                    ) + 4;
                    std::mem::swap(&mut offset_2, &mut offset_1);
                    ZSTD_storeSeq(
                        seqStore,
                        0,
                        &src[anchor..anchor],
                        REPCODE_TO_OFFBASE(1),
                        repLength2,
                    );
                    ms.hashTable[ZSTD_hashPtr(&src[ip0..], hlog, mls)] = current2;
                    ip0 += repLength2;
                    anchor = ip0;
                    continue;
                }
                break;
            }
        }

        ip1 = ip0 + stepSize as usize;
    }

    rep[0] = offset_1;
    rep[1] = offset_2;
    iend - anchor
}

/// Port of `ZSTD_compressBlock_fast_extDict`. Public entry for the
/// fast strategy when the window has an external dictionary segment;
/// dispatches to `ZSTD_compressBlock_fast_extDict_generic`.
pub fn ZSTD_compressBlock_fast_extDict(
    ms: &mut ZSTD_MatchState_t,
    seqStore: &mut SeqStore_t,
    rep: &mut [u32; ZSTD_REP_NUM],
    window: &[u8],
    dictBase: &[u8],
    istart: usize,
) -> usize {
    ZSTD_compressBlock_fast_extDict_generic(ms, seqStore, rep, window, dictBase, istart)
}

/// Port of `ZSTD_compressBlock_fast_extDict_generic` (dispatch on `mls`,
/// upstream's `ZSTD_GEN_FAST_FN(extDict, mls, 0)`).
pub fn ZSTD_compressBlock_fast_extDict_generic(
    ms: &mut ZSTD_MatchState_t,
    seqStore: &mut SeqStore_t,
    rep: &mut [u32; ZSTD_REP_NUM],
    src: &[u8],
    dictBase: &[u8],
    istart: usize,
) -> usize {
    // SAFETY: `ms` is a compressor match state maintained only by the
    // reset / fill / matcher / overflow-correction code, which keeps the
    // table-index invariant I1 required by the `_mls` bodies.
    unsafe {
        match ms.cParams.minMatch {
            5 => ZSTD_compressBlock_fast_extDict_generic_mls::<5>(
                ms, seqStore, rep, src, dictBase, istart,
            ),
            6 => ZSTD_compressBlock_fast_extDict_generic_mls::<6>(
                ms, seqStore, rep, src, dictBase, istart,
            ),
            7 => ZSTD_compressBlock_fast_extDict_generic_mls::<7>(
                ms, seqStore, rep, src, dictBase, istart,
            ),
            _ => ZSTD_compressBlock_fast_extDict_generic_mls::<4>(
                ms, seqStore, rep, src, dictBase, istart,
            ),
        }
    }
}

/// Backward match extension inside one buffer (upstream's inline
/// `while (ip0 > anchor && match0 > lowMatchPtr && ip0[-1] == match0[-1])`).
///
/// # Safety
///
/// `*ip <= src.len()` and `*match_pos <= src.len()`. Reads are at
/// `*ip - 1` and `*match_pos - 1` only while `*ip > anchor` and
/// `*match_pos > low_match`, so they never go below index 0.
#[inline(always)]
unsafe fn ZSTD_countBack_noDict_unchecked(
    src: &[u8],
    ip: &mut usize,
    match_pos: &mut usize,
    anchor: usize,
    low_match: usize,
) -> usize {
    let base = src.as_ptr();
    let mut count = 0usize;
    while *ip > anchor && *match_pos > low_match {
        // SAFETY: `0 <= anchor < *ip <= src.len()` and
        // `0 <= low_match < *match_pos <= src.len()` (contract), and both
        // only decrease.
        let in_byte = unsafe { *base.add(*ip - 1) };
        let match_byte = unsafe { *base.add(*match_pos - 1) };
        if in_byte != match_byte {
            break;
        }
        *ip -= 1;
        *match_pos -= 1;
        count += 1;
    }
    count
}

/// Backward match extension with the input in `src` and the match in
/// the ext-dict segment `dict`.
///
/// # Safety
///
/// `*ip <= src.len()` and `*match_pos <= dict.len()`. Reads stop at
/// `anchor` / `low_match`, so they never go below index 0.
#[inline(always)]
unsafe fn ZSTD_countBack_extDict_unchecked(
    src: &[u8],
    dict: &[u8],
    ip: &mut usize,
    match_pos: &mut usize,
    anchor: usize,
    low_match: usize,
) -> usize {
    let src_base = src.as_ptr();
    let dict_base = dict.as_ptr();
    let mut count = 0usize;
    while *ip > anchor && *match_pos > low_match {
        // SAFETY: `0 <= anchor < *ip <= src.len()` and
        // `0 <= low_match < *match_pos <= dict.len()` (contract), and both
        // only decrease.
        let in_byte = unsafe { *src_base.add(*ip - 1) };
        let match_byte = unsafe { *dict_base.add(*match_pos - 1) };
        if in_byte != match_byte {
            break;
        }
        *ip -= 1;
        *match_pos -= 1;
        count += 1;
    }
    count
}

/// Hash of the `MLS`-byte sequence at `src[pos..]` (upstream
/// `ZSTD_hashPtr(ip, hlog, mls)` with the 4/8-byte read inlined).
///
/// # Safety
///
/// `pos + 8 <= src.len()` (`pos + 4` suffices for `MLS == 4`).
#[inline(always)]
unsafe fn ZSTD_fastHash<const MLS: u32>(src: &[u8], pos: usize, hlog: u32) -> usize {
    // SAFETY: the read is 4 or 8 bytes at `pos`, in range by contract.
    unsafe {
        let p = src.as_ptr().wrapping_add(pos);
        match MLS {
            5 => ZSTD_hash5((p as *const u64).read_unaligned().to_le(), hlog, 0),
            6 => ZSTD_hash6((p as *const u64).read_unaligned().to_le(), hlog, 0),
            7 => ZSTD_hash7((p as *const u64).read_unaligned().to_le(), hlog, 0),
            8 => ZSTD_hash8((p as *const u64).read_unaligned().to_le(), hlog, 0),
            _ => ZSTD_hash4((p as *const u32).read_unaligned().to_le(), hlog, 0) as usize,
        }
    }
}

/// # Safety
///
/// Table-index invariant (I1, see `docs/UNSAFE_AUDIT_compress.md`): every
/// index in `ms.hashTable` that is `>= dictStartIndex` names a position with
/// at least 8 readable bytes before the end of its segment (the extDict
/// slice `dictBase` or the prefix `src`). The fills and the matchers only
/// insert positions `<= iend - HASH_READ_SIZE`, a segment that becomes the
/// extDict keeps its end as `dictLimit`, and `ZSTD_blockView_enter` slices
/// both segments exactly. The hash-candidate reads are unchecked, as
/// upstream.
#[inline(never)]
unsafe fn ZSTD_compressBlock_fast_extDict_generic_mls<const MLS: u32>(
    ms: &mut ZSTD_MatchState_t,
    seqStore: &mut SeqStore_t,
    rep: &mut [u32; ZSTD_REP_NUM],
    src: &[u8],
    dictBase: &[u8],
    istart: usize,
) -> usize {
    let cParams = ms.cParams;
    let mls = MLS;
    if !ZSTD_window_hasExtDict(&ms.window) {
        return ZSTD_compressBlock_fast_noDict_generic(ms, seqStore, rep, src, istart, mls);
    }
    let hlog = cParams.hashLog;
    let stepSize = (cParams.targetLength + u32::from(cParams.targetLength == 0) + 1) as usize;
    let base_off = ms.window.base_offset;
    let dict_base_off = ms.window.dictBase_offset;
    let dictLimit = ms.window.dictLimit;
    let endIndex = base_off.wrapping_add(src.len() as u32);
    let lowLimit = ZSTD_getLowestMatchIndex(ms, endIndex, cParams.windowLog);
    let dictStartIndex = lowLimit;
    let prefixStartIndex = dictLimit.max(lowLimit);
    let prefixStart = prefixStartIndex.wrapping_sub(base_off) as usize;
    let dict = dictBase;
    let dictStart = dictStartIndex.wrapping_sub(dict_base_off) as usize;
    let dictEnd = prefixStartIndex.wrapping_sub(dict_base_off) as usize;
    let iend = src.len();
    let ilimit = iend.saturating_sub(HASH_READ_SIZE);
    let mut anchor = istart;
    let mut offset_1 = rep[0];
    let mut offset_2 = rep[1];
    let mut offsetSaved1 = 0u32;
    let mut offsetSaved2 = 0u32;

    if prefixStartIndex == dictStartIndex {
        return ZSTD_compressBlock_fast_noDict_generic(ms, seqStore, rep, src, istart, mls);
    }
    if src.len().saturating_sub(istart) < HASH_READ_SIZE || stepSize == 0 {
        return src.len().saturating_sub(istart);
    }
    {
        let curr = base_off.wrapping_add(istart as u32);
        let maxRep = curr.wrapping_sub(dictStartIndex);
        if offset_2 >= maxRep {
            offsetSaved2 = offset_2;
            offset_2 = 0;
        }
        if offset_1 >= maxRep {
            offsetSaved1 = offset_1;
            offset_1 = 0;
        }
    }
    debug_assert!(prefixStartIndex >= dictStartIndex);
    debug_assert!(endIndex >= prefixStartIndex);
    debug_assert!(dictStartIndex >= dict_base_off);
    debug_assert!(dictEnd <= dict.len());
    debug_assert!(dictStart <= dictEnd);

    // Raw table pointer, as in the no-dict loop: `ms` is not touched again
    // until the function returns, so no reference to the table is created
    // while it is live. Every `hashTable.add(h)` below uses a hash of
    // `hlog = ms.cParams.hashLog` bits, and `ZSTD_reset_matchState` keeps
    // `ms.hashTable.len() == 1 << ms.cParams.hashLog`.
    // Rust: keep the table bound local to this function. A no-op after
    // `ZSTD_reset_matchState` (which sizes the table to exactly
    // `1 << hashLog`); the hashes return values `< 1 << hlog` for
    // `1 <= hlog <= 32`. Once per block, outside the search loop.
    assert!((1..=32).contains(&hlog));
    if ms.hashTable.len() < (1usize << hlog) {
        ms.hashTable.resize(1usize << hlog, 0);
    }
    let hashTable = ms.hashTable.as_mut_ptr();
    let mut ip0 = istart;
    'outer: loop {
        let mut step = stepSize;
        let kStepIncr = 1usize << (kSearchStrength - 1);
        let mut nextStep = ip0 + kStepIncr;
        let mut ip1 = ip0 + 1;
        let mut ip2 = ip0 + step;
        let mut ip3 = ip2 + 1;
        if ip3 >= ilimit {
            break;
        }

        // SAFETY: `ip0 < ip1 < ip3 < ilimit = iend - 8`, so 8 bytes are
        // readable at both; `hash0 < 1 << hlog == hashTable.len()`.
        let mut hash0 = unsafe { ZSTD_fastHash::<MLS>(src, ip0, hlog) };
        let mut hash1 = unsafe { ZSTD_fastHash::<MLS>(src, ip1, hlog) };
        let mut idx = unsafe { *hashTable.add(hash0) };

        let (match_local, match_in_dict, mut mLength, offcode, current0_for_fill) = 'search: loop {
            let current2 = base_off.wrapping_add(ip2 as u32);
            let repIndex = current2.wrapping_sub(offset_1);
            let repInDict = repIndex < prefixStartIndex;
            let repLocal = if repInDict {
                repIndex.wrapping_sub(dict_base_off) as usize
            } else {
                repIndex.wrapping_sub(base_off) as usize
            };

            let current0 = base_off.wrapping_add(ip0 as u32);
            // SAFETY: `hash0 < 1 << hlog == hashTable.len()`.
            unsafe {
                *hashTable.add(hash0) = current0;
            }

            let rep_candidate = offset_1 > 0 && prefixStartIndex.wrapping_sub(repIndex) >= 4;
            // SAFETY: `ip2 < ip3 < ilimit = iend - 8`.
            let cval = unsafe { (src.as_ptr().wrapping_add(ip2) as *const u32).read_unaligned() };
            let rval = if rep_candidate {
                // `offset_1` is either the incoming rep, zeroed above unless
                // `< curr(istart) - dictStartIndex`, or an offset found at an
                // earlier position; either way `repIndex >= dictStartIndex`,
                // so `repLocal >= dictStart >= 0` (dict) or `>= 0` (prefix:
                // `repIndex >= prefixStartIndex == base_off`).
                if repInDict {
                    debug_assert!(repLocal + 4 <= dictEnd);
                    // SAFETY: the overlap check `prefixStartIndex - repIndex
                    // >= 4` gives `repLocal + 4 <= dictEnd == dict.len()`
                    // (the block view slices `dict` to `[lowLimit,
                    // dictLimit)`).
                    unsafe { (dict.as_ptr().wrapping_add(repLocal) as *const u32).read_unaligned() }
                } else {
                    debug_assert!(repLocal + 4 <= src.len());
                    // SAFETY: `offset_1 > 0`, so `repLocal < ip2` and
                    // `repLocal + 4 < ip2 + 4 <= src.len()`.
                    unsafe { (src.as_ptr().wrapping_add(repLocal) as *const u32).read_unaligned() }
                }
            } else {
                cval ^ 1
            };
            if ZSTD_fastTraceEnabled(istart, ip2, current2) {
                eprintln!(
                    "zstd-rs-fast-ext stage=rep istart={} rel={} current={} anchor_rel={} rep1={} rep2={} repIndex={} repInDict={} eq={} hash0={} hash1={} idx={} prefixStartIndex={} dictStartIndex={}",
                    istart,
                    ip2.saturating_sub(istart),
                    current2,
                    anchor.saturating_sub(istart),
                    offset_1,
                    offset_2,
                    repIndex,
                    repInDict as u8,
                    (cval == rval) as u8,
                    hash0,
                    hash1,
                    idx,
                    prefixStartIndex,
                    dictStartIndex
                );
            }
            if cval == rval {
                let mut match_local = repLocal;
                let mut mLength = usize::from(
                    ip2 > 0
                        && match_local > if repInDict { dictStart } else { prefixStart }
                        && src[ip2 - 1]
                            == if repInDict {
                                dict[match_local - 1]
                            } else {
                                src[match_local - 1]
                            },
                );
                ip0 = ip2 - mLength;
                match_local -= mLength;
                mLength += 4;
                break 'search (
                    match_local,
                    repInDict,
                    mLength,
                    REPCODE_TO_OFFBASE(1),
                    current0,
                );
            }

            let hash0_found = if idx >= dictStartIndex {
                let idxInDict = idx < prefixStartIndex;
                let idxLocal = if idxInDict {
                    idx.wrapping_sub(dict_base_off) as usize
                } else {
                    idx.wrapping_sub(base_off) as usize
                };
                // SAFETY: `idx` comes from the hash table, so the reads rely
                // on the table invariant: every stored index `i` with
                // `dictStartIndex <= i` was inserted by a fast-strategy fill
                // or search at a position with at least 8 readable bytes
                // before the end of the segment that held it (searches
                // insert at `<= ilimit = iend - 8`, fills at `<= end - 8`).
                // An index in `[dictStartIndex, prefixStartIndex)` therefore
                // has `idxLocal + 8 <= dictEnd == dict.len()` (that segment
                // ended at `dictLimit`), and one `>= prefixStartIndex` was
                // inserted at or before the current position, so `idxLocal
                // <= ip0` and `idxLocal + 4 <= ip0 + 4 <= src.len()`. Older
                // indices (earlier frames, a previous ext-dict) are below
                // `lowLimit <= dictStartIndex` and fail the check above.
                // `ip0 < ilimit` covers the input read.
                let mval = if idxInDict {
                    debug_assert!(idxLocal + 4 <= dictEnd);
                    unsafe { (dict.as_ptr().wrapping_add(idxLocal) as *const u32).read_unaligned() }
                } else {
                    debug_assert!(idxLocal + 4 <= src.len());
                    unsafe { (src.as_ptr().wrapping_add(idxLocal) as *const u32).read_unaligned() }
                };
                let found =
                    unsafe { (src.as_ptr().wrapping_add(ip0) as *const u32).read_unaligned() }
                        == mval;
                if ZSTD_fastTraceEnabled(istart, ip0, current0) {
                    eprintln!(
                        "zstd-rs-fast-ext stage=hash0 istart={} rel={} current={} anchor_rel={} hash0={} hash1={} idx={} idxInDict={} match_rel={} prefixStartIndex={} dictStartIndex={} found={} rep1={} rep2={}",
                        istart,
                        ip0.saturating_sub(istart),
                        current0,
                        anchor.saturating_sub(istart),
                        hash0,
                        hash1,
                        idx,
                        idxInDict as u8,
                        idxLocal as isize - istart as isize,
                        prefixStartIndex,
                        dictStartIndex,
                        found as u8,
                        offset_1,
                        offset_2
                    );
                }
                if found {
                    let offset = current0 - idx;
                    let mut match_local = idxLocal;
                    let lowMatchPtr = if idxInDict { dictStart } else { prefixStart };
                    let mut mLength = 4usize;
                    // SAFETY: `ip0 <= src.len()`; `match_local = idxLocal`
                    // is `< dict.len()` (dict) or `<= ip0` (prefix) by the
                    // table invariant above.
                    mLength += if idxInDict {
                        unsafe {
                            ZSTD_countBack_extDict_unchecked(
                                src,
                                dict,
                                &mut ip0,
                                &mut match_local,
                                anchor,
                                lowMatchPtr,
                            )
                        }
                    } else {
                        unsafe {
                            ZSTD_countBack_noDict_unchecked(
                                src,
                                &mut ip0,
                                &mut match_local,
                                anchor,
                                lowMatchPtr,
                            )
                        }
                    };
                    offset_2 = offset_1;
                    offset_1 = offset;
                    break 'search (
                        match_local,
                        idxInDict,
                        mLength,
                        OFFSET_TO_OFFBASE(offset),
                        current0,
                    );
                }
                found
            } else {
                if ZSTD_fastTraceEnabled(istart, ip0, current0) {
                    eprintln!(
                        "zstd-rs-fast-ext stage=hash0 istart={} rel={} current={} anchor_rel={} hash0={} hash1={} idx={} idxInDict=0 match_rel=0 prefixStartIndex={} dictStartIndex={} found=0 rep1={} rep2={}",
                        istart,
                        ip0.saturating_sub(istart),
                        current0,
                        anchor.saturating_sub(istart),
                        hash0,
                        hash1,
                        idx,
                        prefixStartIndex,
                        dictStartIndex,
                        offset_1,
                        offset_2
                    );
                }
                false
            };
            let _ = hash0_found;

            // SAFETY: `hash1 < 1 << hlog == hashTable.len()`;
            // `ip2 < ip3 < ilimit = iend - 8`.
            idx = unsafe { *hashTable.add(hash1) };
            hash0 = hash1;
            hash1 = unsafe { ZSTD_fastHash::<MLS>(src, ip2, hlog) };
            ip0 = ip1;
            ip1 = ip2;
            ip2 = ip3;

            let current0 = base_off.wrapping_add(ip0 as u32);
            // SAFETY: `hash0 < 1 << hlog == hashTable.len()`.
            unsafe {
                *hashTable.add(hash0) = current0;
            }

            if idx >= dictStartIndex {
                let idxInDict = idx < prefixStartIndex;
                let idxLocal = if idxInDict {
                    idx.wrapping_sub(dict_base_off) as usize
                } else {
                    idx.wrapping_sub(base_off) as usize
                };
                // SAFETY: `idx` comes from the hash table, so the reads rely
                // on the table invariant: every stored index `i` with
                // `dictStartIndex <= i` was inserted by a fast-strategy fill
                // or search at a position with at least 8 readable bytes
                // before the end of the segment that held it (searches
                // insert at `<= ilimit = iend - 8`, fills at `<= end - 8`).
                // An index in `[dictStartIndex, prefixStartIndex)` therefore
                // has `idxLocal + 8 <= dictEnd == dict.len()` (that segment
                // ended at `dictLimit`), and one `>= prefixStartIndex` was
                // inserted at or before the current position, so `idxLocal
                // <= ip0` and `idxLocal + 4 <= ip0 + 4 <= src.len()`. Older
                // indices (earlier frames, a previous ext-dict) are below
                // `lowLimit <= dictStartIndex` and fail the check above.
                // `ip0 < ilimit` covers the input read.
                let mval = if idxInDict {
                    debug_assert!(idxLocal + 4 <= dictEnd);
                    unsafe { (dict.as_ptr().wrapping_add(idxLocal) as *const u32).read_unaligned() }
                } else {
                    debug_assert!(idxLocal + 4 <= src.len());
                    unsafe { (src.as_ptr().wrapping_add(idxLocal) as *const u32).read_unaligned() }
                };
                let found =
                    unsafe { (src.as_ptr().wrapping_add(ip0) as *const u32).read_unaligned() }
                        == mval;
                if ZSTD_fastTraceEnabled(istart, ip0, current0) {
                    eprintln!(
                        "zstd-rs-fast-ext stage=hash1 istart={} rel={} current={} anchor_rel={} hash0={} hash1={} idx={} idxInDict={} match_rel={} prefixStartIndex={} dictStartIndex={} found={} rep1={} rep2={}",
                        istart,
                        ip0.saturating_sub(istart),
                        current0,
                        anchor.saturating_sub(istart),
                        hash0,
                        hash1,
                        idx,
                        idxInDict as u8,
                        idxLocal as isize - istart as isize,
                        prefixStartIndex,
                        dictStartIndex,
                        found as u8,
                        offset_1,
                        offset_2
                    );
                }
                if found {
                    let offset = current0 - idx;
                    let mut match_local = idxLocal;
                    let lowMatchPtr = if idxInDict { dictStart } else { prefixStart };
                    let mut mLength = 4usize;
                    // SAFETY: `ip0 <= src.len()`; `match_local = idxLocal`
                    // is `< dict.len()` (dict) or `<= ip0` (prefix) by the
                    // table invariant above.
                    mLength += if idxInDict {
                        unsafe {
                            ZSTD_countBack_extDict_unchecked(
                                src,
                                dict,
                                &mut ip0,
                                &mut match_local,
                                anchor,
                                lowMatchPtr,
                            )
                        }
                    } else {
                        unsafe {
                            ZSTD_countBack_noDict_unchecked(
                                src,
                                &mut ip0,
                                &mut match_local,
                                anchor,
                                lowMatchPtr,
                            )
                        }
                    };
                    offset_2 = offset_1;
                    offset_1 = offset;
                    break 'search (
                        match_local,
                        idxInDict,
                        mLength,
                        OFFSET_TO_OFFBASE(offset),
                        current0,
                    );
                }
            } else if ZSTD_fastTraceEnabled(istart, ip0, current0) {
                eprintln!(
                    "zstd-rs-fast-ext stage=hash1 istart={} rel={} current={} anchor_rel={} hash0={} hash1={} idx={} idxInDict=0 match_rel=0 prefixStartIndex={} dictStartIndex={} found=0 rep1={} rep2={}",
                    istart,
                    ip0.saturating_sub(istart),
                    current0,
                    anchor.saturating_sub(istart),
                    hash0,
                    hash1,
                    idx,
                    prefixStartIndex,
                    dictStartIndex,
                    offset_1,
                    offset_2
                );
            }

            // SAFETY: `hash1 < 1 << hlog == hashTable.len()`; `ip2` here
            // is the old `ip3`, which the loop condition kept `< ilimit`.
            idx = unsafe { *hashTable.add(hash1) };
            hash0 = hash1;
            hash1 = unsafe { ZSTD_fastHash::<MLS>(src, ip2, hlog) };
            ip0 = ip1;
            ip1 = ip2;
            ip2 = ip0 + step;
            ip3 = ip1 + step;
            if ip2 >= nextStep {
                step += 1;
                crate::common::zstd_internal::prefetchSliceByte(src, ip1 + 64);
                crate::common::zstd_internal::prefetchSliceByte(src, ip1 + 128);
                nextStep += kStepIncr;
            }
            if ip3 >= ilimit {
                break 'outer;
            }
        };

        // SAFETY: `ip0 + mLength <= ip0_search + 4 <= iend` (backward
        // extension moved `ip0` and `match_local` down by the amount it
        // added to `mLength`). Dict match: `match_local + mLength` is the
        // original candidate + 4, `<= dictEnd` (overlap check for reps,
        // table invariant for hash hits), and the prefix restart
        // `prefixStart == 0 <= ip0`. Prefix match: `match_local < ip0`.
        mLength += if match_in_dict {
            unsafe {
                ZSTD_count_2segments_unchecked(
                    src,
                    ip0 + mLength,
                    iend,
                    prefixStart,
                    dict,
                    match_local + mLength,
                    dictEnd,
                )
            }
        } else {
            unsafe { ZSTD_count_unchecked(src, ip0 + mLength, match_local + mLength, iend) }
        };
        ZSTD_storeSeq(seqStore, ip0 - anchor, &src[anchor..], offcode, mLength);
        if ZSTD_fastTraceEnabled(istart, ip0, base_off.wrapping_add(ip0 as u32)) {
            eprintln!(
                "zstd-rs-fast-ext-match istart={} rel={} current={} match_rel={} matchIndex={} lit={} mLength={} offcode={} rep1={} rep2={}",
                istart,
                ip0.saturating_sub(istart),
                base_off.wrapping_add(ip0 as u32),
                match_local as isize - istart as isize,
                if match_in_dict {
                    dict_base_off.wrapping_add(match_local as u32)
                } else {
                    base_off.wrapping_add(match_local as u32)
                },
                ip0 - anchor,
                mLength,
                offcode,
                offset_1,
                offset_2
            );
        }
        ip0 += mLength;
        anchor = ip0;
        if ip1 < ip0 {
            // SAFETY: `hash1 < 1 << hlog == hashTable.len()`.
            unsafe {
                *hashTable.add(hash1) = base_off.wrapping_add(ip1 as u32);
            }
        }
        if ip0 <= ilimit {
            // SAFETY: `current0_for_fill` is a search position `ip0_s` with
            // `ip0_s + 2 < ilimit` (stepSize >= 2 keeps the bounded `ip3` at
            // least 2 past every checked `ip0`), so `ip0_s + 2 + 8 <= iend`.
            // `ip0 >= 4` after a match and `ip0 <= ilimit`, so
            // `ip0 - 2 + 8 <= iend`. Hashes are `< 1 << hlog`.
            let h = unsafe {
                ZSTD_fastHash::<MLS>(
                    src,
                    (current0_for_fill.wrapping_add(2).wrapping_sub(base_off)) as usize,
                    hlog,
                )
            };
            unsafe {
                *hashTable.add(h) = current0_for_fill.wrapping_add(2);
            }
            let h = unsafe { ZSTD_fastHash::<MLS>(src, ip0 - 2, hlog) };
            unsafe {
                *hashTable.add(h) = base_off.wrapping_add((ip0 - 2) as u32);
            }
            while ip0 <= ilimit {
                let repIndex2 = base_off.wrapping_add(ip0 as u32).wrapping_sub(offset_2);
                let repInDict2 = repIndex2 < prefixStartIndex;
                let repLocal2 = if repInDict2 {
                    repIndex2.wrapping_sub(dict_base_off) as usize
                } else {
                    repIndex2.wrapping_sub(base_off) as usize
                };
                if offset_2 > 0
                    && ZSTD_index_overlap_check(prefixStartIndex, repIndex2)
                    && if repInDict2 {
                        if repLocal2 + 4 <= dictEnd {
                            // SAFETY: `repLocal2 + 4 <= dictEnd == dict.len()`
                            // (checked); `ip0 <= ilimit = iend - 8`.
                            unsafe {
                                (dict.as_ptr().wrapping_add(repLocal2) as *const u32)
                                    .read_unaligned()
                                    == (src.as_ptr().wrapping_add(ip0) as *const u32)
                                        .read_unaligned()
                            }
                        } else {
                            false
                        }
                    } else if repLocal2 + 4 <= src.len() {
                        // SAFETY: `repLocal2 + 4 <= src.len()` (checked);
                        // `ip0 <= ilimit = iend - 8`.
                        unsafe {
                            (src.as_ptr().wrapping_add(repLocal2) as *const u32).read_unaligned()
                                == (src.as_ptr().wrapping_add(ip0) as *const u32).read_unaligned()
                        }
                    } else {
                        false
                    }
                {
                    let repEnd2 = if repInDict2 { dictEnd } else { iend };
                    // SAFETY: `ip0 + 4 <= iend`. Dict: `repLocal2 + 4 <=
                    // dictEnd` (checked above) and the prefix restart `0 <=
                    // ip0`. Prefix: `offset_2 > 0`, so `repLocal2 < ip0`.
                    let repLength2 = if repInDict2 {
                        unsafe {
                            ZSTD_count_2segments_unchecked(
                                src,
                                ip0 + 4,
                                iend,
                                prefixStart,
                                dict,
                                repLocal2 + 4,
                                repEnd2,
                            )
                        }
                    } else {
                        unsafe { ZSTD_count_unchecked(src, ip0 + 4, repLocal2 + 4, iend) }
                    } + 4;
                    std::mem::swap(&mut offset_2, &mut offset_1);
                    ZSTD_storeSeq(
                        seqStore,
                        0,
                        &src[anchor..anchor],
                        REPCODE_TO_OFFBASE(1),
                        repLength2,
                    );
                    // SAFETY: `ip0 <= ilimit = iend - 8`; `h < 1 << hlog`.
                    let h = unsafe { ZSTD_fastHash::<MLS>(src, ip0, hlog) };
                    unsafe {
                        *hashTable.add(h) = base_off.wrapping_add(ip0 as u32);
                    }
                    ip0 += repLength2;
                    anchor = ip0;
                    continue;
                }
                break;
            }
        }
    }

    offsetSaved2 = if offsetSaved1 != 0 && offset_1 != 0 {
        offsetSaved1
    } else {
        offsetSaved2
    };
    rep[0] = if offset_1 != 0 {
        offset_1
    } else {
        offsetSaved1
    };
    rep[1] = if offset_2 != 0 {
        offset_2
    } else {
        offsetSaved2
    };
    iend - anchor
}

/// Port of `ZSTD_fillHashTable`. Dispatches on `tfp`.
pub fn ZSTD_fillHashTable(
    ms: &mut ZSTD_MatchState_t,
    src: &[u8],
    dtlm: ZSTD_dictTableLoadMethod_e,
    tfp: ZSTD_tableFillPurpose_e,
) {
    match tfp {
        ZSTD_tableFillPurpose_e::ZSTD_tfp_forCDict => ZSTD_fillHashTableForCDict(ms, src, dtlm),
        ZSTD_tableFillPurpose_e::ZSTD_tfp_forCCtx => ZSTD_fillHashTableForCCtx(ms, src, dtlm),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compress::match_state::ZSTD_compressionParameters;
    use crate::compress::match_state::ZSTD_WINDOW_START_INDEX;
    use crate::compress::seq_store::{OFFBASE_IS_OFFSET, OFFBASE_TO_OFFSET};

    /// Round 10: the noDict loop writes the hash table through a raw
    /// pointer at `hashLog`-bit indices. A match state whose table is
    /// shorter than `1 << hashLog` (not producible through the public API,
    /// but reachable from safe crate code) must not be overrun; the matcher
    /// now sizes the table itself, as the dfast matcher does.
    #[test]
    fn r10_nodict_short_hash_table_is_resized_not_overrun() {
        let mut ms = ZSTD_MatchState_t::new(ZSTD_compressionParameters {
            windowLog: 17,
            hashLog: 12,
            chainLog: 12,
            minMatch: 5,
            ..Default::default()
        });
        ms.hashTable = vec![0u32; 4];
        let src: Vec<u8> = (0..2048u32).map(|i| (i * 7 % 61) as u8).collect();
        let mut seq = SeqStore_t::with_capacity(1024, 131072);
        let mut rep = [1u32, 4, 8];
        let _ = ZSTD_compressBlock_fast(&mut ms, &mut seq, &mut rep, &src, &[], 0);
        assert_eq!(ms.hashTable.len(), 1 << 12);
    }

    #[test]
    fn dictTableLoadMethod_and_tableFillPurpose_discriminants_match_upstream() {
        // Upstream (zstd_compress_internal.h:548-549):
        //   ZSTD_dictTableLoadMethod_e: dtlm_fast=0, dtlm_full=1
        //   ZSTD_tableFillPurpose_e:    tfp_forCCtx=0, tfp_forCDict=1
        // These parameterize hash-table seeding strategy; drift would
        // mis-route the dict loader to the wrong fill mode.
        assert_eq!(ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast as u32, 0);
        assert_eq!(ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_full as u32, 1);
        assert_eq!(ZSTD_tableFillPurpose_e::ZSTD_tfp_forCCtx as u32, 0);
        assert_eq!(ZSTD_tableFillPurpose_e::ZSTD_tfp_forCDict as u32, 1);
    }

    fn test_state() -> ZSTD_MatchState_t {
        ZSTD_MatchState_t::new(ZSTD_compressionParameters {
            hashLog: 10,
            minMatch: 4,
            ..Default::default()
        })
    }

    #[test]
    fn match4Found_branch_rejects_below_low_limit_accepts_at_limit() {
        // Contract:
        //  - match_idx strictly below idx_low_limit → reject (false).
        //  - match_idx == idx_low_limit AND 4 bytes agree → accept.
        //  - match_idx in range but 4 bytes disagree → reject.
        let buf: Vec<u8> = (0..128u8).cycle().take(1024).collect();
        // The byte pattern has period 128, so positions 0 and 128
        // share the same 4 bytes; positions 0 and 1 do not.

        // SAFETY (all calls): current_pos 128 + 4 <= buf.len() 1024.
        // Below the limit → reject regardless of content.
        assert!(!unsafe { ZSTD_match4Found_branch(&buf, 128, 0, 5, 10) });

        // At the limit with matching 4 bytes → accept.
        assert!(unsafe { ZSTD_match4Found_branch(&buf, 128, 0, 10, 10) });

        // In range but bytes disagree → reject.
        assert!(!unsafe { ZSTD_match4Found_branch(&buf, 128, 1, 100, 10) });
    }

    #[test]
    fn match4Found_cmov_matches_branch_variant() {
        let buf: Vec<u8> = (0..128u8).cycle().take(1024).collect();
        // SAFETY (all calls): current_pos 128 + 4 <= buf.len() 1024.
        unsafe {
            assert_eq!(
                ZSTD_match4Found_cmov(&buf, 128, 0, 10, 10),
                ZSTD_match4Found_branch(&buf, 128, 0, 10, 10)
            );
            assert_eq!(
                ZSTD_match4Found_cmov(&buf, 128, 1, 100, 10),
                ZSTD_match4Found_branch(&buf, 128, 1, 100, 10)
            );
        }
    }

    #[test]
    fn getLowestMatchIndex_uses_lowLimit_not_dictLimit() {
        let mut ms = test_state();
        ms.window.lowLimit = 100;
        ms.window.dictLimit = 200;
        ms.loadedDictEnd = 0;
        // At curr=250: maxDist=1<<17. curr-lowLimit=150, curr-dictLimit=50 —
        // both ≤ maxDist, so "withinWindow" picks the respective lowest.
        assert_eq!(ZSTD_getLowestMatchIndex(&ms, 250, 17), 100);
        // Contrast with getLowestPrefixIndex on the same curr:
        assert_eq!(ZSTD_getLowestPrefixIndex(&ms, 250, 17), 200);
    }

    #[test]
    fn getLowestMatchIndex_clamps_to_curr_minus_maxDist() {
        let mut ms = test_state();
        ms.window.lowLimit = 10;
        ms.loadedDictEnd = 0;
        // curr - lowLimit = 1_000_000, maxDist = 1<<17. Clamp to
        // curr - maxDist.
        let got = ZSTD_getLowestMatchIndex(&ms, 1_000_010, 17);
        assert_eq!(got, 1_000_010 - (1 << 17));
    }

    #[test]
    fn getLowestMatchIndex_honors_loaded_dict() {
        let mut ms = test_state();
        ms.window.lowLimit = 10;
        ms.loadedDictEnd = 42;
        // With a dict loaded, we skip the "withinWindow" clamp.
        assert_eq!(ZSTD_getLowestMatchIndex(&ms, 1_000_000, 17), 10);
    }

    #[test]
    fn lowest_index_helpers_use_upstream_wrapping_subtraction() {
        let mut ms = test_state();
        ms.window.lowLimit = 0;
        ms.window.dictLimit = 0;
        ms.loadedDictEnd = 0;

        assert_eq!(ZSTD_getLowestPrefixIndex(&ms, 1, 17), 0);
        assert_eq!(ZSTD_getLowestMatchIndex(&ms, 1, 17), 0);
    }

    #[test]
    fn fill_hash_table_noop_when_source_too_small() {
        let mut ms = test_state();
        // src smaller than HASH_READ_SIZE → nothing is inserted.
        ZSTD_fillHashTable(
            &mut ms,
            &[1u8, 2, 3, 4],
            ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast,
            ZSTD_tableFillPurpose_e::ZSTD_tfp_forCCtx,
        );
        assert!(ms.hashTable.iter().all(|&c| c == 0));
    }

    #[test]
    fn fill_hash_table_cctx_inserts_every_third_position() {
        let mut ms = test_state();
        // Source with distinct bytes → each 4-byte window hashes to
        // a (mostly) distinct bucket; buckets should be non-zero after
        // fill.
        let src: Vec<u8> = (0..128u8).collect();
        ZSTD_fillHashTable(
            &mut ms,
            &src,
            ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast,
            ZSTD_tableFillPurpose_e::ZSTD_tfp_forCCtx,
        );
        let n_filled = ms.hashTable.iter().filter(|&&c| c != 0).count();
        // Inserts at positions 0, 3, 6, 9 ... up to roughly
        // (src.len() - HASH_READ_SIZE) / 3 — a sizeable fraction of
        // the 1024-entry table.
        assert!(
            n_filled > 10,
            "expected many buckets filled, got {n_filled}"
        );
    }

    #[test]
    fn compress_block_fast_with_history_uses_prior_block_content() {
        // A single match state scans 2 halves of a buffer where the
        // second half is an exact copy of the first. The with_history
        // variant should emit at least one full-offset sequence
        // referencing back into the first half.
        let half = b"The quick brown fox jumps over the lazy dog in the forest. ".repeat(20);
        let mut full = half.clone();
        full.extend_from_slice(&half);
        let boundary = half.len();

        let mut ms = ZSTD_MatchState_t::new(ZSTD_compressionParameters {
            windowLog: 17,
            hashLog: 12,
            minMatch: 4,
            ..Default::default()
        });
        let mut seqStore = SeqStore_t::with_capacity(1024, 131072);
        let mut rep: [u32; ZSTD_REP_NUM] = [1, 4, 8];

        // First pass: scan just the first half to populate the hash.
        let __ext = ms.dictContent.clone();
        ZSTD_compressBlock_fast(&mut ms, &mut seqStore, &mut rep, &full[..boundary], &__ext, 0);
        let seqs_first = seqStore.sequences.clone();

        // Second pass: scan from the boundary with history.
        seqStore.reset();
        let last = ZSTD_compressBlock_fast_noDict_generic(
            &mut ms,
            &mut seqStore,
            &mut rep,
            &full,
            boundary,
            4,
        );
        let total_lits_second = seqStore.literals.len() + last;

        // With cross-block history, the second half should produce a
        // much smaller "unmatched" residue than if there were no
        // history at all — the text repeats verbatim. Expect literals
        // < 25% of the second-half size.
        let second_size = full.len() - boundary;
        assert!(
            total_lits_second < second_size / 4,
            "cross-block history not helping: lits={} of {} bytes",
            total_lits_second,
            second_size
        );
        assert!(!seqs_first.is_empty() || seqStore.sequences.is_empty());
    }

    #[test]
    fn compress_block_fast_finds_repetitive_matches() {
        // Heavy self-similar input: "abcdef..." repeated. The
        // match finder should emit multiple sequences.
        let src: Vec<u8> = b"the quick brown fox jumps over the lazy dog. "
            .iter()
            .cycle()
            .take(2000)
            .copied()
            .collect();

        let mut ms = ZSTD_MatchState_t::new(ZSTD_compressionParameters {
            windowLog: 17,
            hashLog: 12,
            minMatch: 4,
            ..Default::default()
        });
        // Non-dict block: the encoder fills the hash table
        // progressively as it scans; no pre-seeding.
        let mut seq = SeqStore_t::with_capacity(1024, 131072);
        let mut rep: [u32; ZSTD_REP_NUM] = [1, 4, 8];

        let __ext = ms.dictContent.clone();
        let last_lits = ZSTD_compressBlock_fast(&mut ms, &mut seq, &mut rep, &src, &__ext, 0);

        assert!(
            !seq.sequences.is_empty(),
            "match finder emitted no sequences"
        );
        // A reasonable amount of savings: sequence count should be a
        // small fraction of srcSize, and literals should be < srcSize.
        let total_lits = seq.literals.len() + last_lits;
        assert!(
            total_lits < src.len(),
            "no savings: total lits = {total_lits}, src = {}",
            src.len()
        );
    }

    #[test]
    fn dict_and_ext_wrappers_route_through_live_fast_entries() {
        let src: Vec<u8> = b"the quick brown fox jumps over the lazy dog. "
            .iter()
            .cycle()
            .take(1024)
            .copied()
            .collect();
        let variants: [crate::compress::zstd_compress::ZSTD_BlockCompressor_f; 2] = [
            ZSTD_compressBlock_fast_dictMatchState,
            ZSTD_compressBlock_fast_extDict,
        ];

        for (idx, f) in variants.into_iter().enumerate() {
            let cp = ZSTD_compressionParameters {
                windowLog: 17,
                hashLog: 12,
                minMatch: 4,
                ..Default::default()
            };
            let mut ms = ZSTD_MatchState_t::new(cp);
            if idx == 0 {
                let dict = src[..512].to_vec();
                let mut dms = ZSTD_MatchState_t::new(cp);
                dms.dictContent = dict.clone();
                dms.window.base_offset = ZSTD_WINDOW_START_INDEX;
                dms.window.dictLimit = ZSTD_WINDOW_START_INDEX;
                dms.window.lowLimit = ZSTD_WINDOW_START_INDEX;
                dms.window.nextSrc = ZSTD_WINDOW_START_INDEX.wrapping_add(dict.len() as u32);
                dms.nextToUpdate = ZSTD_WINDOW_START_INDEX;
                ZSTD_fillHashTableForCDict(
                    &mut dms,
                    &dict,
                    ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_full,
                );
                ms.dictMatchState = Some(std::sync::Arc::new(dms));
            }
            let mut seq = SeqStore_t::with_capacity(1024, 131072);
            let mut rep = [1u32, 4, 8];
            let __ext = ms.dictContent.clone();
            let last_lits = f(&mut ms, &mut seq, &mut rep, &src, &__ext, 0);
            assert!(last_lits < src.len(), "variant {idx} emitted only literals");
            assert!(
                !seq.sequences.is_empty(),
                "variant {idx} regressed into a dead wrapper"
            );
        }
    }

    #[test]
    fn fast_dict_match_state_preserves_valid_repcodes() {
        let cp = ZSTD_compressionParameters {
            windowLog: 17,
            hashLog: 12,
            minMatch: 4,
            ..Default::default()
        };
        let dict = b"0123456789abcdef".to_vec();

        let mut dms = ZSTD_MatchState_t::new(cp);
        dms.dictContent = dict.clone();
        dms.window.base_offset = ZSTD_WINDOW_START_INDEX;
        dms.window.dictLimit = ZSTD_WINDOW_START_INDEX;
        dms.window.lowLimit = ZSTD_WINDOW_START_INDEX;
        dms.window.nextSrc = ZSTD_WINDOW_START_INDEX.wrapping_add(dict.len() as u32);

        let mut ms = ZSTD_MatchState_t::new(cp);
        ms.window.base_offset = 100;
        ms.window.dictLimit = 104;
        ms.window.lowLimit = 104;
        ms.window.nextSrc = ms.window.base_offset.wrapping_add(96);
        ms.dictMatchState = Some(std::sync::Arc::new(dms));

        let src: Vec<u8> = (0..96u8).map(|v| v.wrapping_mul(37)).collect();
        let mut seq = SeqStore_t::with_capacity(128, 4096);
        let mut rep = [12u32, 16, 8];

        let __ext = ms.dictContent.clone();
        let _ = ZSTD_compressBlock_fast_dictMatchState(&mut ms, &mut seq, &mut rep, &src, &__ext, 0);

        assert_eq!(rep[0], 12);
        assert_eq!(rep[1], 16);
    }

    #[test]
    fn fast_dict_match_state_empty_history_starts_at_second_byte_like_c() {
        let cp = ZSTD_compressionParameters {
            windowLog: 17,
            hashLog: 12,
            minMatch: 4,
            ..Default::default()
        };

        let mut dms = ZSTD_MatchState_t::new(cp);
        dms.window.base_offset = ZSTD_WINDOW_START_INDEX;
        dms.window.dictLimit = ZSTD_WINDOW_START_INDEX;
        dms.window.lowLimit = ZSTD_WINDOW_START_INDEX;
        dms.window.nextSrc = ZSTD_WINDOW_START_INDEX;

        let mut ms = ZSTD_MatchState_t::new(cp);
        ms.window.base_offset = ZSTD_WINDOW_START_INDEX;
        ms.window.dictLimit = ZSTD_WINDOW_START_INDEX;
        ms.window.lowLimit = ZSTD_WINDOW_START_INDEX;
        ms.window.nextSrc = ZSTD_WINDOW_START_INDEX + 64;
        ms.dictMatchState = Some(std::sync::Arc::new(dms));

        let src = b"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let mut seq = SeqStore_t::with_capacity(128, 4096);
        let mut rep = [0u32, 0, 0];

        let __ext = ms.dictContent.clone();
        let last_lits = ZSTD_compressBlock_fast_dictMatchState(&mut ms, &mut seq, &mut rep, src, &__ext, 0);

        assert!(last_lits <= src.len());
        assert_eq!(rep[0], 0);
        assert_eq!(rep[1], 0);
    }

    #[test]
    fn fill_hash_table_cctx_uses_upstream_loop_bound() {
        let mut ms = test_state();
        let src: Vec<u8> = (0..13u8).collect();

        ZSTD_fillHashTableForCCtx(&mut ms, &src, ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast);

        let hash = ZSTD_hashPtr(&src[3..], ms.cParams.hashLog, ms.cParams.minMatch);
        assert_eq!(ms.hashTable[hash], ms.window.base_offset + 3);
    }

    #[test]
    fn fill_hash_table_cdict_uses_upstream_loop_bound() {
        let mut ms = test_state();
        let src: Vec<u8> = (0..13u8).collect();

        ZSTD_fillHashTableForCDict(&mut ms, &src, ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast);

        let hash_and_tag = ZSTD_hashPtr(
            &src[3..],
            ms.cParams.hashLog + ZSTD_SHORT_CACHE_TAG_BITS,
            ms.cParams.minMatch,
        );
        let slot = hash_and_tag >> ZSTD_SHORT_CACHE_TAG_BITS;
        let expected = ((ms.window.base_offset + 3) << ZSTD_SHORT_CACHE_TAG_BITS)
            | (hash_and_tag as u32 & ((1u32 << ZSTD_SHORT_CACHE_TAG_BITS) - 1));

        assert_eq!(ms.hashTable[slot], expected);
    }

    #[test]
    fn fill_hash_table_cctx_full_fills_extra_empty_slots() {
        let mut ms = test_state();
        let src: Vec<u8> = (0..11u8).collect();

        ZSTD_fillHashTableForCCtx(&mut ms, &src, ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_full);

        for p in 1..3 {
            let hash = ZSTD_hashPtr(&src[p..], ms.cParams.hashLog, ms.cParams.minMatch);
            assert_eq!(ms.hashTable[hash], ms.window.base_offset + p as u32);
        }
    }

    #[test]
    fn fill_hash_table_cdict_fills_additional_slots() {
        // Full-dict fill touches extra positions beyond the step.
        // On the same input, CDict fill should leave at least as many
        // buckets non-zero as CCtx fill (typically strictly more).
        let src: Vec<u8> = (0..200u8).collect();

        let mut ms_cctx = test_state();
        ZSTD_fillHashTable(
            &mut ms_cctx,
            &src,
            ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast,
            ZSTD_tableFillPurpose_e::ZSTD_tfp_forCCtx,
        );
        let n_cctx = ms_cctx.hashTable.iter().filter(|&&c| c != 0).count();

        let mut ms_cdict = test_state();
        ZSTD_fillHashTable(
            &mut ms_cdict,
            &src,
            ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_full,
            ZSTD_tableFillPurpose_e::ZSTD_tfp_forCDict,
        );
        let n_cdict = ms_cdict.hashTable.iter().filter(|&&c| c != 0).count();

        assert!(
            n_cdict >= n_cctx,
            "CDict fill ({n_cdict}) should match or exceed CCtx fill ({n_cctx})"
        );
    }

    #[test]
    fn fill_hash_table_cdict_packs_short_cache_tags() {
        let mut ms = test_state();
        let src: Vec<u8> = (0..11u8).collect();
        ZSTD_fillHashTableForCDict(&mut ms, &src, ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast);

        let hash_and_tag = ZSTD_hashPtr(
            &src,
            ms.cParams.hashLog + ZSTD_SHORT_CACHE_TAG_BITS,
            ms.cParams.minMatch,
        );
        let slot = hash_and_tag >> ZSTD_SHORT_CACHE_TAG_BITS;
        let expected = (ms.window.base_offset << ZSTD_SHORT_CACHE_TAG_BITS)
            | (hash_and_tag as u32 & ((1u32 << ZSTD_SHORT_CACHE_TAG_BITS) - 1));

        assert_eq!(ms.hashTable[slot], expected);
    }

    #[test]
    fn fast_ext_dict_uses_external_dictionary_bytes() {
        let dict = b"abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ".to_vec();
        let src = b"mnopqrstuvwxyz012345".to_vec();

        let cp = ZSTD_compressionParameters {
            windowLog: 17,
            hashLog: 12,
            minMatch: 4,
            strategy: 1,
            ..Default::default()
        };

        let mut ms = ZSTD_MatchState_t::new(cp);
        ms.dictContent = dict.clone();
        ms.window.base_offset = ZSTD_WINDOW_START_INDEX;
        ms.nextToUpdate = ZSTD_WINDOW_START_INDEX;
        ZSTD_fillHashTableForCCtx(&mut ms, &dict, ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast);

        ms.window.dictBase_offset = ZSTD_WINDOW_START_INDEX;
        ms.window.lowLimit = ZSTD_WINDOW_START_INDEX;
        ms.window.dictLimit = ZSTD_WINDOW_START_INDEX.wrapping_add(dict.len() as u32);
        ms.window.base_offset = ms.window.dictLimit;
        ms.window.nextSrc = ms.window.base_offset.wrapping_add(src.len() as u32);
        ms.loadedDictEnd = dict.len() as u32;

        let mut seq = SeqStore_t::with_capacity(128, 4096);
        let mut rep = [1u32, 4, 8];
        let __ext = ms.dictContent.clone();
        let last_lits = ZSTD_compressBlock_fast_extDict(&mut ms, &mut seq, &mut rep, &src, &__ext, 0);

        assert!(last_lits < src.len(), "extDict path emitted only literals");
        assert!(
            !seq.sequences.is_empty(),
            "extDict path failed to emit any sequences"
        );
        assert!(OFFBASE_IS_OFFSET(seq.sequences[0].offBase));
        assert!(
            OFFBASE_TO_OFFSET(seq.sequences[0].offBase) > src.len() as u32,
            "first match offset {:?} did not reach into the external dictionary",
            seq.sequences[0]
        );
    }

    #[test]
    fn fast_ext_dict_ip2_repcode_rejects_prefix_start_boundary() {
        let dict = b"0123456789abcdef".to_vec();
        let src = b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_vec();

        let cp = ZSTD_compressionParameters {
            windowLog: 17,
            hashLog: 12,
            minMatch: 4,
            strategy: 1,
            ..Default::default()
        };

        let mut ms = ZSTD_MatchState_t::new(cp);
        ms.dictContent = dict.clone();
        ms.window.dictBase_offset = ZSTD_WINDOW_START_INDEX;
        ms.window.lowLimit = ZSTD_WINDOW_START_INDEX;
        ms.window.dictLimit = ZSTD_WINDOW_START_INDEX.wrapping_add(dict.len() as u32);
        ms.window.base_offset = ms.window.dictLimit;
        ms.window.nextSrc = ms.window.base_offset.wrapping_add(src.len() as u32);
        ms.loadedDictEnd = dict.len() as u32;

        let mut seq = SeqStore_t::with_capacity(128, 4096);
        let mut rep = [2u32, 4, 8];
        let __ext = ms.dictContent.clone();
        let _last_lits = ZSTD_compressBlock_fast_extDict(&mut ms, &mut seq, &mut rep, &src, &__ext, 0);

        assert!(
            !seq.sequences
                .iter()
                .any(|s| s.litLength == 2 && s.offBase == REPCODE_TO_OFFBASE(1)),
            "extDict ip2 repcode accepted repIndex == prefixStartIndex"
        );
    }

    #[test]
    fn fast_ext_dict_uses_window_dict_base_for_index_translation() {
        let mut dict = b"0123456789abcdef01234MATCH-window-dict-base-translation".to_vec();
        dict.extend_from_slice(b"xxxxnot-the-same-trailing-buffer");
        let dict_base = ZSTD_WINDOW_START_INDEX + 1000;
        let dict_limit = dict_base + 56;
        let src = b"MATCH-window-dict-base-translation".to_vec();

        let cp = ZSTD_compressionParameters {
            windowLog: 17,
            hashLog: 12,
            minMatch: 4,
            strategy: 1,
            ..Default::default()
        };

        let mut ms = ZSTD_MatchState_t::new(cp);
        ms.dictContent = dict.clone();
        ms.window.base_offset = dict_base;
        ms.nextToUpdate = dict_base;
        ZSTD_fillHashTableForCCtx(&mut ms, &dict, ZSTD_dictTableLoadMethod_e::ZSTD_dtlm_fast);

        ms.window.dictBase_offset = dict_base;
        ms.window.lowLimit = dict_base;
        ms.window.dictLimit = dict_limit;
        ms.window.base_offset = dict_limit;
        ms.window.nextSrc = dict_limit + src.len() as u32;
        ms.loadedDictEnd = dict_limit;

        let mut seq = SeqStore_t::with_capacity(128, 4096);
        let mut rep = [1u32, 4, 8];
        let __ext = ms.dictContent.clone();
        let _last_lits = ZSTD_compressBlock_fast_extDict(&mut ms, &mut seq, &mut rep, &src, &__ext, 0);

        assert!(
            !seq.sequences.is_empty(),
            "extDict path failed to find the dictionary match"
        );
        assert_eq!(OFFBASE_TO_OFFSET(seq.sequences[0].offBase), 35);
    }
}
