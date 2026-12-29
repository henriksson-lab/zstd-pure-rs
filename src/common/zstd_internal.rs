//! Selected translations from `lib/common/zstd_internal.h` — the
//! shared helpers used by both compress and decompress paths.

use crate::common::mem::{MEM_read32, MEM_read64, MEM_write32, MEM_write64};

/// Single-cache-line L1 prefetch hint for an address inside a slice.
/// Mirrors upstream's `PREFETCH_L1(ptr)` macro: real `_mm_prefetch` /
/// `prfm pldl1keep` where available, no-op fallback elsewhere. This is
/// strictly a hint — the address is allowed to be out of bounds and is
/// never dereferenced safely.
#[inline(always)]
pub fn ZSTD_prefetchL1<T>(ptr: *const T) {
    // SAFETY: SSE is enabled (cfg); a prefetch is a hint that never dereferences, so any address
    // is allowed.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse"))]
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
    // SAFETY: SSE is enabled (cfg); a prefetch is a hint that never dereferences, so any address
    // is allowed.
    #[cfg(all(target_arch = "x86", target_feature = "sse"))]
    unsafe {
        core::arch::x86::_mm_prefetch(ptr as *const i8, core::arch::x86::_MM_HINT_T0);
    }
    // Miri cannot run inline assembly.
    // SAFETY: `prfm` only hints the cache; it does not access memory (`readonly`, no stack, flags
    // kept).
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) ptr, options(nostack, readonly, preserves_flags));
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse"),
        all(target_arch = "x86", target_feature = "sse"),
        all(target_arch = "aarch64", not(miri)),
    )))]
    {
        let _ = ptr;
    }
}

/// L2 prefetch hint used by upstream's `PREFETCH_AREA(ptr, size)` macro.
#[inline(always)]
fn ZSTD_prefetchL2<T>(ptr: *const T) {
    // SAFETY: SSE is enabled (cfg); a prefetch is a hint that never dereferences, so any address
    // is allowed.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse"))]
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr as *const i8, core::arch::x86_64::_MM_HINT_T1);
    }
    // SAFETY: SSE is enabled (cfg); a prefetch is a hint that never dereferences, so any address
    // is allowed.
    #[cfg(all(target_arch = "x86", target_feature = "sse"))]
    unsafe {
        core::arch::x86::_mm_prefetch(ptr as *const i8, core::arch::x86::_MM_HINT_T1);
    }
    // Miri cannot run inline assembly.
    // SAFETY: `prfm` only hints the cache; it does not access memory (`readonly`, no stack, flags
    // kept).
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    unsafe {
        core::arch::asm!("prfm pldl2keep, [{0}]", in(reg) ptr, options(nostack, readonly, preserves_flags));
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse"),
        all(target_arch = "x86", target_feature = "sse"),
        all(target_arch = "aarch64", not(miri)),
    )))]
    {
        let _ = ptr;
    }
}

/// Convenience: prefetch byte at `slice[off]` (or beyond — out-of-bound
/// addresses are fine for a hint, the CPU just ignores them).
#[inline(always)]
pub fn prefetchSliceByte(slice: &[u8], off: usize) {
    ZSTD_prefetchL1(slice.as_ptr().wrapping_add(off));
}

pub const WILDCOPY_OVERLENGTH: usize = 32;
pub const WILDCOPY_VECLEN: usize = 16;
pub const ZSTD_WORKSPACETOOLARGE_FACTOR: usize = 3;
pub const ZSTD_WORKSPACETOOLARGE_MAXDURATION: usize = 128;

/// Port of upstream's `PREFETCH_AREA` macro (`compiler.h`). Upstream
/// walks the region in byte cache-line strides and emits L2 prefetch
/// hints. The hints are non-observing: they compute addresses but never
/// load from the slice.
#[inline]
pub fn ZSTD_prefetchArea<T>(slice: &[T]) {
    const CACHELINE_BYTES: usize = 64;
    let elem_bytes = core::mem::size_of::<T>();
    if slice.is_empty() || elem_bytes == 0 {
        return;
    }
    let base = slice.as_ptr() as *const u8;
    let size = slice.len().saturating_mul(elem_bytes);
    let mut pos = 0usize;
    while pos < size {
        ZSTD_prefetchL2(base.wrapping_add(pos));
        pos += CACHELINE_BYTES;
    }
}

/// Upstream `repStartValue[ZSTD_REP_NUM]`. The default repcode
/// history that every compressed block inherits before its first
/// sequence — `{1, 4, 8}` matches the three slots of upstream's
/// `ZSTD_compressedBlockState_t.rep[]`.
pub const repStartValue: [u32; 3] = [1, 4, 8];

/// Port of `ZSTD_invalidateRepCodes` body. Upstream resets all three
/// slots to zero so the next block can't reuse any repcode — useful
/// when the caller has committed a discontinuity upstream cannot see.
///
/// Rust-port note: upstream's signature is
/// `ZSTD_invalidateRepCodes(ZSTD_CCtx*)`; we take the `rep` slice
/// directly so the helper stays reusable from call sites that have
/// a `[u32; 3]` but no CCtx (e.g. tests, `ZSTD_compressFrame_fast`
/// standalone paths). The CCtx-receiving caller side invalidates
/// both `prev_rep` and `next_rep` explicitly via two calls.
#[inline]
pub fn ZSTD_invalidateRepCodes(rep: &mut [u32; 3]) {
    for r in rep.iter_mut() {
        *r = 0;
    }
}

/// Port of the rep-only part of `ZSTD_reset_compressedBlockState` —
/// initialize the rep history to `repStartValue`. The entropy-table
/// repeat-mode resets live with their owning types and are applied
/// by the caller (`ZSTD_entropyCTables_t::default()`).
#[inline]
pub fn ZSTD_reset_compressedBlockState_rep(rep: &mut [u32; 3]) {
    *rep = repStartValue;
}

/// Mirror of `ZSTD_overlap_e`. Upstream also declares (but doesn't
/// define) `ZSTD_overlap_dst_before_src`, so we preserve only the two
/// legitimate variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZSTD_overlap_e {
    ZSTD_no_overlap,
    ZSTD_overlap_src_before_dst,
}

/// Port of `ZSTD_selectAddr`. Upstream uses x86-specific inline asm
/// to encourage branchless codegen; semantically it is just a
/// conditional address select.
#[inline]
pub fn ZSTD_selectAddr<'a, T>(index: u32, lowLimit: u32, candidate: &'a T, backup: &'a T) -> &'a T {
    if index >= lowLimit {
        candidate
    } else {
        backup
    }
}

/// Port of `ZSTD_safecopyLiterals` (`zstd_compress_internal.h:700`).
/// Copies bytes from `src[ip..iend]` to `dst[op..]`, using upstream's
/// no-overlap wildcopy up to `ilimit_w` and a safe byte-by-byte tail
/// past it. Only called when the sequence extends past `ilimit_w`, so
/// the tail is the hot path.
///
/// Rust-port note: upstream takes raw pointers; our port takes
/// `(dst, op, src, ip, iend, ilimit_w)` as indices. Caller must
/// guarantee `iend > ilimit_w` and enough source/destination headroom
/// for the wildcopy prefix, which writes one 16-byte vector even when
/// `ip == ilimit_w`.
pub fn ZSTD_safecopyLiterals(
    dst: &mut [u8],
    op: usize,
    src: &[u8],
    ip: usize,
    iend: usize,
    ilimit_w: usize,
) {
    debug_assert!(iend > ilimit_w);
    let mut op_cur = op;
    let mut ip_cur = ip;
    if ip_cur <= ilimit_w {
        let n = ilimit_w - ip_cur;
        wild_copy16_from_slices(dst, op_cur, src, ip_cur);
        if 16 < n {
            let mut wild_op = op_cur + 16;
            let mut wild_ip = ip_cur + 16;
            let wild_oend = op_cur + n;
            while wild_op < wild_oend {
                wild_copy16_from_slices(dst, wild_op, src, wild_ip);
                wild_op += 16;
                wild_ip += 16;
                wild_copy16_from_slices(dst, wild_op, src, wild_ip);
                wild_op += 16;
                wild_ip += 16;
            }
        }
        op_cur += n;
        ip_cur = ilimit_w;
    }
    while ip_cur < iend {
        dst[op_cur] = src[ip_cur];
        op_cur += 1;
        ip_cur += 1;
    }
}

/// No-overlap slice form of the `ZSTD_wildcopy` fast path. Used by
/// `ZSTD_safecopyLiterals`, whose source and destination are modeled
/// as separate slices in this port.
#[inline]
fn wild_copy16_from_slices(dst: &mut [u8], op: usize, src: &[u8], ip: usize) {
    let a = MEM_read64(&src[ip..ip + 8]);
    let b = MEM_read64(&src[ip + 8..ip + 16]);
    MEM_write64(&mut dst[op..op + 8], a);
    MEM_write64(&mut dst[op + 8..op + 16], b);
}

/// Port of `ZSTD_copy8` — 8-byte memcpy via one 64-bit load/store.
#[inline]
pub fn ZSTD_copy8(dst: &mut [u8], src: &[u8]) {
    let v = MEM_read64(src);
    MEM_write64(dst, v);
}

/// Port of `ZSTD_copy16` — 16-byte memcpy as two 64-bit load/store pairs.
#[inline]
pub fn ZSTD_copy16(dst: &mut [u8], src: &[u8]) {
    let a = MEM_read64(&src[..8]);
    let b = MEM_read64(&src[8..16]);
    MEM_write64(&mut dst[..8], a);
    MEM_write64(&mut dst[8..16], b);
}

/// Port of `ZSTD_wildcopy`. Copies `length` bytes from `buf[src_ip..]`
/// to `buf[dst_op..]`, potentially reading up to `WILDCOPY_OVERLENGTH`
/// bytes past the logical end of the source region. Handles
/// short-offset self-overlap when `ovtype == ZSTD_overlap_src_before_dst`.
///
/// Rust signature note: upstream takes raw `(dst_ptr, src_ptr, length)`;
/// Rust forbids overlapping `&mut`/`&` into one buffer, so the Rust port
/// takes a single `&mut [u8]` plus two indices, mirroring the
/// `ZSTD_overlapCopy8` signature.
pub fn ZSTD_wildcopy(
    buf: &mut [u8],
    dst_op: usize,
    src_ip: usize,
    length: usize,
    ovtype: ZSTD_overlap_e,
) {
    let diff = dst_op as isize - src_ip as isize;
    let mut op = dst_op;
    let mut ip = src_ip;
    let oend = op + length;

    if ovtype == ZSTD_overlap_e::ZSTD_overlap_src_before_dst && diff < WILDCOPY_VECLEN as isize {
        // Short-offset self-overlap: advance by 8 bytes per step,
        // respecting the overlap invariant (`op - ip >= 8` is what
        // the caller of `ZSTD_wildcopy` promises in this branch).
        loop {
            let v = MEM_read64(&buf[ip..]);
            MEM_write64(&mut buf[op..], v);
            op += 8;
            ip += 8;
            if op >= oend {
                break;
            }
        }
    } else {
        debug_assert!(diff >= WILDCOPY_VECLEN as isize || diff <= -(WILDCOPY_VECLEN as isize));
        // Upstream biases the first copy to 16 bytes then runs two
        // 16-byte copies per loop iteration. The wrapping `usize`
        // arithmetic on `ip`/`op` is safe because all indices stay
        // within `buf` by the caller's overlength contract.
        wild_copy16(buf, op, ip);
        if 16 >= length {
            return;
        }
        op += 16;
        ip += 16;
        while op < oend {
            wild_copy16(buf, op, ip);
            op += 16;
            ip += 16;
            wild_copy16(buf, op, ip);
            op += 16;
            ip += 16;
        }
    }
}

/// Helper for `ZSTD_wildcopy`. Takes a single buffer + indices so the
/// single-borrow model works even when dst and src regions are close.
fn wild_copy16(buf: &mut [u8], op: usize, ip: usize) {
    // Read first so we can write without aliasing concerns.
    let a = MEM_read64(&buf[ip..ip + 8]);
    let b = MEM_read64(&buf[ip + 8..ip + 16]);
    MEM_write64(&mut buf[op..op + 8], a);
    MEM_write64(&mut buf[op + 8..op + 16], b);
}

/// Port of `ZSTD_limitCopy`. Copies `min(dstCapacity, srcSize)` bytes
/// and returns the count.
pub fn ZSTD_limitCopy(dst: &mut [u8], src: &[u8]) -> usize {
    let n = dst.len().min(src.len());
    if n > 0 {
        dst[..n].copy_from_slice(&src[..n]);
    }
    n
}

/// Port of `ZSTD_cpuSupportsBmi2` (zstd_internal.h:320). Upstream
/// probes CPUID for BMI1 + BMI2 support. The Rust port uses runtime
/// detection for the same BMI2-gated HUF / sequence encoding paths.
#[inline]
pub fn ZSTD_cpuSupportsBmi2() -> i32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if !bmi2_disabled_for_test()
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
        {
            1
        } else {
            0
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        0
    }
}

/// Rust-only: the single run-time check behind every
/// `#[target_feature(enable = "bmi1,bmi2,lzcnt")]` fast path. One binary
/// runs on any x86_64 CPU; the scalar bodies are taken when the CPU lacks
/// these instructions, with byte-identical output either way. Callers may
/// enter a `target_feature` function only when this returns true.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn ZSTD_rs_bmi2Dispatch() -> bool {
    !bmi2_disabled_for_test()
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
        && std::is_x86_feature_detected!("lzcnt")
}

#[cfg(test)]
std::thread_local! {
    static BMI2_DISABLED_FOR_TEST: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// Test-only: run `f` on this thread as if the CPU lacked BMI1/BMI2/LZCNT,
/// so the scalar fallbacks are exercised on hosts that have them. It can
/// only turn the fast paths off, never on, so it cannot make a
/// `target_feature` call unsound.
#[cfg(test)]
pub(crate) fn with_bmi2_disabled<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            BMI2_DISABLED_FOR_TEST.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(BMI2_DISABLED_FOR_TEST.with(|c| c.replace(true)));
    f()
}

#[inline(always)]
fn bmi2_disabled_for_test() -> bool {
    #[cfg(test)]
    {
        BMI2_DISABLED_FOR_TEST.with(|c| c.get())
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Port of `ZSTD_copy4`. Kept here so compress + decompress can share.
#[inline]
pub fn ZSTD_copy4(dst: &mut [u8], src: &[u8]) {
    let v = MEM_read32(src);
    MEM_write32(dst, v);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ZSTD_overlap_e_discriminants_match_upstream() {
        // Upstream: `typedef enum { ZSTD_no_overlap,
        // ZSTD_overlap_src_before_dst } ZSTD_overlap_e;` — default
        // sequential 0/1. `ZSTD_wildcopy` dispatches on this; flipping
        // the two values would silently swap which overlap mode is
        // "safe no-overlap" vs "upstream src before dst".
        assert_eq!(ZSTD_overlap_e::ZSTD_no_overlap as u32, 0);
        assert_eq!(ZSTD_overlap_e::ZSTD_overlap_src_before_dst as u32, 1);
    }

    #[test]
    fn wildcopy_handles_length_exactly_16() {
        // Exactly VECLEN: exercises the early-return path after the
        // first 16-byte copy.
        let mut buf = [0u8; 64];
        for (i, b) in buf.iter_mut().enumerate().take(16) {
            *b = (i + 1) as u8;
        }
        ZSTD_wildcopy(&mut buf, 32, 0, 16, ZSTD_overlap_e::ZSTD_no_overlap);
        for i in 0..16 {
            assert_eq!(buf[32 + i], (i + 1) as u8);
        }
    }

    #[test]
    fn copy4_is_exactly_4_bytes() {
        let src = [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x01, 0x02];
        let mut dst = [0u8; 8];
        ZSTD_copy4(&mut dst, &src);
        assert_eq!(&dst[..4], &[0xAA, 0xBB, 0xCC, 0xDD]);
        assert_eq!(&dst[4..], &[0u8, 0, 0, 0]); // bytes 4..8 untouched
    }

    #[test]
    fn selectAddr_returns_candidate_only_when_index_in_range() {
        let candidate = 11u32;
        let backup = 22u32;
        assert_eq!(*ZSTD_selectAddr(9, 9, &candidate, &backup), 11);
        assert_eq!(*ZSTD_selectAddr(8, 9, &candidate, &backup), 22);
    }

    #[test]
    fn repStartValue_matches_upstream() {
        assert_eq!(repStartValue, [1u32, 4, 8]);
    }

    #[test]
    fn workspace_too_large_constants_match_upstream() {
        assert_eq!(ZSTD_WORKSPACETOOLARGE_FACTOR, 3);
        assert_eq!(ZSTD_WORKSPACETOOLARGE_MAXDURATION, 128);
    }

    #[test]
    fn prefetch_slice_byte_uses_wrapping_address_arithmetic() {
        let src = [0u8; 1];
        prefetchSliceByte(&src, usize::MAX);
    }

    #[test]
    fn invalidateRepCodes_zeros_all_slots() {
        let mut r = [5u32, 9, 17];
        ZSTD_invalidateRepCodes(&mut r);
        assert_eq!(r, [0u32; 3]);
    }

    #[test]
    fn reset_compressedBlockState_rep_matches_default() {
        let mut r = [0u32, 0, 0];
        ZSTD_reset_compressedBlockState_rep(&mut r);
        assert_eq!(r, repStartValue);
    }

    #[test]
    fn wildcopy_no_overlap_copies_exactly() {
        let mut buf = [0u8; 64];
        // src region [0..16] = 0..15; dst region [32..48] must match after copy.
        for (i, slot) in buf.iter_mut().enumerate().take(16) {
            *slot = i as u8;
        }
        ZSTD_wildcopy(&mut buf, 32, 0, 16, ZSTD_overlap_e::ZSTD_no_overlap);
        for i in 0..16 {
            assert_eq!(buf[32 + i], i as u8);
        }
    }

    #[test]
    fn wildcopy_no_overlap_longer_than_16() {
        let mut buf = [0u8; 128];
        for (i, slot) in buf.iter_mut().enumerate().take(48) {
            *slot = i as u8;
        }
        ZSTD_wildcopy(&mut buf, 64, 0, 48, ZSTD_overlap_e::ZSTD_no_overlap);
        for i in 0..48 {
            assert_eq!(buf[64 + i], i as u8, "byte {i} mismatch");
        }
    }

    #[test]
    fn wildcopy_src_before_dst_small_offset_spreads() {
        // Short-offset repeat: seed buf[0..8] with 'A'..'H'; invoke
        // wildcopy with op=8, ip=0, length=24, src_before_dst. After
        // copy we expect buf[0..32] = ABCDEFGH repeated 4×.
        let mut buf = [0u8; 64];
        for (i, slot) in buf.iter_mut().enumerate().take(8) {
            *slot = b'A' + i as u8;
        }
        ZSTD_wildcopy(
            &mut buf,
            8,
            0,
            24,
            ZSTD_overlap_e::ZSTD_overlap_src_before_dst,
        );
        #[allow(clippy::needless_range_loop)]
        for i in 0..32 {
            assert_eq!(buf[i], b'A' + (i % 8) as u8, "pos {i}");
        }
    }

    #[test]
    fn wildcopy_src_before_dst_zero_length_still_wildcopies_once() {
        // Upstream's short-overlap branch is a do/while COPY8, even
        // when length == 0.
        let mut buf = [0u8; 32];
        buf[..8].copy_from_slice(b"ABCDEFGH");
        ZSTD_wildcopy(
            &mut buf,
            8,
            0,
            0,
            ZSTD_overlap_e::ZSTD_overlap_src_before_dst,
        );
        assert_eq!(&buf[8..16], b"ABCDEFGH");
    }

    #[test]
    fn wildcopy_no_overlap_zero_length_still_copies_16() {
        // Upstream's no-overlap branch unconditionally performs the
        // first COPY16 before checking the requested length.
        let mut buf = [0u8; 48];
        for (i, slot) in buf.iter_mut().enumerate().take(16) {
            *slot = (0xA0 + i) as u8;
        }
        ZSTD_wildcopy(&mut buf, 24, 0, 0, ZSTD_overlap_e::ZSTD_no_overlap);
        assert_eq!(
            &buf[24..40],
            &[
                0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xAB, 0xAC, 0xAD,
                0xAE, 0xAF
            ]
        );
    }

    #[test]
    fn safecopy_literals_wildcopies_prefix_then_byte_copies_tail() {
        let mut src = [0u8; 64];
        for (i, slot) in src.iter_mut().enumerate() {
            *slot = i as u8;
        }
        let mut dst = [0xFFu8; 64];

        ZSTD_safecopyLiterals(&mut dst, 8, &src, 3, 11, 7);

        assert_eq!(&dst[8..16], &src[3..11]);
        assert_eq!(&dst[16..24], &src[11..19]);
        assert_eq!(dst[24], 0xFF);
    }

    #[test]
    fn safecopy_literals_zero_prefix_still_wildcopies_once() {
        let mut src = [0u8; 32];
        for (i, slot) in src.iter_mut().enumerate() {
            *slot = (0x40 + i) as u8;
        }
        let mut dst = [0xEEu8; 32];

        ZSTD_safecopyLiterals(&mut dst, 0, &src, 4, 5, 4);

        assert_eq!(&dst[..16], &src[4..20]);
        assert_eq!(dst[16], 0xEE);
    }

    #[test]
    fn copy4_copy8_copy16_sanity() {
        let src = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let mut dst = [0u8; 16];
        ZSTD_copy4(&mut dst, &src);
        assert_eq!(&dst[..4], &src[..4]);
        ZSTD_copy8(&mut dst, &src);
        assert_eq!(&dst[..8], &src[..8]);
        ZSTD_copy16(&mut dst, &src);
        assert_eq!(&dst[..16], &src[..16]);
    }

    #[test]
    fn limit_copy_caps_at_min() {
        let src = [1u8, 2, 3, 4, 5];
        let mut dst = [0u8; 8];
        let n = ZSTD_limitCopy(&mut dst, &src);
        assert_eq!(n, 5);
        assert_eq!(&dst[..5], &src);

        let mut dst2 = [0u8; 3];
        let n = ZSTD_limitCopy(&mut dst2, &src);
        assert_eq!(n, 3);
        assert_eq!(&dst2, &[1, 2, 3]);
    }
}

#[cfg(test)]
mod bmi2_fallback_tests {
    use super::with_bmi2_disabled;
    use crate::common::error::ERR_isError;
    use crate::compress::zstd_compress::{ZSTD_compress, ZSTD_compressBound};
    use crate::decompress::zstd_decompress::ZSTD_decompress;

    /// Text-like data with repeats (matches, Huffman literals, all three
    /// FSE tables) plus a pseudo-random tail (raw/incompressible blocks).
    fn sample() -> Vec<u8> {
        let words = [&b"zstandard "[..], b"entropy ", b"huffman ", b"sequence ", b"window\n"];
        let mut v = Vec::new();
        let mut x: u32 = 0x9E37_79B9;
        while v.len() < 600_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            v.extend_from_slice(words[(x % 5) as usize]);
            if x % 7 == 0 {
                v.extend_from_slice(&x.to_le_bytes());
            }
        }
        for _ in 0..50_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            v.push(x as u8);
        }
        v
    }

    fn compress(src: &[u8], level: i32) -> Vec<u8> {
        let mut dst = vec![0u8; ZSTD_compressBound(src.len())];
        let n = ZSTD_compress(&mut dst, src, level);
        assert!(!ERR_isError(n), "compress level {level}");
        dst.truncate(n);
        dst
    }

    fn decompress(frame: &[u8], size: usize) -> Vec<u8> {
        let mut out = vec![0u8; size];
        let n = ZSTD_decompress(&mut out, frame);
        assert_eq!(n, size, "decompress");
        out
    }

    /// The scalar fallbacks (taken on CPUs without BMI1/BMI2/LZCNT) give
    /// the same compressed bytes as the BMI2 paths, and each decoder path
    /// reads the other's frames back.
    #[test]
    fn scalar_and_bmi2_paths_agree() {
        let src = sample();
        for level in [-3, 1, 3, 9, 19] {
            let fast = compress(&src, level);
            let scalar = with_bmi2_disabled(|| compress(&src, level));
            assert_eq!(fast, scalar, "level {level}: compressed bytes differ");
            assert_eq!(with_bmi2_disabled(|| decompress(&fast, src.len())), src);
            assert_eq!(decompress(&scalar, src.len()), src);
        }
    }

    #[test]
    fn disabling_is_scoped_to_the_closure() {
        let before = super::ZSTD_cpuSupportsBmi2();
        assert_eq!(with_bmi2_disabled(super::ZSTD_cpuSupportsBmi2), 0);
        assert_eq!(super::ZSTD_cpuSupportsBmi2(), before);
    }
}
