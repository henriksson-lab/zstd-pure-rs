//! Dictionary trainer — mirror of `zstd/lib/dictBuilder/`.
//!
//! One Rust file per upstream C source: `divsufsort.rs` (suffix sorter),
//! `cover.rs` (COVER), `fastcover.rs` (fastCover), `zdict.rs` (the `ZDICT_*`
//! API, entropy analysis, finalization, and the legacy trainer).

mod cover;
mod divsufsort;
pub(crate) mod fastcover;
pub(crate) mod zdict;

pub use cover::{ZDICT_optimizeTrainFromBuffer_cover, ZDICT_trainFromBuffer_cover};
pub use fastcover::{ZDICT_optimizeTrainFromBuffer_fastCover, ZDICT_trainFromBuffer_fastCover};
pub use zdict::{
    ZDICT_addEntropyTablesFromBuffer, ZDICT_cover_params_t, ZDICT_fastCover_params_t,
    ZDICT_finalizeDictionary, ZDICT_getDictHeaderSize, ZDICT_getDictID, ZDICT_getErrorName,
    ZDICT_isError, ZDICT_legacy_params_t, ZDICT_params_t, ZDICT_trainFromBuffer,
    ZDICT_trainFromBuffer_legacy,
};

use crate::common::error::{ErrorCode, ERROR};

/// Rust: a trainer buffer that upstream mallocs and NULL-checks, so an
/// allocation failure returns `memory_allocation` instead of aborting.
fn training_vec<T: Clone>(count: usize, value: T) -> Result<Vec<T>, usize> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(count)
        .map_err(|_| ERROR(ErrorCode::MemoryAllocation))?;
    buffer.resize(count, value);
    Ok(buffer)
}

/// `training_vec` for upstream's malloc + memcpy copies.
fn training_copy<T: Copy>(source: &[T]) -> Result<Vec<T>, usize> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(source.len())
        .map_err(|_| ERROR(ErrorCode::MemoryAllocation))?;
    buffer.extend_from_slice(source);
    Ok(buffer)
}

/// Check explicit C-style lengths before trainers turn samples into raw
/// pointers. The checked sum also bounds every partial sample offset.
pub(crate) fn validate_training_buffers(
    dict: &[u8],
    capacity: usize,
    samples: &[u8],
    sizes: &[usize],
    count: u32,
) -> Result<usize, usize> {
    if capacity > dict.len() {
        return Err(ERROR(ErrorCode::DstSizeTooSmall));
    }
    let sizes = sizes
        .get(..count as usize)
        .ok_or_else(|| ERROR(ErrorCode::SrcSizeWrong))?;
    let total = sizes
        .iter()
        .try_fold(0usize, |sum, &size| sum.checked_add(size))
        .ok_or_else(|| ERROR(ErrorCode::SrcSizeWrong))?;
    if total > samples.len() {
        return Err(ERROR(ErrorCode::SrcSizeWrong));
    }
    Ok(total)
}
