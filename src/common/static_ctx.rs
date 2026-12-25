//! Rust-only: the heap objects behind the `ZSTD_initStatic*` functions.
//!
//! Upstream builds a static context inside the caller's workspace. The
//! port can't (a typed write there would leave padding bytes for safe code
//! to read once the borrow ends), so the object is a heap allocation that
//! the returned `&'a mut` borrows for the workspace's lifetime. Leaking a
//! new one per call made the common "re-init the same workspace per
//! request" pattern grow memory without bound; instead the object made for
//! a workspace address is kept here and dropped when that address is
//! initialized again.
//!
//! Soundness: the reference returned for a workspace borrows it mutably
//! for its whole lifetime. A later call for the same address needs a new
//! mutable borrow covering that (non-empty, callers check a minimum size)
//! memory, which can't exist until every earlier borrow, and with it the
//! earlier reference, has ended; two live mutable borrows of non-empty
//! memory never share a start address. So the object an entry holds is
//! unreferenced when it is replaced.

use std::any::TypeId;
use std::sync::Mutex;

struct Entry {
    kind: TypeId,
    addr: usize,
    ptr: usize,
    drop_fn: unsafe fn(usize),
}

static REGISTRY: Mutex<Vec<Entry>> = Mutex::new(Vec::new());

/// # Safety
/// `ptr` came from `Box::<T>::into_raw` and is not referenced.
unsafe fn drop_boxed<T>(ptr: usize) {
    // SAFETY: per the contract above.
    drop(unsafe { Box::from_raw(ptr as *mut T) });
}

/// Registers `object` as the static object of kind `T` for the workspace
/// `workspace` (non-empty), dropping the one an earlier call made for the
/// same address, and returns it borrowed for the workspace's lifetime.
pub(crate) fn ZSTD_staticObject<T: Send + 'static>(workspace: &mut [u8], object: Box<T>) -> &mut T {
    assert!(!workspace.is_empty());
    let addr = workspace.as_mut_ptr() as usize;
    let kind = TypeId::of::<T>();
    let ptr = Box::into_raw(object);
    let mut registry = REGISTRY.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let entry = Entry {
        kind,
        addr,
        ptr: ptr as usize,
        drop_fn: drop_boxed::<T>,
    };
    let previous = match registry.iter_mut().find(|e| e.kind == kind && e.addr == addr) {
        Some(slot) => Some(core::mem::replace(slot, entry)),
        None => {
            registry.push(entry);
            None
        }
    };
    drop(registry);
    if let Some(previous) = previous {
        // SAFETY: the earlier object for this address is unreferenced (see
        // the module comment) and was boxed by this function for its kind.
        unsafe { (previous.drop_fn)(previous.ptr) };
    }
    // SAFETY: `ptr` is a live, uniquely owned allocation; the registry only
    // drops it once a later call proves the returned borrow has ended.
    unsafe { &mut *ptr }
}
