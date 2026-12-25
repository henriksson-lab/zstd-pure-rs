//! Translation of `lib/common/pool.c` — a tiny thread pool used by
//! multi-threaded compression.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

#[derive(Clone, Copy)]
struct Task {
    job: fn(*mut core::ffi::c_void),
    opaque: usize,
}

#[derive(Default)]
struct PoolState {
    queue: VecDeque<Task>,
    queue_limit: usize,
    active_jobs: usize,
    shutdown: bool,
    live_workers: usize,
    thread_limit: usize,
}

struct Shared {
    state: Mutex<PoolState>,
    work_ready: Condvar,
    queue_space: Condvar,
    idle: Condvar,
}

/// Shared ownership keeps attached pools alive after the caller drops its handle.
#[derive(Clone)]
pub struct POOL_ctx {
    shared: Arc<Shared>,
    workers: Arc<PoolWorkers>,
}

struct PoolWorkers {
    shared: Arc<Shared>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl Drop for PoolWorkers {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().expect("pool mutex");
            state.shutdown = true;
            self.shared.work_ready.notify_all();
            self.shared.queue_space.notify_all();
            self.shared.idle.notify_all();
        }
        for handle in self.handles.get_mut().expect("pool workers mutex").drain(..) {
            let _ = handle.join();
        }
    }
}

/// Port of `POOL_thread` (`pool.c:67`). Worker loop: waits on the
/// condvar for a job, executes it, and signals idle when the queue
/// drains. Exits when shutdown is flagged and no more work should run.
fn pool_thread(shared: Arc<Shared>) {
    loop {
        let task = {
            let mut state = shared.state.lock().expect("pool mutex");
            while state.queue.is_empty() || state.active_jobs >= state.thread_limit {
                if state.shutdown {
                    state.live_workers = state.live_workers.saturating_sub(1);
                    shared.idle.notify_all();
                    return;
                }
                state = shared.work_ready.wait(state).expect("pool condvar");
            }
            let task = state.queue.pop_front().expect("non-empty pool queue");
            state.active_jobs += 1;
            shared.queue_space.notify_one();
            task
        };

        // A panicking job must not take the worker (and its `active_jobs`
        // slot) with it, or later `POOL_add` calls wait forever. The job's
        // own completion channel is dropped while unwinding, so its owner
        // sees the failure.
        let job = task.job;
        let opaque = task.opaque;
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            job(opaque as *mut core::ffi::c_void)
        }));

        let mut state = shared.state.lock().expect("pool mutex");
        state.active_jobs = state.active_jobs.saturating_sub(1);
        shared.queue_space.notify_one();
        if state.active_jobs == 0 && state.queue.is_empty() {
            shared.idle.notify_all();
        }
    }
}

/// Port of `POOL_create`.
pub fn POOL_create(numThreads: usize, queueSize: usize) -> Option<Box<POOL_ctx>> {
    POOL_create_advanced(
        numThreads,
        queueSize,
        crate::compress::zstd_compress::ZSTD_customMem::default(),
    )
}

/// Port of `POOL_create_advanced` (pool.c:115).
pub fn POOL_create_advanced(
    numThreads: usize,
    queueSize: usize,
    _customMem: crate::compress::zstd_compress::ZSTD_customMem,
) -> Option<Box<POOL_ctx>> {
    if numThreads == 0 {
        return None;
    }
    let queue_size = queueSize.checked_add(1)?;
    let mut queue = VecDeque::new();
    if queue.try_reserve_exact(queue_size).is_err() {
        return None;
    }
    let mut workers = Vec::new();
    if workers.try_reserve_exact(numThreads).is_err() {
        return None;
    }
    let shared = Arc::new(Shared {
        state: Mutex::new(PoolState {
            queue,
            queue_limit: queueSize,
            thread_limit: numThreads,
            ..PoolState::default()
        }),
        work_ready: Condvar::new(),
        queue_space: Condvar::new(),
        idle: Condvar::new(),
    });
    let ctx = crate::common::try_box(POOL_ctx {
        workers: Arc::new(PoolWorkers {
            shared: Arc::clone(&shared),
            handles: Mutex::new(workers),
        }),
        shared,
    })?;
    if POOL_resize(&ctx, numThreads) != 0 {
        return None;
    }
    Some(ctx)
}

/// Rust-only helper: upstream's `ZSTD_threadPool*` comparison. Two
/// handles are the same pool when they share its state.
pub(crate) fn POOL_isSame(a: Option<&POOL_ctx>, b: Option<&POOL_ctx>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Arc::ptr_eq(&a.shared, &b.shared),
        (None, None) => true,
        _ => false,
    }
}

/// Port of `POOL_free`.
pub fn POOL_free(ctx: Option<Box<POOL_ctx>>) {
    drop(ctx);
}

fn pool_sizeof_ctx(ctx: &POOL_ctx) -> usize {
    let state = ctx.shared.state.lock().expect("pool mutex");
    core::mem::size_of::<POOL_ctx>()
        + core::mem::size_of::<Shared>()
        + ctx.workers.handles.lock().expect("pool workers mutex").len() * core::mem::size_of::<JoinHandle<()>>()
        + (state.queue_limit + 1) * core::mem::size_of::<Task>()
}

pub trait PoolSizeofArg {
    fn pool_sizeof(self) -> usize;
}

impl PoolSizeofArg for &POOL_ctx {
    fn pool_sizeof(self) -> usize {
        pool_sizeof_ctx(self)
    }
}

impl PoolSizeofArg for &Box<POOL_ctx> {
    fn pool_sizeof(self) -> usize {
        pool_sizeof_ctx(self)
    }
}

impl PoolSizeofArg for Option<&POOL_ctx> {
    fn pool_sizeof(self) -> usize {
        self.map_or(0, pool_sizeof_ctx)
    }
}

impl PoolSizeofArg for Option<&Box<POOL_ctx>> {
    fn pool_sizeof(self) -> usize {
        self.map_or(0, |ctx| pool_sizeof_ctx(ctx))
    }
}

/// Port of `POOL_sizeof`.
pub fn POOL_sizeof<C: PoolSizeofArg>(ctx: C) -> usize {
    ctx.pool_sizeof()
}

fn is_queue_full(state: &PoolState) -> bool {
    if state.queue_limit > 0 {
        state.queue.len() >= state.queue_limit
    } else {
        state.active_jobs >= state.thread_limit || !state.queue.is_empty()
    }
}

fn pool_add_internal(
    state: &mut PoolState,
    shared: &Shared,
    job: fn(*mut core::ffi::c_void),
    opaque: *mut core::ffi::c_void,
) {
    // Upstream drops the task on shutdown, which would leave its owner
    // waiting for a completion that never comes. Here `shutdown` is only
    // set by `PoolWorkers::drop`, once the last `POOL_ctx` handle is gone,
    // and `POOL_add` / `POOL_tryAdd` hold a handle: unreachable (audit
    // round 10). Shared pools are reference-counted handles, so another
    // context dropping its handle does not shut the pool down.
    debug_assert!(!state.shutdown, "task added to a pool that is shutting down");
    if state.shutdown {
        return;
    }
    state.queue.push_back(Task {
        job,
        opaque: opaque as usize,
    });
    shared.work_ready.notify_one();
}

/// Port of `POOL_add`.
pub fn POOL_add(ctx: &POOL_ctx, job: fn(*mut core::ffi::c_void), opaque: *mut core::ffi::c_void) {
    let mut state = ctx.shared.state.lock().expect("pool mutex");
    while is_queue_full(&state) && !state.shutdown {
        state = ctx.shared.queue_space.wait(state).expect("pool condvar");
    }
    pool_add_internal(&mut state, &ctx.shared, job, opaque);
}

/// Port of `POOL_tryAdd`.
pub fn POOL_tryAdd(
    ctx: &POOL_ctx,
    job: fn(*mut core::ffi::c_void),
    opaque: *mut core::ffi::c_void,
) -> i32 {
    let mut state = ctx.shared.state.lock().expect("pool mutex");
    if is_queue_full(&state) {
        return 0;
    }
    pool_add_internal(&mut state, &ctx.shared, job, opaque);
    1
}

/// Port of `POOL_resize`.
pub fn POOL_resize(ctx: &POOL_ctx, numThreads: usize) -> usize {
    if numThreads == 0 {
        return 1;
    }
    // Changes to a shared pool must hold the state lock through worker creation.
    let mut state = ctx.shared.state.lock().expect("pool mutex");
    // Upstream keeps the old limit when growing fails.
    let oldLimit = state.thread_limit;
    state.thread_limit = numThreads;
    ctx.shared.queue_space.notify_all();
    ctx.shared.work_ready.notify_all();
    if numThreads > state.live_workers {
        let mut handles = ctx.workers.handles.lock().expect("pool workers mutex");
        if handles.try_reserve_exact(numThreads - state.live_workers).is_err() {
            state.thread_limit = oldLimit;
            return 1;
        }
        while state.live_workers < numThreads {
            let shared = Arc::clone(&ctx.shared);
            let Ok(handle) = thread::Builder::new().spawn(move || pool_thread(shared)) else {
                state.thread_limit = oldLimit.min(state.live_workers);
                return 1;
            };
            handles.push(handle);
            state.live_workers += 1;
        }
    }
    0
}

/// Port of `POOL_joinJobs`.
pub fn POOL_joinJobs(ctx: &POOL_ctx) {
    let mut state = ctx.shared.state.lock().expect("pool mutex");
    while !state.queue.is_empty() || state.active_jobs != 0 {
        state = ctx.shared.idle.wait(state).expect("pool condvar");
    }
}

/// Port of `ZSTD_createThreadPool`.
pub fn ZSTD_createThreadPool(numThreads: usize) -> Option<Box<POOL_ctx>> {
    POOL_create(numThreads, 0)
}

/// Port of `ZSTD_freeThreadPool`.
pub fn ZSTD_freeThreadPool(pool: Option<Box<POOL_ctx>>) {
    POOL_free(pool)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn pool_add_tryadd_resize_and_joinjobs_execute_work() {
        let mut pool = POOL_create(2, 4).expect("pool");
        let seen = Arc::new(AtomicUsize::new(0));

        fn bump(ptr: *mut core::ffi::c_void) {
            let counter = unsafe { Arc::<AtomicUsize>::from_raw(ptr as *const AtomicUsize) };
            counter.fetch_add(1, Ordering::SeqCst);
        }

        for _ in 0..2 {
            let raw = Arc::into_raw(Arc::clone(&seen)) as *mut core::ffi::c_void;
            POOL_add(&mut pool, bump, raw);
        }
        let raw = Arc::into_raw(Arc::clone(&seen)) as *mut core::ffi::c_void;
        assert_eq!(POOL_tryAdd(&mut pool, bump, raw), 1);
        POOL_joinJobs(&mut pool);
        assert_eq!(seen.load(Ordering::SeqCst), 3);

        assert_eq!(POOL_resize(&mut pool, 4), 0);
        assert_eq!(POOL_resize(&mut pool, 0), 1);
        assert!(POOL_sizeof(&pool) > 0);
        assert_eq!(POOL_sizeof(None::<&POOL_ctx>), 0);
    }

    #[test]
    fn pool_sizeof_accounts_for_preallocated_queue_slots() {
        let small = POOL_create(1, 0).expect("pool");
        let larger = POOL_create(1, 8).expect("pool");

        assert!(POOL_sizeof(&larger) > POOL_sizeof(&small));
    }

    #[test]
    fn shared_pool_concurrent_resize_does_not_duplicate_workers() {
        let pool = POOL_create(1, 0).unwrap();
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let a = scope.spawn(|| {
                start.wait();
                POOL_resize(&pool, 3)
            });
            let b = scope.spawn(|| {
                start.wait();
                POOL_resize(&pool, 3)
            });
            assert_eq!(a.join().unwrap(), 0);
            assert_eq!(b.join().unwrap(), 0);
        });
        assert_eq!(pool.workers.handles.lock().unwrap().len(), 3);
    }

    #[test]
    fn pool_tryadd_reports_full_queue() {
        let mut pool = POOL_create(1, 1).expect("pool");

        fn wait_once(ptr: *mut core::ffi::c_void) {
            let pair = unsafe {
                Arc::<(AtomicUsize, AtomicUsize)>::from_raw(
                    ptr as *const (AtomicUsize, AtomicUsize),
                )
            };
            pair.1.store(1, Ordering::SeqCst);
            while pair.0.load(Ordering::SeqCst) == 0 {
                thread::sleep(Duration::from_millis(1));
            }
        }

        let pair = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
        let raw1 = Arc::into_raw(Arc::clone(&pair)) as *mut core::ffi::c_void;
        POOL_add(&mut pool, wait_once, raw1);
        while pair.1.load(Ordering::SeqCst) == 0 {
            thread::yield_now();
        }
        let raw2 = Arc::into_raw(Arc::clone(&pair)) as *mut core::ffi::c_void;
        assert_eq!(POOL_tryAdd(&mut pool, wait_once, raw2), 1);
        let raw3 = Arc::into_raw(Arc::clone(&pair)) as *mut core::ffi::c_void;
        assert_eq!(POOL_tryAdd(&mut pool, wait_once, raw3), 0);
        let _ = unsafe {
            Arc::<(AtomicUsize, AtomicUsize)>::from_raw(raw3 as *const (AtomicUsize, AtomicUsize))
        };
        pair.0.store(1, Ordering::SeqCst);
        POOL_joinJobs(&mut pool);
    }

    #[test]
    fn zero_queue_stays_full_while_excess_workers_finish_after_resize() {
        let mut state = PoolState {
            active_jobs: 2,
            thread_limit: 1,
            ..PoolState::default()
        };
        assert!(is_queue_full(&state));
        state.active_jobs = 1;
        assert!(is_queue_full(&state));
        state.active_jobs = 0;
        assert!(!is_queue_full(&state));
    }

    #[test]
    fn pool_zero_queue_size_reports_full_when_all_threads_busy() {
        let mut pool = POOL_create(1, 0).expect("pool");

        fn wait_once(ptr: *mut core::ffi::c_void) {
            let pair = unsafe {
                Arc::<(AtomicUsize, AtomicUsize)>::from_raw(
                    ptr as *const (AtomicUsize, AtomicUsize),
                )
            };
            pair.1.store(1, Ordering::SeqCst);
            while pair.0.load(Ordering::SeqCst) == 0 {
                thread::sleep(Duration::from_millis(1));
            }
        }

        let pair = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
        let raw1 = Arc::into_raw(Arc::clone(&pair)) as *mut core::ffi::c_void;
        POOL_add(&mut pool, wait_once, raw1);
        while pair.1.load(Ordering::SeqCst) == 0 {
            thread::yield_now();
        }
        let raw2 = Arc::into_raw(Arc::clone(&pair)) as *mut core::ffi::c_void;
        assert_eq!(POOL_tryAdd(&mut pool, wait_once, raw2), 0);
        let _ = unsafe {
            Arc::<(AtomicUsize, AtomicUsize)>::from_raw(raw2 as *const (AtomicUsize, AtomicUsize))
        };
        pair.0.store(1, Ordering::SeqCst);
        POOL_joinJobs(&mut pool);
    }

    #[test]
    fn pool_free_drains_queued_jobs_after_downsize() {
        let mut pool = POOL_create(3, 16).expect("pool");
        let seen = Arc::new(AtomicUsize::new(0));

        fn delayed_bump(ptr: *mut core::ffi::c_void) {
            thread::sleep(Duration::from_millis(2));
            let counter = unsafe { Arc::<AtomicUsize>::from_raw(ptr as *const AtomicUsize) };
            counter.fetch_add(1, Ordering::SeqCst);
        }

        for _ in 0..16 {
            let raw = Arc::into_raw(Arc::clone(&seen)) as *mut core::ffi::c_void;
            POOL_add(&mut pool, delayed_bump, raw);
        }
        assert_eq!(POOL_resize(&mut pool, 1), 0);
        POOL_free(Some(pool));
        assert_eq!(seen.load(Ordering::SeqCst), 16);
    }

    #[test]
    fn pool_and_thread_pool_creators_construct_headers_for_positive_counts() {
        assert!(POOL_create(4, 8).is_some());
        assert!(POOL_create(1, 0).is_some());
        assert!(POOL_create(0, 0).is_none());
        assert!(ZSTD_createThreadPool(4).is_some());
        assert!(ZSTD_createThreadPool(0).is_none());
        POOL_free(None);
        ZSTD_freeThreadPool(None);
    }
}
