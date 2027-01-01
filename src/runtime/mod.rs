//! Configurable multi-threaded runtime for `smol`.
//!
//! Use [`Builder`] to construct an owned [`Runtime`] with explicit worker
//! sizing, thread hooks, clean shutdown, and optional preemptive scheduling
//! behind the `preempt` Cargo feature.

mod builder;
mod context;
mod handle;
#[cfg(all(any(unix, windows), feature = "preempt"))]
mod preempt;

pub use builder::Builder;
pub use context::EnterGuard;
pub use handle::Handle;
#[cfg(all(any(unix, windows), feature = "preempt"))]
pub use preempt::{FairGroup, PreemptStats};

use std::fmt;
use std::future::Future;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use async_channel::{Receiver, Sender};
use async_executor::Task;

#[cfg(all(any(unix, windows), feature = "preempt"))]
use self::preempt::PreemptPool;

pub(crate) struct CoopShutdown {
    closed: Arc<AtomicBool>,
    shutdown_tx: Option<Sender<()>>,
    shutdown_rx: Receiver<()>,
    active_workers: Arc<(Mutex<usize>, Condvar)>,
    threads: Vec<JoinHandle<()>>,
}

impl CoopShutdown {
    pub(crate) fn new(
        closed: Arc<AtomicBool>,
        shutdown_tx: Sender<()>,
        shutdown_rx: Receiver<()>,
        active_workers: Arc<(Mutex<usize>, Condvar)>,
        threads: Vec<JoinHandle<()>>,
    ) -> Self {
        Self {
            closed,
            shutdown_tx: Some(shutdown_tx),
            shutdown_rx,
            active_workers,
            threads,
        }
    }

    fn shutdown(&mut self, timeout: Option<Duration>) {
        if self.threads.is_empty() && self.shutdown_tx.is_none() {
            return;
        }

        self.closed.store(true, Ordering::Release);
        self.shutdown_rx.close();
        let _ = self.shutdown_tx.take();
        let threads = std::mem::take(&mut self.threads);

        if timeout == Some(Duration::ZERO) {
            return;
        }

        if !context::is_blocking_allowed() {
            drop(threads);
            if std::thread::panicking() {
                return;
            }
            panic!(
                "Cannot drop a runtime in a context where blocking is not allowed. \
                This happens when a runtime is dropped from within an asynchronous context."
            );
        }

        match timeout {
            None => {
                for join_handle in threads {
                    let _ = join_handle.join();
                }
            }
            Some(duration) => {
                let deadline = Instant::now() + duration;
                let (lock, condvar) = &*self.active_workers;
                let mut active = lock.lock().unwrap_or_else(|err| err.into_inner());
                while *active > 0 {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return;
                    }
                    let (guard, wait_result) = condvar
                        .wait_timeout(active, remaining)
                        .unwrap_or_else(|err| err.into_inner());
                    active = guard;
                    if wait_result.timed_out() {
                        break;
                    }
                }
                let all_stopped = *active == 0;
                drop(active);
                if all_stopped {
                    for join_handle in threads {
                        let _ = join_handle.join();
                    }
                }
            }
        }
    }
}

impl Drop for CoopShutdown {
    fn drop(&mut self) {
        self.shutdown(None);
    }
}

impl fmt::Debug for CoopShutdown {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CoopShutdown")
            .field("threads", &self.threads.len())
            .finish()
    }
}

pub(crate) enum RuntimeShutdown {
    Coop(CoopShutdown),
    #[cfg(all(any(unix, windows), feature = "preempt"))]
    Preempt(PreemptPool),
}

impl RuntimeShutdown {
    fn shutdown(&mut self, timeout: Option<Duration>) {
        match self {
            Self::Coop(coop) => coop.shutdown(timeout),
            #[cfg(all(any(unix, windows), feature = "preempt"))]
            Self::Preempt(pool) => pool.shutdown(timeout),
        }
    }
}

impl fmt::Debug for RuntimeShutdown {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Coop(coop) => fmt::Debug::fmt(coop, formatter),
            #[cfg(all(any(unix, windows), feature = "preempt"))]
            Self::Preempt(pool) => fmt::Debug::fmt(pool, formatter),
        }
    }
}

/// Owned multi-threaded `smol` runtime.
///
/// Created via [`Runtime::new`] or [`Builder::build`]. Dropping a `Runtime`
/// shuts down its worker pool and waits for all worker threads to exit. Use
/// [`Runtime::shutdown_timeout`] or [`Runtime::shutdown_background`] when
/// bounded or non-blocking teardown is required.
#[derive(Debug)]
pub struct Runtime {
    handle: Handle,
    shutdown: RuntimeShutdown,
}

impl Runtime {
    pub(crate) fn from_parts(handle: Handle, shutdown: RuntimeShutdown) -> Self {
        Self { handle, shutdown }
    }

    /// Creates a new cooperative multi-threaded [`Runtime`] with default
    /// settings.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if OS worker thread creation fails.
    pub fn new() -> io::Result<Self> {
        Builder::new().build()
    }

    /// Returns a reference to this runtime's [`Handle`].
    #[must_use]
    pub fn handle(&self) -> &Handle {
        &self.handle
    }

    /// Enters this runtime's context on the current thread.
    ///
    /// While the returned [`EnterGuard`] is held, [`Handle::current`] returns a
    /// handle to this runtime and [`crate::spawn`] spawns tasks onto it.
    #[must_use]
    pub fn enter(&self) -> EnterGuard {
        self.handle.enter()
    }

    /// Spawns a future onto this runtime.
    ///
    /// When preemption is enabled and this method is called from within a
    /// `FairGroup` belonging to this runtime, the spawned task inherits that
    /// fair group.
    pub fn spawn<T: Send + 'static>(
        &self,
        future: impl Future<Output = T> + Send + 'static,
    ) -> Task<T> {
        self.handle.spawn(future)
    }

    /// Runs `future` to completion on the current thread while entering this
    /// runtime's context so [`crate::spawn`] and [`Handle::current`] target
    /// this runtime.
    pub fn block_on<T>(&self, future: impl Future<Output = T>) -> T {
        self.handle.block_on(future)
    }

    /// Shuts down the runtime, waiting at most `duration` for worker threads to
    /// finish before detaching any remaining active threads.
    pub fn shutdown_timeout(mut self, duration: Duration) {
        self.shutdown.shutdown(Some(duration));
    }

    /// Shuts down the runtime without blocking for worker threads to exit.
    pub fn shutdown_background(self) {
        self.shutdown_timeout(Duration::ZERO);
    }

    /// Returns live preemption statistics when preemption is enabled on this
    /// runtime, or `None` for a cooperative runtime.
    ///
    /// Available when the `preempt` feature is enabled on Unix and Windows.
    #[cfg(all(any(unix, windows), feature = "preempt"))]
    #[must_use]
    pub fn preempt_stats(&self) -> Option<PreemptStats> {
        self.handle.preempt_stats()
    }

    /// Creates a weighted fair scheduling group (`weight` in `1..=10_000`) when
    /// preemption is enabled on this runtime, or returns `None` for a
    /// cooperative runtime.
    ///
    /// Available when the `preempt` feature is enabled on Unix and Windows.
    ///
    /// # Panics
    ///
    /// Panics if preemption is enabled and `weight` is `0` or greater than
    /// `10_000`.
    #[cfg(all(any(unix, windows), feature = "preempt"))]
    #[track_caller]
    #[must_use]
    pub fn create_fair_group(&self, weight: u32) -> Option<FairGroup> {
        self.handle.create_fair_group(weight)
    }

    /// Returns `true` when preemption is enabled, all configured worker OS
    /// threads are live, and no free standby thread remains above the switch
    /// reserve.
    ///
    /// Returns `false` for a cooperative runtime.
    ///
    /// Available when the `preempt` feature is enabled on Unix and Windows.
    #[cfg(all(any(unix, windows), feature = "preempt"))]
    #[must_use]
    pub fn is_preempt_saturated(&self) -> bool {
        self.handle.is_preempt_saturated()
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        self.shutdown.shutdown(None);
    }
}

/// Runs blocking closure `func` on the current thread while handing off the
/// active preemptive worker slot to a standby thread when called from inside a
/// preemptive [`Runtime`] worker.
///
/// While `func` executes, [`worker_index`] returns `None` and blocking
/// operations (including dropping a nested [`Runtime`]) are permitted.
///
/// Outside a preemptive worker (or when the `preempt` feature is disabled),
/// this invokes `func` directly.
pub fn block_in_place<F, R>(func: F) -> R
where
    F: FnOnce() -> R,
{
    if context::in_block_in_place() {
        return func();
    }

    let _guard = context::BlockInPlaceGuard::enter();

    #[cfg(all(any(unix, windows), feature = "preempt"))]
    {
        if ::preempt::current_worker_index().is_some() {
            return ::preempt::block_in_place(func);
        }
    }
    func()
}

/// Returns the `0`-based logical worker index when called from a [`Runtime`]
/// worker thread, or `None` outside a worker thread (including inside
/// [`Runtime::block_on`] or [`block_in_place`]).
#[must_use]
pub fn worker_index() -> Option<usize> {
    context::worker_index()
}

#[cfg(test)]
mod tests {
    use super::Builder;

    #[test]
    fn runtime_drop_releases_handle_without_cycle() {
        let rt = Builder::new().worker_threads(2).build().expect("coop rt");
        let weak = rt.handle().inner_weak();
        let value = rt.block_on(async { crate::spawn(async { 11_usize }).await });
        assert_eq!(value, 11);
        drop(rt);
        assert!(
            weak.upgrade().is_none(),
            "cooperative Runtime leaked HandleInner after Drop"
        );
    }

    #[cfg(all(any(unix, windows), feature = "preempt"))]
    #[test]
    fn preempt_runtime_drop_releases_handle_without_cycle() {
        use std::time::Duration;

        let rt = Builder::new()
            .worker_threads(2)
            .enable_preempt(Duration::from_millis(2))
            .preempt_max_threads(8)
            .build()
            .expect("preempt rt");
        let weak = rt.handle().inner_weak();
        let value = rt.block_on(async { crate::spawn(async { 22_usize }).await });
        assert_eq!(value, 22);
        drop(rt);
        assert!(
            weak.upgrade().is_none(),
            "preemptive Runtime leaked HandleInner after Drop"
        );
    }
}
