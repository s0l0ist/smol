use std::fmt;
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use async_executor::{Executor, Task};

#[cfg(all(any(unix, windows), feature = "preempt"))]
use super::preempt::{FairGroup, PreemptHandle, PreemptStats};
use super::{context, EnterGuard};

pub(crate) struct CoopHandle {
    executor: Arc<Executor<'static>>,
    closed: Arc<AtomicBool>,
}

impl CoopHandle {
    fn spawn<T: Send + 'static>(
        &self,
        future: impl Future<Output = T> + Send + 'static,
    ) -> Task<T> {
        if self.closed.load(Ordering::Acquire) {
            let closed_executor = Executor::new();
            let task = closed_executor.spawn(future);
            drop(closed_executor);
            return task;
        }
        self.executor.spawn(future)
    }
}

pub(crate) enum HandleInner {
    Coop(CoopHandle),
    #[cfg(all(any(unix, windows), feature = "preempt"))]
    Preempt(PreemptHandle),
}

/// Cloneable handle to a [`Runtime`](super::Runtime).
///
/// A `Handle` allows spawning tasks onto its runtime, entering the runtime
/// context, running futures to completion via [`Handle::block_on`], and
/// (when preemption is enabled) querying live preemption statistics or creating
/// weighted fair scheduling groups.
#[derive(Clone)]
pub struct Handle {
    inner: Arc<HandleInner>,
}

impl Handle {
    pub(crate) fn from_coop(executor: Arc<Executor<'static>>, closed: Arc<AtomicBool>) -> Self {
        Self {
            inner: Arc::new(HandleInner::Coop(CoopHandle { executor, closed })),
        }
    }

    #[cfg(all(any(unix, windows), feature = "preempt"))]
    pub(crate) fn from_preempt(preempt: PreemptHandle) -> Self {
        Self {
            inner: Arc::new(HandleInner::Preempt(preempt)),
        }
    }

    /// Returns a [`Handle`] to the runtime currently active on this thread.
    ///
    /// # Panics
    ///
    /// Panics if called outside a [`Runtime`](super::Runtime) context.
    #[track_caller]
    #[must_use]
    pub fn current() -> Self {
        Self::try_current().expect("there is no smol runtime active on the current thread")
    }

    /// Returns a [`Handle`] to the runtime currently active on this thread, or
    /// `None` if no runtime context is entered.
    #[must_use]
    pub fn try_current() -> Option<Self> {
        context::try_current()
    }

    /// Enters this runtime's context on the current thread.
    ///
    /// While the returned [`EnterGuard`] is held, [`Handle::current`] returns a
    /// handle to this runtime and [`crate::spawn`] spawns tasks onto it.
    #[must_use]
    pub fn enter(&self) -> EnterGuard {
        context::enter(self.clone())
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
        match self.inner.as_ref() {
            HandleInner::Coop(coop) => coop.spawn(future),
            #[cfg(all(any(unix, windows), feature = "preempt"))]
            HandleInner::Preempt(preempt) => preempt.spawn(future),
        }
    }

    /// Runs `future` to completion on the current thread while entering this
    /// runtime's context.
    pub fn block_on<T>(&self, future: impl Future<Output = T>) -> T {
        let _guard = self.enter();
        async_io::block_on(future)
    }

    /// Returns live preemption statistics when preemption is enabled on this
    /// runtime, or `None` for a cooperative runtime.
    ///
    /// Available when the `preempt` feature is enabled on Unix and Windows.
    #[cfg(all(any(unix, windows), feature = "preempt"))]
    #[must_use]
    pub fn preempt_stats(&self) -> Option<PreemptStats> {
        match self.inner.as_ref() {
            HandleInner::Coop(_) => None,
            HandleInner::Preempt(preempt) => preempt.stats(),
        }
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
        match self.inner.as_ref() {
            HandleInner::Coop(_) => None,
            HandleInner::Preempt(preempt) => Some(preempt.create_fair_group(weight)),
        }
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
        match self.inner.as_ref() {
            HandleInner::Coop(_) => false,
            HandleInner::Preempt(preempt) => preempt.is_saturated(),
        }
    }

    #[cfg(test)]
    pub(crate) fn inner_weak(&self) -> std::sync::Weak<HandleInner> {
        Arc::downgrade(&self.inner)
    }
}

impl fmt::Debug for Handle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = formatter.debug_struct("Handle");
        match self.inner.as_ref() {
            HandleInner::Coop(_) => {
                debug.field("mode", &"cooperative");
            }
            #[cfg(all(any(unix, windows), feature = "preempt"))]
            HandleInner::Preempt(preempt) => {
                debug
                    .field("mode", &"preemptive")
                    .field("workers", &preempt.workers());
            }
        }
        debug.finish_non_exhaustive()
    }
}
