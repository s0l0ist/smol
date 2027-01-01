use std::fmt;
use std::future::Future;
use std::time::Duration;

use async_executor::Task;
use async_task::Runnable;
use preempt_sched::Group;

/// Weighted fair scheduling group attached to a preemptive
/// [`Runtime`](crate::runtime::Runtime).
///
/// Tasks spawned via [`FairGroup::spawn`], along with child tasks they spawn
/// using [`crate::spawn`], [`Runtime::spawn`](crate::runtime::Runtime::spawn),
/// or [`Handle::spawn`](crate::runtime::Handle::spawn), share this group's
/// relative CPU weight under contention.
///
/// Available when the `preempt` feature is enabled on Unix and Windows.
#[derive(Clone)]
pub struct FairGroup {
    group: Group<Runnable>,
}

impl FairGroup {
    pub(super) fn new(group: Group<Runnable>) -> Self {
        Self { group }
    }

    /// Spawns `future` into this weighted fair scheduling group.
    ///
    /// Child tasks subsequently spawned via [`crate::spawn`] or the owning
    /// runtime's `spawn` methods while `future` is executing inherit this
    /// group unless explicitly spawned into another [`FairGroup`].
    pub fn spawn<T: Send + 'static>(
        &self,
        future: impl Future<Output = T> + Send + 'static,
    ) -> Task<T> {
        let (wrapped, schedule) = self.group.prepare_future(future);
        let (runnable, task) = async_task::Builder::new()
            .propagate_panic(true)
            .spawn(move |()| wrapped, schedule);
        runnable.schedule();
        task
    }

    /// Returns this group's relative scheduling weight (`1..=10_000`).
    #[must_use]
    pub fn weight(&self) -> u32 {
        self.group.weight().get()
    }

    /// Returns total unweighted resource usage billed to this group.
    #[must_use]
    pub fn usage(&self) -> Duration {
        self.group.usage()
    }

    /// Returns weighted virtual runtime accrued by this group.
    #[must_use]
    pub fn vruntime(&self) -> u64 {
        self.group.vruntime()
    }
}

impl fmt::Debug for FairGroup {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FairGroup")
            .field("weight", &self.weight())
            .field("usage", &self.usage())
            .finish_non_exhaustive()
    }
}
