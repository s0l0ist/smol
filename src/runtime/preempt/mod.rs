mod fair_group;
mod stats;

pub use fair_group::FairGroup;
pub use stats::PreemptStats;

use std::fmt;
use std::future::Future;
use std::io;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Duration;

use async_executor::Task;
use async_task::Runnable;
use preempt_sched::{Config, Pool, Submitter, Weight};

use super::builder::Callback;
use super::{context, Handle};

type Runner = fn(Runnable);

fn run_runnable(runnable: Runnable) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        runnable.run();
    }));
}

pub(crate) fn build(
    config: Config,
    after_start: Option<Callback>,
    before_stop: Option<Callback>,
) -> io::Result<(Handle, PreemptPool)> {
    let (submitter, prepared) = Pool::prepare::<Runnable>(config).map_err(io::Error::from)?;
    let handle = Handle::from_preempt(PreemptHandle { submitter });

    let start_handle = handle.clone();
    let pool = prepared
        .on_thread_start(move || {
            context::set_thread_handle(Some(start_handle.clone()));
            if let Some(callback) = &after_start {
                callback();
            }
        })
        .on_thread_stop(move || {
            struct ClearThreadHandle;
            impl Drop for ClearThreadHandle {
                fn drop(&mut self) {
                    context::set_thread_handle(None);
                }
            }
            let _clear = ClearThreadHandle;
            if let Some(callback) = &before_stop {
                callback();
            }
        })
        .start(run_runnable as Runner)
        .map_err(io::Error::from)?;

    Ok((handle, PreemptPool { pool: Some(pool) }))
}

pub(crate) struct PreemptHandle {
    submitter: Submitter<Runnable>,
}

impl PreemptHandle {
    pub(crate) fn workers(&self) -> usize {
        self.submitter.workers()
    }

    pub(crate) fn spawn<T: Send + 'static>(
        &self,
        future: impl Future<Output = T> + Send + 'static,
    ) -> Task<T> {
        let (wrapped, schedule) = self.submitter.prepare_future(future);
        let (runnable, task) = async_task::Builder::new()
            .propagate_panic(true)
            .spawn(move |()| wrapped, schedule);
        runnable.schedule();
        task
    }

    #[track_caller]
    pub(crate) fn create_fair_group(&self, weight: u32) -> FairGroup {
        let weight = Weight::try_from(weight).unwrap_or_else(|err| panic!("{err}"));
        FairGroup::new(self.submitter.group(weight))
    }

    pub(crate) fn stats(&self) -> Option<PreemptStats> {
        self.submitter.stats().map(PreemptStats::from_raw)
    }

    pub(crate) fn is_saturated(&self) -> bool {
        self.submitter.is_saturated()
    }
}

pub(crate) struct PreemptPool {
    pool: Option<Pool<Runnable, Runner>>,
}

impl PreemptPool {
    pub(crate) fn shutdown(&mut self, timeout: Option<Duration>) {
        let Some(mut pool) = self.pool.take() else {
            return;
        };

        if timeout == Some(Duration::ZERO) {
            pool.shutdown_background();
            return;
        }

        if !context::is_blocking_allowed() {
            pool.shutdown_background();
            if std::thread::panicking() {
                return;
            }
            panic!(
                "Cannot drop a runtime in a context where blocking is not allowed.                 This happens when a runtime is dropped from within an asynchronous context."
            );
        }

        match timeout {
            None => pool.shutdown(),
            Some(duration) => {
                let _ = pool.shutdown_timeout(duration);
            }
        }
    }
}

impl Drop for PreemptPool {
    fn drop(&mut self) {
        self.shutdown(None);
    }
}

impl fmt::Debug for PreemptPool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreemptPool")
            .field("running", &self.pool.is_some())
            .finish()
    }
}
