use std::fmt;
use std::io;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
#[cfg(all(any(unix, windows), feature = "preempt"))]
use std::time::Duration;

use async_executor::Executor;

#[cfg(all(any(unix, windows), feature = "preempt"))]
use super::preempt;
use super::{context, CoopShutdown, Handle, Runtime, RuntimeShutdown};

pub(crate) type ThreadNameFn = Arc<dyn Fn() -> String + Send + Sync>;
pub(crate) type Callback = Arc<dyn Fn() + Send + Sync>;

fn default_thread_name() -> ThreadNameFn {
    let next_id = AtomicUsize::new(1);
    Arc::new(move || {
        let id = next_id.fetch_add(1, Ordering::Relaxed);
        format!("smol-worker-{id}")
    })
}

/// Builds a [`Runtime`] with custom thread-pool and scheduling configuration.
///
/// By default, [`Builder::new`] builds a cooperative multi-threaded runtime
/// backed by [`Executor`]. When the `preempt` feature is enabled on Unix or
/// Windows, calling `Builder::enable_preempt` switches the runtime to an
/// experimental preemptive multi-threaded scheduler with weighted fair groups.
///
/// # Examples
///
/// ```
/// use smol::runtime::Builder;
///
/// let rt = Builder::new()
///     .worker_threads(2)
///     .thread_name("my-worker")
///     .build()
///     .unwrap();
///
/// let sum = rt.block_on(async {
///     let task = smol::spawn(async { 20 + 22 });
///     task.await
/// });
/// assert_eq!(sum, 42);
/// ```
pub struct Builder {
    worker_threads: Option<usize>,
    thread_name: ThreadNameFn,
    thread_stack_size: Option<usize>,
    after_start: Option<Callback>,
    before_stop: Option<Callback>,

    #[cfg(all(any(unix, windows), feature = "preempt"))]
    preempt_slice: Option<Duration>,
    #[cfg(all(any(unix, windows), feature = "preempt"))]
    preempt_max_threads: Option<usize>,
    #[cfg(all(any(unix, windows), feature = "preempt"))]
    preempt_cpu_billing: bool,
    #[cfg(all(any(unix, windows), feature = "preempt"))]
    preempt_pin_to_cores: bool,
}

impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}

impl Builder {
    /// Creates a new [`Builder`] with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self {
            worker_threads: None,
            thread_name: default_thread_name(),
            thread_stack_size: None,
            after_start: None,
            before_stop: None,
            #[cfg(all(any(unix, windows), feature = "preempt"))]
            preempt_slice: None,
            #[cfg(all(any(unix, windows), feature = "preempt"))]
            preempt_max_threads: None,
            #[cfg(all(any(unix, windows), feature = "preempt"))]
            preempt_cpu_billing: false,
            #[cfg(all(any(unix, windows), feature = "preempt"))]
            preempt_pin_to_cores: false,
        }
    }

    /// Sets the number of logical worker threads the runtime will use.
    ///
    /// When unset, `SMOL_THREADS` is read if set to a positive integer, falling
    /// back to [`std::thread::available_parallelism`] (or `1`).
    ///
    /// # Panics
    ///
    /// Panics if `val` is `0`.
    #[track_caller]
    pub fn worker_threads(&mut self, val: usize) -> &mut Self {
        assert!(val > 0, "worker_threads must be greater than zero");
        self.worker_threads = Some(val);
        self
    }

    /// Sets the OS thread name for all worker threads spawned by the runtime.
    pub fn thread_name(&mut self, val: impl Into<String>) -> &mut Self {
        let name = val.into();
        self.thread_name = Arc::new(move || name.clone());
        self
    }

    /// Sets a closure producing the OS thread name for each spawned worker
    /// thread.
    pub fn thread_name_fn<F>(&mut self, func: F) -> &mut Self
    where
        F: Fn() -> String + Send + Sync + 'static,
    {
        self.thread_name = Arc::new(func);
        self
    }

    /// Sets the stack size (in bytes) for worker threads spawned by the
    /// runtime.
    pub fn thread_stack_size(&mut self, val: usize) -> &mut Self {
        self.thread_stack_size = Some(val);
        self
    }

    /// Registers a callback invoked once on each worker thread after it starts.
    pub fn on_thread_start<F>(&mut self, func: F) -> &mut Self
    where
        F: Fn() + Send + Sync + 'static,
    {
        self.after_start = Some(Arc::new(func));
        self
    }

    /// Registers a callback invoked once on each worker thread before it exits.
    pub fn on_thread_stop<F>(&mut self, func: F) -> &mut Self
    where
        F: Fn() + Send + Sync + 'static,
    {
        self.before_stop = Some(Arc::new(func));
        self
    }

    /// Enables experimental preemptive scheduling with target preemption
    /// quantum `slice`.
    ///
    /// When a task polls continuously without yielding for roughly `slice`, the
    /// runtime interrupts the worker so other queued tasks, timers, and I/O
    /// events can make progress. Other preemption options
    /// ([`preempt_max_threads`](Self::preempt_max_threads),
    /// [`preempt_cpu_billing`](Self::preempt_cpu_billing), and
    /// [`preempt_pin_to_cores`](Self::preempt_pin_to_cores)) may be
    /// called either before or after this method.
    ///
    /// On Unix platforms, preemption uses an internal OS signal handler. On
    /// Windows, it uses OS thread suspension. Avoid holding standard OS locks
    /// such as [`std::sync::Mutex`] across long unyielding polls because a
    /// preempted task keeps any OS locks it holds until resumed.
    ///
    /// [`Builder::on_thread_start`] and [`Builder::on_thread_stop`] run once
    /// per worker OS thread created by the preemption pool (up to
    /// [`preempt_max_threads`](Self::preempt_max_threads)), not only
    /// `worker_threads` times.
    ///
    /// Tasks are automatically classified across decaying multi-class service
    /// tiers so sustained CPU-bound tasks are demoted below interactive tasks,
    /// and child tasks spawned inside a heavy task inherit parent demotion
    /// unless explicitly spawned into a [`FairGroup`](super::FairGroup).
    ///
    /// Available when the `preempt` feature is enabled on Unix and Windows.
    ///
    /// # Panics
    ///
    /// Panics if `slice` is [`Duration::ZERO`].
    #[cfg(all(any(unix, windows), feature = "preempt"))]
    #[track_caller]
    pub fn enable_preempt(&mut self, slice: Duration) -> &mut Self {
        assert!(!slice.is_zero(), "preemption slice must be non-zero");
        self.preempt_slice = Some(slice);
        self
    }

    /// Sets the maximum total worker OS thread cap when preemption is enabled.
    ///
    /// Preempted tasks remain suspended on their OS thread until resumed, so
    /// the runtime maintains a bounded pool of worker OS threads to keep
    /// logical workers running while tasks are suspended.
    ///
    /// This method may be called either before or after
    /// [`enable_preempt`](Self::enable_preempt). It has no effect unless
    /// preemption is enabled. If `max_threads` is less than the configured
    /// [`worker_threads`](Self::worker_threads), [`build`](Self::build) returns
    /// an [`io::ErrorKind::InvalidInput`] error.
    ///
    /// Available when the `preempt` feature is enabled on Unix and Windows.
    ///
    /// # Panics
    ///
    /// Panics if `max_threads` is `0`.
    #[cfg(all(any(unix, windows), feature = "preempt"))]
    #[track_caller]
    pub fn preempt_max_threads(&mut self, max_threads: usize) -> &mut Self {
        assert!(
            max_threads > 0,
            "preempt_max_threads must be greater than zero"
        );
        self.preempt_max_threads = Some(max_threads);
        self
    }

    /// Enables per-slice thread-CPU billing for fair group resource accounting.
    ///
    /// When enabled, [`FairGroup`](super::FairGroup) usage and virtual runtime
    /// are billed using thread CPU time instead of wall-clock time.
    ///
    /// This method may be called either before or after
    /// [`enable_preempt`](Self::enable_preempt). It has no effect unless
    /// preemption is enabled.
    ///
    /// Available when the `preempt` feature is enabled on Unix and Windows.
    #[cfg(all(any(unix, windows), feature = "preempt"))]
    pub fn preempt_cpu_billing(&mut self, enabled: bool) -> &mut Self {
        self.preempt_cpu_billing = enabled;
        self
    }

    /// Enables per-worker CPU core affinity on supported platforms (Linux).
    ///
    /// This method may be called either before or after
    /// [`enable_preempt`](Self::enable_preempt). It has no effect unless
    /// preemption is enabled.
    ///
    /// Available when the `preempt` feature is enabled on Unix and Windows.
    #[cfg(all(any(unix, windows), feature = "preempt"))]
    pub fn preempt_pin_to_cores(&mut self, enabled: bool) -> &mut Self {
        self.preempt_pin_to_cores = enabled;
        self
    }

    /// Creates and starts the configured [`Runtime`].
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if configuration validation fails or OS worker
    /// thread creation fails.
    pub fn build(&mut self) -> io::Result<Runtime> {
        let worker_threads = self.resolve_worker_threads();

        #[cfg(all(any(unix, windows), feature = "preempt"))]
        if let Some(slice) = self.preempt_slice {
            let thread_name = Arc::clone(&self.thread_name);
            let mut config = preempt_sched::Config::new(worker_threads)
                .slice(slice)
                .cpu_billing(self.preempt_cpu_billing)
                .pin_to_cores(self.preempt_pin_to_cores)
                .thread_name_fn(move || thread_name());
            if let Some(max_threads) = self.preempt_max_threads {
                config = config.max_threads(max_threads);
            }
            if let Some(stack_size) = self.thread_stack_size {
                config = config.stack_size(stack_size);
            }
            let (handle, pool) =
                preempt::build(config, self.after_start.clone(), self.before_stop.clone())?;
            return Ok(Runtime::from_parts(handle, RuntimeShutdown::Preempt(pool)));
        }

        self.build_coop_runtime(worker_threads)
    }

    fn resolve_worker_threads(&self) -> usize {
        if let Some(workers) = self.worker_threads {
            return workers;
        }
        if let Some(workers) = std::env::var("SMOL_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&count| count > 0)
        {
            return workers;
        }
        thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    }

    fn build_coop_runtime(&self, worker_threads: usize) -> io::Result<Runtime> {
        let executor = Arc::new(Executor::new());
        let closed = Arc::new(AtomicBool::new(false));
        let handle = Handle::from_coop(Arc::clone(&executor), Arc::clone(&closed));
        let (shutdown_tx, shutdown_rx) = async_channel::bounded::<()>(1);
        let active_workers = Arc::new((Mutex::new(0_usize), Condvar::new()));
        let mut threads = Vec::with_capacity(worker_threads);

        for worker_idx in 0..worker_threads {
            let mut thread_builder = thread::Builder::new().name((self.thread_name)());
            if let Some(stack_size) = self.thread_stack_size {
                thread_builder = thread_builder.stack_size(stack_size);
            }

            let worker_executor = Arc::clone(&executor);
            let worker_closed = Arc::clone(&closed);
            let worker_handle = handle.clone();
            let worker_rx = shutdown_rx.clone();
            let worker_active = Arc::clone(&active_workers);
            let after_start = self.after_start.clone();
            let before_stop = self.before_stop.clone();

            {
                let mut count = worker_active
                    .0
                    .lock()
                    .unwrap_or_else(|err| err.into_inner());
                *count += 1;
            }

            let spawned = thread_builder.spawn(move || {
                struct WorkerExitGuard {
                    active: Arc<(Mutex<usize>, Condvar)>,
                }
                impl Drop for WorkerExitGuard {
                    fn drop(&mut self) {
                        context::set_coop_worker_index(None);
                        context::set_thread_handle(None);
                        let mut count = self.active.0.lock().unwrap_or_else(|err| err.into_inner());
                        *count = count.saturating_sub(1);
                        if *count == 0 {
                            self.active.1.notify_all();
                        }
                    }
                }

                let _exit_guard = WorkerExitGuard {
                    active: worker_active,
                };
                context::set_thread_handle(Some(worker_handle));
                context::set_coop_worker_index(Some(worker_idx));

                if let Some(callback) = &after_start {
                    callback();
                }

                while !worker_closed.load(Ordering::Acquire) {
                    let rx = worker_rx.clone();
                    let _ = catch_unwind(AssertUnwindSafe(|| {
                        async_io::block_on(worker_executor.run(async {
                            let _ = rx.recv().await;
                        }));
                    }));
                }

                if let Some(callback) = &before_stop {
                    callback();
                }
            });

            match spawned {
                Ok(join_handle) => threads.push(join_handle),
                Err(err) => {
                    {
                        let mut count = active_workers
                            .0
                            .lock()
                            .unwrap_or_else(|lock_err| lock_err.into_inner());
                        *count = count.saturating_sub(1);
                        if *count == 0 {
                            active_workers.1.notify_all();
                        }
                    }
                    closed.store(true, Ordering::Release);
                    shutdown_rx.close();
                    drop(shutdown_tx);
                    for join_handle in threads {
                        let _ = join_handle.join();
                    }
                    return Err(err);
                }
            }
        }

        let shutdown = CoopShutdown::new(closed, shutdown_tx, shutdown_rx, active_workers, threads);
        Ok(Runtime::from_parts(handle, RuntimeShutdown::Coop(shutdown)))
    }
}

impl fmt::Debug for Builder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = formatter.debug_struct("Builder");
        debug
            .field("worker_threads", &self.worker_threads)
            .field("thread_name", &"<dyn Fn() -> String + Send + Sync>")
            .field("thread_stack_size", &self.thread_stack_size)
            .field("after_start", &self.after_start.as_ref().map(|_| "..."))
            .field("before_stop", &self.before_stop.as_ref().map(|_| "..."));

        #[cfg(all(any(unix, windows), feature = "preempt"))]
        debug
            .field("preempt_slice", &self.preempt_slice)
            .field("preempt_max_threads", &self.preempt_max_threads)
            .field("preempt_cpu_billing", &self.preempt_cpu_billing)
            .field("preempt_pin_to_cores", &self.preempt_pin_to_cores);

        debug.finish()
    }
}
