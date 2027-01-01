use std::future::Future;
use std::panic::catch_unwind;
use std::sync::OnceLock;
use std::thread;

use async_executor::{Executor, Task};
use async_io::block_on;
use futures_lite::future;

/// Spawns a task onto the global executor (single-threaded by default).
///
/// When called from within an active [`runtime::Runtime`](crate::runtime::Runtime)
/// context (inside [`Runtime::block_on`](crate::runtime::Runtime::block_on),
/// [`Runtime::enter`](crate::runtime::Runtime::enter), or a task running on a
/// `Runtime` worker), this spawns onto that active runtime instead (inheriting any
/// active fair group when preemption is enabled).
///
/// Outside an active runtime, tasks are spawned onto a lazily initialized global
/// executor. By default, the global executor is run by a single background thread,
/// configurable via the `SMOL_THREADS` environment variable. For larger programs,
/// prefer creating an explicit [`runtime::Runtime`](crate::runtime::Runtime) or
/// [`Executor`].
///
/// Since the global executor is kept around forever, `drop` is not called for
/// global tasks when the program exits.
///
/// # Examples
///
/// ```
/// let task = smol::spawn(async {
///     1 + 2
/// });
///
/// smol::block_on(async {
///     assert_eq!(task.await, 3);
/// });
/// ```
pub fn spawn<T: Send + 'static>(future: impl Future<Output = T> + Send + 'static) -> Task<T> {
    if let Some(handle) = crate::runtime::Handle::try_current() {
        return handle.spawn(future);
    }

    static GLOBAL: OnceLock<Executor<'_>> = OnceLock::new();

    fn global() -> &'static Executor<'static> {
        GLOBAL.get_or_init(|| {
            let num_threads = {
                // Parse SMOL_THREADS or default to 1.
                std::env::var("SMOL_THREADS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| n > 0)
                    .unwrap_or(1)
            };

            for n in 1..=num_threads {
                thread::Builder::new()
                    .name(format!("smol-{}", n))
                    .spawn(|| loop {
                        catch_unwind(|| block_on(global().run(future::pending::<()>()))).ok();
                    })
                    .expect("cannot spawn executor thread");
            }

            // Prevent spawning another thread by running the process driver on this thread.
            let ex = Executor::new();
            #[cfg(not(target_os = "espidf"))]
            ex.spawn(async_process::driver()).detach();
            ex
        })
    }

    global().spawn(future)
}
