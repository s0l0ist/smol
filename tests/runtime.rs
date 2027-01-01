use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use smol::runtime::{block_in_place, worker_index, Builder, Handle, Runtime};

#[test]
fn coop_builder_block_on_and_smol_spawn_work_together() {
    let starts = Arc::new(AtomicUsize::new(0));
    let stops = Arc::new(AtomicUsize::new(0));
    let starts_hook = Arc::clone(&starts);
    let stops_hook = Arc::clone(&stops);

    let rt = Builder::new()
        .worker_threads(2)
        .thread_name("smol-coop-test")
        .thread_stack_size(2 * 1024 * 1024)
        .on_thread_start(move || {
            assert!(Handle::try_current().is_some());
            starts_hook.fetch_add(1, Ordering::AcqRel);
        })
        .on_thread_stop(move || {
            stops_hook.fetch_add(1, Ordering::AcqRel);
        })
        .build()
        .expect("build cooperative runtime");

    let out = rt.block_on(async {
        let parent = smol::spawn(async {
            let worker_name = std::thread::current().name().unwrap_or("").to_owned();
            let nested = smol::spawn(async move {
                let child_name = std::thread::current().name().unwrap_or("").to_owned();
                (worker_name, child_name, 42_usize)
            });
            nested.await
        });
        parent.await
    });

    assert_eq!(out.0, "smol-coop-test");
    assert_eq!(out.1, "smol-coop-test");
    assert_eq!(out.2, 42);

    drop(rt);
    assert_eq!(starts.load(Ordering::Acquire), 2);
    assert_eq!(stops.load(Ordering::Acquire), 2);
}

#[test]
fn runtime_enter_and_nested_context_restore() {
    assert!(Handle::try_current().is_none());

    let first = Builder::new()
        .worker_threads(1)
        .thread_name("rt-first")
        .build()
        .expect("first runtime");
    let second = Builder::new()
        .worker_threads(1)
        .thread_name("rt-second")
        .build()
        .expect("second runtime");

    {
        let _outer = first.enter();
        let first_name = smol::block_on(smol::spawn(async {
            std::thread::current().name().unwrap_or("").to_owned()
        }));
        assert_eq!(first_name, "rt-first");

        {
            let _inner = second.enter();
            let second_name = smol::block_on(smol::spawn(async {
                std::thread::current().name().unwrap_or("").to_owned()
            }));
            assert_eq!(second_name, "rt-second");
        }

        let restored_name = smol::block_on(smol::spawn(async {
            std::thread::current().name().unwrap_or("").to_owned()
        }));
        assert_eq!(restored_name, "rt-first");
    }

    assert!(Handle::try_current().is_none());
}

#[test]
fn coop_shutdown_background_timeout_and_post_drop_spawn() {
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let rt = Builder::new()
        .worker_threads(1)
        .build()
        .expect("coop runtime");
    let handle = rt.handle().clone();
    rt.spawn(async move {
        while !stop_bg.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(5));
        }
    })
    .detach();
    std::thread::sleep(Duration::from_millis(15));

    let started = Instant::now();
    rt.shutdown_timeout(Duration::from_millis(30));
    assert!(started.elapsed() < Duration::from_millis(250));
    stop.store(true, Ordering::Release);

    let cancelled = handle.spawn(async { 1_usize }).fallible();
    assert_eq!(smol::block_on(cancelled), None);

    let rt_bg = Runtime::new().expect("default runtime");
    rt_bg.shutdown_background();
}

#[test]
fn coop_task_panic_does_not_kill_worker_and_block_in_place_runs() {
    let rt = Builder::new()
        .worker_threads(1)
        .build()
        .expect("single-worker runtime");

    let panicking = rt.spawn(async {
        panic!("expected task panic");
    });
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        rt.block_on(panicking);
    }))
    .is_err());

    let after = rt.block_on(async {
        smol::spawn(async { block_in_place(|| Handle::current().block_on(async { 99_usize })) })
            .await
    });
    assert_eq!(after, 99);
}

#[test]
fn coop_worker_index_tracks_workers_and_clears_in_block_in_place() {
    let workers = 3;
    let rt = Builder::new()
        .worker_threads(workers)
        .build()
        .expect("coop runtime");

    rt.block_on(async {
        assert_eq!(worker_index(), None);
        let task = smol::spawn(async move {
            let before = worker_index();
            assert!(before.is_some_and(|idx| idx < workers));
            let (in_bip, in_nested) = block_in_place(|| {
                let direct = worker_index();
                let nested = Handle::current().block_on(async { worker_index() });
                (direct, nested)
            });
            assert_eq!(in_bip, None);
            assert_eq!(in_nested, None);
            assert_eq!(worker_index(), before);
        });
        task.await;
    });
}

#[test]
fn coop_drop_and_shutdown_timeout_in_async_context_panic() {
    let outer = Builder::new()
        .worker_threads(2)
        .build()
        .expect("outer runtime");

    let drop_task = outer.spawn(async {
        let inner = Builder::new()
            .worker_threads(1)
            .build()
            .expect("inner runtime");
        drop(inner);
    });
    let drop_err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        outer.block_on(drop_task);
    }))
    .expect_err("dropping Runtime inside async task must panic");
    let drop_msg = drop_err
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| drop_err.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("");
    assert!(
        drop_msg.contains("Cannot drop a runtime in a context where blocking is not allowed"),
        "unexpected drop panic message: {drop_msg:?}"
    );

    let timeout_task = outer.spawn(async {
        let inner = Builder::new()
            .worker_threads(1)
            .build()
            .expect("inner runtime");
        inner.shutdown_timeout(Duration::from_millis(25));
    });
    let timeout_err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        outer.block_on(timeout_task);
    }))
    .expect_err("shutdown_timeout(nonzero) inside async task must panic");
    let timeout_msg = timeout_err
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| timeout_err.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("");
    assert!(
        timeout_msg.contains("Cannot drop a runtime in a context where blocking is not allowed"),
        "unexpected shutdown_timeout panic message: {timeout_msg:?}"
    );

    let unwind_task = outer.spawn(async {
        let _inner = Builder::new()
            .worker_threads(1)
            .build()
            .expect("inner runtime");
        panic!("intentional coop unwind");
    });
    let unwind_err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        outer.block_on(unwind_task);
    }))
    .expect_err("intentional unwind must propagate without double panic");
    let unwind_msg = unwind_err
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| unwind_err.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("");
    assert_eq!(unwind_msg, "intentional coop unwind");

    outer.block_on(async {
        smol::spawn(async {
            let inner_bg = Builder::new()
                .worker_threads(1)
                .build()
                .expect("inner bg runtime");
            inner_bg.shutdown_background();

            block_in_place(|| {
                let inner_bip = Builder::new()
                    .worker_threads(1)
                    .build()
                    .expect("inner bip runtime");
                drop(inner_bip);
            });
        })
        .await;
    });
}
