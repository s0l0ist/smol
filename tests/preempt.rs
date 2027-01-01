#![cfg(all(any(unix, windows), feature = "preempt"))]

use std::collections::HashSet;
use std::hint::black_box;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use smol::runtime::{block_in_place, worker_index, Builder, Handle, Runtime};
use smol::stream::StreamExt;

fn build_preempt_rt(workers: usize, slice: Duration, max_threads: usize) -> Runtime {
    Builder::new()
        .worker_threads(workers)
        .enable_preempt(slice)
        .preempt_max_threads(max_threads)
        .build()
        .expect("build preemptive runtime")
}

fn spin_cpu(duration: Duration) -> u64 {
    let start = Instant::now();
    let mut acc = 0_u64;
    while start.elapsed() < duration {
        acc = acc.wrapping_add(black_box(1));
    }
    acc
}

#[inline(never)]
fn spin_work(iters: u64) -> u64 {
    let mut state = black_box(0x9e37_79b9_7f4a_7c15_u64);
    for _ in 0..iters {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
    }
    black_box(state)
}

fn calibrate_chunk_iters(target_ms: f64) -> u64 {
    let _ = spin_work(200_000);
    let probe = 5_000_000_u64;
    let start = Instant::now();
    let _ = spin_work(probe);
    let elapsed_ms = (start.elapsed().as_secs_f64() * 1e3).max(0.01);
    ((probe as f64 / elapsed_ms) * target_ms).max(1_000.0) as u64
}

#[test]
fn preempt_builder_options_are_order_independent_and_debug_formatted() {
    let mut builder = Builder::new();
    builder
        .worker_threads(2)
        .preempt_max_threads(12)
        .preempt_cpu_billing(true)
        .preempt_pin_to_cores(false)
        .enable_preempt(Duration::from_millis(3));

    let builder_dbg = format!("{builder:?}");
    assert!(
        builder_dbg.contains("preempt_slice"),
        "Builder Debug missing preempt_slice: {builder_dbg}"
    );
    assert!(
        builder_dbg.contains("preempt_cpu_billing: true"),
        "Builder Debug missing cpu billing: {builder_dbg}"
    );
    assert!(
        builder_dbg.contains("preempt_max_threads: Some(12)"),
        "Builder Debug missing max_threads: {builder_dbg}"
    );
    assert!(
        !builder_dbg.to_ascii_lowercase().contains("klt"),
        "Builder Debug leaked internal naming: {builder_dbg}"
    );

    let rt = builder.build().expect("build order-independent preempt rt");
    let stats = rt.preempt_stats().expect("preempt stats available");
    assert!(stats.live_threads() <= 12);
    let stats_dbg = format!("{stats:?}");
    assert!(
        !stats_dbg.to_ascii_lowercase().contains("klt"),
        "PreemptStats Debug leaked internal naming: {stats_dbg}"
    );
}

#[test]
fn preempt_invalid_arguments_panic() {
    assert!(std::panic::catch_unwind(|| {
        let mut builder = Builder::new();
        builder.worker_threads(0);
    })
    .is_err());

    assert!(std::panic::catch_unwind(|| {
        let mut builder = Builder::new();
        builder.enable_preempt(Duration::ZERO);
    })
    .is_err());

    assert!(std::panic::catch_unwind(|| {
        let mut builder = Builder::new();
        builder.preempt_max_threads(0);
    })
    .is_err());

    let rt = build_preempt_rt(2, Duration::from_millis(2), 8);
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = rt.create_fair_group(0);
    }))
    .is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = rt.create_fair_group(10_001);
    }))
    .is_err());
}

#[test]
fn preempt_max_threads_below_worker_threads_returns_invalid_input() {
    let err = Builder::new()
        .worker_threads(4)
        .enable_preempt(Duration::from_millis(2))
        .preempt_max_threads(2)
        .build()
        .expect_err("preempt_max_threads < worker_threads should fail");

    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    let message = err.to_string();
    assert!(
        !message.to_ascii_lowercase().contains("klt"),
        "error leaked internal naming: {message}"
    );
}

#[test]
fn preempt_handle_api_parity_for_stats_and_fair_groups() {
    let plain = Builder::new()
        .worker_threads(2)
        .preempt_max_threads(16)
        .build()
        .expect("plain cooperative runtime");
    assert!(plain.preempt_stats().is_none());
    assert!(plain.create_fair_group(100).is_none());
    assert!(!plain.is_preempt_saturated());
    assert!(plain.handle().preempt_stats().is_none());
    assert!(plain.handle().create_fair_group(100).is_none());
    assert!(!plain.handle().is_preempt_saturated());
    drop(plain);

    let rt = build_preempt_rt(2, Duration::from_millis(2), 16);
    let out = rt.block_on(async {
        let handle = Handle::current();
        assert!(handle.preempt_stats().is_some());
        let group = handle
            .create_fair_group(350)
            .expect("fair group via Handle");
        assert_eq!(group.weight(), 350);
        group.spawn(async { 7_usize }).await
    });
    assert_eq!(out, 7);
}

#[test]
fn preempt_block_in_place_allows_nested_handle_block_on() {
    let rt = build_preempt_rt(2, Duration::from_millis(2), 16);
    let val = rt.block_on(async {
        smol::spawn(async { block_in_place(|| Handle::current().block_on(async { 42_usize })) })
            .await
    });
    assert_eq!(val, 42);
    let stats = rt.preempt_stats().expect("preempt stats");
    assert!(stats.block_in_place_handoffs() >= 1);
}

#[test]
fn preempt_shutdown_background_and_timeout_do_not_block() {
    let stop_bg = Arc::new(AtomicBool::new(false));
    let stop_bg_task = Arc::clone(&stop_bg);
    let rt_bg = build_preempt_rt(2, Duration::from_millis(2), 16);
    rt_bg
        .spawn(async move {
            while !stop_bg_task.load(Ordering::Acquire) {
                black_box(spin_cpu(Duration::from_millis(5)));
            }
        })
        .detach();
    std::thread::sleep(Duration::from_millis(15));

    let start_bg = Instant::now();
    rt_bg.shutdown_background();
    assert!(
        start_bg.elapsed() < Duration::from_millis(100),
        "shutdown_background blocked for {:?}",
        start_bg.elapsed()
    );
    stop_bg.store(true, Ordering::Release);

    let stop_to = Arc::new(AtomicBool::new(false));
    let stop_to_task = Arc::clone(&stop_to);
    let rt_to = build_preempt_rt(2, Duration::from_millis(2), 16);
    rt_to
        .spawn(async move {
            while !stop_to_task.load(Ordering::Acquire) {
                black_box(spin_cpu(Duration::from_millis(5)));
            }
        })
        .detach();
    std::thread::sleep(Duration::from_millis(15));

    let start_to = Instant::now();
    rt_to.shutdown_timeout(Duration::from_millis(30));
    assert!(
        start_to.elapsed() < Duration::from_millis(250),
        "shutdown_timeout blocked for {:?}",
        start_to.elapsed()
    );
    stop_to.store(true, Ordering::Release);
}

#[test]
fn preempt_worker_hooks_and_thread_naming() {
    let starts = Arc::new(AtomicUsize::new(0));
    let stops = Arc::new(AtomicUsize::new(0));
    let starts_hook = Arc::clone(&starts);
    let stops_hook = Arc::clone(&stops);

    let rt = Builder::new()
        .worker_threads(2)
        .thread_name("smol-preempt-hook")
        .on_thread_start(move || {
            assert!(Handle::try_current().is_some());
            starts_hook.fetch_add(1, Ordering::AcqRel);
        })
        .on_thread_stop(move || {
            stops_hook.fetch_add(1, Ordering::AcqRel);
        })
        .enable_preempt(Duration::from_millis(2))
        .preempt_max_threads(8)
        .build()
        .expect("build hooked preemptive runtime");

    let thread_name = rt.block_on(async {
        smol::spawn(async { std::thread::current().name().unwrap_or("").to_owned() }).await
    });
    assert_eq!(thread_name, "smol-preempt-hook");

    drop(rt);
    let started = starts.load(Ordering::Acquire);
    let stopped = stops.load(Ordering::Acquire);
    assert!(started >= 2, "expected at least 2 starts, got {started}");
    assert_eq!(started, stopped, "every started thread must run stop hook");
}

#[test]
fn preempt_task_panic_propagates_without_killing_worker() {
    let rt = build_preempt_rt(1, Duration::from_millis(2), 8);
    let panicking = rt.spawn(async {
        panic!("expected preempt task panic");
    });
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        rt.block_on(panicking);
    }))
    .is_err());

    let after = rt.block_on(async { smol::spawn(async { 123_usize }).await });
    assert_eq!(after, 123);
}

#[test]
fn preempt_fair_group_spawn_after_runtime_drop_cancels_cleanly() {
    let rt = build_preempt_rt(2, Duration::from_millis(2), 8);
    let group = rt.create_fair_group(200).expect("fair group");
    drop(rt);

    let cancelled = group.spawn(async { 1_usize }).fallible();
    assert_eq!(smol::block_on(cancelled), None);
}

#[test]
fn preempt_weighted_fair_groups_split_cpu_proportionally() {
    let rt = Builder::new()
        .worker_threads(2)
        .enable_preempt(Duration::from_millis(2))
        .preempt_max_threads(32)
        .preempt_cpu_billing(true)
        .build()
        .expect("build weighted fair group runtime");

    let high = rt.create_fair_group(500).expect("high group");
    let low = rt.create_fair_group(100).expect("low group");

    let stop = Arc::new(AtomicBool::new(false));
    let high_units = Arc::new(AtomicU64::new(0));
    let low_units = Arc::new(AtomicU64::new(0));
    let chunk = calibrate_chunk_iters(1.0);

    let mut tasks = Vec::new();
    for _ in 0..2 {
        let stop_flag = Arc::clone(&stop);
        let units = Arc::clone(&high_units);
        tasks.push(high.spawn(async move {
            while !stop_flag.load(Ordering::Relaxed) {
                black_box(spin_work(chunk));
                units.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }
    for _ in 0..2 {
        let stop_flag = Arc::clone(&stop);
        let units = Arc::clone(&low_units);
        tasks.push(low.spawn(async move {
            while !stop_flag.load(Ordering::Relaxed) {
                black_box(spin_work(chunk));
                units.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    std::thread::sleep(Duration::from_millis(450));
    stop.store(true, Ordering::Release);
    rt.block_on(async {
        for task in tasks {
            task.await;
        }
    });

    let high_done = high_units.load(Ordering::Acquire);
    let low_done = low_units.load(Ordering::Acquire);
    assert!(
        high_done > low_done * 2,
        "expected 500-weight group to significantly outpace 100-weight group: high={high_done}, low={low_done}"
    );
    assert!(low_done > 0, "low-weight group must still make progress");
}

/// Regression test verifying periodic timers on an idle multi-worker
/// preemptive `Runtime` never corrupt worker parking state or serialize
/// subsequent parallel CPU tasks spawned from inside a worker onto 1 core.
#[test]
fn preempt_idle_timers_do_not_serialize_multi_worker_parallelism() {
    let cpus = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4);
    let workers = cpus.clamp(4, 8);

    let rt = build_preempt_rt(workers, Duration::from_millis(2), workers * 8);

    let ticks = Arc::new(AtomicUsize::new(0));
    let ticks_bg = Arc::clone(&ticks);
    let timer_task = rt.spawn(async move {
        let mut interval = smol::Timer::interval(Duration::from_millis(2));
        for _ in 0..25 {
            interval.next().await;
            ticks_bg.fetch_add(1, Ordering::Release);
        }
    });
    rt.block_on(timer_task);
    assert_eq!(ticks.load(Ordering::Acquire), 25);

    std::thread::sleep(Duration::from_millis(20));

    let in_flight = Arc::new(AtomicUsize::new(0));
    let peak_parallel = Arc::new(AtomicUsize::new(0));
    let thread_ids = Arc::new(Mutex::new(HashSet::<ThreadId>::new()));

    let started = Instant::now();
    let per_task = Duration::from_millis(120);
    let spawner = rt.spawn({
        let in_flight = Arc::clone(&in_flight);
        let peak_parallel = Arc::clone(&peak_parallel);
        let thread_ids = Arc::clone(&thread_ids);
        async move {
            let mut tasks = Vec::with_capacity(workers);
            for _ in 0..workers {
                let in_flight = Arc::clone(&in_flight);
                let peak_parallel = Arc::clone(&peak_parallel);
                let thread_ids = Arc::clone(&thread_ids);
                tasks.push(smol::spawn(async move {
                    let current = in_flight.fetch_add(1, Ordering::AcqRel) + 1;
                    peak_parallel.fetch_max(current, Ordering::AcqRel);
                    thread_ids
                        .lock()
                        .unwrap()
                        .insert(std::thread::current().id());
                    let out = black_box(spin_cpu(per_task));
                    in_flight.fetch_sub(1, Ordering::AcqRel);
                    out
                }));
            }
            for task in tasks {
                let _ = task.await;
            }
        }
    });
    rt.block_on(spawner);
    let wall = started.elapsed();

    let peak = peak_parallel.load(Ordering::Acquire);
    let unique_threads = thread_ids.lock().unwrap().len();
    let serialized_floor = per_task.saturating_mul(u32::try_from(workers).unwrap_or(4));
    assert!(
        peak >= 2 && unique_threads >= 2,
        "expected multi-worker parallelism across {workers} workers, got peak={peak}, threads={unique_threads}, wall={wall:?}"
    );
    assert!(
        wall < serialized_floor / 2 + Duration::from_millis(100),
        "work serialized onto 1 core: wall={wall:?} vs serialized_floor={serialized_floor:?} (workers={workers}, peak={peak})"
    );
}

/// Verifies `FairGroup` tasks wake idle parked workers and fan out across cores.
#[test]
fn preempt_fair_group_wakes_idle_workers_in_parallel() {
    let workers = 4;
    let rt = build_preempt_rt(workers, Duration::from_millis(2), workers * 8);

    std::thread::sleep(Duration::from_millis(25));

    let group = rt.create_fair_group(200).expect("fair group");
    let peak = Arc::new(AtomicUsize::new(0));
    let in_flight = Arc::new(AtomicUsize::new(0));

    let started = Instant::now();
    let per_task = Duration::from_millis(100);
    let tasks: Vec<_> = (0..workers)
        .map(|_| {
            let in_flight = Arc::clone(&in_flight);
            let peak = Arc::clone(&peak);
            group.spawn(async move {
                let current = in_flight.fetch_add(1, Ordering::AcqRel) + 1;
                peak.fetch_max(current, Ordering::AcqRel);
                let out = black_box(spin_cpu(per_task));
                in_flight.fetch_sub(1, Ordering::AcqRel);
                out
            })
        })
        .collect();

    rt.block_on(async {
        for task in tasks {
            let _ = task.await;
        }
    });
    let wall = started.elapsed();

    assert!(
        peak.load(Ordering::Acquire) >= 2,
        "expected fair group tasks to fan out across parked workers, peak={}",
        peak.load(Ordering::Acquire)
    );
    assert!(
        wall < per_task * 3,
        "fair group tasks took too long (missed wakeup or 1-core serialization): wall={wall:?}"
    );
}

/// Verifies child tasks spawned via `smol::spawn` inside a `FairGroup`
/// inherit the parent group across both initial polls and
/// subsequent `async-io` timer wakeups.
#[test]
fn preempt_fair_group_inherits_across_spawn_and_await_wakeups() {
    let rt = build_preempt_rt(2, Duration::from_millis(2), 16);

    let group = rt.create_fair_group(100).expect("fair group");
    let root = group.spawn(async move {
        let mut children = Vec::new();
        for _ in 0..4 {
            children.push(smol::spawn(async move {
                smol::Timer::after(Duration::from_millis(2)).await;
                black_box(spin_cpu(Duration::from_millis(12)))
            }));
        }
        for child in children {
            let _ = child.await;
        }
    });

    rt.block_on(root);
    assert!(
        group.usage() >= Duration::from_millis(20),
        "child tasks must inherit parent FairGroup across spawn and timer wakeups, got {:?}",
        group.usage()
    );
    assert!(group.vruntime() > 0);
}

#[test]
fn preempt_tight_slice_rapid_wake_and_spawn_does_not_deadlock() {
    let rt = build_preempt_rt(4, Duration::from_millis(1), 48);
    let total = rt.block_on(async {
        let mut handles = Vec::with_capacity(64);
        for idx in 0..64_usize {
            handles.push(smol::spawn(async move {
                let child = smol::spawn(async move {
                    smol::Timer::after(Duration::from_millis(1)).await;
                    black_box(spin_cpu(Duration::from_millis(2)));
                    idx
                });
                black_box(spin_cpu(Duration::from_millis(2)));
                child.await
            }));
        }
        let mut sum = 0_usize;
        for handle in handles {
            sum += handle.await;
        }
        sum
    });
    assert_eq!(total, (0..64).sum::<usize>());
}

#[test]
fn preempt_drop_and_shutdown_timeout_in_async_context_panic() {
    let outer = Builder::new().worker_threads(2).build().expect("outer rt");

    let drop_task = outer.spawn(async {
        let inner = build_preempt_rt(2, Duration::from_millis(2), 8);
        drop(inner);
    });
    let drop_err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        outer.block_on(drop_task);
    }))
    .expect_err("dropping preemptive Runtime inside async context must panic");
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
        let inner = build_preempt_rt(2, Duration::from_millis(2), 8);
        inner.shutdown_timeout(Duration::from_millis(50));
    });
    let timeout_err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        outer.block_on(timeout_task);
    }))
    .expect_err("shutdown_timeout(nonzero) inside async context must panic");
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
        let _inner = build_preempt_rt(2, Duration::from_millis(2), 8);
        panic!("intentional unwind while owning preemptive runtime");
    });
    let unwind_err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        outer.block_on(unwind_task);
    }))
    .expect_err("task should propagate intentional panic");
    let unwind_msg = unwind_err
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| unwind_err.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("");
    assert_eq!(
        unwind_msg,
        "intentional unwind while owning preemptive runtime"
    );

    outer.block_on(async {
        smol::spawn(async {
            let inner_bg = build_preempt_rt(2, Duration::from_millis(2), 8);
            inner_bg.shutdown_background();

            block_in_place(|| {
                let inner_bip = build_preempt_rt(2, Duration::from_millis(2), 8);
                drop(inner_bip);
            });
        })
        .await;
    });
}

#[test]
fn preempt_worker_index_tracks_workers_and_clears_in_block_in_place() {
    let workers = 3;
    let rt = build_preempt_rt(workers, Duration::from_millis(2), workers * 8);

    rt.block_on(async {
        assert_eq!(worker_index(), None);

        let mut handles = Vec::with_capacity(workers + 2);
        for _ in 0..(workers + 2) {
            handles.push(smol::spawn(async move {
                let before = worker_index();
                assert!(
                    before.is_some_and(|idx| idx < workers),
                    "expected worker_index in 0..{workers}, got {before:?}"
                );

                let _ = black_box(spin_cpu(Duration::from_millis(20)));
                let after_spin = worker_index();
                assert!(
                    after_spin.is_some_and(|idx| idx < workers),
                    "expected valid worker_index after spin, got {after_spin:?}"
                );

                let (in_bip, in_nested_bip, in_nested_block_on) = block_in_place(|| {
                    let direct = worker_index();
                    let nested_bip = block_in_place(worker_index);
                    let nested_block = Handle::current().block_on(async { worker_index() });
                    (direct, nested_bip, nested_block)
                });
                assert_eq!(in_bip, None);
                assert_eq!(in_nested_bip, None);
                assert_eq!(in_nested_block_on, None);

                let after_bip = worker_index();
                assert!(
                    after_bip.is_some_and(|idx| idx < workers),
                    "expected valid worker_index after block_in_place, got {after_bip:?}"
                );
            }));
        }
        for handle in handles {
            handle.await;
        }
    });

    let stats = rt.preempt_stats().expect("preempt stats");
    assert!(
        stats.switches() > 0,
        "expected preemption during worker_index test, stats={stats:?}"
    );

    let saturated = build_preempt_rt(2, Duration::from_millis(2), 2);
    saturated.block_on(async {
        smol::spawn(async {
            assert!(worker_index().is_some_and(|idx| idx < 2));
            let inside = block_in_place(worker_index);
            assert_eq!(inside, None);
            assert!(worker_index().is_some_and(|idx| idx < 2));
        })
        .await;
    });
}

#[test]
fn preempt_no_spurious_switches_without_queued_work() {
    let rt = build_preempt_rt(2, Duration::from_millis(5), 8);

    rt.block_on(async {
        let first = smol::spawn(async { black_box(spin_cpu(Duration::from_millis(25))) });
        let second = smol::spawn(async { black_box(spin_cpu(Duration::from_millis(25))) });
        let _ = first.await;
        let _ = second.await;
    });

    let stats = rt.preempt_stats().expect("preempt stats");
    assert_eq!(
        stats.switches(),
        0,
        "expected no spurious preemptions when no competing tasks are queued, stats={stats:?}"
    );

    let probe_latency = rt.block_on(async {
        let hog_a = smol::spawn(async { black_box(spin_cpu(Duration::from_millis(80))) });
        let hog_b = smol::spawn(async { black_box(spin_cpu(Duration::from_millis(80))) });
        std::thread::sleep(Duration::from_millis(10));
        let started = Instant::now();
        let probe = smol::spawn(async move { started.elapsed() });
        let latency = probe.await;
        let _ = hog_a.await;
        let _ = hog_b.await;
        latency
    });

    let stats = rt.preempt_stats().expect("preempt stats");
    assert!(
        stats.switches() > 0,
        "expected preemption when competing tasks are queued, stats={stats:?}"
    );
    assert!(
        probe_latency < Duration::from_millis(60),
        "interactive probe was starved: {probe_latency:?}"
    );
}

#[test]
fn preempt_multi_class_demotes_yielding_hogs_for_interactive_probes() {
    let workers = 2;
    let rt = build_preempt_rt(workers, Duration::from_millis(2), 32);
    let stop = Arc::new(AtomicBool::new(false));

    let mut hogs = Vec::new();
    for _ in 0..8 {
        let stop_flag = Arc::clone(&stop);
        hogs.push(rt.spawn(async move {
            while !stop_flag.load(Ordering::Relaxed) {
                black_box(spin_cpu(Duration::from_millis(4)));
                smol::future::yield_now().await;
            }
        }));
    }

    std::thread::sleep(Duration::from_millis(35));

    let mut samples = Vec::with_capacity(20);
    for _ in 0..20 {
        let spawned = Instant::now();
        let probe = rt.spawn(async move { spawned.elapsed() });
        samples.push(rt.block_on(probe));
        std::thread::sleep(Duration::from_millis(4));
    }

    stop.store(true, Ordering::Release);
    rt.block_on(async {
        for hog in hogs {
            hog.await;
        }
    });

    samples.sort_unstable();
    let p50 = samples[samples.len() / 2];
    assert!(
        p50 < Duration::from_millis(10),
        "expected interactive probes to beat demoted CPU hogs (p50={p50:?}, samples={samples:?})"
    );
}
