//! Latency distribution and weighted CPU-share benchmark (`p50`, `p95`, `p99`,
//! `max`) comparing vanilla cooperative `smol::runtime::Runtime` vs experimental
//! `preempt` `smol::runtime::Runtime` under unyielding long-poll CPU tasks (up
//! to 1 second per poll without yielding).

#[cfg(not(any(unix, windows)))]
fn main() {
    eprintln!("preempt_latency requires Unix or Windows with --features preempt");
}

#[cfg(any(unix, windows))]
fn main() {
    bench::run();
}

#[cfg(any(unix, windows))]
mod bench {
    use std::hint::black_box;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, OnceLock};
    use std::thread;
    use std::time::{Duration, Instant};

    use smol::runtime::{block_in_place, Builder, Runtime};

    const WORKERS: usize = 4;

    pub(super) fn run() {
        let _ = iters_per_ms();
        println!("## smol Preemption Latency Benchmark ({WORKERS} workers)\n");
        println!(
            "| {:<36} | {:>11} | {:>11} | {:>11} | {:>11} | {:>9} | Notes |",
            "Workload", "p50", "p95", "p99", "max", "wall"
        );
        println!("|---|---|---|---|---|---|---|");

        bench_1s_hogs_concurrent_probes("W1: 1s hogs + 40 probes vanilla", None);
        bench_1s_hogs_concurrent_probes(
            "W1: 1s hogs + 40 probes preempt 2ms",
            Some(Duration::from_millis(2)),
        );
        bench_1s_hogs_concurrent_probes(
            "W1: 1s hogs + 40 probes preempt 5ms",
            Some(Duration::from_millis(5)),
        );
        bench_1s_hogs_timer_jitter("W2: 1s hogs + 10ms timers vanilla", None);
        bench_1s_hogs_timer_jitter(
            "W2: 1s hogs + 10ms timers preempt 2ms",
            Some(Duration::from_millis(2)),
        );
        bench_burst_waves("W3: 12x250ms burst vanilla", None);
        bench_burst_waves(
            "W3: 12x250ms burst preempt 2ms",
            Some(Duration::from_millis(2)),
        );
        bench_fair_groups_preempt();
        bench_short_overhead("W5: 2k short tasks vanilla", None);
        bench_short_overhead(
            "W5: 2k short tasks preempt 2ms",
            Some(Duration::from_millis(2)),
        );
        bench_fair_group_cpu_split();
    }

    /// Workload 1: 4 x ~1-second fixed-CPU unyielding hogs occupying all 4
    /// workers while 40 interactive probes arrive every 15 ms concurrently.
    fn bench_1s_hogs_concurrent_probes(label: &str, preempt_slice: Option<Duration>) {
        let rt = build_rt(preempt_slice, false);
        let hog_iters = work_for_ms(1_000);
        let start = Instant::now();
        let mut hogs = Vec::with_capacity(WORKERS);
        for _ in 0..WORKERS {
            hogs.push(rt.spawn(async move { black_box(spin_work(hog_iters)) }));
        }
        thread::sleep(Duration::from_millis(20));

        let mut receivers = Vec::with_capacity(40);
        for _ in 0..40 {
            let (tx, rx) = smol::channel::bounded(1);
            let spawned_at = Instant::now();
            rt.spawn(async move {
                let _ = tx.try_send(spawned_at.elapsed());
            })
            .detach();
            receivers.push(rx);
            thread::sleep(Duration::from_millis(15));
        }

        let mut samples: Vec<Duration> = rt.block_on(async {
            let mut out = Vec::with_capacity(receivers.len());
            for rx in receivers {
                out.push(rx.recv().await.expect("probe completed"));
            }
            for hog in hogs {
                let _ = hog.await;
            }
            out
        });
        let extra = rt.preempt_stats().map_or_else(
            || String::from("cooperative only"),
            |stats| {
                format!(
                    "sw={} res={} peak_s={}",
                    stats.switches(),
                    stats.resumes(),
                    stats.peak_suspended_threads()
                )
            },
        );
        drop(rt);
        summarize(label, &mut samples, start.elapsed(), &extra);
    }

    /// Workload 2: `smol::Timer::after(10ms)` timer jitter while 4 x ~1-second
    /// fixed-CPU unyielding hogs saturate every worker.
    fn bench_1s_hogs_timer_jitter(label: &str, preempt_slice: Option<Duration>) {
        let rt = build_rt(preempt_slice, false);
        let hog_iters = work_for_ms(1_000);
        let start = Instant::now();
        let mut hogs = Vec::with_capacity(WORKERS);
        for _ in 0..WORKERS {
            hogs.push(rt.spawn(async move { black_box(spin_work(hog_iters)) }));
        }
        thread::sleep(Duration::from_millis(20));

        let mut timer_tasks = Vec::with_capacity(30);
        for _ in 0..30 {
            let target = Duration::from_millis(10);
            let spawned_at = Instant::now();
            timer_tasks.push(rt.spawn(async move {
                smol::Timer::after(target).await;
                spawned_at.elapsed().saturating_sub(target)
            }));
            thread::sleep(Duration::from_millis(15));
        }

        let mut samples = rt.block_on(async {
            let mut out = Vec::with_capacity(timer_tasks.len());
            for task in timer_tasks {
                out.push(task.await);
            }
            for hog in hogs {
                let _ = hog.await;
            }
            out
        });
        let extra = rt.preempt_stats().map_or_else(
            || String::from("10ms timer overshoot"),
            |stats| format!("sw={} res={} overshoot", stats.switches(), stats.resumes()),
        );
        drop(rt);
        summarize(label, &mut samples, start.elapsed(), &extra);
    }

    /// Workload 3: Burst of 12 x ~250ms fixed-CPU unyielding hogs + 60
    /// concurrent short requests.
    fn bench_burst_waves(label: &str, preempt_slice: Option<Duration>) {
        let rt = build_rt(preempt_slice, false);
        let hog_iters = work_for_ms(250);
        let start = Instant::now();
        let mut hogs = Vec::with_capacity(12);
        for _ in 0..12 {
            hogs.push(rt.spawn(async move { black_box(spin_work(hog_iters)) }));
        }
        thread::sleep(Duration::from_millis(15));

        let mut probes = Vec::with_capacity(60);
        for _ in 0..60 {
            let spawned_at = Instant::now();
            probes.push(rt.spawn(async move { spawned_at.elapsed() }));
            thread::sleep(Duration::from_millis(5));
        }

        let mut samples = rt.block_on(async {
            let mut out = Vec::with_capacity(probes.len());
            for probe in probes {
                out.push(probe.await);
            }
            for hog in hogs {
                let _ = hog.await;
            }
            out
        });
        let extra = rt.preempt_stats().map_or_else(
            || String::from("60 interactive probes"),
            |stats| {
                format!(
                    "sw={} res={} peak_s={}",
                    stats.switches(),
                    stats.resumes(),
                    stats.peak_suspended_threads()
                )
            },
        );
        drop(rt);
        summarize(label, &mut samples, start.elapsed(), &extra);
    }

    /// Workload 4: Weighted fair groups (weight 100 noisy hogs vs weight 500
    /// priority interactive tenant) under preemption.
    fn bench_fair_groups_preempt() {
        let rt = build_rt(Some(Duration::from_millis(2)), true);
        let noisy = rt.create_fair_group(100).expect("noisy fair group");
        let priority = rt.create_fair_group(500).expect("priority fair group");
        let hog_iters = work_for_ms(400);
        let start = Instant::now();

        let mut hogs = Vec::with_capacity(8);
        for _ in 0..8 {
            hogs.push(noisy.spawn(async move { black_box(spin_work(hog_iters)) }));
        }
        thread::sleep(Duration::from_millis(15));

        let mut probes = Vec::with_capacity(40);
        for _ in 0..40 {
            let spawned_at = Instant::now();
            probes.push(priority.spawn(async move { spawned_at.elapsed() }));
            thread::sleep(Duration::from_millis(8));
        }

        let mut samples = rt.block_on(async {
            let mut out = Vec::with_capacity(probes.len());
            for probe in probes {
                out.push(probe.await);
            }
            for hog in hogs {
                let _ = hog.await;
            }
            out
        });
        let stats = rt.preempt_stats().expect("preempt stats");
        let extra = format!(
            "noisy={:.0}ms prio={:.1}ms sw={}",
            noisy.usage().as_secs_f64() * 1e3,
            priority.usage().as_secs_f64() * 1e3,
            stats.switches()
        );
        drop(rt);
        summarize(
            "W4: CFS groups (100 vs 500) preempt",
            &mut samples,
            start.elapsed(),
            &extra,
        );
    }

    /// Workload 5: Short cooperative tasks + `block_in_place` sanity & overhead.
    fn bench_short_overhead(label: &str, preempt_slice: Option<Duration>) {
        let rt = build_rt(preempt_slice, false);
        let start = Instant::now();
        let mut samples = Vec::with_capacity(2_000);
        let counter = Arc::new(AtomicUsize::new(0));
        for _ in 0..2_000 {
            let spawned_at = Instant::now();
            let counter_clone = Arc::clone(&counter);
            let task = rt.spawn(async move {
                counter_clone.fetch_add(1, Ordering::Relaxed);
                spawned_at.elapsed()
            });
            samples.push(rt.block_on(task));
        }
        let bip_val = rt.block_on(async { rt.spawn(async { block_in_place(|| 42_usize) }).await });
        assert_eq!(bip_val, 42);
        let extra = rt.preempt_stats().map_or_else(
            || String::from("baseline overhead"),
            |stats| {
                format!(
                    "sw={} bip={}",
                    stats.switches(),
                    stats.block_in_place_handoffs()
                )
            },
        );
        drop(rt);
        summarize(label, &mut samples, start.elapsed(), &extra);
    }

    /// Workload 6: Weighted CPU-share split (weight 100 vs weight 500 competing
    /// unyielding CPU-bound groups running concurrently for 600ms).
    fn bench_fair_group_cpu_split() {
        let rt = build_rt(Some(Duration::from_millis(2)), true);
        let low = rt.create_fair_group(100).expect("low group");
        let high = rt.create_fair_group(500).expect("high group");
        let chunk_iters = (iters_per_ms() / 4).max(1_000);

        let stop = Arc::new(AtomicBool::new(false));
        let low_chunks = Arc::new(AtomicU64::new(0));
        let high_chunks = Arc::new(AtomicU64::new(0));

        let start = Instant::now();
        let mut handles = Vec::with_capacity(WORKERS * 2);
        for _ in 0..WORKERS {
            let stop_flag = Arc::clone(&stop);
            let count = Arc::clone(&low_chunks);
            handles.push(low.spawn(async move {
                let mut acc = 0_u64;
                while !stop_flag.load(Ordering::Relaxed) {
                    acc = acc.wrapping_add(spin_work(chunk_iters));
                    count.fetch_add(1, Ordering::Relaxed);
                }
                acc
            }));
        }
        for _ in 0..WORKERS {
            let stop_flag = Arc::clone(&stop);
            let count = Arc::clone(&high_chunks);
            handles.push(high.spawn(async move {
                let mut acc = 0_u64;
                while !stop_flag.load(Ordering::Relaxed) {
                    acc = acc.wrapping_add(spin_work(chunk_iters));
                    count.fetch_add(1, Ordering::Relaxed);
                }
                acc
            }));
        }

        thread::sleep(Duration::from_millis(600));
        stop.store(true, Ordering::Release);
        rt.block_on(async {
            for handle in handles {
                let _ = handle.await;
            }
        });
        let wall = start.elapsed();

        let low_total = low_chunks.load(Ordering::Acquire);
        let high_total = high_chunks.load(Ordering::Acquire);
        let work_ratio = high_total as f64 / low_total.max(1) as f64;
        let low_ms = low.usage().as_secs_f64() * 1e3;
        let high_ms = high.usage().as_secs_f64() * 1e3;
        let usage_ratio = high_ms / low_ms.max(0.01);
        let stats = rt.preempt_stats().expect("preempt stats");
        drop(rt);

        println!(
            "\n### W6: Weighted CPU-Share Split (weight 100 vs 500, target 5.0x, wall {:.2} s)",
            wall.as_secs_f64()
        );
        println!("- Work chunks: low={low_total}, high={high_total} (**{work_ratio:.2}x**)");
        println!(
            "- Billed CPU usage: low={low_ms:.1} ms, high={high_ms:.1} ms (**{usage_ratio:.2}x**), switches={}",
            stats.switches()
        );
    }

    fn build_rt(preempt_slice: Option<Duration>, measure_cpu: bool) -> Runtime {
        let mut builder = Builder::new();
        builder.worker_threads(WORKERS);
        if let Some(slice) = preempt_slice {
            builder
                .enable_preempt(slice)
                .preempt_max_threads(WORKERS * 12)
                .preempt_cpu_billing(measure_cpu);
        }
        builder.build().expect("build smol runtime")
    }

    fn summarize(label: &str, samples: &mut [Duration], wall: Duration, extra: &str) {
        samples.sort_unstable();
        let count = samples.len();
        let pct =
            |percentile: usize| samples[(count * percentile / 100).min(count.saturating_sub(1))];
        println!(
            "| {label:<36} | {:>8.2} ms | {:>8.2} ms | {:>8.2} ms | {:>8.2} ms | {:>7.2} s | {extra} |",
            pct(50).as_secs_f64() * 1e3,
            pct(95).as_secs_f64() * 1e3,
            pct(99).as_secs_f64() * 1e3,
            samples.last().copied().unwrap_or_default().as_secs_f64() * 1e3,
            wall.as_secs_f64(),
        );
    }

    fn work_for_ms(ms: u64) -> u64 {
        iters_per_ms().saturating_mul(ms)
    }

    fn iters_per_ms() -> u64 {
        static ITERS_PER_MS: OnceLock<u64> = OnceLock::new();
        *ITERS_PER_MS.get_or_init(|| {
            let _ = spin_work(1_000_000);
            let probe = 20_000_000_u64;
            let start = Instant::now();
            let _ = spin_work(probe);
            let elapsed_ms = start.elapsed().as_secs_f64() * 1e3;
            let per_ms = (probe as f64 / elapsed_ms.max(0.01)) as u64;
            per_ms.max(1_000)
        })
    }

    /// Executes `iters` fixed CPU work iterations independent of wall-clock
    /// preemption pauses so vanilla and preemptive runs perform identical total
    /// CPU work.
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
}
