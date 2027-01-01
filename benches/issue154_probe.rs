//! Issue #154 prototype measurement harness:
//! - Empty `fork` and `team()` scope latency (kept token, new token, root scope)
//! - Long-section blocked f64 GEMM (N = 64..=2048), back-to-back, recording
//!   median / p95 / max (us) and leader CPU at section start and end
//! - Calls with sleeps between them (1 ms, 20 ms)
//! - Calls under foreign CPU load on the same affinity mask
//! - Fallback cost when the calling thread has migrated off its home CPU
//!
//! Run pinned to equal-class cores, e.g. on evo:
//!   taskset -c 0-3 cargo bench --bench issue154_probe -- --threads 2,4
//! Or on evo2:
//!   taskset -c 0-15 cargo bench --bench issue154_probe -- --threads 2,4,8

use std::hint::black_box;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use threadteam::{Pool, Team};

fn host_name() -> String {
    let mut buf = [0u8; 256];
    // SAFETY: `buf` is valid for writes of `buf.len()` bytes.
    unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) };
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

fn load_avg() -> [f64; 3] {
    let mut l = [0.0f64; 3];
    // SAFETY: `l` has room for 3 doubles.
    unsafe { libc::getloadavg(l.as_mut_ptr(), 3) };
    l
}

#[cfg(target_os = "linux")]
fn own_cpus() -> Vec<usize> {
    // SAFETY: zeroed cpu_set_t, queried for calling thread (pid 0).
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Vec::new();
        }
        let max = 8 * std::mem::size_of::<libc::cpu_set_t>();
        (0..max).filter(|&c| libc::CPU_ISSET(c, &set)).collect()
    }
}

#[cfg(not(target_os = "linux"))]
fn own_cpus() -> Vec<usize> {
    Vec::new()
}

#[cfg(target_os = "linux")]
fn set_own_cpus(cpus: &[usize]) -> bool {
    // SAFETY: zeroed cpu_set_t, set for calling thread (pid 0).
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &c in cpus {
            libc::CPU_SET(c, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

#[cfg(not(target_os = "linux"))]
fn set_own_cpus(_cpus: &[usize]) -> bool {
    false
}

#[cfg(target_os = "linux")]
#[inline]
fn cur_cpu() -> i32 {
    // SAFETY: sched_getcpu has no preconditions.
    unsafe { libc::sched_getcpu() }
}

#[cfg(not(target_os = "linux"))]
#[inline]
fn cur_cpu() -> i32 {
    -1
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

struct Stats {
    med: f64,
    p95: f64,
    max: f64,
}

fn summarize(mut v: Vec<f64>) -> Stats {
    v.sort_by(f64::total_cmp);
    Stats {
        med: percentile(&v, 0.50),
        p95: percentile(&v, 0.95),
        max: *v.last().unwrap_or(&0.0),
    }
}

fn time_batches_us(batches: usize, inner: usize, mut f: impl FnMut()) -> Stats {
    for _ in 0..inner.max(200) {
        f();
    }
    let samples: Vec<f64> = (0..batches)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..inner {
                f();
            }
            t.elapsed().as_nanos() as f64 / (inner as f64 * 1000.0)
        })
        .collect();
    summarize(samples)
}

/// Cache-blocked f64 GEMM on rows `row_start..row_end`: C = A * B (N x N).
fn gemm_rows(n: usize, a: &[f64], b: &[f64], c_slice: &mut [f64], row_start: usize) {
    let rows = c_slice.len() / n;
    c_slice.fill(0.0);
    const BK: usize = 64;
    const BJ: usize = 64;
    for kb in (0..n).step_by(BK) {
        let k_end = (kb + BK).min(n);
        for jb in (0..n).step_by(BJ) {
            let j_end = (jb + BJ).min(n);
            for li in 0..rows {
                let i = row_start + li;
                let a_row = &a[i * n..i * n + n];
                let c_row = &mut c_slice[li * n..li * n + n];
                for k in kb..k_end {
                    let a_ik = a_row[k];
                    let b_row = &b[k * n + jb..k * n + j_end];
                    let c_blk = &mut c_row[jb..j_end];
                    for (cj, &bkj) in c_blk.iter_mut().zip(b_row.iter()) {
                        *cj += a_ik * bkj;
                    }
                }
            }
        }
    }
}

struct SendMutPtr(*mut f64);
// SAFETY: each parallel range writes to disjoint row slices of `c`.
unsafe impl Sync for SendMutPtr {}

impl SendMutPtr {
    #[inline]
    unsafe fn add(&self, offset: usize) -> *mut f64 {
        self.0.add(offset)
    }
}

struct GemmRun {
    stats: Stats,
    calls: usize,
    start_home: usize,
    end_home: usize,
    moved: usize,
    on_member: usize,
}

#[derive(Clone, Copy)]
enum Mode {
    KeptForRanges,
    NewForRanges,
    NewTeamScope,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Mode::KeptForRanges => "kept_for_ranges",
            Mode::NewForRanges => "new_for_ranges",
            Mode::NewTeamScope => "new_team_scope",
        }
    }
}

fn default_rounds(n: usize) -> usize {
    match n {
        0..=64 => 81,
        65..=128 => 51,
        129..=256 => 31,
        257..=512 => 15,
        513..=1024 => 9,
        _ => 5,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gemm_case(
    team: &Team,
    th: usize,
    n: usize,
    mode: Mode,
    rounds: usize,
    sleep_between: Duration,
    home: i32,
    member_cpus: &[i32],
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
) -> GemmRun {
    let grain = NonZeroUsize::new(n.div_ceil(th)).unwrap_or(NonZeroUsize::MIN);
    let c_ptr = SendMutPtr(c.as_mut_ptr());
    let leader_tid = std::thread::current().id();
    let cpu_start = AtomicI32::new(-1);
    let cpu_end = AtomicI32::new(-1);

    let run_once = |kept: &mut Option<threadteam::Exec<'_>>| {
        cpu_start.store(-1, Ordering::Relaxed);
        cpu_end.store(-1, Ordering::Relaxed);
        let work = |range: std::ops::Range<usize>| {
            let is_leader = std::thread::current().id() == leader_tid;
            if is_leader {
                cpu_start.store(cur_cpu(), Ordering::Relaxed);
            }
            // SAFETY: ranges partition `0..n` into disjoint row intervals.
            let slice = unsafe {
                std::slice::from_raw_parts_mut(
                    c_ptr.add(range.start * n),
                    (range.end - range.start) * n,
                )
            };
            gemm_rows(n, a, b, slice, range.start);
            if is_leader {
                cpu_end.store(cur_cpu(), Ordering::Relaxed);
            }
        };
        match mode {
            Mode::KeptForRanges => {
                kept.as_mut()
                    .expect("kept token")
                    .reborrow()
                    .for_ranges(n, grain, work);
            }
            Mode::NewForRanges => {
                team.exec(th).for_ranges(n, grain, work);
            }
            Mode::NewTeamScope => {
                team.exec(th)
                    .team(|t| {
                        t.run(|idx, size| {
                            let base = n / size;
                            let rem = n % size;
                            let start = idx * base + idx.min(rem);
                            let len = base + usize::from(idx < rem);
                            if len > 0 {
                                work(start..start + len);
                            }
                        });
                    })
                    .expect("team scope");
            }
        }
    };

    let mut kept = matches!(mode, Mode::KeptForRanges).then(|| team.exec(th));
    // Warm-up (2 calls)
    for _ in 0..2 {
        run_once(&mut kept);
    }

    let mut times = Vec::with_capacity(rounds);
    let mut start_home = 0usize;
    let mut end_home = 0usize;
    let mut moved = 0usize;
    let mut on_member = 0usize;

    for _ in 0..rounds {
        if !sleep_between.is_zero() {
            std::thread::sleep(sleep_between);
        }
        let t0 = Instant::now();
        run_once(&mut kept);
        let us = t0.elapsed().as_nanos() as f64 / 1000.0;
        black_box(c[0]);
        times.push(us);

        let cs = cpu_start.load(Ordering::Relaxed);
        let ce = cpu_end.load(Ordering::Relaxed);
        if cs == home {
            start_home += 1;
        }
        if ce == home {
            end_home += 1;
        }
        if cs != ce {
            moved += 1;
        }
        if member_cpus.contains(&cs) || member_cpus.contains(&ce) {
            on_member += 1;
        }
    }
    drop(kept);

    GemmRun {
        stats: summarize(times),
        calls: rounds,
        start_home,
        end_home,
        moved,
        on_member,
    }
}

fn discover_placement(team: &Team, th: usize) -> (i32, Vec<i32>) {
    let cpus: Vec<AtomicI32> = (0..th).map(|_| AtomicI32::new(-1)).collect();
    team.exec(th)
        .team(|t| {
            t.run(|idx, _| {
                cpus[idx].store(cur_cpu(), Ordering::Relaxed);
            });
        })
        .expect("discover placement");
    let home = cpus[0].load(Ordering::Relaxed);
    let members: Vec<i32> = cpus[1..]
        .iter()
        .map(|a| a.load(Ordering::Relaxed))
        .collect();
    (home, members)
}

fn make_team(th: usize) -> Team {
    Pool::builder()
        .threads(th)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .expect("build pool")
        .into_team(th)
        .expect("into_team")
}

fn parse_usize_list(s: &str) -> Vec<usize> {
    s.split(',')
        .filter(|x| !x.is_empty())
        .map(|x| x.parse::<usize>().expect("integer list item"))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut threads = vec![2usize, 4usize];
    let mut sizes = vec![64usize, 128, 256, 512, 1024, 2048];
    let mut section = String::from("all");
    let mut rounds_override: Option<usize> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                i += 1;
                threads = parse_usize_list(&args[i]);
            }
            "--sizes" => {
                i += 1;
                sizes = parse_usize_list(&args[i]);
            }
            "--section" => {
                i += 1;
                section = args[i].clone();
            }
            "--rounds" => {
                i += 1;
                rounds_override = Some(args[i].parse().expect("rounds"));
            }
            "--bench" => {}
            other => {
                eprintln!("unknown arg: {other}");
            }
        }
        i += 1;
    }

    let allowed = own_cpus();
    let load = load_avg();
    println!(
        "# host={} allowed_cpus={:?} (n={}) load={:.2},{:.2},{:.2}",
        host_name(),
        allowed,
        allowed.len(),
        load[0],
        load[1],
        load[2]
    );
    if let Ok(gov) =
        std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    {
        let boost = std::fs::read_to_string("/sys/devices/system/cpu/cpufreq/boost")
            .unwrap_or_else(|_| "?".into());
        println!("# governor={} boost={}", gov.trim(), boost.trim());
    }

    let run_empty = section == "all" || section == "empty";
    let run_gemm = section == "all" || section == "gemm";
    let run_sleep = section == "all" || section == "sleep";
    let run_load = section == "all" || section == "load";
    let run_migrate = section == "all" || section == "migrate";

    // 1. Empty dispatch & scope overhead
    if run_empty {
        println!("\n## Empty dispatch & scope latency (us, median / p95 / max; 201x200)");
        println!(
            "{:<4} {:<18} {:>8} {:>8} {:>8}  mask_ok",
            "T", "path", "med_us", "p95_us", "max_us"
        );
        for &th in &threads {
            let team = make_team(th);
            let sink = AtomicUsize::new(0);
            let fork_body = |_: usize, _: threadteam::Exec<'_>| {
                sink.fetch_add(1, Ordering::Relaxed);
            };
            let run_body = |_: usize, _: usize| {
                sink.fetch_add(1, Ordering::Relaxed);
            };

            let fork_kept = {
                let mut e = team.exec(th);
                time_batches_us(201, 200, || e.reborrow().fork(th, fork_body))
            };
            let mask_ok_1 = own_cpus() == allowed;

            let fork_new = time_batches_us(201, 200, || {
                team.exec(th).fork(th, fork_body);
            });
            let mask_ok_2 = own_cpus() == allowed;

            let team_kept_scope = {
                let mut e = team.exec(th);
                e.team(|mut t| time_batches_us(201, 200, || t.reborrow().run(run_body)))
                    .expect("team scope")
            };
            let mask_ok_3 = own_cpus() == allowed;

            let team_reborrow = {
                let mut e = team.exec(th);
                time_batches_us(201, 200, || {
                    e.reborrow().team(|t| t.run(run_body)).expect("reborrow");
                })
            };
            let mask_ok_4 = own_cpus() == allowed;

            let team_root_kept = {
                let mut e = team.exec(th);
                time_batches_us(201, 200, || {
                    e.team(|t| t.run(run_body)).expect("root kept");
                })
            };
            let mask_ok_5 = own_cpus() == allowed;

            let team_root_new = time_batches_us(201, 200, || {
                team.exec(th).team(|t| t.run(run_body)).expect("root new");
            });
            let mask_ok_6 = own_cpus() == allowed;

            let rows = [
                ("fork_kept", fork_kept, mask_ok_1),
                ("fork_new", fork_new, mask_ok_2),
                ("team_kept_scope", team_kept_scope, mask_ok_3),
                ("team_reborrow", team_reborrow, mask_ok_4),
                ("team_root_kept", team_root_kept, mask_ok_5),
                ("team_root_new", team_root_new, mask_ok_6),
            ];
            for (name, st, ok) in rows {
                println!(
                    "{:<4} {:<18} {:>8.3} {:>8.3} {:>8.3}  {}",
                    th, name, st.med, st.p95, st.max, ok
                );
            }
            black_box(sink.load(Ordering::Relaxed));
        }
    }

    let max_n = *sizes.iter().max().unwrap_or(&512);
    let a: Vec<f64> = (0..max_n * max_n)
        .map(|k| ((k % 97) as f64) * 0.01 - 0.5)
        .collect();
    let b: Vec<f64> = (0..max_n * max_n)
        .map(|k| ((k % 89) as f64) * 0.01 - 0.4)
        .collect();
    let mut c = vec![0.0f64; max_n * max_n];

    // 2. Long-section GEMM rows (back-to-back, quiet)
    if run_gemm {
        println!("\n## Long-section GEMM (f64 blocked, back-to-back, quiet, us)");
        println!(
            "{:<4} {:<5} {:<16} {:>10} {:>10} {:>10} {:>6} {:>10} {:>10} {:>6} {:>7}",
            "T",
            "N",
            "mode",
            "med_us",
            "p95_us",
            "max_us",
            "p95/m",
            "s_home",
            "e_home",
            "moved",
            "on_mem"
        );
        for &th in &threads {
            let team = make_team(th);
            let (home, members) = discover_placement(&team, th);
            println!("# T={th} home={home} members={members:?}");
            for &n in &sizes {
                let rounds = rounds_override.unwrap_or_else(|| default_rounds(n));
                for mode in [Mode::KeptForRanges, Mode::NewForRanges, Mode::NewTeamScope] {
                    let r = run_gemm_case(
                        &team,
                        th,
                        n,
                        mode,
                        rounds,
                        Duration::ZERO,
                        home,
                        &members,
                        &a[..n * n],
                        &b[..n * n],
                        &mut c[..n * n],
                    );
                    println!(
                        "{:<4} {:<5} {:<16} {:>10.1} {:>10.1} {:>10.1} {:>6.3} {:>5}/{:<4} {:>5}/{:<4} {:>6} {:>7}",
                        th,
                        n,
                        mode.label(),
                        r.stats.med,
                        r.stats.p95,
                        r.stats.max,
                        r.stats.p95 / r.stats.med.max(1e-9),
                        r.start_home,
                        r.calls,
                        r.end_home,
                        r.calls,
                        r.moved,
                        r.on_member
                    );
                }
            }
        }
    }

    // 3. Calls with sleeps between them (1 ms and 20 ms)
    if run_sleep {
        println!("\n## GEMM with sleeps between calls (new_for_ranges, 25 calls, us)");
        println!(
            "{:<4} {:<5} {:<8} {:>10} {:>10} {:>10} {:>6} {:>10} {:>10} {:>6} {:>7}",
            "T",
            "N",
            "sleep",
            "med_us",
            "p95_us",
            "max_us",
            "p95/m",
            "s_home",
            "e_home",
            "moved",
            "on_mem"
        );
        for &th in &threads {
            let team = make_team(th);
            let (home, members) = discover_placement(&team, th);
            for &n in &[256usize, 512usize] {
                if n > max_n {
                    continue;
                }
                for &(label, dur) in &[
                    ("0ms", Duration::ZERO),
                    ("1ms", Duration::from_millis(1)),
                    ("20ms", Duration::from_millis(20)),
                ] {
                    let r = run_gemm_case(
                        &team,
                        th,
                        n,
                        Mode::NewForRanges,
                        25,
                        dur,
                        home,
                        &members,
                        &a[..n * n],
                        &b[..n * n],
                        &mut c[..n * n],
                    );
                    println!(
                        "{:<4} {:<5} {:<8} {:>10.1} {:>10.1} {:>10.1} {:>6.3} {:>5}/{:<4} {:>5}/{:<4} {:>6} {:>7}",
                        th,
                        n,
                        label,
                        r.stats.med,
                        r.stats.p95,
                        r.stats.max,
                        r.stats.p95 / r.stats.med.max(1e-9),
                        r.start_home,
                        r.calls,
                        r.end_home,
                        r.calls,
                        r.moved,
                        r.on_member
                    );
                }
            }
        }
    }

    // 4. Foreign CPU load on the same affinity mask
    if run_load {
        println!("\n## GEMM under 1 foreign busy thread on same CPU mask (us)");
        println!(
            "{:<4} {:<5} {:<16} {:>10} {:>10} {:>10} {:>6} {:>10} {:>10} {:>6} {:>7}",
            "T",
            "N",
            "mode",
            "med_us",
            "p95_us",
            "max_us",
            "p95/m",
            "s_home",
            "e_home",
            "moved",
            "on_mem"
        );
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let bg = std::thread::spawn(move || {
            let mut acc = 1u64;
            while !stop_bg.load(Ordering::Relaxed) {
                for _ in 0..10_000 {
                    acc = acc.wrapping_mul(6364136223846793005).wrapping_add(1);
                }
                black_box(acc);
            }
        });
        for &th in &threads {
            let team = make_team(th);
            let (home, members) = discover_placement(&team, th);
            for &n in &[256usize, 512usize, 1024usize] {
                if n > max_n {
                    continue;
                }
                let rounds = if n <= 256 {
                    25
                } else if n <= 512 {
                    15
                } else {
                    9
                };
                for mode in [Mode::KeptForRanges, Mode::NewForRanges] {
                    let r = run_gemm_case(
                        &team,
                        th,
                        n,
                        mode,
                        rounds,
                        Duration::ZERO,
                        home,
                        &members,
                        &a[..n * n],
                        &b[..n * n],
                        &mut c[..n * n],
                    );
                    println!(
                        "{:<4} {:<5} {:<16} {:>10.1} {:>10.1} {:>10.1} {:>6.3} {:>5}/{:<4} {:>5}/{:<4} {:>6} {:>7}",
                        th,
                        n,
                        mode.label(),
                        r.stats.med,
                        r.stats.p95,
                        r.stats.max,
                        r.stats.p95 / r.stats.med.max(1e-9),
                        r.start_home,
                        r.calls,
                        r.end_home,
                        r.calls,
                        r.moved,
                        r.on_member
                    );
                }
            }
        }
        stop.store(true, Ordering::Relaxed);
        let _ = bg.join();
    }

    // 5. Forced migration off home CPU before entry
    if run_migrate && allowed.len() >= 2 {
        println!(
            "\n## Forced leader migration onto member CPU before entry (new token, 31 calls, us)"
        );
        println!(
            "{:<4} {:<18} {:>10} {:>10} {:>10}  mask_ok",
            "T", "case", "med_us", "p95_us", "max_us"
        );
        for &th in &threads {
            let team = make_team(th);
            let (_home, members) = discover_placement(&team, th);
            let away = members[0] as usize;
            let sink = AtomicUsize::new(0);
            let mut empty_us = Vec::with_capacity(31);
            for _ in 0..31 {
                assert!(set_own_cpus(&[away]));
                assert!(set_own_cpus(&allowed));
                let t0 = Instant::now();
                team.exec(th).fork(th, |_, _| {
                    sink.fetch_add(1, Ordering::Relaxed);
                });
                empty_us.push(t0.elapsed().as_nanos() as f64 / 1000.0);
            }
            let st = summarize(empty_us);
            println!(
                "{:<4} {:<18} {:>10.2} {:>10.2} {:>10.2}  {}",
                th,
                "empty_fork_moved",
                st.med,
                st.p95,
                st.max,
                own_cpus() == allowed
            );
            black_box(sink.load(Ordering::Relaxed));
        }
    }
}
