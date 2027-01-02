//! The measurements of threadteam-rs#154: what a fresh token per operation costs,
//! with the participants pinned once per `Team`.
//!
//! It uses only API that 0.7.6 has, so the same file builds against both.
//!
//! ```text
//! taskset -c 0-3 cargo bench --bench pin_once -- entry 4       # empty sections
//! taskset -c 0-3 cargo bench --bench pin_once -- split 4       # budget layouts
//! taskset -c 0-3 cargo bench --bench pin_once -- gemm 4 0 2048 # threads, gap ms, largest n
//! taskset -c 0-7 cargo bench --bench pin_once -- open 8 20     # threads, gap ms: a scope that widens
//! taskset -c 0-7 cargo bench --bench pin_once -- external 8   # a call into a foreign library
//! strace -f -c -e trace=sched_setaffinity <bench binary> count 4 new 1000
//! ```

use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};
use threadteam::{Exec, Pool, Team};

fn team(threads: usize) -> Team {
    Pool::builder()
        .threads(threads)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(threads)
        .expect("an idle pool")
}

/// Median, 5th and 95th percentile of `v`.
fn quantiles(mut v: Vec<f64>) -> [f64; 3] {
    v.sort_by(f64::total_cmp);
    [0.5, 0.05, 0.95].map(|p| v[((v.len() - 1) as f64 * p).round() as usize])
}

/// Nanoseconds per call over 201 samples of 200 calls, after a warm-up.
fn time(mut f: impl FnMut()) -> [f64; 3] {
    for _ in 0..2000 {
        f();
    }
    quantiles(
        (0..201)
            .map(|_| {
                let t = Instant::now();
                for _ in 0..200 {
                    f();
                }
                t.elapsed().as_nanos() as f64 / 200.0
            })
            .collect(),
    )
}

fn row(name: &str, threads: usize, [med, lo, hi]: [f64; 3]) {
    println!("{name}\t{threads}\t{med:.0}\t{lo:.0}\t{hi:.0}");
}

fn fork(exec: Exec<'_>, threads: usize) {
    exec.fork(threads, |i, _| {
        black_box(i);
    });
}

fn scope(mut exec: Exec<'_>) {
    exec.team(|t| {
        t.run(|i, _| {
            black_box(i);
        })
    })
    .unwrap();
}

/// One operation that splits the budget into `layout`, each group running one
/// parallel section of its own.
fn split(exec: Exec<'_>, layout: &[usize], slots: &mut [usize]) {
    exec.fork_sized_slots(layout, &mut slots[..layout.len()], |_, slot, group| {
        *slot = group.budget().get();
        fork(group, *slot);
    })
    .unwrap();
}

fn layouts(threads: usize) -> Vec<Vec<usize>> {
    let unit = threads / 4;
    vec![
        vec![unit; 4],
        vec![2 * unit; 2],
        if unit > 1 {
            vec![2 * unit, unit, unit / 2, unit / 2]
        } else {
            vec![2, 1, 1]
        },
        vec![threads],
    ]
}

fn entry(threads: usize) {
    let mut team = team(threads);
    {
        let mut kept = team.exec(threads);
        row(
            "fork_kept",
            threads,
            time(|| fork(kept.reborrow(), threads)),
        );
        row("team_kept", threads, time(|| scope(kept.reborrow())));
    }
    row(
        "fork_new",
        threads,
        time(|| fork(team.exec(threads), threads)),
    );
    row("fork_new_mut", threads, {
        let team = &mut team;
        time(|| fork(team.exec_mut(threads), threads))
    });
    row("team_new", threads, time(|| scope(team.exec(threads))));
    row(
        "token_only",
        threads,
        time(|| drop(black_box(team.exec(threads)))),
    );
}

fn splits(threads: usize) {
    let team = team(threads);
    let all = layouts(threads);
    let mut slots = vec![0; threads];
    for layout in &all {
        let name = format!("{layout:?}").replace(' ', "");
        {
            let mut kept = team.exec(threads);
            let t = time(|| split(kept.reborrow(), layout, &mut slots));
            row(&format!("split_kept{name}"), threads, t);
        }
        let t = time(|| split(team.exec(threads), layout, &mut slots));
        row(&format!("split_new{name}"), threads, t);
    }
    let mut at = 0;
    let t = time(|| {
        split(team.exec(threads), &all[at % all.len()], &mut slots);
        at += 1;
    });
    row("split_new_in_turn", threads, t);
}

/// `ops` operations of one kind on one team, for a system-call counter.
fn count(threads: usize, what: &str, ops: usize) {
    if what == "create" {
        for _ in 0..ops {
            drop(team(threads));
        }
        return;
    }
    let team = team(threads);
    let all = layouts(threads.max(4));
    let mut slots = vec![0; threads];
    let mut kept = (what == "kept").then(|| team.exec(threads));
    for i in 0..ops {
        match what {
            "kept" => fork(kept.as_mut().unwrap().reborrow(), threads),
            "new" => fork(team.exec(threads), threads),
            "team" => scope(team.exec(threads)),
            "split" => split(team.exec(threads), &all[i % all.len()], &mut slots),
            "external" => {
                team.exec(threads)
                    .external(|_| std::thread::sleep(Duration::from_micros(200)));
                fork(team.exec(threads), threads);
            }
            other => panic!("unknown operation {other}"),
        }
    }
}

/// `c = a b` for the rows `first..first + c.len() / n` (row major, blocked).
fn gemm_rows(n: usize, a: &[f64], b: &[f64], c: &mut [f64], first: usize) {
    const BLOCK: usize = 64;
    c.fill(0.0);
    for kb in (0..n).step_by(BLOCK) {
        for jb in (0..n).step_by(BLOCK) {
            let je = (jb + BLOCK).min(n);
            for (i, row) in c.chunks_exact_mut(n).enumerate() {
                let a = &a[(first + i) * n..][..n];
                for (k, &x) in a.iter().enumerate().take((kb + BLOCK).min(n)).skip(kb) {
                    let b = &b[k * n + jb..k * n + je];
                    for (y, &z) in row[jb..je].iter_mut().zip(b) {
                        *y += x * z;
                    }
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn cpu() -> i32 {
    // SAFETY: no arguments; -1 on failure.
    unsafe { libc::sched_getcpu() }
}

#[cfg(not(target_os = "linux"))]
fn cpu() -> i32 {
    -1
}

/// A fresh token per GEMM; `gap` of sleep before each call. Reports the calls in
/// which the leader ended on another CPU than it began on.
fn gemm(threads: usize, gap: Duration, largest: usize) {
    let team = team(threads);
    let mut n = 64;
    while n <= largest {
        let a: Vec<f64> = (0..n * n).map(|i| (i % 17) as f64 * 0.25).collect();
        let b: Vec<f64> = (0..n * n).map(|i| (i % 13) as f64 * 0.5).collect();
        let mut c = vec![0.0; n * n];
        let calls = match n {
            0..=128 => 401,
            129..=256 => 201,
            257..=512 => 61,
            513..=1024 => 21,
            _ => 9,
        };
        let moved = AtomicUsize::new(0);
        let mut once = || {
            if !gap.is_zero() {
                std::thread::sleep(gap);
            }
            let share = n.div_ceil(threads);
            let mut parts: Vec<&mut [f64]> = c.chunks_mut(share * n).collect();
            let t = Instant::now();
            team.exec(threads)
                .fork_sized_slots(&vec![1; threads], &mut parts, |k, part, _| {
                    let before = cpu();
                    gemm_rows(n, &a, &b, part, k * share);
                    if k == 0 && cpu() != before {
                        moved.fetch_add(1, Relaxed);
                    }
                })
                .unwrap();
            t.elapsed().as_nanos() as f64 / 1000.0
        };
        once();
        let [med, lo, hi] = quantiles((0..calls).map(|_| once()).collect());
        black_box(&c);
        let gap = gap.as_millis();
        println!(
            "gemm_{n}_gap{gap}ms\t{threads}\t{med:.1}\t{lo:.1}\t{hi:.1}\t{}",
            moved.into_inner()
        );
        n *= 2;
    }
}

/// A scope after a `gap` of sleep whose sections widen (2, 4, .. `threads`
/// participants, about 20 us of work each, 10 us by the leader before each): the
/// opening of a blocked factorization on members that may have gone to sleep.
fn open(threads: usize, gap: Duration) {
    fn work(us: u64) {
        let t = Instant::now();
        while t.elapsed() < Duration::from_micros(us) {
            std::hint::spin_loop();
        }
    }
    let team = team(threads);
    let once = || {
        if !gap.is_zero() {
            std::thread::sleep(gap);
        }
        let t = Instant::now();
        team.exec(threads)
            .team(|mut scope| {
                let mut width = 2;
                while width <= threads {
                    work(10);
                    scope
                        .reborrow()
                        .split(&[width], |_, child| child.run(|_, _| work(20)))
                        .unwrap();
                    width *= 2;
                }
            })
            .unwrap();
        t.elapsed().as_nanos() as f64
    };
    for _ in 0..20 {
        once();
    }
    row(
        &format!("open_gap{}ms", gap.as_millis()),
        threads,
        quantiles((0..401).map(|_| once()).collect()),
    );
}

/// A call into a foreign library with a fresh token each, the library doing nothing:
/// `Exec::external` lends the members to the pool, `TeamExec::external` only widens
/// the leader. Alone, and followed by a section of the team.
fn external(threads: usize) {
    let team = team(threads);
    let lend = || {
        black_box(team.exec(threads).external(|n| n.get()));
    };
    let widen = || {
        team.exec(threads)
            .team(|mut scope| scope.external(|| ()))
            .unwrap()
    };
    row("external_only", threads, time(lend));
    row(
        "external_then_fork",
        threads,
        time(|| {
            lend();
            fork(team.exec(threads), threads);
        }),
    );
    row("team_external_only", threads, time(widen));
}

fn main() {
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| a != "--bench")
        .collect();
    let num = |i: usize, default: usize| args.get(i).map_or(default, |a| a.parse().unwrap());
    let threads = num(1, 4);
    match args.first().map(String::as_str) {
        Some("entry") => entry(threads),
        Some("split") => splits(threads),
        Some("gemm") => gemm(
            threads,
            Duration::from_millis(num(2, 0) as u64),
            num(3, 2048),
        ),
        Some("external") => external(threads),
        Some("open") => open(threads, Duration::from_millis(num(2, 20) as u64)),
        Some("count") => count(threads, args.get(2).map_or("new", |s| s), num(3, 1000)),
        None => {
            entry(threads);
            splits(threads);
        }
        Some(other) => panic!("unknown mode {other}; see the head of this file"),
    }
}
