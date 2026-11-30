//! Flat against tree-shaped team sections (threadteam-rs#98): one section of `q` empty leaves over
//! the whole team token, as one `fork_sized_slots` (the entry that picks the flat or two-level shape)
//! or as a balanced binary tree of two-way `fork_sized`, timed in three regimes:
//!
//! * gap `0`: hot, sections back to back;
//! * gap `N`: parked, `N` ms of sleep before each section (longer than the members' spin);
//! * gap `hN`: group heads hot, every other member parked. For `N` ms before each section the
//!   leader keeps dispatching a narrow `fork_sized` whose child leaders are exactly the members
//!   that head the groups of the two-level shape the pool's team row prices for `q` (the rule is
//!   recomputed here from `Pool::dispatch_costs`), so they spin while the others park; then the
//!   timed section. Only the `fork_sized_slots` form is timed (tree columns print 0); where the
//!   row prices `q` flat there are no heads and this is the parked regime.
//!
//! `PROBE_ROW=avx512` prices with the `x86_64-avx512` class row instead of the host's.
//!
//! Usage: `cargo bench --bench tree_flat_probe -- <threads> <gap_ms|hN> <samples> <q...>`; without
//! arguments, every core, hot, 50 samples, `q` in 2 4 8 16 32 48 64 96 up to the core count.
//! Prints `q,gap_ms,flat_min_ns,flat_median_ns,tree_min_ns,tree_median_ns`.

use std::num::NonZeroUsize;
use std::time::{Duration, Instant};
use threadteam::{DispatchCosts, DispatchKind, Exec, HostClass, Pool};

fn tree(token: Exec<'_>, leaves: usize) {
    if leaves <= 1 {
        return;
    }
    let s = token.budget().get();
    let l = leaves / 2;
    let ls = (s / leaves) * l + (s % leaves).min(l);
    let halves = [(ls, l), (s - ls, leaves - l)];
    token
        .fork_sized(&[halves[0].0, halves[1].0], |i, c| tree(c, halves[i].1))
        .unwrap();
}

/// The two-level fan-out the row prices for a section of `q` participants (0: flat).
fn fanout(costs: &DispatchCosts, q: usize) -> usize {
    let at = |w: usize| costs.cost(DispatchKind::Team, NonZeroUsize::new(w.max(1)).unwrap());
    let d = q - 1;
    let mut best = (at(q), 0);
    for f in 2..=d / 2 {
        let t = at(f + 1) + at(d.div_ceil(f));
        if t < best.0 {
            best = (t, f);
        }
    }
    best.1
}

/// Shares of a narrow `fork_sized` whose child leaders `k >= 1` are the members that lead the
/// groups of the wide section with `shares` and fan-out `f`: group heads are targets at positions
/// `k * base + min(k, r)` (child `pos + 1`), and child `c` of a `fork_sized` is led by the member
/// at the prefix sum of the shares before it.
fn head_shares(shares: &[usize], f: usize) -> Vec<usize> {
    let d = shares.len() - 1;
    let (base, r) = (d / f, d % f);
    let prefix = |c: usize| shares[..c].iter().sum::<usize>();
    let starts: Vec<usize> = (0..f).map(|k| prefix(k * base + k.min(r) + 1)).collect();
    let total: usize = shares.iter().sum();
    let mut out = vec![starts[0]];
    for w in starts.windows(2) {
        out.push(w[1] - w[0]);
    }
    out.push(total - starts[f - 1]);
    out
}

fn main() {
    // `cargo bench` passes `--bench`; the probe's own arguments follow `--`.
    let mut a: Vec<String> = std::env::args()
        .skip(1)
        .filter(|s| !s.starts_with("--"))
        .collect();
    if a.is_empty() {
        let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
        a = [cores.to_string(), "0".into(), "50".into()]
            .into_iter()
            .chain(["2", "4", "8", "16", "32", "48", "64", "96"].map(String::from))
            .collect();
    }
    let threads: usize = a[0].parse().unwrap();
    let gap = a[1].clone();
    let (heads_hot, gap_ms): (bool, u64) = match gap.strip_prefix('h') {
        Some(n) => (true, n.parse().unwrap()),
        None => (false, gap.parse().unwrap()),
    };
    let samples: usize = a[2].parse().unwrap();
    let qs: Vec<usize> = a[3..].iter().map(|s| s.parse().unwrap()).collect();
    let mut b = Pool::builder()
        .threads(threads)
        .acquire_timeout(Duration::from_secs(60));
    if std::env::var("PROBE_ROW").as_deref() == Ok("avx512") {
        b = b.dispatch_costs(DispatchCosts::for_class(HostClass::X86_64Avx512));
    }
    let pool = b.build().unwrap();
    let costs = pool.dispatch_costs();
    let team = pool.into_team(threads).expect("an idle pool");
    let mut exec = team.exec(threads);
    println!("q,gap_ms,flat_min_ns,flat_median_ns,tree_min_ns,tree_median_ns");
    for q in qs.into_iter().filter(|&q| q >= 2 && q <= threads) {
        let shares: Vec<usize> = (0..q)
            .map(|i| threads / q + usize::from(i < threads % q))
            .collect();
        let mut slots = vec![0u8; q];
        let (mut f, mut t) = (Vec::new(), Vec::new());
        let fo = fanout(&costs, q);
        let narrow = (heads_hot && fo > 0).then(|| head_shares(&shares, fo));
        // Warm-up of both shapes, not recorded.
        exec.reborrow()
            .fork_sized_slots(&shares, &mut slots, |_, s, _| *s = 1)
            .unwrap();
        tree(exec.reborrow(), q);
        let rounds = if heads_hot { samples } else { samples * 2 };
        for k in 0..rounds {
            if heads_hot {
                let until = Instant::now() + Duration::from_millis(gap_ms);
                match &narrow {
                    Some(n) => {
                        while Instant::now() < until {
                            exec.reborrow().fork_sized(n, |_, _| {}).unwrap();
                        }
                    }
                    None => std::thread::sleep(Duration::from_millis(gap_ms)),
                }
            } else if gap_ms > 0 {
                std::thread::sleep(Duration::from_millis(gap_ms));
            }
            let start = Instant::now();
            // Alternate the shapes so drift hits both equally.
            if heads_hot || k % 2 == 0 {
                exec.reborrow()
                    .fork_sized_slots(&shares, &mut slots, |_, s, _| *s = 1)
                    .unwrap();
                f.push(start.elapsed().as_nanos() as f64);
            } else {
                tree(exec.reborrow(), q);
                t.push(start.elapsed().as_nanos() as f64);
            }
        }
        f.sort_by(f64::total_cmp);
        t.sort_by(f64::total_cmp);
        let (t0, tm) = if t.is_empty() {
            (0.0, 0.0)
        } else {
            (t[0], t[t.len() / 2])
        };
        println!(
            "{q},{gap},{:.0},{:.0},{t0:.0},{tm:.0}",
            f[0],
            f[f.len() / 2]
        );
    }
}
