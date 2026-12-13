//! Latency of an empty `Exec::fork` at widths 1, 2, 4 and 8, on a team that
//! oversubscribes the CPUs (twice as many participants as CPUs), and on two
//! teams that are not oversubscribed one by one but are together
//! (threadteam-rs#9, #13).
//!
//! `cargo bench --bench fork_latency` prints one line per row, each with the
//! host name, the number of CPUs the process may use and the UTC date, so a
//! number is never read without its host and thread count. A row is the median
//! over 7 batches of about 100 ms each of the mean nanoseconds per fork.
//!
//! Rows:
//! * `held w`: a `Team` of width `w` held across calls; one empty `fork(w)`
//!   per call on its token (the steady-state dispatch and join).
//! * `plain w`: an `Exec` of budget `w` on a held pool; every fork reserves
//!   its members, dispatches and releases them (acquisition per call).
//! * `held 2x`: a held `Team` of width `2 * nproc` on a pool of that width.
//! * `two teams`: two threads, each holding a team of `2 * nproc / 3` and
//!   forking at the same time (`4/3 * nproc` participants in the process);
//!   the median of the two threads' medians.

use std::hint::black_box;
use std::time::{Duration, Instant};
use threadteam::{Exec, Pool};

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Median over 7 batches of about 100 ms of the mean nanoseconds per call.
fn per_call_ns(mut f: impl FnMut()) -> f64 {
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_millis(50) {
        f();
    }
    median(
        (0..7)
            .map(|_| {
                let t = Instant::now();
                let mut n = 0u64;
                while t.elapsed() < Duration::from_millis(100) {
                    f();
                    n += 1;
                }
                t.elapsed().as_nanos() as f64 / n as f64
            })
            .collect(),
    )
}

fn host() -> String {
    let mut buf = [0u8; 256];
    // SAFETY: `buf` is writable for its length.
    unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) };
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

fn date() -> String {
    // SAFETY: plain libc calls on stack values.
    unsafe {
        let t = libc::time(core::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        libc::gmtime_r(&t, &mut tm);
        format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}Z",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min
        )
    }
}

fn pool(w: usize) -> Pool {
    Pool::builder()
        .threads(w)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap()
}

/// Empty forks on a held team of width `w`.
fn held(w: usize) -> f64 {
    let team = pool(w).into_team(w).expect("team");
    let mut tok = team.exec(w);
    per_call_ns(|| {
        tok.reborrow().fork(w, |_, _| black_box(()));
    })
}

/// Empty forks on a plain token of budget `w` (members reserved per fork).
fn plain(w: usize) -> f64 {
    let p = pool(w);
    let mut exec = Exec::new(&p, w).unwrap();
    per_call_ns(|| {
        exec.reborrow().fork(w, |_, _| black_box(()));
    })
}

fn main() {
    let ncpu = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut load = [0f64; 3];
    // SAFETY: `load` has room for three values.
    unsafe { libc::getloadavg(load.as_mut_ptr(), 3) };
    let (h, d) = (host(), date());
    let line = |row: &str, threads: usize, ns: f64| {
        println!(
            "{h}  nproc={ncpu}  {d}  load={:.2}  {row:<12} threads={threads:<3} {ns:>12.0} ns",
            load[0]
        );
    };
    for w in [1usize, 2, 4, 8] {
        line(&format!("held {w}"), w, held(w));
    }
    for w in [2usize, 4, 8] {
        line(&format!("plain {w}"), w, plain(w));
    }
    let over = 2 * ncpu;
    line("held 2x", over, held(over));
    let half = (2 * ncpu / 3).max(2);
    let both = std::thread::scope(|s| {
        let a = s.spawn(|| held(half));
        let b = s.spawn(|| held(half));
        [a.join().unwrap(), b.join().unwrap()]
    });
    line("two teams", 2 * half, (both[0] + both[1]) / 2.0);
}
