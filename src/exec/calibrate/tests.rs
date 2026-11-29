//! Calibration contracts (threadteam-rs#92) on a scripted clock: every outcome
//! is decided by the sampler, never by the wall clock, except the one smoke
//! test, which accepts any outcome.

use super::{tree_section, tree_shares, Sampler, Shape, K, LOAD_NS};
use crate::cost::{pays_at, width_for_by, DispatchCosts, DispatchKind, SplitCost, WidthCosts};
use crate::error::CalibrationError;
use crate::team::TeamExec;
use crate::{Exec, Pool};
use core::num::NonZeroUsize;
use core::time::Duration;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Far above what any ladder of these pools needs.
const BUDGET: Duration = Duration::from_secs(60);
const ESTIMATES: [Duration; 5] = [
    Duration::from_micros(1),
    Duration::from_micros(5),
    Duration::from_micros(20),
    Duration::from_micros(100),
    Duration::from_millis(1),
];

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn ns(n: i64) -> Duration {
    Duration::from_nanos(n as u64)
}

fn pool(threads: usize) -> Pool {
    Pool::builder()
        .threads(threads)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap()
}

/// The default team row in integer nanoseconds at `w`.
fn default_ns(w: usize) -> i64 {
    DispatchCosts::host_default()
        .cost(DispatchKind::Team, nz(w))
        .as_nanos() as i64
}

/// Twice the default row: accepted, and different from it.
fn twice(w: usize) -> i64 {
    2 * default_ns(w)
}

/// Sections that cost `LOAD_NS + overhead(width)` each, on a clock that stands
/// still unless `exhaust_at` names a width, whose first batch moves it past
/// every budget.
struct Scripted<F> {
    overhead: F,
    exhaust_at: Option<usize>,
    batches: usize,
    clock: Duration,
}

fn scripted<F: Fn(usize) -> i64>(overhead: F) -> Scripted<F> {
    Scripted {
        overhead,
        exhaust_at: None,
        batches: 0,
        clock: Duration::ZERO,
    }
}

impl<F: Fn(usize) -> i64> Sampler for Scripted<F> {
    fn elapsed(&self) -> Duration {
        self.clock
    }

    fn batch(
        &mut self,
        _token: &mut Exec<'_>,
        _shape: Shape,
        width: NonZeroUsize,
        iters: u32,
    ) -> Duration {
        self.batches += 1;
        if self.exhaust_at == Some(width.get()) {
            self.clock = Duration::MAX;
        }
        let per = (LOAD_NS as i64 + (self.overhead)(width.get())).max(0) as u64;
        Duration::from_nanos(per * u64::from(iters))
    }
}

/// The row a token of `size` slots measured at `overhead` installs.
fn row_of(size: usize, overhead: impl Fn(usize) -> i64) -> WidthCosts {
    let anchors: Vec<_> = [2, 4, 6]
        .into_iter()
        .filter(|&w| w < size)
        .chain([size])
        .map(|w| (w, ns(overhead(w))))
        .collect();
    WidthCosts::from_anchors(&anchors).unwrap()
}

/// Every reader of one token answers from `row`: the cost, `pays` and
/// `width_for` equal `pays_at` / `width_for_by` over `row.at`.
fn reads_row(
    row: &WidthCosts,
    size: usize,
    cost: &dyn Fn(NonZeroUsize) -> Duration,
    pays: &dyn Fn(Duration, u32, NonZeroUsize) -> bool,
    width_for: &dyn Fn(Duration, u32) -> NonZeroUsize,
) {
    let at = |k: NonZeroUsize| {
        let k = k.min(nz(size));
        if k.get() < 2 {
            Duration::MAX
        } else {
            row.at(k)
        }
    };
    for w in (1..=size + 2).map(nz) {
        assert_eq!(cost(w), at(w), "width {w}");
        for est in ESTIMATES {
            assert_eq!(pays(est, 1, w), pays_at(est, 1, at(w)), "{est:?} at {w}");
        }
    }
    for est in ESTIMATES {
        for sections in [1, 2] {
            assert_eq!(
                width_for(est, sections),
                width_for_by(est, sections, nz(size), at),
                "{est:?} x {sections}"
            );
        }
    }
}

fn team_reads_row(team: &TeamExec<'_>, row: &WidthCosts) {
    reads_row(
        row,
        team.size().get(),
        &|w| team.dispatch_cost(w),
        &|e, s, w| team.pays(e, s, w),
        &|e, s| team.width_for(e, s),
    );
    let split = SplitCost {
        estimate: Duration::from_micros(100),
        sections: 1,
        resident_bytes: 0,
    };
    assert_eq!(
        team.width_for_split(split),
        team.width_for(split.estimate, 1)
    );
}

fn exec_reads_row(exec: &Exec<'_>, row: &WidthCosts) {
    reads_row(
        row,
        exec.budget().get(),
        &|w| exec.dispatch_cost(w),
        &|e, s, w| exec.pays(e, s, w),
        &|e, s| exec.width_for(e, s),
    );
    let split = SplitCost {
        estimate: Duration::from_micros(100),
        sections: 1,
        resident_bytes: 0,
    };
    assert_eq!(
        exec.width_for_split(split),
        exec.width_for(split.estimate, 1)
    );
}

/// Test 1: a pool that is never calibrated prices from the class row.
#[test]
fn an_uncalibrated_pool_keeps_the_default_row() {
    let pool = pool(4);
    let default = DispatchCosts::host_default();
    assert_eq!(pool.dispatch_costs(), default);
    let mut exec = Exec::new(&pool, 4).unwrap();
    exec.team(|team| team_reads_row(&team, default.row(DispatchKind::Team)))
        .expect("idle pool");
}

/// Test 2 and the maintainer's case: after `Ok(row)` every reader answers from
/// `row`, a token that existed before the call included; the plain rows stay.
#[test]
fn an_installed_row_reaches_every_reader() {
    let default = DispatchCosts::host_default();

    // A plain token minted before the call, calibrated through another token.
    let pool = pool(4);
    let mut earlier = Exec::new(&pool, 4).unwrap();
    let plain_before = earlier.dispatch_cost(nz(4));
    let row = Exec::new(&pool, 4)
        .unwrap()
        .calibrate_by(BUDGET, &mut scripted(twice))
        .unwrap();
    assert_eq!(row, row_of(4, twice));
    assert_ne!(row, *default.row(DispatchKind::Team));
    assert_eq!(pool.dispatch_costs(), default.with(DispatchKind::Team, row));
    assert_eq!(
        earlier.dispatch_cost(nz(4)),
        plain_before,
        "plain row moved"
    );
    earlier
        .team(|team| {
            assert_eq!(team.dispatch_costs(), pool.dispatch_costs());
            team_reads_row(&team, &row);
        })
        .expect("idle pool");

    // A team token minted before the call, calibrated through its reborrow.
    let team = pool_team(4);
    let mut token = team.exec(4);
    let row = token
        .reborrow()
        .calibrate_by(BUDGET, &mut scripted(twice))
        .unwrap();
    exec_reads_row(&token, &row);
    token
        .team(|t| team_reads_row(&t, &row))
        .expect("carried members");
    drop(token);
    exec_reads_row(&team.exec(4), &row);
    assert_eq!(
        team.pool().dispatch_costs(),
        default.with(DispatchKind::Team, row)
    );
}

fn pool_team(threads: usize) -> crate::Team {
    pool(threads)
        .into_team(threads)
        .unwrap_or_else(|_| panic!("idle pool"))
}

/// Test 3: `0 < measured <= K * default` at every width, first failure
/// reported, nothing installed on a rejection.
#[test]
fn the_rejection_boundary_is_k_times_the_default_row() {
    let pool = pool(4);
    let default = DispatchCosts::host_default();
    let limit = |w: usize| i64::from(K) * default_ns(w);
    let mut exec = Exec::new(&pool, 4).unwrap();
    let rejected = |width: usize, measured: i64| -> Result<WidthCosts, CalibrationError> {
        Err(CalibrationError::Rejected {
            width: nz(width),
            measured: ns(measured),
            limit: ns(limit(width)),
        })
    };

    let r = exec.calibrate_by(BUDGET, &mut scripted(|_| 0));
    assert_eq!(r, rejected(2, 0));
    let r = exec.calibrate_by(BUDGET, &mut scripted(|_| -5));
    assert_eq!(r, rejected(2, 0));
    // Over at the last width only: no partial row.
    let over_last = |w: usize| if w == 4 { limit(4) + 1 } else { limit(w) };
    let r = exec.calibrate_by(BUDGET, &mut scripted(over_last));
    assert_eq!(r, rejected(4, limit(4) + 1));
    assert_eq!(pool.dispatch_costs(), default);

    let r = exec.calibrate_by(BUDGET, &mut scripted(limit));
    assert_eq!(r, Ok(row_of(4, limit)));
}

/// Test 4: too small a budget runs nothing; a deadline mid-ladder installs
/// nothing; the reported minimum is enough.
#[test]
fn the_budget_bounds_the_call() {
    let pool = pool(4);
    let default = DispatchCosts::host_default();
    let mut exec = Exec::new(&pool, 4).unwrap();

    let mut s = scripted(|_| 100);
    let Err(CalibrationError::BudgetTooSmall { needed }) =
        exec.calibrate_by(Duration::ZERO, &mut s)
    else {
        panic!("a zero budget is too small");
    };
    assert!(needed > Duration::ZERO);
    let r = exec.calibrate_by(needed - Duration::from_nanos(1), &mut s);
    assert_eq!(r, Err(CalibrationError::BudgetTooSmall { needed }));
    assert_eq!(s.batches, 0, "a refused budget ran a section");

    let mut s = Scripted {
        exhaust_at: Some(4),
        ..scripted(|_| 100)
    };
    let r = exec.calibrate_by(BUDGET, &mut s);
    assert_eq!(r, Err(CalibrationError::BudgetExhausted { width: nz(4) }));
    assert_eq!(pool.dispatch_costs(), default);

    assert_eq!(
        exec.calibrate_by(needed, &mut scripted(|_| 100)),
        Ok(row_of(4, |_| 100))
    );
}

/// Test 5: one-shot; an owner's costs and a serial token are refused without
/// running anything or touching the table.
#[test]
fn calibration_is_one_shot_and_never_replaces_owner_costs() {
    let pool = pool(4);
    let row = Exec::new(&pool, 4)
        .unwrap()
        .calibrate_by(BUDGET, &mut scripted(twice))
        .unwrap();
    let mut s = scripted(|_| 100);
    let r = Exec::new(&pool, 4).unwrap().calibrate_by(BUDGET, &mut s);
    assert_eq!(r, Err(CalibrationError::AlreadyCalibrated));
    assert_eq!(s.batches, 0);
    assert_eq!(*pool.dispatch_costs().row(DispatchKind::Team), row);

    let owned = Pool::builder()
        .threads(4)
        .dispatch_costs(DispatchCosts::host_default())
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    let r = Exec::new(&owned, 4).unwrap().calibrate_by(BUDGET, &mut s);
    assert_eq!(r, Err(CalibrationError::ExplicitCosts));
    assert_eq!(owned.dispatch_costs(), DispatchCosts::host_default());

    let r = Exec::serial().calibrate_by(BUDGET, &mut s);
    assert_eq!(r, Err(CalibrationError::Serial));
    let fresh = self::pool(4);
    let r = Exec::new(&fresh, 1).unwrap().calibrate_by(BUDGET, &mut s);
    assert_eq!(r, Err(CalibrationError::Serial));
    assert_eq!(fresh.dispatch_costs(), DispatchCosts::host_default());
    assert_eq!(s.batches, 0);
}

/// `width_for(est, 1)` on a team of three priced at `D(2) = d2`, `D(3) = d3`.
fn answer(est: Duration, d2: Duration, d3: Duration) -> NonZeroUsize {
    width_for_by(est, 1, nz(3), |k| match k.get() {
        2 => d2,
        3 => d3,
        _ => Duration::MAX,
    })
}

/// Test 6: readers on other threads see the old row or the new one, never a
/// mix, and the new one once the install is published.
///
/// The new row flips the default row's `D(2)` / `D(3)` ordering, so that at
/// the chosen estimate the old row, the new row and a scan that read `D(2)`
/// from one row and `D(3)` from the other give different widths.
#[test]
fn readers_never_mix_the_rows() {
    let pool = pool(8);
    let default = DispatchCosts::host_default();
    let old = *default.row(DispatchKind::Team);
    let (a, b) = (
        old.at(nz(2)).as_nanos() as i64,
        old.at(nz(3)).as_nanos() as i64,
    );
    // Anchors at widths 2 and 4 (a budget-4 ladder), so D(3) interpolates.
    // D(2) <= D(3): D(2) = 2a and D(4) = 2 give D(3) = a + 1. D(2) > D(3):
    // D(2) = b and D(4) = 4a give D(3) = (b + 4a) / 2 > a. Both are within
    // (0, K * default].
    let flip = move |w: usize| match (a <= b, w) {
        (true, 2) => 2 * a,
        (true, _) => 2,
        (false, 2) => b,
        (false, _) => 4 * a,
    };
    let new = row_of(4, flip);
    let at = |row: &WidthCosts, k: usize| row.at(nz(k));
    let est = (1..=30 * a as u64)
        .map(Duration::from_nanos)
        .find(|&est| {
            let o = answer(est, at(&old, 2), at(&old, 3));
            let n = answer(est, at(&new, 2), at(&new, 3));
            let mixes = [
                answer(est, at(&old, 2), at(&new, 3)),
                answer(est, at(&new, 2), at(&old, 3)),
            ];
            o != n && mixes.iter().any(|&m| m != o && m != n)
        })
        .expect("an estimate where a mixed read answers neither row");
    let old_width = answer(est, at(&old, 2), at(&old, 3));
    let new_width = answer(est, at(&new, 2), at(&new, 3));
    assert_ne!(old_width, new_width);
    let installed = AtomicBool::new(false);
    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| {
                // Two members per reader and three for the calibration: 7 of 8.
                let mut exec = Exec::new(&pool, 3).unwrap();
                exec.team(|team| {
                    let mut after = 0;
                    while after < 1000 {
                        let done = installed.load(Ordering::Acquire);
                        let (c, w, costs) = (
                            team.dispatch_cost(nz(3)),
                            team.width_for(est, 1),
                            pool.dispatch_costs(),
                        );
                        if done {
                            after += 1;
                            assert_eq!(c, new.at(nz(3)));
                            assert_eq!(w, new_width);
                            assert_eq!(costs, default.with(DispatchKind::Team, new));
                        } else {
                            assert!(c == old.at(nz(3)) || c == new.at(nz(3)));
                            assert!(w == old_width || w == new_width, "mixed width {w}");
                            assert!(
                                costs == default || costs == default.with(DispatchKind::Team, new)
                            );
                        }
                    }
                })
                .expect("idle pool");
            });
        }
        let r = Exec::new(&pool, 4)
            .unwrap()
            .calibrate_by(BUDGET, &mut scripted(flip));
        installed.store(true, Ordering::Release);
        assert_eq!(r, Ok(new));
    });
}

struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Only the thread that opted in is counted: the other unit tests run
    /// concurrently and allocate.
    static COUNT_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

// SAFETY: forwards every call to `System` unchanged; the counter is a side
// effect that does not touch the memory.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if COUNT_HERE.try_with(|c| c.get()).unwrap_or(false) {
            ALLOCS.fetch_add(1, Ordering::SeqCst);
        }
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
}

#[global_allocator]
static A: Counting = Counting;

/// Allocations `f` makes on this thread.
fn allocations(f: impl FnOnce()) -> usize {
    COUNT_HERE.with(|c| c.set(true));
    let before = ALLOCS.load(Ordering::SeqCst);
    f();
    let after = ALLOCS.load(Ordering::SeqCst);
    COUNT_HERE.with(|c| c.set(false));
    after - before
}

/// Test 7: the readers allocate nothing once a row is installed.
#[test]
fn reads_after_an_install_do_not_allocate() {
    let team = pool_team(4);
    let mut token = team.exec(4);
    token
        .reborrow()
        .calibrate_by(BUDGET, &mut scripted(twice))
        .unwrap();
    let split = SplitCost {
        estimate: Duration::from_micros(100),
        sections: 1,
        resident_bytes: 1 << 20,
    };
    let reads = |exec: &Exec<'_>| {
        let mut acc = 0usize;
        for i in 0..1000u64 {
            let est = Duration::from_nanos(i * 100);
            acc += exec.width_for(est, 1).get();
            acc += exec.width_for_split(split).get();
            acc += usize::from(exec.pays(est, 2, nz(4)));
            acc += usize::from(exec.dispatch_cost(nz(3)) > Duration::ZERO);
            acc += usize::from(team.pool().dispatch_costs() == DispatchCosts::host_default());
        }
        acc
    };
    let _ = reads(&token); // warm anything lazy
    let n = allocations(|| {
        std::hint::black_box(reads(&token));
    });
    assert_eq!(n, 0, "token reads");
    token
        .team(|t| {
            let n = allocations(|| {
                for i in 0..1000u64 {
                    let est = Duration::from_nanos(i * 100);
                    let _ = t.width_for(est, 1);
                    let _ = t.width_for_split(split);
                    let _ = t.pays(est, 2, nz(4));
                    let _ = t.dispatch_cost(nz(3));
                    let _ = t.dispatch_costs();
                }
            });
            assert_eq!(n, 0, "team reads");
        })
        .expect("carried members");
}

/// Test 8: the wall clock, any outcome; only the install invariant is checked,
/// from a plain token and from a team token.
#[test]
fn a_real_calibration_installs_what_it_returns_or_nothing() {
    let default = DispatchCosts::host_default();
    let installs = |pool: &Pool, r: Result<WidthCosts, CalibrationError>| match r {
        Ok(row) => assert_eq!(pool.dispatch_costs(), default.with(DispatchKind::Team, row)),
        Err(_) => assert_eq!(pool.dispatch_costs(), default),
    };
    let pool = pool(4);
    let r = Exec::new(&pool, 4)
        .unwrap()
        .calibrate_dispatch_costs(Duration::from_millis(300));
    installs(&pool, r);
    let team = pool_team(4);
    let r = team
        .exec(4)
        .calibrate_dispatch_costs(Duration::from_millis(300));
    installs(team.pool(), r);
}

/// Sections of `shape` at `width` that cost `LOAD_NS + overhead(shape, width,
/// k)` each in the `k`-th batch of that shape and width (the warm-up is
/// `k = 0`), on a clock that stands still unless `exhaust_at` names a shape and
/// width, whose first batch moves it past every budget.
struct Shaped<F> {
    overhead: F,
    exhaust_at: Option<(Shape, usize)>,
    /// Every batch run, in order.
    ran: Vec<(Shape, usize)>,
    clock: Duration,
}

fn shaped<F: Fn(Shape, usize, usize) -> i64>(overhead: F) -> Shaped<F> {
    Shaped {
        overhead,
        exhaust_at: None,
        ran: Vec::new(),
        clock: Duration::ZERO,
    }
}

impl<F: Fn(Shape, usize, usize) -> i64> Sampler for Shaped<F> {
    fn elapsed(&self) -> Duration {
        self.clock
    }

    fn batch(
        &mut self,
        _token: &mut Exec<'_>,
        shape: Shape,
        width: NonZeroUsize,
        iters: u32,
    ) -> Duration {
        let key = (shape, width.get());
        let k = self.ran.iter().filter(|&&r| r == key).count();
        self.ran.push(key);
        if self.exhaust_at == Some(key) {
            self.clock = Duration::MAX;
        }
        let per = (LOAD_NS as i64 + (self.overhead)(shape, width.get(), k)).max(0) as u64;
        Duration::from_nanos(per * u64::from(iters))
    }
}

/// The timed batches in run order: smallest 10, middle 50 above the base.
const SPREAD: [i64; 9] = [50, 10, 90, 30, 70, 20, 80, 40, 60];

fn base(shape: Shape, w: usize) -> i64 {
    match shape {
        Shape::Flat => 1000 * w as i64,
        Shape::Tree => 3000 * w as i64,
    }
}

/// Batch `k` of a (shape, width): a slow warm-up, then [`SPREAD`] above the base.
fn spread(shape: Shape, w: usize, k: usize) -> i64 {
    base(shape, w) + if k == 0 { 1_000_000 } else { SPREAD[k - 1] }
}

fn widths(ws: &[usize]) -> Vec<NonZeroUsize> {
    ws.iter().map(|&w| nz(w)).collect()
}

/// The estimate is the smallest timed batch and the diagnostic the middle one,
/// for both shapes; points come back in request order.
#[test]
fn a_profile_reports_the_minimum_and_the_median_in_request_order() {
    let pool = pool(4);
    let mut exec = Exec::new(&pool, 4).unwrap();
    let profile = exec
        .profile_by(&widths(&[2, 3, 4]), BUDGET, &mut shaped(spread))
        .unwrap();
    let sample = |shape, w| super::DispatchSample {
        min: ns(base(shape, w) + 10),
        median: ns(base(shape, w) + 50),
    };
    let expected: Vec<_> = [2, 3, 4]
        .into_iter()
        .map(|w| super::DispatchPoint {
            width: nz(w),
            flat: sample(Shape::Flat, w),
            tree: sample(Shape::Tree, w),
        })
        .collect();
    assert_eq!(profile.points(), &expected[..]);

    let mut s = shaped(spread);
    let empty = exec.profile_by(&[], BUDGET, &mut s).unwrap();
    assert!(empty.points().is_empty());
    assert!(s.ran.is_empty(), "an empty profile ran a batch");
}

/// Widths outside `2..=budget` or out of order are refused before any batch.
#[test]
fn a_profile_refuses_invalid_widths() {
    let pool = pool(4);
    let mut exec = Exec::new(&pool, 4).unwrap();
    let mut s = shaped(spread);
    for (ws, width) in [(&[1, 2][..], 1), (&[2, 5], 5), (&[2, 2], 2), (&[4, 2], 2)] {
        let r = exec.profile_by(&widths(ws), BUDGET, &mut s);
        assert_eq!(
            r,
            Err(CalibrationError::InvalidWidth { width: nz(width) }),
            "{ws:?}"
        );
    }
    assert!(s.ran.is_empty());
}

/// Serial tokens, too small a budget and a deadline mid-profile: the errors of
/// the calibration, with the minimum taken over both shapes.
#[test]
fn a_profile_is_bounded_by_its_budget() {
    let pool = pool(4);
    let mut exec = Exec::new(&pool, 4).unwrap();
    let mut s = shaped(spread);
    let two = widths(&[2]);
    assert_eq!(
        Exec::serial().profile_by(&two, BUDGET, &mut s),
        Err(CalibrationError::Serial)
    );
    assert_eq!(
        Exec::new(&pool, 1)
            .unwrap()
            .profile_by(&two, BUDGET, &mut s),
        Err(CalibrationError::Serial)
    );

    // The calibration's ladder of a budget-4 token is [2, 4]: a profile of
    // both shapes there needs twice its minimum.
    let Err(CalibrationError::BudgetTooSmall { needed: ladder }) = Exec::new(&self::pool(4), 4)
        .unwrap()
        .calibrate_by(Duration::ZERO, &mut scripted(|_| 100))
    else {
        panic!("a zero budget is too small");
    };
    let ws = widths(&[2, 4]);
    let needed = 2 * ladder;
    let r = exec.profile_by(&ws, needed - Duration::from_nanos(1), &mut s);
    assert_eq!(r, Err(CalibrationError::BudgetTooSmall { needed }));
    assert!(s.ran.is_empty(), "a refused profile ran a batch");
    assert!(exec.profile_by(&ws, needed, &mut s).is_ok());

    for (shape, width) in [(Shape::Flat, 2), (Shape::Tree, 4)] {
        let mut s = Shaped {
            exhaust_at: Some((shape, width)),
            ..shaped(spread)
        };
        let r = exec.profile_by(&ws, BUDGET, &mut s);
        assert_eq!(
            r,
            Err(CalibrationError::BudgetExhausted { width: nz(width) })
        );
        assert_eq!(s.ran.last(), Some(&(shape, width)), "{shape:?} {width}");
    }
}

/// A profile installs nothing, and runs after a calibration and on a pool with
/// an owner's costs.
#[test]
fn a_profile_installs_nothing() {
    let ws = widths(&[2, 4]);
    let pool = pool(4);
    let mut exec = Exec::new(&pool, 4).unwrap();
    exec.profile_by(&ws, BUDGET, &mut shaped(spread)).unwrap();
    assert_eq!(pool.dispatch_costs(), DispatchCosts::host_default());

    let row = exec.calibrate_by(BUDGET, &mut scripted(twice)).unwrap();
    let calibrated = pool.dispatch_costs();
    assert_eq!(*calibrated.row(DispatchKind::Team), row);
    exec.profile_by(&ws, BUDGET, &mut shaped(spread)).unwrap();
    assert_eq!(pool.dispatch_costs(), calibrated);

    let owner = DispatchCosts::host_default().with(DispatchKind::Team, row);
    let owned = Pool::builder()
        .threads(4)
        .dispatch_costs(owner)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    Exec::new(&owned, 4)
        .unwrap()
        .profile_by(&ws, BUDGET, &mut shaped(spread))
        .unwrap();
    assert_eq!(owned.dispatch_costs(), owner);
}

/// The slots of every leaf of a tree of `leaves` leaves over `slots` slots.
fn leaf_slots(slots: usize, leaves: usize, out: &mut Vec<usize>) {
    if leaves == 1 {
        out.push(slots);
        return;
    }
    for (s, t) in tree_shares(slots, leaves) {
        leaf_slots(s, t, out);
    }
}

#[test]
fn tree_shares_split_leaves_in_half_and_slots_in_proportion() {
    assert_eq!(tree_shares(6, 3), [(2, 1), (4, 2)]);
    assert_eq!(tree_shares(96, 96), [(48, 48), (48, 48)]);
    assert_eq!(tree_shares(5, 2), [(3, 1), (2, 1)]);
    assert_eq!(tree_shares(7, 4), [(4, 2), (3, 2)]);
    for slots in 1..=40 {
        for leaves in 1..=slots {
            let mut out = Vec::new();
            leaf_slots(slots, leaves, &mut out);
            assert_eq!(out.len(), leaves);
            assert_eq!(out.iter().sum::<usize>(), slots, "{slots} / {leaves}");
            let fair = slots / leaves;
            assert!(
                out.iter().all(|&s| s >= 1 && (s == fair || s == fair + 1)),
                "{slots} / {leaves}: {out:?}"
            );
        }
    }
}

/// The wall clock, any outcome; every tree section runs exactly its leaves,
/// on a plain token and on a team token.
#[test]
fn a_real_profile_measures_both_shapes_or_reports_why_not() {
    let pool = pool(4);
    let ws = widths(&[2, 4]);
    match Exec::new(&pool, 4)
        .unwrap()
        .profile_dispatch_costs(&ws, Duration::from_millis(300))
    {
        Ok(profile) => {
            let measured: Vec<_> = profile.points().iter().map(|p| p.width).collect();
            assert_eq!(measured, ws);
            for p in profile.points() {
                assert!(p.flat.min <= p.flat.median && p.tree.min <= p.tree.median);
            }
        }
        Err(e) => assert!(
            matches!(
                e,
                CalibrationError::BudgetExhausted { .. } | CalibrationError::TeamUnavailable
            ),
            "{e:?}"
        ),
    }
    assert_eq!(pool.dispatch_costs(), DispatchCosts::host_default());

    let team = pool_team(4);
    for mut token in [Exec::new(&pool, 4).unwrap(), team.exec(4)] {
        for q in 1..=4 {
            let leaves = AtomicUsize::new(0);
            tree_section(token.reborrow(), q, &|| {
                leaves.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(leaves.load(Ordering::Relaxed), q);
        }
    }
}
