//! The two-level publish and join of a team section (forced with
//! `test_hooks::set_fanout`) gives every child the same index, budget and
//! slot as the flat one, and joins, re-raises panics and cancels barriers the
//! same way (feature `test-hooks`).
#![cfg(all(feature = "test-hooks", feature = "parallel"))]

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;
use threadteam::test_hooks;
use threadteam::{Pool, Team};

/// The fan-out override is process-global: one test at a time.
static SERIAL: Mutex<()> = Mutex::new(());

const W: usize = 12;

fn team() -> Team {
    Pool::builder()
        .threads(W)
        .acquire_timeout(Duration::from_secs(30))
        .build()
        .unwrap()
        .into_team(W)
        .expect("an idle pool")
}

/// Runs `f` with the fan-out forced to each of `fanouts`, then restores the
/// pool's own choice; returns `f`'s results in that order.
fn under<R>(fanouts: &[usize], mut f: impl FnMut() -> R) -> Vec<R> {
    let out = fanouts
        .iter()
        .map(|&k| {
            test_hooks::set_fanout(Some(k));
            f()
        })
        .collect();
    test_hooks::set_fanout(None);
    out
}

fn shares(q: usize) -> Vec<usize> {
    (0..q).map(|i| W / q + usize::from(i < W % q)).collect()
}

/// Every leaf of `fork_sized_slots`, and of a nested `fork_sized` inside each
/// child, sees the same index and budget and writes the same bits, flat or
/// two-level, for widths that are and are not powers of two.
#[test]
fn leaf_results_are_bit_identical_flat_and_two_level() {
    let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let team = team();
    let before = test_hooks::group_publishes();
    for q in [5, 7, 8, 11, 12] {
        let shares = shares(q);
        let runs = under(&[0, 2, 3, 5], || {
            let hits: Vec<AtomicUsize> = (0..q).map(|_| AtomicUsize::new(0)).collect();
            let mut slots = vec![(0u64, 0u64); q];
            team.exec(W)
                .fork_sized_slots(&shares, &mut slots, |i, slot, child| {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                    let b = child.budget().get();
                    let inner = AtomicUsize::new(0);
                    child
                        .fork_sized(&vec![1; b], |j, _| {
                            inner.fetch_add((j + 1) * (i + 1), Ordering::Relaxed);
                        })
                        .unwrap();
                    let x = ((i as f64) + 0.25).sin() * b as f64 / 3.0;
                    *slot = (x.to_bits(), inner.into_inner() as u64);
                })
                .unwrap();
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
            slots
        });
        for r in &runs[1..] {
            assert_eq!(r, &runs[0], "q = {q}");
        }
    }
    assert!(
        test_hooks::group_publishes() > before,
        "the two-level path never ran"
    );
}

/// A whole-team section (`run_with`) passes its barriers under both shapes.
#[test]
fn barriers_of_a_two_level_section_pass() {
    let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let team = team();
    let before = test_hooks::group_publishes();
    let runs = under(&[0, 3, 4], || {
        let seen: Vec<AtomicUsize> = (0..W).map(|_| AtomicUsize::new(0)).collect();
        team.exec(W)
            .team(|t| {
                t.run_with(|p| {
                    seen[p.index()].fetch_add(1, Ordering::Relaxed);
                    p.barrier().unwrap();
                    let total: usize = seen.iter().map(|s| s.load(Ordering::Relaxed)).sum();
                    assert_eq!(total, W, "a participant passed the barrier early");
                    p.barrier().unwrap();
                })
            })
            .unwrap();
        seen.iter()
            .map(|s| s.load(Ordering::Relaxed))
            .collect::<Vec<_>>()
    });
    assert!(runs.iter().all(|r| r == &vec![1; W]));
    assert!(
        test_hooks::group_publishes() > before,
        "two levels never ran"
    );
}

/// A panic in the leader's child, in a group head and in a group member
/// re-raises its payload after every other child finished, and the slots are
/// usable afterwards, flat and two-level alike. Child `c >= 1` runs on target
/// position `c - 1`; 11 targets in 3 groups are positions 0..4, 4..8 and
/// 8..11, headed by positions 0, 4 and 8, so child 5 is a head and child 6 a
/// member.
#[test]
fn a_panic_reaches_the_caller_after_every_child_finished() {
    let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let team = team();
    let q = 12;
    let shares = shares(q);
    for panicker in [0, 5, 6] {
        let before = test_hooks::group_publishes();
        let runs = under(&[0, 3], || {
            let finished = AtomicUsize::new(0);
            let mut slots = vec![0usize; q];
            let r = catch_unwind(AssertUnwindSafe(|| {
                team.exec(W)
                    .fork_sized_slots(&shares, &mut slots, |i, slot, _| {
                        if i == panicker {
                            panic!("child failed");
                        }
                        std::thread::sleep(Duration::from_millis(5));
                        *slot = i + 1;
                        finished.fetch_add(1, Ordering::SeqCst);
                    })
                    .unwrap();
            }));
            let payload = r.expect_err("panic must propagate");
            assert_eq!(*payload.downcast::<&str>().unwrap(), "child failed");
            assert_eq!(finished.load(Ordering::SeqCst), q - 1, "not joined first");
            slots[panicker] = usize::MAX;
            slots
        });
        assert_eq!(runs[0], runs[1], "panicker {panicker}");
        assert!(
            test_hooks::group_publishes() > before,
            "two levels never ran"
        );
    }
}

/// A panic in a group head (participant 5, target position 4) or member
/// (participant 6) cancels the barrier for every peer, which leaves with
/// `Cancelled` instead of waiting, as under the flat shape.
#[test]
fn a_panic_cancels_the_barrier_of_a_two_level_section() {
    let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let team = team();
    for panicker in [5, 6] {
        let before = test_hooks::group_publishes();
        let runs = under(&[0, 3], || {
            let cancelled = AtomicUsize::new(0);
            let r = catch_unwind(AssertUnwindSafe(|| {
                team.exec(W).team(|t| {
                    t.run_with(|p| {
                        if p.index() == panicker {
                            panic!("boom");
                        }
                        if p.barrier().is_err() {
                            cancelled.fetch_add(1, Ordering::SeqCst);
                        }
                    })
                })
            }));
            assert!(r.is_err());
            cancelled.into_inner()
        });
        assert_eq!(runs, vec![W - 1; 2], "panicker {panicker}");
        assert!(
            test_hooks::group_publishes() > before,
            "two levels never ran"
        );
    }
    // The team is usable afterwards.
    let mut n = vec![0u8; 4];
    team.exec(W)
        .fork_sized_slots(&[3, 3, 3, 3], &mut n, |_, s, _| *s = 1)
        .unwrap();
    assert_eq!(n, vec![1; 4]);
}

/// With a row that prices 12-wide sections two-level, hot members get the
/// two-level shape and parked ones the flat shape: each level would add an
/// OS wake latency that the flat section pays once.
#[test]
fn parked_group_heads_keep_a_section_flat() {
    use threadteam::{DispatchCosts, HostClass};
    let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    test_hooks::set_fanout(None);
    let section = |team: &Team| {
        let mut slots = vec![0u8; W];
        let before = test_hooks::group_publishes();
        team.exec(W)
            .fork_sized_slots(&[1; W], &mut slots, |_, s, _| *s = 1)
            .unwrap();
        assert_eq!(slots, vec![1; W]);
        test_hooks::group_publishes() - before
    };
    let team = |polls| {
        Pool::builder()
            .threads(W)
            .idle_spin(Duration::from_secs(5))
            .acquire_timeout(Duration::from_secs(30))
            .dispatch_costs(DispatchCosts::for_class(HostClass::X86_64Avx512))
            .spin_polls(polls)
            .build()
            .unwrap()
            .into_team(W)
            .expect("an idle pool")
    };
    // Members spin far longer than the sections are apart: never parked.
    // A scope with more participants than CPUs is oversubscribed and its spin
    // budget is throttled to THROTTLED_POLLS (100), so the members park between
    // sections there and the hot shape only exists when the host has W CPUs.
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    if cpus < W {
        eprintln!(
            "skipped hot shape: {cpus} CPUs < {W} (an oversubscribed scope throttles the spin)"
        );
    } else {
        let hot = team(u32::MAX);
        section(&hot);
        assert!(section(&hot) > 0, "hot members took the flat shape");
    }
    // Members park almost at once; wait until every member is asleep.
    let cold = team(1);
    section(&cold);
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while test_hooks::parked_members(cold.pool()) < W - 1 {
        assert!(std::time::Instant::now() < deadline, "members never parked");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(section(&cold), 0, "parked heads took the two-level shape");
}
