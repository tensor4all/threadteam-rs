//! threadteam-rs#123: `Team::exec_mut` takes no leader gate and defers the
//! root setup (pin owner, oversubscription probe, spin budget) to its first
//! multi-participant entry. The leadership work is counted per thread by the
//! test probes (`crate::probe`); every check runs on the calling thread, where
//! that work is done.

use crate::probe::{leadership_during, width_probes_during, Probe};
use crate::{DispatchCosts, Exec, Pool, SplitCost, Team, WidthCosts};
use core::num::NonZeroUsize;
use core::time::Duration;
use std::sync::atomic::{AtomicUsize, Ordering};

const KINDS: [Probe; 7] = [
    Probe::GateLock,
    Probe::ThreadId,
    Probe::Notify,
    Probe::OwnerAlloc,
    Probe::OwnerRelease,
    Probe::Oversubscribed,
    Probe::SpinBudget,
];

fn count(done: &[usize; 7], kind: Probe) -> usize {
    done[kind as usize]
}

fn team(width: usize) -> Team {
    Pool::builder()
        .threads(width)
        .idle_spin(Duration::ZERO)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(width)
        .expect("an idle pool")
}

fn n(k: usize) -> NonZeroUsize {
    NonZeroUsize::new(k).unwrap()
}

#[cfg(feature = "ledger")]
fn activations(exec: &Exec<'_>) -> Option<usize> {
    exec.ledger_root().map(crate::ledger::team_activations)
}

#[cfg(not(feature = "ledger"))]
fn activations(_: &Exec<'_>) -> Option<usize> {
    None
}

/// Everything a never-activated exclusive root may do: mint, price, reborrow,
/// narrow, run inline work and one task, refuse, and drop.
fn inline_life(team: &mut Team, budget: usize) -> Option<usize> {
    let hits = AtomicUsize::new(0);
    let mut exec = team.exec_mut(budget);
    let full = exec.budget().get();
    let wide = full > 1;
    let _ = exec.dispatch_cost(n(2));
    let _ = exec.pays(Duration::from_nanos(1), 1, n(2));
    assert!(!exec.may_pay(Duration::from_nanos(1), 1));
    assert_eq!(
        exec.width_for(Duration::from_nanos(1), 1),
        NonZeroUsize::MIN
    );
    let _ = exec.width_for(Duration::from_secs(1), 1); // a full scan prices only
    let _ = exec.width_for_split(SplitCost {
        estimate: Duration::from_secs(1),
        sections: 1,
        resident_bytes: 1 << 20,
    });
    assert!(exec.carries_team());
    assert!(exec.can_broadcast());
    assert_eq!(exec.places().len(), exec.budget().get());
    assert!(!exec.domains().is_empty());
    // Zero work and a refusal.
    exec.reborrow().fork(0, |_, _| unreachable!());
    exec.reborrow()
        .for_ranges(0, NonZeroUsize::MIN, |_| unreachable!());
    if wide {
        let budget = exec.budget().get();
        assert!(exec
            .reborrow()
            .fork_sized(&[budget, 1], |_, _| unreachable!())
            .is_err());
    }
    assert!(exec
        .reborrow()
        .fork_sized(&[0], |_, _| unreachable!())
        .is_err());
    // One task, inline: the child carries the whole budget and the team.
    exec.reborrow().fork(1, |_, child| {
        assert_eq!(child.budget().get(), full);
        assert!(child.carries_team());
        hits.fetch_add(1, Ordering::Relaxed);
    });
    exec.reborrow()
        .fork_sized(&[full], |_, child| {
            assert_eq!(child.budget().get(), full);
            hits.fetch_add(1, Ordering::Relaxed);
        })
        .unwrap();
    let mut slot = [0usize];
    exec.reborrow()
        .fork_sized_slots(&[full], &mut slot, |_, s, _| *s += 1)
        .unwrap();
    assert_eq!(slot[0], 1);
    // One range: a grain as large as the work.
    exec.reborrow().for_ranges(4, n(4), |r| {
        assert_eq!(r, 0..4);
        hits.fetch_add(1, Ordering::Relaxed);
    });
    // A narrowed reborrow of one participant: broadcast, external, team.
    exec.reborrow()
        .limit(NonZeroUsize::MIN)
        .broadcast(|i| assert_eq!(i, 0))
        .unwrap();
    let w = exec
        .reborrow()
        .limit(NonZeroUsize::MIN)
        .external(|w| w.get());
    assert_eq!(w, 1);
    exec.reborrow()
        .limit(NonZeroUsize::MIN)
        .team(|t| assert_eq!(t.size().get(), 1))
        .unwrap();
    // The root itself narrowed to one, then consumed inline.
    let mut one = exec.limit(NonZeroUsize::MIN);
    one.team(|t| assert_eq!(t.size().get(), 1)).unwrap();
    let act = activations(&one);
    one.fork(3, |_, _| {
        hits.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(hits.into_inner(), 6);
    act
}

/// The positive control, reproduced on the shared path: a reused team, one
/// section priced at 1 ns and one inline task still lock, read the thread id,
/// notify, allocate and release a pin owner, probe the mask and set the spin
/// budget (the premise of #123).
#[test]
fn a_shared_token_does_leadership_work_for_inline_use() {
    let team = team(4);
    let wide = team.size().get() > 1;
    for _ in 0..3 {
        let (_, done) = leadership_during(|| {
            let exec = team.exec(4);
            assert!(!exec.pays(Duration::from_nanos(1), 1, n(2)));
            exec.fork(1, |_, _| {});
        });
        assert_eq!(count(&done, Probe::GateLock), 2, "mint and drop");
        assert_eq!(count(&done, Probe::ThreadId), 1);
        assert_eq!(count(&done, Probe::Notify), 1);
        assert_eq!(count(&done, Probe::OwnerAlloc), usize::from(wide));
        assert_eq!(count(&done, Probe::OwnerRelease), 1);
        assert_eq!(count(&done, Probe::Oversubscribed), 1);
        assert_eq!(count(&done, Probe::SpinBudget), 1);
        let (_, done) = leadership_during(|| drop(team.try_exec(4).unwrap()));
        assert_eq!(count(&done, Probe::GateLock), 2);
    }
    #[cfg(feature = "ledger")]
    {
        let exec = team.exec(4);
        assert_eq!(activations(&exec), Some(1), "eager at mint");
    }
}

/// An exclusive root that never runs parallel work does no leadership work at
/// all, on 1, 2 and 8 slots, at every budget.
#[test]
fn an_exclusive_root_used_inline_does_no_leadership_work() {
    for width in [1, 2, 8] {
        let mut team = team(width);
        for budget in [1, 2, width, 64] {
            for _ in 0..2 {
                let (act, done) = leadership_during(|| inline_life(&mut team, budget));
                for kind in KINDS {
                    assert_eq!(
                        count(&done, kind),
                        0,
                        "{kind:?} on width {width}, budget {budget}"
                    );
                }
                if let Some(act) = act {
                    assert_eq!(act, 0, "never activated");
                }
            }
        }
        // The gate was never taken: shared tokens still mint and refuse as before.
        let exec = team.exec(width);
        assert_eq!(team.try_exec(1).unwrap_err(), crate::Refused::Busy);
        drop(exec);
        assert!(team.try_exec(1).is_ok());
    }
}

/// The budget clamps as `exec` clamps; the team's capability is that of a
/// shared token.
#[test]
fn an_exclusive_token_is_clamped_and_capable_like_a_shared_one() {
    let mut team = team(4);
    let size = team.size().get();
    for budget in [0, 1, 2, 3, 4, 5, 100] {
        let shared = {
            let exec = team.exec(budget);
            (exec.budget(), exec.places().len())
        };
        let exec = team.exec_mut(budget);
        assert_eq!((exec.budget(), exec.places().len()), shared);
        assert_eq!(exec.budget().get(), budget.clamp(1, size));
        assert!(exec.carries_team() && exec.can_broadcast());
    }
}

fn first_parallel_use(team: &mut Team, how: usize) -> (usize, Option<usize>) {
    let peak = AtomicUsize::new(0);
    let live = AtomicUsize::new(0);
    let task = || {
        let now = live.fetch_add(1, Ordering::SeqCst) + 1;
        peak.fetch_max(now, Ordering::SeqCst);
        std::thread::sleep(Duration::from_micros(200));
        live.fetch_sub(1, Ordering::SeqCst);
    };
    let mut exec = team.exec_mut(4);
    let budget = exec.budget().get();
    // An inline phase first: nothing is set up.
    exec.reborrow().fork(1, |_, _| task());
    match how {
        // A reborrow fans out.
        0 => exec.reborrow().fork(4, |_, _| task()),
        // A single inline child fans out later.
        1 => exec
            .reborrow()
            .fork(1, |_, child| child.fork(4, |_, _| task())),
        // A narrowed reborrow splits ranges.
        2 => exec
            .reborrow()
            .limit(n(2))
            .for_ranges(8, NonZeroUsize::MIN, |_| task()),
        // A wide broadcast.
        3 => exec.reborrow().broadcast(|_| task()).unwrap(),
        // A team handoff, faer-style.
        4 => exec.reborrow().team(|t| t.run(|_, _| task())).unwrap(),
        // Lending the members to an external library.
        5 => exec.reborrow().external(|_| task()),
        // A sized split of the root itself.
        _ => {
            let shares: Vec<usize> = (0..budget).map(|_| 1).collect();
            exec.reborrow().fork_sized(&shares, |_, _| task()).unwrap();
        }
    }
    // More phases and nested work on the same root: no second setup.
    exec.reborrow()
        .fork(2, |_, child| child.fork(2, |_, _| task()));
    exec.reborrow()
        .team(|t| {
            t.fork(2, |_, c| c.run(|_, _| task()));
        })
        .unwrap();
    exec.reborrow().for_ranges(16, n(2), |_| task());
    let act = activations(&exec);
    exec.fork(8, |_, _| task());
    assert!(
        peak.load(Ordering::SeqCst) <= budget,
        "peak live tasks within budget"
    );
    (budget, act)
}

/// The first parallel use, whichever token derived from the root makes it,
/// sets the root up once; later phases and nested work reuse it, and the drop
/// releases the one owner.
#[test]
fn an_exclusive_root_is_set_up_once_by_its_first_parallel_use() {
    for width in [1, 2, 8] {
        let mut team = team(width);
        for how in 0..7 {
            let ((budget, act), done) = leadership_during(|| first_parallel_use(&mut team, how));
            let wide = usize::from(budget > 1);
            assert_eq!(count(&done, Probe::GateLock), 0, "how {how}");
            assert_eq!(count(&done, Probe::ThreadId), 0);
            assert_eq!(count(&done, Probe::Notify), 0);
            assert_eq!(count(&done, Probe::OwnerAlloc), wide, "how {how}");
            assert_eq!(count(&done, Probe::OwnerRelease), wide, "how {how}");
            if let Some(act) = act {
                assert_eq!(act, wide, "one activation, how {how}, width {width}");
            }
        }
    }
}

/// A panic in a child of an exclusive root unwinds through its token; the team
/// and both kinds of token work afterwards.
#[test]
fn an_exclusive_root_recovers_from_a_panic() {
    let mut team = team(4);
    for wide in [1, 4] {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            team.exec_mut(4).fork(wide, |i, _| {
                if i == 0 {
                    panic!("boom");
                }
            });
        }));
        assert!(r.is_err());
        let hits = AtomicUsize::new(0);
        team.exec_mut(4).fork(4, |_, _| {
            hits.fetch_add(1, Ordering::Relaxed);
        });
        team.exec(4).fork(4, |_, _| {
            hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(hits.into_inner(), 8);
        assert!(team.try_exec(4).is_ok());
    }
}

/// The workspace of an exclusive token is the team's, before and after
/// activation; user-requested workspace calls work as on a shared token.
#[test]
fn an_exclusive_token_reserves_the_team_workspace() {
    use crate::WorkspaceReq;
    use core::alloc::Layout;
    let mut team = team(4);
    let req = WorkspaceReq {
        per_member: Layout::from_size_align(4096, 64).unwrap(),
        per_domain: None,
    };
    for budget in [1, 4] {
        let mut exec = team.exec_mut(budget);
        exec.team(|mut t| {
            let mut r = t.reserve(&req).unwrap();
            r.run_with(|_, ws| {
                assert_eq!(ws.member_scratch().len(), 4096);
            })
            .unwrap();
        })
        .unwrap();
        drop(exec);
        assert!(team.workspace_stats().entries >= 1);
    }
    team.clear_workspace();
    assert_eq!(team.workspace_stats().entries, 0);
}

/// An exclusive token moves to another thread with its borrow and sets the
/// root up there.
#[test]
fn an_exclusive_token_moves_to_another_thread() {
    fn send<T: Send>(_: &T) {}
    let mut team = team(4);
    let exec = team.exec_mut(4);
    send(&exec);
    let hits = AtomicUsize::new(0);
    std::thread::scope(|s| {
        s.spawn(|| {
            exec.fork(4, |_, _| {
                hits.fetch_add(1, Ordering::Relaxed);
            });
        });
    });
    assert_eq!(hits.into_inner(), 4);
    fn sync<T: Sync>() {}
    sync::<Team>();
}

/// Rows to check `may_pay` and the early rejection of `width_for*` against.
fn rows() -> Vec<WidthCosts> {
    let ns = Duration::from_nanos;
    let us = Duration::from_micros;
    vec![
        WidthCosts::flat(us(2)),
        WidthCosts::flat(Duration::ZERO),
        WidthCosts::new([us(3), us(2), us(1)]),
        // Not monotone: the cheapest anchor is in the middle.
        WidthCosts::from_anchors(&[(2, us(5)), (3, ns(700)), (5, us(9)), (8, ns(1500))]).unwrap(),
        WidthCosts::from_anchors(&[(4, ns(1))]).unwrap(),
        WidthCosts::new([us(3), us(2), us(1)]).with_multi_node(us(2), ns(100)),
    ]
}

fn estimates(row: &WidthCosts) -> Vec<Duration> {
    let m = row.min().as_nanos() as u64;
    let mut out = vec![Duration::ZERO, Duration::from_nanos(1), Duration::MAX];
    for sections in 1..=4u64 {
        let edge = 3 * sections * m;
        for d in [edge.saturating_sub(1), edge, edge + 1] {
            out.push(Duration::from_nanos(d));
        }
    }
    out.push(Duration::from_millis(1));
    out
}

/// `may_pay` false implies no width pays at any section count at or above the
/// minimum, against an exhaustive scan; and `width_for*` agree with a full
/// scan of the same row, reading no width when the row rejects.
fn check_pricing(exec: &Exec<'_>) {
    if exec.is_serial() {
        for s in 0..3 {
            assert!(!exec.may_pay(Duration::MAX, s));
        }
    }
    let budget = exec.budget();
    let priced = exec.priced();
    for min_sections in 0..=4u32 {
        let row_min = priced.map(|(row, _)| row.min());
        let any = |est: Duration| {
            (min_sections..=min_sections + 3).any(|s| {
                (2..=budget.get()).any(|k| crate::pays_at(est, s, exec.dispatch_cost(n(k))))
            })
        };
        let row = priced.map(|(row, _)| *row);
        for est in row.as_ref().map_or_else(Vec::new, estimates) {
            let may = exec.may_pay(est, min_sections);
            if !may {
                assert!(
                    !any(est),
                    "may_pay false but a width pays: {est:?}, {min_sections}"
                );
            }
            if exec.is_serial() {
                assert!(!may);
            } else if min_sections == 0 {
                assert!(may, "zero sections always may pay");
            } else {
                assert_eq!(
                    may,
                    crate::pays_at(est, min_sections, row_min.unwrap()),
                    "the row minimum decides"
                );
            }
            // `width_for` is the full scan's answer; a rejection reads no width.
            let full = crate::width_for_by(est, min_sections, budget, |k| {
                crate::cost::section_cost(priced, k.min(budget))
            });
            let (got, probes) = width_probes_during(|| exec.width_for(est, min_sections));
            assert_eq!(got, full, "width_for at {est:?}, {min_sections}");
            if !may {
                assert_eq!(probes, 0, "a cheap rejection reads no width");
            }
            for resident_bytes in [0, 1 << 20] {
                let split = SplitCost {
                    estimate: est,
                    sections: min_sections,
                    resident_bytes,
                };
                let full = crate::width_for_split_by(
                    split,
                    budget,
                    |k| crate::cost::section_cost(priced, k.min(budget)),
                    crate::TransferRate::host_default(),
                );
                let (got, probes) = width_probes_during(|| exec.width_for_split(split));
                assert_eq!(got, full, "width_for_split at {split:?}");
                if !may {
                    assert_eq!(probes, 0);
                }
            }
        }
    }
}

/// Price parity on custom, non-monotone, zero-cost and multi-node rows, for a
/// plain token (outside its pool), a shared and an exclusive team token, and
/// after a calibrated row is installed.
#[test]
fn may_pay_and_width_for_agree_with_exhaustive_pricing() {
    check_pricing(&Exec::serial());
    for row in rows() {
        for width in [1, 2, 8] {
            let costs = DispatchCosts::new(row, row, row);
            let pool = Pool::builder()
                .threads(width)
                .dispatch_costs(costs)
                .idle_spin(Duration::ZERO)
                .acquire_timeout(Duration::from_secs(10))
                .build()
                .unwrap();
            for budget in [1, 2, width] {
                let exec = Exec::new(&pool, budget).unwrap();
                check_pricing(&exec);
                // In the pool: a worker prices the in-pool row.
                if exec.budget().get() > 1 {
                    exec.fork(2, |_, child| check_pricing(&child));
                }
            }
            let mut team = pool.into_team(width).expect("an idle pool");
            for budget in [1, 2, width] {
                check_pricing(&team.exec(budget));
                let (_, done) = leadership_during(|| check_pricing(&team.exec_mut(budget)));
                assert_eq!(done, [0; 7], "pricing never activates");
            }
        }
    }
    // A calibrated team row replaces the default one for every team token.
    let mut team = team(8);
    let calibrated = rows()[3];
    team.pool().awake.install_team_row(calibrated).unwrap();
    assert_eq!(*team.pool().awake.team_row(), calibrated);
    for budget in [2, 8] {
        check_pricing(&team.exec(budget));
        check_pricing(&team.exec_mut(budget));
    }
}

/// The cached minimum is the minimum over the anchors, and no width and node
/// count prices below it.
#[test]
fn the_cached_row_minimum_bounds_every_width() {
    for row in rows() {
        let min = row.min();
        for k in 2..=64 {
            for nodes in [1, 2, 4] {
                assert!(row.at_nodes(n(k), n(nodes)) >= min, "{row:?} at {k}");
            }
        }
        // Every anchor is at most 64 wide here: the minimum is attained.
        assert_eq!(Some(min), (2..=64).map(|k| row.at(n(k))).min());
    }
}
