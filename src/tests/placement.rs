//! Root-scope flags that the placement work carries: whether a root team scope
//! is oversubscribed reaches reborrows, `split`/`fork` children, team tokens and
//! every section of the root.

use crate::awake::{Geometry, Section};
use crate::{Exec, Places, Pool, ProcBind};
use core::num::NonZeroUsize;
use std::time::Duration;

fn own_cpus() -> Vec<usize> {
    // SAFETY: reads the calling thread's mask into a zeroed `cpu_set_t`.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        let r = libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set);
        assert_eq!(r, 0, "sched_getaffinity failed");
        (0..libc::CPU_SETSIZE as usize)
            .filter(|&cpu| libc::CPU_ISSET(cpu, &set))
            .collect()
    }
}

fn set_own_cpus(cpus: &[usize]) -> bool {
    // SAFETY: builds a `cpu_set_t` and applies it to pid 0, i.e. this thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &cpu in cpus {
            libc::CPU_SET(cpu, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

fn pool(width: usize) -> Pool {
    Pool::builder()
        .threads(width)
        .idle_spin(Duration::ZERO)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap()
}

/// Runs `f` with the calling thread restricted to two CPUs.
fn on_two_cpus(f: impl FnOnce()) {
    let all = own_cpus();
    if all.len() < 3 {
        eprintln!("skipped: need at least 3 allowed CPUs to restrict to 2");
        return;
    }
    if !set_own_cpus(&all[..2]) {
        eprintln!("skipped: cannot restrict the calling thread to two CPUs");
        return;
    }
    f();
    assert!(set_own_cpus(&all), "restoring the calling thread's mask");
}

#[test]
fn a_section_carries_the_oversubscription_flag_it_was_built_with() {
    unsafe fn call(_: *const (), _: &Section, _: usize) {}
    unsafe fn slot_of(_: *const (), pos: usize) -> usize {
        pos
    }
    let geometry = |over| Geometry {
        dispatched: 0,
        size: 1,
        over,
    };
    let quiet = Section::new(
        call,
        std::ptr::null(),
        slot_of,
        std::ptr::null(),
        geometry(false),
        None,
        0,
    );
    assert!(!quiet.over);
    let crowded = Section::new(
        call,
        std::ptr::null(),
        slot_of,
        std::ptr::null(),
        geometry(true),
        None,
        0,
    );
    assert!(crowded.over);
}

#[test]
fn an_oversubscribed_root_keeps_the_flag_through_reborrows_splits_and_fork_children() {
    on_two_cpus(|| {
        let width = 4;
        let pool = pool(width);

        // A scoped acquisition whose participants outnumber the caller's CPUs.
        let mut exec = Exec::new(&pool, width).unwrap();
        exec.team(|mut team| {
            assert!(team.over, "4 participants on 2 CPUs is oversubscribed");
            let over = team.reborrow().over; // reborrows inherit it
            assert!(over);
            team.reborrow()
                .split(&[2, 2], |_, child| {
                    assert!(child.over, "a split child of an oversubscribed root");
                    child.run(|_, _| {});
                })
                .unwrap();
            team.fork(2, |_, child| {
                assert!(child.over, "a fork child of an oversubscribed root");
            });
        })
        .expect("an idle pool");
        drop(exec);

        // A persistent team fixes the flag at its root token and carries it
        // into the carried team and into `fork` children of the token.
        let team = pool.into_team(width).expect("an idle pool");
        let mut exec = team.exec(width);
        assert!(exec.team(|t| t.over).expect("a team token opens its scope"));
        exec.reborrow().fork(2, |_, mut child| {
            assert!(
                child
                    .team(|t| t.over)
                    .expect("a fork child carries the sub-team"),
                "a fork child of an oversubscribed team token"
            );
        });
    });
}

#[test]
fn a_root_scope_that_fits_the_callers_cpus_is_not_oversubscribed() {
    let all = own_cpus();
    let width = all.len().min(3);
    let pool = pool(width);
    let mut exec = Exec::new(&pool, width).unwrap();
    exec.team(|team| {
        assert!(
            !team.over,
            "{width} participants on {} CPUs is not oversubscribed",
            all.len()
        );
    })
    .expect("an idle pool");
}

#[test]
fn a_team_scope_takes_the_oversubscription_from_the_thread_that_enters_it() {
    let all = own_cpus();
    if all.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs for a one-CPU scope mask");
        return;
    }
    let width = 4;
    let pool = pool(width);
    let team = pool.into_team(width).expect("an idle pool");
    // Mint the root token on the full mask: four participants on four CPUs is
    // not oversubscribed there.
    let mut exec = team.exec(width);
    // Enter the scope from another thread whose mask holds one CPU: the scope
    // decides from that set, exactly as its pin section does.
    let scoped = std::thread::scope(|s| {
        s.spawn(|| {
            if !set_own_cpus(&all[..1]) {
                eprintln!("skipped: cannot restrict the calling thread to one CPU");
                return None;
            }
            exec.team(|mut team| {
                let root = team.over;
                let child = std::sync::atomic::AtomicBool::new(false);
                team.reborrow().fork(2, |_, child_team| {
                    child.store(child_team.over, std::sync::atomic::Ordering::Relaxed);
                });
                (root, child.load(std::sync::atomic::Ordering::Relaxed))
            })
            .ok()
        })
        .join()
        .unwrap()
    });
    drop(exec);
    let Some(scoped) = scoped else { return };
    assert!(
        scoped.0,
        "four participants on a one-CPU scope mask is oversubscribed"
    );
    assert!(scoped.1, "a fork child inherits the root's pressure");
}

/// The budget a root scope chooses at entry: the throttled one when its
/// participants outnumber the caller's CPUs, the pool's otherwise; and a
/// persistent team's token does the same at every root-scope entry.
#[test]
fn a_root_scope_chooses_the_throttled_spin_budget_when_oversubscribed() {
    use crate::park::THROTTLED_POLLS;
    let budget = 50_000;
    let pool = |width| {
        Pool::builder()
            .threads(width)
            .spin_polls(budget)
            .acquire_timeout(Duration::from_secs(10))
            .build()
            .unwrap()
    };
    on_two_cpus(|| {
        let crowded = pool(4);
        let mut exec = Exec::new(&crowded, 4).unwrap();
        exec.team(|team| {
            let awake = team.awake.expect("a pool");
            assert!(!team.ids.is_empty());
            for &id in team.ids {
                assert_eq!(awake.slot_spin_budget(id), THROTTLED_POLLS);
            }
        })
        .expect("an idle pool");
        drop(exec);
        let team = crowded.into_team(4).expect("an idle pool");
        let mut exec = team.exec(4);
        exec.team(|t| {
            for &id in t.ids {
                assert_eq!(t.awake.unwrap().slot_spin_budget(id), THROTTLED_POLLS);
            }
        })
        .expect("a team token opens its scope");

        let fits = pool(2);
        let mut exec = Exec::new(&fits, 2).unwrap();
        exec.team(|team| {
            for &id in team.ids {
                assert_eq!(team.awake.unwrap().slot_spin_budget(id), budget);
            }
        })
        .expect("an idle pool");
    });
}

/// A pool of `width` workers whose waits spin for `budget` polls.
fn spinning_pool(width: usize, budget: u32) -> Pool {
    Pool::builder()
        .threads(width)
        .spin_polls(budget)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap()
}

/// The spin budget of every member slot of `pool` that `team` reserved.
fn member_budgets(team: &crate::Team) -> Vec<u32> {
    let awake = &team.pool().awake;
    team.reservation_ids()
        .iter()
        .map(|&id| awake.slot_spin_budget(id))
        .collect()
}

/// threadteam-rs#33. A `Team`'s token is a team of `|S|` CPUs even though its
/// leader runs on one of them: two participants on a two-CPU set are
/// not oversubscribed, so the members keep the pool's spin budget instead of
/// `THROTTLED_POLLS`.
#[test]
fn a_team_token_minted_by_its_leader_keeps_the_pool_spin_budget() {
    use crate::park::THROTTLED_POLLS;
    let budget = 50_000;
    on_two_cpus(|| {
        let set = own_cpus();
        let team = spinning_pool(2, budget).into_team(2).expect("an idle pool");
        assert_eq!(own_cpus(), set[..1], "into_team pins the caller");
        assert_eq!(crate::pin::available(), 2, "the leader leads |S| CPUs");
        let exec = team.exec(2);
        let budgets = member_budgets(&team);
        assert!(!budgets.is_empty());
        assert!(
            budgets.iter().all(|&b| b == budget && b != THROTTLED_POLLS),
            "2 participants on a 2-CPU S, token minted by the team's leader: {budgets:?}"
        );
        drop(exec);
    });
}

/// The same token, reached through `fork_sized` without opening a scope: the
/// child carries the pressure decided at mint, so it is not oversubscribed and
/// its members keep the pool's spin budget.
#[test]
fn a_fork_sized_child_of_a_team_token_is_not_oversubscribed() {
    let budget = 50_000;
    on_two_cpus(|| {
        let set = own_cpus();
        let team = spinning_pool(2, budget).into_team(2).expect("an idle pool");
        assert_eq!(own_cpus(), set[..1], "into_team pins the caller");
        let seen = std::sync::Mutex::new(None);
        team.exec(2)
            .fork_sized(&[2], |_, mut child| {
                let got = child
                    .team(|t| {
                        let awake = t.awake.expect("a carried sub-team");
                        let budgets: Vec<u32> =
                            t.ids.iter().map(|&id| awake.slot_spin_budget(id)).collect();
                        (t.over, budgets)
                    })
                    .expect("a fork child carries the sub-team");
                *seen.lock().unwrap() = Some(got);
            })
            .unwrap();
        let (over, budgets) = seen.into_inner().unwrap().expect("the child ran");
        assert!(!over, "a fork_sized child of a team token");
        assert!(!budgets.is_empty(), "the child carries the member");
        assert!(budgets.iter().all(|&b| b == budget), "{budgets:?}");
    });
}

/// The fix keeps pacing where it belongs: a `Team` of four participants
/// created on a two-CPU thread is genuinely oversubscribed. Its leader is not
/// placed (`into_team` records no set), so its tokens, and a
/// `fork_sized` child reached without a scope, keep the throttled spin budget.
#[test]
fn a_team_created_on_too_few_cpus_is_still_paced() {
    use crate::park::THROTTLED_POLLS;
    let budget = 50_000;
    on_two_cpus(|| {
        let set = own_cpus();
        let team = spinning_pool(4, budget).into_team(4).expect("an idle pool");
        assert_eq!(own_cpus(), set, "an oversubscribed team pins no leader");
        assert_eq!(crate::pin::available(), 2);
        let exec = team.exec(4);
        let budgets = member_budgets(&team);
        assert!(!budgets.is_empty());
        assert!(
            budgets.iter().all(|&b| b == THROTTLED_POLLS),
            "4 participants on a 2-CPU set: {budgets:?}"
        );
        let over = std::sync::atomic::AtomicBool::new(false);
        exec.fork_sized(&[4], |_, mut child| {
            let o = child
                .team(|t| t.over)
                .expect("a fork child carries the sub-team");
            over.store(o, std::sync::atomic::Ordering::Relaxed);
        })
        .unwrap();
        assert!(
            over.into_inner(),
            "a fork_sized child of an oversubscribed team"
        );
    });
}

/// threadteam-rs#67: a mint stores the members' spin budget only when the value
/// changes. The field shares its line with `gen`, which a waiting member polls,
/// so an unconditional store cost one remote line write per member per mint and a
/// mint grew with the team width.
#[test]
fn a_mint_does_not_rewrite_an_unchanged_spin_budget() {
    let budget = 50_000;
    on_two_cpus(|| {
        let team = spinning_pool(2, budget).into_team(2).expect("an idle pool");
        let awake = &team.pool().awake;
        // `into_team` reserved the member and acknowledged on the pool's budget;
        // every mint after it repeats the same value.
        let ids = team.reservation_ids().to_vec();
        assert!(!ids.is_empty());
        let before = awake.spin_budget_writes();
        for _ in 0..10 {
            drop(team.exec(2));
        }
        assert_eq!(
            awake.spin_budget_writes(),
            before,
            "ten mints of an unchanged budget stored to the members' slots"
        );
        // A changed value is still written, once per slot.
        awake.set_spin_budget(&ids, budget + 1);
        assert_eq!(
            awake.spin_budget_writes(),
            before + ids.len() as u64,
            "a changed budget must reach every member"
        );
        assert!(ids
            .iter()
            .all(|&id| awake.slot_spin_budget(id) == budget + 1));
    });
}

/// Puts the host's topology back when the test ends, also on unwind.
struct HostTopology;

impl Drop for HostTopology {
    fn drop(&mut self) {
        crate::pin::set_test_topology(None);
    }
}

/// The mask each participant of a two-wide root team scope ran its share in,
/// participant 0 (the leader) first.
fn participant_masks(pool: &Pool) -> Vec<Vec<usize>> {
    // `run_with` joins every participant before it returns, so a plain
    // `Mutex` holding the rows is enough for the closure to borrow.
    let seen = std::sync::Mutex::new(Vec::new());
    let mut exec = Exec::new(pool, 2).expect("a two-wide token");
    exec.team(|mut team| {
        team.reborrow().run_with(|p| {
            seen.lock().unwrap().push((p.index(), own_cpus()));
        });
    })
    .expect("an idle pool");
    let mut rows = seen.into_inner().unwrap();
    rows.sort_by_key(|&(index, _)| index);
    assert_eq!(rows.len(), 2, "both participants ran a share");
    rows.into_iter().map(|(_, mask)| mask).collect()
}

/// `exec::pin_scope` takes the CPU order from the place assignment over the
/// leader's mask and the pool's first `places` entry (`pin::PinPlan`). The
/// pool's topology is a synthetic two-node machine over this host's own CPUs, and
/// `Places::NumaDomains` gives one place per node: `Spread` then takes the second
/// participant across to the first CPU of the second node, `Close` over one-CPU
/// places keeps it on the second CPU of the first. A pin that ignores the
/// places or the clause moves a member and fails here.
#[test]
fn a_root_scope_places_under_the_pools_proc_bind() {
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!(
            "skipped: needs 4 allowed CPUs to build two synthetic nodes, this process has {}",
            set.len()
        );
        return;
    }
    let nodes = vec![vec![set[0], set[1]], vec![set[2], set[3]]];
    let topology: &'static crate::pin::Topology =
        Box::leak(Box::new(crate::pin::Topology::from_nodes(&nodes)));
    crate::pin::set_test_topology(Some(topology));
    let _host = HostTopology;

    let topology_value = |set: &[usize]| {
        crate::Topology::from_sets(
            None,
            Some(vec![(0, set[..2].to_vec()), (1, set[2..].to_vec())]),
            None,
            None,
        )
        .unwrap()
    };
    let member_cpu = |strategy: ProcBind| {
        let places = if strategy == ProcBind::Spread {
            Places::NumaDomains
        } else {
            Places::Threads
        };
        let pool = Pool::builder()
            .threads(2)
            .topology(topology_value(&set))
            .places(&[places])
            .proc_bind(&[strategy])
            .idle_spin(Duration::ZERO)
            .acquire_timeout(Duration::from_secs(10))
            .build()
            .unwrap();
        assert_eq!(pool.proc_bind(), &[strategy]);
        let masks = participant_masks(&pool);
        // Participant 0, the leader, is on `S[0]` under either strategy, so the
        // member's CPU is the one the strategy decides.
        assert_eq!(masks[0], vec![set[0]], "the leader's CPU for {strategy:?}");
        assert_eq!(pool.pin_skips(), 0, "nothing skipped for {strategy:?}");
        masks[1].clone()
    };

    assert_eq!(
        member_cpu(ProcBind::Spread),
        vec![set[2]],
        "Spread puts the second participant on node 2's first CPU"
    );
    assert_eq!(
        member_cpu(ProcBind::Close),
        vec![set[1]],
        "Pack puts it on node 1's second CPU"
    );
    assert_eq!(
        own_cpus(),
        set,
        "the calling thread's mask after both scopes"
    );
}

/// threadteam-rs#68: a team token is priced at the NUMA nodes its placement
/// put the leader and the members on, on a synthetic two-node map of this
/// host's own CPUs, `{S0, S1}` and `{S2, ...}` (`into_team` already places the
/// team). Unpinned, or with no term installed, it is the single-node row.
#[test]
fn a_placed_team_is_priced_at_the_nodes_its_placement_spans() {
    use crate::{DispatchCosts, DispatchKind, WidthCosts};
    use std::num::NonZeroUsize;
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!(
            "skipped: needs 4 allowed CPUs to build two synthetic nodes, this process has {}",
            set.len()
        );
        return;
    }
    // Every other CPU of the mask on the second node too: a CPU in no node
    // would be a group of its own and take a place in the Spread order.
    let nodes = vec![set[..2].to_vec(), set[2..].to_vec()];
    let topology: &'static crate::pin::Topology =
        Box::leak(Box::new(crate::pin::Topology::from_nodes(&nodes)));
    crate::pin::set_test_topology(Some(topology));
    let _host = HostTopology;

    let nz = |n: usize| NonZeroUsize::new(n).unwrap();
    let one = Duration::from_micros(1);
    // At width w: 1 us on one node, 1 us + 2 us + 100 ns * w on two.
    let spanning = |w: u64| Duration::from_nanos(3000 + 100 * w);
    let row =
        WidthCosts::flat(one).with_multi_node(Duration::from_micros(2), Duration::from_nanos(100));
    let with_term = DispatchCosts::host_default().with(DispatchKind::Team, row);
    let without = DispatchCosts::host_default().with(DispatchKind::Team, WidthCosts::flat(one));

    // (in a whole-team scope, a token after it, the two `fork(2)` children)
    let priced = |costs: DispatchCosts, strategy: ProcBind, pin: bool, n: usize| {
        let pool = Pool::builder()
            .threads(n)
            .proc_bind(&[if pin {
                ProcBind::Close
            } else {
                ProcBind::Unpinned
            }])
            .places(&[if strategy == ProcBind::Spread {
                // Explicit places: the order S0, S2, S1, S3.
                Places::List(vec![vec![0], vec![2], vec![1], vec![3]])
            } else {
                Places::Threads
            }])
            .dispatch_costs(costs)
            .idle_spin(Duration::ZERO)
            .acquire_timeout(Duration::from_secs(10))
            .build()
            .unwrap();
        let team = pool.into_team(n).expect("an idle pool");
        let inside = team
            .exec(n)
            .team(|t| t.dispatch_cost(nz(n)))
            .expect("carried members");
        assert_eq!(
            team.pool().pin_skips(),
            0,
            "nothing skipped for {strategy:?}"
        );
        let after = team.exec(n).dispatch_cost(nz(n));
        let children = std::sync::Mutex::new(Vec::new());
        if n == 4 {
            team.exec(n).fork(2, |k, child| {
                children
                    .lock()
                    .unwrap()
                    .push((k, child.dispatch_cost(nz(2))));
            });
        }
        let mut children = children.into_inner().unwrap();
        children.sort();
        let children: Vec<_> = children.into_iter().map(|(_, d)| d).collect();
        (inside, after, children)
    };

    // Spread over four: P = S0, S2, S1, S3 spans both nodes, and so does each
    // `fork(2)` child (leader P[0] with member P[1]; leader P[2] with P[3]).
    let (inside, after, children) = priced(with_term, ProcBind::Spread, true, 4);
    assert_eq!((inside, after), (spanning(4), spanning(4)));
    assert_eq!(children, [spanning(2), spanning(2)]);
    // Pack over four: P = S0..S3 spans both nodes, but each child is inside one:
    // child 1 is led by the member on S2, not by the team's leader on S0.
    let (inside, after, children) = priced(with_term, ProcBind::Close, true, 4);
    assert_eq!((inside, after), (spanning(4), spanning(4)));
    assert_eq!(children, [one, one]);
    // Two participants: Spread crosses to S2, Pack stays on S0 and S1.
    let (inside, after, _) = priced(with_term, ProcBind::Spread, true, 2);
    assert_eq!((inside, after), (spanning(2), spanning(2)));
    let (inside, after, _) = priced(with_term, ProcBind::Close, true, 2);
    assert_eq!((inside, after), (one, one));
    // Not placed by this crate: one node, whatever the scheduler does.
    let (inside, after, children) = priced(with_term, ProcBind::Spread, false, 4);
    assert_eq!((inside, after), (one, one));
    assert_eq!(children, [one, one]);
    // No term installed: the row, whatever the placement.
    let (inside, after, children) = priced(without, ProcBind::Spread, true, 4);
    assert_eq!((inside, after), (one, one));
    assert_eq!(children, [one, one]);
}

/// threadteam-rs#49, #154: the set the team was placed in decides its pace, not
/// the mask its leader has at the moment. Other code that narrows or widens the
/// leader changes no budget.
#[test]
fn the_saved_set_paces_a_placed_team_whatever_the_leaders_mask_is() {
    let all = own_cpus();
    if all.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs for a 4-participant team");
        return;
    }
    let budget = 50_000;
    let team = spinning_pool(4, budget).into_team(4).expect("an idle pool");
    for mask in [&all[..1], &all[1..2], &all[..]] {
        assert!(set_own_cpus(mask), "a mask other code sets");
        let over = team
            .exec(4)
            .team(|t| t.over)
            .expect("a team token opens its scope");
        assert!(!over, "4 participants placed on {} CPUs", all.len());
        let kept = member_budgets(&team);
        assert!(kept.iter().all(|&b| b == budget), "{kept:?}");
    }
    drop(team);
    assert_eq!(own_cpus(), all, "the original set, not one seen meanwhile");
}

/// threadteam-rs#62: with participant pinning off no scope of this crate touches
/// the calling thread mask, so the memo keeps whatever count the thread had, even
/// across whole-team scopes.
#[test]
fn a_pool_with_pinning_off_never_refreshes_the_count() {
    let all = own_cpus();
    if all.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs for a 4-participant team");
        return;
    }
    let budget = 50_000;
    let pool = Pool::builder()
        .threads(4)
        .proc_bind(&[ProcBind::Unpinned])
        .spin_polls(budget)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    let team = pool.into_team(4).expect("an idle pool");
    // One mint on the wide mask caches the count of that mask.
    drop(team.exec(4));
    if !set_own_cpus(&all[..1]) {
        eprintln!("skipped: cannot restrict the calling thread to one CPU");
        return;
    }
    // No scope runs a pin section, so nothing reads the mask: the count the thread
    // had stays, and so does the budget it chose.
    for _ in 0..3 {
        team.exec(4)
            .team(|_| {})
            .expect("a team token opens its scope");
        let exec = team.exec(4);
        let kept = member_budgets(&team);
        assert!(
            kept.iter().all(|&b| b == budget),
            "pinning off runs no pin section: {kept:?}"
        );
        drop(exec);
    }
    assert!(set_own_cpus(&all), "restoring the calling thread mask");
}

/// Every participant's `(index, mask)` in one section of `team`.
#[cfg(target_os = "linux")]
fn masks_in(exec: Exec<'_>) -> Vec<Vec<usize>> {
    let seen = std::sync::Mutex::new(Vec::new());
    let _ = exec.broadcast(|i| seen.lock().unwrap().push((i, own_cpus())));
    let mut rows = seen.into_inner().unwrap();
    rows.sort_by_key(|&(index, _)| index);
    rows.into_iter().map(|(_, mask)| mask).collect()
}

/// threadteam-rs#154: the leader is pinned when the team is made and by nothing
/// else: no token of either kind, no section and no scope takes a pin
/// (`pin::leader_pins` counts them), and the mask stays the home between them.
#[cfg(target_os = "linux")]
#[test]
fn only_making_the_team_pins_the_leader() {
    let set = own_cpus();
    if set.len() < 3 {
        eprintln!("skipped: need at least 3 allowed CPUs");
        return;
    }
    let width = set.len().min(4);
    let home = vec![set[0]];
    let before = crate::pin::leader_pins();
    let mut team = pool(width).into_team(width).expect("an idle pool");
    assert_eq!(crate::pin::leader_pins() - before, 1);
    assert_eq!(own_cpus(), home, "pinned before any token");
    for _ in 0..8 {
        team.exec(width)
            .for_ranges(width, NonZeroUsize::MIN, |_r| {});
        team.exec(width).fork(width, |_, _| {});
        team.exec_mut(width).fork(width, |_, _| {});
        team.exec_mut(width).fork(1, |_, _| {});
        let _ = team.exec(width).broadcast(|_i| {});
        for clause in [ProcBind::Close, ProcBind::Spread, ProcBind::Unpinned] {
            team.exec(width)
                .proc_bind(clause)
                .team(|t| t.run(|_, _| {}))
                .expect("a team token opens its scope");
        }
        assert_eq!(own_cpus(), home, "still home between tokens");
    }
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        team.exec_mut(width).fork(width, |i, _| assert_ne!(i, 0));
    }));
    assert!(r.is_err());
    assert_eq!(own_cpus(), home, "a panic in a section ends no placement");
    assert_eq!(crate::pin::leader_pins() - before, 1, "one pin in all");
    drop(team);
    assert_eq!(own_cpus(), set, "the team gives the caller its set back");
}

/// threadteam-rs#154: a refused member pin fails the creation, undoes the pins
/// that were made, and leaves a pool that makes a team afterwards.
#[cfg(target_os = "linux")]
#[test]
fn a_refused_pin_rolls_the_team_back() {
    let set = own_cpus();
    if set.len() < 3 {
        eprintln!("skipped: need at least 3 allowed CPUs");
        return;
    }
    let pool = pool(3);
    pool.awake
        .refuse_pin
        .store(set[2] + 1, std::sync::atomic::Ordering::Relaxed);
    let err = pool.into_team(3).expect_err("one member is not pinned");
    assert_eq!(err.reason(), crate::Refused::PinFailed);
    assert_eq!(own_cpus(), set, "the caller has its set back");
    let pool = err.into_pool();
    assert_eq!(
        participant_masks_of_workers(&pool),
        vec![set.clone(); 3],
        "and so has every worker"
    );
    pool.awake
        .refuse_pin
        .store(0, std::sync::atomic::Ordering::Relaxed);
    let team = pool.into_team(3).expect("the thread leads no team now");
    let want: Vec<Vec<usize>> = set[..3].iter().map(|&c| vec![c]).collect();
    assert_eq!(masks_in(team.exec(3)), want);
}

/// threadteam-rs#154: after a refused creation every member has its own mask back
/// before the pool is handed back, so a reservation that claims the workers at once
/// (no broadcast between) finds none of them pinned.
#[cfg(target_os = "linux")]
#[test]
fn a_rolled_back_pool_is_reusable_at_once() {
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    }
    let want: Vec<Vec<usize>> = set[..4].iter().map(|&c| vec![c]).collect();
    let refuse = |pool: &Pool, cpu: usize| {
        pool.awake
            .refuse_pin
            .store(cpu, std::sync::atomic::Ordering::Relaxed);
    };
    let mut pool = pool(4);
    for round in 0..200 {
        refuse(&pool, set[1 + round % 3] + 1);
        pool = pool.into_team(4).expect_err("refused").into_pool();
        assert_eq!(pool.awake.owed_masks(), 0, "round {round}: a pin is left");
        refuse(&pool, 0);
        if round % 2 == 0 {
            let team = pool.into_team(4).expect("the workers are free");
            assert_eq!(masks_in(team.exec(4)), want, "round {round}");
            pool = team.into_pool();
        } else {
            let exec = Exec::new(&pool, 4).unwrap().proc_bind(ProcBind::Unpinned);
            assert_eq!(masks_in(exec), vec![set.clone(); 4], "round {round}");
        }
    }
    assert_eq!(participant_masks_of_workers(&pool), vec![set; 4]);
}

/// threadteam-rs#154: a team of one pins nobody, also under an explicit CPU set: making
/// it, its entries and its release write no affinity. A one-slot token of a placed
/// team writes none either.
#[cfg(target_os = "linux")]
#[test]
fn one_slot_tokens_of_a_team_write_no_affinity() {
    let set = own_cpus();
    if set.len() < 3 {
        eprintln!("skipped: need at least 3 allowed CPUs");
        return;
    }
    let cpus = [crate::CoreId::new(set[1]), crate::CoreId::new(set[2])];
    let on_set = || Pool::builder().cpus(&cpus).build().unwrap();
    let entries = |team: &mut crate::Team| {
        for _ in 0..10 {
            team.exec(1).fork(1, |_, _| {});
            team.exec_mut(1).for_ranges(4, NonZeroUsize::MIN, |_| {});
            team.exec(1).external(|_| {});
            team.exec_mut(1).team(|t| t.run(|_, _| {})).unwrap();
        }
    };
    let pool = on_set();
    let before = crate::pin::affinity_writes();
    let mut one = pool.into_team(1).unwrap();
    entries(&mut one);
    let pool = one.into_pool();
    assert_eq!(crate::pin::affinity_writes(), before);
    // A plain one-slot token is still pinned to the set, and back (#106).
    Exec::new(&pool, 1).unwrap().fork(1, |_, _| {});
    assert_eq!(crate::pin::affinity_writes(), before + 2);
    drop(pool);

    let mut team = Pool::builder()
        .cpus(&cpus)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(2)
        .unwrap();
    let placed = crate::pin::affinity_writes();
    entries(&mut team);
    assert_eq!(crate::pin::affinity_writes(), placed);
}

/// The rendezvous that opens a scope which places nobody undoes a pin its members
/// still have: a worker can be claimed again before it noticed the end of its
/// previous, pinned reservation. (That race is rare, so the section is run on
/// members that are pinned.)
#[cfg(target_os = "linux")]
#[test]
fn the_rendezvous_of_an_unplaced_scope_leaves_no_old_pin() {
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    }
    let pool = pool(4);
    Exec::new(&pool, 4)
        .unwrap()
        .team(|mut team| {
            assert_eq!(pool.awake.owed_masks(), 3, "the members are pinned");
            team.acknowledge();
            assert_eq!(pool.awake.owed_masks(), 0);
            let masks = std::sync::Mutex::new(Vec::new());
            team.run(|i, _| {
                if i > 0 {
                    masks.lock().unwrap().push(own_cpus());
                }
            });
            assert_eq!(masks.into_inner().unwrap(), vec![set.clone(); 3]);
        })
        .unwrap();
}

/// threadteam-rs#154: what foreign code does to a lent member's affinity ends with
/// the call. The member is back on its CPU before team work, and the release gives
/// it the mask it had before the reservation, not the one the callback left.
#[cfg(target_os = "linux")]
#[test]
fn a_callback_that_changes_affinity_loses_neither_the_pin_nor_the_mask() {
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    }
    let team = pool(4).into_team(4).expect("an idle pool");
    let want: Vec<Vec<usize>> = set[..4].iter().map(|&c| vec![c]).collect();
    let stray = [set[0], set[3]];
    let members = team.reservation_ids().to_vec();
    for unwinds in [false, true] {
        // The member that leads a `fork` child calls foreign code itself.
        let back = std::sync::Mutex::new(Vec::new());
        team.exec(4).fork(2, |k, mut child| {
            if k == 1 {
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    child.reborrow().external(|_| {
                        assert!(set_own_cpus(&stray));
                        assert!(!unwinds, "boom");
                    })
                }));
                assert_eq!(r.is_err(), unwinds);
                back.lock().unwrap().push(own_cpus());
            }
        });
        assert_eq!(back.into_inner().unwrap(), [vec![set[2]]], "{unwinds}");
        // The lent members run the foreign library's jobs.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            team.exec(4).external(|_| {
                // Members only: the pool's spare worker has no placement to lose.
                rayon::broadcast(|ctx| {
                    if members.contains(&ctx.index()) {
                        assert!(set_own_cpus(&stray));
                    }
                });
                assert!(!unwinds, "boom");
            })
        }));
        assert_eq!(r.is_err(), unwinds);
        assert_eq!(masks_in(team.exec(4)), want, "{unwinds}");
    }
    assert_eq!(own_cpus(), set[..1], "the leader was not touched");
    let pool = team.into_pool();
    assert_eq!(participant_masks_of_workers(&pool), vec![set; 4]);
}

/// threadteam-rs#154: a member that the system does not let back on its CPU runs no
/// team work. Its share panics on the leader instead, until a retry succeeds.
#[cfg(target_os = "linux")]
#[test]
fn a_member_that_cannot_return_to_its_cpu_runs_no_team_work() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    }
    let caught = |f: &mut dyn FnMut()| {
        let p = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("refused");
        *p.downcast::<String>().expect("a message")
    };
    let want: Vec<Vec<usize>> = set[..4].iter().map(|&c| vec![c]).collect();
    let team = pool(4).into_team(4).expect("an idle pool");
    let refuse = |cpu: usize| team.pool().awake.refuse_pin.store(cpu, Ordering::Relaxed);
    let ran = AtomicUsize::new(0);
    for by_member in [true, false] {
        refuse(set[2] + 1);
        if by_member {
            // Participant 2 leads child 1, calls out, and cannot come back.
            let msg = caught(&mut || {
                team.exec(4).fork(2, |k, mut child| {
                    if k == 1 {
                        child.reborrow().external(|_| {});
                        ran.fetch_add(100, Ordering::Relaxed);
                    }
                });
            });
            assert_eq!(msg, crate::pin::REBIND_REFUSED);
        } else {
            team.exec(4)
                .external(|_| std::thread::sleep(Duration::from_millis(20)));
        }
        for _ in 0..2 {
            let msg = caught(&mut || {
                team.exec(4).fork(4, |k, _| {
                    assert_ne!(k, 2, "the displaced member ran its share");
                    ran.fetch_add(1, Ordering::Relaxed);
                });
            });
            assert_eq!(msg, crate::pin::REBIND_REFUSED);
        }
        assert_eq!(ran.swap(0, Ordering::Relaxed), 6, "the others ran theirs");
        refuse(0);
        assert_eq!(masks_in(team.exec(4)), want, "the next section retries");
    }
    // Released while a member is still away.
    refuse(set[2] + 1);
    team.exec(4)
        .external(|_| std::thread::sleep(Duration::from_millis(20)));
    let pool = team.into_pool();
    assert_eq!(participant_masks_of_workers(&pool), vec![set; 4]);
}

/// threadteam-rs#154: a placement ends with its reservation also for a member that is
/// claimed again before it saw the release. A member that could not return to its CPU
/// does not try that CPU again for the next reservation, which opens as on any idle
/// worker while the system still refuses the old pin.
#[cfg(target_os = "linux")]
#[test]
fn a_member_reclaimed_after_a_failed_rebind_has_no_old_place() {
    use std::sync::atomic::Ordering;
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    }
    let mut pool = pool(4);
    for clause in [ProcBind::Unpinned, ProcBind::Close] {
        for retried in [true, false] {
            let team = pool.into_team(4).expect("an idle pool");
            let mut members = team.reservation_ids().to_vec();
            members.sort_unstable();
            let awake = &team.pool().awake;
            awake.refuse_pin.store(set[2] + 1, Ordering::Relaxed);
            team.exec(4)
                .external(|_| std::thread::sleep(Duration::from_millis(20)));
            if retried {
                // The refusal is known to the member before the release.
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    team.exec(4).fork(4, |_, _| {});
                }));
                assert!(r.is_err(), "the rebind is refused");
            }
            awake.hold_members.store(true, Ordering::SeqCst);
            // Every member is in the hold, or parked, before the release.
            std::thread::sleep(Duration::from_millis(5));
            pool = team.into_pool();
            let mut want = vec![set.clone(); 4];
            if clause != ProcBind::Unpinned {
                // Participant 2's pin is still refused: it stays on its own mask.
                for k in [0, 1, 3] {
                    want[k] = vec![set[k]];
                }
            }
            let mut exec = Exec::new(&pool, 4).unwrap().proc_bind(clause);
            let masks = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut claimed = Vec::new();
                let masks = std::sync::Mutex::new(vec![Vec::new(); 4]);
                exec.team(|team| {
                    claimed = team.ids.to_vec();
                    team.run(|i, _| masks.lock().unwrap()[i] = own_cpus());
                })
                .expect("the members are idle");
                assert_eq!(claimed, members, "the same workers");
                masks.into_inner().unwrap()
            }));
            pool.awake.hold_members.store(false, Ordering::SeqCst);
            pool.awake.refuse_pin.store(0, Ordering::Relaxed);
            let masks = masks.expect("the new scope opens");
            assert_eq!(masks, want, "{clause:?}, retried {retried}");
        }
    }
    assert_eq!(participant_masks_of_workers(&pool), vec![set; 4]);
}

/// threadteam-rs#154: a callback that panics while the member cannot return to its CPU,
/// inside a share that catches the panic. The share may go on, but it starts no team
/// work off its CPU, and the section fails whatever the share caught. So does one that
/// caught the panic of a callback that returned.
#[cfg(target_os = "linux")]
#[test]
fn a_share_that_catches_a_failed_return_still_fails() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    }
    let catch = |f: &mut dyn FnMut()| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    let want: Vec<Vec<usize>> = set[..4].iter().map(|&c| vec![c]).collect();
    let team = pool(4).into_team(4).expect("an idle pool");
    let awake = std::sync::Arc::clone(&team.pool().awake);
    let refuse = |cpu: usize| awake.refuse_pin.store(cpu, Ordering::Relaxed);
    for unwinds in [true, false] {
        for recovers in [false, true] {
            refuse(set[2] + 1);
            let (nested, went_on) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let r = catch(&mut || {
                // Participant 2 leads child 1 and catches everything.
                team.exec(4).fork(2, |k, mut child| {
                    if k == 0 {
                        return;
                    }
                    let first = catch(&mut || {
                        child.reborrow().external(|_| assert!(!unwinds, "boom"));
                    });
                    assert!(first.is_err());
                    if recovers {
                        refuse(0);
                    }
                    for entry in 0..4 {
                        let count = |_: usize| {
                            nested.fetch_add(1, Ordering::Relaxed);
                        };
                        let r = catch(&mut || match entry {
                            0 => child.reborrow().fork(2, |k, _| count(k)),
                            1 => {
                                let grain = NonZeroUsize::MIN;
                                child.reborrow().for_ranges(2, grain, |r| count(r.start));
                            }
                            2 => child.reborrow().broadcast(count).unwrap(),
                            _ => child.reborrow().team(|t| t.run(|i, _| count(i))).unwrap(),
                        });
                        assert_eq!(r.is_ok(), recovers, "entry {entry}");
                    }
                    if recovers {
                        assert_eq!(own_cpus(), [set[2]], "the next entry brought it back");
                    }
                    went_on.fetch_add(1, Ordering::Relaxed);
                });
            });
            let msg = *r
                .expect_err("the share strayed")
                .downcast::<String>()
                .unwrap();
            assert_eq!(msg, crate::pin::REBIND_REFUSED);
            assert_eq!(went_on.into_inner(), 1, "the share ran to its end");
            assert_eq!(nested.into_inner(), if recovers { 8 } else { 0 });
            refuse(0);
            // The mark ends with the share.
            assert_eq!(masks_in(team.exec(4)), want);
        }
    }
    let pool = team.into_pool();
    assert_eq!(participant_masks_of_workers(&pool), vec![set; 4]);
}

/// Waits for `done`, which another thread is about to make true.
#[cfg(target_os = "linux")]
fn eventually(what: &str, done: impl Fn() -> bool) {
    let started = std::time::Instant::now();
    while !done() {
        assert!(started.elapsed() < Duration::from_secs(10), "{what}");
        std::thread::yield_now();
    }
}

/// threadteam-rs#154: a refused creation whose rollback is refused too, for one worker.
/// That worker runs nothing and is in no reservation while the system refuses it its own
/// mask; the pool works without it, one worker short, and has it back afterwards.
#[cfg(target_os = "linux")]
#[test]
fn a_worker_that_does_not_get_its_mask_back_stays_out_until_it_does() {
    use std::sync::atomic::Ordering;
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    }
    let pool = pool(4);
    let awake = std::sync::Arc::clone(&pool.awake);
    awake.refuse_pin.store(set[1] + 1, Ordering::Relaxed);
    awake.refuse_restore.store(set[2] + 1, Ordering::SeqCst);
    let err = pool.into_team(4).expect_err("one member is not pinned");
    assert_eq!(err.reason(), crate::Refused::PinFailed);
    assert_eq!(own_cpus(), set, "the caller has its set back");
    awake.refuse_pin.store(0, Ordering::Relaxed);
    let mut pool = err.into_pool();
    assert_eq!(awake.owed_masks(), 1);
    for _ in 0..20 {
        // Every entry that needs all workers refuses; it does not hang.
        let mut all = Exec::new(&pool, 4).unwrap();
        assert!(!all.can_broadcast());
        assert_eq!(
            all.reborrow().broadcast(|_| {}),
            Err(crate::Refused::Unavailable)
        );
        assert_eq!(all.team(|_| ()).unwrap_err(), crate::Refused::Unavailable);
        drop(all);
        let err = pool.into_team(4).expect_err("one worker short");
        assert_eq!(err.reason(), crate::Refused::Unavailable);
        assert_eq!(own_cpus(), set);
        pool = err.into_pool();
        // Plain tasks run on the other workers, each on its own mask.
        let masks = std::sync::Mutex::new(Vec::new());
        Exec::new(&pool, 4).unwrap().fork(4, |_, _| {
            masks.lock().unwrap().push(own_cpus());
            std::thread::sleep(Duration::from_micros(200));
        });
        assert_eq!(masks.into_inner().unwrap(), vec![set.clone(); 4]);
        // So does a narrower team.
        let masks = std::sync::Mutex::new(vec![Vec::new(); 3]);
        Exec::new(&pool, 3)
            .unwrap()
            .team(|t| t.run(|i, _| masks.lock().unwrap()[i] = own_cpus()))
            .expect("two workers are free");
        let want: Vec<Vec<usize>> = set[..3].iter().map(|&c| vec![c]).collect();
        assert_eq!(masks.into_inner().unwrap(), want);
    }
    assert!(awake.any_owed(), "still out");
    awake.refuse_restore.store(0, Ordering::SeqCst);
    eventually("the worker gets its mask", || !awake.any_owed());
    assert_eq!(participant_masks_of_workers(&pool), vec![set.clone(); 4]);
    let team = pool.into_team(4).expect("all workers are back");
    let want: Vec<Vec<usize>> = set[..4].iter().map(|&c| vec![c]).collect();
    assert_eq!(masks_in(team.exec(4)), want);
}

/// threadteam-rs#154: the restore is refused at the end of an ordinary reservation, with
/// the worker claimed again before it came to it (`hold`) or not. Nothing of the next
/// scope runs on the old mask, and the release of that scope keeps the worker out.
#[cfg(target_os = "linux")]
#[test]
fn a_refused_restore_at_the_end_of_a_reservation_refuses_the_next_one() {
    use std::sync::atomic::Ordering;
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    }
    let pool = pool(4);
    let awake = &pool.awake;
    for hold in [true, false] {
        for clause in [ProcBind::Unpinned, ProcBind::Close] {
            Exec::new(&pool, 4)
                .unwrap()
                .team(|t| {
                    t.run(|_, _| {});
                    awake.refuse_restore.store(set[2] + 1, Ordering::SeqCst);
                    awake.hold_members.store(hold, Ordering::SeqCst);
                    // Every member is in the hold, or parked, before the release.
                    std::thread::sleep(Duration::from_millis(5));
                })
                .expect("the workers are free");
            if !hold {
                assert_eq!(
                    Exec::new(&pool, 4).unwrap().broadcast(|_| {}),
                    Err(crate::Refused::Unavailable),
                    "asked right after the release"
                );
            }
            let mut next = Exec::new(&pool, 4).unwrap().proc_bind(clause);
            // `Ok` is a scope that opened with a member on a wrong mask.
            let r = next.team(|_| ());
            awake.hold_members.store(false, Ordering::SeqCst);
            assert_eq!(r, Err(crate::Refused::Unavailable), "{hold} {clause:?}");
            assert_eq!(own_cpus(), set, "the leader has its set back");
            eventually("the others are idle", || awake.owed_masks() == 1);
            assert!(awake.any_owed());
            awake.refuse_restore.store(0, Ordering::SeqCst);
            eventually("the worker gets its mask", || !awake.any_owed());
            assert_eq!(participant_masks_of_workers(&pool), vec![set.clone(); 4]);
        }
    }
    // A pool dropped with a worker in that state ends, and its threads with it.
    // SAFETY: `gettid` has no precondition.
    let tids = pool.inner().broadcast(|_| unsafe { libc::gettid() });
    Exec::new(&pool, 4)
        .unwrap()
        .team(|_| awake.refuse_restore.store(set[2] + 1, Ordering::SeqCst))
        .expect("the workers are free");
    let alive = |tid: &i32| std::path::Path::new(&format!("/proc/self/task/{tid}")).exists();
    assert!(tids.iter().all(alive));
    let awake = std::sync::Arc::clone(awake);
    drop(pool);
    assert!(awake.any_owed(), "the drop saw the worker without its mask");
    // `/proc` can list a thread for a moment after it was joined.
    eventually("kept for the next pool", || !tids.iter().any(alive));
}

/// Ends the test hooks of a pool when dropped, so that a failed assertion does not leave
/// its workers in one and the pool's drop waiting for them.
#[cfg(target_os = "linux")]
struct EndHooks(std::sync::Arc<crate::awake::Awake>);

#[cfg(target_os = "linux")]
impl Drop for EndHooks {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        self.0.refuse_restore.store(0, Ordering::SeqCst);
        self.0.hold_members.store(false, Ordering::SeqCst);
        self.0.step.store(0, Ordering::SeqCst);
    }
}

/// threadteam-rs#154: a worker that waits in a `rayon::join` of a plain `fork`, or of a
/// callback of `Exec::external`, joins no team. It would sit in the member loop on top of
/// that join: the call would return only after the reservation, and not at all while the
/// system refuses the worker its own mask.
#[cfg(target_os = "linux")]
#[test]
fn a_worker_that_waits_inside_other_work_joins_no_team() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let set = own_cpus();
    if set.len() < 3 {
        eprintln!("skipped: need at least 3 allowed CPUs");
        return;
    }
    for external in [false, true] {
        let pool = Pool::builder()
            .threads(3)
            .acquire_timeout(Duration::from_millis(200))
            .build()
            .unwrap();
        let awake = std::sync::Arc::clone(&pool.awake);
        let _end = EndHooks(std::sync::Arc::clone(&awake));
        let (started, waits) = (AtomicUsize::new(0), AtomicUsize::new(usize::MAX));
        let (go, done) = (AtomicBool::new(false), AtomicBool::new(false));
        // Both halves run at once, on two workers; the first one ends and its worker
        // waits for the other in the join.
        let half = |k: usize| {
            started.fetch_add(1, Ordering::SeqCst);
            while started.load(Ordering::SeqCst) < 2 {
                std::thread::yield_now();
            }
            if k == 0 {
                waits.store(rayon::current_thread_index().unwrap(), Ordering::SeqCst);
            } else {
                while !go.load(Ordering::SeqCst) {
                    std::thread::yield_now();
                }
            }
        };
        std::thread::scope(|s| {
            s.spawn(|| {
                let exec = Exec::new(&pool, 2).unwrap();
                if external {
                    exec.external(|_| {
                        rayon::join(|| half(0), || half(1));
                    });
                } else {
                    exec.fork(2, |k, _| half(k));
                }
                done.store(true, Ordering::SeqCst);
            });
            eventually("one half ended", || {
                waits.load(Ordering::SeqCst) != usize::MAX
            });
            let waiting = waits.load(Ordering::SeqCst);
            let both = Exec::new(&pool, 3).unwrap().team(|_| ());
            let one = Exec::new(&pool, 2).unwrap().team(|t| {
                let id = t.ids[0];
                t.run(|_, _| {});
                awake.refuse_restore_of(id);
                id
            });
            go.store(true, Ordering::SeqCst);
            let started = std::time::Instant::now();
            while !done.load(Ordering::SeqCst) && started.elapsed() < Duration::from_secs(10) {
                std::thread::yield_now();
            }
            let returned = done.load(Ordering::SeqCst);
            // Also lets a call that hangs end, so that the test can fail.
            awake.refuse_restore.store(0, Ordering::SeqCst);
            assert_eq!(both, Err(crate::Refused::Unavailable), "one worker is free");
            assert_ne!(one.expect("one worker is free"), waiting);
            assert!(
                returned,
                "the call waits for the worker, external {external}"
            );
        });
        eventually("the worker gets its mask", || !awake.any_owed());
        assert_eq!(participant_masks_of_workers(&pool), vec![set.clone(); 3]);
    }
}

/// threadteam-rs#154: the restore of a released member fails just when an acquisition that
/// claimed it is undone without a section, and its leader did not see the refusal. The
/// worker stays out all the same; it does not go back to Rayon on the old mask.
#[cfg(target_os = "linux")]
#[test]
fn a_refusal_that_races_an_undone_acquisition_keeps_the_worker_out() {
    use std::sync::atomic::Ordering;
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    }
    let pool = pool(4);
    let awake = std::sync::Arc::clone(&pool.awake);
    let _end = EndHooks(std::sync::Arc::clone(&awake));
    let mut id = usize::MAX;
    Exec::new(&pool, 2)
        .unwrap()
        .team(|t| {
            id = t.ids[0];
            t.run(|_, _| {});
            awake.refuse_restore_of(id);
            awake.step.store(1, Ordering::SeqCst);
        })
        .expect("the workers are free");
    // The member saw the end of its reservation and has not tried its restore.
    eventually("the member is at its restore", || {
        awake.step.load(Ordering::SeqCst) == 2
    });
    let undone = awake
        .acquire(&pool, 1, pool.wait_policy(), 0)
        .expect("the member is idle");
    assert_eq!(undone.ids, [id]);
    drop(undone);
    assert_eq!(awake.step.load(Ordering::SeqCst), 5, "the interleaving ran");
    eventually("the worker is kept out", || awake.is_owed(id));
    awake.refuse_restore.store(0, Ordering::SeqCst);
    eventually("the worker gets its mask", || !awake.any_owed());
    assert_eq!(participant_masks_of_workers(&pool), vec![set; 4]);
}

/// threadteam-rs#154: a restore that fails while a plain broadcast starts. Before the
/// check of the announced broadcast, the call is refused and nothing runs; after it, the
/// broadcast runs, with the worker's share on the CPU it has.
#[cfg(target_os = "linux")]
#[test]
fn a_restore_that_fails_while_a_broadcast_starts() {
    use std::sync::atomic::Ordering;
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    }
    let pool = pool(4);
    let awake = &pool.awake;
    for (step, runs) in [(11, false), (21, true)] {
        let masks = std::sync::Mutex::new(Vec::new());
        let r = std::thread::scope(|s| {
            // In the scope: a failed wait must free the broadcast before the scope joins it.
            let _end = EndHooks(std::sync::Arc::clone(awake));
            let call = Exec::new(&pool, 4)
                .unwrap()
                .team(|t| {
                    let id = t.ids[0];
                    t.run(|_, _| {});
                    awake.step.store(step, Ordering::SeqCst);
                    let call = s.spawn(|| {
                        let exec = Exec::new(&pool, 4).unwrap();
                        exec.broadcast(|_| masks.lock().unwrap().push(own_cpus()))
                    });
                    eventually("the broadcast is at the step", || {
                        awake.step.load(Ordering::SeqCst) == step + 1
                    });
                    awake.refuse_restore_of(id);
                    call
                })
                .expect("the workers are free");
            eventually("the restore fails", || awake.any_owed());
            awake.step.store(step + 2, Ordering::SeqCst);
            eventually("the broadcast returns", || call.is_finished());
            assert!(awake.any_owed(), "the worker is still out");
            call.join().unwrap()
        });
        let mut masks = masks.into_inner().unwrap();
        masks.sort_by_key(Vec::len);
        if runs {
            assert_eq!(r, Ok(()));
            assert_eq!(masks.len(), 4);
            assert_eq!(masks[0].len(), 1, "on the CPU it has");
            assert_eq!(masks[1..], vec![set.clone(); 3]);
        } else {
            assert_eq!(r, Err(crate::Refused::Unavailable));
            assert!(masks.is_empty(), "nothing runs");
        }
        eventually("the worker gets its mask", || !awake.any_owed());
        assert_eq!(participant_masks_of_workers(&pool), vec![set.clone(); 4]);
    }
}

/// An acquisition timeout that no `Instant` can be added to.
#[test]
fn the_longest_acquisition_timeout_opens_a_team() {
    let pool = Pool::builder()
        .threads(3)
        .acquire_timeout(Duration::MAX)
        .build()
        .unwrap();
    for _ in 0..2 {
        let size = Exec::new(&pool, 3).unwrap().team(|t| t.size().get());
        assert_eq!(size, Ok(3));
    }
    let team = pool.into_team(3).expect("the workers are free");
    assert_eq!(team.size().get(), 3);
}

/// threadteam-rs#154: a plain broadcast that is already queued on a worker when the
/// restore of that worker is refused. Nobody else can run that share and the others may
/// wait for it in a barrier: the worker runs it on the CPU it has, and stays out.
#[cfg(target_os = "linux")]
#[test]
fn a_waiting_broadcast_runs_when_a_restore_fails() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    }
    let pool = pool(4);
    let awake = &pool.awake;
    let _end = EndHooks(std::sync::Arc::clone(awake));
    for round in 0..20 {
        for refuse in [true, false] {
            let (arrived, done) = (AtomicUsize::new(0), AtomicBool::new(false));
            let masks = std::sync::Mutex::new(Vec::new());
            std::thread::scope(|s| {
                let waiting = Exec::new(&pool, 4)
                    .unwrap()
                    .team(|t| {
                        t.run(|_, _| {});
                        let waiting = s.spawn(|| {
                            let r = Exec::new(&pool, 4).unwrap().broadcast(|_| {
                                masks.lock().unwrap().push(own_cpus());
                                // A barrier: no share ends before all have started.
                                arrived.fetch_add(1, Ordering::SeqCst);
                                while arrived.load(Ordering::SeqCst) < 4 {
                                    std::thread::yield_now();
                                }
                            });
                            done.store(true, Ordering::SeqCst);
                            r
                        });
                        // The free worker runs its share: the call is past its check, and
                        // Rayon queues the shares of all workers together.
                        eventually("the free worker is in the broadcast", || {
                            arrived.load(Ordering::SeqCst) == 1
                        });
                        assert!(!done.load(Ordering::SeqCst), "three workers are held");
                        if refuse {
                            awake.refuse_restore.store(set[2] + 1, Ordering::SeqCst);
                        }
                        waiting
                    })
                    .expect("the workers are free");
                let started = std::time::Instant::now();
                while !done.load(Ordering::SeqCst) && started.elapsed() < Duration::from_secs(10) {
                    std::thread::yield_now();
                }
                let returned = done.load(Ordering::SeqCst);
                if refuse {
                    assert!(!returned || awake.any_owed(), "the worker is still out");
                    if returned {
                        let next = Exec::new(&pool, 4).unwrap().broadcast(|_| {});
                        assert_eq!(next, Err(crate::Refused::Unavailable));
                    }
                }
                // Also lets a broadcast that hangs end, so that the test can fail.
                awake.refuse_restore.store(0, Ordering::SeqCst);
                let r = waiting.join().unwrap();
                assert!(
                    returned,
                    "round {round}: the broadcast waits for the worker"
                );
                assert_eq!(r, Ok(()));
            });
            let mut masks = masks.into_inner().unwrap();
            masks.sort_by_key(Vec::len);
            let mut want = vec![set.clone(); 4];
            if refuse {
                want[0] = vec![set[2]];
            }
            assert_eq!(masks, want, "round {round}");
            eventually("the worker gets its mask", || !awake.any_owed());
        }
    }
    assert_eq!(participant_masks_of_workers(&pool), vec![set; 4]);
}

/// threadteam-rs#154: a library that calls `rayon::broadcast` inside `Exec::external` needs
/// every worker, also one outside the team that the system refuses its own mask. That
/// worker runs its share on the CPU it has, and stays out.
#[cfg(target_os = "linux")]
#[test]
fn a_rayon_broadcast_in_external_reaches_a_worker_without_its_mask() {
    use std::sync::atomic::Ordering;
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    }
    for team_token in [false, true] {
        let pool = pool(4);
        let awake = std::sync::Arc::clone(&pool.awake);
        let _end = EndHooks(std::sync::Arc::clone(&awake));
        Exec::new(&pool, 4)
            .unwrap()
            .team(|t| {
                t.run(|_, _| {});
                awake.refuse_restore.store(set[2] + 1, Ordering::SeqCst);
            })
            .expect("the workers are free");
        eventually("the restore fails", || awake.any_owed());
        // Ends a call that hangs, so that the test can fail.
        let (send, done) = std::sync::mpsc::channel::<()>();
        let watch = {
            let awake = std::sync::Arc::clone(&awake);
            std::thread::spawn(move || {
                let hung = done.recv_timeout(Duration::from_secs(10)).is_err();
                if hung {
                    awake.refuse_restore.store(0, Ordering::SeqCst);
                }
                hung
            })
        };
        let call = |exec: Exec<'_>| exec.external(|_| rayon::broadcast(|_| own_cpus()));
        let mut masks = if team_token {
            let team = pool.into_team(3).expect("two workers are free");
            call(team.exec(3))
        } else {
            call(Exec::new(&pool, 4).unwrap())
        };
        let _ = send.send(());
        assert!(!watch.join().unwrap(), "waits for the worker");
        assert!(awake.any_owed(), "the worker is still out");
        masks.sort_by_key(Vec::len);
        let full = set.clone();
        assert_eq!(masks, [vec![set[2]], full.clone(), full.clone(), full]);
    }
}

/// threadteam-rs#154: a plain broadcast that waits for the members of a team does not keep
/// the one free worker from plain work, which the leader may need before it releases them.
#[cfg(target_os = "linux")]
#[test]
fn a_waiting_broadcast_leaves_the_free_worker_free() {
    // Another thread, which a failure leaves behind: it hangs then.
    let (send, done) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (pool, ran) = (pool(4), AtomicUsize::new(0));
        let r = std::thread::scope(|s| {
            Exec::new(&pool, 4)
                .unwrap()
                .team(|_| {
                    let waiting = s.spawn(|| {
                        Exec::new(&pool, 4).unwrap().broadcast(|_| {
                            ran.fetch_add(1, Ordering::SeqCst);
                        })
                    });
                    eventually("the free worker takes its job", || {
                        ran.load(Ordering::SeqCst) == 1
                    });
                    Exec::new(&pool, 4).unwrap().fork(4, |_, _| {});
                    waiting
                })
                .expect("the workers are free")
                .join()
                .unwrap()
        });
        let _ = send.send(r);
    });
    assert_eq!(done.recv_timeout(Duration::from_secs(10)), Ok(Ok(())));
}

/// threadteam-rs#154: a member that is lent to `Exec::external` takes its job of a waiting
/// plain broadcast, and is taken back while the others of its team stay reserved. It does
/// not wait for them in that job: its team would wait for it forever.
#[cfg(target_os = "linux")]
#[test]
fn a_lent_member_comes_back_from_a_waiting_broadcast() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    for _ in 0..20 {
        // Another thread, which a failure leaves behind: it hangs then.
        let (send, done) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let team = pool(4).into_team(4).expect("the workers are free");
            let pool = team.pool();
            let (ran, returned) = (AtomicUsize::new(0), AtomicBool::new(false));
            let r = std::thread::scope(|s| {
                let waiting = s.spawn(|| {
                    let r = Exec::new(pool, 4).unwrap().broadcast(|_| {
                        ran.fetch_add(1, Ordering::SeqCst);
                    });
                    returned.store(true, Ordering::SeqCst);
                    r
                });
                // The jobs of the three held workers are queued with it.
                eventually("the free worker takes its job", || {
                    ran.load(Ordering::SeqCst) == 1
                });
                assert!(!returned.load(Ordering::SeqCst), "three workers are held");
                team.exec(4).fork(2, |i, mut half| {
                    if i == 0 {
                        // Long enough for the lent member to take its job and sleep.
                        half.reborrow()
                            .external(|_| std::thread::sleep(Duration::from_millis(5)));
                        half.broadcast(|_| {}).expect("a team token");
                    }
                });
                let _ = send.send(None);
                // Every member serves its job now, if the broadcast still waits.
                while !returned.load(Ordering::SeqCst) {
                    team.exec(4)
                        .external(|_| std::thread::sleep(Duration::from_millis(5)));
                }
                waiting.join().unwrap()
            });
            let _ = send.send(Some((r, ran.load(Ordering::SeqCst))));
        });
        let next = || done.recv_timeout(Duration::from_secs(10));
        assert_eq!(next(), Ok(None), "the team waits for its lent member");
        assert_eq!(next(), Ok(Some((Ok(()), 4))));
    }
}

/// threadteam-rs#154: the restore of a released worker fails after an acquisition found
/// no worker owed its mask, and before it came to that worker. The other three are all
/// it needs, but they are the last ones that serve Rayon: it is refused.
#[cfg(target_os = "linux")]
#[test]
fn an_acquisition_that_races_a_failing_restore_leaves_a_worker() {
    use std::sync::atomic::Ordering;
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    }
    let mut pool = pool(4);
    let awake = std::sync::Arc::clone(&pool.awake);
    let _end = EndHooks(std::sync::Arc::clone(&awake));
    for into_team in [false, true] {
        Exec::new(&pool, 2)
            .unwrap()
            .team(|t| {
                t.run(|_, _| {});
                awake.refuse_restore.store(set[1] + 1, Ordering::SeqCst);
                awake.hold_members.store(true, Ordering::SeqCst);
                // The member is in the hold, or parked, before the release.
                std::thread::sleep(Duration::from_millis(5));
            })
            .expect("the workers are free");
        assert!(!awake.any_owed(), "the restore is delayed");
        awake.owe_in_acquire.store(true, Ordering::SeqCst);
        if into_team {
            let err = pool.into_team(4).expect_err("no worker would be left");
            assert_eq!(err.reason(), crate::Refused::Unavailable);
            pool = err.into_pool();
        } else {
            let r = Exec::new(&pool, 4).unwrap().team(|_| ());
            assert_eq!(r, Err(crate::Refused::Unavailable));
        }
        assert!(awake.any_owed(), "still out");
        assert_eq!(own_cpus(), set, "the leader has its set");
        // The reservation is undone: a team that leaves a worker opens, and plain
        // work runs beside it.
        Exec::new(&pool, 3)
            .unwrap()
            .team(|_| Exec::new(&pool, 4).unwrap().fork(4, |_, _| {}))
            .expect("two workers are free beside the last one");
        awake.refuse_restore.store(0, Ordering::SeqCst);
        eventually("the worker gets its mask", || !awake.any_owed());
        assert_eq!(participant_masks_of_workers(&pool), vec![set.clone(); 4]);
    }
    let team = pool.into_team(4).expect("all workers are back");
    let want: Vec<Vec<usize>> = set[..4].iter().map(|&c| vec![c]).collect();
    assert_eq!(masks_in(team.exec(4)), want);
}

/// threadteam-rs#154: an acquisition has reserved all it needs while the one worker it
/// leaves has been released but has not come to its restore. It opens when the restore
/// succeeds and is refused when that fails.
#[cfg(target_os = "linux")]
#[test]
fn an_acquisition_waits_for_the_restore_of_the_worker_it_leaves() {
    use std::sync::atomic::Ordering;
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    }
    let pool = Pool::builder()
        .threads(4)
        .idle_spin(Duration::from_secs(10))
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    let awake = &pool.awake;
    let _end = EndHooks(std::sync::Arc::clone(awake));
    for refuse in [true, false] {
        // All four workers are pinned members. The second leader is another thread with
        // the whole set: this one is on one CPU inside its scope.
        Exec::new(&pool, 4)
            .unwrap()
            .team(|a| {
                a.run(|_, _| {});
                let second = || {
                    assert!(set_own_cpus(&set));
                    Exec::new(&pool, 2)
                        .unwrap()
                        .team(|b| {
                            b.run(|_, _| {});
                            if refuse {
                                awake.refuse_restore_of(3);
                            }
                            awake.hold_members.store(true, Ordering::SeqCst);
                            // Every member is in the hold, or parked, before the release.
                            std::thread::sleep(Duration::from_millis(5));
                        })
                        .expect("the fourth worker is free");
                };
                std::thread::scope(|s| s.spawn(second).join().unwrap());
            })
            .expect("the workers are free");
        assert_eq!(awake.owed_masks(), 4, "no member came to its restore");
        let r = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(20));
                awake.hold_members.store(false, Ordering::SeqCst);
            });
            Exec::new(&pool, 4).unwrap().team(|t| {
                // Slots are claimed in order, so the last one is left.
                let mut ids = t.ids.to_vec();
                ids.sort_unstable();
                assert_eq!(ids, [0, 1, 2]);
            })
        });
        let want = if refuse {
            Err(crate::Refused::Unavailable)
        } else {
            Ok(())
        };
        assert_eq!(r, want);
        awake.refuse_restore.store(0, Ordering::SeqCst);
        eventually("every worker has its mask", || {
            !awake.any_owed() && awake.owed_masks() == 0
        });
        assert_eq!(participant_masks_of_workers(&pool), vec![set.clone(); 4]);
    }
}

/// threadteam-rs#154: the budget is split four ways in turn, `[8, 4, 2, 2]` at 16
/// participants among them. Every participant reads its mask and its own count of
/// affinity writes in every layout: the masks are right and the count never moves.
#[cfg(target_os = "linux")]
#[test]
fn a_cycle_of_layouts_writes_no_affinity_on_any_participant() {
    let set = own_cpus();
    let Some(width) = [16, 8, 4].into_iter().find(|&w| w <= set.len()) else {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    };
    eprintln!("width {width}");
    let unit = width / 4;
    let mixed = if unit > 1 {
        vec![2 * unit, unit, unit / 2, unit / 2]
    } else {
        vec![2, 1, 1]
    };
    let layouts = [vec![unit; 4], vec![2 * unit; 2], mixed, vec![width]];
    let team = pool(width).into_team(width).expect("an idle pool");
    let writes = || {
        let seen = std::sync::Mutex::new(vec![0; width]);
        team.exec(width)
            .broadcast(|i| seen.lock().unwrap()[i] = crate::pin::affinity_writes())
            .unwrap();
        seen.into_inner().unwrap()
    };
    let before = writes();
    assert!(before.iter().all(|&n| n > 0), "the counter sees the pins");
    for round in 0..25 {
        for layout in &layouts {
            for scope in [false, true] {
                let seen = std::sync::Mutex::new(Vec::new());
                let starts: Vec<usize> = (0..layout.len())
                    .map(|g| layout[..g].iter().sum())
                    .collect();
                team.exec(width)
                    .fork_sized(layout, |g, mut group| {
                        let note =
                            |i: usize| seen.lock().unwrap().push((starts[g] + i, own_cpus()));
                        if scope {
                            group.team(|t| t.run(|i, _| note(i))).unwrap();
                        } else {
                            group.broadcast(note).unwrap();
                        }
                    })
                    .unwrap();
                let mut seen = seen.into_inner().unwrap();
                seen.sort();
                let want: Vec<_> = (0..width).map(|k| (k, vec![set[k]])).collect();
                assert_eq!(seen, want, "round {round}, layout {layout:?}");
            }
        }
    }
    assert_eq!(writes(), before, "affinity writes per participant");
}

/// The masks of a pool's workers outside any team.
#[cfg(target_os = "linux")]
fn participant_masks_of_workers(pool: &Pool) -> Vec<Vec<usize>> {
    pool.inner().broadcast(|_| own_cpus())
}

/// threadteam-rs#154: members lent by `external` are back on their CPUs in the
/// next section, without a new root scope, also when the call unwinds; so is the
/// member that leads a `fork` child and calls `external` itself.
#[cfg(target_os = "linux")]
#[test]
fn lent_members_are_pinned_again_before_team_work() {
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    }
    let team = pool(4).into_team(4).expect("an idle pool");
    let want: Vec<Vec<usize>> = set[..4].iter().map(|&c| vec![c]).collect();
    let mut exec = team.exec(4);
    let nap = || std::thread::sleep(Duration::from_millis(5));
    for round in 0..20 {
        let inside = exec.reborrow().external(|_| {
            nap();
            own_cpus()
        });
        assert_eq!(inside, set, "lent work runs on the whole set");
        assert_eq!(masks_in(exec.reborrow()), want, "round {round}");
    }
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        exec.reborrow().external(|_| {
            nap();
            panic!("boom")
        })
    }));
    assert!(r.is_err());
    assert_eq!(masks_in(exec.reborrow()), want, "after an unwind");
    let after = std::sync::Mutex::new(Vec::new());
    exec.reborrow().fork(2, |k, mut child| {
        if k == 1 {
            let wide = child.reborrow().external(|_| own_cpus());
            after.lock().unwrap().push((wide, own_cpus()));
        }
    });
    let after = after.into_inner().unwrap();
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].0, set);
    assert_eq!(after[0].1.len(), 1, "the child's leader goes on pinned");
    assert_eq!(masks_in(exec), want);
}

/// threadteam-rs#77: a root scope of *another* pool entered while this thread
/// leads a `Team` reads the one-CPU mask and places nobody: another pool's members
/// would otherwise be mapped onto the CPUs of a team that is still using them.
#[test]
fn a_root_scope_of_another_pool_places_nobody_on_a_held_leader() {
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!("skipped: need at least 4 allowed CPUs");
        return;
    }
    let team = pool(2).into_team(2).expect("an idle pool");
    let mut exec = team.exec(2);
    exec.reborrow().for_ranges(2, NonZeroUsize::MIN, |_r| {});
    assert_eq!(own_cpus(), vec![set[0]], "the token's leader is home");
    let other = pool(3);
    let skips = other.pin_skips();
    Exec::new(&other, 3)
        .expect("a token of another pool")
        .team(|_| {})
        .expect("a root scope of another pool opens");
    assert_eq!(
        other.pin_skips(),
        skips + 1,
        "a one-CPU leader places no member of another pool"
    );
    assert_eq!(own_cpus(), vec![set[0]], "and the token's pin is untouched");
    drop(exec);
    drop(team);
    assert_eq!(own_cpus(), set, "the team gives the caller its set back");
}

/// The region's own `proc_bind` clause pins the members, not only the place
/// map: over one-CPU places a pool whose first entry is `Close` puts the second
/// participant on `S[1]`; a region with the clause `Spread` puts it on the first
/// place of the second half of `S`, and the clause `Unpinned` leaves it unpinned.
#[test]
fn a_region_clause_decides_the_pin() {
    let set = own_cpus();
    if set.len() < 4 {
        eprintln!(
            "skipped: needs 4 allowed CPUs, this process has {}",
            set.len()
        );
        return;
    }
    let pool = Pool::builder()
        .threads(2)
        .proc_bind(&[ProcBind::Close])
        .idle_spin(Duration::ZERO)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    let member = |clause: Option<ProcBind>| {
        let seen = std::sync::Mutex::new(Vec::new());
        let mut exec = Exec::new(&pool, 2).expect("a two-wide token");
        if let Some(clause) = clause {
            exec = exec.proc_bind(clause);
        }
        exec.team(|mut team| {
            team.reborrow().run_with(|p| {
                seen.lock().unwrap().push((p.index(), own_cpus()));
            });
        })
        .expect("an idle pool");
        let mut rows = seen.into_inner().unwrap();
        rows.sort_by_key(|&(index, _)| index);
        rows.remove(1).1
    };
    assert_eq!(member(None), vec![set[1]], "the pool's entry");
    assert_eq!(member(Some(ProcBind::Close)), vec![set[1]]);
    assert_eq!(
        member(Some(ProcBind::Spread)),
        vec![set[set.len() / 2]],
        "the region's own clause pins"
    );
    assert_eq!(member(Some(ProcBind::Unpinned)), set, "unpinned keeps S");
}
