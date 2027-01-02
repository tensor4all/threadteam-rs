//! Workspace acceptance on one host (v1 specification §9): injected
//! topologies and recording sections, never a timing.

use super::*;
use crate::places::tests::{epyc_nps1, xeon_llc_is_node, xeon_snc2};
use crate::{CoreId, Exec, Pool, ProcBind, Team, TeamExec, Topology};
use std::collections::HashMap;
use std::sync::atomic::AtomicUsize;
use std::sync::Mutex;
use std::thread::ThreadId;
use std::time::Duration;

const MIB: usize = 1 << 20;
const CPUS16: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

fn layout(size: usize) -> Layout {
    Layout::from_size_align(size, 64).unwrap()
}

fn req(member: usize, domain: Option<usize>) -> WorkspaceReq {
    WorkspaceReq {
        per_member: layout(member),
        per_domain: domain.map(layout),
    }
}

fn team_with(width: usize, limit: Option<usize>) -> Team {
    let mut b = Pool::builder()
        .threads(width)
        .topology(xeon_llc_is_node())
        .acquire_timeout(Duration::from_secs(10));
    if let Some(l) = limit {
        b = b.workspace_limit(l);
    }
    b.build().unwrap().into_team(width).expect("an idle pool")
}

/// Runs `f` on the team's token scope placed over the synthetic 16-CPU Xeon.
fn placed<R>(
    team: &Team,
    width: usize,
    cpus: &[usize],
    bind: ProcBind,
    f: impl FnOnce(TeamExec<'_>) -> R,
) -> R {
    team.exec(width)
        .team(|t| f(t.placed_on(cpus, bind)))
        .unwrap()
}

fn grown(team: &Team) -> Vec<(ThreadId, usize)> {
    team.core
        .workspace
        .grown
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

#[test]
fn a_plain_pool_token_has_no_workspace() {
    // A generous acquisition timeout: a cold member may be slow to wake on a loaded runner.
    let pool = Pool::builder()
        .threads(2)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    Exec::new(&pool, 2)
        .unwrap()
        .team(|mut t| {
            assert_eq!(
                t.reserve(&req(4096, None)).unwrap_err(),
                WorkspaceError::NoWorkspace
            );
        })
        .unwrap();
}

#[test]
fn invalid_requests_are_refused_before_anything_is_held() {
    let team = team_with(2, None);
    placed(&team, 2, &CPUS16, ProcBind::Spread, |mut t| {
        let mut bad =
            |r: WorkspaceReq| matches!(t.reserve(&r), Err(WorkspaceError::InvalidRequest(_)));
        assert!(bad(WorkspaceReq {
            per_member: Layout::from_size_align(0, 1).unwrap(),
            per_domain: None
        }));
        assert!(bad(WorkspaceReq {
            per_member: Layout::from_size_align(8, 2 * page_size()).unwrap(),
            per_domain: None
        }));
        assert!(bad(WorkspaceReq {
            per_member: layout(8),
            per_domain: Some(Layout::from_size_align(0, 1).unwrap())
        }));
    });
    assert_eq!(team.workspace_stats().entries, 0);
}

#[test]
fn cold_grow_is_once_on_each_users_own_thread_and_warm_calls_neither_grow_nor_dispatch_extra() {
    let team = team_with(4, None);
    let gens = || team.pool().awake.generations();
    let r = req(MIB, Some(2 * MIB));
    // (thread, scratch, panel, rank, domain) of every participant.
    type Seen = (ThreadId, usize, usize, usize, DomainKey);
    let run = |t: &mut TeamExec<'_>| -> (Vec<Seen>, usize, usize) {
        let seen = Mutex::new(vec![None; 4]);
        let before = gens();
        let mut res = t.reserve(&r).unwrap();
        // `reserve` dispatches nothing.
        assert_eq!(gens(), before);
        res.run_with(|p, ws| {
            let place = ws.place();
            let panel = ws.domain_panel();
            let s = ws.member_scratch();
            assert_eq!(s.len(), MIB);
            assert_eq!(s.as_ptr() as usize % page_size(), 0);
            assert!(panel.len() >= 2 * MIB);
            // The consumer's first write decides placement.
            s[0].write(p.index() as u8);
            seen.lock().unwrap()[p.index()] = Some((
                std::thread::current().id(),
                s.as_ptr() as usize,
                panel.as_ptr() as usize,
                place.domain_rank,
                place.domain,
            ));
        })
        .unwrap();
        // One dispatch for the whole call, grow phase included.
        let dispatches = gens() - before;
        let n = grown(&team).len();
        (
            seen.into_inner().unwrap().into_iter().flatten().collect(),
            dispatches,
            n,
        )
    };
    let mut seen_cold = Vec::new();
    team.exec(4)
        .team(|t| {
            let mut t = t.placed_on(&CPUS16, ProcBind::Spread);
            let (seen, dispatches, entries) = run(&mut t);
            assert_eq!(seen.len(), 4);
            let domains: Vec<_> = {
                let mut d: Vec<_> = seen.iter().map(|s| s.4).collect();
                d.dedup();
                d
            };
            // Four slots and one panel per domain, each grown once.
            assert_eq!(entries, 4 + t.domains().len());
            assert_eq!(dispatches, 3, "one section, three dispatched members");
            let log: HashMap<usize, ThreadId> =
                grown(&team).into_iter().map(|(t, p)| (p, t)).collect();
            for (tid, scratch, panel, rank, _) in &seen {
                assert_eq!(log[scratch], *tid, "a slot is grown by its own participant");
                if *rank == 0 {
                    assert_eq!(log[panel], *tid, "a panel by its domain's rank 0");
                }
            }
            // Members of one domain share the panel; domains have their own.
            for a in &seen {
                for b in &seen {
                    assert_eq!(a.2 == b.2, a.4 == b.4);
                    assert!(a.1 == b.1 || a.1.abs_diff(b.1) >= MIB, "slots overlap");
                    if a.1 != b.1 {
                        assert!(a.1.abs_diff(b.1) >= MIB);
                    }
                }
            }
            assert!(!domains.is_empty());
            seen_cold = seen;
            // Warm: same scratch, no grow, one dispatch.
            let (seen, dispatches, entries_now) = run(&mut t);
            assert_eq!(entries_now, entries);
            assert_eq!(dispatches, 3);
            assert_eq!(
                seen.iter().map(|s| (s.1, s.2)).collect::<Vec<_>>(),
                seen_cold.iter().map(|s| (s.1, s.2)).collect::<Vec<_>>()
            );
        })
        .unwrap();
    let stats = team.workspace_stats();
    assert_eq!(stats.entries, 4 + 2);
    assert_eq!(stats.retained_bytes, 4 * MIB + 2 * 2 * MIB);
}

#[test]
fn a_cap_check_is_exact_and_an_oversized_request_reports_all_three_numbers() {
    // Two participants, 1 MiB each: exactly 2 MiB fits a 2 MiB cap.
    let team = team_with(2, Some(2 * MIB));
    placed(&team, 2, &CPUS16, ProcBind::Spread, |mut t| {
        t.reserve(&req(MIB, None))
            .unwrap()
            .run_with(|_, _| {})
            .unwrap();
    });
    assert_eq!(team.workspace_stats().retained_bytes, 2 * MIB);
    // A request that alone needs 4 MiB: refused, nothing cleared, nothing grown.
    let n = grown(&team).len();
    placed(&team, 2, &CPUS16, ProcBind::Spread, |mut t| {
        let err = t.reserve(&req(2 * MIB, None)).unwrap_err();
        assert_eq!(
            err,
            WorkspaceError::ExceedsCap {
                configured: 2 * MIB,
                retained: 2 * MIB,
                required: 4 * MIB
            }
        );
    });
    assert_eq!(grown(&team).len(), n);
    assert_eq!(team.workspace_stats().retained_bytes, 2 * MIB);
}

#[test]
fn node_switching_under_pressure_clears_idle_entries_and_succeeds() {
    // The spec's example scaled down: a 100-unit cap, 64 units on each of two
    // nodes in succession. Here 2 MiB cap, one participant of 1.5 MiB... use
    // two participants of 1 MiB per node.
    let team = team_with(2, Some(2 * MIB));
    let r = req(MIB, None);
    // Both participants on node 0 (mask 0..8), then both on node 1 (8..16).
    placed(&team, 2, &CPUS16[..8], ProcBind::Close, |mut t| {
        assert!(t.places().iter().all(|p| p.node == t.places()[0].node));
        t.reserve(&r).unwrap().run_with(|_, _| {}).unwrap();
    });
    let first = team.workspace_stats();
    assert_eq!((first.entries, first.retained_bytes), (2, 2 * MIB));
    placed(&team, 2, &CPUS16[8..], ProcBind::Close, |mut t| {
        assert!(t.places().iter().all(|p| p.node == t.places()[0].node));
        t.reserve(&r).unwrap().run_with(|_, _| {}).unwrap();
    });
    let second = team.workspace_stats();
    assert_eq!((second.entries, second.retained_bytes), (2, 2 * MIB));
    // Back to node 0: the idle node-1 entries go, the call succeeds again.
    placed(&team, 2, &CPUS16[..8], ProcBind::Close, |mut t| {
        t.reserve(&r).unwrap().run_with(|_, _| {}).unwrap();
    });
    assert_eq!(team.workspace_stats().retained_bytes, 2 * MIB);
}

#[test]
fn a_node_that_becomes_unknown_takes_other_entries() {
    let team = team_with(2, None);
    let r = req(MIB, None);
    placed(&team, 2, &CPUS16, ProcBind::Close, |mut t| {
        assert!(!t.places()[0].node.is_unknown());
        t.reserve(&r).unwrap().run_with(|_, _| {}).unwrap();
    });
    assert_eq!(team.workspace_stats().entries, 2);
    // CPUs the topology does not list: the map is unknown.
    placed(&team, 2, &[100, 101], ProcBind::Close, |mut t| {
        assert!(t.places().iter().all(|p| p.node.is_unknown()));
        t.reserve(&r).unwrap().run_with(|_, _| {}).unwrap();
    });
    assert_eq!(team.workspace_stats().entries, 4);
}

#[test]
fn an_allocation_failure_returns_before_consumer_code_and_the_retry_completes() {
    let team = team_with(4, None);
    let ran = AtomicUsize::new(0);
    team.fail_workspace_alloc_after(Some(1));
    placed(&team, 4, &CPUS16, ProcBind::Spread, |mut t| {
        let mut res = t.reserve(&req(MIB, None)).unwrap();
        let err = res.run_with(|_, _| {
            ran.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(err, Err(WorkspaceError::Alloc { bytes: MIB }));
        assert_eq!(ran.load(Ordering::SeqCst), 0, "the output is untouched");
        team.fail_workspace_alloc_after(None);
        // The same reservation completes: only the missing entries grow.
        res.run_with(|_, _| {
            ran.fetch_add(1, Ordering::SeqCst);
        })
        .unwrap();
    });
    assert_eq!(ran.load(Ordering::SeqCst), 4);
    let s = team.workspace_stats();
    assert_eq!((s.entries, s.retained_bytes), (4, 4 * MIB));
}

#[test]
fn nested_children_get_entries_disjoint_from_the_live_parent_and_from_each_other() {
    let team = team_with(4, None);
    let r = req(MIB, Some(MIB));
    let ranges: Mutex<Vec<(&'static str, usize, usize)>> = Mutex::new(Vec::new());
    placed(&team, 4, &CPUS16, ProcBind::Spread, |mut t| {
        let mut parent = t.reserve(&r).unwrap();
        parent
            .run_with(|p, ws| {
                let s = ws.member_scratch();
                let ptr = s.as_ptr() as usize;
                s.iter_mut().take(8).for_each(|b| {
                    b.write(0xA0 + p.index() as u8);
                });
                ranges.lock().unwrap().push(("parent", ptr, MIB));
                if ws.place().domain_rank == 0 {
                    ranges.lock().unwrap().push((
                        "parent-panel",
                        ws.domain_panel().as_ptr() as usize,
                        MIB,
                    ));
                }
            })
            .unwrap();
        parent
            .split(&[2, 2], |c, mut child| {
                let mut res = child.reserve(&r).unwrap();
                res.run_with(|p, ws| {
                    let s = ws.member_scratch();
                    s.iter_mut().take(8).for_each(|b| {
                        b.write(0xC0 + 16 * c as u8 + p.index() as u8);
                    });
                    ranges
                        .lock()
                        .unwrap()
                        .push(("child", s.as_ptr() as usize, MIB));
                    if ws.place().domain_rank == 0 {
                        ranges.lock().unwrap().push((
                            "child-panel",
                            ws.domain_panel().as_ptr() as usize,
                            MIB,
                        ));
                    }
                })
                .unwrap();
            })
            .unwrap();
    });
    let all = ranges.into_inner().unwrap();
    assert!(all.iter().any(|r| r.0 == "child") && all.iter().any(|r| r.0 == "parent"));
    for (i, a) in all.iter().enumerate() {
        for b in &all[i + 1..] {
            assert!(
                a.1 + a.2 <= b.1 || b.1 + b.2 <= a.1,
                "{} and {} overlap",
                a.0,
                b.0
            );
        }
    }
    // The parent's live data survived its children: its slots were not
    // cleared, regrown or handed on (idle now, still there).
    placed(&team, 4, &CPUS16, ProcBind::Spread, |mut t| {
        t.reserve(&r)
            .unwrap()
            .run_with(|p, ws| {
                let s = ws.member_scratch();
                for b in &s[..8] {
                    assert_eq!(unsafe { b.assume_init() }, 0xA0 + p.index() as u8);
                }
            })
            .unwrap();
    });
}

#[test]
fn limits_clear_and_stats_follow_the_spec() {
    let mut team = team_with(2, Some(8 * MIB));
    assert_eq!(team.workspace_stats().limit, 8 * MIB);
    placed(&team, 2, &CPUS16, ProcBind::Spread, |mut t| {
        t.reserve(&req(MIB, Some(MIB)))
            .unwrap()
            .run_with(|_, _| {})
            .unwrap();
    });
    let s = team.workspace_stats();
    assert!(s.entries >= 3 && s.retained_bytes == s.entries * MIB);
    // A limit above the retained bytes keeps the entries.
    team.set_workspace_limit(4 * MIB);
    assert_eq!(team.workspace_stats().entries, s.entries);
    // A limit below them clears the idle ones first.
    team.set_workspace_limit(MIB / 2);
    let s = team.workspace_stats();
    assert_eq!((s.entries, s.retained_bytes, s.limit), (0, 0, MIB / 2));
    // `clear` keeps the configured limit.
    team.set_workspace_limit(3 * MIB);
    placed(&team, 2, &CPUS16, ProcBind::Spread, |mut t| {
        t.reserve(&req(MIB, None))
            .unwrap()
            .run_with(|_, _| {})
            .unwrap();
    });
    assert_eq!(team.workspace_stats().entries, 2);
    team.clear_workspace();
    let s = team.workspace_stats();
    assert_eq!((s.entries, s.retained_bytes, s.limit), (0, 0, 3 * MIB));
}

#[test]
fn an_entry_held_by_a_live_reservation_is_never_cleared_by_pressure() {
    // Cap 3 MiB: the parent holds 2 MiB (2 slots); a child needing 2 MiB more
    // cannot clear them and gets `ExceedsCap` with the live bytes as retained.
    let team = team_with(2, Some(3 * MIB));
    let r = req(MIB, None);
    placed(&team, 2, &CPUS16, ProcBind::Spread, |mut t| {
        let mut parent = t.reserve(&r).unwrap();
        parent.run_with(|_, _| {}).unwrap();
        parent.fork(1, |_, mut child| {
            let err = child.reserve(&r).unwrap_err();
            assert_eq!(
                err,
                WorkspaceError::ExceedsCap {
                    configured: 3 * MIB,
                    retained: 2 * MIB,
                    required: 2 * MIB
                }
            );
        });
    });
}

fn with_sizes(mut t: Topology, l3: usize, l2: usize) -> Topology {
    let cpus: Vec<CoreId> = t.cpus().iter().map(|&c| CoreId::new(c)).collect();
    let l3s: Vec<(CoreId, usize)> = cpus.iter().map(|&c| (c, l3)).collect();
    t = t
        .with_l2_bytes(&l3s.iter().map(|&(c, _)| (c, l2)).collect::<Vec<_>>())
        .unwrap();
    t.with_llc_bytes_everywhere(l3)
}

#[test]
fn the_default_cap_follows_the_topology_with_a_floor() {
    let keys = |n: usize| -> Vec<DomainKey> { (0..n).map(DomainKey::from_index).collect() };
    // Xeon, one L3 per socket (36 MiB), 1 MiB L2: two domains, 16 participants.
    let xeon = with_sizes(xeon_llc_is_node(), 36 * MIB, MIB);
    assert_eq!(default_limit(&xeon, &keys(2), 16), (2 * 72 + 2 * 16) * MIB);
    // The floor holds for a small team, and for unknown domains and sizes.
    assert_eq!(default_limit(&xeon, &keys(2), 1), (2 * 72 + 2) * MIB);
    assert_eq!(default_limit(&xeon, &[DomainKey::UNKNOWN], 4), CAP_FLOOR);
    assert_eq!(default_limit(&xeon_llc_is_node(), &keys(2), 16), CAP_FLOOR);
    // SNC2: four domains (the L3 is cut at the node boundary).
    let snc2 = with_sizes(xeon_snc2(), 36 * MIB, MIB);
    assert_eq!(snc2.domain_count(), 4);
    assert_eq!(
        default_limit(&snc2, &keys(4), 16),
        (2 * 4 * 36 + 2 * 16) * MIB
    );
    // EPYC NPS1: four CCX domains of 32 MiB, 512 KiB L2, 64 participants.
    let epyc = with_sizes(epyc_nps1(), 32 * MIB, MIB / 2);
    assert_eq!(epyc.domain_count(), 4);
    assert_eq!(default_limit(&epyc, &keys(4), 64), (2 * 4 * 32 + 64) * MIB);
    // Fewer domains in the team: only those count.
    assert_eq!(default_limit(&epyc, &keys(1), 8), CAP_FLOOR);
    assert_eq!(default_limit(&epyc, &keys(2), 64), (2 * 2 * 32 + 64) * MIB);
}

#[test]
fn a_team_reports_the_floor_without_cache_sizes_and_the_override_otherwise() {
    let team = team_with(2, None);
    assert_eq!(team.workspace_stats().limit, CAP_FLOOR);
    drop(team); // a thread leads one team at a time
    let team = team_with(2, Some(123));
    assert_eq!(team.workspace_stats().limit, 123);
}

#[test]
fn the_default_cap_of_a_team_sums_every_domain_of_the_pool_topology() {
    let snc2 = with_sizes(xeon_snc2(), 36 * MIB, MIB);
    assert_eq!(snc2.domain_count(), 4);
    let team = Pool::builder()
        .threads(2)
        .topology(snc2)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(2)
        .expect("an idle pool");
    assert_eq!(
        team.workspace_stats().limit,
        (2 * 4 * 36 + 2 * 2) * MIB,
        "all four domains of the pool's topology, whatever the token's placement"
    );
}

#[test]
fn a_panel_failure_reports_the_panel_size_and_the_first_failure_wins() {
    let team = team_with(1, None);
    let ran = AtomicUsize::new(0);
    // The slot (first) succeeds, the panel (second) is refused.
    team.fail_workspace_alloc_after(Some(1));
    team.exec(1)
        .team(|mut t| {
            let mut res = t.reserve(&req(MIB, Some(4 * MIB))).unwrap();
            let err = res.run_with(|_, _| {
                ran.fetch_add(1, Ordering::SeqCst);
            });
            assert_eq!(err, Err(WorkspaceError::Alloc { bytes: 4 * MIB }));
            assert_eq!(ran.load(Ordering::SeqCst), 0);
            team.fail_workspace_alloc_after(None);
            res.run_with(|_, _| {
                ran.fetch_add(1, Ordering::SeqCst);
            })
            .unwrap();
        })
        .unwrap();
    assert_eq!(ran.load(Ordering::SeqCst), 1);
}

/// A warm reservation never yields a scratch shorter than requested or a null
/// panel, whatever the previous requests left in the entries: larger, smaller
/// and differently split sizes, with and without a panel.
#[test]
fn a_warm_reservation_never_yields_a_short_scratch_or_a_null_panel() {
    let team = team_with(2, None);
    let ran = AtomicUsize::new(0);
    let sizes = [
        (4096, Some(8192)),
        (8192, Some(4096)),
        (4096, None),
        (MIB, Some(4096)),
        (4096, Some(MIB)),
        (4096, Some(MIB)),
        (MIB, Some(MIB)),
    ];
    team.exec(2)
        .team(|mut t| {
            for (member, domain) in sizes {
                let mut r = t.reserve(&req(member, domain)).unwrap();
                for _ in 0..2 {
                    r.run_with(|_, ws| {
                        assert_eq!(ws.member_scratch().len(), member);
                        let panel = ws.domain_panel();
                        match domain {
                            Some(d) => {
                                assert!(!panel.as_ptr().is_null());
                                assert!(panel.len() >= d);
                                assert_eq!(panel.as_ptr() as usize % page_size(), 0);
                            }
                            None => assert!(panel.is_empty()),
                        }
                        ran.fetch_add(1, Ordering::SeqCst);
                    })
                    .unwrap();
                }
            }
        })
        .unwrap();
    assert_eq!(ran.load(Ordering::SeqCst), sizes.len() * 2 * 2);
}

/// The panel is there on the first section of a reservation whose slots were
/// already big enough (only the panel is cold).
#[test]
fn a_cold_panel_over_warm_slots_is_grown_and_visible() {
    let team = team_with(2, None);
    team.exec(2)
        .team(|mut t| {
            t.reserve(&req(MIB, None))
                .unwrap()
                .run_with(|_, _| {})
                .unwrap();
            t.reserve(&req(4096, Some(MIB)))
                .unwrap()
                .run_with(|_, ws| {
                    assert!(!ws.domain_panel().as_ptr().is_null());
                    assert!(ws.domain_panel().len() >= MIB);
                })
                .unwrap();
        })
        .unwrap();
}

#[test]
fn ensure_grows_cold_entries_once_then_run_with_does_not_grow_again() {
    let team = team_with(4, None);
    let gens = || team.pool().awake.generations();
    let r = req(MIB, Some(2 * MIB));
    placed(&team, 4, &CPUS16, ProcBind::Spread, |mut t| {
        let entries_before = team.workspace_stats().entries;
        assert_eq!(entries_before, 0);
        let domains = t.domains().len();
        let before = gens();
        let mut res = t.reserve(&r).unwrap();
        // `reserve` and its cold `ensure` dispatch one section in total.
        assert_eq!(gens(), before);
        res.ensure().unwrap();
        let dispatches = gens() - before;
        assert_eq!(dispatches, 3, "one section, three dispatched members");
        let grown_after_ensure = grown(&team).len();
        assert_eq!(grown_after_ensure, 4 + domains);
        let entries = team.workspace_stats().entries;
        assert_eq!(entries, 4 + domains);

        // A second ensure is a no-op even before `run_with` has cleared the
        // flag: it neither grows nor dispatches a section.
        let before_again = gens();
        res.ensure().unwrap();
        assert_eq!(gens(), before_again);
        assert_eq!(grown(&team).len(), grown_after_ensure);

        // `run_with` on the ensured reservation finds every entry large
        // enough: no second grow, and the same one dispatch. Its scratch and
        // panel pointers show that `ensure` grew each on its user's thread.
        let seen = Mutex::new(vec![None; 4]);
        let before_run = gens();
        res.run_with(|p, ws| {
            assert_eq!(ws.member_scratch().len(), MIB);
            assert!(ws.domain_panel().len() >= 2 * MIB);
            seen.lock().unwrap()[p.index()] = Some((
                std::thread::current().id(),
                ws.member_scratch().as_ptr() as usize,
                ws.domain_panel().as_ptr() as usize,
                ws.place().domain_rank,
            ));
        })
        .unwrap();
        assert_eq!(gens() - before_run, 3);
        assert_eq!(grown(&team).len(), grown_after_ensure);
        assert_eq!(team.workspace_stats().entries, entries);
        let log: HashMap<usize, ThreadId> = grown(&team).into_iter().map(|(t, p)| (p, t)).collect();
        for (tid, scratch, panel, rank) in seen.into_inner().unwrap().into_iter().flatten() {
            assert_eq!(log[&scratch], tid, "a slot is grown by its own participant");
            if rank == 0 {
                assert_eq!(log[&panel], tid, "a panel by its domain's rank 0");
            }
        }
    });
}

#[test]
fn ensure_on_a_warm_reservation_allocates_and_dispatches_nothing() {
    let team = team_with(4, None);
    let gens = || team.pool().awake.generations();
    let r = req(MIB, Some(2 * MIB));
    placed(&team, 4, &CPUS16, ProcBind::Spread, |mut t| {
        t.reserve(&r).unwrap().run_with(|_, _| {}).unwrap();
        let entries = team.workspace_stats().entries;
        let grown_before = grown(&team).len();
        let before = gens();
        let mut res = t.reserve(&r).unwrap();
        res.ensure().unwrap();
        assert_eq!(gens(), before, "warm ensure dispatches no section");
        assert_eq!(
            grown(&team).len(),
            grown_before,
            "warm ensure grows nothing"
        );
        assert_eq!(team.workspace_stats().entries, entries);
        res.run_with(|_, _| {}).unwrap();
        assert_eq!(gens() - before, 3, "only the run_with section dispatches");
    });
}

#[test]
fn ensure_reports_the_same_alloc_and_cap_failures_as_run_with() {
    let team = team_with(4, None);
    let ran = AtomicUsize::new(0);
    team.fail_workspace_alloc_after(Some(1));
    let r = req(MIB, Some(4 * MIB));
    placed(&team, 4, &CPUS16, ProcBind::Spread, |mut t| {
        let mut res = t.reserve(&r).unwrap();
        let err = res.ensure();
        // The first refused entry is either a slot or a panel; the participant
        // that records first wins.
        assert!(matches!(
            err,
            Err(WorkspaceError::Alloc { bytes }) if bytes == MIB || bytes == 4 * MIB
        ));
        assert_eq!(ran.load(Ordering::SeqCst), 0);
        team.fail_workspace_alloc_after(None);
        // The same reservation completes: only the missing entries grow.
        res.ensure().unwrap();
        res.run_with(|_, _| {
            ran.fetch_add(1, Ordering::SeqCst);
        })
        .unwrap();
    });
    assert_eq!(ran.load(Ordering::SeqCst), 4);

    drop(team); // a thread leads one team at a time
    let capped = team_with(2, Some(2 * MIB));
    placed(&capped, 2, &CPUS16, ProcBind::Spread, |mut t| {
        let err = t.reserve(&req(2 * MIB, None)).unwrap_err();
        assert!(matches!(err, WorkspaceError::ExceedsCap { .. }));
        assert_eq!(grown(&capped).len(), 0);
    });
}

#[test]
fn ensure_at_the_root_leaves_fork_children_with_no_further_growth() {
    let team = team_with(4, None);
    let r = req(MIB, None);
    team.exec(4)
        .team(|mut t| {
            // The root driver reserves and ensures its plan's bound once, then
            // releases the reservation before the children reserve.
            t.reserve(&r).unwrap().ensure().unwrap();
            let grown_at_root = grown(&team).len();
            let entries_at_root = team.workspace_stats().entries;
            assert_eq!(grown_at_root, 4);

            t.reborrow()
                .split(&[2, 2], |_, mut child| {
                    let mut res = child.reserve(&r).unwrap();
                    res.ensure().unwrap();
                    res.run_with(|_, ws| assert_eq!(ws.member_scratch().len(), MIB))
                        .unwrap();
                })
                .unwrap();
            assert_eq!(grown(&team).len(), grown_at_root, "fork(2) regrew");
            assert_eq!(team.workspace_stats().entries, entries_at_root);

            t.reborrow().fork(2, |_, mut child| {
                child
                    .reserve(&r)
                    .unwrap()
                    .run_with(|_, ws| assert_eq!(ws.member_scratch().len(), MIB))
                    .unwrap();
            });
            assert_eq!(grown(&team).len(), grown_at_root, "fork(4) regrew");
            assert_eq!(team.workspace_stats().entries, entries_at_root);

            t.reborrow().fork(4, |_, mut child| {
                child
                    .reserve(&r)
                    .unwrap()
                    .run_with(|_, ws| assert_eq!(ws.member_scratch().len(), MIB))
                    .unwrap();
            });
            assert_eq!(grown(&team).len(), grown_at_root, "fork(4) regrew");
        })
        .unwrap();
}

#[test]
fn has_workspace_matches_reserve_and_is_inherited_by_reborrow_split_and_fork() {
    let team = team_with(4, None);
    team.exec(4)
        .team(|mut t| {
            assert!(t.has_workspace());
            assert!(t.reborrow().has_workspace());
            assert!(t.reserve(&req(4096, None)).is_ok());
            t.reborrow()
                .split(&[2, 2], |_, mut child| {
                    assert!(child.has_workspace());
                    assert!(child.reborrow().has_workspace());
                    assert!(child.reserve(&req(4096, None)).is_ok());
                })
                .unwrap();
            t.fork(2, |_, mut child| {
                assert!(child.has_workspace());
                assert!(child.reborrow().has_workspace());
                assert!(child.reserve(&req(4096, None)).is_ok());
            });
        })
        .unwrap();

    let pool = Pool::builder()
        .threads(2)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    Exec::new(&pool, 2)
        .unwrap()
        .team(|mut t| {
            assert!(!t.has_workspace());
            assert!(!t.reborrow().has_workspace());
            assert_eq!(
                t.reserve(&req(4096, None)).unwrap_err(),
                WorkspaceError::NoWorkspace
            );
            t.reborrow()
                .split(&[1, 1], |_, mut child| {
                    assert!(!child.has_workspace());
                    assert!(!child.reborrow().has_workspace());
                    assert_eq!(
                        child.reserve(&req(4096, None)).unwrap_err(),
                        WorkspaceError::NoWorkspace
                    );
                })
                .unwrap();
            t.fork(2, |_, mut child| {
                assert!(!child.has_workspace());
                assert!(!child.reborrow().has_workspace());
                assert_eq!(
                    child.reserve(&req(4096, None)).unwrap_err(),
                    WorkspaceError::NoWorkspace
                );
            });
        })
        .unwrap();
    Exec::serial()
        .team(|t| assert!(!t.has_workspace()))
        .unwrap();
}

#[test]
fn the_member_limit_is_the_share_of_the_team_on_every_token() {
    // The pool is wider than the team: the team's width counts.
    let pool = Pool::builder()
        .threads(6)
        .workspace_limit(8 * MIB + 5)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    let mut team = pool.into_team(4).expect("an idle pool");
    let check = |team: &Team, want: usize| {
        for width in [1, 2, 4] {
            team.exec(width)
                .team(|mut t| {
                    assert_eq!(t.workspace_member_limit(), Some(want));
                    assert_eq!(t.reborrow().workspace_member_limit(), Some(want));
                    t.reborrow()
                        .split(&vec![1; width], |_, child| {
                            assert_eq!(child.workspace_member_limit(), Some(want));
                        })
                        .unwrap();
                    t.fork(width, |_, child| {
                        assert_eq!(child.workspace_member_limit(), Some(want));
                    });
                })
                .unwrap();
        }
    };
    check(&team, 2 * MIB);
    // A token taken later sees the new cap; the share is whole pages.
    let page = page_size();
    team.set_workspace_limit(4 * (3 * page) + 4 * page - 1);
    check(&team, 3 * page);

    let pool = Pool::builder().threads(1).build().unwrap();
    Exec::new(&pool, 1)
        .unwrap()
        .team(|t| assert_eq!(t.workspace_member_limit(), None))
        .unwrap();
    Exec::serial()
        .team(|t| assert_eq!(t.workspace_member_limit(), None))
        .unwrap();
}

#[test]
fn a_cap_below_a_page_per_participant_gives_a_member_limit_of_zero() {
    let page = page_size();
    let team = team_with(2, Some(2 * page - 1));
    team.exec(2)
        .team(|mut t| {
            assert_eq!(t.workspace_member_limit(), Some(0));
            // The smallest request is over it, and is indeed refused.
            assert!(matches!(
                t.reserve(&req(1, None)),
                Err(WorkspaceError::ExceedsCap { .. })
            ));
        })
        .unwrap();
}

/// Reserves `size` in this scope and in no other, and keeps it until every one of `all` scopes
/// holds its own. A refusal is returned after the wait, so that it cannot hang the others.
fn hold_together(t: &mut TeamExec<'_>, size: usize, all: &std::sync::Barrier) -> bool {
    let mut held = t.reserve(&req(size, None));
    let ran = match &mut held {
        Ok(r) => r
            .run_with(|_, ws| assert!(ws.member_scratch().len() >= size))
            .is_ok(),
        Err(_) => false,
    };
    all.wait();
    ran
}

/// Two halves of `team`, placed on `cpus`, reserve the member limit at the same time.
fn halves_fit(team: &Team, cpus: &[usize], fork: bool) -> bool {
    let (all, fits) = (std::sync::Barrier::new(2), AtomicUsize::new(0));
    placed(team, 4, cpus, ProcBind::Close, |t| {
        let size = t.workspace_member_limit().unwrap();
        let half = |_: usize, mut child: TeamExec<'_>| {
            assert_eq!(child.size().get(), 2);
            if hold_together(&mut child, size, &all) {
                fits.fetch_add(1, Ordering::SeqCst);
            }
        };
        if fork {
            t.fork(2, half);
        } else {
            t.split(&[2, 2], half).unwrap();
        }
    });
    fits.into_inner() == 2
}

/// The whole team reserves the member limit on `cpus`, and releases it.
fn fill(team: &Team, cpus: &[usize]) {
    placed(team, 4, cpus, ProcBind::Close, |mut t| {
        let size = t.workspace_member_limit().unwrap();
        t.reserve(&req(size, None))
            .unwrap()
            .run_with(|_, _| {})
            .unwrap();
    });
    let s = team.workspace_stats();
    assert_eq!((s.entries, s.retained_bytes), (4, s.limit));
}

#[test]
fn two_halves_at_the_member_limit_fit_in_a_full_workspace() {
    for fork in [false, true] {
        for _ in 0..20 {
            let team = team_with(4, Some(4 * MIB));
            // The same places: the halves take the entries the whole team left.
            fill(&team, &CPUS16[..8]);
            assert!(halves_fit(&team, &CPUS16[..8], fork));
            // The other node: they need new ones, and the idle ones have to make room.
            assert!(halves_fit(&team, &CPUS16[8..], fork));
            assert_eq!(team.workspace_stats().retained_bytes, 4 * MIB);
        }
    }
}

#[test]
fn two_halves_at_the_member_limit_fit_after_a_nested_level_filled_the_workspace() {
    for fork in [false, true] {
        let team = team_with(4, Some(4 * MIB));
        // Entries of the first level (a page each) and of the second (the rest).
        placed(&team, 4, &CPUS16, ProcBind::Close, |mut t| {
            let outer = t.reserve(&req(1, None)).unwrap();
            outer
                .split(&[2, 2], |_, mut child| {
                    let size = MIB - page_size();
                    child
                        .reserve(&req(size, None))
                        .unwrap()
                        .run_with(|_, _| {})
                        .unwrap();
                })
                .unwrap();
        });
        assert!(team.workspace_stats().retained_bytes >= 4 * (MIB - page_size()));
        assert!(halves_fit(&team, &CPUS16, fork));
    }
}

#[test]
fn an_entry_beyond_the_member_limit_takes_the_room_of_another_until_cleared() {
    // Outside the promise: one participant took the whole cap before.
    let mut team = team_with(2, Some(2 * MIB));
    placed(&team, 2, &CPUS16, ProcBind::Close, |t| {
        t.split(&[1, 1], |c, mut child| {
            if c == 0 {
                child
                    .reserve(&req(2 * MIB, None))
                    .unwrap()
                    .run_with(|_, _| {})
                    .unwrap();
            }
        })
        .unwrap();
    });
    // The leader holds its slot first, so that the other child cannot clear it as idle.
    let second_fits = |team: &Team| {
        let (held, done) = (std::sync::Barrier::new(2), std::sync::Barrier::new(2));
        let fits = AtomicUsize::new(0);
        placed(team, 2, &CPUS16, ProcBind::Close, |t| {
            assert_eq!(t.workspace_member_limit(), Some(MIB));
            t.split(&[1, 1], |c, mut child| {
                if c == 0 {
                    let own = child.reserve(&req(MIB, None));
                    held.wait();
                    done.wait();
                    drop(own.unwrap());
                } else {
                    held.wait();
                    let ok = child.reserve(&req(MIB, None)).is_ok();
                    done.wait();
                    fits.store(ok.into(), Ordering::SeqCst);
                }
            })
            .unwrap();
        });
        fits.into_inner() == 1
    };
    assert!(!second_fits(&team));
    team.clear_workspace();
    assert!(second_fits(&team));
}

#[test]
fn audit_simultaneous_growth_with_idle_pages() {
    let mut violations = Vec::new();
    for fork in [false, true] {
        let team = team_with(4, Some(4 * MIB));
        placed(&team, 4, &CPUS16[..8], ProcBind::Close, |mut t| {
            t.reserve(&req(MIB / 2, None))
                .unwrap()
                .run_with(|_, _| {})
                .unwrap();
        });
        assert_eq!(team.workspace_stats().retained_bytes, 2 * MIB);
        let both_reserved = std::sync::Barrier::new(2);
        placed(&team, 4, &CPUS16[8..], ProcBind::Close, |t| {
            let half = |_: usize, mut child: TeamExec<'_>| {
                let size = child.workspace_member_limit().unwrap();
                let held = child.reserve(&req(size, None));
                both_reserved.wait();
                assert_eq!(size, MIB);
                held.unwrap()
                    .run_with(|_, ws| assert!(ws.member_scratch().len() >= size))
                    .unwrap();
            };
            if fork {
                t.fork(2, half);
            } else {
                t.split(&[2, 2], half).unwrap();
            }
        });
        let stats = team.workspace_stats();
        if stats.retained_bytes != 4 * MIB || stats.retained_bytes > stats.limit {
            violations.push((fork, stats));
        }
    }
    assert!(violations.is_empty(), "{violations:?}");
}

/// `retained_bytes` is the actual mapped bytes and never exceeds the
/// committed cap accounting.
fn audit_committed(team: &Team) {
    let store = &team.core.workspace;
    let retained = store.retained.load(Ordering::Acquire);
    let (mut bytes, mut busy) = (0usize, false);
    for level in store.levels.iter().filter_map(OnceLock::get) {
        for e in level.slots.iter().chain(level.panels.iter()) {
            bytes += e.bytes();
            busy |= e.busy();
        }
    }
    let committed = store.committed.load(Ordering::Acquire);
    assert_eq!(retained, bytes);
    assert!(committed >= bytes);
    assert!(committed <= store.limit());
    if !busy {
        assert_eq!(committed, bytes, "no live reservation holds pending growth");
    }
}

#[test]
fn reservations_release_unused_commitment_on_abandonment_failure_and_retry() {
    let team = team_with(4, Some(4 * MIB));
    let r = req(MIB, None);
    placed(&team, 4, &CPUS16[..8], ProcBind::Close, |mut t| {
        // An abandoned reservation commits the cap without growing anything.
        let held = t.reserve(&r).unwrap();
        assert_eq!(team.workspace_stats().retained_bytes, 0);
        assert_eq!(
            team.core.workspace.committed.load(Ordering::Acquire),
            4 * MIB
        );
        audit_committed(&team);
        drop(held);
        assert_eq!(team.core.workspace.committed.load(Ordering::Acquire), 0);
        audit_committed(&team);

        // A live reservation's un-grown promise refuses a nested request even
        // with zero actual retained bytes.
        let parent = t.reserve(&r).unwrap();
        parent
            .split(&[2, 2], |_, mut child| {
                assert_eq!(
                    child.reserve(&req(MIB, None)).unwrap_err(),
                    WorkspaceError::ExceedsCap {
                        configured: 4 * MIB,
                        retained: 0,
                        required: 2 * MIB,
                    }
                );
            })
            .unwrap();
        assert_eq!(team.core.workspace.committed.load(Ordering::Acquire), 0);
        audit_committed(&team);

        // A partial allocation failure keeps the promise exact: one entry is
        // actually retained, the rest is still pending.
        team.fail_workspace_alloc_after(Some(1));
        let mut res = t.reserve(&r).unwrap();
        let err = res.run_with(|_, _| panic!("consumer must not run"));
        assert_eq!(err, Err(WorkspaceError::Alloc { bytes: MIB }));
        assert_eq!(team.workspace_stats().retained_bytes, MIB);
        assert_eq!(
            team.core.workspace.committed.load(Ordering::Acquire),
            4 * MIB
        );
        audit_committed(&team);
        team.fail_workspace_alloc_after(None);
        // Retrying the same reservation grows only the missing entries.
        res.run_with(|_, ws| assert_eq!(ws.member_scratch().len(), MIB))
            .unwrap();
        assert_eq!(team.workspace_stats().retained_bytes, 4 * MIB);
        assert_eq!(
            team.core.workspace.committed.load(Ordering::Acquire),
            4 * MIB
        );
        audit_committed(&team);
        drop(res);
        assert_eq!(
            team.core.workspace.committed.load(Ordering::Acquire),
            4 * MIB
        );
        audit_committed(&team);
    });

    // Dropping a partially grown reservation releases its unused promise; a
    // later full reservation fits without double counting.
    drop(team);
    let team = team_with(4, Some(4 * MIB));
    placed(&team, 4, &CPUS16[..8], ProcBind::Close, |mut t| {
        team.fail_workspace_alloc_after(Some(1));
        let mut res = t.reserve(&r).unwrap();
        assert_eq!(
            res.run_with(|_, _| {}),
            Err(WorkspaceError::Alloc { bytes: MIB })
        );
        assert_eq!(team.workspace_stats().retained_bytes, MIB);
        assert_eq!(
            team.core.workspace.committed.load(Ordering::Acquire),
            4 * MIB
        );
        drop(res);
        assert_eq!(team.workspace_stats().retained_bytes, MIB);
        assert_eq!(team.core.workspace.committed.load(Ordering::Acquire), MIB);
        audit_committed(&team);
        team.fail_workspace_alloc_after(None);
        t.reserve(&r)
            .unwrap()
            .run_with(|_, ws| assert_eq!(ws.member_scratch().len(), MIB))
            .unwrap();
        assert_eq!(team.workspace_stats().retained_bytes, 4 * MIB);
        audit_committed(&team);
    });
}

#[test]
fn an_oversized_warm_entry_is_freed_and_regrown_for_a_smaller_request() {
    let team = team_with(2, Some(2 * MIB));
    // Create a 2 MiB entry on participant 0's slot, larger than a later 1 MiB
    // request.
    placed(&team, 2, &CPUS16, ProcBind::Close, |t| {
        t.split(&[1, 1], |c, mut child| {
            if c == 0 {
                child
                    .reserve(&req(2 * MIB, None))
                    .unwrap()
                    .run_with(|_, _| {})
                    .unwrap();
            }
        })
        .unwrap();
    });
    let s = team.workspace_stats();
    assert_eq!((s.entries, s.retained_bytes), (1, 2 * MIB));
    // Both participants now need 1 MiB each: the total fits the cap, but the
    // oversized warm entry of participant 0 must be freed and regrown.
    placed(&team, 2, &CPUS16, ProcBind::Close, |mut t| {
        t.reserve(&req(MIB, None))
            .unwrap()
            .run_with(|_, ws| assert_eq!(ws.member_scratch().len(), MIB))
            .unwrap();
    });
    let s = team.workspace_stats();
    assert_eq!((s.entries, s.retained_bytes), (2, 2 * MIB));
    audit_committed(&team);
}

#[test]
fn a_live_outer_reservation_counts_with_what_its_entries_kept() {
    // Outside the promise: a small outer reservation on slots that grew to the limit before.
    let team = team_with(2, Some(2 * MIB));
    placed(&team, 2, &CPUS16, ProcBind::Close, |mut t| {
        let size = t.workspace_member_limit().unwrap();
        t.reserve(&req(size, None))
            .unwrap()
            .run_with(|_, _| {})
            .unwrap();
        t.reserve(&req(1, None))
            .unwrap()
            .split(&[2], |_, mut child| {
                assert!(matches!(
                    child.reserve(&req(1, None)),
                    Err(WorkspaceError::ExceedsCap { .. })
                ));
            })
            .unwrap();
    });
}
