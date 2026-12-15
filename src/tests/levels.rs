//! threadteam-rs#88 phase 3a: the per-level placement settings are stored and
//! read back; `ProcBind::Auto` resolution is tested at the end.

use crate::{DomainLevel, Error, Exec, Places, Pool, ProcBind};

#[test]
fn pool_reads_back_its_levels() {
    let pool = Pool::builder()
        .threads(1)
        .places(&[Places::NumaDomains, Places::Cores])
        .proc_bind(&[ProcBind::Spread, ProcBind::Primary])
        .auto_domain(DomainLevel::Socket)
        .build()
        .unwrap();
    assert_eq!(pool.places(), &[Places::NumaDomains, Places::Cores]);
    assert_eq!(pool.proc_bind(), &[ProcBind::Spread, ProcBind::Primary]);
    assert_eq!(pool.auto_domain(), DomainLevel::Socket);
}

#[test]
fn pool_defaults_match_the_approved_api() {
    let pool = Pool::builder().threads(1).build().unwrap();
    assert_eq!(pool.places(), &[Places::Threads]);
    assert_eq!(pool.proc_bind(), &[ProcBind::Auto, ProcBind::Close]);
    assert_eq!(pool.auto_domain(), DomainLevel::NumaDomain);
}

#[test]
fn an_empty_level_list_is_an_error() {
    let err = Pool::builder().threads(1).places(&[]).build().unwrap_err();
    assert_eq!(err, Error::EmptyLevelList);
    let err = Pool::builder()
        .threads(1)
        .proc_bind(&[])
        .build()
        .unwrap_err();
    assert_eq!(err, Error::EmptyLevelList);
}

#[test]
fn the_region_clause_is_stored_kept_by_reborrow_and_not_inherited() {
    let pool = Pool::builder().threads(2).build().unwrap();
    let plain = Exec::new(&pool, 2).unwrap();
    assert_eq!(plain.proc_bind_clause(), None);
    let mut exec = plain.proc_bind(ProcBind::Unpinned);
    assert_eq!(exec.proc_bind_clause(), Some(ProcBind::Unpinned));
    assert_eq!(exec.reborrow().proc_bind_clause(), Some(ProcBind::Unpinned));
    let narrowed = exec.limit(core::num::NonZeroUsize::MIN);
    assert_eq!(narrowed.proc_bind_clause(), Some(ProcBind::Unpinned));
    let exec = Exec::new(&pool, 2).unwrap().proc_bind(ProcBind::Spread);
    exec.fork(2, |_, child| assert_eq!(child.proc_bind_clause(), None));
    assert_eq!(
        Exec::serial().proc_bind(ProcBind::Close).proc_bind_clause(),
        Some(ProcBind::Close)
    );
}

// `ProcBind::Auto` resolution, on an injected topology (never the host's): two
// nodes of 8 CPUs, CPUs 0..=7 on node 0 and 8..=15 on node 1.
fn two_node_pool(auto: DomainLevel) -> Pool {
    Pool::builder()
        .threads(4)
        .topology(crate::places::tests::xeon_llc_is_node())
        .auto_domain(auto)
        .build()
        .unwrap()
}

/// The outermost map of `width` participants placed by `bind` over every CPU
/// of the pool's (injected) topology, as a leader whose mask is the whole
/// machine sees it.
fn root_map(
    pool: &Pool,
    bind: ProcBind,
    width: usize,
) -> std::sync::Arc<crate::domain_map::Resolved> {
    pool.awake
        .placer
        .root_on(pool.topology().cpus(), bind, width)
}

#[test]
#[cfg(feature = "parallel")]
fn auto_default_yields_a_map_that_stays_in_the_domain_when_it_fits() {
    let pool = two_node_pool(DomainLevel::NumaDomain);
    // No clause: the pool's first level, Auto, resolves to Close (4 <= 8).
    let exec = Exec::new(&pool, 4)
        .unwrap()
        .placed_on(pool.topology().cpus());
    assert_eq!(exec.places().len(), 4);
    assert_eq!(exec.domains().len(), 1);
    assert!(!exec.domains()[0].is_unknown());
    assert_eq!(exec.place(3).unwrap().domain_width, 4);
    assert_eq!(exec.place(4), None);
    assert_eq!(
        root_map(&pool, ProcBind::Auto, 4).domains(),
        root_map(&pool, ProcBind::Close, 4).domains()
    );
}

#[test]
fn auto_spreads_when_the_width_exceeds_the_domain() {
    let pool = two_node_pool(DomainLevel::NumaDomain);
    let auto = root_map(&pool, ProcBind::Auto, 12);
    let spread = root_map(&pool, ProcBind::Spread, 12);
    assert_eq!(auto.domains(), spread.domains());
    assert_eq!(auto.places(), spread.places());
    assert_eq!(auto.pin(), spread.pin());
    // 12 > 8 CPUs of the node: Spread reaches both nodes.
    assert_eq!(auto.domains().len(), 2);
    // The threshold is the capacity of the leader's domain: 8 fits, 9 does not.
    let at = root_map(&pool, ProcBind::Auto, 8);
    assert_eq!(at.domains().len(), 1);
    assert_eq!(root_map(&pool, ProcBind::Auto, 9).domains().len(), 2);
}

#[test]
fn auto_follows_the_pools_auto_domain() {
    // Socket = node here, so the level changes nothing on this machine; the
    // test pins that every level resolves to a concrete map.
    for level in [
        DomainLevel::NumaDomain,
        DomainLevel::LlCache,
        DomainLevel::Socket,
    ] {
        let pool = two_node_pool(level);
        let map = root_map(&pool, ProcBind::Auto, 2);
        assert_eq!(map.domains().len(), 1);
        assert!(!map.domains()[0].is_unknown());
    }
}

#[test]
#[cfg(feature = "parallel")]
fn a_concrete_clause_also_yields_a_map() {
    let pool = two_node_pool(DomainLevel::NumaDomain);
    let exec = Exec::new(&pool, 4)
        .unwrap()
        .proc_bind(ProcBind::Close)
        .placed_on(pool.topology().cpus());
    assert_eq!(exec.domains().len(), 1);
    assert!(!exec.domains()[0].is_unknown());
    // Spread over 4 threads on 16 places reaches both nodes.
    let spread = Exec::new(&pool, 4)
        .unwrap()
        .proc_bind(ProcBind::Spread)
        .placed_on(pool.topology().cpus());
    assert_eq!(spread.domains().len(), 2);
}

/// A region placed nowhere reports one unknown domain of the whole width, never
/// an empty list: a serial token, an `Unpinned` clause, a pool whose first
/// level is `Unpinned`.
#[test]
fn a_region_placed_nowhere_reports_one_unknown_domain() {
    use crate::DomainKey;
    let serial = Exec::serial();
    assert_eq!(serial.domains(), &[DomainKey::UNKNOWN]);
    assert_eq!(serial.places().len(), 1);
    assert_eq!(serial.domain_index(0), Some(0));
    assert_eq!(serial.domain_index(1), None);
    let pool = two_node_pool(DomainLevel::NumaDomain);
    let width = pool.width().get();
    let unpinned = Exec::new(&pool, width)
        .unwrap()
        .proc_bind(ProcBind::Unpinned);
    assert_eq!(unpinned.domains(), &[DomainKey::UNKNOWN]);
    assert_eq!(unpinned.places().len(), width);
    for (p, place) in unpinned.places().iter().enumerate() {
        assert!(place.node.is_unknown());
        assert_eq!(place.domain_rank, p);
        assert_eq!(place.domain_width, width);
    }
    let off = Pool::builder()
        .threads(2)
        .proc_bind(&[ProcBind::Unpinned])
        .build()
        .unwrap();
    let exec = Exec::new(&off, 2).unwrap();
    assert_eq!(exec.domains(), &[DomainKey::UNKNOWN]);
}

// Partition inheritance through `fork` and `fork_sized`, on injected
// topologies (threadteam-rs#88).
#[cfg(feature = "parallel")]
mod inheritance {
    use crate::domain_map::DomainKey;
    use crate::places::tests::{epyc_nps1, xeon_llc_is_node, xeon_snc2};
    use crate::places::Partition;
    use crate::{Exec, Places, Pool, ProcBind, Topology};
    use std::sync::Mutex;

    type Seen = (usize, Option<(usize, Partition, usize)>, Vec<DomainKey>);

    fn pool(topology: Topology, places: &[Places], binds: &[ProcBind]) -> Pool {
        Pool::builder()
            .threads(4)
            // A cold pool on a loaded runner may need longer than the default
            // to wake its workers; `team` must not be refused for that.
            .acquire_timeout(std::time::Duration::from_secs(10))
            .topology(topology)
            .places(places)
            .proc_bind(binds)
            .build()
            .unwrap()
    }

    /// Every CPU of the injected machines: the leader's mask `S` of a test.
    const CPUS16: [usize; 16] = {
        let mut c = [0; 16];
        let mut i = 0;
        while i < 16 {
            c[i] = i;
            i += 1;
        }
        c
    };
    const CPUS64: [usize; 64] = {
        let mut c = [0; 64];
        let mut i = 0;
        while i < 64 {
            c[i] = i;
            i += 1;
        }
        c
    };

    fn part(start: usize, len: usize) -> Partition {
        Partition { start, len }
    }

    /// What each child saw: its index, what it inherited and the domain of each
    /// of its participants. Sorted by child index.
    fn seen(exec: Exec<'_>, shares: Option<&[usize]>) -> Vec<Seen> {
        let out = Mutex::new(Vec::new());
        let note = |i: usize, child: Exec<'_>| {
            let doms = (0..child.budget().get())
                .map(|p| child.place(p).map_or(DomainKey::UNKNOWN, |x| x.domain))
                .collect();
            out.lock().unwrap().push((i, child.inherited(), doms));
        };
        match shares {
            Some(s) => exec.fork_sized(s, note).unwrap(),
            None => exec.fork(2, note),
        }
        let mut v = out.into_inner().unwrap();
        v.sort_by_key(|x| x.0);
        v
    }

    #[test]
    fn children_of_a_spread_parent_stay_close_inside_their_domain() {
        // 2 nodes x 8 CPUs; level 0 = nodes, level 1 = threads, Auto below.
        let pool = pool(
            xeon_llc_is_node(),
            &[Places::NumaDomains, Places::Threads],
            &[ProcBind::Auto, ProcBind::Auto],
        );
        for shares in [None, Some(&[2usize, 2][..])] {
            let exec = Exec::new(&pool, 4)
                .unwrap()
                .proc_bind(ProcBind::Spread)
                .placed_on(&CPUS16);
            // Spread, 4 participants on 2 places: two per node.
            assert_eq!(exec.domains().len(), 2);
            let kids = seen(exec, shares);
            assert_eq!(kids.len(), 2);
            // Each child inherited one node's eight threads (level 1), led from
            // that node's first thread, and tiles the parent's 16.
            assert_eq!(kids[0].1, Some((1, part(0, 8), 0)));
            assert_eq!(kids[1].1, Some((1, part(8, 8), 8)));
            for (_, _, doms) in &kids {
                // `Auto` in a one-domain partition: `Close`, one domain.
                assert_eq!(doms.len(), 2);
                assert_eq!(doms[0], doms[1]);
            }
            assert_ne!(kids[0].2[0], kids[1].2[0]);
        }
    }

    /// What each child of a team `split` saw: its index, what it inherited and
    /// the domain of each of its participants. Sorted by child index.
    fn seen_split(exec: Exec<'_>, sizes: &[usize], on: Option<ProcBind>) -> Vec<Seen> {
        let out = Mutex::new(Vec::new());
        let mut exec = exec;
        exec.team(|team| {
            // The scope reports the placement over the injected machine, not
            // over this host's mask, which its root scope pinned.
            let run = |team: crate::TeamExec<'_>| {
                team.split(sizes, |i, child| {
                    let doms = (0..child.size().get())
                        .map(|p| child.place(p).map_or(DomainKey::UNKNOWN, |x| x.domain))
                        .collect();
                    out.lock().unwrap().push((i, child.inherited(), doms));
                })
                .unwrap();
            };
            match on {
                Some(bind) => team.with_placed_on(&CPUS16, bind, run),
                None => run(team),
            }
        })
        .unwrap();
        let mut v = out.into_inner().unwrap();
        v.sort_by_key(|x| x.0);
        v
    }

    #[test]
    fn team_split_children_inherit_like_fork_children() {
        let pool = pool(
            xeon_llc_is_node(),
            &[Places::NumaDomains, Places::Threads],
            &[ProcBind::Auto, ProcBind::Auto],
        );
        let exec = Exec::new(&pool, 4).unwrap().proc_bind(ProcBind::Spread);
        let forked = seen(
            Exec::new(&pool, 4)
                .unwrap()
                .proc_bind(ProcBind::Spread)
                .placed_on(&CPUS16),
            Some(&[2, 2]),
        );
        let kids = seen_split(exec, &[2, 2], Some(ProcBind::Spread));
        assert_eq!(kids.len(), 2);
        // The same partitions, parent places and domains as `fork_sized`; the
        // `Auto` clause of the next level resolves to `Close` inside a node.
        assert_eq!(kids[0].1, Some((1, part(0, 8), 0)));
        assert_eq!(kids[1].1, Some((1, part(8, 8), 8)));
        assert_eq!(kids, forked);
        for (_, _, doms) in &kids {
            assert_eq!(doms.len(), 2);
            assert_eq!(doms[0], doms[1]);
        }
        assert_ne!(kids[0].2[0], kids[1].2[0]);
    }

    #[test]
    fn team_split_of_a_scope_that_pinned_nobody_gives_its_children_no_map() {
        let pool = pool(
            xeon_llc_is_node(),
            &[Places::NumaDomains, Places::Threads],
            &[ProcBind::Auto, ProcBind::Auto],
        );
        let exec = Exec::new(&pool, 4).unwrap().proc_bind(ProcBind::Unpinned);
        let kids = seen_split(exec, &[2, 2], None);
        assert!(kids.iter().all(|k| k.1.is_none()));
        assert!(kids.iter().all(|k| k.2.iter().all(|d| d.is_unknown())));
    }

    #[test]
    fn children_of_a_close_parent_resolve_as_at_the_outermost_level() {
        let pool = pool(
            xeon_llc_is_node(),
            &[Places::NumaDomains, Places::Threads],
            &[ProcBind::Auto, ProcBind::Auto],
        );
        let exec = Exec::new(&pool, 4)
            .unwrap()
            .proc_bind(ProcBind::Close)
            .placed_on(&CPUS16);
        let kids = seen(exec, None);
        // Close inherits the whole partition: both children see all 16 threads;
        // child `k` is led by participant `2k`, on node `k`.
        assert_eq!(kids[0].1, Some((1, part(0, 16), 0)));
        assert_eq!(kids[1].1, Some((1, part(0, 16), 8)));
        // The first child sits where the outermost region does, so its map is
        // the outermost map of the same width.
        let outer = pool.awake.placer.root_on(&CPUS16, ProcBind::Auto, 2);
        assert_eq!(kids[0].2, vec![outer.places()[0].domain; 2]);
        assert_eq!(kids[0].2.len(), 2);
        assert_ne!(kids[0].2[0], kids[1].2[0]);
    }

    #[test]
    fn a_primary_parent_hands_down_its_whole_partition() {
        let pool = pool(
            xeon_llc_is_node(),
            &[Places::NumaDomains, Places::Threads],
            &[ProcBind::Auto, ProcBind::Auto],
        );
        let exec = Exec::new(&pool, 4)
            .unwrap()
            .proc_bind(ProcBind::Primary)
            .placed_on(&CPUS16);
        let kids = seen(exec, None);
        for k in &kids {
            assert_eq!(k.1.unwrap().1, part(0, 16));
        }
        // `Primary` is placed, and reported, as `Close` from the leader's
        // place (the documented divergence; the map says what is pinned): the
        // four participants fill the two nodes two by two, so child 1 is led
        // by participant 2 on the second node, whose first thread is its
        // parent place.
        assert_eq!(kids[0].1.unwrap().2, 0);
        assert_eq!(kids[1].1.unwrap().2, 8);
    }

    #[test]
    fn fork_sized_children_get_contiguous_subpartitions_that_tile_the_parents() {
        // SNC2: four nodes of 4 CPUs; Spread puts one participant per node.
        let pool = pool(
            xeon_snc2(),
            &[Places::NumaDomains, Places::Threads],
            &[ProcBind::Auto, ProcBind::Auto],
        );
        let exec = Exec::new(&pool, 4)
            .unwrap()
            .proc_bind(ProcBind::Spread)
            .placed_on(&CPUS16);
        let root_domains: Vec<DomainKey> = exec.places().iter().map(|p| p.domain).collect();
        let kids = seen(exec, Some(&[3, 1]));
        let parts: Vec<_> = kids.iter().map(|k| k.1.unwrap().1).collect();
        assert_eq!(parts, vec![part(0, 12), part(12, 4)]);
        // The three-participant child inherits participants 0..3 across nodes
        // 0..=2 (children re-bind nobody), and the one-participant child
        // inherits participant 3 on node 3.
        assert_eq!(kids[0].2, root_domains[0..3]);
        assert_eq!(kids[1].2, root_domains[3..4]);
    }

    #[test]
    fn epyc_children_inherit_their_ccx_as_cores() {
        let pool = pool(
            epyc_nps1(),
            &[Places::LlCaches, Places::Cores],
            &[ProcBind::Spread, ProcBind::Close],
        );
        let exec = Exec::new(&pool, 4).unwrap().placed_on(&CPUS64);
        // One participant per CCX; each is a child of its own on 8 cores.
        let kids = seen(exec, Some(&[1, 1, 1, 1]));
        for (i, k) in kids.iter().enumerate() {
            assert_eq!(k.1, Some((1, part(8 * i, 8), 8 * i)));
        }
    }

    #[test]
    fn a_child_keeps_its_partition_when_it_is_placed_again() {
        let pool = pool(
            xeon_llc_is_node(),
            &[Places::NumaDomains, Places::Threads],
            &[ProcBind::Auto, ProcBind::Auto],
        );
        let exec = Exec::new(&pool, 4)
            .unwrap()
            .proc_bind(ProcBind::Spread)
            .placed_on(&CPUS16);
        exec.fork(2, |i, child| {
            // Spread over two participants, inside one node: still one node.
            let again = child.proc_bind(ProcBind::Spread);
            assert_eq!(again.domains().len(), 1, "child {i}");
            assert_eq!(again.inherited().unwrap().1.len, 8);
        });
    }

    #[test]
    fn an_unplaced_or_unpinned_parent_gives_its_children_no_map() {
        let off = pool(
            xeon_llc_is_node(),
            &[Places::NumaDomains, Places::Threads],
            &[ProcBind::Unpinned, ProcBind::Auto],
        );
        Exec::new(&off, 4).unwrap().fork(2, |_, child| {
            assert_eq!(child.domains(), &[DomainKey::UNKNOWN]);
            assert_eq!(child.places().len(), child.budget().get());
            assert!(child.inherited().is_none());
        });
        let pool = pool(
            xeon_llc_is_node(),
            &[Places::NumaDomains, Places::Threads],
            &[ProcBind::Auto, ProcBind::Auto],
        );
        Exec::new(&pool, 4)
            .unwrap()
            .proc_bind(ProcBind::Unpinned)
            .placed_on(&CPUS16)
            .fork(2, |_, child| {
                assert_eq!(child.domains(), &[DomainKey::UNKNOWN]);
                assert!(child.inherited().is_none());
            });
    }

    #[test]
    fn fork_limit_and_split_children_report_inherited_domains_under_auto_spread() {
        // 4 NUMA nodes x 4 CPUs, default [Threads] and [Auto, Close].
        let pool = Pool::builder()
            .threads(8)
            .acquire_timeout(std::time::Duration::from_secs(10))
            .topology(xeon_snc2())
            .build()
            .unwrap();
        // Width 8 > 4 CPUs per node: Auto resolves to Spread (2 per node).
        let exec = Exec::new(&pool, 8).unwrap().placed_on(&CPUS16);
        let root_domains = exec.domains().to_vec();
        assert_eq!(root_domains.len(), 4);

        // `Exec::fork` and `Exec::limit` on a child keep the inherited CPUs.
        let forked = Mutex::new(Vec::new());
        exec.fork(2, |i, child| {
            let doms = child.domains().to_vec();
            let widths: Vec<usize> = child.places().iter().map(|p| p.domain_width).collect();
            let limited = child.limit(core::num::NonZeroUsize::new(3).unwrap());
            let lim_doms = limited.domains().to_vec();
            let lim_widths: Vec<usize> = limited.places().iter().map(|p| p.domain_width).collect();
            forked
                .lock()
                .unwrap()
                .push((i, doms, widths, lim_doms, lim_widths));
        });
        let mut forked = forked.into_inner().unwrap();
        forked.sort_by_key(|x| x.0);
        assert_eq!(forked[0].1, root_domains[0..2]);
        assert_eq!(forked[0].2, vec![2, 2, 2, 2]);
        assert_eq!(forked[0].3, root_domains[0..2]);
        assert_eq!(forked[0].4, vec![2, 2, 1]);
        assert_eq!(forked[1].1, root_domains[2..4]);
        assert_eq!(forked[1].2, vec![2, 2, 2, 2]);
        assert_eq!(forked[1].3, root_domains[2..4]);
        assert_eq!(forked[1].4, vec![2, 2, 1]);

        // `TeamExec::split` reports the same inherited domains and widths.
        let split = Mutex::new(Vec::new());
        Exec::new(&pool, 8)
            .unwrap()
            .team(|team| {
                team.with_placed_on(&CPUS16, ProcBind::Auto, |team| {
                    team.split(&[4, 4], |i, child| {
                        let doms = child.domains().to_vec();
                        let widths: Vec<usize> =
                            child.places().iter().map(|p| p.domain_width).collect();
                        split.lock().unwrap().push((i, doms, widths));
                    })
                    .unwrap();
                });
            })
            .unwrap();
        let mut split = split.into_inner().unwrap();
        split.sort_by_key(|x| x.0);
        assert_eq!(split[0].1, root_domains[0..2]);
        assert_eq!(split[0].2, vec![2, 2, 2, 2]);
        assert_eq!(split[1].1, root_domains[2..4]);
        assert_eq!(split[1].2, vec![2, 2, 2, 2]);
    }

    #[test]
    #[cfg(not(feature = "ledger"))]
    fn team_exec_has_no_drop_glue() {
        assert!(!core::mem::needs_drop::<crate::TeamExec<'_>>());
    }

    /// `TeamExec::reborrow` and `TeamExec::split` / `fork` borrow placement
    /// state rather than cloning a shared `Arc` (threadteam-rs#120).
    #[test]
    fn team_reborrow_and_split_do_not_touch_resolved_refcount() {
        use std::sync::Arc;

        let pool = pool(
            xeon_snc2(),
            &[Places::NumaDomains, Places::Threads],
            &[ProcBind::Auto, ProcBind::Auto],
        );
        let root = pool.awake.placer.root_on(&CPUS16, ProcBind::Spread, 4);
        // Pre-warm the two child entries so `child.places()` hits the cache
        // without racing on `root.derived` during the count check.
        let kid_arcs = [
            pool.awake.placer.child(&root, 0, 2),
            pool.awake.placer.child(&root, 2, 2),
        ];
        Exec::new(&pool, 4)
            .unwrap()
            .team(|team| {
                team.with_placed_on(&CPUS16, ProcBind::Spread, |mut team| {
                    // `root` is held by: placer.maps, our local `root`, and
                    // `with_placed_on`'s stack frame.
                    let base = Arc::strong_count(&root);
                    let r = team.reborrow();
                    assert_eq!(Arc::strong_count(&root), base);
                    drop(r);
                    assert_eq!(Arc::strong_count(&root), base);

                    team.reborrow()
                        .split(&[2, 2], |c, mut child| {
                            // Entering `split`, reborrowing, and nesting `split`
                            // must never touch `root`'s reference count.
                            assert_eq!(Arc::strong_count(&root), base);
                            for _ in 0..32 {
                                let r = child.reborrow();
                                assert_eq!(Arc::strong_count(&root), base);
                                drop(r);
                            }
                            child
                                .reborrow()
                                .split(&[1, 1], |_, mut gc| {
                                    assert_eq!(Arc::strong_count(&root), base);
                                    let r = gc.reborrow();
                                    assert_eq!(Arc::strong_count(&root), base);
                                    drop(r);
                                })
                                .unwrap();
                            assert_eq!(Arc::strong_count(&root), base);

                            // Reading `places()` through a reborrow populates
                            // the child's stack cache once; subsequent
                            // reborrows and reads touch no reference count.
                            let kid = &kid_arcs[c];
                            let kid_before = Arc::strong_count(kid);
                            {
                                let r = child.reborrow();
                                assert_eq!(r.places().len(), 2);
                                assert_eq!(Arc::strong_count(kid), kid_before + 1);
                            }
                            // The cache lives on `split_plan`'s child frame,
                            // not in the dropped reborrow.
                            assert_eq!(Arc::strong_count(kid), kid_before + 1);
                            for _ in 0..16 {
                                let r = child.reborrow();
                                assert_eq!(r.places().len(), 2);
                                assert_eq!(Arc::strong_count(kid), kid_before + 1);
                            }
                            assert_eq!(Arc::strong_count(&root), base);
                        })
                        .unwrap();
                    assert_eq!(Arc::strong_count(&root), base);
                });
            })
            .unwrap();
    }

    /// A nested `TeamExec::split` whose intermediate child never read
    /// `places()` still resolves lazily and reports the exact inherited levels
    /// when grandchildren read concurrently.
    #[test]
    fn team_nested_split_resolves_lazily_under_concurrent_grandchildren() {
        let pool = Pool::builder()
            .threads(4)
            .acquire_timeout(std::time::Duration::from_secs(10))
            .topology(xeon_snc2())
            .places(&[Places::NumaDomains, Places::Threads])
            .proc_bind(&[ProcBind::Spread, ProcBind::Close])
            .build()
            .unwrap();
        let root_domains: Vec<DomainKey> = pool
            .awake
            .placer
            .root_on(&CPUS16, ProcBind::Spread, 4)
            .places()
            .iter()
            .map(|p| p.domain)
            .collect();
        let seen = Mutex::new(Vec::new());
        Exec::new(&pool, 4)
            .unwrap()
            .team(|team| {
                team.with_placed_on(&CPUS16, ProcBind::Spread, |team| {
                    team.split(&[2, 2], |c1, child| {
                        // Do not touch `child.places()` before splitting again.
                        child
                            .split(&[1, 1], |c2, gc| {
                                let dom = gc.place(0).unwrap().domain;
                                let inh = gc.inherited();
                                seen.lock().unwrap().push((c1, c2, dom, inh));
                            })
                            .unwrap();
                    })
                    .unwrap();
                });
            })
            .unwrap();
        let mut seen = seen.into_inner().unwrap();
        seen.sort_by_key(|x| (x.0, x.1));
        assert_eq!(seen.len(), 4);
        for (idx, (c1, c2, dom, inh)) in seen.into_iter().enumerate() {
            assert_eq!(c1 * 2 + c2, idx);
            assert_eq!(dom, root_domains[idx]);
            assert_eq!(inh.map(|(depth, _, _)| depth), Some(2));
        }
    }

    /// `Exec::reborrow` and `Exec::fork` / `fork_sized` borrow placement state
    /// rather than cloning a shared `Arc` (threadteam-rs#120).
    #[test]
    fn exec_reborrow_and_fork_do_not_touch_resolved_refcount() {
        use std::sync::Arc;

        let pool = pool(
            xeon_snc2(),
            &[Places::NumaDomains, Places::Threads],
            &[ProcBind::Auto, ProcBind::Auto],
        );
        let root = pool.awake.placer.root_on(&CPUS16, ProcBind::Spread, 4);
        let kid_arcs = [
            pool.awake.placer.child(&root, 0, 2),
            pool.awake.placer.child(&root, 2, 2),
        ];
        let mut exec = Exec::new(&pool, 4)
            .unwrap()
            .proc_bind(ProcBind::Spread)
            .placed_on(&CPUS16);
        let base = Arc::strong_count(&root);
        let r = exec.reborrow();
        assert_eq!(Arc::strong_count(&root), base);
        drop(r);
        assert_eq!(Arc::strong_count(&root), base);

        exec.reborrow()
            .fork_sized(&[2, 2], |c, mut child| {
                assert_eq!(Arc::strong_count(&root), base);
                for _ in 0..32 {
                    let r = child.reborrow();
                    assert_eq!(Arc::strong_count(&root), base);
                    drop(r);
                }
                child
                    .reborrow()
                    .fork_sized(&[1, 1], |_, mut gc| {
                        assert_eq!(Arc::strong_count(&root), base);
                        let r = gc.reborrow();
                        assert_eq!(Arc::strong_count(&root), base);
                        drop(r);
                    })
                    .unwrap();
                assert_eq!(Arc::strong_count(&root), base);

                let kid = &kid_arcs[c];
                let kid_before = Arc::strong_count(kid);
                {
                    let r = child.reborrow();
                    assert_eq!(r.places().len(), 2);
                    assert_eq!(Arc::strong_count(kid), kid_before + 1);
                }
                assert_eq!(Arc::strong_count(kid), kid_before + 1);
                for _ in 0..16 {
                    let r = child.reborrow();
                    assert_eq!(r.places().len(), 2);
                    assert_eq!(Arc::strong_count(kid), kid_before + 1);
                }
            })
            .unwrap();
        assert_eq!(Arc::strong_count(&root), base);

        // `jobs > tasks`: the work-stealing loop reuses each task's slot cache
        // and never touches `root`'s reference count.
        exec.reborrow().fork(8, |_, mut child| {
            let r = child.reborrow();
            assert_eq!(Arc::strong_count(&root), base);
            drop(r);
        });
        assert_eq!(Arc::strong_count(&root), base);
        drop(exec);
        assert_eq!(Arc::strong_count(&root), base - 1);
    }
}
