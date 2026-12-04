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
    // The old placement settings are untouched.
    assert!(pool.pin_participants());
    assert_eq!(pool.pin_strategy(), crate::PinStrategy::Spread);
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

#[test]
#[cfg(feature = "parallel")]
fn auto_default_yields_a_map_that_stays_in_the_domain_when_it_fits() {
    let pool = two_node_pool(DomainLevel::NumaDomain);
    // No clause: the pool's first level, Auto, resolves to Close (4 <= 8).
    let exec = Exec::new(&pool, 4).unwrap().placed();
    let map = exec.domain_map().expect("the default pool places");
    assert_eq!(map.width(), 4);
    assert_eq!(exec.domains().len(), 1);
    assert_eq!(map.domains().len(), 1);
    assert_eq!(exec.participant(3).unwrap().domain_width, 4);
    assert_eq!(
        pool.domain_map(4, ProcBind::Auto).unwrap().domains(),
        pool.domain_map(4, ProcBind::Close).unwrap().domains()
    );
}

#[test]
fn auto_spreads_when_the_width_exceeds_the_domain() {
    let pool = two_node_pool(DomainLevel::NumaDomain);
    let auto = pool.domain_map(12, ProcBind::Auto).unwrap();
    let spread = pool.domain_map(12, ProcBind::Spread).unwrap();
    assert_eq!(auto.domains(), spread.domains());
    for p in 0..12 {
        assert_eq!(auto.participant(p), spread.participant(p));
    }
    // 12 > 8 CPUs of the node: Spread reaches both nodes.
    assert_eq!(auto.domains().len(), 2);
    // The threshold is the capacity of the leader's domain: 8 fits, 9 does not.
    let at = pool.domain_map(8, ProcBind::Auto).unwrap();
    assert_eq!(at.domains().len(), 1);
    assert_eq!(
        pool.domain_map(9, ProcBind::Auto).unwrap().domains().len(),
        2
    );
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
        assert!(pool.domain_map(2, ProcBind::Auto).is_some());
    }
}

#[test]
#[cfg(feature = "parallel")]
fn a_concrete_clause_also_yields_a_map() {
    let pool = two_node_pool(DomainLevel::NumaDomain);
    let exec = Exec::new(&pool, 4)
        .unwrap()
        .proc_bind(ProcBind::Close)
        .placed();
    assert!(exec.domain_map().is_some());
    assert_eq!(exec.domains().len(), 1);
    // Spread over 4 threads on 16 places reaches both nodes.
    let spread = Exec::new(&pool, 4)
        .unwrap()
        .proc_bind(ProcBind::Spread)
        .placed();
    assert_eq!(spread.domains().len(), 2);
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

    fn part(start: usize, len: usize) -> Partition {
        Partition { start, len }
    }

    /// What each child saw: its index, what it inherited and the domain of each
    /// of its participants. Sorted by child index.
    fn seen(exec: Exec<'_>, shares: Option<&[usize]>) -> Vec<Seen> {
        let out = Mutex::new(Vec::new());
        let note = |i: usize, child: Exec<'_>| {
            let doms = (0..child.budget().get())
                .map(|p| {
                    child
                        .participant(p)
                        .map_or(DomainKey::UNKNOWN, |x| x.domain)
                })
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
                .placed();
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
    fn seen_split(exec: Exec<'_>, sizes: &[usize]) -> Vec<Seen> {
        let out = Mutex::new(Vec::new());
        let mut exec = exec;
        exec.team(|team| {
            team.split(sizes, |i, child| {
                let doms = (0..child.size().get())
                    .map(|p| {
                        child
                            .domain_map()
                            .and_then(|m| m.participant(p))
                            .map_or(DomainKey::UNKNOWN, |x| x.domain)
                    })
                    .collect();
                out.lock().unwrap().push((i, child.inherited(), doms));
            })
            .unwrap();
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
        let exec = Exec::new(&pool, 4)
            .unwrap()
            .proc_bind(ProcBind::Spread)
            .placed();
        let forked = seen(
            Exec::new(&pool, 4)
                .unwrap()
                .proc_bind(ProcBind::Spread)
                .placed(),
            Some(&[2, 2]),
        );
        let kids = seen_split(exec, &[2, 2]);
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
    fn team_split_of_an_unplaced_parent_gives_its_children_no_map() {
        let pool = pool(
            xeon_llc_is_node(),
            &[Places::NumaDomains, Places::Threads],
            &[ProcBind::Auto, ProcBind::Auto],
        );
        let kids = seen_split(Exec::new(&pool, 4).unwrap(), &[2, 2]);
        assert!(kids.iter().all(|k| k.1.is_none()));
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
            .placed();
        let kids = seen(exec, None);
        // Close inherits the whole partition: both children see all 16 threads;
        // child `k` is led by participant `2k`, on node `k`.
        assert_eq!(kids[0].1, Some((1, part(0, 16), 0)));
        assert_eq!(kids[1].1, Some((1, part(0, 16), 8)));
        // The first child sits where the outermost region does, so its map is
        // the outermost map of the same width.
        let outer = pool.domain_map(2, ProcBind::Auto).unwrap();
        assert_eq!(kids[0].2, vec![outer.participant(0).unwrap().domain; 2]);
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
            .placed();
        for k in seen(exec, None) {
            assert_eq!(k.1.unwrap().1, part(0, 16));
            assert_eq!(k.1.unwrap().2, 0);
        }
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
            .placed();
        let kids = seen(exec, Some(&[3, 1]));
        let parts: Vec<_> = kids.iter().map(|k| k.1.unwrap().1).collect();
        assert_eq!(parts, vec![part(0, 12), part(12, 4)]);
        // The three-participant child spans nodes 0..=2 but its three
        // threads fit the four CPUs of its leader's node, so `Auto` closes
        // them there; the one-participant child fits too.
        assert_eq!(kids[0].2.len(), 3);
        assert_eq!(kids[1].2.len(), 1);
        assert!(kids[0].2.iter().all(|d| *d == kids[0].2[0]));
        assert_ne!(kids[0].2[0], kids[1].2[0]);
    }

    #[test]
    fn epyc_children_inherit_their_ccx_as_cores() {
        let pool = pool(
            epyc_nps1(),
            &[Places::LlCaches, Places::Cores],
            &[ProcBind::Spread, ProcBind::Close],
        );
        let exec = Exec::new(&pool, 4).unwrap().placed();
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
            .placed();
        exec.fork(2, |i, child| {
            // Spread over two participants, inside one node: still one node.
            let again = child.proc_bind(ProcBind::Spread).placed();
            assert_eq!(again.domains().len(), 1, "child {i}");
            assert_eq!(again.inherited().unwrap().1.len, 8);
        });
    }

    #[test]
    fn an_unplaced_or_unpinned_parent_gives_its_children_no_map() {
        let pool = pool(
            xeon_llc_is_node(),
            &[Places::NumaDomains, Places::Threads],
            &[ProcBind::Auto, ProcBind::Auto],
        );
        Exec::new(&pool, 4).unwrap().fork(2, |_, child| {
            assert!(child.domain_map().is_none());
            assert!(child.inherited().is_none());
        });
        Exec::new(&pool, 4)
            .unwrap()
            .proc_bind(ProcBind::Unpinned)
            .placed()
            .fork(2, |_, child| assert!(child.domain_map().is_none()));
    }
}
